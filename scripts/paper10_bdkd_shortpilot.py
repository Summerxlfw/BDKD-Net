"""Paper 10 BDKD-Net short KD pilot.

This runner is intentionally CSV-first and checkpoint-light:
one best checkpoint is kept per variant/seed, with no periodic weights.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import socket
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import timm

from datasets.polyp_dataset import PolypDataset
from losses.seg_loss import BceDiceLoss
from models.paper8_egfr import EGFRDecoder
from models.paper10_bdkd import (
    BoundaryProbabilityDistiller,
    DetailFeatureAligner,
    ErrorAwareDistillationGate,
    PartialConv3DetailAdapter,
)
from utils.paper8_10_infra import compute_binary_segmentation_metrics, count_trainable_parameters


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "paper8_10"
DEFAULT_OUT_ROOT = PROJECT_ROOT / "runs" / "paper10_bdkd_shortpilot_2026-05-06"
DEFAULT_TEACHER_CKPT = PROJECT_ROOT / "runs" / "paper10_bdkd_preflight_2026-05-06" / "teacher_locked.pth"

IMAGE_SIZE = 352
B2_CHANNELS = [64, 128, 320, 512]
B0_CHANNELS = [32, 64, 160, 256]
TEACHER_DECODER_DIM = 128
STUDENT_DECODER_DIM = 64
IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

VARIANTS = ["Student_scratch", "Student_response_KD", "Student_BDKD_full"]
EXTERNAL_DATASETS = {
    "CVC-ColonDB": ("CVC-ColonDB", "colondb", 127),
    "CVC-300": ("CVC-300", "cvc300", 127),
    "ETIS": ("ETIS-LaribPolypDB", "etis", 127),
    "BKAI": ("BKAI-IGH-NeoPolyp", "bkai", 0),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def count_parameters(model: nn.Module | None) -> float:
    if model is None:
        return 0.0
    return round(sum(p.numel() for p in model.parameters()) / 1e6, 6)


def write_yaml(path: Path, payload: dict[str, Any]) -> None:
    try:
        import yaml

        text = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    except Exception:
        text = json.dumps(payload, indent=2, ensure_ascii=False)
    path.write_text(text, encoding="utf-8")


def collect_files(directory: Path, exts: set[str]) -> list[str]:
    if not directory.is_dir():
        return []
    ext_set = {e.lower() for e in exts}
    return sorted(str(p) for p in directory.iterdir() if p.is_file() and p.suffix.lower() in ext_set)


def pair_by_stem(images: list[str], masks: list[str]) -> tuple[list[str], list[str]]:
    img_map = {Path(p).stem: p for p in images}
    msk_map = {Path(p).stem: p for p in masks}
    common = sorted(set(img_map) & set(msk_map))
    return [img_map[s] for s in common], [msk_map[s] for s in common]


def get_file_pairs(ds_name: str, ds_root: Path) -> tuple[list[str], list[str]]:
    if ds_name == "kvasir":
        return pair_by_stem(
            collect_files(ds_root / "images", {".jpg"}),
            collect_files(ds_root / "masks", {".jpg"}),
        )
    if ds_name == "clinicdb":
        return pair_by_stem(
            collect_files(ds_root / "images", {".png", ".tif"}),
            collect_files(ds_root / "masks", {".png", ".tif"}),
        )
    if ds_name in {"colondb", "cvc300", "bkai"}:
        return pair_by_stem(
            collect_files(ds_root / "images", IMG_EXTS),
            collect_files(ds_root / "masks", IMG_EXTS),
        )
    if ds_name == "etis":
        all_img: list[str] = []
        all_msk: list[str] = []
        for split in ["train", "validation", "test"]:
            imgs, msks = pair_by_stem(
                collect_files(ds_root / split / "images", IMG_EXTS),
                collect_files(ds_root / split / "masks", IMG_EXTS),
            )
            all_img.extend(imgs)
            all_msk.extend(msks)
        return all_img, all_msk
    if ds_name == "ead2020":
        return pair_by_stem(
            collect_files(ds_root / "images_ead2020", {".jpg", ".png"}),
            collect_files(ds_root / "masks_ead2020", {".tif", ".png"}),
        )
    return [], []


class TeacherModel(nn.Module):
    """Frozen teacher: PVTv2-B2 + EGFRDecoder(E_gated_F, dim=128)."""

    def __init__(self, egfr_variant: str = "E_gated_F") -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "pvt_v2_b2",
            pretrained=False,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )
        self.decoder = EGFRDecoder(B2_CHANNELS, decoder_dim=TEACHER_DECODER_DIM, variant=egfr_variant)
        self.seg_head = nn.Conv2d(TEACHER_DECODER_DIM, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(x)
        decoded = self.decoder(features)
        return {**decoded, "logits": self.seg_head(decoded["feat"])}


class StudentModel(nn.Module):
    """Student: PVTv2-B0 pretrained + EGFR Base decoder64 + PartialConv3 detail adapter."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "pvt_v2_b0",
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )
        self.decoder = EGFRDecoder(B0_CHANNELS, decoder_dim=STUDENT_DECODER_DIM, variant="Base")
        self.detail_adapter = PartialConv3DetailAdapter(STUDENT_DECODER_DIM)
        self.seg_head = nn.Conv2d(STUDENT_DECODER_DIM, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(x)
        decoded = self.decoder(features)
        adapted = self.detail_adapter(decoded["feat"])
        return {
            "feat": adapted["feat"],
            "detail_residual": adapted["detail_residual"],
            "logits": self.seg_head(adapted["feat"]),
        }


def load_teacher(teacher_ckpt: Path, device: torch.device) -> tuple[TeacherModel, dict[str, Any]]:
    ckpt = torch.load(teacher_ckpt, map_location=device, weights_only=False)
    egfr_variant = ckpt.get("egfr_variant", "E_gated_F")
    teacher = TeacherModel(egfr_variant=egfr_variant).to(device)
    missing, unexpected = teacher.load_state_dict(ckpt["model"], strict=False)
    if missing or unexpected:
        raise RuntimeError(f"teacher state_dict mismatch: missing={missing}, unexpected={unexpected}")
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False
    return teacher, ckpt


def binary_response_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    weight_map: torch.Tensor | None = None,
) -> torch.Tensor:
    if teacher_logits.shape[-2:] != student_logits.shape[-2:]:
        teacher_logits = F.interpolate(teacher_logits, size=student_logits.shape[-2:], mode="bilinear", align_corners=False)
    target_prob = torch.sigmoid(teacher_logits.detach().float()).clamp(1e-5, 1.0 - 1e-5)
    loss_map = F.binary_cross_entropy_with_logits(student_logits.float(), target_prob, reduction="none")
    if weight_map is not None:
        if weight_map.shape[-2:] != loss_map.shape[-2:]:
            weight_map = F.interpolate(weight_map, size=loss_map.shape[-2:], mode="bilinear", align_corners=False)
        return (loss_map * weight_map).sum() / weight_map.sum().clamp(min=1.0)
    return loss_map.mean()


def compute_losses(
    *,
    variant: str,
    student_out: dict[str, torch.Tensor],
    teacher_out: dict[str, torch.Tensor] | None,
    masks: torch.Tensor,
    seg_criterion: BceDiceLoss,
    boundary_distiller: BoundaryProbabilityDistiller,
    feature_aligner: DetailFeatureAligner,
    error_gate: ErrorAwareDistillationGate,
) -> tuple[torch.Tensor, dict[str, float]]:
    s_logits = F.interpolate(student_out["logits"], size=masks.shape[-2:], mode="bilinear", align_corners=False)
    seg_loss = seg_criterion(s_logits.float(), masks.float())
    losses = {
        "seg_loss": seg_loss,
        "response_kd_loss": torch.zeros((), device=s_logits.device),
        "boundary_kd_loss": torch.zeros((), device=s_logits.device),
        "feature_kd_loss": torch.zeros((), device=s_logits.device),
        "gate_mean": torch.zeros((), device=s_logits.device),
    }
    total = seg_loss

    if variant == "Student_scratch":
        return total, {k: float(v.detach().float().item()) for k, v in losses.items()} | {"total_loss": float(total.detach().item())}

    if teacher_out is None:
        raise ValueError(f"{variant} requires teacher outputs.")

    t_logits = F.interpolate(teacher_out["logits"], size=masks.shape[-2:], mode="bilinear", align_corners=False)
    s_prob = torch.sigmoid(s_logits.float())
    t_prob = torch.sigmoid(t_logits.float())

    gate_map = None
    if variant == "Student_BDKD_full":
        gate_out = error_gate(student_prob=s_prob, teacher_prob=t_prob, target_mask=masks.float())
        gate_map = gate_out["gate"].detach()
        losses["gate_mean"] = gate_map.mean()

    response_loss = binary_response_kd_loss(s_logits, t_logits, weight_map=gate_map)
    losses["response_kd_loss"] = response_loss

    if variant == "Student_response_KD":
        total = seg_loss + 0.5 * response_loss
    else:
        with torch.cuda.amp.autocast(enabled=False):
            boundary_out = boundary_distiller(student_prob=s_prob.float(), teacher_prob=t_prob.float())
        boundary_loss = boundary_out["loss"]
        s_feat = student_out["feat"]
        t_feat = teacher_out["feat"]
        feat_weight = gate_map
        if feat_weight is None:
            feat_weight = torch.ones((s_feat.shape[0], 1, s_feat.shape[-2], s_feat.shape[-1]), device=s_feat.device)
        if feat_weight.shape[-2:] != s_feat.shape[-2:]:
            feat_weight = F.interpolate(feat_weight, size=s_feat.shape[-2:], mode="bilinear", align_corners=False)
        with torch.cuda.amp.autocast(enabled=False):
            feature_out = feature_aligner(
                student_feat=s_feat.float(),
                teacher_feat=t_feat.float(),
                weight_map=feat_weight.float(),
            )
        feature_loss = feature_out["loss"]
        losses["boundary_kd_loss"] = boundary_loss
        losses["feature_kd_loss"] = feature_loss
        total = seg_loss + 0.5 * response_loss + 1.0 * boundary_loss + 0.25 * feature_loss

    loss_dict = {k: float(v.detach().float().item()) for k, v in losses.items()}
    loss_dict["total_loss"] = float(total.detach().float().item())
    return total, loss_dict


def prepare_data(max_train: int, max_dev: int, max_external: int) -> dict[str, Any]:
    k_imgs, k_msks = get_file_pairs("kvasir", DATA_ROOT / "Kvasir-SEG")
    c_imgs, c_msks = get_file_pairs("clinicdb", DATA_ROOT / "CVC-ClinicDB")
    if not k_imgs or not c_imgs:
        raise RuntimeError("Kvasir-SEG/CVC-ClinicDB training data is missing.")

    all_imgs = k_imgs + c_imgs
    all_msks = k_msks + c_msks
    indices = list(range(len(all_imgs)))
    random.Random(42).shuffle(indices)
    dev_size = max(1, int(len(indices) * 0.08))
    dev_idx = indices[:dev_size]
    pool_idx = indices[dev_size:]

    dev_imgs = [all_imgs[i] for i in dev_idx][:max_dev]
    dev_msks = [all_msks[i] for i in dev_idx][:max_dev]
    external: dict[str, dict[str, Any]] = {}
    for dataset, (rel, ds_key, threshold) in EXTERNAL_DATASETS.items():
        imgs, msks = get_file_pairs(ds_key, DATA_ROOT / rel)
        external[dataset] = {
            "images": imgs[:max_external],
            "masks": msks[:max_external],
            "threshold": threshold,
            "n_total": len(imgs),
            "n_used": min(len(imgs), max_external),
        }

    return {
        "all_images": all_imgs,
        "all_masks": all_msks,
        "pool_idx": pool_idx,
        "dev_images": dev_imgs,
        "dev_masks": dev_msks,
        "external": external,
        "n_train_pool": len(pool_idx),
        "n_dev_used": len(dev_imgs),
    }


def make_train_subset(data: dict[str, Any], seed: int, max_train: int) -> tuple[list[str], list[str]]:
    pool = list(data["pool_idx"])
    random.Random(seed).shuffle(pool)
    pool = pool[:max_train]
    return [data["all_images"][i] for i in pool], [data["all_masks"][i] for i in pool]


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    weighted: dict[str, float] = {}
    n_samples = 0
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            out = model(images)
            logits = F.interpolate(out["logits"], size=masks.shape[-2:], mode="bilinear", align_corners=False)
        probs = torch.sigmoid(logits.float())
        batch_metrics = compute_binary_segmentation_metrics(probs, masks.float())
        batch_n = images.shape[0]
        for key, value in batch_metrics.items():
            weighted[key] = weighted.get(key, 0.0) + float(value) * batch_n
        n_samples += batch_n
    return {key: value / max(n_samples, 1) for key, value in weighted.items()}


def train_one_epoch(
    *,
    variant: str,
    student: StudentModel,
    teacher: TeacherModel | None,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    modules: dict[str, nn.Module],
) -> dict[str, float]:
    student.train()
    if teacher is not None:
        teacher.eval()
    running = {
        "total_loss": 0.0,
        "seg_loss": 0.0,
        "response_kd_loss": 0.0,
        "boundary_kd_loss": 0.0,
        "feature_kd_loss": 0.0,
        "gate_mean": 0.0,
    }
    n_batches = 0
    seg_criterion = modules["seg_criterion"]
    boundary_distiller = modules["boundary_distiller"]
    feature_aligner = modules["feature_aligner"]
    error_gate = modules["error_gate"]

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            teacher_out = teacher(images) if teacher is not None and variant != "Student_scratch" else None
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            student_out = student(images)
            loss, loss_dict = compute_losses(
                variant=variant,
                student_out=student_out,
                teacher_out=teacher_out,
                masks=masks,
                seg_criterion=seg_criterion,
                boundary_distiller=boundary_distiller,
                feature_aligner=feature_aligner,
                error_gate=error_gate,
            )
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        for key in running:
            running[key] += float(loss_dict.get(key, 0.0))
        n_batches += 1
    return {key: value / max(n_batches, 1) for key, value in running.items()}


def run_one_with_batch(
    *,
    variant: str,
    seed: int,
    batch_size: int,
    args: argparse.Namespace,
    data: dict[str, Any],
    teacher_ckpt: Path,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    tag = f"{variant}_s{seed}"
    start = time.time()
    set_seed(seed)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    teacher: TeacherModel | None = None
    if variant != "Student_scratch":
        teacher, _ = load_teacher(teacher_ckpt, device)

    student = StudentModel(pretrained=True).to(device)
    feature_aligner = DetailFeatureAligner(student_channels=STUDENT_DECODER_DIM, teacher_channels=TEACHER_DECODER_DIM).to(device)
    boundary_distiller = BoundaryProbabilityDistiller(band_width=3).to(device)
    error_gate = ErrorAwareDistillationGate(min_weight=0.05).to(device)
    seg_criterion = BceDiceLoss()

    train_imgs, train_msks = make_train_subset(data, seed, args.max_train)
    train_ds = PolypDataset(train_imgs, train_msks, IMAGE_SIZE, "labeled", mask_threshold=127)
    dev_ds = PolypDataset(data["dev_images"], data["dev_masks"], IMAGE_SIZE, "test", mask_threshold=127)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    dev_loader = DataLoader(dev_ds, batch_size=batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    trainable_modules = [student]
    if variant == "Student_BDKD_full":
        trainable_modules.append(feature_aligner)
    optimizer = torch.optim.AdamW(
        [p for module in trainable_modules for p in module.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    modules: dict[str, nn.Module] = {
        "seg_criterion": seg_criterion,
        "boundary_distiller": boundary_distiller,
        "feature_aligner": feature_aligner,
        "error_gate": error_gate,
    }

    ckpt_dir = Path(args.out_root) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{tag}_best.pth"

    best_dice = -1.0
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    train_rows: list[dict[str, Any]] = []
    kd_rows: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        losses = train_one_epoch(
            variant=variant,
            student=student,
            teacher=teacher,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            modules=modules,
        )
        scheduler.step()
        dev_metrics = evaluate_model(student, dev_loader, device)
        is_best = dev_metrics.get("dice", 0.0) > best_dice
        if is_best:
            best_dice = dev_metrics.get("dice", 0.0)
            best_epoch = epoch
            best_metrics = dict(dev_metrics)
            torch.save(
                {
                    "paper": 10,
                    "variant": variant,
                    "seed": seed,
                    "epoch": epoch,
                    "student_pretrained": True,
                    "model": student.state_dict(),
                    "feature_aligner": feature_aligner.state_dict() if variant == "Student_BDKD_full" else None,
                    "dev_metrics": dev_metrics,
                    "config": {
                        "image_size": IMAGE_SIZE,
                        "batch_size": batch_size,
                        "max_train": args.max_train,
                        "max_dev": args.max_dev,
                        "epochs": args.epochs,
                    },
                },
                ckpt_path,
            )
        row = {
            "variant": variant,
            "seed": seed,
            "epoch": epoch,
            "batch_size": batch_size,
            "lr": scheduler.get_last_lr()[0],
            "is_best": int(is_best),
            "dev_dice": round(dev_metrics.get("dice", 0.0), 6),
            "dev_iou": round(dev_metrics.get("iou", 0.0), 6),
            "dev_boundary_f1_t3": round(dev_metrics.get("boundary_f1_t3", 0.0), 6),
        }
        row.update({key: round(value, 6) for key, value in losses.items()})
        train_rows.append(row)
        kd_rows.append(
            {
                "variant": variant,
                "seed": seed,
                "epoch": epoch,
                "response_kd_loss": round(losses["response_kd_loss"], 8),
                "boundary_kd_loss": round(losses["boundary_kd_loss"], 8),
                "feature_kd_loss": round(losses["feature_kd_loss"], 8),
                "gate_mean": round(losses["gate_mean"], 8),
                "kd_finite": int(all(np.isfinite(losses[k]) for k in ["response_kd_loss", "boundary_kd_loss", "feature_kd_loss"])),
                "kd_nonzero": int(any(abs(losses[k]) > 1e-8 for k in ["response_kd_loss", "boundary_kd_loss", "feature_kd_loss"])),
            }
        )
        print(
            f"[{tag}] epoch {epoch}/{args.epochs} "
            f"loss={losses['total_loss']:.4f} seg={losses['seg_loss']:.4f} "
            f"resp={losses['response_kd_loss']:.4f} bkd={losses['boundary_kd_loss']:.4f} "
            f"fkd={losses['feature_kd_loss']:.4f} dev_dice={dev_metrics.get('dice', 0.0):.4f}",
            flush=True,
        )

    best_payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    student.load_state_dict(best_payload["model"])
    if variant == "Student_BDKD_full" and best_payload.get("feature_aligner") is not None:
        feature_aligner.load_state_dict(best_payload["feature_aligner"])

    dev_row: dict[str, Any] = {
        "variant": variant,
        "seed": seed,
        "best_epoch": best_epoch,
        "status": "OK",
        "params_m": count_parameters(student),
        "trainable_params_m": round(count_trainable_parameters(student), 6),
        "teacher_params_m": count_parameters(teacher) if teacher is not None else "",
        "param_ratio_to_teacher": round(count_parameters(student) / count_parameters(teacher), 6) if teacher is not None else "",
        "batch_size": batch_size,
        "n_train": len(train_ds),
        "n_dev": len(dev_ds),
        "checkpoint": str(ckpt_path),
    }
    dev_row.update({key: round(value, 6) for key, value in best_metrics.items()})

    external_rows: list[dict[str, Any]] = []
    for dataset, entry in data["external"].items():
        ext_ds = PolypDataset(entry["images"], entry["masks"], IMAGE_SIZE, "test", mask_threshold=entry["threshold"])
        ext_loader = DataLoader(ext_ds, batch_size=batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
        metrics = evaluate_model(student, ext_loader, device) if len(ext_ds) else {}
        ext_row: dict[str, Any] = {
            "variant": variant,
            "seed": seed,
            "dataset": dataset,
            "n_samples": len(ext_ds),
            "mask_threshold": entry["threshold"],
        }
        ext_row.update({key: round(value, 6) for key, value in metrics.items()})
        external_rows.append(ext_row)
        print(f"[{tag}] external {dataset}: n={len(ext_ds)} dice={metrics.get('dice', 0.0):.4f}", flush=True)

    peak_mem_mb = torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0
    resource = {
        "variant": variant,
        "seed": seed,
        "status": "OK",
        "batch_size": batch_size,
        "elapsed_min": round((time.time() - start) / 60.0, 3),
        "peak_mem_mb": round(peak_mem_mb, 3),
        "checkpoint": str(ckpt_path),
    }

    del student, teacher, optimizer, train_loader, dev_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return dev_row, external_rows, train_rows, kd_rows, resource


def run_one(
    *,
    variant: str,
    seed: int,
    args: argparse.Namespace,
    data: dict[str, Any],
    teacher_ckpt: Path,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    tried = []
    for batch_size in [args.batch_size, 4, 2]:
        if batch_size in tried:
            continue
        tried.append(batch_size)
        try:
            return run_one_with_batch(
                variant=variant,
                seed=seed,
                batch_size=batch_size,
                args=args,
                data=data,
                teacher_ckpt=teacher_ckpt,
                device=device,
            )
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and device.type == "cuda":
                print(f"[{variant}_s{seed}] OOM at batch_size={batch_size}; retrying smaller.", flush=True)
                torch.cuda.empty_cache()
                continue
            raise
    raise RuntimeError(f"{variant}_s{seed} OOM at all fallback batch sizes.")


def write_b0_report(out_root: Path, device: torch.device) -> dict[str, Any]:
    started = time.time()
    report = {
        "model": "pvt_v2_b0",
        "pretrained": True,
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE", ""),
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
        "status": "PENDING",
        "error": "",
    }
    try:
        model = timm.create_model("pvt_v2_b0", pretrained=True, features_only=True, out_indices=(0, 1, 2, 3))
        report["status"] = "PASS"
        report["feature_channels"] = str(model.feature_info.channels())
        report["params_m_cpu_check"] = round(count_trainable_parameters(model), 6)
        del model
    except Exception as exc:
        report["status"] = "FAIL"
        report["error"] = repr(exc)
        raise
    finally:
        report["elapsed_sec"] = round(time.time() - started, 3)
        out_root.mkdir(parents=True, exist_ok=True)
        lines = [
            "# B0 Weight Cache Report",
            "",
            f"- Status: {report['status']}",
            "- Check: `timm.create_model(\"pvt_v2_b0\", pretrained=True, features_only=True)`",
            f"- HF_HUB_OFFLINE: `{report['hf_hub_offline']}`",
            f"- Device for training: `{report['device']}`",
            f"- CUDA available: `{report['cuda_available']}`",
            f"- Feature channels: `{report.get('feature_channels', '')}`",
            f"- Params in CPU cache check: `{report.get('params_m_cpu_check', '')}` M",
            f"- Error: `{report.get('error', '')}`",
            "",
            "Interpretation: B0 pretrained is used for the short KD student when status is PASS.",
        ]
        (out_root / "b0_weight_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def write_teacher_report(out_root: Path, teacher_ckpt: Path, device: torch.device) -> dict[str, Any]:
    teacher, ckpt = load_teacher(teacher_ckpt, device)
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=device.type == "cuda"):
        out = teacher(dummy)
    report = {
        "status": "PASS",
        "teacher_ckpt": str(teacher_ckpt),
        "teacher_ckpt_resolved": str(teacher_ckpt.resolve()),
        "variant": ckpt.get("variant", ""),
        "egfr_variant": ckpt.get("egfr_variant", ""),
        "seed": ckpt.get("seed", ""),
        "epoch": ckpt.get("epoch", ""),
        "dev_metrics": ckpt.get("dev_metrics", {}),
        "params_m": count_parameters(teacher),
        "trainable_params_m": round(count_trainable_parameters(teacher), 6),
        "logits_shape": tuple(out["logits"].shape),
        "frozen": all(not p.requires_grad for p in teacher.parameters()),
    }
    lines = [
        "# Teacher Lock Verification",
        "",
        f"- Status: {report['status']}",
        f"- Teacher checkpoint: `{report['teacher_ckpt']}`",
        f"- Resolved path: `{report['teacher_ckpt_resolved']}`",
        f"- Variant: {report['variant']} (egfr={report['egfr_variant']})",
        f"- Seed/Epoch: {report['seed']} / {report['epoch']}",
        f"- Params: {report['params_m']} M",
        f"- Logits shape: `{report['logits_shape']}`",
        f"- Frozen: {report['frozen']}",
        f"- Locked dev Dice: {report['dev_metrics'].get('dice', 'N/A')}",
    ]
    (out_root / "teacher_lock_verification.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def build_config(args: argparse.Namespace, data: dict[str, Any], teacher_report: dict[str, Any], b0_report: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": Path(args.out_root).name,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "host": socket.gethostname(),
        "python": sys.executable,
        "torch": torch.__version__,
        "timm": getattr(timm, "__version__", "unknown"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE", ""),
        "teacher": {
            "checkpoint": str(Path(args.teacher_ckpt)),
            "variant": teacher_report.get("variant"),
            "egfr_variant": teacher_report.get("egfr_variant"),
            "params_m": teacher_report.get("params_m"),
        },
        "student": {
            "backbone": "pvt_v2_b0",
            "pretrained": True,
            "decoder_dim": STUDENT_DECODER_DIM,
            "detail_adapter": "PartialConv3DetailAdapter",
            "b0_cache_status": b0_report.get("status"),
        },
        "variants": list(args.variants),
        "seeds": list(args.seeds),
        "epochs": args.epochs,
        "max_train": args.max_train,
        "max_dev": args.max_dev,
        "max_external_per_dataset": args.max_external,
        "image_size": IMAGE_SIZE,
        "batch_size_start": args.batch_size,
        "batch_size_fallback": [args.batch_size, 4, 2],
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "data": {
            "train_pool": data["n_train_pool"],
            "dev_used": data["n_dev_used"],
            "external_used": {name: entry["n_used"] for name, entry in data["external"].items()},
        },
        "decision_rules": [
            "Student_BDKD_full dev Dice > Student_scratch",
            "Student_BDKD_full boundary F1 > Student_response_KD",
            "Student_BDKD_full external avg >= Student_response_KD - 0.5 pp",
            "Student params <= 20% teacher params",
            "KD losses finite and nonzero across training",
        ],
    }


def decision_readout(dev_rows: list[dict[str, Any]], ext_rows: list[dict[str, Any]], kd_rows: list[dict[str, Any]]) -> dict[str, Any]:
    def avg_dev(variant: str, key: str) -> float | None:
        vals = [float(r[key]) for r in dev_rows if r["variant"] == variant and r.get(key) not in {"", None}]
        return sum(vals) / len(vals) if vals else None

    def avg_ext(variant: str) -> float | None:
        vals = [float(r["dice"]) for r in ext_rows if r["variant"] == variant and r.get("dice") not in {"", None}]
        return sum(vals) / len(vals) if vals else None

    bdkd_dev = avg_dev("Student_BDKD_full", "dice")
    scratch_dev = avg_dev("Student_scratch", "dice")
    bdkd_bf1 = avg_dev("Student_BDKD_full", "boundary_f1_t3")
    resp_bf1 = avg_dev("Student_response_KD", "boundary_f1_t3")
    bdkd_ext = avg_ext("Student_BDKD_full")
    resp_ext = avg_ext("Student_response_KD")
    bdkd_kd = [r for r in kd_rows if r["variant"] == "Student_BDKD_full"]
    finite_nonzero = bool(bdkd_kd) and all(int(r["kd_finite"]) == 1 and int(r["kd_nonzero"]) == 1 for r in bdkd_kd)

    checks = {
        "bdkd_dev_dice_gt_scratch": bdkd_dev is not None and scratch_dev is not None and bdkd_dev > scratch_dev,
        "bdkd_boundary_f1_gt_response_kd": bdkd_bf1 is not None and resp_bf1 is not None and bdkd_bf1 > resp_bf1,
        "bdkd_external_avg_within_0_5pp_response_kd": bdkd_ext is not None and resp_ext is not None and bdkd_ext >= resp_ext - 0.005,
        "student_params_lte_20pct_teacher": all(
            float(r["param_ratio_to_teacher"]) <= 0.20
            for r in dev_rows
            if r["variant"] != "Student_scratch" and r.get("param_ratio_to_teacher") not in {"", None}
        ),
        "kd_losses_finite_nonzero": finite_nonzero,
    }
    return {
        "metrics": {
            "avg_dev_dice": {v: avg_dev(v, "dice") for v in VARIANTS},
            "avg_dev_boundary_f1_t3": {v: avg_dev(v, "boundary_f1_t3") for v in VARIANTS},
            "avg_external_dice": {v: avg_ext(v) for v in VARIANTS},
        },
        "checks": checks,
        "go_longer_kd_pilot": all(checks.values()),
    }


def write_handoff(out_root: Path, decision: dict[str, Any], config: dict[str, Any], resources: list[dict[str, Any]]) -> None:
    checks = decision["checks"]
    metrics = decision["metrics"]
    lines = [
        "# Paper 10 BDKD Short KD Pilot Handoff",
        "",
        f"- Output root: `{out_root}`",
        f"- B0 pretrained: `True`, offline cache status: `{config['student']['b0_cache_status']}`",
        f"- Teacher: `{config['teacher']['checkpoint']}`",
        f"- Variants: {', '.join(config['variants'])}",
        f"- Seeds: {', '.join(str(s) for s in config['seeds'])}",
        f"- Epochs: {config['epochs']}; max_train={config['max_train']}; max_dev={config['max_dev']}; max_external={config['max_external_per_dataset']}",
        "",
        "## Decision Readout",
        "",
        f"- GO to longer KD pilot: `{decision['go_longer_kd_pilot']}`",
        f"- Avg dev Dice: `{metrics['avg_dev_dice']}`",
        f"- Avg dev boundary_f1_t3: `{metrics['avg_dev_boundary_f1_t3']}`",
        f"- Avg external Dice: `{metrics['avg_external_dice']}`",
        "",
        "## Rule Checks",
        "",
    ]
    for key, value in checks.items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            f"- b0_weight_report.md: `{out_root / 'b0_weight_report.md'}`",
            f"- teacher_lock_verification.md: `{out_root / 'teacher_lock_verification.md'}`",
            f"- bdkd_shortpilot_config.yaml: `{out_root / 'bdkd_shortpilot_config.yaml'}`",
            f"- train_log_summary.csv: `{out_root / 'train_log_summary.csv'}`",
            f"- eval_dev.csv: `{out_root / 'eval_dev.csv'}`",
            f"- eval_external.csv: `{out_root / 'eval_external.csv'}`",
            f"- kd_loss_breakdown.csv: `{out_root / 'kd_loss_breakdown.csv'}`",
            f"- resource_usage.csv: `{out_root / 'resource_usage.csv'}`",
            f"- checkpoints: `{out_root / 'checkpoints'}`",
            "",
            "## Resource Usage",
            "",
        ]
    )
    for row in resources:
        lines.append(
            f"- {row['variant']} s{row['seed']}: bs={row['batch_size']}, "
            f"elapsed={row['elapsed_min']} min, peak_mem={row['peak_mem_mb']} MB"
        )
    lines.extend(
        [
            "",
            "## Next Prompt Draft",
            "",
            "Continue Paper 10 BDKD longer KD pilot only if `go_longer_kd_pilot` is true; "
            "otherwise inspect `kd_loss_breakdown.csv` and failure rules before increasing epochs.",
        ]
    )
    (out_root / "handoff.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--teacher-ckpt", default=str(DEFAULT_TEACHER_CKPT))
    parser.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1888])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max-train", type=int, default=512)
    parser.add_argument("--max-dev", type=int, default=128)
    parser.add_argument("--max-external", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    teacher_ckpt = Path(args.teacher_ckpt)
    if not teacher_ckpt.exists():
        raise FileNotFoundError(f"teacher checkpoint not found: {teacher_ckpt}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Use the required env -u LD_LIBRARY_PATH launch wrapper.")
    device = torch.device("cuda:0")

    b0_report = write_b0_report(out_root, device)
    teacher_report = write_teacher_report(out_root, teacher_ckpt, device)
    data = prepare_data(args.max_train, args.max_dev, args.max_external)
    config = build_config(args, data, teacher_report, b0_report)
    write_yaml(out_root / "bdkd_shortpilot_config.yaml", config)

    if args.preflight_only:
        write_json(out_root / "PAPER10_BDKD_SHORTPILOT_DONE.json", {"status": "PREFLIGHT_ONLY", "out_root": str(out_root)})
        return 0

    dev_rows: list[dict[str, Any]] = []
    external_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    kd_rows: list[dict[str, Any]] = []
    resources: list[dict[str, Any]] = []

    total_start = time.time()
    for variant in args.variants:
        for seed in args.seeds:
            print(f"\n=== Running {variant} seed={seed} ===", flush=True)
            dev_row, ext, train, kd, resource = run_one(
                variant=variant,
                seed=seed,
                args=args,
                data=data,
                teacher_ckpt=teacher_ckpt,
                device=device,
            )
            dev_rows.append(dev_row)
            external_rows.extend(ext)
            train_rows.extend(train)
            kd_rows.extend(kd)
            resources.append(resource)

            write_csv(out_root / "train_log_summary.csv", train_rows)
            write_csv(out_root / "eval_dev.csv", dev_rows)
            write_csv(out_root / "eval_external.csv", external_rows)
            write_csv(out_root / "kd_loss_breakdown.csv", kd_rows)
            write_csv(out_root / "resource_usage.csv", resources)

    decision = decision_readout(dev_rows, external_rows, kd_rows)
    done = {
        "status": "DONE",
        "out_root": str(out_root),
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "elapsed_min": round((time.time() - total_start) / 60.0, 3),
        "b0_pretrained_used": True,
        "teacher_ckpt": str(teacher_ckpt),
        "variants": list(args.variants),
        "seeds": list(args.seeds),
        "decision": decision,
        "artifacts": [
            "b0_weight_report.md",
            "teacher_lock_verification.md",
            "bdkd_shortpilot_config.yaml",
            "train_log_summary.csv",
            "eval_dev.csv",
            "eval_external.csv",
            "kd_loss_breakdown.csv",
            "resource_usage.csv",
            "PAPER10_BDKD_SHORTPILOT_DONE.json",
            "handoff.md",
        ],
    }
    write_handoff(out_root, decision, config, resources)
    write_json(out_root / "PAPER10_BDKD_SHORTPILOT_DONE.json", done)
    print(json.dumps(done, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
