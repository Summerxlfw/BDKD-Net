#!/usr/bin/env python3
"""Run missing Paper 10 pairwise KD-combination ablations.

This keeps the locked Paper 10 protocol intact and adds only the three
pairwise variants needed for a complete A/B/C ablation table:

- A+B: response KD + boundary probability KD
- A+C: response KD + detail feature alignment
- B+C: boundary probability KD + detail feature alignment
"""

from __future__ import annotations

import argparse
import csv
import json
import os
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from datasets.polyp_dataset import PolypDataset
from losses.seg_loss import BceDiceLoss
from models.paper10_bdkd import (
    BoundaryProbabilityDistiller,
    DetailFeatureAligner,
    ErrorAwareDistillationGate,
)
from scripts.paper10_bdkd_shortpilot import (
    DEFAULT_TEACHER_CKPT,
    EXTERNAL_DATASETS,
    IMAGE_SIZE,
    STUDENT_DECODER_DIM,
    TEACHER_DECODER_DIM,
    StudentModel,
    TeacherModel,
    binary_response_kd_loss,
    count_parameters,
    evaluate_model,
    get_file_pairs,
    load_teacher,
    set_seed,
)
from utils.paper8_10_infra import count_trainable_parameters

DATA_ROOT = PROJECT_ROOT / "data" / "paper8_10"
DEFAULT_OUT_ROOT = PROJECT_ROOT / "runs" / "paper10_combo_ablation_2026-05-08"
SEEDS = [42, 1888, 2024, 9999, 31415]
VARIANT_FLAGS: dict[str, dict[str, bool]] = {
    "Student_response_boundary_KD": {"response": True, "boundary": True, "detail": False},
    "Student_response_detail_KD": {"response": True, "boundary": False, "detail": True},
    "Student_boundary_detail_KD": {"response": False, "boundary": True, "detail": True},
}
EXTERNAL_CAP = {"BKAI": 512}


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare_data(dev_fraction: float) -> dict[str, Any]:
    k_imgs, k_msks = get_file_pairs("kvasir", DATA_ROOT / "Kvasir-SEG")
    c_imgs, c_msks = get_file_pairs("clinicdb", DATA_ROOT / "CVC-ClinicDB")
    if not k_imgs or not c_imgs:
        raise RuntimeError("Kvasir-SEG/CVC-ClinicDB data is missing.")
    all_imgs = k_imgs + c_imgs
    all_msks = k_msks + c_msks
    indices = list(range(len(all_imgs)))
    import random

    random.Random(42).shuffle(indices)
    dev_size = max(1, int(round(len(indices) * dev_fraction)))
    dev_idx = indices[:dev_size]
    train_idx = indices[dev_size:]
    external: dict[str, dict[str, Any]] = {}
    for dataset, (rel, ds_key, threshold) in EXTERNAL_DATASETS.items():
        imgs, msks = get_file_pairs(ds_key, DATA_ROOT / rel)
        cap = EXTERNAL_CAP.get(dataset, 0)
        if cap and len(imgs) > cap:
            imgs, msks = imgs[:cap], msks[:cap]
        external[dataset] = {
            "images": imgs,
            "masks": msks,
            "threshold": threshold,
            "n_total": len(imgs),
            "n_used": len(imgs),
        }
    return {
        "train_images": [all_imgs[i] for i in train_idx],
        "train_masks": [all_msks[i] for i in train_idx],
        "dev_images": [all_imgs[i] for i in dev_idx],
        "dev_masks": [all_msks[i] for i in dev_idx],
        "external": external,
        "n_train": len(train_idx),
        "n_dev": len(dev_idx),
    }


def compute_combo_losses(
    *,
    variant: str,
    student_out: dict[str, torch.Tensor],
    teacher_out: dict[str, torch.Tensor],
    masks: torch.Tensor,
    seg_criterion: BceDiceLoss,
    boundary_distiller: BoundaryProbabilityDistiller,
    feature_aligner: DetailFeatureAligner,
    error_gate: ErrorAwareDistillationGate,
) -> tuple[torch.Tensor, dict[str, float]]:
    flags = VARIANT_FLAGS[variant]
    s_logits = F.interpolate(student_out["logits"], size=masks.shape[-2:], mode="bilinear", align_corners=False)
    t_logits = F.interpolate(teacher_out["logits"], size=masks.shape[-2:], mode="bilinear", align_corners=False)
    seg_loss = seg_criterion(s_logits.float(), masks.float())
    losses = {
        "seg_loss": seg_loss,
        "response_kd_loss": torch.zeros((), device=s_logits.device),
        "boundary_kd_loss": torch.zeros((), device=s_logits.device),
        "feature_kd_loss": torch.zeros((), device=s_logits.device),
        "gate_mean": torch.zeros((), device=s_logits.device),
    }
    total = seg_loss
    s_prob = torch.sigmoid(s_logits.float())
    t_prob = torch.sigmoid(t_logits.float())

    gate_map = None
    if flags["response"]:
        gate_out = error_gate(student_prob=s_prob, teacher_prob=t_prob, target_mask=masks.float())
        gate_map = gate_out["gate"].detach()
        losses["gate_mean"] = gate_map.mean()
        response_loss = binary_response_kd_loss(s_logits, t_logits, weight_map=gate_map)
        losses["response_kd_loss"] = response_loss
        total = total + 0.5 * response_loss

    if flags["boundary"]:
        with torch.cuda.amp.autocast(enabled=False):
            boundary_out = boundary_distiller(student_prob=s_prob.float(), teacher_prob=t_prob.float())
        boundary_loss = boundary_out["loss"]
        losses["boundary_kd_loss"] = boundary_loss
        total = total + boundary_loss

    if flags["detail"]:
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
        losses["feature_kd_loss"] = feature_loss
        total = total + 0.25 * feature_loss

    loss_dict = {key: float(value.detach().float().item()) for key, value in losses.items()}
    loss_dict["total_loss"] = float(total.detach().float().item())
    return total, loss_dict


def train_one_epoch(
    *,
    variant: str,
    student: StudentModel,
    teacher: TeacherModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    modules: dict[str, nn.Module],
) -> dict[str, float]:
    student.train()
    teacher.eval()
    if "feature_aligner" in modules:
        modules["feature_aligner"].train()
    running = {
        "total_loss": 0.0,
        "seg_loss": 0.0,
        "response_kd_loss": 0.0,
        "boundary_kd_loss": 0.0,
        "feature_kd_loss": 0.0,
        "gate_mean": 0.0,
    }
    n_batches = 0
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            teacher_out = teacher(images)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            student_out = student(images)
            loss, loss_dict = compute_combo_losses(
                variant=variant,
                student_out=student_out,
                teacher_out=teacher_out,
                masks=masks,
                seg_criterion=modules["seg_criterion"],  # type: ignore[arg-type]
                boundary_distiller=modules["boundary_distiller"],  # type: ignore[arg-type]
                feature_aligner=modules["feature_aligner"],  # type: ignore[arg-type]
                error_gate=modules["error_gate"],  # type: ignore[arg-type]
            )
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        for key in running:
            running[key] += loss_dict.get(key, 0.0)
        n_batches += 1
    return {key: value / max(n_batches, 1) for key, value in running.items()}


def run_variant_seed(
    *,
    variant: str,
    seed: int,
    batch_size: int,
    args: argparse.Namespace,
    data: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    start = time.time()
    set_seed(seed)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.init()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    teacher, _ = load_teacher(Path(args.teacher_ckpt), device)
    student = StudentModel(pretrained=True).to(device)
    feature_aligner = DetailFeatureAligner(student_channels=STUDENT_DECODER_DIM, teacher_channels=TEACHER_DECODER_DIM).to(device)
    boundary_distiller = BoundaryProbabilityDistiller(band_width=3).to(device)
    error_gate = ErrorAwareDistillationGate(min_weight=0.05).to(device)
    seg_criterion = BceDiceLoss()

    train_ds = PolypDataset(data["train_images"], data["train_masks"], IMAGE_SIZE, "labeled", mask_threshold=127)
    dev_ds = PolypDataset(data["dev_images"], data["dev_masks"], IMAGE_SIZE, "test", mask_threshold=127)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    dev_loader = DataLoader(dev_ds, batch_size=batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    trainable_modules: list[nn.Module] = [student]
    if VARIANT_FLAGS[variant]["detail"]:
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

    tag = f"{variant}_s{seed}"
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
                    "model": student.state_dict(),
                    "feature_aligner": feature_aligner.state_dict() if VARIANT_FLAGS[variant]["detail"] else None,
                    "dev_metrics": dev_metrics,
                    "config": vars(args),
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
                "kd_finite": int(
                    all(np.isfinite(losses[k]) for k in ["response_kd_loss", "boundary_kd_loss", "feature_kd_loss"])
                ),
                "kd_nonzero": int(any(abs(losses[k]) > 1e-8 for k in ["response_kd_loss", "boundary_kd_loss", "feature_kd_loss"])),
            }
        )
        print(
            f"[{tag}] epoch {epoch}/{args.epochs} loss={losses['total_loss']:.4f} "
            f"seg={losses['seg_loss']:.4f} resp={losses['response_kd_loss']:.4f} "
            f"bkd={losses['boundary_kd_loss']:.4f} fkd={losses['feature_kd_loss']:.4f} "
            f"dev_dice={dev_metrics.get('dice', 0.0):.4f}",
            flush=True,
        )

    best_payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    student.load_state_dict(best_payload["model"])
    if VARIANT_FLAGS[variant]["detail"] and best_payload.get("feature_aligner") is not None:
        feature_aligner.load_state_dict(best_payload["feature_aligner"])

    dev_row: dict[str, Any] = {
        "variant": variant,
        "seed": seed,
        "best_epoch": best_epoch,
        "status": "OK",
        "params_m": count_parameters(student),
        "trainable_params_m": round(count_trainable_parameters(student), 6),
        "teacher_params_m": count_parameters(teacher),
        "param_ratio_to_teacher": round(count_parameters(student) / count_parameters(teacher), 6),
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
    del teacher, student, optimizer, train_loader, dev_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return dev_row, external_rows, train_rows, kd_rows, resource


def summarize(dev_rows: list[dict[str, Any]], ext_rows: list[dict[str, Any]], variants: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant in variants:
        vdev = [r for r in dev_rows if r["variant"] == variant]
        if not vdev:
            continue
        vext = [r for r in ext_rows if r["variant"] == variant]
        ext_by_seed: dict[int, list[float]] = {}
        for row in vext:
            ext_by_seed.setdefault(int(row["seed"]), []).append(float(row.get("dice", 0.0)))
        ext_avgs = [sum(vals) / len(vals) for vals in ext_by_seed.values() if vals]
        rows.append(
            {
                "variant": variant,
                "n_seeds": len(vdev),
                "dev_dice_mean": round(float(np.mean([float(r["dice"]) for r in vdev])), 6),
                "dev_dice_std": round(float(np.std([float(r["dice"]) for r in vdev], ddof=1)), 6) if len(vdev) > 1 else 0.0,
                "dev_bf1_t3_mean": round(float(np.mean([float(r["boundary_f1_t3"]) for r in vdev])), 6),
                "dev_bf1_t3_std": round(float(np.std([float(r["boundary_f1_t3"]) for r in vdev], ddof=1)), 6) if len(vdev) > 1 else 0.0,
                "external_avg_dice_mean": round(float(np.mean(ext_avgs)), 6) if ext_avgs else "",
                "external_avg_dice_std": round(float(np.std(ext_avgs, ddof=1)), 6) if len(ext_avgs) > 1 else 0.0,
            }
        )
    return rows


def write_handoff(out_root: Path, summary_rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    lines = [
        "# Paper 10 Pairwise Combo Ablation Handoff",
        "",
        f"- Output root: `{out_root}`",
        f"- Host: `{socket.gethostname()}`",
        f"- Variants: {', '.join(args.variants)}",
        f"- Seeds: {', '.join(str(s) for s in args.seeds)}",
        f"- Epochs: {args.epochs}; batch_size={args.batch_size}",
        f"- Teacher: `{args.teacher_ckpt}`",
        "",
        "## Quick Summary",
        "",
        "| Variant | Dev Dice | Dev BF1_t3 | External Avg Dice |",
        "|---|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['variant']} | {row['dev_dice_mean']:.4f} +/- {row['dev_dice_std']:.4f} | "
            f"{row['dev_bf1_t3_mean']:.4f} +/- {row['dev_bf1_t3_std']:.4f} | "
            f"{row['external_avg_dice_mean']:.4f} +/- {row['external_avg_dice_std']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Ground Truth Artifacts",
            "",
            "- `eval_dev.csv`",
            "- `eval_external.csv`",
            "- `train_log_summary.csv`",
            "- `kd_loss_breakdown.csv`",
            "- `variant_comparison.csv`",
            "- `resource_usage.csv`",
            "- `PAPER10_COMBO_ABLATION_DONE.json`",
        ]
    )
    (out_root / "handoff.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--teacher-ckpt", default=str(DEFAULT_TEACHER_CKPT))
    parser.add_argument("--variants", nargs="+", default=list(VARIANT_FLAGS), choices=list(VARIANT_FLAGS))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dev-fraction", type=float, default=0.08)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    if not Path(args.teacher_ckpt).exists():
        raise FileNotFoundError(args.teacher_ckpt)
    device = torch.device("cuda:0")
    data = prepare_data(args.dev_fraction)
    config = {
        "run_id": out_root.name,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "host": socket.gethostname(),
        "python": sys.executable,
        "torch": torch.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "teacher_ckpt": str(args.teacher_ckpt),
        "variants": list(args.variants),
        "variant_flags": VARIANT_FLAGS,
        "seeds": list(args.seeds),
        "epochs": args.epochs,
        "image_size": IMAGE_SIZE,
        "data": {
            "n_train": data["n_train"],
            "n_dev": data["n_dev"],
            "external_used": {name: entry["n_used"] for name, entry in data["external"].items()},
        },
    }
    write_json(out_root / "combo_ablation_config.json", config)
    if args.preflight_only:
        write_json(out_root / "PAPER10_COMBO_ABLATION_DONE.json", {"status": "PREFLIGHT_ONLY", "out_root": str(out_root)})
        return 0

    dev_rows: list[dict[str, Any]] = []
    ext_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    kd_rows: list[dict[str, Any]] = []
    resources: list[dict[str, Any]] = []
    total_start = time.time()
    for variant in args.variants:
        for seed in args.seeds:
            print(f"\n=== Running {variant} seed={seed} ===", flush=True)
            dev, ext, train, kd, resource = run_variant_seed(
                variant=variant,
                seed=seed,
                batch_size=args.batch_size,
                args=args,
                data=data,
                device=device,
            )
            dev_rows.append(dev)
            ext_rows.extend(ext)
            train_rows.extend(train)
            kd_rows.extend(kd)
            resources.append(resource)
            write_csv(out_root / "eval_dev.csv", dev_rows)
            write_csv(out_root / "eval_external.csv", ext_rows)
            write_csv(out_root / "train_log_summary.csv", train_rows)
            write_csv(out_root / "kd_loss_breakdown.csv", kd_rows)
            write_csv(out_root / "resource_usage.csv", resources)

    summary_rows = summarize(dev_rows, ext_rows, list(args.variants))
    write_csv(out_root / "variant_comparison.csv", summary_rows)
    done = {
        "status": "DONE",
        "out_root": str(out_root),
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "elapsed_min": round((time.time() - total_start) / 60.0, 3),
        "summary": summary_rows,
        "artifacts": [
            "combo_ablation_config.json",
            "eval_dev.csv",
            "eval_external.csv",
            "train_log_summary.csv",
            "kd_loss_breakdown.csv",
            "resource_usage.csv",
            "variant_comparison.csv",
            "handoff.md",
            "PAPER10_COMBO_ABLATION_DONE.json",
        ],
    }
    write_handoff(out_root, summary_rows, args)
    write_json(out_root / "PAPER10_COMBO_ABLATION_DONE.json", done)
    print(json.dumps(done, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
