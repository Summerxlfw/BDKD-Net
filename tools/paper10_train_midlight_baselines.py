#!/usr/bin/env python3
"""Train Paper 10 lightweight/mid-light baseline models.

The goal is to fill the gap between the 3M MobileNetV2-UNet baseline and the
24M+ classic polyp baselines with reproducible models trained under the same
Paper 10 protocol.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models.mobilenetv2 import mobilenet_v2
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from losses.seg_loss import BceDiceLoss
from scripts.paper10_bdkd_shortpilot import get_file_pairs
from utils.morphology import compute_boundary_band

DATA_ROOT = PROJECT_ROOT / "data" / "paper8_10"
DEFAULT_OUT = PROJECT_ROOT / "runs" / "paper10_midlight_baselines_2026-05-08"
IMG_SIZE = 352
SEEDS = [42, 1888, 2024, 9999, 31415]
DEFAULT_VARIANTS = ["NanoNet-A", "DeepLabV3-MobileNetV3-Large"]
EXTERNAL_DATASETS = {
    "CVC-ColonDB": ("CVC-ColonDB", "colondb", 127),
    "CVC-300": ("CVC-300", "cvc300", 127),
    "ETIS": ("ETIS-LaribPolypDB", "etis", 127),
    "BKAI": ("BKAI-IGH-NeoPolyp", "bkai", 0),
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_params_m(model: nn.Module) -> float:
    return round(sum(p.numel() for p in model.parameters()) / 1e6, 4)


class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SqueezeExcite(nn.Module):
    def __init__(self, ch: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(ch // reduction, 4)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class NanoResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        mid = max(out_ch // 4, 4)
        self.main = nn.Sequential(
            ConvBNAct(in_ch, mid, kernel_size=1, padding=0),
            ConvBNAct(mid, mid),
            nn.Conv2d(mid, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.skip = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch))
        self.se = SqueezeExcite(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.main(x) + self.skip(x), inplace=True)
        return self.se(out)


class NanoNetTorch(nn.Module):
    """PyTorch port of the NanoNet encoder-decoder family.

    The official NanoNet code is TensorFlow/Keras and provides no trained
    weights in the repository. This port keeps the same MobileNetV2 encoder
    family, shallow skip layout, residual decoder, and SE refinement so it can
    be trained under the Paper 10 PyTorch protocol.
    """

    def __init__(self, variant: str) -> None:
        super().__init__()
        if variant == "NanoNet-A":
            width_mult = 0.5
            filters = [32, 64, 128]
            bridge_ch = 192
        elif variant == "NanoNet-B":
            width_mult = 0.35
            filters = [32, 64, 96]
            bridge_ch = 128
        elif variant == "NanoNet-C":
            width_mult = 0.35
            filters = [16, 24, 32]
            bridge_ch = 48
        else:
            raise ValueError(f"unknown NanoNet variant: {variant}")
        self.encoder = mobilenet_v2(weights=None, width_mult=width_mult).features
        enc_ch, skip2_ch, skip1_ch = self._infer_channels()
        self.bridge = NanoResidualBlock(enc_ch, bridge_ch)
        self.skip2 = ConvBNAct(skip2_ch, filters[2], kernel_size=1, padding=0)
        self.dec2 = NanoResidualBlock(bridge_ch + filters[2], filters[2])
        self.skip1 = ConvBNAct(skip1_ch, filters[1], kernel_size=1, padding=0)
        self.dec1 = NanoResidualBlock(filters[2] + filters[1], filters[1])
        self.input_proj = ConvBNAct(3, filters[0], kernel_size=1, padding=0)
        self.dec0 = NanoResidualBlock(filters[1] + filters[0], filters[0])
        self.head = nn.Conv2d(filters[0], 1, 1)

    def _infer_channels(self) -> tuple[int, int, int]:
        with torch.no_grad():
            x = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE)
            s1 = self.encoder[0:2](x)
            s2 = self.encoder[2:4](s1)
            enc = self.encoder[4:7](s2)
        return int(enc.shape[1]), int(s2.shape[1]), int(s1.shape[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.encoder[0:2](x)
        s2 = self.encoder[2:4](s1)
        enc = self.encoder[4:7](s2)
        y = self.bridge(enc)
        y = F.interpolate(y, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        y = self.dec2(torch.cat([y, self.skip2(s2)], dim=1))
        y = F.interpolate(y, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        y = self.dec1(torch.cat([y, self.skip1(s1)], dim=1))
        y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        y = self.dec0(torch.cat([y, self.input_proj(x)], dim=1))
        return self.head(y)


class SegmentationWrapper(nn.Module):
    def __init__(self, model: nn.Module, output_key: str | None = None) -> None:
        super().__init__()
        self.model = model
        self.output_key = output_key

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        if self.output_key is not None:
            out = out[self.output_key]
        return out


def load_filtered_state_dict(model: nn.Module, weight_path: str, *, drop_prefixes: tuple[str, ...]) -> dict[str, Any]:
    raw = torch.load(weight_path, map_location="cpu", weights_only=False)
    state = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
    model_state = model.state_dict()
    kept: dict[str, torch.Tensor] = {}
    dropped: list[str] = []
    mismatched: list[str] = []
    for key, value in state.items():
        key = key.removeprefix("module.")
        if key.startswith(drop_prefixes):
            dropped.append(key)
            continue
        if key not in model_state:
            dropped.append(key)
            continue
        if tuple(value.shape) != tuple(model_state[key].shape):
            mismatched.append(key)
            continue
        kept[key] = value
    missing, unexpected = model.load_state_dict(kept, strict=False)
    return {
        "weight_path": weight_path,
        "loaded_keys": len(kept),
        "dropped_keys": len(dropped),
        "mismatched_keys": len(mismatched),
        "missing_keys": len(missing),
        "unexpected_keys": len(unexpected),
    }


def replace_deeplab_binary_heads(model: nn.Module) -> None:
    classifier_last = model.classifier[-1]
    model.classifier[-1] = nn.Conv2d(classifier_last.in_channels, 1, classifier_last.kernel_size)
    if getattr(model, "aux_classifier", None) is not None:
        aux_last = model.aux_classifier[-1]
        model.aux_classifier[-1] = nn.Conv2d(aux_last.in_channels, 1, aux_last.kernel_size)


def build_model(name: str, args: argparse.Namespace) -> tuple[nn.Module, dict[str, Any]]:
    preload: dict[str, Any] = {"pretrained": "none", "pretrain_note": ""}
    if name in {"NanoNet-A", "NanoNet-B", "NanoNet-C"}:
        preload["pretrain_note"] = (
            "Official NanoNet uses a Keras MobileNetV2 ImageNet encoder, but this PyTorch port "
            "cannot faithfully load the Keras alpha-specific weights; keep this as a port/retrain audit."
        )
        return NanoNetTorch(name), preload
    if name == "DeepLabV3-MobileNetV3-Large":
        if args.deeplab_pretrained_path:
            base = deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=21, aux_loss=True)
            load_report = load_filtered_state_dict(
                base,
                args.deeplab_pretrained_path,
                drop_prefixes=("classifier.4", "aux_classifier.4"),
            )
            replace_deeplab_binary_heads(base)
            preload = {
                "pretrained": "torchvision_coco_voc",
                "pretrain_note": "Loaded torchvision DeepLabV3-MobileNetV3-Large segmentation weights, excluding final 21-class heads.",
                **load_report,
            }
        else:
            base = deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=1)
            preload["pretrain_note"] = "Scratch run: no torchvision segmentation/backbone weights loaded."
        return SegmentationWrapper(base, output_key="out"), preload
    raise ValueError(f"unknown model: {name}")


class PolypDataset(Dataset):
    def __init__(self, images: list[str], masks: list[str], threshold: int = 127) -> None:
        self.images = images
        self.masks = masks
        self.threshold = threshold
        self.transform = transforms.Compose(
            [
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = Image.open(self.images[idx]).convert("RGB")
        mask = Image.open(self.masks[idx]).convert("L")
        image_t = self.transform(image)
        mask_r = transforms.functional.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=transforms.InterpolationMode.NEAREST)
        mask_t = torch.from_numpy((np.array(mask_r) > self.threshold).astype(np.float32)).unsqueeze(0)
        return image_t, mask_t


def prepare_splits(dev_fraction: float) -> dict[str, Any]:
    k_imgs, k_msks = get_file_pairs("kvasir", DATA_ROOT / "Kvasir-SEG")
    c_imgs, c_msks = get_file_pairs("clinicdb", DATA_ROOT / "CVC-ClinicDB")
    if not k_imgs or not c_imgs:
        raise RuntimeError("Kvasir-SEG/CVC-ClinicDB data is missing")
    all_imgs = k_imgs + c_imgs
    all_msks = k_msks + c_msks
    indices = list(range(len(all_imgs)))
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
        external[dataset] = {"images": imgs, "masks": msks, "threshold": threshold}
    return {
        "train_images": [all_imgs[i] for i in train_idx],
        "train_masks": [all_msks[i] for i in train_idx],
        "dev_images": [all_imgs[i] for i in dev_idx],
        "dev_masks": [all_msks[i] for i in dev_idx],
        "external": external,
        "n_train": len(train_idx),
        "n_dev": len(dev_idx),
    }


def compute_fast_metrics(pred: torch.Tensor, target: torch.Tensor, *, include_bf1: bool) -> dict[str, float]:
    pred_bin = (pred.float() > 0.5).float()
    target_bin = (target.float() > 0.5).float()
    intersection = (pred_bin * target_bin).sum()
    pred_sum = pred_bin.sum()
    target_sum = target_bin.sum()
    union = pred_sum + target_sum - intersection
    metrics = {
        "dice": float(((2.0 * intersection + 1e-7) / (pred_sum + target_sum + 1e-7)).item()),
        "iou": float(((intersection + 1e-7) / (union + 1e-7)).item()),
        "mae": float((pred_bin - target_bin).abs().mean().item()),
    }
    if include_bf1:
        pred_boundary = compute_boundary_band(pred_bin, width=1).float()
        target_boundary = compute_boundary_band(target_bin, width=1).float()
        for width in (3, 5, 7):
            pred_support = compute_boundary_band(pred_boundary, width=width).float()
            target_support = compute_boundary_band(target_boundary, width=width).float()
            precision = ((pred_boundary * target_support).sum() + 1e-7) / (pred_boundary.sum() + 1e-7)
            recall = ((target_boundary * pred_support).sum() + 1e-7) / (target_boundary.sum() + 1e-7)
            metrics[f"boundary_f1_t{width}"] = float((2.0 * precision * recall / (precision + recall + 1e-7)).item())
    return metrics


@torch.no_grad()
def evaluate(model: nn.Module, images: list[str], masks: list[str], threshold: int, device: torch.device, *, include_bf1: bool) -> dict[str, float]:
    ds = PolypDataset(images, masks, threshold=threshold)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    model.eval()
    weighted: dict[str, float] = {}
    n_samples = 0
    for image, mask in loader:
        image = image.to(device)
        mask = mask.to(device)
        logits = model(image)
        probs = torch.sigmoid(F.interpolate(logits, size=mask.shape[-2:], mode="bilinear", align_corners=False))
        metrics = compute_fast_metrics(probs.cpu(), mask.cpu(), include_bf1=include_bf1)
        for key, value in metrics.items():
            weighted[key] = weighted.get(key, 0.0) + value
        n_samples += 1
    return {key: value / max(n_samples, 1) for key, value in weighted.items()}


def profile_model(model: nn.Module, device: torch.device) -> dict[str, Any]:
    model.eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    gf = ""
    try:
        from thop import profile

        flops, _ = profile(model, inputs=(dummy,), verbose=False)
        gf = round(float(flops) / 1e9, 4)
    except Exception:
        gf = ""
    if device.type != "cuda":
        return {"params_m": count_params_m(model), "gflops": gf, "latency_ms": "", "fps": "", "peak_mem_mb": ""}
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(50):
            _ = model(dummy)
        end.record()
        torch.cuda.synchronize()
    latency_ms = float(start.elapsed_time(end)) / 50.0
    return {
        "params_m": count_params_m(model),
        "gflops": gf,
        "latency_ms": round(latency_ms, 4),
        "fps": round(1000.0 / latency_ms, 4) if latency_ms > 0 else "",
        "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 1e6, 4),
    }


def train_one(variant: str, seed: int, data: dict[str, Any], args: argparse.Namespace, device: torch.device) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    set_seed(seed)
    model, preload = build_model(variant, args)
    model = model.to(device)
    criterion = BceDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    train_ds = PolypDataset(data["train_images"], data["train_masks"], threshold=127)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    best_dice = -1.0
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    train_rows: list[dict[str, Any]] = []
    ckpt_dir = Path(args.out_root) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{variant}_s{seed}_best.pth"
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        n_batches = 0
        for image, mask in train_loader:
            image = image.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits = model(image)
                logits = F.interpolate(logits, size=mask.shape[-2:], mode="bilinear", align_corners=False)
                loss = criterion(logits.float(), mask.float())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach().item())
            n_batches += 1
        scheduler.step()
        dev_metrics = evaluate(model, data["dev_images"], data["dev_masks"], 127, device, include_bf1=args.include_bf1)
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
                    "model": model.state_dict(),
                    "dev_metrics": dev_metrics,
                    "config": vars(args),
                    "preload": preload,
                },
                ckpt_path,
            )
        row = {
            "variant": variant,
            "seed": seed,
            "epoch": epoch,
            "loss": round(running / max(n_batches, 1), 6),
            "lr": scheduler.get_last_lr()[0],
            "is_best": int(is_best),
        }
        row.update({f"dev_{key}": round(value, 6) for key, value in dev_metrics.items()})
        train_rows.append(row)
        print(f"[{variant} s{seed}] epoch {epoch}/{args.epochs} loss={row['loss']:.4f} dev_dice={dev_metrics.get('dice', 0.0):.4f}", flush=True)

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])
    profile = profile_model(model, device)
    dev_row: dict[str, Any] = {
        "variant": variant,
        "seed": seed,
        "status": "OK",
        "best_epoch": best_epoch,
        "n_train": len(data["train_images"]),
        "n_dev": len(data["dev_images"]),
        "checkpoint": str(ckpt_path),
        "pretrained": preload.get("pretrained", "none"),
        "pretrain_note": preload.get("pretrain_note", ""),
    }
    for key in ("loaded_keys", "dropped_keys", "mismatched_keys", "missing_keys", "unexpected_keys"):
        if key in preload:
            dev_row[f"pretrain_{key}"] = preload[key]
    dev_row.update(profile)
    dev_row.update({key: round(value, 6) for key, value in best_metrics.items()})

    ext_rows: list[dict[str, Any]] = []
    for dataset, entry in data["external"].items():
        metrics = evaluate(model, entry["images"], entry["masks"], entry["threshold"], device, include_bf1=False)
        row: dict[str, Any] = {
            "variant": variant,
            "seed": seed,
            "dataset": dataset,
            "n_samples": len(entry["images"]),
            "mask_threshold": entry["threshold"],
        }
        row.update({key: round(value, 6) for key, value in metrics.items()})
        ext_rows.append(row)
        print(f"[{variant} s{seed}] external {dataset}: dice={metrics.get('dice', 0.0):.4f}", flush=True)

    resource = {
        "variant": variant,
        "seed": seed,
        "elapsed_min": round((time.time() - started) / 60.0, 4),
        **profile,
        "pretrained": preload.get("pretrained", "none"),
    }
    del model, optimizer, train_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return dev_row, ext_rows, train_rows, resource


def summarize(dev_rows: list[dict[str, Any]], ext_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant in sorted({row["variant"] for row in dev_rows}):
        vdev = [row for row in dev_rows if row["variant"] == variant]
        vext = [row for row in ext_rows if row["variant"] == variant]
        ext_by_seed: dict[int, list[float]] = {}
        for row in vext:
            ext_by_seed.setdefault(int(row["seed"]), []).append(float(row.get("dice", 0.0)))
        ext_avgs = [sum(vals) / len(vals) for vals in ext_by_seed.values() if vals]
        dice_vals = [float(row["dice"]) for row in vdev]
        bf1_vals = [float(row.get("boundary_f1_t3", 0.0)) for row in vdev if row.get("boundary_f1_t3") not in {"", None}]
        rows.append(
            {
                "variant": variant,
                "n_seeds": len(vdev),
                "params_m": round(float(np.mean([float(row["params_m"]) for row in vdev])), 4),
                "gflops": round(float(np.mean([float(row["gflops"]) for row in vdev if row.get("gflops") != ""])), 4)
                if any(row.get("gflops") != "" for row in vdev)
                else "",
                "fps": round(float(np.mean([float(row["fps"]) for row in vdev if row.get("fps") != ""])), 4)
                if any(row.get("fps") != "" for row in vdev)
                else "",
                "dev_dice_mean": round(float(np.mean(dice_vals)), 6),
                "dev_dice_std": round(float(np.std(dice_vals, ddof=1)), 6) if len(dice_vals) > 1 else 0.0,
                "dev_bf1_t3_mean": round(float(np.mean(bf1_vals)), 6) if bf1_vals else "",
                "external_avg_dice_mean": round(float(np.mean(ext_avgs)), 6) if ext_avgs else "",
                "external_avg_dice_std": round(float(np.std(ext_avgs, ddof=1)), 6) if len(ext_avgs) > 1 else 0.0,
            }
        )
    return rows


def write_handoff(out_root: Path, summary_rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    lines = [
        "# Paper 10 Mid-Light Baselines Handoff",
        "",
        f"- Output root: `{out_root}`",
        f"- Variants: {', '.join(args.variants)}",
        f"- Seeds: {', '.join(str(seed) for seed in args.seeds)}",
        f"- Epochs: {args.epochs}",
        "",
        "## Summary",
        "",
        "| Method | Params | GFLOPs | FPS | Dev Dice | Dev BF1_t3 | External Avg Dice |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['variant']} | {row['params_m']} | {row['gflops']} | {row['fps']} | "
            f"{row['dev_dice_mean']} | {row['dev_bf1_t3_mean']} | {row['external_avg_dice_mean']} |"
        )
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "- `eval_dev.csv`",
            "- `eval_external.csv`",
            "- `train_log_summary.csv`",
            "- `resource_usage.csv`",
            "- `variant_comparison.csv`",
            "- `pretraining_audit.csv`",
            "- `PAPER10_MIDLIGHT_BASELINES_DONE.json`",
        ]
    )
    (out_root / "handoff.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default=str(DEFAULT_OUT))
    parser.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dev-fraction", type=float, default=0.08)
    parser.add_argument("--include-bf1", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--deeplab-pretrained-path", default="")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this baseline pass.")
    device = torch.device("cuda:0")
    data = prepare_splits(args.dev_fraction)
    audit_rows = [
        {
            "candidate": "NanoNet",
            "repo": "https://github.com/DebeshJha/NanoNet",
            "status": "RUN_AS_PYTORCH_PORT",
            "reason": "Official code is TensorFlow and has no trained weights in repo; PyTorch port keeps MobileNetV2 encoder/residual decoder/SE layout.",
        },
        {
            "candidate": "MetaPolyp",
            "repo": "https://github.com/huyquoctrinh/MetaPolyp-CBMS2023",
            "status": "AUDIT_ONLY",
            "reason": "Official code is TensorFlow/keras-cv-attention-models, no trained weights in repo, and server env lacks TensorFlow stack.",
        },
        {
            "candidate": "PolypSeg+",
            "repo": "https://github.com/szuzzb/polypsegplus",
            "status": "AUDIT_ONLY",
            "reason": "Repository exposes modules only; no complete train/eval entrypoint or trained weights.",
        },
        {
            "candidate": "DeepLabV3-MobileNetV3-Large",
            "repo": "torchvision",
            "status": "RUN_AS_MIDLIGHT_FALLBACK",
            "reason": "Standard mid-light segmentation baseline to fill the 5M-15M parameter gap when MetaPolyp/PolypSeg+ are not reproducible.",
        },
    ]
    write_csv(out_root / "reproducibility_audit.csv", audit_rows)
    write_json(
        out_root / "midlight_config.json",
        {
            "variants": args.variants,
            "seeds": args.seeds,
            "epochs": args.epochs,
            "deeplab_pretrained_path": args.deeplab_pretrained_path,
            "image_size": IMG_SIZE,
            "n_train": data["n_train"],
            "n_dev": data["n_dev"],
            "audit": audit_rows,
        },
    )
    if args.preflight_only:
        pretrain_rows: list[dict[str, Any]] = []
        for variant in args.variants:
            model, preload = build_model(variant, args)
            pretrain_rows.append({"variant": variant, **preload})
            model = model.to(device)
            profile = profile_model(model, device)
            print(json.dumps({"variant": variant, **profile, **preload}, indent=2), flush=True)
            del model
        write_csv(out_root / "pretraining_audit.csv", pretrain_rows)
        write_json(out_root / "PAPER10_MIDLIGHT_BASELINES_DONE.json", {"status": "PREFLIGHT_ONLY"})
        return 0

    dev_rows: list[dict[str, Any]] = []
    ext_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    resource_rows: list[dict[str, Any]] = []
    started = time.time()
    for variant in args.variants:
        for seed in args.seeds:
            print(f"\n=== Running {variant} seed={seed} ===", flush=True)
            dev, ext, train, resource = train_one(variant, seed, data, args, device)
            dev_rows.append(dev)
            ext_rows.extend(ext)
            train_rows.extend(train)
            resource_rows.append(resource)
            write_csv(out_root / "eval_dev.csv", dev_rows)
            write_csv(out_root / "eval_external.csv", ext_rows)
            write_csv(out_root / "train_log_summary.csv", train_rows)
            write_csv(out_root / "resource_usage.csv", resource_rows)

    pretrain_rows = []
    for row in dev_rows:
        pretrain_rows.append(
            {
                key: row.get(key, "")
                for key in (
                    "variant",
                    "seed",
                    "pretrained",
                    "pretrain_note",
                    "pretrain_loaded_keys",
                    "pretrain_dropped_keys",
                    "pretrain_mismatched_keys",
                    "pretrain_missing_keys",
                    "pretrain_unexpected_keys",
                )
            }
        )
    write_csv(out_root / "pretraining_audit.csv", pretrain_rows)
    summary_rows = summarize(dev_rows, ext_rows)
    write_csv(out_root / "variant_comparison.csv", summary_rows)
    write_handoff(out_root, summary_rows, args)
    done = {
        "status": "DONE",
        "out_root": str(out_root),
        "elapsed_min": round((time.time() - started) / 60.0, 4),
        "summary": summary_rows,
        "audit": audit_rows,
    }
    write_json(out_root / "PAPER10_MIDLIGHT_BASELINES_DONE.json", done)
    print(json.dumps(done, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
