#!/usr/bin/env python3
"""Train extra same-budget lightweight baselines for Paper 10.

Runs UNet-small and ResUNet-small on the frozen Paper 10 data protocol:
Kvasir-SEG + CVC-ClinicDB train/dev split, 352px, 30 epochs, 5 seeds.

The output is CSV-first and intentionally computes fast Dice/IoU/MAE/BF1 at
352px. Surface distances are excluded to keep this supplemental baseline pass
bounded.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from losses.seg_loss import BceDiceLoss
from scripts.paper10_bdkd_shortpilot import get_file_pairs
from utils.morphology import compute_boundary_band

DATA_ROOT = PROJECT_ROOT / "data" / "paper8_10"
DEFAULT_OUT = PROJECT_ROOT / "runs" / "paper10_extra_lightweight_baselines_2026-05-08"
IMG_SIZE = 352
SEEDS = [42, 1888, 2024, 9999, 31415]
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
        for row in rows:
            writer.writerow(row)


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


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, residual: bool = False) -> None:
        super().__init__()
        self.residual = residual and in_ch == out_ch
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        if self.residual:
            out = out + x
        return self.act(out)


class UNetSmall(nn.Module):
    def __init__(self, base: int = 24, residual: bool = False) -> None:
        super().__init__()
        self.e1 = ConvBlock(3, base, residual=False)
        self.e2 = ConvBlock(base, base * 2, residual=residual)
        self.e3 = ConvBlock(base * 2, base * 4, residual=residual)
        self.e4 = ConvBlock(base * 4, base * 8, residual=residual)
        self.bottleneck = ConvBlock(base * 8, base * 16, residual=residual)
        self.d4 = ConvBlock(base * 16 + base * 8, base * 8, residual=residual)
        self.d3 = ConvBlock(base * 8 + base * 4, base * 4, residual=residual)
        self.d2 = ConvBlock(base * 4 + base * 2, base * 2, residual=residual)
        self.d1 = ConvBlock(base * 2 + base, base, residual=residual)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.e4(F.max_pool2d(e3, 2))
        b = self.bottleneck(F.max_pool2d(e4, 2))
        d4 = F.interpolate(b, size=e4.shape[-2:], mode="bilinear", align_corners=False)
        d4 = self.d4(torch.cat([d4, e4], dim=1))
        d3 = F.interpolate(d4, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.d3(torch.cat([d3, e3], dim=1))
        d2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.d2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.d1(torch.cat([d1, e1], dim=1))
        return self.head(d1)


def build_model(name: str) -> nn.Module:
    if name == "UNet-small":
        return UNetSmall(base=24, residual=False)
    if name == "ResUNet-small":
        return UNetSmall(base=24, residual=True)
    raise ValueError(f"unknown model: {name}")


class PolypTrainDataset(Dataset):
    def __init__(self, images: list[str], masks: list[str]) -> None:
        self.images = images
        self.masks = masks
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
        mask_t = torch.from_numpy((np.array(mask_r) > 127).astype(np.float32)).unsqueeze(0)
        return image_t, mask_t


class PolypEvalDataset(Dataset):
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
    }


def compute_fast_metrics(pred: torch.Tensor, target: torch.Tensor, *, include_bf1: bool = False) -> dict[str, float]:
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
def evaluate(
    model: nn.Module,
    images: list[str],
    masks: list[str],
    threshold: int,
    device: torch.device,
    *,
    include_bf1: bool = False,
) -> dict[str, float]:
    ds = PolypEvalDataset(images, masks, threshold=threshold)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    model.eval()
    weighted: dict[str, float] = {}
    n_samples = 0
    for image_t, mask_t in loader:
        image_t = image_t.to(device)
        mask_t = mask_t.to(device)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            logits = model(image_t)
            pred = torch.sigmoid(logits)
        pred = F.interpolate(pred.float(), size=mask_t.shape[-2:], mode="bilinear", align_corners=False)
        batch = compute_fast_metrics(pred.cpu(), mask_t.cpu(), include_bf1=include_bf1)
        for key, value in batch.items():
            weighted[key] = weighted.get(key, 0.0) + float(value)
        n_samples += 1
    out = {key: value / max(n_samples, 1) for key, value in weighted.items()}
    out["n_samples"] = n_samples
    return out


def train_one(args: argparse.Namespace, model_name: str, seed: int, splits: dict[str, Any], device: torch.device) -> dict[str, Any]:
    set_seed(seed)
    model = build_model(model_name).to(device)
    criterion = BceDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_ds = PolypTrainDataset(splits["train_images"], splits["train_masks"])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    best_dice = -1.0
    best_state = None
    start = time.time()
    train_rows: list[dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_total = 0.0
        n_batches = 0
        for image_t, mask_t in train_loader:
            image_t = image_t.to(device)
            mask_t = mask_t.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits = model(image_t)
                loss = criterion(logits.float(), mask_t.float())
            loss.backward()
            optimizer.step()
            loss_total += float(loss.detach().item())
            n_batches += 1
        dev = evaluate(model, splits["dev_images"], splits["dev_masks"], 127, device, include_bf1=args.include_bf1)
        is_best = dev["dice"] > best_dice
        if is_best:
            best_dice = dev["dice"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        train_rows.append(
            {
                "model": model_name,
                "seed": seed,
                "epoch": epoch,
                "loss": loss_total / max(n_batches, 1),
                "dev_dice": dev["dice"],
                "dev_boundary_f1_t3": dev.get("boundary_f1_t3", ""),
                "is_best": int(is_best),
            }
        )
        print(f"[{model_name} s{seed}] epoch {epoch}/{args.epochs} loss={loss_total/max(n_batches,1):.4f} dev_dice={dev['dice']:.4f}", flush=True)
    ckpt_dir = Path(args.output_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{model_name.replace('-', '_').lower()}_s{seed}_best.pth"
    torch.save({"model": best_state, "model_name": model_name, "seed": seed, "best_dev_dice": best_dice}, ckpt_path)
    model.load_state_dict(best_state)
    dev = evaluate(model, splits["dev_images"], splits["dev_masks"], 127, device, include_bf1=args.include_bf1)
    dev_row = {"model": model_name, "seed": seed, "dataset": "Kvasir+ClinicDB-dev", "split": "dev", "params_m": count_params_m(model), **dev}
    external_rows = []
    for dataset, entry in splits["external"].items():
        m = evaluate(model, entry["images"], entry["masks"], entry["threshold"], device, include_bf1=args.include_bf1)
        external_rows.append({"model": model_name, "seed": seed, "dataset": dataset, "split": "external", "params_m": count_params_m(model), **m})
    write_csv(Path(args.output_dir) / f"train_log_{model_name}_s{seed}.csv", train_rows)
    resource = {
        "model": model_name,
        "seed": seed,
        "params_m": count_params_m(model),
        "best_dev_dice": best_dice,
        "elapsed_s": round(time.time() - start, 2),
        "checkpoint": str(ckpt_path),
    }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"dev": dev_row, "external": external_rows, "resource": resource}


def summarize(rows: list[dict[str, Any]], group_keys: list[str]) -> list[dict[str, Any]]:
    metrics = ["dice", "iou", "mae", "boundary_f1_t3", "boundary_f1_t5", "boundary_f1_t7"]
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in group_keys), []).append(row)
    out = []
    for key, group in sorted(groups.items()):
        item = {k: v for k, v in zip(group_keys, key)}
        item["n_seeds"] = len({row["seed"] for row in group})
        item["params_m"] = group[0].get("params_m", "")
        for metric in metrics:
            values = [float(row[metric]) for row in group if metric in row and row[metric] != ""]
            if values:
                item[f"{metric}_mean"] = float(np.mean(values))
                item[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        out.append(item)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train extra Paper 10 lightweight baselines")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--models", nargs="+", default=["UNet-small", "ResUNet-small"])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dev-fraction", type=float, default=0.10)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--include-bf1", action="store_true", help="Also compute BF1; slower.")
    args = parser.parse_args()

    os.environ.pop("LD_LIBRARY_PATH", None)
    os.environ["HF_HUB_OFFLINE"] = "1"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = prepare_splits(args.dev_fraction)
    all_dev: list[dict[str, Any]] = []
    all_external: list[dict[str, Any]] = []
    resources: list[dict[str, Any]] = []
    for model_name in args.models:
        probe = build_model(model_name)
        params_m = count_params_m(probe)
        del probe
        print(f"=== {model_name}: params={params_m}M ===", flush=True)
        for seed in args.seeds:
            result = train_one(args, model_name, seed, splits, device)
            all_dev.append(result["dev"])
            all_external.extend(result["external"])
            resources.append(result["resource"])
            write_csv(args.output_dir / "extra_lightweight_dev.csv", all_dev)
            write_csv(args.output_dir / "extra_lightweight_external.csv", all_external)
            write_csv(args.output_dir / "extra_lightweight_resource.csv", resources)
            write_csv(args.output_dir / "extra_lightweight_dev_summary.csv", summarize(all_dev, ["model", "dataset"]))
            write_csv(args.output_dir / "extra_lightweight_external_summary.csv", summarize(all_external, ["model", "dataset"]))
    done = {
        "status": "DONE",
        "output_dir": str(args.output_dir),
        "models": args.models,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "dev_rows": len(all_dev),
        "external_rows": len(all_external),
        "include_bf1": bool(args.include_bf1),
    }
    write_json(args.output_dir / "PAPER10_EXTRA_LIGHTWEIGHT_BASELINES_DONE.json", done)
    (args.output_dir / "handoff.md").write_text(
        "# Paper 10 Extra Lightweight Baselines\n\n"
        "Status: DONE\n\n"
        "Outputs: `extra_lightweight_*csv` and `PAPER10_EXTRA_LIGHTWEIGHT_BASELINES_DONE.json`.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
