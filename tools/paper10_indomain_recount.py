"""Paper 10 in-domain dev recount split by source dataset.

This script reconstructs the frozen Paper 10 train/dev split from
Kvasir-SEG + CVC-ClinicDB, then reports the dev subset separately for each
source dataset. It avoids evaluating BDKD on the full in-domain datasets,
which would mix training samples into a paper table.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.paper10_bdkd_shortpilot import StudentModel, get_file_pairs
from utils.morphology import compute_boundary_band
from utils.paper8_10_infra import compute_binary_segmentation_metrics

DATA_ROOT = PROJECT_ROOT / "data" / "paper8_10"
DEFAULT_CKPT_DIR = PROJECT_ROOT / "checkpoints"
DEFAULT_OUT = PROJECT_ROOT / "runs" / "paper10_indomain_recount_2026-05-07"
VARIANTS = [
    "Student_scratch",
    "Student_response_KD",
    "Student_boundary_KD",
    "Student_detail_KD",
    "Student_BDKD_full",
]
DATASETS = {
    "Kvasir-SEG-dev": ("kvasir", DATA_ROOT / "Kvasir-SEG", 127),
    "CVC-ClinicDB-dev": ("clinicdb", DATA_ROOT / "CVC-ClinicDB", 127),
}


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


class ImageMaskDataset(Dataset):
    def __init__(self, images: list[str], masks: list[str], mask_threshold: int, size: int = 352) -> None:
        self.images = images
        self.masks = masks
        self.mask_threshold = mask_threshold
        self.transform = transforms.Compose(
            [
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str, tuple[int, int]]:
        image = Image.open(self.images[idx]).convert("RGB")
        mask = Image.open(self.masks[idx]).convert("L")
        orig_size = mask.size[::-1]
        image_t = self.transform(image)
        mask_eval = transforms.functional.resize(mask, (352, 352), interpolation=transforms.InterpolationMode.NEAREST)
        mask_np = np.array(mask_eval)
        mask_bin = (mask_np > self.mask_threshold).astype(np.float32)
        mask_t = torch.from_numpy(mask_bin).unsqueeze(0)
        return image_t, mask_t, Path(self.images[idx]).stem, orig_size


def reconstruct_dev_split(dev_fraction: float) -> dict[str, dict[str, Any]]:
    all_imgs: list[str] = []
    all_msks: list[str] = []
    all_sources: list[str] = []
    for source_name, (ds_key, ds_root, threshold) in DATASETS.items():
        imgs, msks = get_file_pairs(ds_key, ds_root)
        if not imgs or not msks:
            raise RuntimeError(f"Missing dataset files for {source_name}: {ds_root}")
        all_imgs.extend(imgs)
        all_msks.extend(msks)
        all_sources.extend([source_name] * len(imgs))

    indices = list(range(len(all_imgs)))
    random.Random(42).shuffle(indices)
    dev_size = max(1, int(round(len(indices) * dev_fraction)))
    dev_idx = indices[:dev_size]

    split: dict[str, dict[str, Any]] = {}
    for source_name, (_, _, threshold) in DATASETS.items():
        selected = [i for i in dev_idx if all_sources[i] == source_name]
        split[source_name] = {
            "images": [all_imgs[i] for i in selected],
            "masks": [all_msks[i] for i in selected],
            "threshold": threshold,
            "n_total_source": all_sources.count(source_name),
            "n_dev": len(selected),
        }
    return split


def _single_channel_binary(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 3:
        x = x.unsqueeze(1)
    if x.ndim != 4 or x.shape[1] != 1:
        raise ValueError(f"expected (B,1,H,W), got {tuple(x.shape)}")
    return (x.float() > 0.5).float()


def compute_fast_metrics(pred: torch.Tensor, target: torch.Tensor, *, include_bf1: bool = False) -> dict[str, float]:
    """Dice/IoU/MAE/BF1 without surface distances.

    Surface distances call torch.cdist over boundary pixels and are too slow for
    this quick in-domain recount. Use --full-surface when HD95/ASSD are needed.
    """
    pred_bin = _single_channel_binary(pred)
    target_bin = _single_channel_binary(target)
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
def evaluate_student_ckpt(
    ckpt_path: Path,
    split: dict[str, dict[str, Any]],
    device: torch.device,
    *,
    full_surface: bool,
    include_bf1: bool,
) -> list[dict[str, Any]]:
    match = re.match(r"(?P<variant>Student_.+)_s(?P<seed>\d+)_best\.pth", ckpt_path.name)
    if not match:
        return []
    variant = match.group("variant")
    seed = int(match.group("seed"))
    model = StudentModel(pretrained=False).to(device)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])
    model.eval()

    rows: list[dict[str, Any]] = []
    for dataset, entry in split.items():
        ds = ImageMaskDataset(entry["images"], entry["masks"], mask_threshold=entry["threshold"])
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
        weighted: dict[str, float] = {}
        n_samples = 0
        for image_t, mask_t, _, orig_size in loader:
            image_t = image_t.to(device)
            mask_t = mask_t.to(device)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                out = model(image_t)
                pred = torch.sigmoid(out["logits"])
            if full_surface:
                orig_h = int(orig_size[0].item())
                orig_w = int(orig_size[1].item())
                pred = F.interpolate(pred.float(), size=(orig_h, orig_w), mode="bilinear", align_corners=False)
                mask_full = F.interpolate(mask_t.float(), size=(orig_h, orig_w), mode="nearest")
                metrics = compute_binary_segmentation_metrics(pred.cpu(), mask_full.cpu())
            else:
                pred = F.interpolate(pred.float(), size=mask_t.shape[-2:], mode="bilinear", align_corners=False)
                metrics = compute_fast_metrics(pred.cpu(), mask_t.cpu(), include_bf1=include_bf1)
            for key, value in metrics.items():
                weighted[key] = weighted.get(key, 0.0) + float(value)
            n_samples += 1
        avg = {key: value / max(n_samples, 1) for key, value in weighted.items()}
        rows.append(
            {
                "method": variant,
                "seed": seed,
                "dataset": dataset,
                "split": "frozen_dev_by_source",
                "n_samples": n_samples,
                **avg,
            }
        )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rows


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metrics = ["dice", "iou", "mae", "boundary_f1_t3", "boundary_f1_t5", "boundary_f1_t7", "hd95_px", "assd_px"]
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((str(row["method"]), str(row["dataset"])), []).append(row)
    out: list[dict[str, Any]] = []
    for (method, dataset), group in sorted(groups.items()):
        summary: dict[str, Any] = {
            "method": method,
            "dataset": dataset,
            "split": "frozen_dev_by_source",
            "n_seeds": len({row.get("seed") for row in group if row.get("seed") != ""}),
            "n_samples_per_seed": group[0].get("n_samples", ""),
        }
        for metric in metrics:
            values = [float(row[metric]) for row in group if metric in row and row[metric] != ""]
            if values:
                summary[f"{metric}_mean"] = float(np.mean(values))
                summary[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        out.append(summary)
    return out


def evaluate_baselines(
    split: dict[str, dict[str, Any]],
    methods: list[str],
    output_dir: Path,
    *,
    full_surface: bool,
    include_bf1: bool,
) -> list[dict[str, Any]]:
    try:
        from tools.eval_external_baselines import LOADERS, predict
    except Exception as exc:
        return [
            {
                "method": "baseline_import",
                "dataset": "",
                "split": "frozen_dev_by_source",
                "status": "IMPORT_BLOCKED",
                "reason": str(exc),
            }
        ]

    rows: list[dict[str, Any]] = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for method in methods:
        if method not in LOADERS:
            rows.append({"method": method, "dataset": "", "status": "NO_LOADER"})
            continue
        model = LOADERS[method]().to(device)
        model.eval()
        n_params = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
        for dataset, entry in split.items():
            ds = ImageMaskDataset(entry["images"], entry["masks"], mask_threshold=entry["threshold"])
            loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
            weighted: dict[str, float] = {}
            n_samples = 0
            for image_t, mask_t, _, orig_size in loader:
                image_single = image_t[0].to(device)
                if full_surface:
                    orig_h = int(orig_size[0].item())
                    orig_w = int(orig_size[1].item())
                    pred = predict(model, method, image_single, (orig_h, orig_w)).cpu()
                    mask_full = F.interpolate(mask_t.float(), size=(orig_h, orig_w), mode="nearest")
                    metrics = compute_binary_segmentation_metrics(pred, mask_full)
                else:
                    pred = predict(model, method, image_single, (352, 352)).cpu()
                    metrics = compute_fast_metrics(pred, mask_t.float(), include_bf1=include_bf1)
                for key, value in metrics.items():
                    weighted[key] = weighted.get(key, 0.0) + float(value)
                n_samples += 1
            avg = {key: value / max(n_samples, 1) for key, value in weighted.items()}
            rows.append(
                {
                    "method": method,
                    "dataset": dataset,
                    "split": "frozen_dev_by_source",
                    "n_samples": n_samples,
                    "params_m": n_params,
                    "status": "OK",
                    **avg,
                }
            )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 10 in-domain dev recount")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--dev-fraction", type=float, default=0.10)
    parser.add_argument("--variants", nargs="+", default=VARIANTS)
    parser.add_argument("--eval-baselines", action="store_true")
    parser.add_argument("--baseline-methods", nargs="+", default=["Polyp-PVT", "PraNet", "CFANet", "SANet"])
    parser.add_argument("--include-bf1", action="store_true", help="Also compute BF1; slower.")
    parser.add_argument("--full-surface", action="store_true", help="Also compute HD95/ASSD; slow on full dev.")
    args = parser.parse_args()

    os.environ.pop("LD_LIBRARY_PATH", None)
    os.environ["HF_HUB_OFFLINE"] = "1"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split = reconstruct_dev_split(args.dev_fraction)
    split_rows = [
        {
            "dataset": dataset,
            "n_total_source": entry["n_total_source"],
            "n_dev": entry["n_dev"],
            "threshold": entry["threshold"],
        }
        for dataset, entry in split.items()
    ]
    write_csv(args.output_dir / "paper10_indomain_dev_split.csv", split_rows)

    seed_rows: list[dict[str, Any]] = []
    for ckpt in sorted(args.ckpt_dir.glob("Student_*_best.pth")):
        variant = ckpt.name.rsplit("_s", 1)[0]
        if variant not in args.variants:
            continue
        seed_rows.extend(
            evaluate_student_ckpt(ckpt, split, device, full_surface=args.full_surface, include_bf1=args.include_bf1)
        )
    write_csv(args.output_dir / "paper10_indomain_dev_by_seed.csv", seed_rows)
    write_csv(args.output_dir / "paper10_indomain_dev_summary.csv", summarize(seed_rows))

    baseline_rows: list[dict[str, Any]] = []
    if args.eval_baselines:
        baseline_rows = evaluate_baselines(
            split,
            args.baseline_methods,
            args.output_dir,
            full_surface=args.full_surface,
            include_bf1=args.include_bf1,
        )
        write_csv(args.output_dir / "paper10_indomain_baselines.csv", baseline_rows)

    done = {
        "status": "DONE",
        "output_dir": str(args.output_dir),
        "dev_fraction": args.dev_fraction,
        "device": str(device),
        "split": split_rows,
        "student_rows": len(seed_rows),
        "baseline_rows": len(baseline_rows),
        "include_bf1": bool(args.include_bf1),
        "full_surface": bool(args.full_surface),
        "claim_policy": "Use these as frozen dev-by-source results only; do not report full Kvasir/ClinicDB train-pool scores as test results.",
    }
    write_json(args.output_dir / "PAPER10_INDOMAIN_RECOUNT_DONE.json", done)
    (args.output_dir / "handoff.md").write_text(
        "\n".join(
            [
                "# Paper 10 In-Domain Dev Recount",
                "",
                f"Status: {done['status']}",
                f"Output: `{args.output_dir}`",
                "",
                "Files:",
                "- `paper10_indomain_dev_split.csv`",
                "- `paper10_indomain_dev_by_seed.csv`",
                "- `paper10_indomain_dev_summary.csv`",
                "- `paper10_indomain_baselines.csv` if `--eval-baselines` was used",
                "- `PAPER10_INDOMAIN_RECOUNT_DONE.json`",
                "",
                "Policy: report Kvasir-SEG and CVC-ClinicDB as frozen dev-by-source results, not full in-domain test scores.",
                "",
            ]
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
