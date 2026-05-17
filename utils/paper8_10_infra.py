"""Shared pilot infrastructure for Papers 8-10."""

from __future__ import annotations

import csv
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from utils.morphology import compute_boundary_band, compute_polyp_area_fraction


def count_trainable_parameters(model: torch.nn.Module) -> float:
    """Return trainable parameters in millions for CSV tables."""
    return round(sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6, 6)


def build_frozen_split_manifest(
    sample_ids: list[str],
    *,
    seed: int,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> list[dict[str, str | int]]:
    """Create a deterministic split manifest without touching dataset files."""
    if not sample_ids:
        raise ValueError("sample_ids must not be empty.")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("sample_ids must be unique.")
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1).")
    if not 0.0 <= test_fraction < 1.0:
        raise ValueError("test_fraction must be in [0, 1).")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("val_fraction + test_fraction must be < 1.")

    shuffled = list(sample_ids)
    random.Random(seed).shuffle(shuffled)
    n_total = len(shuffled)
    n_test = max(1, int(round(n_total * test_fraction))) if test_fraction > 0 else 0
    n_val = max(1, int(round(n_total * val_fraction))) if val_fraction > 0 else 0
    if n_val + n_test >= n_total:
        raise ValueError("Not enough samples for requested val/test fractions.")

    split_by_id: dict[str, str] = {}
    for sample_id in shuffled[:n_test]:
        split_by_id[sample_id] = "test"
    for sample_id in shuffled[n_test : n_test + n_val]:
        split_by_id[sample_id] = "val"
    for sample_id in shuffled[n_test + n_val :]:
        split_by_id[sample_id] = "train"

    return [
        {
            "sample_id": sample_id,
            "split": split_by_id[sample_id],
            "seed": int(seed),
        }
        for sample_id in sorted(sample_ids)
    ]


def write_result_csv(path: str | Path, rows: list[Mapping[str, Any]]) -> None:
    """Write heterogeneous result rows with a stable union header."""
    if not rows:
        raise ValueError("rows must not be empty.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row))


def _single_channel_binary(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(1)
    if tensor.ndim != 4 or tensor.shape[1] != 1:
        raise ValueError(f"{name} must have shape (B, 1, H, W), got {tensor.shape}.")
    return (tensor.float() > 0.5).float()


def _surface_points(mask: torch.Tensor) -> torch.Tensor:
    boundary = compute_boundary_band(mask, width=1).bool()[0, 0]
    return boundary.nonzero(as_tuple=False).float()


def _surface_distances_px(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    distances: list[torch.Tensor] = []
    for p, t in zip(pred, target):
        p_pts = _surface_points(p.unsqueeze(0))
        t_pts = _surface_points(t.unsqueeze(0))
        if p_pts.numel() == 0 and t_pts.numel() == 0:
            distances.append(torch.zeros(1, device=pred.device))
            continue
        if p_pts.numel() == 0 or t_pts.numel() == 0:
            h, w = p.shape[-2:]
            distances.append(torch.full((1,), float(max(h, w)), device=pred.device))
            continue
        cdist = torch.cdist(p_pts.to(pred.device), t_pts.to(pred.device))
        distances.append(torch.cat([cdist.min(dim=1).values, cdist.min(dim=0).values]))
    return torch.cat(distances)


def compute_binary_segmentation_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    trimap_widths: tuple[int, ...] = (3, 5, 7),
) -> dict[str, float]:
    """Compute CSV-first binary segmentation metrics for pilot readouts."""
    pred_bin = _single_channel_binary(pred, "pred")
    target_bin = _single_channel_binary(target, "target")
    if pred_bin.shape != target_bin.shape:
        raise ValueError("pred and target must have matching shapes.")

    intersection = (pred_bin * target_bin).sum()
    pred_sum = pred_bin.sum()
    target_sum = target_bin.sum()
    union = pred_sum + target_sum - intersection
    metrics = {
        "dice": float(((2.0 * intersection + 1e-7) / (pred_sum + target_sum + 1e-7)).item()),
        "iou": float(((intersection + 1e-7) / (union + 1e-7)).item()),
        "mae": float((pred_bin - target_bin).abs().mean().item()),
    }

    pred_boundary = compute_boundary_band(pred_bin, width=1).float()
    target_boundary = compute_boundary_band(target_bin, width=1).float()
    for width in trimap_widths:
        pred_support = compute_boundary_band(pred_boundary, width=width).float()
        target_support = compute_boundary_band(target_boundary, width=width).float()
        precision = ((pred_boundary * target_support).sum() + 1e-7) / (pred_boundary.sum() + 1e-7)
        recall = ((target_boundary * pred_support).sum() + 1e-7) / (target_boundary.sum() + 1e-7)
        metrics[f"boundary_f1_t{width}"] = float((2.0 * precision * recall / (precision + recall + 1e-7)).item())

    distances = _surface_distances_px(pred_bin, target_bin)
    metrics["hd95_px"] = float(torch.quantile(distances.float().cpu(), 0.95).item())
    metrics["assd_px"] = float(distances.float().mean().item())
    return metrics


def make_hard_strata_labels(
    mask: torch.Tensor,
    *,
    artifact_stack: torch.Tensor | None = None,
    small_area_threshold: float = 0.05,
    high_artifact_threshold: float = 0.2,
) -> list[dict[str, str]]:
    """Create hard-strata labels for later CSV grouping."""
    mask_bin = _single_channel_binary(mask, "mask")
    area = compute_polyp_area_fraction(mask_bin).flatten()
    boundary_fraction = compute_boundary_band(mask_bin, width=2).flatten(1).mean(dim=1)
    if artifact_stack is not None:
        if artifact_stack.ndim != 4:
            raise ValueError("artifact_stack must have shape (B, C, H, W).")
        if artifact_stack.shape[-2:] != mask_bin.shape[-2:]:
            artifact_stack = F.interpolate(
                artifact_stack.float(),
                size=mask_bin.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        artifact_score = artifact_stack.flatten(1).mean(dim=1)
    else:
        artifact_score = torch.zeros(mask_bin.shape[0], device=mask_bin.device)

    labels = []
    for idx in range(mask_bin.shape[0]):
        labels.append(
            {
                "size": "small" if float(area[idx]) <= small_area_threshold else "large",
                "boundary": "boundary_complex" if float(boundary_fraction[idx]) > 0.12 else "boundary_simple",
                "artifact": "artifact_high" if float(artifact_score[idx]) > high_artifact_threshold else "artifact_low",
            }
        )
    return labels


def summarize_result_row(
    *,
    paper_id: int,
    run_id: str,
    dataset: str,
    split: str,
    method: str,
    metrics: Mapping[str, float],
    model: torch.nn.Module | None = None,
    strata: Mapping[str, str] | None = None,
    fps: float | None = None,
    flops_g: float | None = None,
    peak_mem_mb: float | None = None,
) -> dict[str, Any]:
    """Build one normalized row for eval_*.csv."""
    row: dict[str, Any] = {
        "paper_id": int(paper_id),
        "run_id": run_id,
        "dataset": dataset,
        "split": split,
        "method": method,
    }
    row.update({key: float(value) for key, value in metrics.items()})
    if model is not None:
        row["params_m"] = count_trainable_parameters(model)
    if fps is not None:
        row["fps"] = float(fps)
    if flops_g is not None:
        row["flops_g"] = float(flops_g)
    if peak_mem_mb is not None:
        row["peak_mem_mb"] = float(peak_mem_mb)
    for key, value in (strata or {}).items():
        row[f"strata_{key}"] = value
    return row


def validate_schedule_contract(config: Mapping[str, Any]) -> None:
    """Fail fast when a ramp can activate after early stopping can terminate."""
    train_cfg = config.get("train", {}) if isinstance(config.get("train", {}), Mapping) else {}
    max_epoch = int(train_cfg.get("max_epoch", train_cfg.get("epochs", 0)))
    patience = int(train_cfg.get("early_stop_patience", 999))
    if max_epoch <= 0 or patience >= max_epoch:
        return

    for section_name in ("loss", "train", "kd", "artifact"):
        section = config.get(section_name, {})
        if not isinstance(section, Mapping):
            continue
        for key, value in section.items():
            if "ramp_start" not in key and "warmup_start" not in key:
                continue
            start = int(value)
            if start >= max_epoch - patience:
                raise ValueError(
                    f"{section_name}.{key}={start} can activate after early "
                    f"stop window max_epoch={max_epoch}, patience={patience}."
                )
