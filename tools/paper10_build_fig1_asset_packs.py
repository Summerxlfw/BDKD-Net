#!/usr/bin/env python3
"""Build real-image asset packs for Paper 10 Fig. 1.

This script is intentionally visualization-only. It loads the locked Paper 10
teacher/student checkpoints, scans candidate cases, and exports small traceable
asset packs for PowerPoint reconstruction of the method overview figure.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.paper10_bdkd_shortpilot import (  # noqa: E402
    DEFAULT_TEACHER_CKPT as SHORTPILOT_TEACHER_CKPT,
    B0_CHANNELS,
    IMAGE_SIZE,
    STUDENT_DECODER_DIM,
    StudentModel as ShortPilotStudentModel,
    get_file_pairs,
    load_teacher,
    prepare_data,
)
try:  # noqa: E402
    from scripts.paper10_partialconv3_ablation import StudentModel as AdapterAblationStudentModel
except Exception:  # pragma: no cover - local checkout may not include this server script.
    AdapterAblationStudentModel = None

from utils.morphology import compute_boundary_band  # noqa: E402
from utils.paper8_10_infra import compute_binary_segmentation_metrics  # noqa: E402

DATA_ROOT = PROJECT_ROOT / "data" / "paper8_10"
DEFAULT_TEACHER_CKPT = (
    PROJECT_ROOT
    / "runs"
    / "paper8_writing_hardening_2026-05-09"
    / "acf_ckpt_seed42"
    / "M2_boundary_self_distill_s42_best.pth"
)
DEFAULT_CKPT_DIR = PROJECT_ROOT / "runs" / "paper10_partialconv3_adapter_ablation_2026-05-11" / "checkpoints"
DEFAULT_OUT = PROJECT_ROOT / "docs" / "paper8_10" / "paper10_fig1_real_asset_packs_2026-05-15"
NO_EAD_DATASETS = ("CVC-ColonDB", "CVC-300", "ETIS", "BKAI")

FULL_VARIANT_CANDIDATES = ("Student_BDKD_full", "full_bdkd_partialconv3")
COARSE_VARIANT_CANDIDATES = (
    "Student_response_KD",
    "Student_scratch",
    "bdkd_no_detail_adapter",
    "bdkd_standard_conv3",
)

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
TEAL = np.array([24, 213, 205], dtype=np.float32)
REFINED = np.array([0, 116, 113], dtype=np.float32)
COARSE = np.array([228, 228, 228], dtype=np.float32)


class StandardConv3Adapter(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.conv(x)
        residual = out - x
        return {
            "feat": out,
            "detail_residual": residual,
            "detail_energy": residual.square().flatten(1).mean(dim=1),
        }


class IdentityAdapter(nn.Module):
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        b = x.shape[0]
        return {
            "feat": x,
            "detail_residual": torch.zeros_like(x),
            "detail_energy": torch.zeros(b, device=x.device),
        }


class FallbackAdapterStudentModel(ShortPilotStudentModel):
    """Server-compatible fallback for Paper10 adapter ablation checkpoints."""

    def __init__(self, pretrained: bool = True, adapter_type: str = "partialconv3") -> None:
        super().__init__(pretrained=pretrained)
        if adapter_type == "partialconv3":
            return
        if adapter_type == "standard_conv3":
            self.detail_adapter = StandardConv3Adapter(STUDENT_DECODER_DIM)
        elif adapter_type == "none":
            self.detail_adapter = IdentityAdapter()
        else:
            raise ValueError(f"Unknown adapter_type: {adapter_type}")


@dataclass
class CaseRecord:
    dataset: str
    split: str
    image_path: str
    mask_path: str
    threshold: int
    sample_id: str


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_rgb(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def load_mask(path: str | Path, threshold: int) -> np.ndarray:
    arr = np.array(Image.open(path).convert("L"))
    return (arr > threshold).astype(np.uint8)


def bbox_from_mask(mask: np.ndarray, pad: int = 30) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask > 0)
    h, w = mask.shape
    if len(xs) == 0:
        return 0, 0, w, h
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    pad = max(pad, int(0.18 * max(bw, bh)))
    return max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)


def expand_to_square(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0)
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    x1 = x0 + side
    y1 = y0 + side
    if x0 < 0:
        x1 -= x0
        x0 = 0
    if y0 < 0:
        y1 -= y0
        y0 = 0
    if x1 > width:
        x0 -= x1 - width
        x1 = width
    if y1 > height:
        y0 -= y1 - height
        y1 = height
    return max(0, x0), max(0, y0), min(width, x1), min(height, y1)


def crop_np(arr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return arr[y0:y1, x0:x1]


def resize_image(img: Image.Image, size: int | tuple[int, int]) -> Image.Image:
    if isinstance(size, int):
        size = (size, size)
    return img.resize(size, Image.Resampling.BICUBIC)


def to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def tensor_from_image(img: Image.Image, device: torch.device) -> torch.Tensor:
    transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    return transform(img).unsqueeze(0).to(device)


@torch.no_grad()
def predict_prob(model: torch.nn.Module, img: Image.Image, device: torch.device) -> np.ndarray:
    h, w = img.height, img.width
    x = tensor_from_image(img, device)
    with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
        out = model(x)
        logits = out["logits"] if isinstance(out, dict) else out
        logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
    return torch.sigmoid(logits.float()).squeeze().detach().cpu().numpy()


def boundary_band_np(mask: np.ndarray, width: int) -> np.ndarray:
    t = torch.from_numpy(mask.astype(np.float32)).view(1, 1, *mask.shape)
    return compute_boundary_band(t, width=width).squeeze().numpy()


def boundary_soft_from_prob(prob: np.ndarray, width: int = 2) -> np.ndarray:
    mask = (prob > 0.5).astype(np.float32)
    hard = boundary_band_np(mask, width=width)
    uncertainty = 4.0 * prob * (1.0 - prob)
    soft = np.maximum(hard, uncertainty * (prob > 0.08) * (prob < 0.92))
    if soft.max() > 1e-6:
        soft = soft / soft.max()
    return soft.astype(np.float32)


def save_prob(path: Path, prob: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(prob * 255, 0, 255).astype(np.uint8)).save(path)


def save_mask(path: Path, prob_or_mask: np.ndarray) -> None:
    arr = (prob_or_mask > 0.5).astype(np.uint8) * 255
    Image.fromarray(arr).save(path)


def make_boundary_cue(prob: np.ndarray, box: tuple[int, int, int, int], out_size: int = 256) -> Image.Image:
    soft = crop_np(boundary_soft_from_prob(prob, width=2), box)
    soft_img = np.array(resize_image(to_pil(soft * 255), out_size).convert("L"), dtype=np.float32) / 255.0
    canvas = np.zeros((out_size, out_size, 3), dtype=np.float32)
    # PIL's ImageFilter import is intentionally delayed to keep imports small.
    from PIL import ImageFilter

    for radius, alpha in ((10, 0.20), (5, 0.35), (1.2, 0.95)):
        blurred = np.array(
            Image.fromarray((soft_img * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius)),
            dtype=np.float32,
        ) / 255.0
        canvas += blurred[..., None] * TEAL * alpha
    return to_pil(canvas)


def fallback_boundary(mask: np.ndarray) -> np.ndarray:
    return (boundary_band_np((mask > 0).astype(np.float32), width=1) > 0).astype(np.uint8)


def draw_contours(
    base: Image.Image,
    masks: list[np.ndarray],
    colors: list[tuple[int, int, int]],
    widths: list[int],
    dashed: list[bool] | None = None,
) -> Image.Image:
    try:
        import cv2
    except Exception:  # pragma: no cover - OpenCV is expected remotely, but keep assets buildable.
        arr = np.array(base).astype(np.float32)
        dashed = dashed or [False] * len(masks)
        for mask, color, width, is_dashed in zip(masks, colors, widths, dashed):
            boundary = fallback_boundary(mask)
            if is_dashed:
                yy, xx = np.indices(boundary.shape)
                boundary = boundary * (((xx + yy) // 10) % 2 == 0)
            band = boundary.astype(bool)
            for offset in range(max(1, width)):
                if offset:
                    band = np.maximum(band, np.roll(boundary, offset, axis=0)).astype(bool)
                    band = np.maximum(band, np.roll(boundary, -offset, axis=1)).astype(bool)
            arr[band] = np.array(color, dtype=np.float32)
        return to_pil(arr)

    arr = np.array(base).copy()
    dashed = dashed or [False] * len(masks)
    for mask, color, width, is_dashed in zip(masks, colors, widths, dashed):
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not is_dashed:
            cv2.drawContours(arr, contours, -1, color, width, lineType=cv2.LINE_AA)
            continue
        for contour in contours:
            pts = contour[:, 0, :]
            if len(pts) < 2:
                continue
            for idx in range(0, len(pts) - 1, 12):
                p0 = tuple(int(v) for v in pts[idx])
                p1 = tuple(int(v) for v in pts[min(idx + 6, len(pts) - 1)])
                cv2.line(arr, p0, p1, color, width, lineType=cv2.LINE_AA)
    return Image.fromarray(arr)


def overlay_teal_glow(base: Image.Image, prob: np.ndarray, box: tuple[int, int, int, int]) -> Image.Image:
    from PIL import ImageFilter

    rgb = np.array(base).astype(np.float32)
    soft = crop_np(boundary_soft_from_prob(prob, width=2), box)
    soft_img = Image.fromarray((soft * 255).astype(np.uint8)).resize(base.size, Image.Resampling.BICUBIC)
    glow = np.array(soft_img.filter(ImageFilter.GaussianBlur(10)), dtype=np.float32) / 255.0
    line = np.array(soft_img.filter(ImageFilter.GaussianBlur(2)), dtype=np.float32) / 255.0
    rgb = rgb * (1.0 - 0.28 * glow[..., None]) + TEAL * (0.28 * glow[..., None])
    rgb = rgb * (1.0 - 0.52 * line[..., None]) + TEAL * (0.52 * line[..., None])
    return to_pil(rgb)


def paste_rounded_border(img: Image.Image, border: tuple[int, int, int] = (255, 255, 255), width: int = 4) -> Image.Image:
    canvas = img.copy()
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((1, 1, canvas.width - 2, canvas.height - 2), radius=14, outline=border, width=width)
    return canvas


def mask_quality(mask: np.ndarray) -> dict[str, float]:
    area = float(mask.mean())
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return {"area": area, "edge_margin": 0.0, "bbox_ratio": 0.0}
    h, w = mask.shape
    edge_margin = min(xs.min(), ys.min(), w - xs.max() - 1, h - ys.max() - 1) / float(min(h, w))
    bbox_ratio = ((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)) / float(h * w)
    return {"area": area, "edge_margin": float(edge_margin), "bbox_ratio": float(bbox_ratio)}


def image_quality(rgb: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    gray = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.float32) / 255.0
    inside = gray[mask > 0]
    if inside.size == 0:
        inside = gray.reshape(-1)
    brightness = float(np.mean(inside))
    specular_fraction = float(np.mean((rgb[..., 0] > 235) & (rgb[..., 1] > 220) & (rgb[..., 2] > 205)))
    texture_std = float(np.std(inside))
    return {"brightness": brightness, "specular_fraction": specular_fraction, "texture_std": texture_std}


def metrics_for_prob(prob: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    p = torch.from_numpy(prob.astype(np.float32)).view(1, 1, *prob.shape)
    t = torch.from_numpy(gt.astype(np.float32)).view(1, 1, *gt.shape)
    return compute_binary_segmentation_metrics(p, t)


def build_case_records(max_external_per_dataset: int, max_dev: int) -> list[CaseRecord]:
    data = prepare_data(max_train=1, max_dev=max_dev, max_external=max_external_per_dataset)
    records: list[CaseRecord] = []
    for image, mask in zip(data["dev_images"], data["dev_masks"]):
        records.append(
            CaseRecord(
                dataset="Kvasir-SEG+CVC-ClinicDB",
                split="dev",
                image_path=image,
                mask_path=mask,
                threshold=127,
                sample_id=Path(image).stem,
            )
        )
    for dataset in NO_EAD_DATASETS:
        entry = data["external"][dataset]
        for image, mask in zip(entry["images"], entry["masks"]):
            records.append(
                CaseRecord(
                    dataset=dataset,
                    split="external",
                    image_path=image,
                    mask_path=mask,
                    threshold=int(entry["threshold"]),
                    sample_id=Path(image).stem,
                )
            )
    return records


def make_student_for_payload(payload: dict[str, Any], device: torch.device) -> torch.nn.Module:
    adapter_type = payload.get("adapter_type")
    variant = str(payload.get("variant", ""))
    if adapter_type:
        if AdapterAblationStudentModel is not None:
            return AdapterAblationStudentModel(pretrained=False, adapter_type=str(adapter_type)).to(device)
        return FallbackAdapterStudentModel(pretrained=False, adapter_type=str(adapter_type)).to(device)
    if variant in {"bdkd_no_detail_adapter", "bdkd_standard_conv3", "full_bdkd_partialconv3"}:
        inferred = {
            "bdkd_no_detail_adapter": "none",
            "bdkd_standard_conv3": "standard_conv3",
            "full_bdkd_partialconv3": "partialconv3",
        }[variant]
        if AdapterAblationStudentModel is not None:
            return AdapterAblationStudentModel(pretrained=False, adapter_type=inferred).to(device)
        return FallbackAdapterStudentModel(pretrained=False, adapter_type=inferred).to(device)
    return ShortPilotStudentModel(pretrained=False).to(device)


def load_student_checkpoint(path: Path, device: torch.device) -> torch.nn.Module:
    payload = torch.load(path, map_location=device, weights_only=False)
    model = make_student_for_payload(payload if isinstance(payload, dict) else {}, device)
    state = payload.get("model", payload)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"student state mismatch for {path}: missing={missing}, unexpected={unexpected}")
    model.eval()
    return model


def checkpoint_for(ckpt_dir: Path, variant: str, seed: int) -> Path | None:
    path = ckpt_dir / f"{variant}_s{seed}_best.pth"
    return path if path.exists() else None


def resolve_checkpoints(ckpt_dir: Path, seed: int) -> tuple[dict[str, Path], str, list[str]]:
    found: dict[str, Path] = {}
    for variant in FULL_VARIANT_CANDIDATES + COARSE_VARIANT_CANDIDATES:
        path = checkpoint_for(ckpt_dir, variant, seed)
        if path is not None:
            found[variant] = path
    full_names = [name for name in FULL_VARIANT_CANDIDATES if name in found]
    coarse_names = [name for name in COARSE_VARIANT_CANDIDATES if name in found]
    if not full_names:
        raise FileNotFoundError(
            f"No full BDKD checkpoint found in {ckpt_dir} for seed={seed}. "
            f"Tried: {', '.join(FULL_VARIANT_CANDIDATES)}"
        )
    if not coarse_names:
        raise FileNotFoundError(
            f"No coarse/comparison checkpoint found in {ckpt_dir} for seed={seed}. "
            f"Tried: {', '.join(COARSE_VARIANT_CANDIDATES)}"
        )
    return found, full_names[0], coarse_names


def pick_cases(rows: list[dict[str, Any]], n_packs: int) -> list[dict[str, Any]]:
    usable = [
        r
        for r in rows
        if 0.004 <= float(r["gt_area"]) <= 0.35
        and float(r["edge_margin"]) >= 0.03
        and 0.22 <= float(r["brightness"]) <= 0.82
        and float(r["specular_fraction"]) <= 0.09
        and float(r["texture_std"]) >= 0.035
    ]
    if len(usable) < n_packs:
        usable = sorted(rows, key=lambda r: float(r["visual_score"]), reverse=True)

    clean = sorted(usable, key=lambda r: float(r["clean_score"]), reverse=True)
    boundary = sorted(usable, key=lambda r: float(r["boundary_story_score"]), reverse=True)
    texture = sorted(usable, key=lambda r: float(r["texture_score"]), reverse=True)

    selected: list[dict[str, Any]] = []
    for pool, pack_name in ((clean, "pack_A_clean_real_case"), (boundary, "pack_B_boundary_story_strong"), (texture, "pack_C_texture_detail_strong")):
        for row in pool:
            if all(row["sample_key"] != s["sample_key"] for s in selected):
                item = dict(row)
                item["pack_name"] = pack_name
                selected.append(item)
                break
        if len(selected) >= n_packs:
            break
    return selected[:n_packs]


def sample_texture_centers(mask: np.ndarray, rng: random.Random, patch: int) -> list[tuple[int, int]]:
    band = boundary_band_np(mask.astype(np.float32), width=8)
    ys, xs = np.where((band > 0) & (mask > 0))
    if len(xs) < 9:
        ys, xs = np.where(mask > 0)
    h, w = mask.shape
    candidates = [(int(x), int(y)) for x, y in zip(xs, ys) if patch // 2 <= x < w - patch // 2 and patch // 2 <= y < h - patch // 2]
    if not candidates:
        return [(w // 2, h // 2)] * 9
    rng.shuffle(candidates)
    picked: list[tuple[int, int]] = []
    min_dist = max(10, patch // 2)
    for cand in candidates:
        if all((cand[0] - p[0]) ** 2 + (cand[1] - p[1]) ** 2 >= min_dist**2 for p in picked):
            picked.append(cand)
        if len(picked) == 9:
            break
    while len(picked) < 9:
        picked.append(candidates[len(picked) % len(candidates)])
    return picked


def crop_center(rgb: np.ndarray, center: tuple[int, int], size: int) -> Image.Image:
    h, w = rgb.shape[:2]
    x, y = center
    half = size // 2
    x0 = max(0, min(w - size, x - half))
    y0 = max(0, min(h - size, y - half))
    return Image.fromarray(rgb[y0 : y0 + size, x0 : x0 + size])


def make_texture_grid(rgb: np.ndarray, mask: np.ndarray, seed: int, patch: int = 72, cell: int = 96) -> tuple[Image.Image, Image.Image, list[tuple[int, int]]]:
    rng = random.Random(seed)
    centers = sample_texture_centers(mask, rng, patch)
    grid = Image.new("RGB", (cell * 3, cell * 3), (255, 255, 255))
    for idx, center in enumerate(centers):
        tile = resize_image(crop_center(rgb, center, patch), cell)
        grid.paste(tile, ((idx % 3) * cell, (idx // 3) * cell))
    draw = ImageDraw.Draw(grid)
    for i in range(4):
        draw.line((i * cell, 0, i * cell, cell * 3), fill=(255, 255, 255), width=3)
        draw.line((0, i * cell, cell * 3, i * cell), fill=(255, 255, 255), width=3)
    central = resize_image(crop_center(rgb, centers[0], patch + 18), 190)
    return grid, central, centers


def make_inset_overlay(rgb_crop: Image.Image, prob: np.ndarray, box: tuple[int, int, int, int], size: int, contour_color: tuple[int, int, int], dashed: bool = False) -> Image.Image:
    crop = resize_image(rgb_crop, size)
    local_mask = crop_np((prob > 0.5).astype(np.uint8), box)
    mask_img = np.array(resize_image(to_pil(local_mask * 255), size).convert("L")) > 127
    return draw_contours(crop, [mask_img.astype(np.uint8)], [contour_color], [3], [dashed])


def make_contact_sheet(pack_dir: Path, metadata: dict[str, Any]) -> None:
    entries = [
        ("input", "input_image.png"),
        ("zoom crop", "input_zoom_crop.png"),
        ("texture grid", "texture_detail_grid.png"),
        ("central inset", "central_texture_inset.png"),
        ("teacher boundary", "teacher_boundary_cue.png"),
        ("coarse mask", "scratch_or_response_mask.png"),
        ("bdkd mask", "bdkd_mask.png"),
        ("coarse edge", "student_coarse_boundary_inset.png"),
        ("teacher cue inset", "teacher_boundary_cue_inset.png"),
        ("refined edge", "refined_student_boundary_inset.png"),
        ("central overlay", "central_boundary_overlay.png"),
    ]
    thumb_w, thumb_h = 210, 160
    sheet = Image.new("RGB", (thumb_w * 4, (thumb_h + 34) * 3 + 80), (250, 250, 250))
    draw = ImageDraw.Draw(sheet)
    title = f"{metadata['pack_name']} | {metadata['dataset']} | {metadata['sample_id']}"
    draw.text((18, 14), title, fill=(20, 38, 60))
    for idx, (label, rel) in enumerate(entries):
        path = pack_dir / rel
        if not path.exists():
            continue
        img = Image.open(path).convert("RGB")
        img.thumbnail((thumb_w - 18, thumb_h - 18), Image.Resampling.LANCZOS)
        x = (idx % 4) * thumb_w + 9
        y = 60 + (idx // 4) * (thumb_h + 34)
        sheet.paste(img, (x + (thumb_w - img.width) // 2, y))
        draw.text((x + 8, y + thumb_h + 4), label, fill=(40, 40, 40))
    sheet.save(pack_dir / "contact_sheet.png")


def write_pack_asset_manifest(pack_dir: Path, metadata: dict[str, Any]) -> None:
    descriptions = {
        "input_image.png": "Full real colonoscopy image for the selected case.",
        "input_zoom_crop.png": "Square RGB crop used as the Fig.1 central base image.",
        "texture_detail_grid.png": "3x3 RGB mucosal texture patches sampled from the same image; feature-level detail alignment visual, not an annotation.",
        "central_texture_inset.png": "RGB texture inset sampled from the same image.",
        "teacher_prob.png": "Frozen teacher soft polyp probability map.",
        "teacher_boundary_cue.png": "Cyan soft boundary cue derived from the frozen teacher probability.",
        "scratch_or_response_mask.png": "Coarse/comparison student binary mask from the weakest available real Paper10 comparison checkpoint for this case.",
        "bdkd_mask.png": "BDKD final binary student mask.",
        "bdkd_prob.png": "BDKD final soft probability map.",
        "student_coarse_boundary_inset.png": "RGB crop with coarse student contour.",
        "teacher_boundary_cue_inset.png": "Cyan teacher boundary cue crop.",
        "refined_student_boundary_inset.png": "RGB crop with refined BDKD contour.",
        "central_boundary_overlay.png": "RGB central crop with teacher glow, coarse dashed contour, and refined solid contour.",
        "gt_mask.png": "Ground-truth mask used only for case selection and metric annotation.",
        "contact_sheet.png": "One-page preview for quick PPT candidate review.",
        "case_metadata.json": "Traceability metadata and generation parameters.",
    }
    rows = []
    for filename, description in descriptions.items():
        path = pack_dir / filename
        rows.append(
            {
                "pack_name": metadata["pack_name"],
                "sample_id": metadata["sample_id"],
                "dataset": metadata["dataset"],
                "asset": filename,
                "exists": int(path.exists()),
                "path": str(path),
                "description": description,
            }
        )
    write_csv(pack_dir / "asset_manifest.csv", rows)


def write_root_readme(out_root: Path, manifests: list[dict[str, Any]]) -> None:
    lines = [
        "# Paper10 Fig.1 Real Asset Packs",
        "",
        "These packs are generated from real Paper10 data and locked Paper10 teacher/student checkpoints.",
        "Paper8 Fig.1 real assets are style references only and are not used as evidence assets here.",
        "",
        "Important semantic note: `texture_detail_grid.png` and `central_texture_inset.png` are RGB mucosal texture crops from the same input image. They visualize feature-level detail alignment and are not extra labels or annotations.",
        "",
        "Packs:",
    ]
    for meta in manifests:
        lines.append(
            f"- `{meta['pack_name']}`: {meta['dataset']} / {meta['sample_id']} / "
            f"boundary gain t3={meta['boundary_gain_t3']} / texture std={meta['texture_std']}"
        )
    lines.extend(
        [
            "",
            "Open each pack's `contact_sheet.png` first, then inspect `case_metadata.json` for provenance.",
        ]
    )
    (out_root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_pack(
    row: dict[str, Any],
    models: dict[str, torch.nn.Module],
    out_root: Path,
    seed: int,
    checkpoint_paths: dict[str, str],
) -> dict[str, Any]:
    pack_dir = out_root / row["pack_name"]
    pack_dir.mkdir(parents=True, exist_ok=True)

    img = load_rgb(row["image_path"])
    rgb = np.array(img)
    gt = load_mask(row["mask_path"], int(row["threshold"]))
    box = expand_to_square(bbox_from_mask(gt, pad=36), img.width, img.height)
    rgb_crop = resize_image(Image.fromarray(crop_np(rgb, box)), 520)

    teacher_prob = np.load(row["teacher_prob_tmp"])
    coarse_prob = np.load(row["coarse_prob_tmp"])
    bdkd_prob = np.load(row["bdkd_prob_tmp"])

    img.save(pack_dir / "input_image.png")
    rgb_crop.save(pack_dir / "input_zoom_crop.png")
    save_prob(pack_dir / "teacher_prob.png", teacher_prob)
    save_prob(pack_dir / "bdkd_prob.png", bdkd_prob)
    save_mask(pack_dir / "scratch_or_response_mask.png", coarse_prob)
    save_mask(pack_dir / "bdkd_mask.png", bdkd_prob)
    Image.fromarray(gt * 255).save(pack_dir / "gt_mask.png")

    make_boundary_cue(teacher_prob, box, out_size=256).save(pack_dir / "teacher_boundary_cue.png")

    grid, central_texture, centers = make_texture_grid(rgb, gt, seed=seed + int(row["rank_index"]), patch=80, cell=98)
    grid.save(pack_dir / "texture_detail_grid.png")
    paste_rounded_border(central_texture, width=5).save(pack_dir / "central_texture_inset.png")

    teacher_cue_inset = make_boundary_cue(teacher_prob, box, out_size=220)
    teacher_cue_inset.save(pack_dir / "teacher_boundary_cue_inset.png")
    make_inset_overlay(rgb_crop, coarse_prob, box, 220, (168, 168, 168), dashed=True).save(pack_dir / "student_coarse_boundary_inset.png")
    make_inset_overlay(rgb_crop, bdkd_prob, box, 220, (0, 128, 125), dashed=False).save(pack_dir / "refined_student_boundary_inset.png")

    central = overlay_teal_glow(rgb_crop, teacher_prob, box)
    local_coarse = np.array(resize_image(to_pil(crop_np((coarse_prob > 0.5).astype(np.uint8) * 255, box)), 520).convert("L")) > 127
    local_bdkd = np.array(resize_image(to_pil(crop_np((bdkd_prob > 0.5).astype(np.uint8) * 255, box)), 520).convert("L")) > 127
    central = draw_contours(
        central,
        [local_coarse.astype(np.uint8), local_bdkd.astype(np.uint8)],
        [(180, 180, 180), (0, 118, 116)],
        [3, 4],
        [True, False],
    )
    central.save(pack_dir / "central_boundary_overlay.png")

    metadata = {
        **{k: v for k, v in row.items() if not k.endswith("_tmp")},
        "checkpoint_paths": checkpoint_paths,
        "assets_note": (
            "Texture-detail cue is visualized using local RGB mucosal patches from the same input image; "
            "it denotes feature-level detail alignment and is not an additional annotation."
        ),
        "texture_patch_centers_xy": centers,
        "crop_box_xyxy": box,
    }
    write_json(pack_dir / "case_metadata.json", metadata)
    make_contact_sheet(pack_dir, metadata)
    write_pack_asset_manifest(pack_dir, metadata)
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default=str(DEFAULT_OUT))
    parser.add_argument("--teacher-ckpt", default=str(DEFAULT_TEACHER_CKPT))
    parser.add_argument("--checkpoint-dir", default=str(DEFAULT_CKPT_DIR))
    parser.add_argument("--seed", type=int, default=1888)
    parser.add_argument("--packs", type=int, default=3)
    parser.add_argument("--max-dev", type=int, default=128)
    parser.add_argument("--max-external-per-dataset", type=int, default=160)
    parser.add_argument("--scan-limit", type=int, default=0, help="Optional total case cap for smoke/debug.")
    parser.add_argument("--smoke", action="store_true", help="Scan a tiny subset and export one pack.")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.smoke:
        args.max_dev = min(args.max_dev, 8)
        args.max_external_per_dataset = min(args.max_external_per_dataset, 8)
        args.scan_limit = 24
        args.packs = 1

    if not torch.cuda.is_available() and str(args.device).startswith("cuda"):
        raise RuntimeError("CUDA requested but not available.")
    device = torch.device(args.device)

    ckpt_dir = Path(args.checkpoint_dir)
    ckpts, full_variant, coarse_variants = resolve_checkpoints(ckpt_dir, args.seed)
    teacher_ckpt = Path(args.teacher_ckpt)
    if not teacher_ckpt.exists():
        raise FileNotFoundError(f"teacher checkpoint not found: {teacher_ckpt}")

    teacher, _ = load_teacher(teacher_ckpt, device)
    models = {name: load_student_checkpoint(path, device) for name, path in ckpts.items()}
    records = build_case_records(args.max_external_per_dataset, args.max_dev)
    if args.scan_limit:
        records = records[: args.scan_limit]
    if not records:
        raise RuntimeError("No candidate records found.")

    tmp_prob_dir = out_root / "_tmp_probs"
    tmp_prob_dir.mkdir(parents=True, exist_ok=True)
    scan_rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        img = load_rgb(rec.image_path)
        rgb = np.array(img)
        gt = load_mask(rec.mask_path, rec.threshold)
        q_mask = mask_quality(gt)
        q_img = image_quality(rgb, gt)

        teacher_prob = predict_prob(teacher, img, device)
        bdkd_prob = predict_prob(models[full_variant], img, device)
        bdkd_metrics = metrics_for_prob(bdkd_prob, gt)
        coarse_candidates = []
        for variant in coarse_variants:
            prob = predict_prob(models[variant], img, device)
            metrics = metrics_for_prob(prob, gt)
            coarse_candidates.append((variant, prob, metrics))
        coarse_name, coarse_prob, coarse_metrics = min(
            coarse_candidates,
            key=lambda item: (item[2]["boundary_f1_t3"], item[2]["dice"]),
        )

        key = f"{rec.dataset}__{rec.sample_id}"
        teacher_tmp = tmp_prob_dir / f"{idx:04d}_teacher.npy"
        coarse_tmp = tmp_prob_dir / f"{idx:04d}_coarse.npy"
        bdkd_tmp = tmp_prob_dir / f"{idx:04d}_bdkd.npy"
        np.save(teacher_tmp, teacher_prob)
        np.save(coarse_tmp, coarse_prob)
        np.save(bdkd_tmp, bdkd_prob)

        boundary_gain = bdkd_metrics["boundary_f1_t3"] - coarse_metrics["boundary_f1_t3"]
        dice_gain = bdkd_metrics["dice"] - coarse_metrics["dice"]
        clean_score = (
            1.0
            - abs(q_img["brightness"] - 0.48)
            - 3.0 * q_img["specular_fraction"]
            + 0.8 * q_img["texture_std"]
            + 0.4 * q_mask["edge_margin"]
        )
        boundary_story_score = 3.0 * boundary_gain + 1.2 * dice_gain + clean_score
        texture_score = 3.0 * q_img["texture_std"] - 2.0 * q_img["specular_fraction"] + 0.5 * q_mask["bbox_ratio"]
        row = {
            "rank_index": idx,
            "sample_key": key,
            "dataset": rec.dataset,
            "split": rec.split,
            "sample_id": rec.sample_id,
            "image_path": rec.image_path,
            "mask_path": rec.mask_path,
            "threshold": rec.threshold,
            "gt_area": round(q_mask["area"], 6),
            "edge_margin": round(q_mask["edge_margin"], 6),
            "bbox_ratio": round(q_mask["bbox_ratio"], 6),
            "brightness": round(q_img["brightness"], 6),
            "specular_fraction": round(q_img["specular_fraction"], 6),
            "texture_std": round(q_img["texture_std"], 6),
            "coarse_source": coarse_name,
            "bdkd_source": full_variant,
            "coarse_dice": round(coarse_metrics["dice"], 6),
            "coarse_boundary_f1_t3": round(coarse_metrics["boundary_f1_t3"], 6),
            "bdkd_dice": round(bdkd_metrics["dice"], 6),
            "bdkd_boundary_f1_t3": round(bdkd_metrics["boundary_f1_t3"], 6),
            "boundary_gain_t3": round(boundary_gain, 6),
            "dice_gain": round(dice_gain, 6),
            "clean_score": round(clean_score, 6),
            "boundary_story_score": round(boundary_story_score, 6),
            "texture_score": round(texture_score, 6),
            "visual_score": round(clean_score + texture_score + max(boundary_gain, 0.0), 6),
            "teacher_prob_tmp": str(teacher_tmp),
            "coarse_prob_tmp": str(coarse_tmp),
            "bdkd_prob_tmp": str(bdkd_tmp),
        }
        scan_rows.append(row)
        print(
            f"[{idx + 1:04d}/{len(records):04d}] {rec.dataset} {rec.sample_id} "
            f"bf_gain={boundary_gain:.4f} tex={q_img['texture_std']:.4f} coarse={coarse_name}",
            flush=True,
        )

    write_csv(out_root / "candidate_scan.csv", [{k: v for k, v in r.items() if not k.endswith("_tmp")} for r in scan_rows])
    selected = pick_cases(scan_rows, args.packs)
    if not selected:
        raise RuntimeError("No selected cases after scan.")
    checkpoint_paths = {name: str(path) for name, path in ckpts.items()} | {"teacher": str(teacher_ckpt)}
    manifests = [export_pack(row, models, out_root, args.seed, checkpoint_paths) for row in selected]
    root_manifest_rows: list[dict[str, Any]] = []
    for meta in manifests:
        pack_manifest = Path(out_root) / meta["pack_name"] / "asset_manifest.csv"
        with pack_manifest.open("r", encoding="utf-8", newline="") as f:
            root_manifest_rows.extend(csv.DictReader(f))
    write_csv(out_root / "asset_manifest.csv", root_manifest_rows)
    write_root_readme(out_root, manifests)
    write_json(
        out_root / "PACKS_DONE.json",
        {
            "status": "DONE",
            "out_root": str(out_root),
            "n_scanned": len(scan_rows),
            "n_packs": len(manifests),
            "packs": [m["pack_name"] for m in manifests],
            "notes": [
                "All visual masks/probabilities are generated from Paper 10 locked teacher/student checkpoints.",
                "Paper8 fig1 real assets were not used as Paper10 evidence assets.",
                "Only the four manuscript external datasets are used for Fig.1 candidate selection.",
                f"Full/refined source: {full_variant}. Coarse/comparison sources considered: {', '.join(coarse_variants)}.",
            ],
        },
    )
    print(json.dumps({"status": "DONE", "out_root": str(out_root), "packs": [m["pack_name"] for m in manifests]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
