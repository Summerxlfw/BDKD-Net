"""Morphology-aware utilities for MCSA-SSL."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _ensure_single_channel(mask: torch.Tensor) -> torch.Tensor:
    if mask.ndim != 4 or mask.shape[1] != 1:
        raise ValueError(f"Expected mask with shape (B, 1, H, W), got {mask.shape}.")
    return mask.float()


def _grayscale(image: torch.Tensor) -> torch.Tensor:
    if image.ndim != 4:
        raise ValueError(f"Expected image with shape (B, C, H, W), got {image.shape}.")
    if image.shape[1] == 1:
        return image.float()
    return image.float().mean(dim=1, keepdim=True)


def _samplewise_normalize(tensor: torch.Tensor) -> torch.Tensor:
    flat = tensor.reshape(tensor.shape[0], -1)
    mins = flat.min(dim=1).values.view(-1, 1, 1, 1)
    maxs = flat.max(dim=1).values.view(-1, 1, 1, 1)
    denom = (maxs - mins).clamp(min=1e-6)
    normalized = (tensor - mins) / denom
    # If a sample is constant, keep zeros instead of NaNs.
    constant = (maxs - mins) <= 1e-6
    if torch.any(constant):
        normalized = torch.where(constant, torch.zeros_like(normalized), normalized)
    return normalized.clamp(min=0.0, max=1.0)


def _sobel_magnitude(image: torch.Tensor) -> torch.Tensor:
    gray = _grayscale(image)
    kernel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=gray.dtype,
        device=gray.device,
    ).view(1, 1, 3, 3)
    kernel_y = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        dtype=gray.dtype,
        device=gray.device,
    ).view(1, 1, 3, 3)
    grad_x = F.conv2d(gray, kernel_x, padding=1)
    grad_y = F.conv2d(gray, kernel_y, padding=1)
    return torch.sqrt(grad_x.square() + grad_y.square() + 1e-8)


def compute_boundary_band(mask: torch.Tensor, width: int) -> torch.Tensor:
    mask = _ensure_single_channel(mask)
    if width <= 0:
        raise ValueError(f"width must be positive, got {width}.")

    kernel_size = width * 2 + 1
    dilated = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=width)
    eroded = -F.max_pool2d(-mask, kernel_size=kernel_size, stride=1, padding=width)
    return (dilated - eroded).clamp(min=0.0, max=1.0)


def compute_polyp_area_fraction(mask: torch.Tensor) -> torch.Tensor:
    mask = _ensure_single_channel(mask)
    return mask.mean(dim=(2, 3), keepdim=True)


def compute_boundary_clarity(
    image: torch.Tensor,
    mask: torch.Tensor,
    width: int,
) -> torch.Tensor:
    band = compute_boundary_band(mask, width=width)
    grad_mag = _sobel_magnitude(image)
    band_sum = band.sum(dim=(2, 3), keepdim=True)
    clarity = (grad_mag * band).sum(dim=(2, 3), keepdim=True) / band_sum.clamp(min=1.0)
    return torch.where(band_sum > 0, clarity, torch.zeros_like(clarity))


def compute_low_contrast_boundary_score(
    image: torch.Tensor,
    mask: torch.Tensor,
    width: int,
) -> torch.Tensor:
    gray = _grayscale(image)
    band = compute_boundary_band(mask, width=width)
    kernel_size = width * 2 + 1
    local_mean = F.avg_pool2d(gray, kernel_size=kernel_size, stride=1, padding=width)
    local_contrast = (gray - local_mean).abs()
    band_sum = band.sum(dim=(2, 3), keepdim=True)
    mean_contrast = (local_contrast * band).sum(dim=(2, 3), keepdim=True) / band_sum.clamp(min=1.0)
    low_contrast = 1.0 / (1.0 + mean_contrast)
    return torch.where(band_sum > 0, low_contrast, torch.zeros_like(low_contrast))


def build_morphology_allocation_target(
    *,
    image: torch.Tensor,
    mask: torch.Tensor,
    boundary_band_width: int,
    small_object_area_threshold: float,
    small_object_weight: float,
    boundary_weight: float,
    low_contrast_weight: float,
    mode: str = "morphology",
    uncertainty_map: torch.Tensor | None = None,
) -> torch.Tensor:
    mask = _ensure_single_channel(mask)
    mode = str(mode).strip().lower()

    if mode == "uncertainty":
        if uncertainty_map is None:
            raise ValueError("uncertainty_map is required when mode='uncertainty'.")
        return _samplewise_normalize(uncertainty_map.detach())

    boundary_target = compute_boundary_band(mask, width=boundary_band_width)
    if mode == "boundary_only":
        return _samplewise_normalize(boundary_target)

    area_fraction = compute_polyp_area_fraction(mask)
    small_object_gate = (area_fraction <= float(small_object_area_threshold)).float()
    small_object_target = mask * small_object_gate
    low_contrast_score = compute_low_contrast_boundary_score(
        image,
        mask,
        width=boundary_band_width,
    )
    low_contrast_boundary_target = boundary_target * low_contrast_score

    raw_target = (
        float(small_object_weight) * small_object_target
        + float(boundary_weight) * boundary_target
        + float(low_contrast_weight) * low_contrast_boundary_target
    )
    return _samplewise_normalize(raw_target)


def build_allocation_budget(
    allocation_map: torch.Tensor,
    *,
    budget_rho: float,
    temperature: float,
) -> dict[str, torch.Tensor]:
    if allocation_map.ndim != 4 or allocation_map.shape[1] != 1:
        raise ValueError(
            f"allocation_map must have shape (B, 1, H, W), got {allocation_map.shape}."
        )
    if not (0.0 < budget_rho <= 1.0):
        raise ValueError(f"budget_rho must be in (0, 1], got {budget_rho}.")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}.")

    batch_size = allocation_map.shape[0]
    flat = allocation_map.reshape(batch_size, -1)
    n_pixels = flat.shape[1]
    k = max(1, int(round(float(budget_rho) * n_pixels)))

    topk = torch.topk(flat, k=k, dim=1, largest=True)
    threshold = topk.values[:, -1].view(-1, 1, 1, 1)
    hard_mask = (allocation_map >= threshold).float()

    # Ties can overshoot the budget; trim deterministically to preserve rho.
    if hard_mask.reshape(batch_size, -1).sum(dim=1).max().item() > k:
        trimmed_mask = torch.zeros_like(flat)
        trimmed_mask.scatter_(1, topk.indices, 1.0)
        hard_mask = trimmed_mask.view_as(allocation_map)

    soft_weight = torch.sigmoid((allocation_map - threshold) / float(temperature))
    return {
        "hard_mask": hard_mask,
        "soft_weight": soft_weight,
        "threshold": threshold,
    }


def _project_capped_simplex(
    raw: torch.Tensor,
    target_mass: torch.Tensor,
    *,
    n_steps: int = 40,
) -> torch.Tensor:
    flat = raw.reshape(raw.shape[0], -1)
    target = target_mass.reshape(-1, 1)
    lower = (flat.min(dim=1, keepdim=True).values - 1.0).detach()
    upper = flat.max(dim=1, keepdim=True).values.detach()

    for _ in range(n_steps):
        mid = (lower + upper) / 2.0
        projected = (flat - mid).clamp(min=0.0, max=1.0)
        mass = projected.sum(dim=1, keepdim=True)
        lower = torch.where(mass > target, mid, lower)
        upper = torch.where(mass > target, upper, mid)

    projected = (flat - upper).clamp(min=0.0, max=1.0)
    return projected.view_as(raw)


def build_allocation_budget_v2(
    allocation_map: torch.Tensor,
    *,
    budget_rho: float,
    temperature: float,
) -> dict[str, torch.Tensor]:
    base_budget = build_allocation_budget(
        allocation_map,
        budget_rho=budget_rho,
        temperature=temperature,
    )
    batch = allocation_map.shape[0]
    n_pixels = allocation_map[0].numel()
    target_mass = torch.full(
        (batch, 1),
        float(budget_rho) * float(n_pixels),
        dtype=allocation_map.dtype,
        device=allocation_map.device,
    )
    raw_soft = torch.sigmoid((allocation_map - base_budget["threshold"]) / float(temperature))
    soft_weight = _project_capped_simplex(raw_soft, target_mass)
    return {
        "hard_mask": base_budget["hard_mask"],
        "soft_weight": soft_weight,
        "threshold": base_budget["threshold"],
    }


def build_slice_membership_maps(
    *,
    image: torch.Tensor,
    mask: torch.Tensor,
    boundary_band_width: int,
    small_object_area_threshold: float,
    blurry_boundary_threshold: float,
) -> dict[str, torch.Tensor]:
    mask = _ensure_single_channel(mask)
    boundary_band = compute_boundary_band(mask, width=boundary_band_width)
    area_fraction = compute_polyp_area_fraction(mask)
    boundary_clarity = compute_boundary_clarity(image, mask, width=boundary_band_width)

    small = mask * (area_fraction <= float(small_object_area_threshold)).float()
    blurry = boundary_band * (boundary_clarity <= float(blurry_boundary_threshold)).float()
    hard = torch.maximum(small, blurry)
    easy = (1.0 - hard).clamp(min=0.0, max=1.0)
    return {
        "small": small,
        "blurry": blurry,
        "easy": easy,
    }


def compute_slice_floor_penalty(
    soft_weight: torch.Tensor,
    *,
    slices: dict[str, torch.Tensor],
    floor_small: float,
    floor_blurry: float,
    floor_easy: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    if soft_weight.ndim != 4 or soft_weight.shape[1] != 1:
        raise ValueError(
            f"soft_weight must have shape (B, 1, H, W), got {soft_weight.shape}."
        )

    stats: dict[str, float] = {}
    penalties: list[torch.Tensor] = []
    for name, floor in (
        ("small", float(floor_small)),
        ("blurry", float(floor_blurry)),
        ("easy", float(floor_easy)),
    ):
        slice_mask = _ensure_single_channel(slices[name]).to(soft_weight.device)
        slice_sum = slice_mask.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
        slice_mean = (soft_weight * slice_mask).sum(dim=(2, 3), keepdim=True) / slice_sum
        stats[f"slice_mass_{name}"] = float(slice_mean.mean().item())
        stats[name] = stats[f"slice_mass_{name}"]
        penalties.append(torch.relu(torch.tensor(floor, device=soft_weight.device) - slice_mean).mean())
        stats[f"slice_floor_{name}_satisfied"] = int(stats[f"slice_mass_{name}"] >= floor)

    penalty = sum(penalties)
    return penalty, stats
