"""Paper 10 BDKD-Net pilot modules."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.morphology import compute_boundary_band


class PartialConv3DetailAdapter(nn.Module):
    """Partial 3x3 detail adapter inspired by lightweight student blocks."""

    def __init__(self, channels: int, division: int = 4) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError("channels must be positive.")
        if division <= 0:
            raise ValueError("division must be positive.")
        partial_channels = max(1, channels // division)
        self.partial_channels = partial_channels
        self.partial_conv = nn.Sequential(
            nn.Conv2d(partial_channels, partial_channels, kernel_size=3, padding=1, groups=partial_channels),
            nn.Conv2d(partial_channels, partial_channels, kernel_size=1),
            nn.BatchNorm2d(partial_channels),
            nn.ReLU(inplace=True),
        )
        self.mix = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(f"x must have shape (B, C, H, W), got {x.shape}.")
        detail, bypass = torch.split(
            x,
            [self.partial_channels, x.shape[1] - self.partial_channels],
            dim=1,
        )
        detail = self.partial_conv(detail)
        mixed = self.mix(torch.cat([detail, bypass], dim=1))
        detail_residual = mixed - x
        return {
            "feat": x + detail_residual,
            "detail_residual": detail_residual,
            "detail_energy": detail_residual.square().flatten(1).mean(dim=1),
        }


class BoundaryProbabilityDistiller(nn.Module):
    """Distill teacher probabilities on a boundary band."""

    def __init__(self, band_width: int = 3) -> None:
        super().__init__()
        if band_width <= 0:
            raise ValueError("band_width must be positive.")
        self.band_width = int(band_width)

    def forward(
        self,
        *,
        student_prob: torch.Tensor,
        teacher_prob: torch.Tensor,
    ) -> dict[str, torch.Tensor | float]:
        if student_prob.ndim != 4 or student_prob.shape[1] != 1:
            raise ValueError("student_prob must have shape (B, 1, H, W).")
        if teacher_prob.ndim != 4 or teacher_prob.shape[1] != 1:
            raise ValueError("teacher_prob must have shape (B, 1, H, W).")
        if teacher_prob.shape[-2:] != student_prob.shape[-2:]:
            teacher_prob = F.interpolate(
                teacher_prob,
                size=student_prob.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        teacher_mask = (teacher_prob.detach() > 0.5).float()
        boundary_support = compute_boundary_band(teacher_mask, width=self.band_width).float()
        support = boundary_support.sum().clamp(min=1.0)
        loss_map = F.binary_cross_entropy(
            student_prob.clamp(1e-6, 1.0 - 1e-6),
            teacher_prob.detach().clamp(0.0, 1.0),
            reduction="none",
        )
        loss = (loss_map * boundary_support).sum() / support
        return {
            "loss": loss,
            "boundary_support": boundary_support,
            "support_fraction": float(boundary_support.mean().item()),
        }


class DetailFeatureAligner(nn.Module):
    """Align student detail features to teacher decoder features."""

    def __init__(self, student_channels: int, teacher_channels: int) -> None:
        super().__init__()
        if student_channels <= 0 or teacher_channels <= 0:
            raise ValueError("student_channels and teacher_channels must be positive.")
        self.project = nn.Conv2d(student_channels, teacher_channels, kernel_size=1)

    def forward(
        self,
        *,
        student_feat: torch.Tensor,
        teacher_feat: torch.Tensor,
        weight_map: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        projected = self.project(student_feat)
        if teacher_feat.shape[-2:] != projected.shape[-2:]:
            teacher_feat = F.interpolate(
                teacher_feat.detach(),
                size=projected.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        if weight_map.shape[-2:] != projected.shape[-2:]:
            weight_map = F.interpolate(
                weight_map,
                size=projected.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        support = weight_map.sum().clamp(min=1.0)
        loss_map = (projected - teacher_feat.detach()).square().mean(dim=1, keepdim=True)
        return {
            "loss": (loss_map * weight_map).sum() / support,
            "projected_student": projected,
        }


class ErrorAwareDistillationGate(nn.Module):
    """Weight KD where teacher/target disagreement or student uncertainty is high."""

    def __init__(self, min_weight: float = 0.05) -> None:
        super().__init__()
        if not 0.0 <= min_weight < 1.0:
            raise ValueError("min_weight must be in [0, 1).")
        self.min_weight = float(min_weight)

    def forward(
        self,
        *,
        student_prob: torch.Tensor,
        teacher_prob: torch.Tensor,
        target_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if teacher_prob.shape[-2:] != student_prob.shape[-2:]:
            teacher_prob = F.interpolate(
                teacher_prob,
                size=student_prob.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        uncertainty = 4.0 * student_prob * (1.0 - student_prob)
        disagreement = (student_prob - teacher_prob.detach()).abs()
        if target_mask is not None:
            if target_mask.shape[-2:] != student_prob.shape[-2:]:
                target_mask = F.interpolate(
                    target_mask.float(),
                    size=student_prob.shape[-2:],
                    mode="nearest",
                )
            teacher_error = (teacher_prob.detach() - target_mask.float()).abs()
        else:
            teacher_error = torch.zeros_like(disagreement)
        gate = torch.maximum(uncertainty, torch.maximum(disagreement, teacher_error))
        gate = self.min_weight + (1.0 - self.min_weight) * gate.clamp(0.0, 1.0)
        return {
            "gate": gate,
            "gate_mean": gate.flatten(1).mean(dim=1),
        }


class ResponseDistiller(nn.Module):
    """Temperature-scaled response distillation for segmentation logits."""

    def __init__(self, temperature: float = 2.0) -> None:
        super().__init__()
        if temperature <= 0.0:
            raise ValueError("temperature must be positive.")
        self.temperature = float(temperature)

    def forward(
        self,
        *,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        weight_map: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if teacher_logits.shape[-2:] != student_logits.shape[-2:]:
            teacher_logits = F.interpolate(
                teacher_logits,
                size=student_logits.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        t = self.temperature
        student_log_prob = F.log_softmax(student_logits / t, dim=1)
        teacher_prob = F.softmax(teacher_logits.detach() / t, dim=1)
        loss_map = F.kl_div(student_log_prob, teacher_prob, reduction="none").sum(dim=1, keepdim=True) * (t * t)
        if weight_map is not None:
            if weight_map.shape[-2:] != loss_map.shape[-2:]:
                weight_map = F.interpolate(
                    weight_map,
                    size=loss_map.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            loss = (loss_map * weight_map).sum() / weight_map.sum().clamp(min=1.0)
        else:
            loss = loss_map.mean()
        return {"loss": loss}
