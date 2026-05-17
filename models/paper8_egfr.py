"""Paper 8 EGFR-Net pilot modules.

These blocks are local, paper-specific adaptations for the edge/frequency
funnel. They intentionally avoid importing vendor modules directly.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoder import LightweightDecoder


def _validate_feature(x: torch.Tensor, name: str = "x") -> None:
    if x.ndim != 4:
        raise ValueError(f"{name} must have shape (B, C, H, W), got {x.shape}.")


class SobelEdgeEnhancer(nn.Module):
    """Depthwise Sobel edge response with a lightweight residual projection."""

    def __init__(self, channels: int, residual_scale: float = 1.0) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError("channels must be positive.")
        if residual_scale <= 0.0:
            raise ValueError("residual_scale must be positive.")
        self.channels = int(channels)
        self.residual_scale = float(residual_scale)
        self.edge_project = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        kernel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ).view(1, 1, 3, 3)
        kernel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]
        ).view(1, 1, 3, 3)
        self.register_buffer("kernel_x", kernel_x, persistent=False)
        self.register_buffer("kernel_y", kernel_y, persistent=False)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        _validate_feature(x)
        gray = x.mean(dim=1, keepdim=True)
        grad_x = F.conv2d(gray, self.kernel_x.to(dtype=x.dtype), padding=1)
        grad_y = F.conv2d(gray, self.kernel_y.to(dtype=x.dtype), padding=1)
        edge_response = torch.sqrt(grad_x.square() + grad_y.square() + 1e-8)
        denom = edge_response.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        edge_response = edge_response / denom
        edge_feat = self.edge_project(torch.cat([x, edge_response], dim=1))
        feat = x + self.residual_scale * edge_feat
        return {
            "feat": feat,
            "edge_feat": edge_feat,
            "edge_response": edge_response,
            "edge_response_mean": edge_response.flatten(1).mean(dim=1),
        }


class FrequencyResidualEnhancer(nn.Module):
    """High-frequency residual branch using local low-pass subtraction."""

    def __init__(
        self,
        channels: int,
        pooling_kernel: int = 5,
        residual_scale: float = 1.0,
        efficient: bool = False,
    ) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError("channels must be positive.")
        if pooling_kernel <= 1 or pooling_kernel % 2 == 0:
            raise ValueError("pooling_kernel must be an odd integer > 1.")
        if residual_scale <= 0.0:
            raise ValueError("residual_scale must be positive.")

        self.pooling_kernel = int(pooling_kernel)
        self.residual_scale = float(residual_scale)
        groups = channels if efficient else 1
        self.frequency_project = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=groups),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        _validate_feature(x)
        low_pass = F.avg_pool2d(
            x,
            kernel_size=self.pooling_kernel,
            stride=1,
            padding=self.pooling_kernel // 2,
        )
        high_frequency = x - low_pass
        frequency_feat = self.frequency_project(high_frequency)
        feat = x + self.residual_scale * frequency_feat
        return {
            "feat": feat,
            "frequency_feat": frequency_feat,
            "high_frequency": high_frequency,
            "frequency_energy": high_frequency.square().flatten(1).mean(dim=1),
        }


class EdgeFrequencyGatedFusion(nn.Module):
    """Compare naive concat against artifact-free edge-gated frequency fusion."""

    def __init__(self, channels: int, hidden_channels: int | None = None) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError("channels must be positive.")
        hidden = int(hidden_channels or max(8, channels // 2))
        self.concat_project = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 3, hidden, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )
        self.gated_project = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        *,
        feat: torch.Tensor,
        edge_feat: torch.Tensor,
        frequency_feat: torch.Tensor,
        mode: str = "gated",
    ) -> dict[str, torch.Tensor]:
        _validate_feature(feat, "feat")
        if edge_feat.shape != feat.shape or frequency_feat.shape != feat.shape:
            raise ValueError("edge_feat and frequency_feat must match feat shape.")
        stacked = torch.cat([feat, edge_feat, frequency_feat], dim=1)

        if mode == "concat":
            out = self.concat_project(stacked)
            gate = torch.full(
                (feat.shape[0], 1, feat.shape[2], feat.shape[3]),
                0.5,
                device=feat.device,
                dtype=feat.dtype,
            )
        elif mode == "gated":
            gate = torch.sigmoid(self.gate(stacked))
            gated_frequency = frequency_feat * gate
            out = self.gated_project(torch.cat([edge_feat, gated_frequency], dim=1))
        else:
            raise ValueError(f"Unknown fusion mode: {mode}.")

        return {
            "feat": feat + out,
            "gate": gate,
            "fusion_gate_mean": gate.flatten(1).mean(dim=1),
        }


class _EGFRVariant(nn.Module):
    def __init__(self, variant: str, channels: int) -> None:
        super().__init__()
        self.variant = variant
        self.edge = SobelEdgeEnhancer(channels)
        self.frequency = FrequencyResidualEnhancer(
            channels,
            pooling_kernel=3 if variant in {"M4", "M6"} else 5,
            efficient=variant in {"M5", "M6", "efficient_F"},
        )
        self.fusion = EdgeFrequencyGatedFusion(channels)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.variant == "Base":
            return {"feat": x}
        edge = self.edge(x)
        freq_input = edge["feat"] if self.variant in {"M3", "M6"} else x
        freq = self.frequency(freq_input)
        if self.variant in {"M1", "E-best"}:
            return {**edge, "feat": edge["feat"]}
        if self.variant in {"M2", "F-best", "efficient_F"}:
            return {**freq, "feat": freq["feat"]}
        fusion_mode = "concat" if self.variant in {"M4", "E_F_concat"} else "gated"
        fused = self.fusion(
            feat=x,
            edge_feat=edge["edge_feat"],
            frequency_feat=freq["frequency_feat"],
            mode=fusion_mode,
        )
        return {
            **edge,
            **freq,
            **fused,
            "feat": fused["feat"],
        }


def build_egfr_module(variant: str, channels: int) -> nn.Module:
    """Build one EGFR funnel candidate by stable variant name."""
    aliases = {
        "E+F concat": "E_F_concat",
        "E-gated F": "E_gated_F",
        "efficient-F variant": "efficient_F",
    }
    normalized = aliases.get(variant, variant)
    valid = {
        "Base",
        "M1",
        "M2",
        "M3",
        "M4",
        "M5",
        "M6",
        "E-best",
        "F-best",
        "E_F_concat",
        "E_gated_F",
        "efficient_F",
    }
    if normalized not in valid:
        raise ValueError(f"Unknown EGFR variant: {variant}.")
    return _EGFRVariant(normalized, channels)


class EGFRDecoder(nn.Module):
    """FPN decoder plus selectable EGFR funnel block."""

    def __init__(
        self,
        encoder_channels: list[int],
        decoder_dim: int = 128,
        variant: str = "Base",
    ) -> None:
        super().__init__()
        self.decoder = LightweightDecoder(encoder_channels, decoder_dim=decoder_dim)
        self.egfr = build_egfr_module(variant, channels=decoder_dim)

    def forward(self, features: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        decoded = self.decoder(features)
        return self.egfr(decoded)
