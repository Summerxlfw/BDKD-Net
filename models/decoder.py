"""Lightweight FPN-style decoder."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LightweightDecoder(nn.Module):
    """FPN-like decoder with top-down fusion and lateral connections."""

    def __init__(self, encoder_channels: list[int], decoder_dim: int = 64) -> None:
        super().__init__()
        self.decoder_dim = decoder_dim
        self.lateral_convs = nn.ModuleList(
            [nn.Conv2d(ch, decoder_dim, kernel_size=1) for ch in encoder_channels]
        )
        self.smooth_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(decoder_dim, decoder_dim, kernel_size=3, padding=1),
                    nn.BatchNorm2d(decoder_dim),
                    nn.ReLU(inplace=True),
                )
                for _ in encoder_channels
            ]
        )

    def forward(
        self, features: list[torch.Tensor], return_intermediates: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if len(features) != len(self.lateral_convs):
            raise ValueError(
                f"Expected {len(self.lateral_convs)} feature levels, got {len(features)}."
            )

        laterals = [conv(feat) for conv, feat in zip(self.lateral_convs, features)]

        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i],
                size=laterals[i - 1].shape[2:],
                mode="bilinear",
                align_corners=False,
            )

        smoothed = [conv(lat) for conv, lat in zip(self.smooth_convs, laterals)]

        if return_intermediates:
            # Return finest level + all intermediate levels for deep supervision
            return smoothed[0], smoothed[1:]
        return smoothed[0]

