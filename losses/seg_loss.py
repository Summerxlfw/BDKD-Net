"""Standard BCE + Dice loss for segmentation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BceDiceLoss(nn.Module):
    """Weighted combination of BCE and Dice losses."""

    def __init__(
        self, bce_weight: float = 1.0, dice_weight: float = 1.0, smooth: float = 1.0
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # 使用 binary_cross_entropy_with_logits 兼容 AMP autocast。
        # pred 为 logits（未经 sigmoid），BCE 内部会做 sigmoid。
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction="mean")
        prob = torch.sigmoid(pred)
        dice = self._dice_loss(prob, target)
        return self.bce_weight * bce + self.dice_weight * dice

    def _dice_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Use clamped pred to avoid numerical issues at extreme values.
        pred_flat = pred.reshape(-1)
        target_flat = target.reshape(-1)
        intersection = (pred_flat * target_flat).sum()
        denominator = pred_flat.sum() + target_flat.sum() + self.smooth
        dice = (2.0 * intersection + self.smooth) / denominator
        return 1.0 - dice
