"""Dice, focal and multi-head damage losses."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = torch.sigmoid(logits.float())
    dims = tuple(range(1, probability.ndim))
    intersection = (probability * target.float()).sum(dim=dims)
    denominator = probability.sum(dim=dims) + target.float().sum(dim=dims)
    return 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0)).mean()


def focal_bce(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    target = target.float()
    bce = F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none")
    probability = torch.sigmoid(logits.float())
    pt = probability * target + (1.0 - probability) * (1.0 - target)
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    return (alpha_t * (1.0 - pt).pow(gamma) * bce).mean()


class LocalizationLoss(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.dice_weight = float(config.get("dice_weight", 1.0))
        self.focal_weight = float(config.get("focal_weight", 1.0))
        self.focal_gamma = float(config.get("focal_gamma", 2.0))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        dice = soft_dice_loss(logits, target)
        focal = focal_bce(logits, target, gamma=self.focal_gamma)
        total = self.dice_weight * dice + self.focal_weight * focal
        return total, {"dice_loss": float(dice.detach()), "focal": float(focal.detach())}


class DamageLoss(nn.Module):
    def __init__(self, config: dict, class_weights: torch.Tensor) -> None:
        super().__init__()
        self.class_weights = class_weights.float()
        self.four_class_weight = float(config.get("four_class_weight", 1.0))
        self.ordinal_weight = float(config.get("ordinal_weight", 1.0))
        self.binary_weight = float(config.get("binary_damage_weight", 0.5))
        self.mask_weight = float(config.get("dice_mask_weight", 0.5))
        self.focal_gamma = float(config.get("focal_gamma", 2.0))

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        labels: torch.Tensor,
        mask_target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        weights = self.class_weights.to(outputs["logits"].device)
        classification = F.cross_entropy(outputs["logits"], labels, weight=weights)
        ordinal_target = torch.stack(
            [(labels >= threshold).float() for threshold in (1, 2, 3)],
            dim=1,
        )
        ordinal = F.binary_cross_entropy_with_logits(outputs["ordinal"], ordinal_target)
        binary = F.binary_cross_entropy_with_logits(
            outputs["damage"], (labels > 0).float()
        )
        mask_dice = soft_dice_loss(outputs["mask_logits"], mask_target)
        mask_focal = focal_bce(
            outputs["mask_logits"], mask_target, gamma=self.focal_gamma
        )
        total = (
            self.four_class_weight * classification
            + self.ordinal_weight * ordinal
            + self.binary_weight * binary
            + self.mask_weight * (mask_dice + mask_focal)
        )
        return total, {
            "four_class": float(classification.detach()),
            "ordinal": float(ordinal.detach()),
            "binary": float(binary.detach()),
            "mask_dice": float(mask_dice.detach()),
            "mask_focal": float(mask_focal.detach()),
        }
