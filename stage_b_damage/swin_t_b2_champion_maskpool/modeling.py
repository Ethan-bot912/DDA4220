"""Champion-style shared Swin-T U-Net with late temporal fusion."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import Swin_T_Weights, swin_t


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.block(value)


class SwinUNetBackbone(nn.Module):
    """Swin-T encoder and a lightweight U-Net decoder.

    Features are tapped after each Swin stage.  The decoder returns a
    half-resolution feature map so the temporal fusion is performed before the
    final building-mask upsample.
    """

    def __init__(self, *, pretrained: bool = True) -> None:
        super().__init__()
        weights: Any = Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
        self.swin = swin_t(weights=weights)
        self.dec3 = ConvBlock(768 + 384, 256)
        self.dec2 = ConvBlock(256 + 192, 128)
        self.dec1 = ConvBlock(128 + 96, 96)
        self.final_up = ConvBlock(96, 64)

    @staticmethod
    def _nchw(value: torch.Tensor) -> torch.Tensor:
        return value.permute(0, 3, 1, 2).contiguous()

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        value = image
        features = list(self.swin.features.children())
        for module in features[:2]:
            value = module(value)
        stage1 = self._nchw(value)
        for module in features[2:4]:
            value = module(value)
        stage2 = self._nchw(value)
        for module in features[4:6]:
            value = module(value)
        stage3 = self._nchw(value)
        for module in features[6:8]:
            value = module(value)
        value = self.swin.norm(value)
        stage4 = self._nchw(value)

        decoded = self.dec3(
            torch.cat(
                (F.interpolate(stage4, size=stage3.shape[-2:], mode="bilinear", align_corners=False), stage3),
                dim=1,
            )
        )
        decoded = self.dec2(
            torch.cat(
                (F.interpolate(decoded, size=stage2.shape[-2:], mode="bilinear", align_corners=False), stage2),
                dim=1,
            )
        )
        decoded = self.dec1(
            torch.cat(
                (F.interpolate(decoded, size=stage1.shape[-2:], mode="bilinear", align_corners=False), stage1),
                dim=1,
            )
        )
        decoded = self.final_up(
            F.interpolate(decoded, scale_factor=2.0, mode="bilinear", align_corners=False)
        )
        return decoded


class MaskHead(nn.Module):
    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.conv = ConvBlock(channels, 32)
        self.output = nn.Conv2d(32, 1, 1)

    def forward(self, features: torch.Tensor, size: int) -> torch.Tensor:
        value = self.conv(features)
        value = F.interpolate(value, size=(size, size), mode="bilinear", align_corners=False)
        return self.output(value)


class ChampionLocalizationModel(nn.Module):
    def __init__(self, *, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = SwinUNetBackbone(pretrained=pretrained)
        self.mask_head = MaskHead(64)

    def forward(self, pre: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(pre)
        mask_logits = self.mask_head(features, int(pre.shape[-1]))
        return {"mask_logits": mask_logits, "decoder": features}


class ChampionDamageModel(nn.Module):
    def __init__(
        self,
        *,
        pretrained: bool = True,
        num_classes: int = 4,
        head_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone = SwinUNetBackbone(pretrained=pretrained)
        self.mask_head = MaskHead(64)
        self.fusion = nn.Sequential(
            nn.Conv2d(64 * 3, 128, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            ConvBlock(128, 128),
        )
        self.dropout = nn.Dropout(head_dropout)
        self.four_class_head = nn.Linear(128, num_classes)
        self.ordinal_head = nn.Linear(128, 3)
        self.binary_head = nn.Linear(128, 1)

    @staticmethod
    def masked_mean(features: torch.Tensor, mask_logits: torch.Tensor) -> torch.Tensor:
        mask = torch.sigmoid(
            F.interpolate(
                mask_logits,
                size=features.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        )
        denominator = mask.sum(dim=(-2, -1)).clamp_min(1.0)
        return (features * mask).sum(dim=(-2, -1)) / denominator

    def forward(
        self,
        pre: torch.Tensor,
        post: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        pre_features = self.backbone(pre)
        pre_mask_logits = self.mask_head(pre_features, int(pre.shape[-1]))
        post_features = self.backbone(post)
        difference = torch.abs(post_features - pre_features)
        fused = self.fusion(torch.cat((pre_features, post_features, difference), dim=1))
        pooled = self.masked_mean(fused, pre_mask_logits)
        pooled_drop = self.dropout(pooled)
        return {
            "logits": self.four_class_head(pooled_drop),
            "ordinal": self.ordinal_head(pooled_drop),
            "damage": self.binary_head(pooled_drop).squeeze(1),
            "mask_logits": pre_mask_logits,
            "pooled_features": pooled,
        }


def load_localization_weights(
    model: ChampionDamageModel,
    checkpoint_path: str,
    expected_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model") or checkpoint.get("state_dict") or checkpoint
    if not isinstance(state, dict):
        raise TypeError("Localization checkpoint does not contain model weights")
    checkpoint_manifest_sha256 = checkpoint.get("manifest_sha256")
    if (
        expected_manifest_sha256 is not None
        and checkpoint_manifest_sha256 != expected_manifest_sha256
    ):
        raise RuntimeError(
            "Localization checkpoint manifest differs from the current experiment: "
            f"checkpoint={checkpoint_manifest_sha256!r}, "
            f"expected={expected_manifest_sha256!r}"
        )
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing = {
        "fusion.0.weight",
        "fusion.1.weight",
        "fusion.1.bias",
        "fusion.1.running_mean",
        "fusion.1.running_var",
        "fusion.1.num_batches_tracked",
        "fusion.3.block.0.weight",
        "fusion.3.block.1.weight",
        "fusion.3.block.1.bias",
        "fusion.3.block.1.running_mean",
        "fusion.3.block.1.running_var",
        "fusion.3.block.1.num_batches_tracked",
        "fusion.3.block.3.weight",
        "fusion.3.block.4.weight",
        "fusion.3.block.4.bias",
        "fusion.3.block.4.running_mean",
        "fusion.3.block.4.running_var",
        "fusion.3.block.4.num_batches_tracked",
        "four_class_head.weight",
        "four_class_head.bias",
        "ordinal_head.weight",
        "ordinal_head.bias",
        "binary_head.weight",
        "binary_head.bias",
    }
    disallowed = [name for name in missing if name not in allowed_missing]
    if unexpected or disallowed:
        raise RuntimeError(
            f"Localization checkpoint is incompatible: unexpected={unexpected[:10]}, missing={disallowed[:10]}"
        )
    return {
        "checkpoint": checkpoint_path,
        "loaded_tensors": len(state) - len(unexpected),
        "new_tensor_count": len(missing),
        "epoch": checkpoint.get("epoch"),
        "manifest_sha256": checkpoint_manifest_sha256,
        "config_sha256": checkpoint.get("config_sha256"),
    }
