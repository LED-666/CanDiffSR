"""CLR-Relative Multi-Level DINOv3 Adversarial Discriminator for CanDiffSR."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from candiffsr.models.dino import FrozenDINOv3ConvNeXt


def _translate(image: torch.Tensor, offset_x: torch.Tensor, offset_y: torch.Tensor) -> torch.Tensor:
    batch, grid_x, grid_y = torch.meshgrid(
        torch.arange(image.size(0), dtype=torch.long, device=image.device),
        torch.arange(image.size(2), dtype=torch.long, device=image.device),
        torch.arange(image.size(3), dtype=torch.long, device=image.device),
        indexing="ij",
    )
    grid_x = torch.clamp(grid_x + offset_x + 1, 0, image.size(2) + 1)
    grid_y = torch.clamp(grid_y + offset_y + 1, 0, image.size(3) + 1)
    padded = F.pad(image, (1, 1, 1, 1))
    return padded.permute(0, 2, 3, 1).contiguous()[batch, grid_x, grid_y].permute(0, 3, 1, 2)


def diff_augment_pair(
    image: torch.Tensor,
    anchor: torch.Tensor,
    policy: str = "color,translation,cutout",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply identical random DiffAugment transforms to an aligned (candidate, CLR) pair."""
    if image.shape != anchor.shape:
        raise ValueError(f"Candidate and CLR shapes differ: {image.shape} vs {anchor.shape}.")
    if not policy:
        return image, anchor

    for op in policy.split(","):
        if op == "color":
            shift = torch.rand(image.size(0), 1, 1, 1, dtype=image.dtype, device=image.device) - 0.5
            image, anchor = image + shift, anchor + shift

            sat = torch.rand_like(shift) * 2.0
            im_m, an_m = image.mean(dim=1, keepdim=True), anchor.mean(dim=1, keepdim=True)
            image = (image - im_m) * sat + im_m
            anchor = (anchor - an_m) * sat + an_m

            con = torch.rand_like(shift) + 0.5
            im_m = image.mean(dim=(1, 2, 3), keepdim=True)
            an_m = anchor.mean(dim=(1, 2, 3), keepdim=True)
            image = (image - im_m) * con + im_m
            anchor = (anchor - an_m) * con + an_m
        elif op == "translation":
            sx = int(image.size(2) * 0.125 + 0.5)
            sy = int(image.size(3) * 0.125 + 0.5)
            ox = torch.randint(-sx, sx + 1, (image.size(0), 1, 1), device=image.device)
            oy = torch.randint(-sy, sy + 1, (image.size(0), 1, 1), device=image.device)
            image, anchor = _translate(image, ox, oy), _translate(anchor, ox, oy)
        elif op == "cutout":
            ch = int(image.size(2) * 0.5 + 0.5)
            cw = int(image.size(3) * 0.5 + 0.5)
            ox = torch.randint(0, image.size(2) + (1 - ch % 2), (image.size(0), 1, 1), device=image.device)
            oy = torch.randint(0, image.size(3) + (1 - cw % 2), (image.size(0), 1, 1), device=image.device)
            b, gx, gy = torch.meshgrid(
                torch.arange(image.size(0), dtype=torch.long, device=image.device),
                torch.arange(ch, dtype=torch.long, device=image.device),
                torch.arange(cw, dtype=torch.long, device=image.device),
                indexing="ij",
            )
            gx = torch.clamp(gx + ox - ch // 2, 0, image.size(2) - 1)
            gy = torch.clamp(gy + oy - cw // 2, 0, image.size(3) - 1)
            mask = torch.ones(image.size(0), 1, image.size(2), image.size(3), dtype=image.dtype, device=image.device)
            mask[b, :, gx, gy] = 0.0
            image, anchor = image * mask, anchor * mask
        else:
            raise ValueError(f"Unsupported DiffAugment operation: {op!r}")

    return image.contiguous(), anchor.contiguous()


class BlurPool(nn.Module):
    def __init__(self, channels: int, filter_size: int = 4, stride: int = 2):
        super().__init__()
        coeffs = {4: [1.0, 3.0, 3.0, 1.0]}[filter_size]
        values = np.asarray(coeffs, dtype=np.float32)
        kernel = torch.tensor(values[:, None] * values[None, :])
        kernel = kernel / kernel.sum()
        self.register_buffer("filter", kernel[None, None].repeat(channels, 1, 1, 1))
        self.pad = nn.ZeroPad2d((filter_size - 1) // 2)
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padded = self.pad(x)
        mh = max(self.filter.shape[-2] - padded.shape[-2], 0)
        mw = max(self.filter.shape[-1] - padded.shape[-1], 0)
        if mh or mw:
            padded = F.pad(padded, (0, mw, 0, mh))
        return F.conv2d(padded, self.filter, stride=self.stride, groups=x.shape[1])


class MultiLevelDiscriminatorHead(nn.Module):
    def __init__(self, channels: tuple[int, int, int], resolution: int = 512):
        super().__init__()
        if resolution not in {512, 1024}:
            raise ValueError("CLRRelativeDINODiscriminator supports 512 or 1024 resolution.")
        configs = (
            (((0.5, 1.0, 1.0, 1.0), (1, 2, 2, 2)), ((0.5, 0.5, 1.0, 1.0), (1, 1, 2, 2)), ((0.5, 0.5, 0.5, 1.0), (1, 1, 1, 2)))
            if resolution == 1024
            else (((0.5, 1.0, 1.0), (2, 2, 2)), ((0.5, 0.5, 1.0), (1, 2, 2)), ((0.5, 0.5, 0.5), (1, 1, 2)))
        )
        self.decoders = nn.ModuleList(
            self._build_head(ch, ratios, strides)
            for ch, (ratios, strides) in zip(channels, configs)
        )

    @staticmethod
    def _build_head(channels: int, ratios: tuple[float, ...], strides: tuple[int, ...]) -> nn.Sequential:
        layers = []
        current = channels
        for ratio, stride in zip(ratios, strides):
            out = int(current * ratio)
            layers.extend(
                [
                    BlurPool(current),
                    spectral_norm(nn.Conv2d(current, out, kernel_size=3, stride=stride, padding=1)),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )
            current = out
        layers.extend([BlurPool(current), spectral_norm(nn.Conv2d(current, 1, kernel_size=1))])
        return nn.Sequential(*layers)

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        return [decoder(feat).squeeze(1) for decoder, feat in zip(self.decoders, features)]


class CLRRelativeDINODiscriminator(nn.Module):
    """Multi-level DINOv3 discriminator scoring feature increments relative to CLR."""

    def __init__(
        self,
        dinov3_repo: str,
        weights_path: str,
        resolution: int = 512,
        real_label: float = 0.8,
        policy: str = "color,translation,cutout",
    ):
        super().__init__()
        self.backbone = FrozenDINOv3ConvNeXt(repo_path=dinov3_repo, weights_path=weights_path)
        self.head = MultiLevelDiscriminatorHead(channels=self.backbone.channels, resolution=resolution)
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.real_label = float(real_label)
        self.policy = str(policy)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def set_discriminator_requires_grad(self, enabled: bool):
        self.head.requires_grad_(enabled)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return list(self.head.parameters())

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return self.head.state_dict()

    def load_trainable_state_dict(self, state_dict: dict[str, torch.Tensor]):
        self.head.load_state_dict(state_dict, strict=True)

    def forward(
        self,
        image: torch.Tensor,
        anchor: torch.Tensor,
        *,
        for_real: bool = True,
        for_generator: bool = False,
    ) -> torch.Tensor:
        cand, clr = diff_augment_pair(image, anchor, self.policy)
        cand_feats = self.backbone.extract_multistage(cand)
        with torch.no_grad():
            clr_feats = self.backbone.extract_multistage(clr)
        rel_feats = [c - a.detach() for c, a in zip(cand_feats, clr_feats)]

        logits = self.head(rel_feats)
        target_val = self.real_label if (for_real or for_generator) else 0.0
        total = 0.0
        for level in logits:
            loss = self.bce(level, torch.full_like(level, target_val))
            if loss.ndim > 2:
                loss = loss.mean((1, 2)).reshape(-1, 1)
            total = total + loss
        return total.mean()
