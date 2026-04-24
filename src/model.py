"""Small PyTorch models for flow-field super-resolution."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FlowSuperResolutionCNN(nn.Module):
    """Upsample low-resolution flow fields and refine them with CNN layers."""

    def __init__(self, in_channels: int = 3, out_channels: int = 3, base_channels: int = 32) -> None:
        super().__init__()
        self.encoder1 = ConvBlock(in_channels, base_channels)
        self.encoder2 = ConvBlock(base_channels, base_channels * 2)
        self.decoder = nn.Sequential(
            nn.Conv2d(base_channels * 2 + base_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, output_size: tuple[int, int] | None = None) -> torch.Tensor:
        if output_size is None:
            output_size = (x.shape[-2] * 4, x.shape[-1] * 4)
        x_up = F.interpolate(x, size=output_size, mode="bicubic", align_corners=False)
        e1 = self.encoder1(x_up)
        pooled = F.avg_pool2d(e1, kernel_size=2)
        e2 = self.encoder2(pooled)
        e2_up = F.interpolate(e2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        residual = self.decoder(torch.cat([e1, e2_up], dim=1))
        return x_up + residual
