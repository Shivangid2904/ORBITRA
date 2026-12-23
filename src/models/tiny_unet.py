"""Tiny U-Net feasibility prototype (Task 1.8).

Deliberately small 4-channel -> 4-class segmentation model used ONLY to
verify the PyTorch -> ONNX -> ONNX Runtime pipeline on CPU. This is NOT
the final ORBITRA architecture (U-Net + MobileNetV3 encoder is a
separate, later decision) and has no pretrained weights.
"""

from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    """Two 3x3 conv + GroupNorm + ReLU blocks (GroupNorm: batch-size safe)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TinyUNet(nn.Module):
    """Minimal U-Net: 4 -> 4 classes, widths [8, 16, 32].

    Input ``(N, 4, H, W)`` -> logits ``(N, 4, H, W)``.
    Designed for 64x64 smoke inputs; fully convolutional so other
    sizes divisible by 4 also work.
    """

    def __init__(self, in_channels: int = 4, num_classes: int = 4,
                 widths: tuple[int, int, int] = (8, 16, 32)) -> None:
        super().__init__()
        w1, w2, w3 = widths
        self.enc1 = ConvBlock(in_channels, w1)
        self.enc2 = ConvBlock(w1, w2)
        self.bottleneck = ConvBlock(w2, w3)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(w3, w2, 2, stride=2)
        self.dec2 = ConvBlock(w3, w2)   # w3 channels after skip concat
        self.up1 = nn.ConvTranspose2d(w2, w1, 2, stride=2)
        self.dec1 = ConvBlock(w2, w1)   # w2 channels after skip concat
        self.head = nn.Conv2d(w1, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        b = self.bottleneck(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
