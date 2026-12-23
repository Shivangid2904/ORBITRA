"""ORBITRA Task 2.1 — U-Net + MobileNetV3-Large segmentation model.

Architecture (approved decision O9 — Option A + zero-init):

- Encoder: torchvision ``mobilenet_v3_large``.
- First conv adapted 3 -> 4 input channels; pretrained RGB weights are
  copied into channels 0-2 (B02, B03, B04) and the B08/NIR channel is
  zero-initialised, so the network starts functionally identical to the
  RGB-pretrained model and learns NIR usage during fine-tuning.
- Decoder: U-Net-style upsampling + skip fusion, widths [256, 128, 64, 32].

Contracts
---------
Input : (N, 4, H, W) float32 — B02, B03, B04, B08 reflectance, as
        produced by ``src.data.preprocessing.prepare_unet``.
        H and W must be divisible by 32 (encoder stride).
Output: (N, 4, H, W) float32 raw logits (no softmax).
        Classes: 0 Clear, 1 Thick Cloud, 2 Thin Cloud, 3 Cloud Shadow.
Labels: (N, H, W) int64 with 255 = ignore_index (see preprocessing).

Tests must construct with ``pretrained=False`` — no weight downloads.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from src.models.tiny_unet import ConvBlock, parameter_count  # noqa: F401  (re-export)

# Verified feature taps on torchvision 0.29.x (probe-checked, Task 2.1):
#   after idx 1  ->  16 ch  @ stride 2
#   after idx 3  ->  24 ch  @ stride 4
#   after idx 6  ->  40 ch  @ stride 8
#   after idx 12 -> 112 ch  @ stride 16
#   after idx 16 -> 960 ch  @ stride 32  (bottleneck / encoder head)
TAP_INDICES = (1, 3, 6, 12)  # bottleneck is simply the final encoder output


def adapt_stem_conv(conv: nn.Conv2d, in_channels: int = 4) -> nn.Conv2d:
    """Return a new input conv with ``in_channels`` inputs.

    Pretrained RGB weights are copied into the first three input
    channels; any additional channels are zero-initialised. Bias (if
    present) is preserved. The original conv is left unmodified.
    """
    old_w = conv.weight.detach()
    new = nn.Conv2d(in_channels, conv.out_channels, conv.kernel_size,
                    stride=conv.stride, padding=conv.padding,
                    dilation=conv.dilation, groups=conv.groups,
                    bias=conv.bias is not None)
    with torch.no_grad():
        n_copy = min(3, old_w.shape[1], in_channels)
        new.weight[:, :n_copy] = old_w[:, :n_copy]
        if in_channels > old_w.shape[1]:
            new.weight[:, old_w.shape[1]:] = 0.0
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


class UNetMobileNetV3(nn.Module):
    """4-class U-Net segmentation with MobileNetV3-Large encoder.

    Parameters
    ----------
    pretrained:
        ``True`` -> ImageNet-1K V1 weights (downloads ~21 MB once);
        ``False``/``None`` -> random init (tests, architecture checks).
    num_classes:
        Output channels (4 for CloudSEN12+).
    """

    def __init__(self, pretrained: bool = False, num_classes: int = 4,
                 decoder_widths: tuple[int, int, int, int] = (256, 128, 64, 32)) -> None:
        super().__init__()
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v3_large(weights=weights)

        # --- O9: adapt stem conv 3 -> 4 channels -------------------------
        stem_seq = backbone.features[0]          # Conv2dNormActivation
        stem_seq[0] = adapt_stem_conv(stem_seq[0], in_channels=4)

        self.encoder = backbone.features         # nn.Sequential, 17 blocks
        # encoder classifier/avgpool intentionally unused

        w1, w2, w3, w4 = decoder_widths
        # decoder stage k: upsample -> concat skip -> ConvBlock -> width
        self.up1 = nn.ConvTranspose2d(960, w1, 2, stride=2)   # /32 -> /16, +112
        self.dec1 = ConvBlock(w1 + 112, w1)
        self.up2 = nn.ConvTranspose2d(w1, w2, 2, stride=2)    # /16 -> /8,  +40
        self.dec2 = ConvBlock(w2 + 40, w2)
        self.up3 = nn.ConvTranspose2d(w2, w3, 2, stride=2)    # /8  -> /4,  +24
        self.dec3 = ConvBlock(w3 + 24, w3)
        self.up4 = nn.ConvTranspose2d(w3, w4, 2, stride=2)    # /4  -> /2,  +16
        self.dec4 = ConvBlock(w4 + 16, w4)
        self.up_out = nn.ConvTranspose2d(w4, w4, 2, stride=2)  # /2  -> /1
        self.head = nn.Conv2d(w4, num_classes, 1)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 4:
            raise ValueError(f"expected input (N,4,H,W), got {tuple(x.shape)}")
        h_img, w_img = x.shape[-2:]
        if h_img % 32 or w_img % 32:
            raise ValueError(
                f"spatial dims ({h_img},{w_img}) must be divisible by 32 "
                "(MobileNetV3 encoder stride)"
            )
        skips = []
        h = x
        for i, layer in enumerate(self.encoder):
            h = layer(h)
            if i in TAP_INDICES:
                skips.append(h)
        # h is now the bottleneck output (after idx 16, 960 ch @ /32)

        d1 = self.dec1(torch.cat([self.up1(h), skips[3]], dim=1))  # +112 @/16
        d2 = self.dec2(torch.cat([self.up2(d1), skips[2]], dim=1))  # +40  @/8
        d3 = self.dec3(torch.cat([self.up3(d2), skips[1]], dim=1))  # +24  @/4
        d4 = self.dec4(torch.cat([self.up4(d3), skips[0]], dim=1))  # +16  @/2
        out = self.head(self.up_out(d4))
        return out
