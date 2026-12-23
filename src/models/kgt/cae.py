"""
3D Convolutional Autoencoder (CAE) for KGT ROI Image Feature Extraction
(Zhao, Ding, & Liu, Medical Image Analysis 113, 2026, Section 3.1 & Fig. 1a).

Architecture (channel progression: 16 -> 32 -> 64 -> 128 -> 64 -> 32 -> 16):
  - Encoder: 3 conv blocks (each 2x [Conv3d(3x3x3, pad=1) + BN + ReLU] + AvgPool3d(2))
             followed by a bottleneck block (2x [Conv3d(3x3x3, pad=1) + BN + ReLU]).
             Outputs latent feature map z in R^{B x 128 x (D/8) x (H/8) x (W/8)}.
  - Decoder: 3 deconv blocks (each ConvTranspose3d(2, stride=2) + BN + ReLU +
             2x [Conv3d(3x3x3, pad=1) + BN + ReLU]), ending with a 1x1x1 Conv3d
             (no BN / no ReLU) to reconstruct the input volume.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


def _conv_bn_relu(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm3d(out_ch),
        nn.ReLU(inplace=True),
    )


def _encoder_block(in_ch: int, out_ch: int, pool: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = [
        _conv_bn_relu(in_ch, out_ch),
        _conv_bn_relu(out_ch, out_ch),
    ]
    if pool:
        layers.append(nn.AvgPool3d(kernel_size=2, stride=2))
    return nn.Sequential(*layers)


def _decoder_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2, bias=False),
        nn.BatchNorm3d(out_ch),
        nn.ReLU(inplace=True),
        _conv_bn_relu(out_ch, out_ch),
        _conv_bn_relu(out_ch, out_ch),
    )


class CAE(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        channels: Sequence[int] = (16, 32, 64, 128),
    ) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError(f"Expected 4 encoder channel stages (e.g. (16, 32, 64, 128)), got {channels}")

        c1, c2, c3, c4 = (int(c) for c in channels)
        self.in_channels = int(in_channels)
        self.latent_channels = c4

        # Encoder: 3 downsampling blocks (÷8 spatially) + bottleneck block
        self.encoder = nn.Sequential(
            _encoder_block(self.in_channels, c1, pool=True),
            _encoder_block(c1, c2, pool=True),
            _encoder_block(c2, c3, pool=True),
            _encoder_block(c3, c4, pool=False),
        )

        # Symmetric decoder: 3 upsampling blocks + 1x1x1 reconstruction head
        self.decoder = nn.Sequential(
            _decoder_block(c4, c3),
            _decoder_block(c3, c2),
            _decoder_block(c2, c1),
            nn.Conv3d(c1, self.in_channels, kernel_size=1, stride=1, padding=0),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        return self.decode(z)
