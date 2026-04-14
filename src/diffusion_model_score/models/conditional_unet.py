from __future__ import annotations

import torch
from diffusers import UNet2DModel
from torch import nn


class MetadataConditionedUNet(nn.Module):
    def __init__(
        self,
        metadata_dim: int,
        sample_size: int,
        in_channels: int,
        out_channels: int,
        metadata_condition_channels: int,
        base_channels: int,
        layers_per_block: int,
        block_out_channels: list[int],
        down_block_types: list[str],
        up_block_types: list[str],
    ) -> None:
        super().__init__()
        self.metadata_condition_channels = metadata_condition_channels
        self.metadata_projector = nn.Sequential(
            nn.Linear(metadata_dim, base_channels),
            nn.SiLU(),
            nn.Linear(base_channels, metadata_condition_channels),
        )
        self.unet = UNet2DModel(
            sample_size=sample_size,
            in_channels=in_channels + metadata_condition_channels,
            out_channels=out_channels,
            layers_per_block=layers_per_block,
            block_out_channels=tuple(block_out_channels),
            down_block_types=tuple(down_block_types),
            up_block_types=tuple(up_block_types),
        )

    def forward(self, noisy_images: torch.Tensor, timesteps: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        condition = self.metadata_projector(metadata)
        condition = condition[:, :, None, None].expand(
            -1, -1, noisy_images.shape[-2], noisy_images.shape[-1]
        )
        unet_input = torch.cat([noisy_images, condition], dim=1)
        return self.unet(unet_input, timesteps).sample

