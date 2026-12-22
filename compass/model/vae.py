# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Frozen Wan2.2 VAE from the snapshot's ``vae/``: 4x16x16 compression, 48 normalized latent channels."""

from __future__ import annotations

import torch

TEMPORAL_COMPRESSION = 4
SPATIAL_COMPRESSION = 16


class WanVAE:
    """Deliberately not an ``nn.Module``: it stays out of the trainable state and checkpoints."""

    def __init__(self, vae_path: str, dtype: torch.dtype = torch.bfloat16, device: str = "cuda") -> None:
        from diffusers import AutoencoderKLWan

        self.dtype = dtype
        self.model = AutoencoderKLWan.from_pretrained(vae_path, torch_dtype=dtype)
        self.model.eval().requires_grad_(False).to(device)
        cfg = self.model.config
        assert (cfg.scale_factor_temporal, cfg.scale_factor_spatial) == (TEMPORAL_COMPRESSION, SPATIAL_COMPRESSION)
        self.latent_channels = int(cfg.z_dim)
        self._mean = torch.tensor(cfg.latents_mean, dtype=torch.float32).view(1, -1, 1, 1, 1)
        self._inv_std = 1.0 / torch.tensor(cfg.latents_std, dtype=torch.float32).view(1, -1, 1, 1, 1)

    def _scale(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self._mean.device != device:
            self._mean, self._inv_std = self._mean.to(device), self._inv_std.to(device)
        return self._mean, self._inv_std

    @torch.no_grad()
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        """``[B,3,T,H,W]`` in [-1, 1] -> ``[B,48,1+(T-1)/4,H/16,W/16]`` normalized latents."""
        z = self.model.encode(video.to(self.dtype)).latent_dist.mode()
        mean, inv_std = self._scale(z.device)
        return ((z.float() - mean) * inv_std).to(video.dtype)
