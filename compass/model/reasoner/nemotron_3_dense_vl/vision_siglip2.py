# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""SigLIP2 vision encoder + PatchMerger for the Cosmos3-Edge (Nemotron 3 Dense VL) reasoner.

From the HF ``nvidia/Cosmos3-Edge`` remote code (``modeling_nemotron_siglip2_h.py``): a
SigLIP2 ViT over packed per-frame patches (``grid_thw``) with eager per-frame attention,
followed by the Qwen3-style 2x2 ``PatchMerger`` projector. Numerics follow the reference.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class Siglip2VisionEmbeddings(nn.Module):
    def __init__(self, config: SimpleNamespace) -> None:
        super().__init__()
        self.embed_dim = config.hidden_size
        self.patch_embedding = nn.Linear(config.num_channels * config.patch_size**2, self.embed_dim)
        self.position_embedding_size = int(config.num_patches**0.5)
        self.position_embedding = nn.Embedding(config.num_patches, self.embed_dim)


class Siglip2Attention(nn.Module):
    def __init__(self, config: SimpleNamespace) -> None:
        super().__init__()
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim**-0.5
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(self, x: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:  # [S,E]
        seq_length = x.shape[0]

        def heads(t: torch.Tensor) -> torch.Tensor:  # [S,E] -> [1,H,S,D]
            return t.view(seq_length, self.num_heads, self.head_dim).transpose(0, 1).unsqueeze(0)

        q, k, v = heads(self.q_proj(x)), heads(self.k_proj(x)), heads(self.v_proj(x))
        # Each frame attends only to itself.
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        outputs = []
        for qi, ki, vi in zip(*(torch.split(t, lengths, dim=2) for t in (q, k, v))):
            weights = torch.matmul(qi, ki.transpose(2, 3)) * self.scale
            weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(qi.dtype)
            outputs.append(torch.matmul(weights, vi).transpose(1, 2).contiguous())
        out = torch.cat(outputs, dim=1).reshape(seq_length, self.embed_dim).contiguous()
        return self.out_proj(out)


class Siglip2MLP(nn.Module):
    def __init__(self, config: SimpleNamespace) -> None:
        super().__init__()
        assert config.hidden_act == "gelu_pytorch_tanh"
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class Siglip2EncoderLayer(nn.Module):
    def __init__(self, config: SimpleNamespace) -> None:
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = Siglip2Attention(config)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = Siglip2MLP(config)

    def forward(self, x: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x), cu_seqlens)
        return x + self.mlp(self.layer_norm2(x))


class Siglip2Encoder(nn.Module):
    def __init__(self, config: SimpleNamespace) -> None:
        super().__init__()
        self.layers = nn.ModuleList([Siglip2EncoderLayer(config) for _ in range(config.num_hidden_layers)])


class Siglip2VisionTransformer(nn.Module):
    def __init__(self, config: SimpleNamespace) -> None:
        super().__init__()
        self.embeddings = Siglip2VisionEmbeddings(config)
        self.encoder = Siglip2Encoder(config)
        self.post_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def get_position_embedding(self, grid_thw: torch.Tensor) -> torch.Tensor:
        """The learned square position grid, antialias-resized to each frame's patch grid."""
        side = self.embeddings.position_embedding_size
        grid = self.embeddings.position_embedding.weight.reshape(side, side, -1).permute(2, 0, 1).unsqueeze(0)
        embed_dim = self.embeddings.embed_dim
        total = int(torch.prod(grid_thw, dim=1).sum().item())
        out = torch.empty((total, embed_dim), dtype=grid.dtype, device=grid_thw.device)
        offset = 0
        for t, height, width in grid_thw:
            resized = F.interpolate(
                grid, size=(height.cpu().item(), width.cpu().item()), mode="bilinear", align_corners=False, antialias=True
            )
            resized = resized.reshape(embed_dim, -1).transpose(0, 1)
            n = t * height * width
            out[offset : offset + n] = resized.repeat(t, 1)
            offset += n
        return out

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        x = self.embeddings.patch_embedding(pixel_values) + self.get_position_embedding(grid_thw)
        cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(dim=0, dtype=torch.int32)
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)
        for layer in self.encoder.layers:
            x = layer(x, cu_seqlens)
        return self.post_layernorm(x)


class PatchMerger(nn.Module):
    def __init__(self, config: SimpleNamespace) -> None:
        super().__init__()
        self.spatial_merge_size = config.spatial_merge_size
        self.hidden_size = config.input_hidden_size * self.spatial_merge_size**2
        self.norm = nn.LayerNorm(config.input_hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, config.merger_intermedia)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(config.merger_intermedia, config.out_hidden_size)
        self.input_hidden_size = config.input_hidden_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [N,merge^2,C_in] -> [N,C_out]
        x = self.norm(x).view(-1, self.hidden_size)
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


def patch_merging_by_param(image_embeds: torch.Tensor, image_grid_thw: torch.Tensor, merge_size: int = 2):
    """[sum(T*H*W), C] -> [sum(T*H*W)/merge^2, merge^2*C], each merge x merge block in row order."""
    merged, grids, start = [], [], 0
    channels = image_embeds.shape[-1]
    for t, h, w in image_grid_thw.tolist():
        x = image_embeds[start : start + t * h * w].view(t, h, w, channels)
        start += t * h * w
        x = rearrange(x, "t (h h1) (w w1) c -> t h w (h1 w1 c)", h1=merge_size, w1=merge_size)
        merged.append(x.reshape(-1, x.shape[-1]))
        grids.append([t, h // merge_size, w // merge_size])
    return torch.cat(merged, dim=0), torch.tensor(grids, device=image_grid_thw.device)


class NemotronSiglip2VisionEncoder(nn.Module):
    """SigLIP2 ViT (``visual``) + PatchMerger (``projector``)."""

    def __init__(self, vision_config: SimpleNamespace, projector_config: SimpleNamespace) -> None:
        super().__init__()
        self.visual = Siglip2VisionTransformer(vision_config)
        self.projector = PatchMerger(projector_config)
