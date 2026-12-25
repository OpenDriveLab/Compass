# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Nemotron-3 Dense VL mixture-of-transformers language model (Cosmos3-Edge reasoner).

Every decoder layer holds two towers with identical shapes and disjoint weights: the
understanding (UND, reasoner) tower and the generation tower (``*_moe_gen``). UND rows run
through the first, GEN rows (video latents, actions) through the second, and both meet in
``two_way_attention``. Teacher-forced QA has no generation tokens.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from Compass.compass.model.mot.attention import PackLayout, two_way_attention

BACKBONE_JSON = Path(__file__).resolve().parents[1] / "reasoner" / "nemotron_3_dense_vl" / "configs" / "Nemotron-2B-Dense-VL.json"


@dataclass(frozen=True)
class TextConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    head_dim: int
    num_key_value_heads: int
    layer_norm_epsilon: float
    pad_token_id: int
    rope_theta: float
    mrope_section: list[int]

    @classmethod
    def from_json(cls, path: Path = BACKBONE_JSON) -> TextConfig:
        raw = json.loads(Path(path).read_text())
        assert raw["mlp_hidden_act"] == "relu2" and not raw["attention_bias"] and not raw["mlp_bias"]
        return cls(**{f.name: raw[f.name] for f in fields(cls)})


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(torch.float32)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return (self.weight.to(torch.float32) * x).to(input_dtype)


class MLP(nn.Module):
    """ReLU^2 MLP."""

    def __init__(self, cfg: TextConfig) -> None:
        super().__init__()
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.square(F.relu(self.up_proj(x))))


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """RoPE on the first ``cos.shape[-1]`` channels; ``cos``/``sin`` already broadcast over heads."""
    rot = cos.shape[-1]
    x_rot, x_pass = x[..., :rot], x[..., rot:]
    return torch.cat(((x_rot * cos) + (rotate_half(x_rot) * sin), x_pass), dim=-1)


class MultiModalRotaryEmbedding(nn.Module):
    """Interleaved 3-axis (t, h, w) mRoPE."""

    inv_freq: torch.Tensor

    def __init__(self, cfg: TextConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.mrope_section = cfg.mrope_section
        self.register_buffer("inv_freq", self._inv_freq(None), persistent=False)

    def _inv_freq(self, device) -> torch.Tensor:
        dim = self.cfg.head_dim
        return 1.0 / (self.cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.int64, device=device).float() / dim))

    def reset_buffers(self, device) -> None:
        self.register_buffer("inv_freq", self._inv_freq(device), persistent=False)

    @torch.no_grad()
    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """``position_ids`` [B,T] or [3,B,T] -> cos, sin [B,T,head_dim]."""
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
        inv_freq = self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
        with torch.autocast(device_type=position_ids.device.type, enabled=False):
            freqs = (inv_freq.float() @ position_ids[:, :, None, :].float()).transpose(2, 3)
            freqs_t = freqs[0]
            for axis, offset in enumerate((1, 2), start=1):
                idx = slice(offset, self.mrope_section[axis] * 3, 3)
                freqs_t[..., idx] = freqs[axis, ..., idx]
            emb = torch.cat((freqs_t, freqs_t), dim=-1)
            cos, sin = emb.cos(), emb.sin()
        return cos.to(dtype=dtype), sin.to(dtype=dtype)


Rope = tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]  # (und cos/sin, gen cos/sin)


class PackedAttentionMoT(nn.Module):
    """Dual-tower attention. UND has no QK norm; GEN normalizes Q/K, and normalizes the UND keys it reads."""

    def __init__(self, cfg: TextConfig) -> None:
        super().__init__()
        C, D = cfg.hidden_size, cfg.head_dim
        self.num_attention_heads, self.num_key_value_heads, self.head_dim = cfg.num_attention_heads, cfg.num_key_value_heads, D
        H, Hkv, eps = self.num_attention_heads, self.num_key_value_heads, cfg.layer_norm_epsilon
        self.q_proj = nn.Linear(C, H * D, bias=False)
        self.k_proj = nn.Linear(C, Hkv * D, bias=False)
        self.v_proj = nn.Linear(C, Hkv * D, bias=False)
        self.o_proj = nn.Linear(H * D, C, bias=False)
        self.q_norm_moe_gen = RMSNorm(D, eps)
        self.k_norm_moe_gen = RMSNorm(D, eps)
        self.k_norm_und_for_gen = RMSNorm(D, eps)
        self.q_proj_moe_gen = nn.Linear(C, H * D, bias=False)
        self.k_proj_moe_gen = nn.Linear(C, Hkv * D, bias=False)
        self.v_proj_moe_gen = nn.Linear(C, Hkv * D, bias=False)
        self.o_proj_moe_gen = nn.Linear(H * D, C, bias=False)

    def gen_qkv(self, gen: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        H, Hkv, D = self.num_attention_heads, self.num_key_value_heads, self.head_dim
        q = self.q_norm_moe_gen(self.q_proj_moe_gen(gen).view(-1, H, D))
        k = self.k_norm_moe_gen(self.k_proj_moe_gen(gen).view(-1, Hkv, D))
        v = self.v_proj_moe_gen(gen).view(-1, Hkv, D)
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

    def forward(
        self, und: torch.Tensor, gen: torch.Tensor, rope: Rope, layout: PackLayout
    ) -> tuple[torch.Tensor, torch.Tensor]:
        (cos_und, sin_und), (cos_gen, sin_gen) = rope
        q_gen, k_gen, v_gen = self.gen_qkv(gen, cos_gen, sin_gen)

        H, Hkv, D = self.num_attention_heads, self.num_key_value_heads, self.head_dim
        k_und_raw = self.k_proj(und).view(-1, Hkv, D)
        v_und = self.v_proj(und).view(-1, Hkv, D)
        q_und = apply_rope(self.q_proj(und).view(-1, H, D), cos_und, sin_und)
        k_und = apply_rope(k_und_raw, cos_und, sin_und)
        k_und_for_gen = apply_rope(self.k_norm_und_for_gen(k_und_raw), cos_und, sin_und)
        und_out, gen_out = two_way_attention(
            layout, q_und, k_und, v_und, q_gen, layout.merge(k_und_for_gen, k_gen), layout.merge(v_und, v_gen)
        )
        return self.o_proj(und_out), self.o_proj_moe_gen(gen_out)


class MoTDecoderLayer(nn.Module):
    def __init__(self, cfg: TextConfig) -> None:
        super().__init__()
        C, eps = cfg.hidden_size, cfg.layer_norm_epsilon
        self.self_attn = PackedAttentionMoT(cfg)
        self.mlp = MLP(cfg)
        self.mlp_moe_gen = MLP(cfg)
        self.input_layernorm = RMSNorm(C, eps)
        self.input_layernorm_moe_gen = RMSNorm(C, eps)
        self.post_attention_layernorm = RMSNorm(C, eps)
        self.post_attention_layernorm_moe_gen = RMSNorm(C, eps)

    def forward(
        self, und: torch.Tensor, gen: torch.Tensor, rope: Rope, layout: PackLayout
    ) -> tuple[torch.Tensor, torch.Tensor]:
        und_attn, gen_attn = self.self_attn(
            self.input_layernorm(und), self.input_layernorm_moe_gen(gen), rope, layout
        )
        und = und + und_attn
        gen = gen + gen_attn
        und = und + self.mlp(self.post_attention_layernorm(und))
        gen = gen + self.mlp_moe_gen(self.post_attention_layernorm_moe_gen(gen))
        return und, gen


class Nemotron3DenseVLTextModel(nn.Module):
    def __init__(self, cfg: TextConfig) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, cfg.pad_token_id)
        self.layers = nn.ModuleList(MoTDecoderLayer(cfg) for _ in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.layer_norm_epsilon)
        self.norm_moe_gen = RMSNorm(cfg.hidden_size, cfg.layer_norm_epsilon)
        self.rotary_emb = MultiModalRotaryEmbedding(cfg)

    def forward(
        self, packed: torch.Tensor, layout: PackLayout, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Packed [N,C] hidden states and [3,N] mRoPE ids -> final UND and GEN hidden states."""
        cos, sin = (t.squeeze(0) for t in self.rotary_emb(position_ids.unsqueeze(1), packed.dtype))
        und, gen = layout.split(packed)
        (cos_und, cos_gen), (sin_und, sin_gen) = layout.split(cos), layout.split(sin)
        rope = ((cos_und.unsqueeze(1), sin_und.unsqueeze(1)), (cos_gen.unsqueeze(1), sin_gen.unsqueeze(1)))
        for layer in self.layers:
            und, gen = layer(und, gen, rope, layout)
        return self.norm(und), self.norm_moe_gen(gen)


class Nemotron3DenseVLTextForCausalLM(nn.Module):
    def __init__(self, cfg: TextConfig) -> None:
        super().__init__()
        self.model = Nemotron3DenseVLTextModel(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
