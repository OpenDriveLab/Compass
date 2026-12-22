# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Packed two-way MoT attention on flash-attn 2.

Every packed sample is one causal UND split (reasoner text + history frames) followed by one
full GEN split (video latents + actions). UND tokens attend causally within their split; GEN
tokens attend to their whole sample.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from flash_attn import flash_attn_varlen_func


def flash_attention(
    q: torch.Tensor,  # [B,S_q,H,D]
    k: torch.Tensor,  # [B,S_k,H_kv,D]
    v: torch.Tensor,  # [B,S_k,H_kv,D]
    *,
    causal: bool,
    varlen: tuple[torch.Tensor, torch.Tensor, int, int],
) -> torch.Tensor:  # [B,S_q,H,D]
    """Variable-length attention over a packed minibatch."""
    scale = q.shape[-1] ** -0.5
    deterministic = torch.are_deterministic_algorithms_enabled()
    cu_q, cu_k, max_q, max_k = varlen
    out = flash_attn_varlen_func(
        q[0], k[0], v[0], cu_q, cu_k, max_q, max_k, softmax_scale=scale, causal=causal, deterministic=deterministic
    )
    return out.unsqueeze(0)


def _mode_indices(split_lens: list[int], attn_modes: list[str], mode: str, device) -> tuple[torch.Tensor, torch.Tensor]:
    indices, offsets, start = [], [0], 0
    for split_len, attn_mode in zip(split_lens, attn_modes):
        if attn_mode == mode:
            indices.extend(range(start, start + split_len))
            offsets.append(offsets[-1] + split_len)
        start += split_len
    return (
        torch.tensor(indices, dtype=torch.int32, device=device),
        torch.tensor(offsets, dtype=torch.int32, device=device),
    )


@dataclass
class PackLayout:
    """Where the UND and GEN rows of one packed batch live, plus flash-attn varlen metadata."""

    und_index: torch.Tensor  # [N_und] packed positions
    gen_index: torch.Tensor  # [N_gen]
    und_offsets: torch.Tensor  # [n_samples+1] cu_seqlens of the causal splits
    gen_offsets: torch.Tensor  # [n_samples+1]
    sample_offsets: torch.Tensor  # [n_samples+1]
    max_und: int
    max_gen: int
    max_sample: int

    @classmethod
    def build(cls, sample_lens: list[int], split_lens: list[int], attn_modes: list[str], device) -> PackLayout:
        assert attn_modes == ["causal", "full"] * len(sample_lens) or attn_modes == ["causal"] * len(sample_lens)
        und_index, und_offsets = _mode_indices(split_lens, attn_modes, "causal", device)
        gen_index, gen_offsets = _mode_indices(split_lens, attn_modes, "full", device)
        lens = torch.tensor([0] + sample_lens, device=device, dtype=torch.int32)
        return cls(
            und_index=und_index,
            gen_index=gen_index,
            und_offsets=und_offsets,
            gen_offsets=gen_offsets,
            sample_offsets=torch.cumsum(lens, dim=0, dtype=torch.int32),
            max_und=max((n for n, m in zip(split_lens, attn_modes) if m == "causal"), default=0),
            max_gen=max((n for n, m in zip(split_lens, attn_modes) if m == "full"), default=0),
            max_sample=max(sample_lens),
        )

    def split(self, packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return packed[self.und_index], packed[self.gen_index]

    def merge(self, und: torch.Tensor, gen: torch.Tensor) -> torch.Tensor:
        out = und.new_zeros(self.und_index.shape[0] + self.gen_index.shape[0], *und.shape[1:])
        if und.shape[0] > 0:
            out[self.und_index] = und
        if gen.shape[0] > 0:
            out[self.gen_index] = gen
        return out


def two_way_attention(
    layout: PackLayout,
    q_und: torch.Tensor,  # [N_und,H,D]
    k_und: torch.Tensor,  # [N_und,H_kv,D]
    v_und: torch.Tensor,
    q_gen: torch.Tensor,  # [N_gen,H,D]
    k_all: torch.Tensor,  # [N_und+N_gen,H_kv,D], GEN's view of all keys in packed order
    v_all: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:  # [N_und,H*D], [N_gen,H*D]
    und_varlen = (layout.und_offsets, layout.und_offsets, layout.max_und, layout.max_und)
    und_out = flash_attention(q_und[None], k_und[None], v_und[None], causal=True, varlen=und_varlen)[0]
    if q_gen.shape[0] == 0:  # QA batches have no generation split
        return und_out.flatten(-2), q_gen.flatten(-2)
    gen_varlen = (layout.gen_offsets, layout.sample_offsets, layout.max_gen, layout.max_sample)
    gen_out = flash_attention(q_gen[None], k_all[None], v_all[None], causal=False, varlen=gen_varlen)[0]
    return und_out.flatten(-2), gen_out.flatten(-2)
