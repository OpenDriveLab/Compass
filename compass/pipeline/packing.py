# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Sequence packing for the two navigation tasks.

A packed batch concatenates samples. Each sample is one causal UND split -- the processor's
id stream with SigLIP2 placeholder rows for every reasoner image -- and, for VA, one full GEN
split with the video latents followed by the actions. Positions are 3-axis mRoPE ids:

* text: ``(p, p, p)``, one step per token;
* reasoner image: one temporal step, spatial ids over the merged patch grid;
* video latent frame ``f``: ``margin + f * 24 / 4`` (FPS-modulated, 4 FPS source, base 24);
* action step ``j``: ``margin + (j + 1) * 6 / 4``, i.e. it lands on source frame ``j + 1``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

# Temporal gap between the UND split and the generation tokens.
MRoPE_MODALITY_MARGIN = 15000
BASE_FPS = 24.0
VAE_TEMPORAL_COMPRESSION = 4


@dataclass
class SequencePlan:
    """Conditioning layout of one VA sample (video frame 0 and no actions are given)."""

    und_vision_tokens: int
    condition_frame_indexes_vision: list[int] = field(default_factory=lambda: [0])
    condition_frame_indexes_action: list[int] = field(default_factory=list)
    # Source frame on which action step 0 lands.
    action_start_frame_offset: int = 1


@dataclass
class ModalityData:
    """Rows of one modality. Index fields are lists while packing and tensors after ``finalize``."""

    sequence_indexes: list[int] | torch.Tensor = field(default_factory=list)
    timesteps: list[float] | torch.Tensor = field(default_factory=list)  # per noisy row
    mse_loss_indexes: list[int] | torch.Tensor = field(default_factory=list)  # noisy rows
    token_shapes: list[tuple[int, ...]] = field(default_factory=list)  # (T, H, W) vision, (T,) action
    tokens: list[torch.Tensor] = field(default_factory=list)
    condition_mask: list[torch.Tensor] = field(default_factory=list)  # 1 = clean / conditioning frame
    noisy_frame_indexes: list[torch.Tensor] = field(default_factory=list)
    domain_id: list[torch.Tensor] = field(default_factory=list)
    raw_action_dim: list[torch.Tensor] | None = None

    def finalize(self) -> ModalityData:
        self.sequence_indexes = torch.tensor(self.sequence_indexes, dtype=torch.long)
        self.timesteps = torch.tensor(self.timesteps, dtype=torch.float32)
        self.mse_loss_indexes = torch.tensor(self.mse_loss_indexes, dtype=torch.long)
        return self

    def to_cuda(self) -> None:
        self.sequence_indexes = self.sequence_indexes.cuda()
        self.timesteps = self.timesteps.cuda()
        self.mse_loss_indexes = self.mse_loss_indexes.cuda()
        self.tokens = [t.cuda() for t in self.tokens]
        self.condition_mask = [m.cuda() for m in self.condition_mask]
        self.noisy_frame_indexes = [n.cuda() for n in self.noisy_frame_indexes]
        self.domain_id = [d.cuda() for d in self.domain_id]
        if self.raw_action_dim is not None:
            self.raw_action_dim = [d.cuda() for d in self.raw_action_dim]


@dataclass
class PackedSequence:
    sample_lens: list[int]
    split_lens: list[int]
    attn_modes: list[str]
    sequence_length: int
    uses_single_timestep: bool  # every noisy row shares one timestep (batch of one)
    text_ids: torch.Tensor
    text_indexes: torch.Tensor
    position_ids: torch.Tensor  # [3,sequence_length]
    und_vision: ModalityData | None = None
    vision: ModalityData | None = None
    action: ModalityData | None = None
    label_ids: torch.Tensor | None = None  # QA targets
    ce_loss_indexes: torch.Tensor | None = None  # rows whose logits predict label_ids

    def to_cuda(self) -> None:
        self.text_ids = self.text_ids.cuda()
        self.text_indexes = self.text_indexes.cuda()
        self.position_ids = self.position_ids.cuda()
        if self.label_ids is not None:
            self.label_ids = self.label_ids.cuda()
            self.ce_loss_indexes = self.ce_loss_indexes.cuda()
        for modality in (self.vision, self.action, self.und_vision):
            if modality is not None:
                modality.to_cuda()


def _text_positions(n: int, offset: float, use_float: bool) -> torch.Tensor:  # [3,n]
    if use_float:
        ids = torch.arange(n, dtype=torch.float32) + offset
    else:
        ids = torch.arange(n, dtype=torch.long) + int(offset)
    return ids.unsqueeze(0).expand(3, -1).contiguous()


def _grid_positions(
    grid_t: int, grid_h: int, grid_w: int, offset: float, fps: float, tcf: int, base_fps: float, base_tcf: int,
    start_frame_offset: int,
) -> tuple[torch.Tensor, int]:
    """FPS-modulated mRoPE ids [3,T*H*W] of a latent grid, and the next free temporal offset."""
    tps, base_tps = fps / tcf, base_fps / base_tcf
    scaled_t = (torch.arange(grid_t, dtype=torch.float32) + start_frame_offset) / tps * base_tps + offset
    t_index = scaled_t.view(-1, 1).expand(-1, grid_h * grid_w).flatten()
    h_index = torch.arange(grid_h, dtype=torch.long).view(1, -1, 1).expand(grid_t, -1, grid_w).flatten()
    w_index = torch.arange(grid_w, dtype=torch.long).view(1, 1, -1).expand(grid_t, grid_h, -1).flatten()
    ids = torch.stack([t_index, h_index.to(torch.float32), w_index.to(torch.float32)], dim=0)
    return ids, math.ceil(ids.max().item()) + 1


class _Builder:
    def __init__(self) -> None:
        self.length = 0
        self.offset: float = 0
        self.sample_lens: list[int] = []
        self.split_lens: list[int] = []
        self.attn_modes: list[str] = []
        self.text_ids: list[int] = []
        self.text_indexes: list[int] = []
        self.positions: list[torch.Tensor] = []
        self.label_ids: list[int] = []
        self.ce_loss_indexes: list[int] = []
        self.und = ModalityData()
        self.vision = ModalityData()
        self.action = ModalityData()

    def _append(self, n: int, positions: torch.Tensor) -> list[int]:
        assert positions.shape[-1] == n
        self.positions.append(positions)
        indexes = list(range(self.length, self.length + n))
        self.length += n
        return indexes

    def _text(self, ids: list[int], use_float: bool) -> None:
        self.text_indexes.extend(self._append(len(ids), _text_positions(len(ids), self.offset, use_float)))
        self.text_ids.extend(ids)
        self.offset += len(ids)

    def und_segment(
        self, ids: list[int], pixel_values: torch.Tensor, grid_thw: torch.Tensor, pad_id: int, merge: int,
        *, use_float: bool, tail: list[int],
    ) -> int:
        """One causal split from the processor's id stream; runs of ``pad_id`` become one image each."""
        assert grid_thw.shape == (1, 3)
        grid_t, grid_h, grid_w = (int(v) for v in grid_thw[0])
        merged_h, merged_w = grid_h // merge, grid_w // merge
        assert pixel_values.shape[0] == grid_t * grid_h * grid_w
        self.und.tokens.append(pixel_values)
        self.und.token_shapes.append((grid_t, grid_h, grid_w))
        start, frames, i, n = self.length, 0, 0, len(ids)
        while i < n:
            is_pad = ids[i] == pad_id
            run = 1
            while i + run < n and (ids[i + run] == pad_id) == is_pad:
                run += 1
            if is_pad:
                assert run == merged_h * merged_w, "placeholder run does not match one image's merged patches"
                positions, _ = _grid_positions(1, merged_h, merged_w, self.offset, 1.0, 1, 1.0, 1, 0)
                self.und.sequence_indexes.extend(self._append(run, positions))
                # One temporal step per image (the helper's returned offset follows the spatial ids).
                self.offset += 1
                frames += 1
            else:
                self._text(ids[i : i + run], use_float)
            i += run
        assert frames == grid_t, f"found {frames} images, grid_thw says {grid_t}"
        if tail:
            self._text(tail, use_float)
        self.attn_modes.append("causal")
        self.split_lens.append(self.length - start)
        return self.length - start

    def vision_tokens(self, tokens: torch.Tensor, condition: list[int], timestep: float, fps: float) -> int:
        """``tokens`` [1,C,T,H,W]: one span of 2x2 patches per latent frame."""
        _, _, latent_t, latent_h, latent_w = tokens.shape
        patch_h, patch_w = math.ceil(latent_h / 2), math.ceil(latent_w / 2)
        v = self.vision
        v.token_shapes.append((latent_t, patch_h, patch_w))
        v.tokens.append(tokens)
        clean = {i for i in condition if 0 <= i < latent_t}
        mask = torch.zeros((latent_t, 1, 1), device=tokens.device, dtype=tokens.dtype)
        for i in clean:
            mask[i, 0, 0] = 1.0
        v.condition_mask.append(mask)
        v.noisy_frame_indexes.append(
            torch.tensor([i for i in range(latent_t) if i not in clean], device=tokens.device, dtype=torch.long)
        )
        stride = patch_h * patch_w
        positions, self.offset = _grid_positions(
            latent_t, patch_h, patch_w, self.offset, fps, VAE_TEMPORAL_COMPRESSION, BASE_FPS, VAE_TEMPORAL_COMPRESSION, 0
        )
        positions = positions.reshape(3, latent_t, stride)
        for f in range(latent_t):
            indexes = self._append(stride, positions[:, f, :])
            v.sequence_indexes.extend(indexes)
            if f not in clean:
                v.mse_loss_indexes.extend(indexes)
                v.timesteps.extend([timestep] * stride)
        return latent_t * stride

    def action_tokens(
        self, tokens: torch.Tensor, condition: list[int], timestep: float, offset: float, fps: float, start_frame: int
    ) -> int:
        """``tokens`` [T,D]: one row per action step, temporally parallel to the video."""
        length = tokens.shape[0]
        a = self.action
        a.token_shapes.append((length,))
        a.tokens.append(tokens)
        clean = {i for i in condition if 0 <= i < length}
        mask = torch.zeros((length, 1), device=tokens.device, dtype=tokens.dtype)
        for i in clean:
            mask[i, 0] = 1.0
        a.condition_mask.append(mask)
        a.noisy_frame_indexes.append(
            torch.tensor([i for i in range(length) if i not in clean], device=tokens.device, dtype=torch.long)
        )
        positions, _ = _grid_positions(length, 1, 1, offset, fps, 1, BASE_FPS, VAE_TEMPORAL_COMPRESSION, start_frame)
        for j in range(length):
            indexes = self._append(1, positions[:, j : j + 1])
            a.sequence_indexes.extend(indexes)
            if j not in clean:
                a.mse_loss_indexes.extend(indexes)
                a.timesteps.append(timestep)
        return length

    def finalize(self, uses_single_timestep: bool) -> PackedSequence:
        assert self.length == sum(self.sample_lens)
        packed = PackedSequence(
            sample_lens=self.sample_lens,
            split_lens=self.split_lens,
            attn_modes=self.attn_modes,
            sequence_length=self.length,
            uses_single_timestep=uses_single_timestep,
            text_ids=torch.tensor(self.text_ids, dtype=torch.long),
            text_indexes=torch.tensor(self.text_indexes, dtype=torch.long),
            position_ids=torch.cat(self.positions, dim=1),
            und_vision=self.und.finalize(),
        )
        if self.label_ids:
            packed.label_ids = torch.tensor(self.label_ids, dtype=torch.long)
            packed.ce_loss_indexes = torch.tensor(self.ce_loss_indexes, dtype=torch.long)
        if self.vision.sequence_indexes:
            packed.vision = self.vision.finalize()
        if self.action.sequence_indexes:
            packed.action = self.action.finalize()
        return packed


def pack_qa(
    input_ids: list[torch.Tensor], labels: list[torch.Tensor], und_items: list[tuple[torch.Tensor, torch.Tensor]],
    pad_id: int, merge: int,
) -> PackedSequence:
    """Teacher-forced QA: the chat template already holds the whole user + assistant turn."""
    builder = _Builder()
    for ids, target, (pixel_values, grid_thw) in zip(input_ids, labels, und_items, strict=True):
        builder.offset = 0
        ids, target = ids.reshape(-1).tolist(), target.reshape(-1).tolist()
        start = builder.length
        n = builder.und_segment(ids, pixel_values, grid_thw, pad_id, merge, use_float=False, tail=[])
        assert len(target) == n
        # Row i-1 predicts token i; only assistant tokens (label != -100) are supervised.
        for i in range(1, n):
            if target[i] != -100:
                builder.ce_loss_indexes.append(start + i - 1)
                builder.label_ids.append(target[i])
        builder.sample_lens.append(n)
    packed = builder.finalize(uses_single_timestep=False)
    assert packed.label_ids is not None, "QA batch has no assistant target tokens"
    return packed


def pack_va(
    plans: list[SequencePlan],
    text_ids: list[list[int]],
    und_items: list[tuple[torch.Tensor, torch.Tensor]],
    vision_tokens: list[torch.Tensor],
    action_tokens: list[torch.Tensor],
    action_domain_id: list[torch.Tensor],
    raw_action_dim: list[torch.Tensor],
    timesteps: torch.Tensor,  # [B] or [B,1], CPU
    fps: list[float],
    special_tokens: dict[str, int],
    pad_id: int,
    merge: int,
) -> PackedSequence:
    """Video + action generation conditioned on the reasoner segment and video frame 0."""
    assert not timesteps.is_cuda
    builder = _Builder()
    tail = [special_tokens["eos_token_id"], special_tokens["start_of_generation"]]
    for i, plan in enumerate(plans):
        builder.offset = 0
        timestep = timesteps[i].item()
        pixel_values, grid_thw = und_items[i]
        und_len = builder.und_segment(text_ids[i], pixel_values, grid_thw, pad_id, merge, use_float=True, tail=tail)
        assert und_len == len(text_ids[i]) + 2 and plan.und_vision_tokens > 0
        builder.offset += MRoPE_MODALITY_MARGIN
        gen_start = builder.offset
        gen_len = builder.vision_tokens(vision_tokens[i], plan.condition_frame_indexes_vision, timestep, fps[i])
        gen_len += builder.action_tokens(
            action_tokens[i], plan.condition_frame_indexes_action, timestep, gen_start, fps[i],
            plan.action_start_frame_offset,
        )
        builder.attn_modes.append("full")
        builder.split_lens.append(gen_len)
        builder.sample_lens.append(und_len + gen_len)
    packed = builder.finalize(uses_single_timestep=timesteps.numel() == 1)
    packed.action.domain_id = list(action_domain_id)
    packed.action.raw_action_dim = list(raw_action_dim)
    return packed
