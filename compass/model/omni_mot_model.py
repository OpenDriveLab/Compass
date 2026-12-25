# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Compass training objectives: assistant-token CE and joint video/action flow matching."""

from pathlib import Path

import torch
import torch.nn.functional as F

from Compass.compass.model.mot.vfm_network import Cosmos3VFMNetwork
from Compass.compass.model.vae import WanVAE
from Compass.compass.pipeline.packing import pack_qa, pack_va
from Compass.compass.pipeline.processors import build_processor, und_merge_size, video_pad_id

DTYPE = torch.bfloat16
NUM_TRAIN_TIMESTEPS = 1000
FLOW_SHIFT = 3.0
_WAVER_MODE_S = 1.29


def sample_train_sigma(batch_size: int, device, generator=None) -> torch.Tensor:
    """Draw one shifted Waver noise level per sample, shared across modalities."""
    u = torch.rand((batch_size,), dtype=torch.float32, generator=generator)
    t = 1.0 - u - _WAVER_MODE_S * (torch.cos(torch.pi / 2.0 * u) ** 2 - 1 + u)
    t = t.to(device=device, dtype=torch.float32)
    return (FLOW_SHIFT * t / (1 + (FLOW_SHIFT - 1) * t)).unsqueeze(1)


def flow_matching_loss(
    preds: list[torch.Tensor], targets: list[torch.Tensor], condition_masks: list[torch.Tensor],
    raw_action_dim: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Average per-sample MSE over noisy elements, excluding clean frames and padded axes."""
    losses = []
    for i, (pred, target, mask) in enumerate(zip(preds, targets, condition_masks, strict=True)):
        sqerr = (pred - target) ** 2
        noisy = 1.0 - mask
        if raw_action_dim is not None:
            sqerr = sqerr[:, : raw_action_dim[i]]
        active = (noisy.sum() * (sqerr.numel() // noisy.numel())).clamp(min=1)
        losses.append((sqerr * noisy).sum() / active)
    return torch.stack(losses).mean()


class OmniMoTModel(torch.nn.Module):
    """One shared Cosmos3-Edge network with a frozen video encoder."""

    def __init__(self, model_dir: str | Path) -> None:
        super().__init__()
        model_dir = str(model_dir)
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
        processor = build_processor(model_dir)
        self.special_tokens = {
            'start_of_generation': processor.tokenizer.convert_tokens_to_ids('<|vision_start|>'),
            'eos_token_id': processor.tokenizer.eos_token_id,
        }
        self.und_vision_pad_token_id = video_pad_id(processor)
        self.und_vision_merge_size = und_merge_size(processor)
        self.vae = WanVAE(f'{model_dir}/vae', dtype=DTYPE)
        with torch.device('meta'):
            self.net = Cosmos3VFMNetwork(model_dir, activation_checkpointing=True)
        self.net.materialize(torch.device('cuda'), DTYPE)

    def qa_loss(self, batch: dict) -> torch.Tensor:
        """Teacher-forced cross entropy on the assistant's answer tokens."""
        und_items = list(zip(batch['und_pixel_values'], batch['und_grid_thw'], strict=True))
        packed = pack_qa(batch['input_ids'], batch['labels'], und_items,
                         self.und_vision_pad_token_id, self.und_vision_merge_size)
        packed.to_cuda()
        logits = self.net.language_forward(packed)
        return F.cross_entropy(logits.float(), packed.label_ids, reduction='mean')

    def va_loss(self, batch: dict, *, iteration: int, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict video and action velocities with shared timesteps and independent noise."""
        text_ids = [row.tolist() for tokens in batch['text_token_ids'] for row in tokens]
        x0_vision = [self.vae.encode(video).contiguous().float() for video in batch['video']]
        x0_action = [a.to(device='cuda', dtype=DTYPE) for a in batch['action']]
        sigma_rng = noise_rng = None
        if torch.are_deterministic_algorithms_enabled():
            seed = iteration * 65536 + rank
            sigma_rng = torch.Generator().manual_seed(seed)
            noise_rng = torch.Generator(device='cuda').manual_seed(seed + 32768)
        sigmas = sample_train_sigma(len(x0_vision), 'cuda', sigma_rng)
        packed = pack_va(
            batch['sequence_plan'], text_ids,
            list(zip(batch['und_pixel_values'], batch['und_grid_thw'], strict=True)),
            x0_vision, x0_action, batch['domain_id'], batch['raw_action_dim'],
            (sigmas * NUM_TRAIN_TIMESTEPS).cpu(), [float(f) for f in batch['conditioning_fps']],
            self.special_tokens, self.und_vision_pad_token_id, self.und_vision_merge_size,
        )
        vision, action = packed.vision, packed.action

        def noise_inputs(clean, modality, shape):
            targets, tokens = [], []
            for x, mask, sigma in zip(clean, modality.condition_mask, sigmas, strict=True):
                epsilon = torch.randn(x.size(), device=x.device, dtype=torch.float32, generator=noise_rng)
                level = sigma.view(shape) * (1.0 - mask)
                tokens.append((epsilon * level + x * (1 - level)).to(DTYPE))
                targets.append(epsilon - x)
            modality.tokens = tokens
            return targets

        video_targets = noise_inputs(x0_vision, vision, (1, 1, 1))
        action_targets = noise_inputs(x0_action, action, (1, 1))
        for tokens, raw_dim in zip(action.tokens, action.raw_action_dim, strict=True):
            tokens[:, raw_dim:] = 0
        packed.to_cuda()
        out = self.net(packed)
        return (
            flow_matching_loss(out['preds_vision'], video_targets, vision.condition_mask),
            flow_matching_loss(out['preds_action'], action_targets, action.condition_mask, action.raw_action_dim),
        )
