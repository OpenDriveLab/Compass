# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Cosmos3-Edge VFM network: MoT language model + SigLIP2 history tower + video / action heads.

``state_dict`` keys are the trained-weight format (see ``compass/weights.py``); attribute
names and registration order here must not change.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

from Compass.compass.model.mot.attention import PackLayout
from Compass.compass.model.mot.unified_mot import Nemotron3DenseVLTextForCausalLM, TextConfig
from Compass.compass.model.reasoner.nemotron_3_dense_vl.vision_siglip2 import (
    NemotronSiglip2VisionEncoder,
    patch_merging_by_param,
)
from Compass.compass.pipeline.packing import ModalityData, PackedSequence

logger = logging.getLogger(__name__)

LATENT_PATCH_SIZE = 2
LATENT_CHANNELS = 48  # Wan2.2 VAE
ACTION_DIM = 64
NUM_EMBODIMENT_DOMAINS = 32
# The flow matching schedule uses timesteps in [0, 1000]; the embedder sees [0, 1].
TIMESTEP_SCALE = 1.0 / 1000


class TimestepEmbedder(nn.Module):
    """Sinusoidal features of a scalar timestep -> MLP (DiT)."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size)
        )
        self.frequency_embedding_size = frequency_embedding_size

    def forward(self, t: torch.Tensor) -> torch.Tensor:  # [N] -> [N,C]
        half = self.frequency_embedding_size // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(t.device)
        args = t[:, None] * freqs[None]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


class DomainAwareLinear(nn.Module):
    """Linear layer whose weight and bias are looked up per row from an embodiment-domain table (X-VLA)."""

    def __init__(self, input_size: int, output_size: int, num_domains: int) -> None:
        super().__init__()
        self.input_size, self.output_size = input_size, output_size
        self.fc = nn.Embedding(num_domains, output_size * input_size)
        self.bias = nn.Embedding(num_domains, output_size)

    def forward(self, x: torch.Tensor, domain_id: torch.Tensor) -> torch.Tensor:  # [N,I], [N] -> [N,O]
        n = domain_id.shape[0]
        weight = self.fc(domain_id).view(n, self.input_size, self.output_size)
        return torch.bmm(x.unsqueeze(1), weight).squeeze(1) + self.bias(domain_id).view(n, self.output_size)


class Cosmos3VFMNetwork(nn.Module):
    def __init__(self, model_dir: str, *, activation_checkpointing: bool) -> None:
        """Builds the structure only (call under ``torch.device("meta")``, then ``materialize``)."""
        super().__init__()
        cfg = TextConfig.from_json()
        self.hidden_size = C = cfg.hidden_size
        self.language_model = Nemotron3DenseVLTextForCausalLM(cfg)
        if activation_checkpointing:
            layers = self.language_model.model.layers
            for name, block in layers.named_children():
                layers.register_module(name, checkpoint_wrapper(block, preserve_rng_state=True, determinism_check="default"))

        self.time_embedder = TimestepEmbedder(C)
        self.patch_latent_dim = LATENT_PATCH_SIZE**2 * LATENT_CHANNELS
        self.vae2llm = nn.Linear(self.patch_latent_dim, C)
        self.llm2vae = nn.Linear(C, self.patch_latent_dim)
        self.action2llm = DomainAwareLinear(ACTION_DIM, C, NUM_EMBODIMENT_DOMAINS)
        self.llm2action = DomainAwareLinear(C, ACTION_DIM, NUM_EMBODIMENT_DOMAINS)
        self.action_modality_embed = nn.Parameter(torch.zeros(C))

        # History keyframes, the map and the current frame reach the reasoner through this
        # SigLIP2 tower; its structure is in the snapshot's config.json, its weights in vision_encoder/.
        snapshot = json.loads((Path(model_dir) / "config.json").read_text())
        vision_config = SimpleNamespace(**snapshot["vision_config"])
        p = snapshot["projector_config"]
        assert p["out_hidden_size"] == C
        projector = SimpleNamespace(
            spatial_merge_size=p["spatial_merge_size"], input_hidden_size=p["input_hidden_size"],
            merger_intermedia=p["merger_intermediate_size"], out_hidden_size=p["out_hidden_size"],
        )
        self._und_vision_weights_file = Path(model_dir) / "vision_encoder" / "model.safetensors"
        self.und_vision_tower = NemotronSiglip2VisionEncoder(vision_config, projector)
        self.und_vision_spatial_merge_size = int(p["spatial_merge_size"])
        self._set_tower_trainability()

    def _set_tower_trainability(self) -> None:
        """SigLIP2 stays frozen; only its projector trains."""
        self.und_vision_tower.requires_grad_(False)
        self.und_vision_tower.projector.requires_grad_(True)
        self.und_vision_tower.eval()

    def materialize(self, device: torch.device, dtype: torch.dtype) -> None:
        """Allocate storage on ``device`` and load the SigLIP2 tower; all other weights come from a checkpoint."""
        self.to(dtype=dtype)
        self.to_empty(device=device)
        self.language_model.model.rotary_emb.reset_buffers(device)
        # Keys are ``model.visual.*`` / ``model.projector.*``.
        state = {k.removeprefix("model."): v for k, v in load_file(str(self._und_vision_weights_file)).items()}
        self.und_vision_tower.load_state_dict(state, strict=True)
        logger.info("loaded %d SigLIP2 tower tensors from %s", len(state), self._und_vision_weights_file)
        self._set_tower_trainability()

    # ------------------------------------------------------------------ encode

    def encode_und_vision(self, und: ModalityData) -> torch.Tensor:  # [N_und_vision,C]
        pixel_values = torch.cat(und.tokens, dim=0)
        grid_thw = torch.tensor(und.token_shapes, dtype=torch.long, device=pixel_values.device)
        merge = self.und_vision_spatial_merge_size
        tower = self.und_vision_tower
        with torch.no_grad():
            features = tower.visual(pixel_values.to(dtype=next(tower.visual.parameters()).dtype), grid_thw=grid_thw)
            features, _ = patch_merging_by_param(features, grid_thw, merge_size=merge)
        features = tower.projector(features.view(-1, merge**2, tower.projector.input_hidden_size))
        return features.reshape(-1, features.shape[-1])

    def _embed_timesteps(self, timesteps: torch.Tensor, packed_seq: PackedSequence) -> torch.Tensor:
        """Embed per-token timesteps in fp32; one embedding suffices when the batch shares one timestep."""
        with torch.autocast("cuda", enabled=True, dtype=torch.float32):
            if packed_seq.uses_single_timestep and timesteps.numel() > 1:
                return self.time_embedder(timesteps[:1]).expand(timesteps.shape[0], -1).contiguous()
            return self.time_embedder(timesteps)

    def _patchify(self, tokens: list[torch.Tensor]) -> torch.Tensor:  # list of [1,C,T,H,W] -> [N,p*p*C]
        p, out = LATENT_PATCH_SIZE, []
        for latent in tokens:
            latent = latent.squeeze(0)
            c, t, h, w = latent.shape
            assert h % p == 0 and w % p == 0, f"latent {h}x{w} not divisible by patch size {p}"
            latent = latent.reshape(c, t, h // p, p, w // p, p)
            out.append(torch.einsum("cthpwq->thwpqc", latent).reshape(-1, p * p * c))
        return torch.cat(out, dim=0)

    def _unpatchify(self, preds: torch.Tensor, vision: ModalityData) -> list[torch.Tensor]:
        """Noisy-frame predictions -> per-item [1,C,T,H,W], zeros on conditioning frames."""
        p, out, start = LATENT_PATCH_SIZE, [], 0
        for (t, hp, wp), noisy in zip(vision.token_shapes, vision.noisy_frame_indexes):
            full = preds.new_zeros(LATENT_CHANNELS, t, hp * p, wp * p)
            n = len(noisy) * hp * wp
            if n > 0:
                patches = preds[start : start + n].reshape(len(noisy), hp, wp, p, p, LATENT_CHANNELS)
                full[:, noisy] = torch.einsum("thwpqc->cthpwq", patches).reshape(LATENT_CHANNELS, len(noisy), hp * p, wp * p)
                start += n
            out.append(full.unsqueeze(0))
        return out

    def _encode_vision(self, vision: ModalityData, packed_seq: PackedSequence, seq: torch.Tensor) -> None:
        tokens = self.vae2llm(self._patchify(vision.tokens).to(seq.dtype))
        if vision.mse_loss_indexes.numel() > 0:
            embeds = self._embed_timesteps(vision.timesteps.to(torch.float32) * TIMESTEP_SCALE, packed_seq)
            tokens = _add_timestep_embeds(tokens, embeds.to(seq.dtype), vision.noisy_frame_indexes, vision.token_shapes)
        seq[vision.sequence_indexes] = tokens

    def _encode_action(self, action: ModalityData, packed_seq: PackedSequence, seq: torch.Tensor) -> None:
        tokens = torch.cat([t[: s[0]] for t, s in zip(action.tokens, action.token_shapes)], dim=0)
        domain = torch.cat([d.expand(s[0]) for d, s in zip(action.domain_id, action.token_shapes)], dim=0)
        tokens = self.action2llm(tokens, domain) + self.action_modality_embed.view(1, -1)
        if action.mse_loss_indexes.numel() > 0:
            embeds = self._embed_timesteps(action.timesteps * TIMESTEP_SCALE, packed_seq)
            tokens = _add_timestep_embeds(tokens, embeds.to(seq.dtype), action.noisy_frame_indexes, action.token_shapes)
        seq[action.sequence_indexes] = tokens

    def _decode_action(self, action: ModalityData, hidden: torch.Tensor) -> list[torch.Tensor]:
        domain = torch.cat([d.expand(len(n)) for n, d in zip(action.noisy_frame_indexes, action.domain_id)], dim=0)
        preds = self.llm2action(hidden[action.mse_loss_indexes], domain)
        out, start = [], 0
        for (t,), noisy in zip(action.token_shapes, action.noisy_frame_indexes):
            full = preds.new_zeros(t, ACTION_DIM)
            if len(noisy) > 0:
                full[noisy] = preds[start : start + len(noisy)]
                start += len(noisy)
            out.append(full)
        return out

    # ------------------------------------------------------------------ forward

    def _run(self, packed_seq: PackedSequence, language_only: bool):
        text = self.language_model.model.embed_tokens(packed_seq.text_ids)
        seq = text.new_zeros(packed_seq.sequence_length, self.hidden_size)
        seq[packed_seq.text_indexes] = text
        und = packed_seq.und_vision
        if und is not None and und.tokens:
            features = self.encode_und_vision(und)
            assert features.shape[0] == und.sequence_indexes.numel()
            seq[und.sequence_indexes] = features.to(seq.dtype)
        if not language_only:
            self._encode_vision(packed_seq.vision, packed_seq, seq)
            self._encode_action(packed_seq.action, packed_seq, seq)
        layout = PackLayout.build(packed_seq.sample_lens, packed_seq.split_lens, packed_seq.attn_modes, seq.device)
        und_hidden, gen_hidden = self.language_model.model(seq, layout, packed_seq.position_ids)
        return layout.merge(und_hidden, gen_hidden)

    def forward(self, packed_seq: PackedSequence) -> dict[str, list[torch.Tensor]]:
        """Velocity predictions for the noisy video latents and actions of a packed VA batch."""
        vision, action = packed_seq.vision, packed_seq.action
        assert vision.mse_loss_indexes.numel() > 0 and action.mse_loss_indexes.numel() > 0, "VA batches must have noisy tokens"
        hidden = self._run(packed_seq, language_only=False)
        preds_vision = self._unpatchify(self.llm2vae(hidden[vision.mse_loss_indexes]), vision)
        return {"preds_vision": preds_vision, "preds_action": self._decode_action(action, hidden)}

    def language_forward(self, packed_seq: PackedSequence) -> torch.Tensor:
        """Logits at the CE rows of an UND-only (QA) batch."""
        assert packed_seq.vision is None and packed_seq.action is None
        hidden = self._run(packed_seq, language_only=True)
        return self.language_model.lm_head(hidden[packed_seq.ce_loss_indexes])


def _add_timestep_embeds(
    tokens: torch.Tensor,  # [N,C]
    embeds: torch.Tensor,  # [N_noisy,C]
    noisy_frame_indexes: list[torch.Tensor],
    token_shapes: list[tuple[int, ...]],
) -> torch.Tensor:
    """Add each noisy frame's timestep embedding to all of that frame's tokens."""
    index, start = [], 0
    for noisy, shape in zip(noisy_frame_indexes, token_shapes):
        per_frame = math.prod(shape[1:])
        grid = torch.arange(per_frame, device=tokens.device)
        index.append(((noisy * per_frame).unsqueeze(-1).expand(-1, per_frame).clone() + grid + start).flatten())
        start += math.prod(shape)
    index = torch.cat(index, dim=0)
    assert index.shape[0] == embeds.shape[0]
    return tokens.scatter_add(dim=0, index=index.unsqueeze(-1).expand(-1, tokens.shape[1]), src=embeds)
