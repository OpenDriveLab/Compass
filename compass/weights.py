"""Load the public Cosmos3-Edge transformer shards for fresh Compass training."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import torch
from safetensors.torch import load_file

logger = logging.getLogger(__name__)

# Snapshot ``transformer/`` (diffusers names) -> network names. Order matters: the rules
# routing ``layers.*`` / ``norm*`` under ``language_model.model.`` must run last.
_SNAPSHOT_KEY_RULES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), replacement)
    for pattern, replacement in (
        (r"^action_proj_in\.", "action2llm."),
        (r"^action_proj_out\.", "llm2action."),
        (r"^proj_in\.", "vae2llm."),
        (r"^proj_out\.", "llm2vae."),
        (r"^time_embedder\.linear_1\.", "time_embedder.mlp.0."),
        (r"^time_embedder\.linear_2\.", "time_embedder.mlp.2."),
        (r"\.self_attn\.to_q\.", ".self_attn.q_proj."),
        (r"\.self_attn\.to_k\.", ".self_attn.k_proj."),
        (r"\.self_attn\.to_v\.", ".self_attn.v_proj."),
        (r"\.self_attn\.to_out\.", ".self_attn.o_proj."),
        (r"\.self_attn\.norm_q\.", ".self_attn.q_norm."),
        (r"\.self_attn\.norm_k\.", ".self_attn.k_norm."),
        (r"\.self_attn\.add_q_proj\.", ".self_attn.q_proj_moe_gen."),
        (r"\.self_attn\.add_k_proj\.", ".self_attn.k_proj_moe_gen."),
        (r"\.self_attn\.add_v_proj\.", ".self_attn.v_proj_moe_gen."),
        (r"\.self_attn\.to_add_out\.", ".self_attn.o_proj_moe_gen."),
        (r"\.self_attn\.norm_added_q\.", ".self_attn.q_norm_moe_gen."),
        (r"\.self_attn\.norm_added_k\.", ".self_attn.k_norm_moe_gen."),
        (r"^lm_head\.", "language_model.lm_head."),
        (r"^(embed_tokens\.|layers\.|norm(?:_moe_gen)?\.)(.*)$", r"language_model.model.\1\2"),
    )
)


def snapshot_network_state(model_dir: Path) -> dict[str, torch.Tensor]:
    """Both MoT towers plus the action / VAE / timestep heads from ``transformer/``, in network names."""
    transformer = Path(model_dir) / "transformer"
    index = json.loads((transformer / "diffusion_pytorch_model.safetensors.index.json").read_text())
    by_shard: dict[str, dict[str, str]] = {}
    destinations: set[str] = set()
    for raw_key, shard in index["weight_map"].items():
        key = raw_key
        for pattern, replacement in _SNAPSHOT_KEY_RULES:
            key = pattern.sub(replacement, key)
        if key in destinations:
            raise ValueError(f"two snapshot keys map to {key}")
        destinations.add(key)
        by_shard.setdefault(shard, {})[raw_key] = key
    state = {}
    for shard, keys in sorted(by_shard.items()):
        tensors = load_file(str(transformer / shard))
        state.update({key: tensors[raw_key] for raw_key, key in keys.items()})
    return state


def load_network_weights(net: torch.nn.Module, model_dir: Path) -> None:
    """SigLIP2 loads separately from vision_encoder/ during model construction."""
    state = snapshot_network_state(model_dir)
    missing, unexpected = net.load_state_dict(state, strict=False)
    missing = [key for key in missing if not key.startswith("und_vision_tower.")]
    if missing or unexpected:
        raise RuntimeError(f"{model_dir}: missing {missing[:5]}, unexpected {unexpected[:5]}")
    logger.info("Loaded %d snapshot tensors (0 missing, 0 unexpected) from %s", len(state), model_dir)
