"""Cosmos3-Edge snapshot and Compass objective weights."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

VISION_LOSS_WEIGHT = 10.0
ACTION_LOSS_WEIGHT = 10.0
LANGUAGE_LOSS_WEIGHT = 30.0


@dataclass(frozen=True)
class ModelConfig:
    model_dir: Path = Path("models/Cosmos3-Edge")
    """Local Cosmos3-Edge snapshot including tokenizer, transformer, VAE and vision encoder."""

    resume: Path | None = None
    """Optional trusted Lightning .ckpt from the same training recipe."""
