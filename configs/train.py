"""Training schedule; all intervals are measured in optimizer steps."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from Compass.configs.data import DataConfig
from Compass.configs.model import ModelConfig

# AdamW; train the vision projector but freeze the SigLIP encoder.
WEIGHT_DECAY = 0.05
BETAS = (0.9, 0.99)
EPS = 1e-8
GRAD_CLIP_NORM = 1.0

# Constant base LR; action projections warm up, then decay to ACTION_MIN_LR at max_steps.
BASE_LR = 1e-5
ACTION_PEAK_LR = 1e-4
ACTION_MIN_LR = 1e-5
ACTION_WARMUP_FRACTION = 0.01
ACTION_PARAM_PREFIXES = ("action2llm.", "llm2action.")


@dataclass(frozen=True)
class TrainConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)

    max_steps: int = 60_000
    """Total optimizer steps, including action-head warmup and cosine decay."""

    accumulate_grad_batches: int = 1

    devices: int = 8
    """GPUs per node; defaults to 32 GPUs across four nodes. Under torchrun the launcher determines the topology."""

    num_nodes: int = 4

    save_every: int = 2_000
    """Save a full checkpoint every N steps and on the final step."""

    seed: int = 42

    output_root: Path = Path("output")
    """Parent directory for per-run logs and checkpoints."""
