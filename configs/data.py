"""Data configuration for QA + VA cotraining."""

from __future__ import annotations

from dataclasses import dataclass

from tyro.conf import Suppress

# Compass 1 body-frame increments: forward (m), left (m), yaw (rad).
ACTION_Q01 = (-0.10668488591909409, -0.20112963020801544, -0.2939852774143219)
ACTION_Q99 = (0.5417478680610657, 0.2049417793750763, 0.2852229177951813)


@dataclass
class DataConfig:
    train_dir: str = "data"
    """Root containing annotations.json, training_metadata.json and images/."""
    batch_size: int = 8
    """Per-rank micro-batch size, shared by QA and VA."""
    num_workers: int = 0
    """DataLoader workers per route."""
    epoch_windows: int = 1_024_000
    """Global windows per logical epoch, rounded up to a complete QA/VA block."""
    stop_fraction: float = 0.25
    """Fraction of QA draws reserved for stop-positive windows."""
    turn_extra: int = 5
    """Extra copies of a turn-core window in the VA and non-stop QA pools."""
    seed: int = 42
    """Sampling seed."""

    # Fixed recipe below: editable in Python and recorded in config snapshots, hidden from the CLI.
    # Optimizer-step ratio QA:VA; all micro-batches of one optimizer step share one route.
    qa_weight: Suppress[int] = 1
    va_weight: Suppress[int] = 3
    resolution: Suppress[tuple[int, int]] = (320, 192)  # (W, H)
    # Future frames = actions per VA sample (multiple of 4).
    horizon: Suppress[int] = 12
    # Reasoner camera frames: up to 63 history keyframes + current (the map is extra).
    num_und_history_frames: Suppress[int] = 64
    max_action_dim: Suppress[int] = 64
    domain_id: Suppress[int] = 22
    # VA train prompt dropout for classifier-free guidance.
    caption_dropout_prob: Suppress[float] = 0.1
    # Train QA fields: stop always; stage / plan each with these probabilities; Q4/Q5 when the
    # current stage has detections, targeting the current stage or (otherwise) an earlier
    # detected stage; Q6 always when non-none, else with qa_explored_none_probability.
    qa_stage_probability: Suppress[float] = 0.5
    qa_plan_probability: Suppress[float] = 0.5
    qa_grounding_probability: Suppress[float] = 0.7
    qa_grounding_current_stage_probability: Suppress[float] = 0.7
    qa_explored_none_probability: Suppress[float] = 0.3
    here_radius_m: Suppress[float] = 0.3

    def dataset_kwargs(self) -> dict:
        """Keyword arguments shared by every CotrainDataset."""
        return {
            "action_q01": ACTION_Q01,
            "action_q99": ACTION_Q99,
            "stop_fraction": self.stop_fraction,
            "turn_extra": self.turn_extra,
            "seed": self.seed,
            "resolution": tuple(self.resolution),
            "horizon": self.horizon,
            "num_und_history_frames": self.num_und_history_frames,
            "max_action_dim": self.max_action_dim,
            "domain_id": self.domain_id,
            "caption_dropout_prob": self.caption_dropout_prob,
            "qa_stage_probability": self.qa_stage_probability,
            "qa_plan_probability": self.qa_plan_probability,
            "qa_grounding_probability": self.qa_grounding_probability,
            "qa_grounding_current_stage_probability": self.qa_grounding_current_stage_probability,
            "qa_explored_none_probability": self.qa_explored_none_probability,
            "here_radius_m": self.here_radius_m,
        }
