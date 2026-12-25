# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Reasoner inputs from the local Cosmos3-Edge processor.

The reasoner always sees its images (history keyframes, map, current frame) as one video
at 1 FPS: frame ``i`` gets the ``<i.0 seconds>`` marker, then ``<|vision_start|>``, its
merged ``<|video_pad|>`` slots and ``<|vision_end|>``. Two encoders exist:

* ``encode_und_history``: VA segment, user turn + generation prompt;
* ``encode_navigation_qa``: QA turn (thinking disabled), with assistant-only labels.

``video_metadata`` must reach the processor with the fps and ``do_sample_frames=False``,
otherwise timestamps fall back to 24 FPS and frames get resampled -- silently.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from Compass.compass.pipeline.processors.cosmos3_edge_processing import (
    NemotronNanoV3BridgeProcessor,
    build_cosmos3_edge_processor,
)

_TIMESTAMP_RE = re.compile(r"<(\d+\.\d) seconds>")
_VERIFIED_FRAME_COUNTS: set[tuple[int, int]] = set()


def build_processor(model_dir: str | Path) -> NemotronNanoV3BridgeProcessor:
    """Processor of a local Cosmos3-Edge snapshot (``config.json`` ``model_type == "cosmos3_edge"``)."""
    config = Path(model_dir) / "config.json"
    if not config.is_file() or json.loads(config.read_text()).get("model_type") != "cosmos3_edge":
        raise ValueError(f"{model_dir!r} is not a local Cosmos3-Edge snapshot")
    return build_cosmos3_edge_processor(str(model_dir))


def video_pad_id(processor: Any) -> int:
    """Id of ``<|video_pad|>``, the rows the packer fills with SigLIP2 features."""
    return int(processor.tokenizer.convert_tokens_to_ids("<|video_pad|>"))


def und_merge_size(processor: Any) -> int:
    """Spatial merge factor: pre-merge patch grid cells per reasoner token side."""
    return int(processor.video_processor.merge_size)


def _messages(frames: Sequence[np.ndarray], prompt: str, answer: str | None) -> list[dict[str, Any]]:
    indices = list(range(len(frames)))
    video = {"type": "video", "video": list(frames), "fps": 1.0, "frame_indices": indices, "total_num_frames": len(frames)}
    messages = [{"role": "user", "content": [video, {"type": "text", "text": prompt}]}]
    if answer is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return messages


def encode_und_history(processor: Any, frames: Sequence[np.ndarray], caption: str) -> dict[str, Any]:
    """VA reasoner segment: ``{"input_ids": [L], "grid_thw": [1,3], "pixel_values": [N,768], "n_pad": int}``."""
    n_frames = len(frames)
    if n_frames == 0:
        raise RuntimeError("encode_und_history called with no frames")
    metadata = {"fps": 1.0, "total_num_frames": n_frames, "frames_indices": list(range(n_frames))}
    out = processor.apply_chat_template(
        _messages(frames, caption, None),
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={"videos_kwargs": {"do_sample_frames": False, "video_metadata": metadata}},
    )
    input_ids = out["input_ids"][0].reshape(-1).to(torch.long)
    grid_thw = out["video_grid_thw"].to(torch.long)
    pixel_values = out["pixel_values_videos"].to(torch.float32)

    if int(grid_thw[0, 0]) != n_frames:
        raise RuntimeError(f"processor resampled {n_frames} frames down to {int(grid_thw[0, 0])}")
    merge = und_merge_size(processor)
    merged = int(grid_thw[0, 1] * grid_thw[0, 2]) // (merge**2)
    n_pad = int((input_ids == video_pad_id(processor)).sum())
    if n_pad != merged * n_frames:
        raise RuntimeError(f"{n_pad} vision slots != {merged}x{n_frames} (merged tokens per frame x frames)")
    if pixel_values.shape[0] != int(grid_thw.prod()):
        raise RuntimeError(f"pixel_values has {pixel_values.shape[0]} patches, grid_thw={grid_thw.tolist()}")
    # Token counts alone cannot detect incorrect frame timestamps.
    key = (id(processor), n_frames)
    if key not in _VERIFIED_FRAME_COUNTS:
        found = _TIMESTAMP_RE.findall(processor.tokenizer.decode(input_ids.tolist()))
        if found != [f"{i:.1f}" for i in range(n_frames)]:
            raise RuntimeError(f"reasoner frame timestamps are wrong: {found}")
        _VERIFIED_FRAME_COUNTS.add(key)
    return {"input_ids": input_ids, "grid_thw": grid_thw, "pixel_values": pixel_values, "n_pad": n_pad}


def encode_navigation_qa(processor: Any, frames: Sequence[np.ndarray], prompt: str, answer: str | None) -> dict[str, Any]:
    """Encode a QA training turn or the generation prefix when answer is None."""
    if not frames:
        raise ValueError("frames must be non-empty")
    metadata = [{"fps": 1.0, "total_num_frames": len(frames), "frames_indices": list(range(len(frames)))}]
    encoded = processor.apply_chat_template(
        _messages(frames, prompt, answer),
        tokenize=True,
        add_generation_prompt=answer is None,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={"videos_kwargs": {"do_sample_frames": False, "video_metadata": metadata}},
    )
    input_ids = encoded["input_ids"].reshape(-1).to(torch.long)
    result = {
        "input_ids": input_ids,
        "pixel_values": encoded["pixel_values_videos"].to(torch.float32),
        "grid_thw": encoded["video_grid_thw"].to(torch.long),
    }
    if answer is None:
        return result
    labels = input_ids.clone()
    labels[~processor.add_assistant_tokens_mask(input_ids).to(dtype=torch.bool, device=labels.device)] = -100
    if not labels.ne(-100).any():
        raise RuntimeError("Cosmos chat template produced no supervised assistant tokens")
    result["labels"] = labels
    return result
