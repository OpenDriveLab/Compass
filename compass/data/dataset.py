"""Compass JPEG training windows. Episode IDs join the two annotation dictionaries.

Actions are ego deltas from image i to i+1. The terminal row is zero. Stage IDs
are one-based; a completion frame still belongs to the stage it completes.
"""

from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from Compass.compass.data import prompts
from Compass.compass.data.action.action_processing import ActionNormalizer, RAW_ACTION_DIM
from Compass.compass.data.keyframe_map import integrate_se2, render_keyframe_map
from Compass.compass.data.qa_targets import (
    GROUNDING_QA_FIELDS,
    MAX_HISTORY_IDS,
    explored_area,
    keyframe_direction,
    stage_target_kf,
    validate_here_radius,
)
from Compass.compass.data.sampler import WindowSampler

VIDEO_FPS = 4.0
# Wan VAE causal temporal stride: 1 clean frame + 4k future frames keeps future pixels out
# of the clean latent.
VIDEO_TEMPORAL_DOWNSAMPLE = 4
STOP_TAIL_FRAMES = 5
# Stop GT turn detection: |dyaw| > 0.17 rad, or inside any 5-step window with |sum dyaw| > 0.2.
TURN_FRAME_THRESHOLD = 0.17
TURN_ROLLING_SIZE = 5
TURN_ROLLING_THRESHOLD = 0.2
# Plan GT: same-direction turns separated by <= 3 straight frames are bridged.
PLAN_TURN_THRESHOLD = 0.17
PLAN_BRIDGE_GAP = 3
KINDS = ("qa", "va")


@dataclass
class Episode:
    name: str
    image_dir: Path
    task_type: str
    instruction: str
    actions: np.ndarray  # float32 [N, 3]
    keyframes: np.ndarray  # int64, strictly increasing, starts at 0
    stages: tuple[str, ...]
    stage_boundaries: tuple[int, ...]
    detections: tuple[tuple[int, ...], ...] | None

    @property
    def n_frames(self) -> int:
        return len(self.actions)

    @cached_property
    def plan_labels(self) -> np.ndarray:
        return gap_merged_turn(self.actions[:, 2])

    @cached_property
    def stop_start(self) -> int:
        return stop_start(self)

    def stage_frames(self, stage_id: int) -> tuple[int, ...] | None:
        return None if self.detections is None else self.detections[stage_id - 1]


def _int_list(value, name: str) -> list[int]:
    if not isinstance(value, list) or any(type(v) is not int for v in value):
        raise ValueError(f"{name} must be a list of ints")
    return value


def decode_frames(directory: Path, indices: list[int], size: tuple[int, int]) -> np.ndarray:
    """Decode only the requested JPEGs, including the common QA/VA anchor once."""
    images = {}
    for i in dict.fromkeys(indices):
        with Image.open(directory / f"{i:06d}.jpg") as image:
            image = image.convert("RGB")
            if image.size != size:
                image = image.resize(size, Image.Resampling.BICUBIC)
            images[i] = np.asarray(image)
    return np.stack([images[i] for i in indices])


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key in Compass data")
    return result


def load_episodes(root: str | Path) -> list[Episode]:
    """Join by ID, never by JSON order. Do not open media until sampling."""
    root = Path(root)
    metadata = json.loads((root / 'training_metadata.json').read_bytes(), object_pairs_hook=_unique)
    records = json.loads((root / 'annotations.json').read_bytes(), object_pairs_hook=_unique)
    if not isinstance(records, dict) or not isinstance(metadata, dict) or records.keys() != metadata.keys():
        raise ValueError("annotations.json and training_metadata.json must have identical episode IDs")
    episodes = []
    for name in sorted(records):
        where = f"{root}: {name}"
        if not re.fullmatch(r"[a-f0-9]{32}", name):
            raise ValueError(f"{where}: invalid episode ID")
        rec, meta = records.pop(name), metadata.pop(name)
        if rec.get('type') not in ('ifn', 'bvn', 'hbn'):
            raise ValueError(f'{where}: expected type ifn, bvn or hbn')
        actions = np.asarray([(a['dx'], a['dy'], a['dyaw']) for a in rec['actions']], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != 3 or len(actions) < 2 or not np.isfinite(actions).all():
            raise ValueError(f"{where}: actions must be finite [N >= 2, 3]")
        n = len(actions)
        if actions[-1].any():
            raise ValueError(f"{where}: terminal action must be zero")
        if not isinstance(rec['instructions'], list) or len(rec['instructions']) != 1:
            raise ValueError(f"{where}: expected one instruction")
        instruction = rec['instructions'][0]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(f"{where}: empty instruction")
        keyframes = _int_list(meta["keyframes"], "keyframes")
        if not keyframes or keyframes[0] != 0 or keyframes[-1] >= n or any(
            b <= a for a, b in itertools.pairwise(keyframes)
        ):
            raise ValueError(f"{where}: keyframes must increase strictly from 0 within the episode")
        stages = meta["stages"]
        if not isinstance(stages, list) or not stages or any(not isinstance(s, str) or not s.strip() for s in stages):
            raise ValueError(f"{where}: stages must be non-empty descriptions")
        boundaries = _int_list(meta["stage_boundaries"], "stage_boundaries")
        if len(boundaries) != len(stages) - 1 or any(
            not 0 <= b < n - 1 for b in boundaries
        ) or any(b <= a for a, b in itertools.pairwise(boundaries)):
            raise ValueError(f"{where}: invalid stage boundaries")
        detections = meta["detections"]
        if detections is not None:
            if not isinstance(detections, list) or len(detections) != len(stages):
                raise ValueError(f"{where}: detections must be null or one list per stage")
            for frames in detections:
                frames = _int_list(frames, "detections")
                if not set(frames).issubset(keyframes) or any(b <= a for a, b in itertools.pairwise(frames)):
                    raise ValueError(f"{where}: detection frames must be sorted, unique and inside the episode")
            detections = tuple(tuple(frames) for frames in detections)
        episodes.append(
            Episode(
                name=name,
                image_dir=root / 'images' / name,
                task_type=rec['type'],
                instruction=instruction.strip(),
                actions=actions,
                keyframes=np.asarray(keyframes, dtype=np.int64),
                stages=tuple(s.strip() for s in stages),
                stage_boundaries=tuple(boundaries),
                detections=detections,
            )
        )
    if not episodes:
        raise ValueError(f"{root}: no episodes")
    return episodes


# --------------------------------------------------------------------------- #
# Labels (pure functions of the episode)
# --------------------------------------------------------------------------- #


def stage_id_at(episode: Episode, frame: int) -> int:
    """1-based stage executing at ``frame``."""
    return 1 + sum(frame > b for b in episode.stage_boundaries)


def turn_frames(actions: np.ndarray) -> np.ndarray:
    """Per-frame turn mask used by the stop label."""
    yaws = np.asarray(actions[:, 2], dtype=np.float64)
    turn = np.abs(yaws) > TURN_FRAME_THRESHOLD
    if len(yaws) >= TURN_ROLLING_SIZE:
        rolling = np.convolve(yaws, np.ones(TURN_ROLLING_SIZE), mode="valid")
        for start in np.flatnonzero(np.abs(rolling) > TURN_ROLLING_THRESHOLD):
            turn[start : start + TURN_ROLLING_SIZE] = True
    return turn


def stop_start(episode: Episode) -> int:
    """First stop=true frame: straight tail after the last turn, within the final stage and
    the last ``STOP_TAIL_FRAMES`` frames. Without a straight tail only the final frame stops."""
    n = episode.n_frames
    turns = np.flatnonzero(turn_frames(episode.actions))
    straight = int(turns[-1]) + 1 if len(turns) else 0
    final_stage = episode.stage_boundaries[-1] + 1 if episode.stage_boundaries else 0
    return min(n - 1, max(straight, final_stage, n - STOP_TAIL_FRAMES))


def gap_merged_turn(yaw: np.ndarray) -> np.ndarray:
    """0 front / 1 left / 2 right per step; opposite turns break a bridge."""
    yaw = np.asarray(yaw, dtype=np.float64)
    labels = np.where(yaw > PLAN_TURN_THRESHOLD, 1, np.where(yaw < -PLAN_TURN_THRESHOLD, 2, 0)).astype(np.int8)
    last = None
    for i in range(len(labels)):
        if labels[i] == 0:
            continue
        if last and last[0] == labels[i] and 0 < i - last[1] - 1 <= PLAN_BRIDGE_GAP:
            labels[last[1] + 1 : i] = labels[i]
        last = (labels[i], i)
    return labels


def plan_label(episode: Episode, current: int) -> str:
    """Intended motion at ``current`` (dyaw > 0 is left); the final frame is front."""
    if current == episode.n_frames - 1:
        return "front"
    return prompts.PLAN_VALUES[int(episode.plan_labels[current])]


def previous_plan_label(episode: Episode, current: int) -> str | None:
    """Ground-truth plan of the previous frame; omitted at frame 0."""
    return plan_label(episode, current - 1) if current else None


def history_frames(episode: Episode, current: int, max_frames: int) -> list[int]:
    """Reasoner camera frames: the latest ``max_frames - 1`` keyframes before ``current``, then ``current``."""
    stop = int(np.searchsorted(episode.keyframes, current, side="left"))
    return [*episode.keyframes[max(0, stop - (max_frames - 1)) : stop].tolist(), current]


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #


class CotrainDataset(Dataset):
    """One route over shared episodes. Indices are global draw counters."""

    def __init__(
        self,
        kind: str,
        episodes: list[Episode],
        model_dir: str,
        *,
        action_q01: tuple[float, ...],
        action_q99: tuple[float, ...],
        seed: int,
        resolution: tuple[int, int],
        horizon: int,
        num_und_history_frames: int,
        max_action_dim: int,
        domain_id: int,
        caption_dropout_prob: float,
        qa_stage_probability: float,
        qa_plan_probability: float,
        qa_grounding_probability: float,
        qa_grounding_current_stage_probability: float,
        qa_explored_none_probability: float,
        here_radius_m: float,
        stop_fraction: float,
        turn_extra: int,
        processor=None,
    ):
        if kind not in KINDS:
            raise ValueError(f"invalid task {kind!r}")
        if horizon < VIDEO_TEMPORAL_DOWNSAMPLE or horizon % VIDEO_TEMPORAL_DOWNSAMPLE:
            raise ValueError(f"horizon must be a positive multiple of {VIDEO_TEMPORAL_DOWNSAMPLE}")
        if not 1 <= num_und_history_frames <= MAX_HISTORY_IDS + 1:
            raise ValueError(f"num_und_history_frames must be in [1, {MAX_HISTORY_IDS + 1}]")
        self.kind, self.seed = kind, int(seed)
        self.model_dir = model_dir
        self.resolution = (int(resolution[0]), int(resolution[1]))
        self.horizon = int(horizon)
        self.num_frames = 1 + self.horizon
        self.num_und_history_frames = int(num_und_history_frames)
        self.max_action_dim = int(max_action_dim)
        self.domain_id = int(domain_id)
        self.caption_dropout_prob = float(caption_dropout_prob)
        self.qa_stage_probability = float(qa_stage_probability)
        self.qa_plan_probability = float(qa_plan_probability)
        self.qa_grounding_probability = float(qa_grounding_probability)
        self.qa_grounding_current_stage_probability = float(qa_grounding_current_stage_probability)
        self.qa_explored_none_probability = float(qa_explored_none_probability)
        self.here_radius_m = validate_here_radius(here_radius_m)
        self.normalizer = ActionNormalizer(action_q01, action_q99)
        self._processor = processor
        self.episodes = episodes
        self._cum = np.concatenate([[0], np.cumsum([e.n_frames for e in self.episodes])]).astype(np.int64)
        self.sampler = WindowSampler(episodes, kind, self.seed, stop_fraction, turn_extra)

    def __len__(self) -> int:
        return int(self._cum[-1])

    @property
    def processor(self):
        # Built lazily: tokenizer objects do not survive fork into DataLoader workers cleanly.
        if self._processor is None:
            from Compass.compass.pipeline.processors import build_processor

            self._processor = build_processor(self.model_dir)
        return self._processor

    def window(self, global_id: int) -> tuple[int, int]:
        """Window id -> (episode index, current frame)."""
        j = int(np.searchsorted(self._cum, global_id, side="right")) - 1
        return j, int(global_id - self._cum[j])

    def locate(self, index: int) -> tuple[int, int]:
        """Dataset index -> (episode index, current frame)."""
        if index < 0:
            raise IndexError(index)
        return self.window(self.sampler.draw(int(index)))

    def __getitem__(self, index: int) -> dict[str, Any]:
        j, current = self.locate(index)
        raw = self.raw_sample(j, current, draw=int(index))
        return self.encode_qa(raw) if self.kind == "qa" else self.encode_va(raw)

    def _rng(self, draw: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, KINDS.index(self.kind), 1, draw])

    # ---- raw (unencoded) samples ---------------------------------------- #

    def raw_sample(self, episode_index: int, current: int, draw: int = 0) -> dict[str, Any]:
        """Unencoded window; ``actions`` (VA) are raw ``[dx, dy, dyaw]``, normalized only by ``encode_va``."""
        episode = self.episodes[episode_index]
        if not 0 <= current < episode.n_frames:
            raise IndexError(current)
        selected = history_frames(episode, current, self.num_und_history_frames)
        meta = {"episode": episode.name, "current": current, "und_frame_indices": selected}
        rng = self._rng(draw)
        # One decode serves both towers; for VA, current is the last reasoner frame and the clean frame.
        future = list(range(current, min(current + self.num_frames, episode.n_frames))) if self.kind == "va" else []
        decoded = decode_frames(episode.image_dir, [*selected, *future], self.resolution)
        history = decoded[: len(selected) - 1]
        keyframe_map = render_keyframe_map(episode.actions, selected[:-1], current, self.resolution)
        # Reasoner images [history..., map, current] as uint8 [H, W, 3].
        images = [*history, keyframe_map, decoded[len(selected) - 1]]
        if self.kind == "qa":
            return {**self._qa_text(episode, current, selected, rng), "images": images, "meta": meta}

        # Past the end: repeat the last frame, paired with zero actions.
        video = decoded[len(selected) :]
        video = np.concatenate([video, np.repeat(video[-1:], self.num_frames - len(video), axis=0)])
        actions = np.zeros((self.horizon, 3), dtype=np.float32)
        real = episode.actions[current : current + self.horizon]
        actions[: len(real)] = real
        caption = prompts.build_va_prompt(
            episode.instruction, episode.stages, self.horizon, previous_plan=previous_plan_label(episode, current)
        )
        if rng.random() < self.caption_dropout_prob:
            caption = ""  # CFG unconditional branch
        return {"images": images, "video": video, "actions": actions, "prompt": caption, "meta": meta}

    def qa_fields(self, episode: Episode, current: int, explored: str, rng: np.random.Generator):
        """Sample supervised questions and optionally refer to a previous stage."""
        stage = stage_id_at(episode, current)
        fields = ["stop"]
        if rng.random() < self.qa_stage_probability:
            fields.append("stage")
        if rng.random() < self.qa_plan_probability:
            fields.append("plan")
        q4_stage = None
        final_hbn = episode.task_type == 'hbn' and stage == len(episode.stages)
        if episode.stage_frames(stage) and (final_hbn or rng.random() < self.qa_grounding_probability):
            fields += GROUNDING_QA_FIELDS
            previous = [s for s in range(1, stage) if episode.stage_frames(s)]
            q4_stage = stage
            if previous and rng.random() >= self.qa_grounding_current_stage_probability:
                q4_stage = int(rng.choice(previous))
        if explored != "none" or rng.random() < self.qa_explored_none_probability:
            fields.append("explored_area")
        return prompts.canonical_qa_fields(fields), q4_stage

    def _qa_text(self, episode: Episode, current: int, selected: list[int], rng) -> dict[str, Any]:
        history = selected[:-1]
        stage = stage_id_at(episode, current)
        explored = explored_area(episode.actions, history, current)
        fields, q4_stage = self.qa_fields(episode, current, explored, rng)
        target_kf, direction = None, None
        if "target_kf" in fields:
            eligible, target_kf = stage_target_kf(episode.stage_frames(q4_stage), history, current)
            if not eligible:  # Missing evidence is not a supervised "none".
                fields = tuple(f for f in fields if f not in GROUNDING_QA_FIELDS)
            elif target_kf is None:  # eligible, but no supplied history frame shows the target
                direction = "none"
            else:
                xy, yaw = integrate_se2(episode.actions[:current])
                direction = keyframe_direction(xy, yaw, history, target_kf, current, self.here_radius_m)
        # Prompt and answer must cover the same fields, or an early EOS becomes the target.
        prompt = prompts.build_qa_prompt(
            episode.instruction,
            episode.stages,
            fields,
            grounding_stage_id=q4_stage if q4_stage not in (None, stage) else None,
            grounding_here_radius_m=self.here_radius_m,
            previous_plan=previous_plan_label(episode, current),
        )
        answer = prompts.build_qa_answer(
            fields,
            stop=current >= episode.stop_start,
            stage_id=stage,
            plan=plan_label(episode, current),
            target_kf=target_kf,
            target_kf_direction=direction,
            explored_area=explored,
        )
        return {"prompt": prompt, "answer": answer, "qa_fields": fields}

    # ---- encoding -------------------------------------------------------- #

    def encode_qa(self, raw: dict[str, Any]) -> dict[str, Any]:
        from Compass.compass.pipeline.processors import encode_navigation_qa

        encoded = encode_navigation_qa(self.processor, raw["images"], raw["prompt"], raw["answer"])
        return {
            "input_ids": encoded["input_ids"],
            "labels": encoded["labels"],
            "und_pixel_values": encoded["pixel_values"],
            "und_grid_thw": encoded["grid_thw"],
        }

    def encode_va(self, raw: dict[str, Any]) -> dict[str, Any]:
        from Compass.compass.pipeline.packing import SequencePlan
        from Compass.compass.pipeline.processors import encode_und_history

        encoded = encode_und_history(self.processor, raw["images"], raw["prompt"])
        action = self.normalizer.encode(torch.from_numpy(raw["actions"]), self.max_action_dim)
        return {
            # Leading singleton: the model expects each sample video as [1, 3, T, H, W].
            "video": torch.from_numpy(raw["video"]).permute(3, 0, 1, 2).float().div_(127.5).sub_(1).unsqueeze(0),
            "action": action,
            "raw_action_dim": torch.tensor(RAW_ACTION_DIM),
            "text_token_ids": encoded["input_ids"].unsqueeze(0),
            "und_pixel_values": encoded["pixel_values"],
            "und_grid_thw": encoded["grid_thw"],
            "conditioning_fps": torch.tensor(VIDEO_FPS),
            "domain_id": torch.tensor(self.domain_id),
            # Video latent frame 0 (the current frame) is given; all 12 actions are generated.
            "sequence_plan": SequencePlan(und_vision_tokens=encoded["n_pad"]),
        }


def to_device(batch: dict, device) -> dict:
    """Move tensors and lists of tensors, leaving the packing plans on the host."""
    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            value = value.to(device, non_blocking=True)
        elif isinstance(value, list) and value and torch.is_tensor(value[0]):
            value = [t.to(device, non_blocking=True) for t in value]
        out[key] = value
    return out


def collate(samples: list[dict]) -> dict[str, Any]:
    """Every key becomes a length-B list except ``conditioning_fps``, which is stacked."""
    out: dict[str, Any] = {key: [s[key] for s in samples] for key in samples[0]}
    if "conditioning_fps" in out:
        out["conditioning_fps"] = torch.stack(out["conditioning_fps"])
    return out
