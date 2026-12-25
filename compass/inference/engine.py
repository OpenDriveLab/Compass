"""VA first, then stream stop while completing all six navigation answers."""

import json
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from Compass.compass.data import prompts
from Compass.compass.data.keyframe_map import render_keyframe_map_from_poses
from Compass.compass.inference.cache import LayerKV, reason
from Compass.compass.inference.graphs import Graphs
from Compass.compass.inference.sampling import Branch, sample
from Compass.compass.model.mot.vfm_network import Cosmos3VFMNetwork
from Compass.compass.model.vae import WanVAE, TEMPORAL_COMPRESSION
from Compass.compass.pipeline.packing import ModalityData, _Builder
from Compass.compass.pipeline.processors import (
    build_processor, encode_navigation_qa, encode_und_history, und_merge_size, video_pad_id,
)
from Compass.configs.data import ACTION_Q01, ACTION_Q99, DataConfig
from Compass.configs.model import ModelConfig


def resolve_checkpoint(path: Path) -> tuple[Path, Path]:
    """Load a self-contained release directory or weights from a local training run."""
    weights = path / 'model.safetensors' if path.is_dir() else path
    if not weights.is_file():
        raise FileNotFoundError(f'Compass 1 checkpoint not found: {weights}')
    local = weights.parent
    if not path.is_dir() and not (local / 'config.json').is_file():
        local = ModelConfig.model_dir
    files = [
        'config.json', 'chat_template.jinja', 'tokenizer.json', 'tokenizer_config.json',
        'special_tokens_map.json', 'preprocessor_config.json', 'video_preprocessor_config.json',
        'vae/config.json', 'vae/diffusion_pytorch_model.safetensors',
    ]
    missing = [name for name in files if not (local / name).is_file()]
    if missing:
        raise FileNotFoundError(f'Missing files in {local}: {", ".join(missing)}. Download the full model directory.')
    return local, weights


@dataclass(frozen=True)
class View:
    image: np.ndarray  # RGB uint8 [192, 320, 3]
    pose: tuple[float, float, float]  # episode coordinates: x, y, yaw


def load_network(model_dir, checkpoint):
    with torch.device('meta'):
        net = Cosmos3VFMNetwork(str(model_dir), activation_checkpointing=False)
    if checkpoint.suffix == '.safetensors':
        with safe_open(checkpoint, framework='pt') as f:
            metadata = f.metadata() or {}
        norm = json.loads(metadata.get('action_norm', 'null'))
        window = json.loads(metadata.get('window', '{}'))
        state = load_file(checkpoint)
    else:
        ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
        norm, window = ckpt.get('action_norm'), ckpt.get('window', {})
        state = {k.removeprefix('model.net.'): v for k, v in ckpt['state_dict'].items()}
    if norm is not None and norm != {'q01': list(ACTION_Q01), 'q99': list(ACTION_Q99)}:
        raise ValueError('Checkpoint action normalization differs from Compass 1')
    required = dict(unified_previous_plan=True, unified_va_qa_prompt=True, predict_video=True,
                    execution_horizon=DataConfig.horizon, num_future_frames=DataConfig.horizon)
    for key, expected in required.items():
        if window.get(key, expected) != expected:
            raise ValueError(f'Expected Compass 1 {key}={expected}')
    net.to(dtype=torch.bfloat16).to_empty(device='cuda')
    net.language_model.model.rotary_emb.reset_buffers('cuda')
    net.load_state_dict(state, strict=True)
    return net.eval().requires_grad_(False)


class CompassEngine:
    """Compass 1 navigation for one episode at a time. Call reset before the first step."""

    def __init__(self, checkpoint: str | Path, guidance: float = 1.5):
        model_dir, checkpoint = resolve_checkpoint(Path(checkpoint).expanduser())
        if not np.isfinite(guidance) or guidance < 0:
            raise ValueError('Guidance must be finite and nonnegative')
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError('Compass 1 requires an NVIDIA GPU with native BF16 support')
        self.guidance = guidance
        self.processor = build_processor(model_dir)
        self.net = load_network(model_dir, checkpoint)
        self.graphs = Graphs(self.net.language_model)
        self.blank_ids = {}
        self.vae = WanVAE(str(model_dir / 'vae'), dtype=torch.bfloat16)
        self.clear()

    def clear(self):
        self.instruction = None
        self.stages = []
        self.history = []
        self.previous_plan = None

    def reset(self, instruction: str, stages: list[str] | None = None):
        self.clear()
        self.instruction = instruction
        self.stages = stages or [instruction]

    def _features(self, encoded, cached):
        count, h, w = encoded['grid_thw'][0].tolist()
        n = count - len(cached)
        pixels = encoded['pixel_values'][-n * h * w:].cuda()
        fresh = self.net.encode_und_vision(ModalityData(tokens=[pixels], token_shapes=[(n, h, w)]))
        return torch.cat([*cached, fresh])

    def _decode(self, va, frames, prompt, on_stop):
        proc = self.processor
        qa = encode_navigation_qa(proc, frames, prompt, None)
        ids = qa['input_ids'].tolist()
        builder = _Builder()
        builder.und_segment(ids, qa['pixel_values'], qa['grid_thw'], video_pad_id(proc), und_merge_size(proc),
                            use_float=False, tail=[])
        positions = torch.cat(builder.positions, dim=1)
        # Both encoders receive the same frames in training order. Never share the answer-format tail.
        common = next((i for i, (a, b) in enumerate(zip(va.ids, ids)) if a != b), min(len(va.ids), len(ids)))
        if (common <= builder.und.sequence_indexes[-1] or common == len(ids)
                or not torch.equal(positions[:, :common], va.positions[:, :common])):
            raise ValueError('Incompatible multimodal prefix')
        cache = [LayerKV(kv.key[:common], kv.value[:common]) for kv in va.cache]
        lm = self.net.language_model
        tokens = qa['input_ids'][common:].cuda()
        pos = positions[:, common:].cuda()
        generated, stop = [], None
        graph = None
        max_tokens = 64
        for i in range(max_tokens):
            if graph is None:
                hidden, cache = reason(lm.model, lm.model.embed_tokens(tokens), pos, cache)
                tokens = lm.lm_head(hidden[-1:]).argmax(-1)
            else:
                tokens = graph.next_token(tokens, pos)
            token = tokens.item()
            if token == proc.tokenizer.eos_token_id:
                break
            generated.append(token)
            if stop is None:
                first = proc.tokenizer.decode(generated).strip()
                if first in ('stop: true', 'stop: false'):
                    stop = first == 'stop: true'
                    on_stop(stop)
                elif '\n' in first or i >= 7:
                    raise ValueError('Invalid stop answer')
            # On a cold start or capacity increase, keep graph capture off the stop path.
            if graph is None and (stop is not None or self.graphs.ready('qa', len(ids) + max_tokens)):
                graph = self.graphs.prepare('qa', cache, max_tokens=max_tokens - i)
            pos = pos[:, -1:] + 1
        lines = proc.tokenizer.decode(generated, skip_special_tokens=True).strip().splitlines()
        answers = dict(line.split(': ', 1) for line in lines)
        if (stop is None or tuple(answers) != prompts.QA_FIELD_ORDER or answers['plan'] not in prompts.PLAN_VALUES
                or answers['stop'] != str(stop).lower()):
            raise ValueError('Incomplete navigation answer')
        return answers

    @torch.inference_mode()
    @torch.autocast('cuda', dtype=torch.bfloat16)
    def step(self, current: View, *, keyframes=(), current_is_keyframe=False,
             on_actions: Callable, on_stop: Callable, seed: int | None = None):
        """Stream motion increments and stop, then return video latents, actions and all QA fields."""
        if not self.instruction:
            raise RuntimeError('Call reset before step')
        limit = DataConfig.num_und_history_frames - 1
        history = (self.history + [(v, None) for v in keyframes])[-limit:]
        views = [v for v, _ in history]
        poses = np.asarray([v.pose for v in [*views, current]])
        map_image = render_keyframe_map_from_poses(poses, DataConfig.resolution)
        frames = [v.image for v in views] + [map_image, current.image]
        args = dict(instruction=self.instruction, stages=self.stages, previous_plan=self.previous_plan)
        prompt = prompts.build_va_prompt(**args, horizon=DataConfig.horizon)
        encoded = encode_und_history(self.processor, frames, prompt)
        features = self._features(encoded, [f for _, f in history if f is not None])
        rgb = torch.from_numpy(current.image.copy()).cuda().permute(2, 0, 1).float() / 127.5 - 1
        z = self.vae.encode(rgb[None, :, None])
        seed = secrets.randbits(32) if seed is None else seed

        def noise(*shape):
            # Restart the random stream per modality for reproducible sampling across GPUs.
            return torch.from_numpy(np.random.RandomState(seed).standard_normal(shape).astype(np.float32)).cuda()

        video = noise(1, z.shape[1], 1 + DataConfig.horizon // TEMPORAL_COMPRESSION, *z.shape[-2:])
        video[:, :, :1] = z
        action = noise(DataConfig.horizon, DataConfig.max_action_dim).bfloat16().float()
        action[:, 3:] = 0
        cond = Branch(self.net, self.processor, encoded, features, video, action, self.graphs)
        null = None
        if self.guidance != 1:
            grid = tuple(encoded['grid_thw'][0].tolist())
            if grid in self.blank_ids:
                blank = dict(encoded, input_ids=self.blank_ids[grid])
            else:
                blank = encode_und_history(self.processor, frames, '')
                self.blank_ids[grid] = blank['input_ids']
            null = Branch(self.net, self.processor, blank, features, video, action, self.graphs, 'null')
        video, prediction = sample(cond, null, video, action, self.guidance)
        lo, hi = torch.tensor(ACTION_Q01), torch.tensor(ACTION_Q99)
        actions = prediction * ((hi - lo) / 2) + (hi + lo) / 2
        if not prediction.isfinite().all():
            raise ValueError('Invalid motion prediction')
        on_actions(actions.tolist())
        del null
        answers = self._decode(cond, frames, prompts.build_qa_prompt(**args, fields=prompts.VA_FIELDS), on_stop)
        # Commit only after the complete answer. Never add map/current as history for the current step.
        chunks = features.chunk(len(frames))
        committed = [(v, old if old is not None else chunks[i].clone()) for i, (v, old) in enumerate(history)]
        if current_is_keyframe:
            committed.append((current, chunks[-1].clone()))
        self.history = committed[-limit:]
        self.previous_plan = answers['plan']
        return video, actions, answers
