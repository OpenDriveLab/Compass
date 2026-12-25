"""Compass 1: train QA and video/action flow matching on one Cosmos3-Edge backbone."""

from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import dataclasses
import json
import logging
import math
import tempfile
from pathlib import Path

import lightning as L
import torch
import tyro
from lightning.fabric.plugins.io import TorchCheckpointIO
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.strategies import DDPStrategy

from Compass.configs.train import (
    ACTION_MIN_LR,
    ACTION_PARAM_PREFIXES,
    ACTION_PEAK_LR,
    ACTION_WARMUP_FRACTION,
    BASE_LR,
    BETAS,
    EPS,
    GRAD_CLIP_NORM,
    WEIGHT_DECAY,
    TrainConfig,
)
from Compass.configs.data import ACTION_Q01, ACTION_Q99
from Compass.configs.model import ACTION_LOSS_WEIGHT, LANGUAGE_LOSS_WEIGHT, VISION_LOSS_WEIGHT
from Compass.compass.data.datamodule import CotrainDataModule
from Compass.compass.data.dataset import to_device
from Compass.compass.model.omni_mot_model import OmniMoTModel
from Compass.compass.utils import create_run_dir
from Compass.compass.weights import load_network_weights

logger = logging.getLogger("train")

class TrainCheckpoint(L.Callback):
    """Save once per completed optimizer step, including the final off-grid step."""

    def __init__(self, interval: int):
        self.interval = interval

    def on_train_start(self, trainer, pl_module):
        self.previous = trainer.global_step

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if step == self.previous:
            return
        self.previous = step
        if step % self.interval == 0 or step == trainer.max_steps:
            path = Path(trainer.default_root_dir) / 'checkpoints' / f'step-{step:09d}.ckpt'
            trainer.save_checkpoint(path)


class CotrainModule(L.LightningModule):
    def __init__(self, model_dir: str, action_norm: dict, max_steps: int):
        super().__init__()
        self.save_hyperparameters()
        self.model = OmniMoTModel(model_dir)
        self._loss_sums = {}

    def transfer_batch_to_device(self, batch: dict, device: torch.device, dataloader_idx: int) -> dict:
        return to_device(batch, device)

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        # Lightning can carry an inactive route's last logged value into later
        # steps. Write sparse component series only for the active route.
        components = {}
        if batch['task'] == 'qa':
            raw = self.model.qa_loss(batch)
            loss = LANGUAGE_LOSS_WEIGHT * raw
        else:
            acc = self.trainer.accumulate_grad_batches
            video, action = self.model.va_loss(
                batch, iteration=self.global_step * acc + batch_idx % acc, rank=self.global_rank,
            )
            raw = video + action
            loss = VISION_LOSS_WEIGHT * video + ACTION_LOSS_WEIGHT * action
            components.update(video=video, action=action)
        if not torch.isfinite(loss):
            # Backward still runs on every rank (DDP); the bad gradients are zeroed before clipping.
            logger.warning("step %d: non-finite %s loss", self.global_step, batch["task"])
        components[batch['task']] = raw
        components['weighted'] = loss
        for key, value in components.items():
            self._loss_sums[key] = self._loss_sums.get(key, 0) + value.detach().float()
        return loss

    def on_before_optimizer_step(self, optimizer):
        # One synchronized scalar per component per update, even under gradient
        # accumulation. The epoch schedule guarantees matching keys on every rank.
        names = list(self._loss_sums)
        values = torch.stack(list(self._loss_sums.values())) / self.trainer.accumulate_grad_batches
        self._loss_sums.clear()
        values = self.trainer.strategy.reduce(values, reduce_op='mean')
        if self.trainer.is_global_zero and self.logger is not None:
            metrics = {f'train/{name}_loss': value for name, value in zip(names, values.tolist())}
            metrics.update({f"lr/{group['name']}": group['lr'] for group in optimizer.param_groups})
            self.logger.log_metrics(metrics, step=self.global_step)
        self.log('weighted_loss', values[-1], prog_bar=True, logger=False, batch_size=1)

    def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None) -> None:
        # Lightning cannot clip with fused AdamW, so clip here. Zero non-finite gradients first,
        # or one NaN turns the global norm (and then every parameter) into NaN.
        for param in self.model.parameters():
            if param.grad is not None:
                torch.nan_to_num(param.grad, nan=0.0, posinf=0.0, neginf=0.0, out=param.grad)
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), GRAD_CLIP_NORM)
        self.log("train/grad_norm", norm)

    def configure_optimizers(self):
        # action2llm / llm2action: linear warmup from zero, then cosine to ACTION_MIN_LR.
        # Everything else (action_modality_embed included) stays at BASE_LR.
        base, action = [], []
        for name, param in self.model.net.named_parameters():
            if param.requires_grad:
                (action if name.startswith(ACTION_PARAM_PREFIXES) else base).append(param)
        optimizer = torch.optim.AdamW(
            [{"name": "base", "params": base, "lr": BASE_LR}, {"name": "action", "params": action, "lr": ACTION_PEAK_LR}],
            betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY, fused=True,
        )
        max_steps, floor = self.hparams.max_steps, ACTION_MIN_LR / ACTION_PEAK_LR
        # Round up for short runs, reserving at least one step for decay.
        warmup_steps = min(math.ceil(max_steps * ACTION_WARMUP_FRACTION), max_steps - 1)

        def action_factor(step: int) -> float:
            # LambdaLR step counts completed optimizer updates, including QA and VA.
            if step < warmup_steps:
                return step / warmup_steps
            progress = min(1.0, (step - warmup_steps) / (max_steps - warmup_steps))
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [lambda step: 1.0, action_factor])
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["action_norm"] = self.hparams.action_norm
        checkpoint["window"] = {"unified_va_qa_prompt": True, "unified_previous_plan": True,
                                "compact_unified_prompt": True, "execution_horizon": 12}

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        if checkpoint.get('action_norm') != self.hparams.action_norm:
            raise ValueError('Incompatible action normalization')
        # The LR lambdas are not saved; a different max_steps would silently bend the cosine.
        saved = checkpoint["hyper_parameters"]["max_steps"]
        if saved != self.hparams.max_steps:
            raise ValueError(f"resume must keep max_steps: checkpoint {saved} != current {self.hparams.max_steps}")


class StreamingCheckpointIO(TorchCheckpointIO):
    """Stream to a temporary file and rename (the default buffers the ~30 GB checkpoint in RAM); mmap on load."""

    def save_checkpoint(self, checkpoint, path, storage_options=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
            try:
                torch.save(checkpoint, f)
                f.flush()
                os.fsync(f.fileno())
            except BaseException:
                Path(f.name).unlink(missing_ok=True)
                raise
        os.replace(f.name, path)

    def load_checkpoint(self, path, map_location=None, weights_only=None):
        return torch.load(path, map_location="cpu", weights_only=weights_only, mmap=True)


def main(cfg: TrainConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if min(cfg.max_steps, cfg.save_every, cfg.devices, cfg.accumulate_grad_batches, cfg.num_nodes) < 1:
        raise ValueError('Step counts, accumulation and device counts must be positive')
    for filename in ('annotations.json', 'training_metadata.json'):
        path = Path(cfg.data.train_dir) / filename
        if not path.is_file():
            raise FileNotFoundError(f'Missing Compass training file: {path}')
    if not torch.cuda.is_available():
        raise RuntimeError('Compass training requires CUDA and BF16 support')
    # The model is built directly on the current CUDA device: bind this rank's GPU first.
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    # Under torchrun the launcher decides the process layout.
    devices = int(os.environ.get("LOCAL_WORLD_SIZE", cfg.devices))
    num_nodes = int(os.environ.get("WORLD_SIZE", devices * cfg.num_nodes)) // devices
    run_dir = create_run_dir("train", cfg.output_root)

    resume = cfg.model.resume
    action_norm = {'q01': list(ACTION_Q01), 'q99': list(ACTION_Q99)}
    trainer = L.Trainer(
        accelerator="gpu",
        devices=devices,
        num_nodes=num_nodes,
        # QA steps skip the generation tower and action heads, VA steps skip lm_head.
        strategy=DDPStrategy(find_unused_parameters=True) if devices * num_nodes > 1 else "auto",
        precision="bf16-mixed",
        max_epochs=-1,
        max_steps=cfg.max_steps,
        accumulate_grad_batches=cfg.accumulate_grad_batches,
        # The datamodule shards both routes and schedules tasks itself.
        use_distributed_sampler=False,
        log_every_n_steps=1,
        logger=TensorBoardLogger(save_dir=run_dir, name="tensorboard", version=""),
        callbacks=[TrainCheckpoint(cfg.save_every)],
        enable_checkpointing=False,
        plugins=[StreamingCheckpointIO()],
        default_root_dir=run_dir,
        enable_model_summary=False,
    )
    if trainer.is_global_zero:
        snapshot = {**dataclasses.asdict(cfg), "run_dir": run_dir,
                    "devices": devices, "num_nodes": num_nodes, "action_norm": action_norm}
        (run_dir / "config.json").write_text(json.dumps(snapshot, indent=2, default=str) + "\n")

    L.seed_everything(cfg.seed, workers=True)
    module = CotrainModule(str(cfg.model.model_dir), action_norm, cfg.max_steps)
    if resume is None:
        load_network_weights(module.model.net, cfg.model.model_dir)
    datamodule = CotrainDataModule(cfg.data, model_dir=str(cfg.model.model_dir), accumulation=cfg.accumulate_grad_batches)
    trainer.fit(module, datamodule=datamodule, ckpt_path=resume, weights_only=False)
    if trainer.is_global_zero:
        logger.info("outputs in %s", run_dir)


if __name__ == "__main__":
    try:
        main(tyro.cli(TrainConfig))
    finally:
        # torchrun's early run-directory broadcast can own the process group
        # before Lightning sets up DDP. Release it on each rank at shutdown.
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
