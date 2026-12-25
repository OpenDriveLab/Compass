"""LightningDataModule routing QA and VA batches by optimizer step.

Each epoch shuffles its complete optimizer-step quotas once. Every micro-batch of one step uses the
same route, and the schedule depends only on ``(seed, step)``, so all DDP ranks run the same
modules in the same order (a mixed accumulation window would deadlock the next all-reduce).

Each route has a global batch cursor ``c``; rank ``r`` reads dataset draws
``(c * world + r) * batch_size + k``, so all ranks together consume every draw exactly once.
Cursors continue across epochs and are recomputed from ``trainer.global_step`` on resume.

"""

from __future__ import annotations

from typing import Any

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader

from Compass.configs.data import DataConfig
from Compass.compass.data.dataset import KINDS, CotrainDataset, collate, load_episodes


def stream_batches(cursor: int, batch_size: int, world_size: int, rank: int):
    """Endless per-rank batch indices of one route starting at a global batch cursor."""
    while True:
        first = (cursor * world_size + rank) * batch_size
        yield list(range(first, first + batch_size))
        cursor += 1


class RoutedLoader:
    """Training iterable over global micro-batches; one Lightning epoch = ``epoch_batches`` of them.

    Position and route cursors are pure functions of the global micro-batch index, which is
    taken from ``trainer.global_step * accumulation`` at every epoch start. A checkpoint resume
    therefore continues exactly after the last optimizer step, with no loader state to save.
    """

    def __init__(self, datasets: dict[str, CotrainDataset], config: DataConfig, *, accumulation: int,
                 world_size: int, rank: int, steps_per_epoch: int, loader_kwargs: dict, trainer=None):
        self.datasets, self.config, self.trainer = datasets, config, trainer
        self.accumulation, self.world_size, self.rank = accumulation, world_size, rank
        self.epoch_batches = steps_per_epoch * accumulation
        self.steps = steps_per_epoch
        self.qa_steps = steps_per_epoch * config.qa_weight // (config.qa_weight + config.va_weight)
        self._epoch = None
        self.loader_kwargs = loader_kwargs
        self.micro_batch = 0
        self._iters: dict[str, Any] = {}

    def _schedule(self, epoch: int) -> None:
        if self._epoch == epoch:
            return
        self._qa = np.arange(self.steps) < self.qa_steps
        np.random.RandomState((self.config.seed + 104_729 * epoch) % (2**31)).shuffle(self._qa)
        self._epoch = epoch

    def route(self, micro_batch: int) -> str:
        epoch, i = divmod(micro_batch, self.epoch_batches)
        self._schedule(epoch)
        return 'qa' if self._qa[i // self.accumulation] else 'va'

    def cursor(self, name: str, micro_batch: int) -> int:
        """Number of ``name`` micro-batches before global micro-batch ``micro_batch``."""
        epoch, i = divmod(micro_batch, self.epoch_batches)
        self._schedule(epoch)
        step, within = divmod(i, self.accumulation)
        qa_steps = epoch * self.qa_steps + int(self._qa[:step].sum())
        qa_cursor = qa_steps * self.accumulation + (within if self._qa[step] else 0)
        return qa_cursor if name == 'qa' else micro_batch - qa_cursor

    def seek(self, micro_batch: int) -> None:
        if micro_batch != self.micro_batch:
            self.micro_batch, self._iters = int(micro_batch), {}

    def _next(self, name: str) -> dict:
        if name not in self._iters:
            start = self.cursor(name, self.micro_batch)
            batches = stream_batches(start, self.config.batch_size, self.world_size, self.rank)
            loader = DataLoader(self.datasets[name], batch_sampler=batches, collate_fn=collate, **self.loader_kwargs)
            self._iters[name] = iter(loader)
        return next(self._iters[name])

    def __len__(self) -> int:
        return self.epoch_batches

    def __iter__(self):
        if self.trainer is not None:
            self.seek(self.trainer.global_step * self.accumulation)
        # Mid-epoch resume yields only the rest of the epoch.
        end = (self.micro_batch // self.epoch_batches + 1) * self.epoch_batches
        while self.micro_batch < end:
            name = self.route(self.micro_batch)
            batch = self._next(name)
            batch["task"] = name
            self.micro_batch += 1
            yield batch

    # Lightning's stateful-loader interface; the position is restored from trainer.global_step.
    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> None:
        pass


class CotrainDataModule(L.LightningDataModule):
    def __init__(self, config: DataConfig, model_dir: str, accumulation: int = 1):
        super().__init__()
        if config.qa_weight < 0 or config.va_weight < 0 or config.qa_weight + config.va_weight < 1:
            raise ValueError("qa_weight / va_weight must be nonnegative with a positive sum")
        self.config, self.model_dir, self.accumulation = config, model_dir, int(accumulation)
        self.train_sets: dict[str, CotrainDataset] = {}
        if min(config.batch_size, config.epoch_windows, self.accumulation) <= 0 or config.num_workers < 0:
            raise ValueError('Training sizes must be positive and num_workers nonnegative')

    def setup(self, stage: str | None = None) -> None:
        if stage in ("fit", None) and not self.train_sets:
            episodes = load_episodes(self.config.train_dir)
            self.train_sets = {
                task: CotrainDataset(task, episodes, self.model_dir, **self.config.dataset_kwargs())
                for task in KINDS
            }

    def _world(self) -> tuple[int, int]:
        trainer = self.trainer
        if trainer is not None:
            return int(trainer.world_size), int(trainer.global_rank)
        return 1, 0

    def _loader_kwargs(self) -> dict:
        workers = self.config.num_workers
        return {"num_workers": workers, "pin_memory": torch.cuda.is_available()}

    def steps_per_epoch(self, world_size: int) -> int:
        c = self.config
        block = c.qa_weight + c.va_weight
        windows_per_block = c.batch_size * world_size * self.accumulation * block
        return -(-c.epoch_windows // windows_per_block) * block

    def train_dataloader(self) -> RoutedLoader:
        world_size, rank = self._world()
        trainer = self.trainer
        if trainer is not None and int(trainer.accumulate_grad_batches) != self.accumulation:
            raise ValueError("accumulation must equal trainer.accumulate_grad_batches")
        return RoutedLoader(
            self.train_sets, self.config, accumulation=self.accumulation, world_size=world_size, rank=rank,
            steps_per_epoch=self.steps_per_epoch(world_size), loader_kwargs=self._loader_kwargs(), trainer=trainer,
        )
