"""Create a training output directory shared by all distributed ranks."""

from __future__ import annotations

import os
import secrets
import time
from pathlib import Path

import torch
import torch.distributed as dist

RUN_DIR_ENV = "COMPASS_RUN_DIR"


def _new_name(kind: str) -> str:
    return f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"


def create_run_dir(kind: str, root: Path) -> Path:
    """A fresh ``<root>/<kind>-<time>-<suffix>/`` shared by all ranks.

    torchrun: rank 0 picks the name and broadcasts it over an early process group (Lightning
    reuses that group). Lightning-spawned workers inherit it through the environment.
    """
    inherited = os.environ.get(RUN_DIR_ENV)
    if inherited:
        return Path(inherited)

    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        if not dist.is_initialized():
            if torch.cuda.is_available():
                dist.init_process_group("nccl", device_id=torch.device('cuda', torch.cuda.current_device()))
            else:
                dist.init_process_group("gloo")
        name = [None]
        if dist.get_rank() == 0:
            name[0] = _new_name(kind)
            (root / name[0]).mkdir(parents=True, exist_ok=False)
        dist.broadcast_object_list(name, src=0)
        run_dir = root / name[0]
        # Nodes without a shared filesystem create the same directory locally.
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = root / _new_name(kind)
        run_dir.mkdir(parents=True, exist_ok=False)

    os.environ[RUN_DIR_ENV] = str(run_dir)
    return run_dir
