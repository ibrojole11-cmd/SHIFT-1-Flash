from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any
import re

import torch


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    model_config: dict,
    step: int,
    tokens_seen: int,
    best_val_loss: float | None,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "shift1-checkpoint-v1",
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "model_config": model_config,
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "best_val_loss": best_val_loss,
        "torch_rng_state": torch.random.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    fd, temporary_name = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        torch.save(payload, temporary_name)
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    destination.with_suffix(destination.suffix + ".json").write_text(
        json.dumps({k: v for k, v in payload.items() if k not in {"model", "optimizer", "scheduler", "torch_rng_state", "cuda_rng_state_all"}}, indent=2) + "\n",
        encoding="utf-8",
    )


def load_checkpoint(path: str | Path, model: torch.nn.Module, optimizer=None, scheduler=None, map_location="cpu") -> dict:
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    if checkpoint.get("format") != "shift1-checkpoint-v1":
        raise ValueError("unsupported SHIFT-1 checkpoint format")
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and checkpoint.get("scheduler") is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    rng_state = checkpoint.get("torch_rng_state")
    if isinstance(rng_state, torch.Tensor):
        torch.random.set_rng_state(rng_state.cpu())
    cuda_states = checkpoint.get("cuda_rng_state_all")
    if cuda_states is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([state.cpu() for state in cuda_states])
    return {key: value for key, value in checkpoint.items()
            if key not in {"model", "optimizer", "scheduler", "torch_rng_state", "cuda_rng_state_all"}}


def prune_step_checkpoints(directory: str | Path, keep: int = 1) -> None:
    folder = Path(directory)
    checkpoints = sorted(
        folder.glob("checkpoint-step-*.pt"),
        key=lambda path: int(re.search(r"step-(\d+)\.pt$", path.name).group(1)),
    )
    for obsolete in checkpoints[:-keep] if keep else checkpoints:
        obsolete.unlink(missing_ok=True)
        obsolete.with_suffix(obsolete.suffix + ".json").unlink(missing_ok=True)
