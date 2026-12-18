"""Transactional AMP backward replay and safe RNG state persistence."""

from __future__ import annotations

import random
from typing import Any, Callable

import numpy as np
import torch


def capture_rng_state(scaler=None) -> dict[str, Any]:
    np_state = np.random.get_state()
    safe_numpy = (
        str(np_state[0]),
        np_state[1].tolist(),
        int(np_state[2]),
        int(np_state[3]),
        float(np_state[4]),
    )
    return {
        "python": random.getstate(),
        "numpy": safe_numpy,
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "amp_scaler": scaler.state_dict() if scaler is not None else None,
    }


def restore_rng_state(state: dict[str, Any], scaler=None):
    random.setstate(state["python"])
    ns = state["numpy"]
    np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), int(ns[2]), int(ns[3]), float(ns[4])))
    torch.set_rng_state(state["torch_cpu"])
    if state.get("torch_cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    if scaler is not None and state.get("amp_scaler") is not None:
        scaler.load_state_dict(state["amp_scaler"])


def snapshot_buffers(modules: dict[str, torch.nn.Module]) -> dict[str, dict[str, torch.Tensor]]:
    return {
        group: {name: buf.detach().clone() for name, buf in mod.named_buffers()}
        for group, mod in modules.items()
    }


@torch.no_grad()
def restore_buffers(modules: dict[str, torch.nn.Module], snapshot: dict[str, dict[str, torch.Tensor]]):
    for group, mod in modules.items():
        current = dict(mod.named_buffers())
        for name, buf in snapshot[group].items():
            current[name].copy_(buf)


def linear_warmup_weight(step: int, target: float, start_step: int, warmup_steps: int) -> float:
    if step < start_step or target <= 0:
        return 0.0
    if warmup_steps <= 0:
        return float(target)
    return float(target) * min(max(step - start_step, 0) / float(warmup_steps), 1.0)


def update_transaction(
    *,
    closure: Callable[[], dict[str, float]],
    groups: dict[str, tuple[torch.optim.Optimizer, list[torch.nn.Parameter], float]],
    scaler,
    mutable_modules: dict[str, torch.nn.Module],
    max_backoffs: int = 6,
) -> dict[str, float]:
    """Check all active optimizer gradients before committing any step; replay on FP16 overflow."""
    rng = capture_rng_state(scaler=None)
    buffers = snapshot_buffers(mutable_modules)
    attempts = 0

    while True:
        for opt, _, _ in groups.values():
            opt.zero_grad(set_to_none=True)
        if attempts > 0:
            restore_rng_state(rng, scaler=None)
            restore_buffers(mutable_modules, buffers)

        logs = closure()
        overflow = False
        for name, (opt, params, max_norm) in groups.items():
            if scaler is not None:
                scaler.unscale_(opt)
            active = [p for p in params if p.grad is not None]
            if not active:
                raise RuntimeError(f"No gradients produced for optimizer group {name!r}.")
            try:
                norm = torch.nn.utils.clip_grad_norm_(active, max_norm, error_if_nonfinite=True)
                logs[f"{name}_grad_norm"] = float(norm)
            except RuntimeError as err:
                if "non-finite" not in str(err):
                    raise
                overflow = True

        if overflow:
            old_scale = None if scaler is None else float(scaler.get_scale())
            for opt, _, _ in groups.values():
                opt.zero_grad(set_to_none=True)
            if scaler is None or attempts >= max_backoffs or old_scale * 0.5 < 1.0:
                restore_buffers(mutable_modules, buffers)
                raise FloatingPointError(f"AMP backward replay exhausted after {attempts + 1} attempts.")
            scaler.update(new_scale=old_scale * 0.5)
            attempts += 1
            continue

        for opt, _, _ in groups.values():
            if scaler is None:
                opt.step()
            else:
                scaler.step(opt)
            opt.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.update()
        logs["amp_replays"] = float(attempts)
        return logs
