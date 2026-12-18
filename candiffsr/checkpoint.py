"""Save, load, and inspect CanDiffSR training and inference checkpoints."""

from __future__ import annotations

import hashlib
import os
from tempfile import NamedTemporaryFile
from pathlib import Path
from typing import Any

import torch

from candiffsr.config import CanDiffSRConfig


FORMAT_VERSION = 1
DEFAULT_CHECKPOINT = "preset/models/candiffsr.pt"


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_model_config(cfg: CanDiffSRConfig) -> dict[str, Any]:
    return {
        "name": "CanDiffSR",
        "token_dim": 768,
        "visual_grid": int(cfg.dino_image_size) // 16,
        "hidden_dim": int(cfg.cova_hidden_dim),
        "dino_image_size": int(cfg.dino_image_size),
        "lora_rank_unet": int(cfg.lora_rank_unet),
        "lora_rank_vae": int(cfg.lora_rank_vae),
        "latent_mode": "scaled_posterior_sample",
        "canonical_mode": "scaled_posterior_mean",
        "token_condition": "canonical",
        "spatial_condition": "canonical",
        "film": "gamma*visual+beta",
        "correction": "unbounded_linear",
        "context_tokens": 1 + (int(cfg.dino_image_size) // 16) ** 2,
        "input_size": int(cfg.resolution),
        "scale": int(cfg.scale),
    }


def atomic_torch_save(payload: dict[str, Any], path: str | Path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, target)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def save_inference_checkpoint(
    model,
    path: str | Path,
    *,
    step: int,
    seed: int,
    metadata: dict[str, Any] | None = None,
):
    payload = {
        "format_version": FORMAT_VERSION,
        "model_config": build_model_config(model.cfg),
        "step": int(step),
        "seed": int(seed),
        "unet_lora_targets": list(model.unet_lora_targets),
        "weights": model.export_weights(),
        "metadata": metadata or {},
    }
    atomic_torch_save(payload, path)


def save_training_checkpoint(
    model,
    discriminator,
    optimizer_g,
    optimizer_d,
    rng_state: dict[str, Any],
    path: str | Path,
    *,
    step: int,
    discriminator_steps: int,
    next_sampler_position: int,
):
    payload = {
        "format_version": FORMAT_VERSION,
        "model_config": build_model_config(model.cfg),
        "step": int(step),
        "discriminator_steps": int(discriminator_steps),
        "next_sampler_position": int(next_sampler_position),
        "seed": int(model.cfg.seed),
        "train_config": model.cfg.to_dict(),
        "unet_lora_targets": list(model.unet_lora_targets),
        "weights": model.export_weights(),
        "discriminator": {k: v.detach().cpu() for k, v in discriminator.trainable_state_dict().items()},
        "optimizer_g": optimizer_g.state_dict(),
        "optimizer_d": optimizer_d.state_dict(),
        "rng_state": rng_state,
    }
    atomic_torch_save(payload, path)


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load a CanDiffSR training or inference checkpoint on CPU."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        isinstance(state, dict)
        and isinstance(state.get("model_config"), dict)
        and state["model_config"].get("name") == "CanDiffSR"
        and isinstance(state.get("weights"), dict)
        and isinstance(state.get("unet_lora_targets"), list)
        and "step" in state
    ):
        return state
    raise ValueError(f"Unrecognized CanDiffSR checkpoint format: {path}")


def checkpoint_info(path: str | Path) -> dict[str, Any]:
    """Inspect adapted weights without constructing the foundation models."""
    path = Path(path)
    state = load_checkpoint(path)
    groups = {
        name: {"tensors": len(group), "params": sum(t.numel() for t in group.values())}
        for name, group in state["weights"].items()
    }
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": file_sha256(path),
        "step": int(state["step"]),
        "has_optimizer_state": "optimizer_g" in state,
        "total_adapted_params": sum(group["params"] for group in groups.values()),
        "weight_groups": groups,
        "model_config": state["model_config"],
        "metadata": state.get("metadata", {}),
    }
