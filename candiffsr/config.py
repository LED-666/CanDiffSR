"""Clean configuration loader for the final CanDiffSR model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, overload

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class CanDiffSRConfig:
    # Pretrained base assets (relative to repository root by default)
    pretrained_model_path: str = "preset/models/stable-diffusion-2-1-base"
    dinov3_repo: str = "dinov3"
    dinov3_convnext_weights: str = "preset/models/dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth"
    cache_dir: str = "preset/models/cache"

    # Dataset and online degradation
    train_hr_dir: str | None = None
    dataset_txt_paths: str = "preset/dataset/train_HR.txt"
    deg_file_path: str = "configs/degradation.yaml"
    resolution: int = 512
    scale: int = 4
    dino_image_size: int = 256

    # Final SymmetricCoVA model hyperparameters
    lora_rank_unet: int = 8
    lora_rank_vae: int = 8
    cova_hidden_dim: int = 128
    projector_hidden_dim: int = 256
    projector_max_residual_scale: float = 0.25
    timestep: int = 1

    # Training schedule and optimization
    output_dir: str = "experiments/train"
    max_train_steps: int = 100000
    seed: int = 123
    deterministic_degradation_seed: int = 20260818
    train_batch_size: int = 2
    gradient_accumulation_steps: int = 2
    mixed_precision: str = "fp16"
    gradient_checkpointing: bool = True
    allow_tf32: bool = True
    dataloader_num_workers: int = 8
    dataloader_prefetch_factor: int = 2
    dataloader_persistent_workers: bool = True
    dataloader_pin_memory: bool = True
    dataloader_non_blocking: bool = True
    save_every: int = 5000
    log_every: int = 100
    max_grad_norm: float = 1.0

    # Learning rates
    learning_rate: float = 5e-5
    vae_lora_lr: float = 1e-5
    dinogan_learning_rate: float = 1e-5
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_weight_decay: float = 0.01
    adam_epsilon: float = 1e-8

    # Loss weights and warmups
    lambda_l2: float = 1.0
    lambda_lpips: float = 2.0
    lambda_vae_canonical: float = 1.0
    lambda_cvc: float = 0.1
    lambda_dinogan: float = 0.05
    lpips_start_step: int = 0
    lpips_warmup_steps: int = 5000
    dinogan_start_step: int = 10000
    dinogan_warmup_steps: int = 5000
    dinogan_real_label: float = 0.8

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@overload
def resolve_path(path_str: str | Path, root: Path = REPO_ROOT) -> str: ...


@overload
def resolve_path(path_str: None, root: Path = REPO_ROOT) -> None: ...


def resolve_path(path_str: str | Path | None, root: Path = REPO_ROOT) -> str | None:
    """Resolve a relative path from CWD when it exists, then from the repository."""
    if path_str is None:
        return None
    path = Path(path_str).expanduser()
    if path.is_absolute():
        return str(path)
    if path.exists():
        return str(path.resolve())
    return str((root / path).resolve())


def load_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> CanDiffSRConfig:
    data: dict[str, Any] = {}
    if config_path is not None:
        with Path(resolve_path(config_path)).open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected YAML mapping in {config_path}")
        data.update(loaded)
    if overrides:
        for key, value in overrides.items():
            if value is not None:
                data[key] = value
    valid_fields = set(CanDiffSRConfig.__dataclass_fields__.keys())
    unknown = sorted(set(data.keys()) - valid_fields)
    if unknown:
        raise ValueError(f"Unknown configuration keys: {unknown}")
    return CanDiffSRConfig(**data)
