"""Encoder-only LoRA helper for CanDiffSR's VAE latent canonicalization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel
from peft.utils import set_peft_model_state_dict


VAE_ENCODER_LORA_ADAPTER = "vae_encoder_lora"
VAE_ENCODER_LORA_TARGET_MODULES = (
    "conv1",
    "conv2",
    "conv_in",
    "conv_shortcut",
    "conv",
    "conv_out",
    "to_k",
    "to_q",
    "to_v",
    "to_out.0",
)


def add_vae_encoder_lora(
    encoder: nn.Module,
    rank: int = 8,
    state_dict: Mapping[str, torch.Tensor] | None = None,
    target_modules: Sequence[str] | None = None,
) -> PeftModel:
    """Attach a rank-r LoRA adapter exclusively to the frozen VAE encoder."""
    targets = list(target_modules or VAE_ENCODER_LORA_TARGET_MODULES)
    config = LoraConfig(
        r=int(rank),
        lora_alpha=int(rank),
        lora_dropout=0.0,
        target_modules=targets,
        init_lora_weights="gaussian",
    )
    adapted = PeftModel(encoder, config, adapter_name=VAE_ENCODER_LORA_ADAPTER)
    if state_dict is not None:
        result = set_peft_model_state_dict(
            adapted,
            state_dict,
            adapter_name=VAE_ENCODER_LORA_ADAPTER,
        )
        unexpected = getattr(result, "unexpected_keys", None)
        if unexpected:
            raise KeyError(f"Unexpected VAE encoder LoRA keys: {unexpected}")
    return adapted
