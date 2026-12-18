"""Core architectural modules for CanDiffSR."""

from .autoencoder_kl import AutoencoderKL
from .conditioning import (
    ResidualMLPConditionProjector,
    SpatialConditionPyramid,
    canonical_visual_consistency_loss,
)
from .cova import LocalResidualBlock, SymmetricCoVA
from .dino import FrozenDINOv3ConvNeXt
from .unet_2d_condition import UNet2DConditionModel
from .vae_adapter import (
    VAE_ENCODER_LORA_ADAPTER,
    VAE_ENCODER_LORA_TARGET_MODULES,
    add_vae_encoder_lora,
)

__all__ = [
    "AutoencoderKL",
    "FrozenDINOv3ConvNeXt",
    "LocalResidualBlock",
    "ResidualMLPConditionProjector",
    "SpatialConditionPyramid",
    "SymmetricCoVA",
    "UNet2DConditionModel",
    "VAE_ENCODER_LORA_ADAPTER",
    "VAE_ENCODER_LORA_TARGET_MODULES",
    "add_vae_encoder_lora",
    "canonical_visual_consistency_loss",
]
