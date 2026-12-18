"""Final CanDiffSR model: Dual-Space CLR Canonicalization + SymmetricCoVA + One-Step Restoration."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict

from candiffsr.config import CanDiffSRConfig, resolve_path
from candiffsr.models import (
    AutoencoderKL,
    FrozenDINOv3ConvNeXt,
    ResidualMLPConditionProjector,
    SpatialConditionPyramid,
    SymmetricCoVA,
    UNet2DConditionModel,
    VAE_ENCODER_LORA_ADAPTER,
    add_vae_encoder_lora,
)


UNET_LORA_ADAPTER = "default_restoration"
UNET_LORA_PATTERNS = (
    "to_k",
    "to_q",
    "to_v",
    "to_out.0",
    "conv",
    "conv1",
    "conv2",
    "conv_in",
    "conv_shortcut",
    "conv_out",
    "proj_out",
    "proj_in",
    "ff.net.2",
    "ff.net.0.proj",
)


def collect_unet_lora_targets(unet: nn.Module) -> list[str]:
    targets = []
    for name, _ in unet.named_parameters():
        if "bias" in name or "norm" in name:
            continue
        if any(pattern in name for pattern in UNET_LORA_PATTERNS):
            targets.append(name.replace(".weight", ""))
    targets = list(dict.fromkeys(targets))
    if not targets:
        raise RuntimeError("No UNet modules matched the restoration LoRA targets.")
    return targets


class CanDiffSR(nn.Module):
    """Canonical Observation-Anchored One-Step Diffusion SR (final SymmetricCoVA release)."""

    def __init__(
        self,
        cfg: CanDiffSRConfig,
        *,
        checkpoint: dict[str, Any] | None = None,
        device: str | torch.device = "cuda",
        inference: bool = False,
    ):
        super().__init__()
        self.cfg = cfg
        self.device_target = torch.device(device)

        sd_path = resolve_path(cfg.pretrained_model_path)
        dinov3_repo = resolve_path(cfg.dinov3_repo)
        dinov3_weights = resolve_path(cfg.dinov3_convnext_weights)

        # 1. Restoration UNet + single rank-8 LoRA
        self.unet = UNet2DConditionModel.from_pretrained(sd_path, subfolder="unet")
        self.unet.requires_grad_(False)
        self.unet_lora_targets = (
            list(checkpoint["unet_lora_targets"])
            if checkpoint is not None and checkpoint.get("unet_lora_targets")
            else collect_unet_lora_targets(self.unet)
        )
        self.unet.add_adapter(
            LoraConfig(
                r=int(cfg.lora_rank_unet),
                init_lora_weights="gaussian",
                target_modules=self.unet_lora_targets,
            ),
            adapter_name=UNET_LORA_ADAPTER,
        )

        # 2. Frozen VAE + encoder-only rank-8 LoRA for latent canonicalization
        self.vae = AutoencoderKL.from_pretrained(sd_path, subfolder="vae")
        self.vae.requires_grad_(False)
        self.vae.eval()
        vae_state = None if checkpoint is None else checkpoint["weights"]["vae_encoder"]
        self.vae.encoder = add_vae_encoder_lora(
            self.vae.encoder,
            rank=int(cfg.lora_rank_vae),
            state_dict=vae_state,
        )

        # 3. Frozen DINOv3 ConvNeXt-Large visual observer (stages 1..3 -> stage 3 patches)
        self.dino = FrozenDINOv3ConvNeXt(repo_path=dinov3_repo, weights_path=dinov3_weights)

        # 4. Latent-guided visual canonicalizer (SymmetricCoVA)
        self.cova = SymmetricCoVA(
            token_dim=768,
            latent_channels=4,
            hidden_dim=int(cfg.cova_hidden_dim),
        )

        # 5. Dual-route conditioning consumers (Token Route + Spatial Route)
        cross_dim = self.unet.config.cross_attention_dim
        if isinstance(cross_dim, (tuple, list)):
            cross_dim = cross_dim[0]
        self.projector = ResidualMLPConditionProjector(
            input_dim=768,
            output_dim=int(cross_dim),
            hidden_dim=int(cfg.projector_hidden_dim),
            max_residual_scale=float(cfg.projector_max_residual_scale),
        )
        self.spatial_conditioner = SpatialConditionPyramid(
            token_dim=768,
            hidden_dim=int(cfg.cova_hidden_dim),
            output_channels=tuple(int(c) for c in self.unet.config.block_out_channels),
        )

        self.register_buffer("timesteps", torch.tensor([int(cfg.timestep)], dtype=torch.long))

        if checkpoint is not None:
            self.load_weights(checkpoint["weights"])

        self.weight_dtype = (
            torch.float16
            if inference and self.device_target.type == "cuda" and cfg.mixed_precision == "fp16"
            else torch.float32
        )
        self.to(self.device_target)
        if self.weight_dtype != torch.float32:
            self.unet.to(dtype=self.weight_dtype)
            self.vae.to(dtype=self.weight_dtype)
        if inference:
            self.set_eval()
        else:
            self.set_train()

    def load_weights(self, weights: dict[str, dict[str, torch.Tensor]]):
        # Strictly verify UNet LoRA keys
        unet_lora_keys = {k for k in self.unet.state_dict().keys() if "lora_" in k}
        provided_unet = weights["unet"]
        missing = sorted(unet_lora_keys - set(provided_unet.keys()))
        unexpected = sorted(set(provided_unet.keys()) - unet_lora_keys)
        if missing or unexpected:
            raise KeyError(f"UNet LoRA mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
        self.unet.load_state_dict(provided_unet, strict=False)

        self.projector.load_state_dict(weights["projector"], strict=True)
        self.cova.load_state_dict(weights["cova"], strict=True)
        self.spatial_conditioner.load_state_dict(weights["spatial"], strict=True)

    def export_weights(self) -> dict[str, dict[str, torch.Tensor]]:
        unet_lora = {
            name: tensor.detach().cpu()
            for name, tensor in self.unet.state_dict().items()
            if "lora_" in name
        }
        vae_lora = {
            name: tensor.detach().cpu()
            for name, tensor in get_peft_model_state_dict(
                self.vae.encoder,
                adapter_name=VAE_ENCODER_LORA_ADAPTER,
            ).items()
        }
        return {
            "unet": unet_lora,
            "vae_encoder": vae_lora,
            "projector": {k: v.detach().cpu() for k, v in self.projector.state_dict().items()},
            "cova": {k: v.detach().cpu() for k, v in self.cova.state_dict().items()},
            "spatial": {k: v.detach().cpu() for k, v in self.spatial_conditioner.state_dict().items()},
        }

    def set_eval(self):
        self.eval()
        self.requires_grad_(False)

    def set_train(self):
        self.requires_grad_(False)
        self.vae.eval()
        self.dino.eval()

        self.unet.train()
        for name, param in self.unet.named_parameters():
            if "lora_" in name:
                param.requires_grad = True

        self.vae.encoder.train()
        for name, param in self.vae.encoder.named_parameters():
            if "lora_" in name:
                param.requires_grad = True

        for module in (self.cova, self.projector, self.spatial_conditioner):
            module.train()
            module.requires_grad_(True)

    def parameter_groups(self) -> list[dict[str, Any]]:
        unet_params = [p for n, p in self.unet.named_parameters() if "lora_" in n and p.requires_grad]
        vae_params = [p for n, p in self.vae.encoder.named_parameters() if "lora_" in n and p.requires_grad]
        cova_params = [p for p in self.cova.parameters() if p.requires_grad]
        cond_params = [
            p for p in list(self.projector.parameters()) + list(self.spatial_conditioner.parameters())
            if p.requires_grad
        ]
        return [
            {"params": unet_params, "lr": float(self.cfg.learning_rate)},
            {"params": cond_params, "lr": float(self.cfg.learning_rate)},
            {"params": cova_params, "lr": float(self.cfg.learning_rate)},
            {"params": vae_params, "lr": float(self.cfg.vae_lora_lr)},
        ]

    @torch.no_grad()
    def encode_clr_latent_mean(self, clr_image: torch.Tensor) -> torch.Tensor:
        with self.vae.encoder.disable_adapter():
            posterior = self.vae.encode(clr_image).latent_dist
        return posterior.mean * self.vae.config.scaling_factor

    def forward(
        self,
        lq: torch.Tensor,
        clr: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Run one-step CanDiffSR restoration with responsibility-separated stop-gradient barriers.

        Args:
            lq: Pre-upsampled degraded observation in [-1, 1], shape [B, 3, 512, 512].
            clr: Optional training-only Clean-LR Reference in [-1, 1], shape [B, 3, 512, 512].
        """
        scale = self.vae.config.scaling_factor
        unet_dtype = self.unet.dtype
        lq_vae = lq.to(dtype=self.vae.dtype)

        # 1. Latent canonicalization (posterior mean for supervision & COVA; sample for UNet)
        posterior = self.vae.encode(lq_vae).latent_dist
        mu_can = posterior.mean * scale
        z_can = posterior.sample() * scale

        # 2. Frozen DINOv3 visual observation & latent-guided visual canonicalization (COVA)
        g_lq, p_lq = self.dino.extract_condition_tokens(lq_vae, image_size=int(self.cfg.dino_image_size))
        p_can = self.cova(p_lq, mu_can.detach())

        # 3. Stop-gradient barriers isolating canonicalization from restoration losses
        context_tokens = torch.cat([g_lq, p_can], dim=1).detach()
        token_context = self.projector(context_tokens)
        spatial_residuals = self.spatial_conditioner(p_can.detach(), z_can.shape[-2:])

        # 4. One-step latent residual restoration
        z_input = z_can.detach().to(dtype=unet_dtype)
        unet_context = token_context.to(dtype=unet_dtype)
        unet_spatial = [res.to(dtype=unet_dtype) for res in spatial_residuals]
        residual = self.unet(
            z_input,
            self.timesteps.to(device=z_input.device),
            encoder_hidden_states=unet_context,
            down_intrablock_additional_residuals=unet_spatial,
        ).sample
        z_restored = z_input - residual
        sr = self.vae.decode(z_restored.to(dtype=self.vae.dtype) / scale).sample.clamp(-1.0, 1.0)

        outputs: dict[str, torch.Tensor | None] = {
            "sr": sr,
            "mu_can": mu_can,
            "p_can": p_can,
            "mu_clr": None,
            "p_clr": None,
        }
        if clr is not None:
            clr = clr.to(device=lq.device, dtype=lq.dtype)
            outputs["mu_clr"] = self.encode_clr_latent_mean(clr.to(dtype=self.vae.dtype))
            _, p_clr = self.dino.extract_condition_tokens(clr, image_size=int(self.cfg.dino_image_size))
            outputs["p_clr"] = p_clr.detach()
        return outputs

    @torch.inference_mode()
    def restore(self, lq: torch.Tensor) -> torch.Tensor:
        """Inference-only single-step restoration from pre-upsampled LQ in [-1, 1]."""
        return self.forward(lq, clr=None)["sr"]
