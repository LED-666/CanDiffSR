#!/usr/bin/env python3
"""Single-GPU training entry point for CanDiffSR (final SymmetricCoVA model)."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from candiffsr.config import load_config, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CanDiffSR (SymmetricCoVA, one-step diffusion RSISR).")
    parser.add_argument("--config", type=str, default="configs/train.yaml", help="Path to YAML training config.")
    parser.add_argument("--train_hr_dir", type=str, default=None, help="Root directory for relative HR paths.")
    parser.add_argument("--dataset_txt_paths", type=str, default=None, help="Path to training HR list file.")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory for checkpoints and logs.")
    parser.add_argument("--max_train_steps", type=int, default=None, help="Total generator updates (default: 100000).")
    parser.add_argument("--resume", type=str, default=None, help="Path to full training checkpoint (last.pt) to resume.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    return parser.parse_args()


def main():
    cli = parse_args()
    import lpips
    import torch
    import torch.nn.functional as F
    import yaml
    from accelerate import Accelerator
    from accelerate.utils import set_seed

    from candiffsr.checkpoint import load_checkpoint, save_inference_checkpoint, save_training_checkpoint
    from candiffsr.data import DeterministicReplacementSampler, OnlineSRDataset, build_train_dataloader_kwargs
    from candiffsr.losses import CLRRelativeDINODiscriminator
    from candiffsr.model import CanDiffSR
    from candiffsr.models import canonical_visual_consistency_loss
    from candiffsr.utils.amp import (
        capture_rng_state,
        linear_warmup_weight,
        restore_rng_state,
        update_transaction,
    )

    cfg = load_config(
        cli.config,
        overrides={
            "train_hr_dir": cli.train_hr_dir,
            "dataset_txt_paths": cli.dataset_txt_paths,
            "output_dir": cli.output_dir,
            "max_train_steps": cli.max_train_steps,
            "seed": cli.seed,
        },
    )

    cache_dir = resolve_path(cfg.cache_dir)
    if cache_dir:
        os.environ.setdefault("TORCH_HOME", str(Path(cache_dir) / "torch"))

    output_dir = Path(resolve_path(cfg.output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg.to_dict(), handle, sort_keys=False)

    resume_state = load_checkpoint(resolve_path(cli.resume)) if cli.resume else None
    if resume_state is not None and "optimizer_g" not in resume_state:
        raise ValueError("Resume checkpoint is inference-only; full training state is required to resume.")

    accelerator = Accelerator(gradient_accumulation_steps=1, mixed_precision=cfg.mixed_precision)
    if accelerator.num_processes != 1:
        raise RuntimeError("CanDiffSR training script supports single-GPU execution.")

    set_seed(cfg.seed)
    if cfg.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    model = CanDiffSR(cfg, checkpoint=resume_state, device=accelerator.device, inference=False)
    if cfg.gradient_checkpointing:
        model.unet.enable_gradient_checkpointing()
        model.vae.enable_gradient_checkpointing()

    perceptual = lpips.LPIPS(net="vgg").to(accelerator.device)
    perceptual.requires_grad_(False)
    perceptual.eval()

    discriminator = CLRRelativeDINODiscriminator(
        dinov3_repo=resolve_path(cfg.dinov3_repo),
        weights_path=resolve_path(cfg.dinov3_convnext_weights),
        resolution=cfg.resolution,
        real_label=cfg.dinogan_real_label,
    ).to(accelerator.device)

    param_groups = model.parameter_groups()
    g_params = [p for group in param_groups for p in group["params"]]
    optimizer_g = torch.optim.AdamW(
        param_groups,
        betas=(cfg.adam_beta1, cfg.adam_beta2),
        weight_decay=cfg.adam_weight_decay,
        eps=cfg.adam_epsilon,
    )

    d_params = discriminator.trainable_parameters()
    optimizer_d = torch.optim.AdamW(
        d_params,
        lr=float(cfg.dinogan_learning_rate),
        betas=(cfg.adam_beta1, cfg.adam_beta2),
        weight_decay=cfg.adam_weight_decay,
        eps=cfg.adam_epsilon,
    )

    step = 0
    d_steps = 0
    if resume_state is not None:
        step = int(resume_state["step"])
        d_steps = int(resume_state.get("discriminator_steps", 0))
        discriminator.load_trainable_state_dict(resume_state["discriminator"])
        optimizer_g.load_state_dict(resume_state["optimizer_g"])
        optimizer_d.load_state_dict(resume_state["optimizer_d"])

    dataset = OnlineSRDataset(
        list_path=resolve_path(cfg.dataset_txt_paths),
        deg_file_path=resolve_path(cfg.deg_file_path),
        train_hr_dir=resolve_path(cfg.train_hr_dir) if cfg.train_hr_dir else None,
        resolution=cfg.resolution,
        scale=cfg.scale,
        deterministic_degradation_seed=cfg.deterministic_degradation_seed,
    )
    samples_per_update = int(cfg.train_batch_size) * int(cfg.gradient_accumulation_steps)
    sampler = DeterministicReplacementSampler(
        dataset_size=len(dataset),
        start_position=step * samples_per_update,
        num_samples=max(cfg.max_train_steps - step, 0) * samples_per_update,
        seed=cfg.seed,
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=cfg.train_batch_size,
        sampler=sampler,
        generator=torch.Generator().manual_seed(cfg.seed + 8123),
        **build_train_dataloader_kwargs(cfg),
    )

    model, discriminator, perceptual = accelerator.prepare(model, discriminator, perceptual)
    raw_model = accelerator.unwrap_model(model)
    raw_disc = accelerator.unwrap_model(discriminator)

    if resume_state is not None and resume_state.get("rng_state") is not None:
        restore_rng_state(resume_state["rng_state"], scaler=accelerator.scaler)
        print(f"Resumed training from step {step} (D steps: {d_steps}).", flush=True)
    del resume_state

    log_file = output_dir / "train.log"
    start_time = time.monotonic()
    start_step = step
    iterator = iter(loader)

    def save_state(is_milestone: bool = False):
        rng_state = capture_rng_state(scaler=accelerator.scaler)
        save_training_checkpoint(
            raw_model,
            raw_disc,
            optimizer_g,
            optimizer_d,
            rng_state,
            output_dir / "last.pt",
            step=step,
            discriminator_steps=d_steps,
            next_sampler_position=step * samples_per_update,
        )
        if is_milestone:
            save_inference_checkpoint(
                raw_model,
                output_dir / f"candiffsr_step_{step}.pt",
                step=step,
                seed=cfg.seed,
                metadata={
                    "base_model": "Stable Diffusion 2.1 base",
                    "visual_backbone": "DINOv3 ConvNeXt-L",
                    "training_updates": step,
                    "effective_batch": samples_per_update,
                    "precision": cfg.mixed_precision,
                },
            )

    while step < cfg.max_train_steps:
        micro_batches = []
        for _ in range(cfg.gradient_accumulation_steps):
            batch = next(iterator)
            micro_batches.append(
                {k: v.to(accelerator.device, non_blocking=cfg.dataloader_non_blocking) for k, v in batch.items()}
            )

        lpips_w = linear_warmup_weight(step, cfg.lambda_lpips, cfg.lpips_start_step, cfg.lpips_warmup_steps)
        gan_active = cfg.lambda_dinogan > 0 and step >= cfg.dinogan_start_step
        gan_w = linear_warmup_weight(step, cfg.lambda_dinogan, cfg.dinogan_start_step, cfg.dinogan_warmup_steps)

        def closure() -> dict[str, float]:
            acc_logs: dict[str, float] = {}
            for batch in micro_batches:
                lq, hr, clr = batch["lq"], batch["hr"], batch["clr"]
                out = model(lq, clr=clr)
                sr = out["sr"]

                loss_l2 = F.mse_loss(sr.float(), hr.float()) * cfg.lambda_l2
                loss_lpips = perceptual(sr.float(), hr.float()).mean() * lpips_w if lpips_w > 0 else loss_l2.new_zeros(())
                loss_lat = F.l1_loss(out["mu_can"].float(), out["mu_clr"].float()) * cfg.lambda_vae_canonical
                loss_cvc = canonical_visual_consistency_loss(out["p_can"], out["p_clr"]) * cfg.lambda_cvc

                loss_g = loss_l2 + loss_lpips + loss_lat + loss_cvc
                if gan_active:
                    raw_disc.set_discriminator_requires_grad(False)
                    loss_gan_g = raw_disc(sr, clr.detach(), for_generator=True) * gan_w
                    loss_g = loss_g + loss_gan_g
                else:
                    loss_gan_g = loss_l2.new_zeros(())

                if not torch.isfinite(loss_g).all():
                    raise FloatingPointError(f"Non-finite generator loss at step {step}.")
                accelerator.backward(loss_g / cfg.gradient_accumulation_steps)

                if gan_active:
                    raw_disc.set_discriminator_requires_grad(True)
                    with accelerator.autocast():
                        loss_d_fake = discriminator(sr.detach(), clr.detach(), for_real=False) * gan_w
                        loss_d_real = discriminator(hr.detach(), clr.detach(), for_real=True) * gan_w
                    loss_d = loss_d_fake + loss_d_real
                    if not torch.isfinite(loss_d).all():
                        raise FloatingPointError(f"Non-finite discriminator loss at step {step}.")
                    accelerator.backward(loss_d / cfg.gradient_accumulation_steps)
                else:
                    loss_d = loss_l2.new_zeros(())

                metrics = {
                    "loss_l2": float(loss_l2.detach()),
                    "loss_lpips": float(loss_lpips.detach()),
                    "loss_lat": float(loss_lat.detach()),
                    "loss_cvc": float(loss_cvc.detach()),
                    "loss_gan_g": float(loss_gan_g.detach()),
                    "loss_gan_d": float(loss_d.detach()),
                }
                for key, val in metrics.items():
                    acc_logs[key] = acc_logs.get(key, 0.0) + val / cfg.gradient_accumulation_steps
            return acc_logs

        groups = {"G": (optimizer_g, g_params, cfg.max_grad_norm)}
        if gan_active:
            groups["D"] = (optimizer_d, d_params, cfg.max_grad_norm)

        logs = update_transaction(
            closure=closure,
            groups=groups,
            scaler=accelerator.scaler,
            mutable_modules={"model": raw_model, "discriminator": raw_disc},
        )
        step += 1
        if gan_active:
            d_steps += 1

        if step <= 10 or step % cfg.log_every == 0 or step == cfg.max_train_steps:
            sec_per_step = (time.monotonic() - start_time) / max(step - start_step, 1)
            record = {"step": step, "d_steps": d_steps, "sec_per_step": round(sec_per_step, 3), **logs}
            line = json.dumps(record)
            print(line, flush=True)
            with log_file.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

        if step % cfg.save_every == 0 or step == cfg.max_train_steps:
            save_state(is_milestone=True)

    print(f"Training completed at step {step}. Final weights saved to {output_dir}.", flush=True)


if __name__ == "__main__":
    main()
