#!/usr/bin/env python3
"""Check the CanDiffSR environment and local assets without downloading weights."""

from __future__ import annotations

import argparse
import os
import sys
from importlib import import_module, metadata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class Checks:
    def __init__(self, allow_missing_weights: bool):
        self.allow_missing_weights = allow_missing_weights
        self.rows: list[tuple[str, str, str]] = []

    def add(self, name: str, ready: bool, detail: str, *, required: bool = True):
        status = "OK" if ready else ("FAIL" if required else "WARN")
        self.rows.append((name, status, detail))

    def module(self, name: str, *, required: bool = True, extra: str = ""):
        try:
            module = import_module(name)
            version = metadata.version(name)
        except Exception as exc:
            self.add(name, False, f'`pip install ".{extra}"` ({exc})', required=required)
            return None
        self.add(name, True, version)
        return module

    def weight(self, name: str, present: bool, detail: str, *, required: bool = True):
        self.add(name, present, detail, required=required and not self.allow_missing_weights)

    def report(self) -> int:
        print("| Check | Status | Details |")
        print("|---|---|---|")
        for name, status, detail in self.rows:
            text = " ".join(detail.splitlines()).replace("|", "\\|")
            print(f"| {name} | {status} | {text} |")
        failed = sum(status == "FAIL" for _, status, _ in self.rows)
        warnings = sum(status == "WARN" for _, status, _ in self.rows)
        print(f"Preflight complete. {failed} failed, {warnings} warnings.")
        return int(bool(failed))


def check_environment(checks: Checks, training: bool):
    checks.add("Python", sys.version_info >= (3, 10),
               f"{sys.version.split()[0]} (requires 3.10+)")
    torch = checks.module("torch")
    if torch is not None:
        cuda = torch.cuda.is_available()
        detail = f"{torch.version.cuda}, {torch.cuda.device_count()} visible device(s)" if cuda else (
            "Install a CUDA PyTorch build and expose a GPU for training." if training else
            "CPU inference is available."
        )
        checks.add("CUDA", cuda, detail, required=training)
    checks.module("torchvision")
    checks.module("diffusers")
    checks.module("peft")
    try:
        from candiffsr.utils.torchvision_compat import ensure_basic_sr_transforms

        aliased = ensure_basic_sr_transforms()
    except Exception as exc:
        checks.add("torchvision shim", False, str(exc), required=training)
    else:
        detail = "functional_tensor aliases transforms.functional" if aliased else "Native functional_tensor available"
        checks.add("torchvision shim", True, detail)
        checks.module("basicsr", required=training, extra="[train]")
    if training:
        checks.module("accelerate", extra="[train]")
        checks.module("lpips", extra="[train]")
    return torch


def check_config_and_assets(checks: Checks, config: str, training: bool, torch):
    try:
        from candiffsr.config import load_config, resolve_path

        config_path = resolve_path(config)
        cfg = load_config(config_path)
        sd_path = Path(resolve_path(cfg.pretrained_model_path))
        dino_repo = Path(resolve_path(cfg.dinov3_repo))
        dino_weights = Path(resolve_path(cfg.dinov3_convnext_weights))
        cache_path = resolve_path(cfg.cache_dir)
    except Exception as exc:
        checks.add("Model config", False, f"Could not parse {config}: {exc}")
        return
    checks.add("Model config", True, config_path)

    for component in ("unet", "vae"):
        folder = sd_path / component
        present = (folder / "config.json").is_file() and any(
            (folder / f"diffusion_pytorch_model.{extension}").is_file() for extension in ("bin", "safetensors")
        )
        checks.weight(f"SD 2.1 {component}", present,
                      str(folder) if present else f"Add config.json and model weights under {folder}.")
    present = (dino_repo / "dinov3/hub/backbones.py").is_file()
    checks.add("DINOv3 source", present, str(dino_repo) if present else f"Set dinov3_repo to the source checkout: {dino_repo}")
    checks.weight("DINOv3 ConvNeXt-L", dino_weights.is_file(),
                  str(dino_weights) if dino_weights.is_file() else f"Place ConvNeXt-L weights at {dino_weights}.")

    if training:
        import yaml

        try:
            degradation = Path(resolve_path(cfg.deg_file_path))
            with degradation.open(encoding="utf-8") as handle:
                parsed = yaml.safe_load(handle)
            if not isinstance(parsed, dict) or not isinstance(parsed.get("kernel_info"), dict):
                raise ValueError("expected degradation settings with a kernel_info mapping")
        except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
            checks.add("Degradation config", False, f"{cfg.deg_file_path}: {exc}")
        else:
            checks.add("Degradation config", True, str(degradation))
        dataset = resolve_path(cfg.dataset_txt_paths)
        has_list = bool(dataset and Path(dataset).is_file())
        checks.add("Training image list", has_list,
                   str(dataset) if has_list else f"Set dataset_txt_paths to a list made with scripts/prepare_data.py ({dataset}).")
        hr_dir = resolve_path(cfg.train_hr_dir)
        if hr_dir is not None:
            is_dir = Path(hr_dir).is_dir()
            checks.add("Training HR root", is_dir, hr_dir if is_dir else f"Set train_hr_dir to an existing folder: {hr_dir}.")
        if cache_path and "TORCH_HOME" not in os.environ:
            hub_dir = Path(cache_path) / "torch/hub"
        elif torch is not None:
            hub_dir = Path(torch.hub.get_dir())
        else:
            return
        vgg = hub_dir / "checkpoints/vgg16-397923af.pth"
        cached = vgg.is_file()
        checks.add("VGG16 LPIPS cache", cached,
                   str(vgg) if cached else f"LPIPS downloads VGG16 on first use. For offline training, cache it at {vgg}.",
                   required=False)


def check_weights(checks: Checks, explicit_path: str | None, *, required: bool):
    from candiffsr.checkpoint import DEFAULT_CHECKPOINT, checkpoint_info
    from candiffsr.config import resolve_path

    path = Path(resolve_path(explicit_path or DEFAULT_CHECKPOINT))
    if not path.is_file():
        checks.weight("Adapted checkpoint", False, f"Checkpoint file missing: {path}.", required=required)
        return

    try:
        info = checkpoint_info(path)
    except Exception as exc:
        checks.add(f"Checkpoint {path.name}", False, f"{path}: {exc}", required=required)
    else:
        checks.add(f"Checkpoint {path.name}", True,
                   f"step {info['step']:,}, {info['total_adapted_params']:,} adapted params, SHA-256 {info['sha256']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("inference", "train", "all"), default="inference")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--checkpoint", help="Path to candiffsr.pt or last.pt (defaults to the installed release).")
    parser.add_argument("--allow-missing-weights", action="store_true", help="Report absent weight files as warnings.")
    args = parser.parse_args()
    checks = Checks(args.allow_missing_weights)
    training = args.mode in {"train", "all"}
    torch = check_environment(checks, training)
    check_config_and_assets(checks, args.config, training, torch)
    if torch is not None:
        check_weights(checks, args.checkpoint, required=args.mode != "train" or args.checkpoint is not None)
    return checks.report()


if __name__ == "__main__":
    sys.exit(main())
