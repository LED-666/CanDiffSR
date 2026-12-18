#!/usr/bin/env python3
"""Inference entry point for CanDiffSR (final SymmetricCoVA model)."""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from candiffsr.checkpoint import DEFAULT_CHECKPOINT, load_checkpoint
from candiffsr.config import load_config, resolve_path
from candiffsr.utils.images import (
    IMAGE_EXTENSIONS,
    apply_color_fix,
    bicubic_resize_back,
    filename_seed,
    model_tensor_to_pil,
    pil_to_model_tensor,
    reflect_pad_to_size,
    seed_everything,
)
from candiffsr.utils.tiling import DEFAULT_TILE_OVERLAP, TILE_SIZE, restore_tiled


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run single-step x4 remote sensing SR with CanDiffSR.")
    parser.add_argument("--input_image", type=str, required=True, help="Path to an input image or folder.")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for SR PNG images.")
    parser.add_argument(
        "--checkpoint", default=DEFAULT_CHECKPOINT, help="Path to candiffsr.pt or last.pt (default: %(default)s)."
    )
    parser.add_argument("--config", type=str, default="configs/train.yaml", help="Path to model config YAML.")
    parser.add_argument(
        "--input_mode",
        type=str,
        default="native",
        choices=("native", "upsampled"),
        help="'native': RGB128 LR -> bicubic x4 -> SR512 (default); 'upsampled': pre-upsampled RGB512 LQ -> SR512.",
    )
    parser.add_argument(
        "--align_method",
        type=str,
        default="none",
        choices=("none", "adain", "wavelet"),
        help="Optional color alignment post-processing (default: 'none', matching paper protocol).",
    )
    parser.add_argument(
        "--allow_pad",
        action="store_true",
        help="Reflect-pad smaller inputs (e.g., 121x121 NAIP) to 128x128 (or 512x512) and crop SR back.",
    )
    parser.add_argument("--seed", type=int, default=123, help="Base seed for filename-derived deterministic sampling.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--pretrained_model_path", help="Override the SD 2.1-base directory.")
    parser.add_argument("--dinov3_convnext_weights", help="Override the DINOv3 ConvNeXt-L weight file.")
    parser.add_argument("--precision", choices=("auto", "fp16", "fp32"), default="auto",
                        help="Auto follows the config on CUDA and uses FP32 on CPU.")
    parser.add_argument("--tile_size", type=int, choices=(TILE_SIZE,),
                        help="Enable tiling with 512x512 model inputs (128x128 native LR).")
    parser.add_argument("--auto_tile", action="store_true", help="Use the model's 512x512 tile size.")
    parser.add_argument("--tile_overlap", type=int, default=DEFAULT_TILE_OVERLAP,
                        help="Overlap in SR pixels, a multiple of 4 between 0 and 508 (default: 64).")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output PNGs.")
    args = parser.parse_args()
    if not 0 <= args.tile_overlap < TILE_SIZE or args.tile_overlap % 4:
        parser.error("--tile_overlap must be a multiple of 4 in [0, 512).")
    if args.precision == "fp16" and torch.device(args.device).type != "cuda":
        parser.error("--precision fp16 requires a CUDA device.")
    return args


def collect_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path not found: {input_path}")
    images = sorted(
        p for p in input_path.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise ValueError(f"No supported images found in {input_path}")
    by_stem: dict[str, Path] = {}
    for path in images:
        previous = by_stem.setdefault(path.stem.casefold(), path)
        if previous != path:
            raise ValueError(f"Output filename collision between {previous.name!r} and {path.name!r}.")
    return images


def prepare_lq(image: Image.Image, input_mode: str, allow_pad: bool) -> tuple[Image.Image, tuple[int, int]]:
    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size
    if input_mode == "native":
        if (orig_w, orig_h) != (128, 128):
            if not allow_pad:
                raise ValueError(
                    f"Expected 128x128 native LR image, got {orig_w}x{orig_h}. "
                    "Use --allow_pad for smaller inputs, --tile_size 512 for larger inputs, "
                    "or --input_mode upsampled for 512x512 LQ."
                )
            rgb, _ = reflect_pad_to_size(rgb, 128, 128)
        lq = bicubic_resize_back(rgb, (512, 512))
        crop_box = (orig_w * 4, orig_h * 4)
        return lq, crop_box

    if (orig_w, orig_h) != (512, 512):
        if not allow_pad:
            raise ValueError(
                f"Expected 512x512 pre-upsampled LQ image, got {orig_w}x{orig_h}. "
                "Use --allow_pad for smaller inputs or --tile_size 512 for larger inputs."
            )
        rgb, _ = reflect_pad_to_size(rgb, 512, 512)
    return rgb, (orig_w, orig_h)


def restore_tiled_image(
    image: Image.Image,
    restore: Callable[[torch.Tensor], torch.Tensor],
    *,
    input_mode: str,
    tile_overlap: int,
    device: torch.device,
    align_method: str,
) -> Image.Image:
    def rgb_pixels(rgb_image):
        return torch.from_numpy(np.array(rgb_image.convert("RGB"))).permute(2, 0, 1).unsqueeze(0)

    def restore_tile(tile: torch.Tensor) -> torch.Tensor:
        tile_image = Image.fromarray(tile[0].permute(1, 2, 0).numpy())
        lq_image, _ = prepare_lq(tile_image, input_mode, allow_pad=False)
        restored = restore(pil_to_model_tensor(lq_image, device))
        if align_method != "none":
            aligned = apply_color_fix(model_tensor_to_pil(restored), lq_image, align_method)
            return rgb_pixels(aligned).float()
        return restored.cpu()

    restored = restore_tiled(rgb_pixels(image), restore_tile, input_mode=input_mode, tile_overlap=tile_overlap)
    if align_method != "none":
        rgb = restored[0].round().clamp(0, 255).to(torch.uint8)
        return Image.fromarray(rgb.permute(1, 2, 0).numpy())
    return model_tensor_to_pil(restored)


def main():
    args = parse_args()
    try:
        images = collect_images(Path(resolve_path(args.input_image)))
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    output_dir = Path(args.output_dir).expanduser()
    jobs = [(path, output_dir / f"{path.stem}.png") for path in images]
    pending = [(source, output) for source, output in jobs if args.overwrite or not output.exists()]
    skipped = len(jobs) - len(pending)
    if not pending:
        print(f"CanDiffSR inference complete. Processed 0, skipped {skipped} existing outputs.")
        return

    cfg = load_config(
        args.config,
        overrides={
            "pretrained_model_path": args.pretrained_model_path,
            "dinov3_convnext_weights": args.dinov3_convnext_weights,
            "mixed_precision": args.precision if args.precision != "auto" else None,
        },
    )
    ckpt_path = Path(resolve_path(args.checkpoint))
    if not ckpt_path.is_file():
        raise SystemExit(f"CanDiffSR checkpoint not found: {ckpt_path}. See preset/models/README.md.")

    from candiffsr.model import CanDiffSR

    state = load_checkpoint(ckpt_path)
    device = torch.device(args.device)
    model = CanDiffSR(cfg, checkpoint=state, device=device, inference=True)
    use_tiles = args.auto_tile or args.tile_size is not None
    output_dir.mkdir(parents=True, exist_ok=True)

    total_sec = 0.0
    for idx, (img_path, out_path) in enumerate(pending, start=1):
        seed_everything(filename_seed(args.seed, img_path.name))
        with Image.open(img_path) as raw_im:
            if use_tiles:
                t0 = time.monotonic()
                sr_img = restore_tiled_image(
                    raw_im, model.restore, input_mode=args.input_mode, tile_overlap=args.tile_overlap,
                    device=device, align_method=args.align_method,
                )
                total_sec += time.monotonic() - t0
            else:
                lq_img, (crop_w, crop_h) = prepare_lq(raw_im, args.input_mode, args.allow_pad)
                x = pil_to_model_tensor(lq_img, device=device)
                t0 = time.monotonic()
                sr_tensor = model.restore(x)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                total_sec += time.monotonic() - t0
                sr_img = model_tensor_to_pil(sr_tensor)
                sr_img = apply_color_fix(sr_img, lq_img, args.align_method)
                if sr_img.size != (crop_w, crop_h):
                    sr_img = sr_img.crop((0, 0, crop_w, crop_h))
        sr_img.save(out_path)

        if idx % 50 == 0:
            print(f"[{idx}/{len(pending)}] saved {out_path.name}", flush=True)

    avg_ms = total_sec / len(pending) * 1000
    print(f"CanDiffSR inference complete. Processed {len(pending)}, skipped {skipped} existing outputs "
          f"(average {avg_ms:.1f} ms/image).")


if __name__ == "__main__":
    main()
