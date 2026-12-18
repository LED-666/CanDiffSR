#!/usr/bin/env python3
"""Evaluate CanDiffSR outputs with paired, no-reference, and distribution metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import correlate1d

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from candiffsr.utils.images import IMAGE_EXTENSIONS

LPIPS_BACKBONES = {"lpips": "alex", "lpips_alex": "alex", "lpips_vgg": "vgg"}
PAIRED = {"psnr", "ssim", "dists", *LPIPS_BACKBONES}
NO_REFERENCE = {"niqe", "musiq", "maniqa", "clipiqa"}
METRICS = PAIRED | NO_REFERENCE | {"fid"}
GAUSSIAN = np.exp(-0.5 * (np.arange(-5, 6) / 1.5) ** 2)
GAUSSIAN /= GAUSSIAN.sum()


def image_index(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        raise ValueError(f"Image directory not found: {folder}")
    images = {}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.name.startswith(".") or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if path.stem in images:
            raise ValueError(f"Ambiguous image stem {path.stem!r} in {folder}.")
        images[path.stem] = path
    if not images:
        raise ValueError(f"No supported images in {folder}.")
    return images


def read_rgb(path: Path, border: int) -> np.ndarray:
    with Image.open(path) as image:
        width, height = image.size
        if min(width, height) <= 2 * border:
            raise ValueError(f"Crop border {border} leaves no pixels in {path.name} ({width}x{height}).")
        rgb = image.convert("RGB")
        return np.array(rgb.crop((border, border, width - border, height - border)))


def psnr(sr: np.ndarray, gt: np.ndarray) -> float:
    mse = np.mean((sr - gt) ** 2)
    return float(10 * np.log10(255 ** 2 / mse)) if mse else math.inf


def ssim(sr: np.ndarray, gt: np.ndarray) -> float:
    if min(sr.shape[:2]) < 11:
        raise ValueError("SSIM needs images of at least 11x11 pixels after cropping.")

    def blur(image):
        filtered = correlate1d(correlate1d(image, GAUSSIAN, axis=0), GAUSSIAN, axis=1)
        return filtered[5:-5, 5:-5]

    mu1, mu2 = blur(sr), blur(gt)
    sq1, sq2, product = mu1 ** 2, mu2 ** 2, mu1 * mu2
    var1, var2 = blur(sr ** 2) - sq1, blur(gt ** 2) - sq2
    covariance = blur(sr * gt) - product
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float((((2 * product + c1) * (2 * covariance + c2)) /
                  ((sq1 + sq2 + c1) * (var1 + var2 + c2))).mean())


def sr_metric_input(rgb: np.ndarray, use_y: bool) -> np.ndarray:
    if use_y:
        # Match the MATLAB/BasicSR BT.601 transform on RGB8.
        unit_rgb = rgb.astype(np.float32) / 255.0
        y = (unit_rgb @ [65.481, 128.553, 24.966] + 16.0) / 255.0
        return (y.astype(np.float32) * 255.0).astype(np.float64)
    return rgb.astype(np.float64)


def rgb_tensor(rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255


def optional_module(module: str, metric: str):
    try:
        return import_module(module)
    except Exception as exc:
        package = module.replace("_", "-")
        raise ValueError(f"{metric} could not import {module}. Install with `pip install {package}`. ({exc})") from exc


def build_image_metrics(metrics, device):
    networks = {}
    for name in metrics:
        if name in LPIPS_BACKBONES:
            lpips = optional_module("lpips", name)
            net = lpips.LPIPS(net=LPIPS_BACKBONES[name], verbose=False).to(device).eval()
            networks[name] = lambda sr, gt, net=net: net(sr, gt, normalize=True)
        elif name in NO_REFERENCE or name == "dists":
            pyiqa = optional_module("pyiqa", name)
            net = pyiqa.create_metric(name, device=device)
            networks[name] = net if name == "dists" else lambda sr, gt, net=net: net(sr)
    return networks


def evaluate_fid(sr_paths, gt_paths, border, device):
    if min(len(sr_paths), len(gt_paths)) < 2:
        raise ValueError("FID requires at least two images in each directory.")
    try:
        pyiqa = import_module("pyiqa")
    except Exception:
        try:
            fidelity = import_module("torch_fidelity")
        except Exception as exc:
            raise ValueError("FID requires `pip install pyiqa` or `pip install torch-fidelity`.") from exc

        def fid(sr_dir, gt_dir):
            if device.type == "cuda":
                with torch.cuda.device(device):
                    scores = fidelity.calculate_metrics(input1=sr_dir, input2=gt_dir, cuda=True, fid=True, verbose=False)
            else:
                scores = fidelity.calculate_metrics(input1=sr_dir, input2=gt_dir, cuda=False, fid=True, verbose=False)
            return scores["frechet_inception_distance"]
    else:
        def fid(sr_dir, gt_dir):
            metric = pyiqa.create_metric("fid", device=device)
            return metric(sr_dir, gt_dir, num_workers=0, verbose=False)

    with TemporaryDirectory(prefix="candiffsr-fid-") as folder:
        sr_dir, gt_dir = Path(folder, "sr"), Path(folder, "gt")
        for paths, directory in ((sr_paths, sr_dir), (gt_paths, gt_dir)):
            directory.mkdir()
            for i, path in enumerate(paths):
                Image.fromarray(read_rgb(path, border)).save(directory / f"{i:08d}.png")
        return float(fid(str(sr_dir), str(gt_dir)))


@torch.inference_mode()
def evaluate(args: argparse.Namespace) -> dict:
    sr_images = image_index(args.sr_dir)
    gt_images = image_index(args.gt_dir) if args.gt_dir is not None else {}
    requested = set(args.metrics)
    paired = requested & PAIRED
    if paired:
        missing = sr_images.keys() - gt_images.keys()
        if missing:
            examples = ", ".join(sorted(missing)[:5])
            raise ValueError(f"Missing HR matches for {len(missing)} SR images (matching by filename stem): {examples}")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Pass --device cpu.")
    image_metrics = [name for name in args.metrics if name != "fid"]
    networks = build_image_metrics(image_metrics, device)
    rows = []
    for stem, path in sr_images.items() if image_metrics else ():
        sr = read_rgb(path, args.crop_border)
        gt = read_rgb(gt_images[stem], args.crop_border) if paired else None
        if gt is not None and sr.shape != gt.shape:
            raise ValueError(f"SR and GT dimensions differ for {stem!r}: {sr.shape[:2]} vs {gt.shape[:2]}.")

        row: dict[str, str | float] = {"image": path.name}
        if gt is not None and requested & {"psnr", "ssim"}:
            sr_values = sr_metric_input(sr, args.test_y_channel)
            gt_values = sr_metric_input(gt, args.test_y_channel)
            if "psnr" in requested:
                row["psnr"] = psnr(sr_values, gt_values)
            if "ssim" in requested:
                try:
                    row["ssim"] = ssim(sr_values, gt_values)
                except ValueError as exc:
                    raise ValueError(f"{path.name}: {exc}") from exc
        if networks:
            sr_tensor = rgb_tensor(sr, device)
            gt_tensor = rgb_tensor(gt, device) if gt is not None else None
            for name, network in networks.items():
                row[name] = float(network(sr_tensor, gt_tensor).item())
        rows.append(row)

    summary = {name: float(np.mean([float(row[name]) for row in rows])) for name in image_metrics}
    if "fid" in requested:
        summary["fid"] = evaluate_fid(sr_images.values(), gt_images.values(), args.crop_border, device)
    return {
        "sr_count": len(sr_images),
        "gt_count": len(gt_images),
        "crop_border": args.crop_border,
        "test_y_channel": args.test_y_channel,
        "summary": summary,
        "images": rows,
    }


def json_score(score):
    return str(score) if isinstance(score, float) and not math.isfinite(score) else score


def write_reports(args, report):
    if args.output_json:
        json_report = {
            **report,
            "summary": {name: json_score(score) for name, score in report["summary"].items()},
            "images": [{key: json_score(value) for key, value in row.items()} for row in report["images"]],
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(json_report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["scope", "image", *args.metrics])
            writer.writeheader()
            writer.writerows({"scope": "image", **row} for row in report["images"])
            writer.writerow({"scope": "summary", **report["summary"]})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sr_dir", type=Path, required=True)
    parser.add_argument("--gt_dir", type=Path, help="HR folder for paired metrics and FID.")
    parser.add_argument("--output_json", type=Path)
    parser.add_argument("--output_csv", type=Path)
    parser.add_argument("--metrics", nargs="+", help=f"Comma- or space-separated metrics: {', '.join(sorted(METRICS))}. "
                        "Defaults to psnr,ssim when GT is supplied.")
    parser.add_argument("--crop_border", type=int, default=0, help="Pixels cropped from each image edge.")
    parser.add_argument("--test_y_channel", action="store_true", help="Compute PSNR and SSIM on BT.601 luminance.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.metrics is None and args.gt_dir is None:
        parser.error("Without --gt_dir, choose no-reference metrics using --metrics.")
    names = (args.metrics or ["psnr,ssim"])
    args.metrics = list(dict.fromkeys(name.strip().lower() for entry in names for name in entry.split(",") if name.strip()))
    if not args.metrics or set(args.metrics) - METRICS:
        parser.error(f"Choose metrics from: {', '.join(sorted(METRICS))}.")
    if args.gt_dir is None and set(args.metrics) - NO_REFERENCE:
        parser.error("Paired metrics and FID require --gt_dir.")
    if args.crop_border < 0:
        parser.error("--crop_border must be non-negative.")
    if args.output_json and args.output_csv and args.output_json.resolve() == args.output_csv.resolve():
        parser.error("JSON and CSV reports need different output paths.")
    return args


def main():
    args = parse_args()
    try:
        report = evaluate(args)
        write_reports(args, report)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        raise SystemExit(f"Evaluation failed: {exc}") from exc
    print("| Metric | Score |")
    print("|---|---:|")
    for name in args.metrics:
        print(f"| {name.upper()} | {report['summary'][name]:.6g} |")


if __name__ == "__main__":
    main()
