#!/usr/bin/env python3
"""Generate a sorted relative HR image list for CanDiffSR training."""

from __future__ import annotations

import argparse
from pathlib import Path


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def main():
    parser = argparse.ArgumentParser(description="Create a sorted relative image list from an HR directory.")
    parser.add_argument("--input_dir", type=str, required=True, help="Root folder containing HR training images.")
    parser.add_argument("--output", type=str, default="preset/dataset/train_HR.txt", help="Output list file.")
    args = parser.parse_args()

    root = Path(args.input_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"HR directory not found: {root}")

    paths = sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise ValueError(f"No images found under {root}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(paths) + "\n", encoding="utf-8")
    print(f"Wrote {len(paths)} relative image paths to {out_path}")


if __name__ == "__main__":
    main()
