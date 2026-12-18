#!/usr/bin/env python3
"""Export inference-only CanDiffSR weights from last.pt or candiffsr.pt."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from candiffsr.checkpoint import DEFAULT_CHECKPOINT, FORMAT_VERSION, atomic_torch_save, file_sha256, load_checkpoint
from candiffsr.config import resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to last.pt (training) or candiffsr.pt (release).")
    parser.add_argument("--output", help=f"Destination path (default: {DEFAULT_CHECKPOINT}).")
    return parser.parse_args()


def main():
    args = parse_args()
    source = Path(resolve_path(args.input))
    out_path = Path(args.output).expanduser() if args.output else REPO_ROOT / DEFAULT_CHECKPOINT
    if out_path.resolve() == source.resolve() or (out_path.exists() and out_path.samefile(source)):
        raise SystemExit("Export destination must differ from the source checkpoint.")
    state = load_checkpoint(source)
    inference_payload = {
        "format_version": state.get("format_version", FORMAT_VERSION),
        "model_config": state["model_config"],
        "step": int(state["step"]),
        "seed": int(state.get("seed", 123)),
        "unet_lora_targets": list(state["unet_lora_targets"]),
        "weights": state["weights"],
        "metadata": dict(state.get("metadata", {})),
    }
    atomic_torch_save(inference_payload, out_path)
    num_tensors = sum(len(group) for group in inference_payload["weights"].values())
    num_params = sum(t.numel() for group in inference_payload["weights"].values() for t in group.values())
    print(
        f"Exported {out_path} (step={inference_payload['step']}, "
        f"tensors={num_tensors}, params={num_params:,}, sha256={file_sha256(out_path)})"
    )


if __name__ == "__main__":
    main()
