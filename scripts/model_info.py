#!/usr/bin/env python3
"""Inspect a CanDiffSR checkpoint (step, parameter counts, architecture metadata, SHA-256)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from candiffsr.checkpoint import DEFAULT_CHECKPOINT, checkpoint_info
from candiffsr.config import resolve_path


def main():
    parser = argparse.ArgumentParser(description="Inspect a CanDiffSR checkpoint file.")
    parser.add_argument(
        "--checkpoint", default=DEFAULT_CHECKPOINT, help="Path to candiffsr.pt or last.pt (default: %(default)s)."
    )
    args = parser.parse_args()

    print(json.dumps(checkpoint_info(resolve_path(args.checkpoint)), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
