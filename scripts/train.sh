#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

# Example single-GPU training command (default: 100,000 updates; pass --max_train_steps 20000 for ablations)
python "$repo_root/train_candiffsr.py" \
  --config configs/train.yaml \
  --train_hr_dir "${1:-/path/to/HR}" \
  --output_dir "${2:-experiments/candiffsr_100k}"
