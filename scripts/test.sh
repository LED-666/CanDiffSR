#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

# Example inference command: native 128x128 LR -> 512x512 SR (paper default: no color fix)
python "$repo_root/test_candiffsr.py" \
  --input_image "${1:-/path/to/LR}" \
  --output_dir "${2:-./outputs/sr}" \
  --checkpoint preset/models/candiffsr.pt \
  --input_mode native \
  --align_method none \
  --seed 123
