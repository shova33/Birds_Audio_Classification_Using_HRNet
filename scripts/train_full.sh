#!/usr/bin/env bash
# Full training + evaluation. Log: runs/hrnet/train.log
#   bash scripts/train_full.sh            (from the project folder)
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."
mkdir -p runs/hrnet
{
  echo "started $(date)"
  uv run birdclf-train --config configs/hrnet.yaml
  uv run birdclf-evaluate runs/hrnet/best.pt
  echo "finished $(date)"
} 2>&1 | tr '\r' '\n' | grep --line-buffered -v 'it/s\]$' > runs/hrnet/train.log
