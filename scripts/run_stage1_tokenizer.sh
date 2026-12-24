#!/usr/bin/env bash
# Stage 1 (U5): Build Balanced Spherical RQ-VAE Text & Vision SID indices.
# Usage: bash scripts/run_stage1_tokenizer.sh Games /path/to/data ./outputs/u5

set -euo pipefail

DATASET="${1:-Games}"
DATA_ROOT="${2:-./data}"
OUT_ROOT="${3:-./outputs/u5}"

python -m finegr.train_tokenizer \
  --dataset "${DATASET}" \
  --text-emb "${DATA_ROOT}/${DATASET}/${DATASET}.emb-llama-td.npy" \
  --vision-emb "${DATA_ROOT}/${DATASET}/${DATASET}.emb-ViT-L-14.npy" \
  --inter-json "${DATA_ROOT}/${DATASET}/${DATASET}.inter.json" \
  --output-dir "${OUT_ROOT}/${DATASET}" \
  --epochs 200 \
  --batch-size 512 \
  --lr 1e-3 \
  --weight-decay 1e-4 \
  --latent-dim 64 \
  --hidden-dim 256 \
  --num-layers 4 \
  --codebook-size 256 \
  --d1-collab-beta 0.30 \
  --seed 2024
