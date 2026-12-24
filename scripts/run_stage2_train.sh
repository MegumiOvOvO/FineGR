#!/usr/bin/env bash
# Stage 2 (P11): Fine-tune FineGR dual-route generator with locked paper hyperparameters.
# Usage: bash scripts/run_stage2_train.sh Games /path/to/data ./outputs/u5 /path/to/pretrain ./outputs/p11 42

set -euo pipefail

DATASET="${1:-Games}"
DATA_ROOT="${2:-./data}"
INDEX_ROOT="${3:-./outputs/u5}"
PRETRAIN_DIR="${4:-./checkpoints/mql4grec_pretrain}"
OUT_ROOT="${5:-./outputs/p11}"
SEED="${6:-42}"

python -m finegr.train \
  --inter-json "${DATA_ROOT}/${DATASET}/${DATASET}.inter.json" \
  --text-index "${INDEX_ROOT}/${DATASET}/${DATASET}.index_text.json" \
  --vision-index "${INDEX_ROOT}/${DATASET}/${DATASET}.index_vision.json" \
  --text-emb "${DATA_ROOT}/${DATASET}/${DATASET}.emb-llama-td.npy" \
  --vision-emb "${DATA_ROOT}/${DATASET}/${DATASET}.emb-ViT-L-14.npy" \
  --pretrained-model "${PRETRAIN_DIR}" \
  --output-dir "${OUT_ROOT}/${DATASET}_seed${SEED}" \
  --variant p11 \
  --proto-dim 256 \
  --svd-power 0.5 \
  --max-his-len 20 \
  --dropout 0.15 \
  --epochs 45 \
  --patience 10 \
  --batch-size 256 \
  --grad-accum 2 \
  --learning-rate 4e-4 \
  --scoring-lr 1.2e-4 \
  --weight-decay 0.02 \
  --scoring-weight-decay 0.02 \
  --warmup-ratio 0.04 \
  --bf16 \
  --seed "${SEED}"
