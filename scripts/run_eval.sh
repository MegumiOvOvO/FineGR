#!/usr/bin/env bash
# Evaluate a frozen FineGR (P11) checkpoint on validation or test split (unfiltered RAW Beam-20 union).
# Usage: bash scripts/run_eval.sh Games /path/to/data ./outputs/u5 ./outputs/p11/Games_seed42 test

set -euo pipefail

DATASET="${1:-Games}"
DATA_ROOT="${2:-./data}"
INDEX_ROOT="${3:-./outputs/u5}"
CKPT_DIR="${4:-./outputs/p11/Games_seed42}"
SPLIT="${5:-test}"

python -m finegr.evaluate \
  --checkpoint "${CKPT_DIR}" \
  --inter-json "${DATA_ROOT}/${DATASET}/${DATASET}.inter.json" \
  --text-index "${INDEX_ROOT}/${DATASET}/${DATASET}.index_text.json" \
  --vision-index "${INDEX_ROOT}/${DATASET}/${DATASET}.index_vision.json" \
  --text-emb "${DATA_ROOT}/${DATASET}/${DATASET}.emb-llama-td.npy" \
  --vision-emb "${DATA_ROOT}/${DATASET}/${DATASET}.emb-ViT-L-14.npy" \
  --split "${SPLIT}" \
  --beams 20 \
  --fusion-weight 0.5 \
  --batch-size 32 \
  --output "${CKPT_DIR}/eval_${SPLIT}.json"
