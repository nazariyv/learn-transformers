#!/usr/bin/env bash
# Day 1: train nanoGPT's character-level Shakespeare model on Apple Silicon (MPS).
# Usage: ./day1/run.sh [small|full]
#   small (default): 4-layer, 128-dim model, 2000 iters, a few minutes on M1 Max
#   full:            the stock 6-layer, 384-dim config (~10.7M params), 5000 iters, much longer
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
SIZE="${1:-small}"

mkdir -p external
if [ ! -d external/nanoGPT ]; then
  git clone --depth 1 https://github.com/karpathy/nanoGPT.git external/nanoGPT
fi

cd external/nanoGPT
if [ ! -f data/shakespeare_char/train.bin ]; then
  uv run --project "$ROOT" python data/shakespeare_char/prepare.py
fi

# MPS notes: no torch.compile, float32 (nanoGPT's autocast/GradScaler paths are CUDA-only).
COMMON=(--device=mps --compile=False --dtype=float32)

if [ "$SIZE" = "small" ]; then
  ARGS=(--eval_iters=20 --log_interval=50 --block_size=64 --batch_size=12
        --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000
        --dropout=0.0 --out_dir=out-shakespeare-char-small)
  OUT=out-shakespeare-char-small
else
  ARGS=(--out_dir=out-shakespeare-char)
  OUT=out-shakespeare-char
fi

uv run --project "$ROOT" python train.py config/train_shakespeare_char.py "${COMMON[@]}" "${ARGS[@]}" \
  2>&1 | tee "$ROOT/day1/train_${SIZE}.log"

uv run --project "$ROOT" python sample.py --out_dir="$OUT" --device=mps --compile=False --dtype=float32 \
  --num_samples=3 --max_new_tokens=400 2>&1 | tee "$ROOT/day1/sample_${SIZE}.txt"
