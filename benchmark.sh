#!/usr/bin/env bash

# Minimal train/eval script for MLA vs no-MLA.
# - Runs tiny, fast configs that still exercise KV cache telemetry.
# - Uses chat_eval on GSM8K, HumanEval, SpellingBee (generative tasks).
# - No base_eval because it does not touch KV cache/Engine.
# Run this script on BOTH branches with the same commands.

set -euo pipefail

# Keep artifacts in the default cache dir unless overridden.
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanoseek-mla}"
mkdir -p "$NANOCHAT_BASE_DIR"

# Use a tag that includes the current branch to avoid collisions.
MODEL_TAG="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown-branch)"

# ---------------------------------------------------------------------------
# Optional prep (only if you haven't already downloaded data / trained tokenizer)

# Ensure we have at least 2 shards so the train split isn't empty.
# (The loader uses all but the last shard for train.)
python -m nanochat.dataset -n 2

# Train a tiny tokenizer if one isn't present.
if [ ! -d "$NANOCHAT_BASE_DIR/tokenizer" ]; then
  python -m scripts.tok_train --max_chars=200000 --vocab_size=2048
fi

# ---------------------------------------------------------------------------
# Base pretraining (tiny)

python -m scripts.base_train \
  --depth=4 --max_seq_len=2048 --device_batch_size=1 --total_batch_size=2048 \
  --num_iterations=10 --eval_every -1 --core_metric_every -1 --sample_every -1 \
  --save_every -1 --model_tag "$MODEL_TAG" --run dummy

# ---------------------------------------------------------------------------
# Midtraining (tiny)

# Identity conversations are required for mid/sft.
IDENTITY_FILE="$NANOCHAT_BASE_DIR/identity_conversations.jsonl"
if [ ! -f "$IDENTITY_FILE" ]; then
  curl -L -o "$IDENTITY_FILE" \
    https://karpathy-public.s3.us-west-2.amazonaws.com/identity_conversations.jsonl
fi

python -m scripts.mid_train \
  --model_tag "$MODEL_TAG" --num_iterations 5 --device_batch_size 1 --max_seq_len 2048 \
  --total_batch_size 2048 --eval_every 1 --eval_tokens 1024 --run dummy

# Chat eval on generative tasks (KV cache is exercised here).
python -m scripts.chat_eval \
  -i mid -g "$MODEL_TAG" -a "GSM8K|HumanEval|SpellingBee" -x 4 -m 64

# ---------------------------------------------------------------------------
# SFT (tiny) + chat eval

python -m scripts.chat_sft \
  --model_tag "$MODEL_TAG" --num_iterations 5 \
  --device_batch_size 1 --target_examples_per_step 1 \
  --eval_every 1000000000 --eval_metrics_every 1000000000 \
  --run dummy

python -m scripts.chat_eval \
  -i sft -g "$MODEL_TAG" -a "GSM8K|HumanEval|SpellingBee" -x 4 -m 64
