#!/usr/bin/env bash

# Full train/eval script for MLA vs no-MLA benchmarking.
# Based on speedrun.sh but adapted for single GPU usage.
# Run this script on BOTH branches with the same commands.

set -euo pipefail

# Keep artifacts in the default cache dir unless overridden.
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanoseek-mla}"
# Reduce CUDA memory fragmentation (helps avoid OOM during long evaluations)
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p "$NANOCHAT_BASE_DIR"

# Use a tag that includes the current branch to avoid collisions.
MODEL_TAG="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown-branch)"
echo "MODEL_TAG: $MODEL_TAG"

# -----------------------------------------------------------------------------
# Python venv setup with uv

# install uv (if not already installed)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
# create a .venv local virtual environment (if it doesn't exist)
[ -d ".venv" ] || uv venv
# install the repo dependencies
uv sync --extra gpu
# activate venv so that `python` uses the project's venv instead of system python
source .venv/bin/activate

# -----------------------------------------------------------------------------
# wandb setup
if [ -z "${WANDB_RUN:-}" ]; then
    # by default use "dummy" : it's handled as a special case, skips logging to wandb
    WANDB_RUN=dummy
fi

# -----------------------------------------------------------------------------
# During the course of the run, we will be writing markdown reports to the report/
# directory in the base dir. This command clears it out and writes a header section
# with a bunch of system info and a timestamp that marks the start of the run.
python -m nanochat.report reset

# -----------------------------------------------------------------------------
# Tokenizer

# Download the first ~2B characters of pretraining dataset
python -m nanochat.dataset -n 8
# Immediately also kick off downloading more shards in the background while tokenizer trains
python -m nanochat.dataset -n 240 &
DATASET_DOWNLOAD_PID=$!
# train the tokenizer with vocab size 2**16 = 65536 on ~2B characters of data
python -m scripts.tok_train --max_chars=2000000000 --vocab_size=65536
# evaluate the tokenizer (report compression ratio etc.)
python -m scripts.tok_eval

# -----------------------------------------------------------------------------
# Base model (pretraining)

echo "Waiting for dataset download to complete..."
wait $DATASET_DOWNLOAD_PID

# pretrain the d20 model (single GPU, device_batch_size=2)
python -m scripts.base_train --depth=20 --target_param_data_ratio=20 --device_batch_size=2 --save_every=1000 --model_tag="$MODEL_TAG" --run="$WANDB_RUN"
# evaluate the model on a larger chunk of train/val data and draw some samples
python -m scripts.base_loss --model_tag="$MODEL_TAG" --device_batch_size=2
# evaluate the model on CORE tasks
python -m scripts.base_eval --model-tag="$MODEL_TAG"

# -----------------------------------------------------------------------------
# Midtraining (teach the model conversation special tokens, tool use, multiple choice)

# download synthetic identity conversations
IDENTITY_FILE="$NANOCHAT_BASE_DIR/identity_conversations.jsonl"
if [ ! -f "$IDENTITY_FILE" ]; then
  curl -L -o "$IDENTITY_FILE" \
    https://karpathy-public.s3.us-west-2.amazonaws.com/identity_conversations.jsonl
fi

# run midtraining and eval the model (single GPU, device_batch_size=2)
python -m scripts.mid_train --model_tag="$MODEL_TAG" --device_batch_size=2 --run="$WANDB_RUN"
python -m scripts.chat_eval -i mid -g "$MODEL_TAG" --batch-size=2

# -----------------------------------------------------------------------------
# Supervised Finetuning (domain adaptation to each sequence all by itself per row)

# train sft and re-eval right away (single GPU, device_batch_size=2)
python -m scripts.chat_sft --model_tag="$MODEL_TAG" --device_batch_size=2 --run="$WANDB_RUN"
python -m scripts.chat_eval -i sft -g "$MODEL_TAG" --batch-size=2

# -----------------------------------------------------------------------------
# Generate the full report by putting together all the sections
python -m nanochat.report generate
