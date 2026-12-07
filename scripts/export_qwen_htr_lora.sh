#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

TRAIN_ENV="${QWEN_HTR_ENV_FILE:-configs/qwen-htr-train.env}"
if [[ -f "$TRAIN_ENV" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$TRAIN_ENV"
  set +a
fi

: "${QWEN_HTR_OUTPUT_DIR:?Set QWEN_HTR_OUTPUT_DIR to the training output directory}"
QWEN_HTR_MERGED_DIR="${QWEN_HTR_MERGED_DIR:-${QWEN_HTR_OUTPUT_DIR}/merged}"
if [[ -n "${QWEN_HTR_ADAPTER_DIR:-}" ]]; then
  ADAPTER_DIR="$QWEN_HTR_ADAPTER_DIR"
elif [[ -d "${QWEN_HTR_OUTPUT_DIR}/last" ]]; then
  ADAPTER_DIR="${QWEN_HTR_OUTPUT_DIR}/last"
else
  ADAPTER_DIR="$(find "$QWEN_HTR_OUTPUT_DIR" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' -print | sort -V | tail -n 1)"
fi
if [[ -z "$ADAPTER_DIR" || ! -d "$ADAPTER_DIR" ]]; then
  echo "No LoRA adapter checkpoint found under $QWEN_HTR_OUTPUT_DIR" >&2
  exit 2
fi
if [[ ! -f "$ADAPTER_DIR/adapter_config.json" || ! -f "$ADAPTER_DIR/adapter_model.safetensors" ]]; then
  echo "Checkpoint is not a standalone PEFT adapter: $ADAPTER_DIR" >&2
  echo "Inspect it for adapter_config.json and adapter_model.safetensors. FSDP2 checkpoints may need conversion." >&2
  exit 2
fi

swift export \
  --adapters "$ADAPTER_DIR" \
  --merge_lora true \
  --output_dir "$QWEN_HTR_MERGED_DIR"

echo "Adapter checkpoint: $ADAPTER_DIR"
echo "Merged model: $QWEN_HTR_MERGED_DIR"
