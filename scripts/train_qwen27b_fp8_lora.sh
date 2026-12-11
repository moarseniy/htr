#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

TRAIN_ENV="${QWEN27B_FP8_ENV_FILE:-configs/qwen27b-school-lora.env}"
if [[ -f "$TRAIN_ENV" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$TRAIN_ENV"
  set +a
fi

: "${QWEN27B_FP8_MODEL_DIR:?Set QWEN27B_FP8_MODEL_DIR to the local Qwen3.5-27B-FP8 checkpoint}"
: "${QWEN27B_SFT_DATA:?Set QWEN27B_SFT_DATA to the converted School train JSONL}"
: "${QWEN27B_LORA_OUTPUT_DIR:?Set QWEN27B_LORA_OUTPUT_DIR to a new output directory}"

if ! command -v megatron >/dev/null 2>&1; then
  echo "Megatron-SWIFT CLI is not available in the active environment." >&2
  exit 2
fi
if [[ ! -f "$QWEN27B_FP8_MODEL_DIR/config.json" ]]; then
  echo "Model directory is missing config.json: $QWEN27B_FP8_MODEL_DIR" >&2
  exit 2
fi
if [[ ! -f "$QWEN27B_SFT_DATA" ]]; then
  echo "Training JSONL not found: $QWEN27B_SFT_DATA" >&2
  exit 2
fi

DATA_PATH="$QWEN27B_SFT_DATA"
OUTPUT_PATH="$QWEN27B_LORA_OUTPUT_DIR"
SAVE_STEPS="${QWEN27B_SAVE_STEPS:-50}"
LOGGING_STEPS="${QWEN27B_LOGGING_STEPS:-10}"
RESUME_ARGS=()
if [[ -n "${QWEN27B_MCORE_RESUME_DIR:-}" ]]; then
  if [[ ! -d "$QWEN27B_MCORE_RESUME_DIR/iter_0000350" ]]; then
    echo "Resume checkpoint is missing iter_0000350: $QWEN27B_MCORE_RESUME_DIR" >&2
    exit 2
  fi
  RESUME_ARGS+=(--mcore_model "$QWEN27B_MCORE_RESUME_DIR")
  RESUME_ARGS+=(--mcore_adapter "$QWEN27B_MCORE_RESUME_DIR")
  RESUME_ARGS+=(--finetune false)
else
  RESUME_ARGS+=(--finetune true)
fi

if [[ "${QWEN27B_FP8_SMOKE:-0}" == "1" ]]; then
  DATA_PATH="$(mktemp /tmp/qwen27b-school-smoke.XXXXXX.jsonl)"
  trap 'rm -f "$DATA_PATH"' EXIT
  python - "$QWEN27B_SFT_DATA" "$DATA_PATH" <<'PY'
import json
import sys

source, target = sys.argv[1:]
count = 0
with open(source, encoding="utf-8") as src, open(target, "w", encoding="utf-8") as dst:
    for line in src:
        if not line.strip():
            continue
        json.loads(line)
        dst.write(line)
        count += 1
        if count == 8:
            break
if count != 8:
    raise SystemExit(f"Expected at least 8 training examples, found {count}")
print(f"Smoke dataset: {count} examples at {target}")
PY
  OUTPUT_PATH="/tmp/qwen27b-school-lora-smoke-$(date +%Y%m%d-%H%M%S)-$$"
  SAVE_STEPS=2
  LOGGING_STEPS=1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "Model: $QWEN27B_FP8_MODEL_DIR"
echo "Dataset: $DATA_PATH"
echo "Output: $OUTPUT_PATH"
echo "Smoke mode: ${QWEN27B_FP8_SMOKE:-0}"

megatron sft \
  --model "$QWEN27B_FP8_MODEL_DIR" \
  --dataset "$DATA_PATH" \
  --check_model false \
  --merge_lora false \
  --tuner_type lora \
  --lora_rank "${QWEN27B_LORA_RANK:-16}" \
  --lora_alpha "${QWEN27B_LORA_ALPHA:-32}" \
  --lora_dropout "${QWEN27B_LORA_DROPOUT:-0.05}" \
  --target_modules all-linear \
  --fp8_recipe blockwise \
  --fp8_format e4m3 \
  --fp8_param_gather true \
  --tensor_model_parallel_size 2 \
  --sequence_parallel true \
  --micro_batch_size 1 \
  --global_batch_size 2 \
  --num_train_epochs 1 \
  --max_length "${QWEN27B_MAX_LENGTH:-16384}" \
  --lr "${QWEN27B_LEARNING_RATE:-5e-5}" \
  --lr_warmup_fraction 0.05 \
  --min_lr 1e-6 \
  --recompute_granularity full \
  --recompute_method uniform \
  --recompute_num_layers 1 \
  --gradient_accumulation_fusion false \
  --linear_decoupled_in_proj true \
  --freeze_llm false \
  --freeze_vit true \
  --freeze_aligner true \
  --add_non_thinking_prefix true \
  --split_dataset_ratio 0 \
  --save_safetensors true \
  --save_steps "$SAVE_STEPS" \
  --save_total_limit 2 \
  --logging_steps "$LOGGING_STEPS" \
  --dataloader_num_workers 4 \
  --dataset_num_proc 4 \
  --attention_backend unfused \
  --mtp_num_layers 1 \
  --output_dir "$OUTPUT_PATH" \
  "${RESUME_ARGS[@]}"
