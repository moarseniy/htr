#!/usr/bin/env bash
set -euo pipefail

qwen4_model="${QWEN4_MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
qwen4_venv="${QWEN4_VLLM_VENV_DIR:-.venv-vllm-qwen4}"
qwen4_gpus="${QWEN4_GPUS:-0,1}"
qwen4_tensor_parallel="${QWEN4_TENSOR_PARALLEL_SIZE:-2}"
qwen4_port="${QWEN4_PORT:-8002}"
qwen4_executable="${qwen4_venv}/bin/vllm"

if [[ ! -x "$qwen4_executable" ]]; then
  echo "vLLM executable not found: $qwen4_executable" >&2
  echo "Install requirements-vllm-qwen4.txt into this venv first." >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="$qwen4_gpus"
export VLLM_USE_RUST_FRONTEND=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600

"$qwen4_executable" serve "$qwen4_model" \
  --served-model-name "$qwen4_model" \
  --tensor-parallel-size "$qwen4_tensor_parallel" \
  --trust-remote-code \
  --enable-prefix-caching \
  --max-model-len auto \
  --gpu-memory-utilization 0.85 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --reasoning-parser qwen4 \
  --host 127.0.0.1 \
  --port "$qwen4_port"
