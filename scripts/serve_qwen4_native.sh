#!/usr/bin/env bash
set -euo pipefail

qwen4_model="${QWEN4_MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
qwen4_gpus="${QWEN4_GPUS:-0,1}"
qwen4_tensor_parallel="${QWEN4_TENSOR_PARALLEL_SIZE:-2}"
qwen4_port="${QWEN4_PORT:-8002}"

if ! command -v vllm >/dev/null 2>&1; then
  echo "vllm is not on PATH. Activate the pyenv environment first:" >&2
  echo "pyenv activate qwen4-vllm" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="$qwen4_gpus"
export VLLM_USE_RUST_FRONTEND=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600

vllm serve "$qwen4_model" \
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
