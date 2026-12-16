#!/usr/bin/env bash
set -euo pipefail

# Qwen4's vLLM support is currently shipped in a dedicated image. Keeping the
# server in that image avoids changing the benchmark client's Python environment.
qwen4_model="${QWEN4_MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
qwen4_image="${QWEN4_VLLM_IMAGE:-vllm/vllm-openai:qwen4}"
qwen4_cache="${QWEN4_HF_CACHE:-${HOME}/.cache/huggingface}"
qwen4_gpus="${QWEN4_GPUS:-0,1}"
qwen4_tensor_parallel="${QWEN4_TENSOR_PARALLEL_SIZE:-2}"
qwen4_port="${QWEN4_PORT:-8002}"

mkdir -p "$qwen4_cache"

docker run --rm --gpus all --ipc=host \
  -p "127.0.0.1:${qwen4_port}:8000" \
  -v "${qwen4_cache}:/root/.cache/huggingface" \
  -e "CUDA_VISIBLE_DEVICES=${qwen4_gpus}" \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  "$qwen4_image" "$qwen4_model" \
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
  --host 0.0.0.0 \
  --port 8000
