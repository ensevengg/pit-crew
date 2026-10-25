#!/usr/bin/env bash
# Serves a competition model on this laptop's 8 GB GPU through an OpenAI-compatible API
# at http://127.0.0.1:8000/v1, with the same 32k context and tool/reasoning parsers as the scorer.
# Fits only because tools/vllm_ple_offload keeps Gemma 4's per-layer embeddings in CPU RAM
# (needs --enforce-eager). Measured on E2B: 2.3 GiB weights on GPU, ~134k tokens of KV cache.
# --reasoning-config and --no-scheduler-reserve-full-isl match what adk_submission.VllmServer
# passes on the scorer; without --reasoning-config, thinking_budget requests are rejected.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${1:-gemma-4-e2b-it-qat-w4a16-ct}"  # any further arguments go to vllm serve

export VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OTEL_SDK_DISABLED=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec .venv/bin/vllm serve "data/models/$MODEL" \
  --served-model-name "$MODEL" \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.85 \
  --max-num-seqs 4 \
  --enforce-eager \
  --limit-mm-per-prompt '{"image":0,"audio":0}' \
  --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
  --reasoning-config '{"reasoning_start_str": "<|channel>", "reasoning_end_str": "<channel|>"}' \
  --no-scheduler-reserve-full-isl \
  "${@:2}"
