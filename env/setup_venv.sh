#!/usr/bin/env bash
# Builds .venv (Python 3.12, to match the cp312 wheelhouse) with the competition stack:
# swegemma, adk-submission, adk-eval-core, google-adk, vLLM, transformers + their deps.
# Needs: data/wheelhouse/*.whl (kaggle datasets download metric/gemma-4-developer-agent-wheelhouse)
set -euo pipefail
cd "$(dirname "$0")/.."

WHEELHOUSE=data/wheelhouse
[ -n "$(ls "$WHEELHOUSE"/*.whl 2>/dev/null)" ] || { echo "No wheels in $WHEELHOUSE" >&2; exit 1; }

[ -x .venv/bin/python ] || uv venv --python 3.12 .venv

uv pip install --python .venv/bin/python \
  --find-links "$WHEELHOUSE" \
  --overrides env/overrides.txt \
  "$WHEELHOUSE"/*.whl \
  -r env/requirements.txt

# The starter notebook deletes these .pth hooks because they break imports.
find .venv/lib/python3.12/site-packages -maxdepth 1 -name '*cutlass*.pth' -delete

# Local-only vLLM plugin so Gemma 4 E-models fit on an 8 GB GPU (see scripts/serve_local.sh).
uv pip install --python .venv/bin/python -e tools/vllm_ple_offload
