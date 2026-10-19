#!/usr/bin/env bash
# Builds the task sandbox image (swebench-sandbox:latest) that swegemma eval uses.
# Same Dockerfile as the scorer's sandbox; test wheels are streamed in by the harness at runtime.
set -euo pipefail
cd "$(dirname "$0")/.."
docker build -t swebench-sandbox:latest -f data/competition/docker/Dockerfile.sandbox data/competition/docker
