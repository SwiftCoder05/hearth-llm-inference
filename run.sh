#!/bin/bash
# Sets up on first run, then starts Hearth at http://127.0.0.1:8000
set -e
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/"; exit 1; }
if [ ! -d .venv ]; then
  uv venv .venv --python 3.11
  VIRTUAL_ENV=.venv uv pip install -r requirements.txt \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/metal --index-strategy unsafe-best-match
fi
.venv/bin/python -m tools.download
exec .venv/bin/python -m hearth.app
