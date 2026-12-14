#!/usr/bin/env bash
set -euo pipefail

echo "==> [1/3] Installing Harbor 0.20.0 with websockets..."
uv tool install --force harbor==0.20.0 --with websockets
harbor --version

echo "==> [2/3] Checking Colima / Docker daemon..."
if ! docker info >/dev/null 2>&1; then
  echo "Starting Colima with 8 CPUs, 24 GiB RAM, 100 GiB disk..."
  colima start --cpu 8 --memory 24 --disk 100
else
  echo "Docker daemon is already running."
fi

echo "==> [3/3] Running local AEGIS test suite..."
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_DIR}"
uv run --python 3.12 --with openai==2.15.0 --with websockets==15.0.1 \
  --with pytest --with pytest-asyncio --with pyyaml --with matplotlib --with numpy \
  pytest -v tests/test_aegis_suite.py

echo "Environment setup complete!"
