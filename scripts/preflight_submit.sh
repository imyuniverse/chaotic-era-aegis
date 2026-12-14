#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PLE_DIR="${PLE_DIR:-$(cd "${REPO_DIR}/../chaotic-era-ple/ple" && pwd)}"
ENV_FILE="${ENV_FILE:-${PLE_DIR}/local.env}"

echo "==> [1/4] Running AEGIS unit & protocol tests..."
cd "${REPO_DIR}"
uv run --python 3.12 --with openai==2.15.0 --with websockets==15.0.1 \
  --with pytest --with pytest-asyncio --with pyyaml --with matplotlib --with numpy \
  pytest -v tests/test_aegis_suite.py

echo "==> [2/4] Checking repository size (< 1 GiB limit)..."
du -sh "${REPO_DIR}"

echo "==> [3/4] Running official kit artifacts validation..."
cd "${PLE_DIR}"
uv run python -m kit artifacts "${REPO_DIR}"

echo "==> [4/4] Running full official kit check (--cancel-test)..."
if [[ -f "${ENV_FILE}" ]]; then
  uv run python -m kit check "${REPO_DIR}" --env-file "${ENV_FILE}" --cancel-test
else
  uv run python -m kit check "${REPO_DIR}" --cancel-test
fi

echo "==> Commit SHA for Kaggle submission:"
git -C "${REPO_DIR}" rev-parse HEAD
