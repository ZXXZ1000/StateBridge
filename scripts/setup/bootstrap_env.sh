#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"

python -m venv --system-site-packages "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip
python -m pip uninstall -y torch torchvision torchaudio transformers tokenizers huggingface_hub >/dev/null 2>&1 || true
python -m pip install -e "${ROOT_DIR}" --no-deps
python -m pip install --no-deps "peft>=0.13.0" "accelerate>=1.0.1" "bitsandbytes>=0.43.0"

echo "[bootstrap] ready venv=${VENV_DIR}"
