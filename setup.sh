#!/usr/bin/env bash
# Create a virtual environment and install dependencies.
# Usage:  ./setup.sh
set -euo pipefail

cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
VENV_DIR=".venv"

echo "==> Creating virtual environment in ${VENV_DIR}"
"${PYTHON}" -m venv "${VENV_DIR}"

echo "==> Installing dependencies"
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip
pip install -r requirements.txt

echo
echo "Setup complete."
echo
echo "Next steps:"
echo "  1. cp .env.example .env   then add your OPENAI_API_KEY"
echo "  2. source ${VENV_DIR}/bin/activate"
echo "  3. python main.py path/to/quiz-video.mp4"
