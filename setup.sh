#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"
WITH_ZORK=0

for arg in "$@"; do
  if [[ "${arg}" == "--with-zork" ]]; then
    WITH_ZORK=1
  fi
done

echo "[setup] root=${ROOT_DIR}"
echo "[setup] creating virtual environment at ${VENV_DIR}"
python3 -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

echo "[setup] upgrading pip"
if ! python3 -m pip install --upgrade pip; then
  echo "[setup] pip upgrade skipped (offline or blocked network)."
fi

echo "[setup] installing core dependencies"
if ! python3 -m pip install -r "${ROOT_DIR}/requirements.txt"; then
  echo "[setup] core dependency install skipped (offline or blocked network)."
fi

if [[ "${WITH_ZORK}" -eq 1 ]]; then
  echo "[setup] installing optional zork dependencies"
  if ! python3 -m pip install -r "${ROOT_DIR}/requirements-zork.txt"; then
    echo "[setup] optional zork install failed; continuing."
    echo "[setup] you can still use toy/eval modes and transcript interact mode."
  fi
fi

mkdir -p "${ROOT_DIR}/data/arc/tasks"
echo "[setup] done."
echo "[setup] activate with: source ${VENV_DIR}/bin/activate"
echo "[setup] ARC task folder: ${ROOT_DIR}/data/arc/tasks"
