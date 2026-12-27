#!/usr/bin/env bash
# Download Qwen2.5-3B-Instruct (Q4_K_M GGUF, ~2.0 GB) strictly after user confirmation.
# Never runs automatically inside the app.

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${PROJECT_ROOT}/models"
TARGET_FILE="${MODELS_DIR}/Qwen2.5-3B-Instruct-Q4_K_M.gguf"
MODEL_URL="https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf"

mkdir -p "${MODELS_DIR}"

echo "============================================================"
echo "  LocalCampus AI — Local GGUF Model Downloader"
echo "============================================================"
echo "Model       : Qwen2.5-3B-Instruct (quantized Q4_K_M)"
echo "Approx Size : ~2.0 GB (CPU-friendly for 16 GB RAM laptops)"
echo "Destination : ${TARGET_FILE}"
echo "Source URL  : ${MODEL_URL}"
echo "============================================================"

if [[ -f "${TARGET_FILE}" ]]; then
    SIZE_MB=$(du -m "${TARGET_FILE}" | cut -f1)
    echo "File already exists (${SIZE_MB} MB)."
    read -r -p "Re-download and overwrite? [y/N]: " REPLY
    if [[ ! "${REPLY}" =~ ^[Yy]$ ]]; then
        echo "Keeping existing model file."
        exit 0
    fi
fi

# Check free disk space (require at least 3 GB free)
FREE_KB=$(df -k "${MODELS_DIR}" | awk 'NR==2 {print $4}')
if [[ "${FREE_KB}" -lt 3145728 ]]; then
    echo "ERROR: Less than 3 GB of free disk space in ${MODELS_DIR}. Free up space and retry."
    exit 1
fi

read -r -p "Proceed with downloading ~2.0 GB now? [y/N]: " CONFIRM
if [[ ! "${CONFIRM}" =~ ^[Yy]$ ]]; then
    echo "Download cancelled."
    exit 0
fi

PART_FILE="${TARGET_FILE}.part"
echo "Downloading with resume, auto-retry & progress bar..."
if command -v curl >/dev/null 2>&1; then
    curl -L --fail --retry 10 --retry-delay 5 --retry-all-errors --continue-at - --progress-bar -o "${PART_FILE}" "${MODEL_URL}"
elif command -v wget >/dev/null 2>&1; then
    wget -c --tries=10 --show-progress -O "${PART_FILE}" "${MODEL_URL}"
else
    echo "ERROR: Neither curl nor wget is installed. Please install curl and retry."
    exit 1
fi
mv -f "${PART_FILE}" "${TARGET_FILE}"

FINAL_MB=$(du -m "${TARGET_FILE}" | cut -f1)
echo ""
echo "Download complete! Saved ${FINAL_MB} MB to:"
echo "  ${TARGET_FILE}"
echo ""
echo "You can now launch LocalCampus AI completely offline with:"
echo "  bash scripts/run.sh"
