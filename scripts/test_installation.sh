#!/usr/bin/env bash
# Verify Python environment, packages, local model status, and automated tests.

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -f "${PROJECT_ROOT}/.venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${PROJECT_ROOT}/.venv/bin/activate"
fi

echo "=== LocalCampus AI Installation Check ==="
python3 --version
echo ""

python3 - <<'EOF'
import importlib
from pathlib import Path

packages = [
    ("streamlit", "streamlit"),
    ("PyMuPDF (pymupdf)", "pymupdf"),
    ("sentence-transformers", "sentence_transformers"),
    ("faiss-cpu", "faiss"),
    ("pandas", "pandas"),
    ("openpyxl", "openpyxl"),
    ("matplotlib", "matplotlib"),
    ("psutil", "psutil"),
    ("pytest", "pytest"),
    ("llama-cpp-python (optional if CLI used)", "llama_cpp"),
]

print("Checking Python packages:")
for label, mod in packages:
    try:
        importlib.import_module(mod)
        print(f"  [OK] {label}")
    except Exception as exc:
        print(f"  [MISSING] {label} ({exc.__class__.__name__})")

import config
from modules.local_llm import get_llm_status
info = get_llm_status()
print("\nLocal LLM diagnostics:")
for k, v in info.items():
    print(f"  {k}: {v}")

print("\nKey project files:")
for rel in [
    "app.py",
    "config.py",
    "evaluation/questions_template.csv",
    "research/university_scoring.csv",
    "research/university_scoring.xlsx",
    "reports/demo_pitch_script.md",
    "reports/top5_university_analysis.md",
]:
    exists = (Path(config.BASE_DIR) / rel).exists()
    print(f"  [{'OK' if exists else 'MISSING'}] {rel}")
EOF

echo ""
echo "Running pytest suite..."
pytest -v
