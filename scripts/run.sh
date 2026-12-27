#!/usr/bin/env bash
# Launch LocalCampus AI Streamlit dashboard locally.

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

# Prefer the local .venv created for Python 3.13
if [[ -f "${PROJECT_ROOT}/.venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${PROJECT_ROOT}/.venv/bin/activate"
fi

echo "Starting LocalCampus AI on http://localhost:8501 ..."
echo "Press Ctrl+C to stop."
exec streamlit run app.py --server.address 127.0.0.1 --server.port 8501
