#!/bin/bash
# Start the Foreman dashboard. The chat and the monitor also need Ollama running: ollama serve
cd "$(dirname "$0")" || exit 1                       # works from any folder
[ -f .venv/bin/activate ] && source .venv/bin/activate   # works even if you forgot to activate the venv
export OMP_NUM_THREADS=1 PYTHONPATH=.                # OpenMP crash fix + find the foreman package
exec python -m streamlit run app/dashboard.py "$@"
