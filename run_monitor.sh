#!/bin/bash
# Start the monitor: scans every machine every 60 seconds. Needs Ollama running: ollama serve
cd "$(dirname "$0")" || exit 1
[ -f .venv/bin/activate ] && source .venv/bin/activate
export OMP_NUM_THREADS=1 PYTHONPATH=.
exec python -m foreman.monitor --every "${1:-60}"
