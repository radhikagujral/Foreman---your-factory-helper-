#!/bin/bash
# Start the Foreman dashboard (Ollama must be running: ollama serve)
export OMP_NUM_THREADS=1 PYTHONPATH=.
python -m streamlit run app/dashboard.py