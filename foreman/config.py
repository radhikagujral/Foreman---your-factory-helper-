import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")   # works from any folder (Claude Desktop, scripts in evals/)
DATA = ROOT / "data"
DOCS = DATA / "docs"
DB_PATH = DATA / "foreman.db"
CHROMA_PATH = DATA / "chroma"
MODELS = ROOT / "models"
# Defaults = a local Ollama, so a fresh clone without a .env file still starts.
LLM_MODEL = os.getenv("LLM_MODEL") or "gemma4:e4b"
LLM_BASE_URL = os.getenv("LLM_BASE_URL") or "http://localhost:11434/v1"
