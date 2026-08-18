"""Central configuration. Everything overridable by environment variable."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
KNOWLEDGE_DIR = DATA_DIR / "knowledge"
CHROMA_DIR = Path(os.getenv("SKYPULSE_CHROMA_DIR", str(ROOT / ".chroma")))

# LLM — default to the most capable model per Anthropic guidance; override for cost.
# Opus 4.8 rejects `temperature`/`budget_tokens`, so we never send them (see agent.py).
MODEL = os.getenv("SKYPULSE_MODEL", "claude-opus-4-8")
MAX_TOKENS = int(os.getenv("SKYPULSE_MAX_TOKENS", "2048"))

# Retriever
EMBED_MODEL = os.getenv("SKYPULSE_EMBED_MODEL", "all-MiniLM-L6-v2")
RETRIEVE_K = int(os.getenv("SKYPULSE_RETRIEVE_K", "4"))
