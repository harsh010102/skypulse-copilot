"""Central configuration. Everything overridable by environment variable."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
KNOWLEDGE_DIR = DATA_DIR / "knowledge"
CHROMA_DIR = Path(os.getenv("SKYPULSE_CHROMA_DIR", str(ROOT / ".chroma")))

# LLM provider. The agent is a ReAct/tool-using agent, so whatever model you pick MUST
# support tool (function) calling. Providers:
#   anthropic  — Claude, needs ANTHROPIC_API_KEY (default)
#   openrouter — OpenAI-compatible, needs OPENROUTER_API_KEY (has a free tier; pick a
#                tool-calling model, e.g. a Llama-3.3 / gpt-oss variant)
#   nvidia     — NVIDIA NIM (build.nvidia.com), OpenAI-compatible, needs NVIDIA_API_KEY
#                (free personal credits; Llama-3.1/3.3 and Nemotron support tools)
#   openai     — OpenAI, needs OPENAI_API_KEY
PROVIDER = os.getenv("SKYPULSE_PROVIDER", "anthropic").lower()

_DEFAULT_MODEL = {
    "anthropic": "claude-opus-4-8",
    "openrouter": "meta-llama/llama-3.3-70b-instruct",
    "nvidia": "meta/llama-3.3-70b-instruct",
    "openai": "gpt-4o-mini",
}
MODEL = os.getenv("SKYPULSE_MODEL") or _DEFAULT_MODEL.get(PROVIDER, "claude-opus-4-8")
MAX_TOKENS = int(os.getenv("SKYPULSE_MAX_TOKENS", "2048"))

# Retriever
EMBED_MODEL = os.getenv("SKYPULSE_EMBED_MODEL", "all-MiniLM-L6-v2")
RETRIEVE_K = int(os.getenv("SKYPULSE_RETRIEVE_K", "4"))
