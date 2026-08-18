"""FastAPI service exposing the SkyPulse Copilot agent."""
from __future__ import annotations

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel

load_dotenv()

from . import data  # noqa: E402
from .agent import answer  # noqa: E402

app = FastAPI(title="SkyPulse Copilot", version="0.1.0",
              description="RAG + tool-use agent over satellite / climate tiles.")


class ChatIn(BaseModel):
    question: str


class ChatOut(BaseModel):
    answer: str
    tool_trace: list[dict]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "tiles": len(data.load_tiles()), "regions": len(data.load_climate())}


@app.get("/tiles")
def tiles() -> list[dict]:
    return data.load_tiles()


@app.get("/regions")
def regions() -> dict:
    return data.load_climate()


@app.post("/chat", response_model=ChatOut)
def chat(body: ChatIn) -> ChatOut:
    return ChatOut(**answer(body.question))
