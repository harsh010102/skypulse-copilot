"""The SkyPulse Copilot agent: a LangGraph ReAct agent over the tools, driven by Claude.

We use langchain-anthropic's ChatAnthropic (which calls the official Anthropic SDK under the
hood). Model defaults to claude-opus-4-8; we deliberately pass neither `temperature` nor a
`budget_tokens` thinking config, both of which Opus 4.8 rejects with a 400.
"""
from __future__ import annotations

import os
from functools import lru_cache

from . import config
from .tools import TOOLS

# OpenAI-compatible providers: (base_url, api-key env var). The chosen model must support
# tool calling — this is a tool-using agent. NVIDIA NIM speaks the OpenAI protocol too, so it
# goes here (ChatOpenAI gives us a per-request timeout, which NIM cold-starts need).
_OPENAI_COMPAT = {
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "nvidia": ("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY"),
    "openai": (None, "OPENAI_API_KEY"),
}

SYSTEM_PROMPT = (
    "You are SkyPulse Copilot, a geospatial analyst that answers land-cover and climate-risk "
    "questions over a set of satellite tiles.\n\n"
    "Rules:\n"
    "- Decide which tools to call. Ground every number in a tool result; never invent tile "
    "ids, percentages, or risk scores.\n"
    "- For land-cover questions use get_tile_landcover / search_tiles; for risk use "
    "get_climate_risk / compare_regions; for definitions or 'why' use retrieve_knowledge.\n"
    "- When a question needs both a number and a reason (e.g. 'which region floods most and "
    "why'), combine a risk tool with retrieve_knowledge or land-cover context.\n"
    "- If the data doesn't support an answer, say so plainly rather than guessing.\n"
    "- Call exactly one tool per step. Never request more than one tool in the same turn; wait "
    "for each result before deciding the next call.\n"
    "- Be concise: lead with the answer, then a one- or two-sentence justification citing the "
    "tiles or regions you used."
)


def _build_llm():
    """Build the chat model for the configured provider (see config.PROVIDER)."""
    p = config.PROVIDER
    if p == "anthropic":
        from langchain_anthropic import ChatAnthropic
        # Opus 4.8 rejects temperature / budget_tokens, so we send neither.
        return ChatAnthropic(model=config.MODEL, max_tokens=config.MAX_TOKENS)
    if p in _OPENAI_COMPAT:  # OpenRouter / NVIDIA NIM / OpenAI
        from langchain_openai import ChatOpenAI
        base, key_env = _OPENAI_COMPAT[p]
        # Generous timeout: NVIDIA NIM (and other hosted) models can cold-start well past the
        # default 60s on the first call.
        return ChatOpenAI(model=config.MODEL, base_url=base, api_key=os.getenv(key_env),
                          temperature=0, max_tokens=config.MAX_TOKENS, timeout=180, max_retries=2)
    raise ValueError(f"Unknown SKYPULSE_PROVIDER={p!r} (anthropic | openrouter | nvidia | openai)")


@lru_cache(maxsize=1)
def build_agent():
    from langgraph.prebuilt import create_react_agent
    llm = _build_llm()
    model = llm
    if config.PROVIDER in _OPENAI_COMPAT:
        # NVIDIA NIM's smaller models reject an assistant turn with >1 tool call
        # ("only supports single tool-calls at once"). Bind tools with parallel calls
        # off so the ReAct loop always emits one at a time. (Harmless for OpenAI too.)
        try:
            model = llm.bind_tools(TOOLS, parallel_tool_calls=False)
        except TypeError:  # provider/model doesn't accept the flag — fall back to default
            model = llm
    return create_react_agent(model, TOOLS, prompt=SYSTEM_PROMPT)


def _extract_trace(messages) -> list[dict]:
    """Turn the LangGraph message list into a compact [{tool, input, output}] trace."""
    calls: dict[str, dict] = {}
    order: list[str] = []
    for m in messages:
        for tc in getattr(m, "tool_calls", None) or []:
            cid = tc.get("id") or f"{tc['name']}-{len(order)}"
            calls[cid] = {"tool": tc["name"], "input": tc.get("args", {}), "output": None}
            order.append(cid)
        if m.__class__.__name__ == "ToolMessage":
            cid = getattr(m, "tool_call_id", None)
            if cid in calls:
                calls[cid]["output"] = m.content
    return [calls[c] for c in order]


def answer(question: str) -> dict:
    """Answer a question. Returns {answer, tool_trace}."""
    result = build_agent().invoke({"messages": [("user", question)]})
    messages = result["messages"]
    final = ""
    for m in reversed(messages):
        if m.__class__.__name__ == "AIMessage" and isinstance(m.content, str) and m.content.strip():
            final = m.content.strip()
            break
        if m.__class__.__name__ == "AIMessage" and isinstance(m.content, list):
            texts = [b.get("text", "") for b in m.content if isinstance(b, dict) and b.get("type") == "text"]
            if any(texts):
                final = "".join(texts).strip()
                break
    return {"answer": final, "tool_trace": _extract_trace(messages)}
