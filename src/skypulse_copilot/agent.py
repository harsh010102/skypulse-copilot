"""The SkyPulse Copilot agent: a LangGraph ReAct agent over the tools, driven by Claude.

We use langchain-anthropic's ChatAnthropic (which calls the official Anthropic SDK under the
hood). Model defaults to claude-opus-4-8; we deliberately pass neither `temperature` nor a
`budget_tokens` thinking config, both of which Opus 4.8 rejects with a 400.
"""
from __future__ import annotations

from functools import lru_cache

from . import config
from .tools import TOOLS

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
    "- Be concise: lead with the answer, then a one- or two-sentence justification citing the "
    "tiles or regions you used."
)


@lru_cache(maxsize=1)
def build_agent():
    from langchain_anthropic import ChatAnthropic
    from langgraph.prebuilt import create_react_agent

    llm = ChatAnthropic(model=config.MODEL, max_tokens=config.MAX_TOKENS)
    return create_react_agent(llm, TOOLS, prompt=SYSTEM_PROMPT)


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
