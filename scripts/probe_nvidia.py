"""Fast connectivity probe for NVIDIA NIM (integrate.api.nvidia.com).

Given SKYPULSE_MODEL + NVIDIA_API_KEY, checks two things with a short timeout:
  1. a plain chat completion responds at all, and
  2. the model will emit an OpenAI-style tool call (required by the agent).

Prints a one-line verdict per check so we can tell, in seconds, which models are
usable for the tool-using agent — instead of waiting out multi-minute agent runs.
"""
import os
import time

from openai import OpenAI

MODEL = os.environ["SKYPULSE_MODEL"]
client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ["NVIDIA_API_KEY"],
    timeout=45,
    max_retries=0,
)

print(f"MODEL: {MODEL}")

t = time.time()
try:
    r = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Reply with the single word: pong"}],
        max_tokens=16,
    )
    print(f"PLAIN OK ({time.time()-t:.1f}s): {r.choices[0].message.content!r}")
except Exception as e:  # noqa: BLE001 - we want the label whatever it is
    print(f"PLAIN ERR ({time.time()-t:.1f}s): {type(e).__name__}: {str(e)[:280]}")

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]
t = time.time()
try:
    r = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "What's the weather in Paris? Call the tool."}],
        tools=tools,
        tool_choice="auto",
        max_tokens=64,
    )
    tc = r.choices[0].message.tool_calls
    print(f"TOOL OK ({time.time()-t:.1f}s): tool_calls={tc}")
except Exception as e:  # noqa: BLE001
    print(f"TOOL ERR ({time.time()-t:.1f}s): {type(e).__name__}: {str(e)[:280]}")
