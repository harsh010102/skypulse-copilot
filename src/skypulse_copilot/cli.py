"""CLI: ask the Copilot one question.

    python -m skypulse_copilot.cli "Which region is most exposed to flooding, and why?"
"""
from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Ask SkyPulse Copilot a question.")
    ap.add_argument("question", nargs="+", help="Your question, in quotes")
    ap.add_argument("--trace", action="store_true", help="Print the tool-call trace")
    args = ap.parse_args()

    from .agent import answer  # imported here so --help works without an API key

    res = answer(" ".join(args.question))
    if args.trace:
        for step in res["tool_trace"]:
            print(f"  → {step['tool']}({step['input']})", file=sys.stderr)
    print(res["answer"])


if __name__ == "__main__":
    main()
