"""Run the SkyPulse Copilot evaluation harness.

    python eval/run_eval.py

Scores each case on tool usage and answer correctness, then prints a scorecard.
Needs ANTHROPIC_API_KEY (the agent calls Claude). No key -> it says so and exits.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    load_dotenv()
    from skypulse_copilot import config
    key_env = {"anthropic": "ANTHROPIC_API_KEY", "openrouter": "OPENROUTER_API_KEY",
               "nvidia": "NVIDIA_API_KEY", "openai": "OPENAI_API_KEY"}.get(config.PROVIDER, "ANTHROPIC_API_KEY")
    if not os.getenv(key_env):
        print(f"{key_env} not set — the eval runs the live agent on provider '{config.PROVIDER}'. Set it and retry.")
        return 2

    print(f"Provider: {config.PROVIDER} · model: {config.MODEL}\n")
    from skypulse_copilot.agent import answer

    cases = yaml.safe_load((ROOT / "eval" / "cases.yaml").read_text(encoding="utf-8"))
    passed = tool_ok = ans_ok = 0

    # Normalize hyphens/underscores to spaces so region ids ("prince-edward-island")
    # satisfy space-separated expectations ("prince edward").
    def norm(s: str) -> str:
        return s.lower().replace("-", " ").replace("_", " ")

    print(f"Running {len(cases)} cases...\n")
    for c in cases:
        res = answer(c["question"])
        used = {s["tool"] for s in res["tool_trace"]}
        a = norm(res["answer"])

        tools_pass = set(c.get("expect_tools", [])).issubset(used)
        ans_pass = all(norm(sub) in a for sub in c.get("answer_contains", []))
        ok = tools_pass and ans_pass
        passed += ok; tool_ok += tools_pass; ans_ok += ans_pass

        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] {c['id']}")
        print(f"       tools={sorted(used)} (expected ⊇ {c.get('expect_tools', [])}) "
              f"{'ok' if tools_pass else 'MISS'}")
        print(f"       answer: {res['answer'][:120]}")
        if not ans_pass:
            print(f"       missing: {[s for s in c.get('answer_contains', []) if norm(s) not in a]}")
        print()

    n = len(cases)
    print("=" * 48)
    print(f"Accuracy (tools + answer): {passed}/{n} = {passed / n:.0%}")
    print(f"Tool-usage correct:        {tool_ok}/{n} = {tool_ok / n:.0%}")
    print(f"Answer-content correct:    {ans_ok}/{n} = {ans_ok / n:.0%}")
    return 0 if passed == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
