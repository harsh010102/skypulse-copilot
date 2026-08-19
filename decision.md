# Decision Log — SkyPulse Copilot

Every meaningful design decision, with the reasoning and the trade-off accepted. Read alongside
[`flow.md`](./flow.md), which traces how a question moves through the code.

---

## 1. Product & scope

### D1 · A focused slice of SkyPulse, not a rebuild
**Decision.** SkyPulse Copilot answers *land-cover and climate-risk questions over satellite
tiles* — one clean, self-contained capability extracted from the broader MPI-SWS SkyPulse
platform (Sentinel ingestion, MinIO/Elasticsearch storage, multi-source fusion, conversational
agents).
**Why.** A portfolio project should be end-to-end and runnable in minutes, not a distributed
system. This slice still exercises the whole LLM-app stack — retrieval, tool use, an API, and
evaluation — while staying a single `pip install`.
**Trade-off.** No live Sentinel ingestion or object store; the tiles are bundled samples (D2).

### D2 · Synthetic-but-realistic bundled data
**Decision.** Ship `data/tiles.json` + `data/climate.json` (8 tiles, 5 regions) and a markdown
knowledge base, over regions from the real work (PEI, Saarland, Switzerland).
**Why.** It makes the repo runnable offline with zero credentials for everything except the LLM,
and makes the demo reproducible. The code is real; only the numbers are sample.
**Trade-off.** Not a live data feed — clearly flagged in the README and `methodology.md`.

---

## 2. Agent architecture

### D3 · LangGraph ReAct agent (`create_react_agent`)
**Decision.** Use LangGraph's prebuilt ReAct agent rather than a hand-written tool loop.
**Why.** The task is genuinely agentic — different questions need different tools in different
orders (look up a tile, search tiles, compare regions, retrieve a definition, or combine them).
`create_react_agent` gives a battle-tested plan→act→observe loop and a message list we can turn
into a tool trace for free. The user specified LangGraph as the stack.
**Trade-off.** A framework dependency; mitigated because the tools and data underneath are plain
Python and independently testable.

### D4 · Claude via `langchain-anthropic`, defaulting to `claude-opus-4-8`
**Decision.** `ChatAnthropic(model=…)`, model from `SKYPULSE_MODEL` (default `claude-opus-4-8`).
**Why.** `langchain-anthropic` is the Anthropic-native LangChain integration (it calls the
official `anthropic` SDK underneath), so it composes with LangGraph while staying on Claude —
not an OpenAI-compatible shim. Opus 4.8 is the most capable default; the env var lets a
cost-sensitive user drop to Sonnet/Haiku.
**Critical detail.** We pass **neither `temperature` nor a `budget_tokens` thinking config** —
Opus 4.8 rejects both with a 400. `ChatAnthropic` omits `temperature` when unset, so the default
path is safe.
**Pluggable providers.** `SKYPULSE_PROVIDER` selects the backend: `anthropic` (default) or any
OpenAI-compatible endpoint — `openrouter`, `nvidia` (NIM), `openai` — built via `ChatOpenAI`
with the right `base_url`. This lets the agent run on OpenRouter's free tier or NVIDIA's free
credits. **The one hard requirement is tool-calling support** — it's a ReAct agent, so a model
that can't call tools won't work.
**What we learned running it live on NVIDIA's free tier** (see `.github/workflows/`):
- The big models are unreliable here: `meta/llama-3.3-70b-instruct` **times out** (unresponsive),
  and `nvidia/llama-3.1-nemotron-70b` / `mistralai/mistral-small-24b` return **404** on the free
  account. `meta/llama-3.1-8b-instruct` responds in ~1 s and calls tools cleanly — it's the
  default for the live test. A `probe-nvidia.yml` matrix job checks any candidate in seconds.
- NIM cold-starts blow past the OpenAI client's 60 s default, so OpenAI-compatible providers get
  `timeout=180, max_retries=2`.
- The smaller NIM models reject an assistant turn with more than one tool call
  ("only supports single tool-calls at once"), so for OpenAI-compatible providers we bind tools
  with `parallel_tool_calls=False` and instruct the model to call one tool per step.
**Where.** `agent.py::_build_llm` / `build_agent`, `config.py::PROVIDER`,
`.github/workflows/live-test.yml`, `scripts/probe_nvidia.py`.

### D5 · Tools are deterministic and grounded; the LLM only orchestrates
**Decision.** Every tool (`get_tile_landcover`, `search_tiles`, `get_climate_risk`,
`compare_regions`, `retrieve_knowledge`) is a pure function over the sample data / knowledge
base. The system prompt tells the agent to ground every number in a tool result and to say so
when the data can't answer.
**Why.** It confines hallucination risk to *phrasing*, not *facts* — the numbers always come
from data. It also makes the eval meaningful (D8): we can assert which tool was called.
**Where.** `tools.py`, `agent.py::SYSTEM_PROMPT`.

### D6 · Tool docstrings are the tool spec
**Decision.** Each tool's behaviour, arguments, and *when to use it* live in its docstring; the
`@tool` decorator turns that into the schema the model sees.
**Why.** One source of truth, and prescriptive "use this when…" descriptions measurably improve
which tool the model reaches for.
**Where.** `tools.py`.

---

## 3. Retrieval (RAG)

### D7 · Chroma + local sentence-transformers embeddings
**Decision.** RAG over the markdown knowledge base uses a persistent **Chroma** collection with
**`sentence-transformers` (all-MiniLM-L6-v2)** embeddings, built lazily on first query and cached
on disk.
**Why.** Local embeddings mean RAG runs with **no embedding-API key** — the only credential the
whole app needs is the Claude key. Chroma persists the index so it's built once. Chunking is by
level-2 heading so each retrieved passage is a coherent unit with a citable source.
**Trade-off.** First run downloads the ~90 MB embedding model (pre-baked into the Docker image so
the container is offline-ready).
**Where.** `retriever.py`.

---

## 4. Interfaces & evaluation

### D8 · An evaluation harness that scores tools AND answers
**Decision.** `eval/cases.yaml` lists Q&A cases with `expect_tools` (subset that must be called)
and `answer_contains` (facts that must appear). `eval/run_eval.py` runs each through the live
agent and prints accuracy, tool-usage rate, and answer-content rate.
**Why.** "Proves eval" is half the point of the project — an LLM app without a scorer is a demo,
not engineering. Checking the *tool trace*, not just the text, catches an agent that gets the
right answer for the wrong reason (or from memory).
**Where.** `eval/`.

### D9 · FastAPI returns the tool trace, not just the answer
**Decision.** `POST /chat` returns `{answer, tool_trace}`; the trace is reconstructed from the
LangGraph message list.
**Why.** The trace is what makes the agent legible — it's what the hosted demo renders to show
the reasoning, and what the eval asserts on. Also expose `/tiles`, `/regions`, `/health`.
**Where.** `api.py`, `agent.py::_extract_trace`.

### D10 · Thin, dependency-light CLI
**Decision.** `python -m skypulse_copilot.cli "…" --trace` for a one-shot question.
**Why.** Fastest way to try the agent and to demo it in a terminal; `--help` works without an API
key (the agent import is deferred).
**Where.** `cli.py`.

---

## 5. Packaging & delivery

### D11 · `src/` layout + `pip install -e .`
**Decision.** Package under `src/skypulse_copilot`, installed editable; a `skypulse` console
script is exposed.
**Why.** Standard importable layout; keeps `data/`, `eval/`, and `docs/` clearly outside the
package.
**Where.** `pyproject.toml`.

### D12 · Docker image pre-downloads the embedding model
**Decision.** The Dockerfile runs a one-line `SentenceTransformer(...)` at build time.
**Why.** So the container builds its RAG index with no network at runtime — `docker compose up`
just works. A named volume persists the Chroma index across restarts.
**Where.** `Dockerfile`, `docker-compose.yml`.

### D13 · Hosted demo is a static page over the real sample data
**Decision.** The "live" artifact is a GitHub Pages page (`docs/index.html`) that loads the same
`tiles.json` / `climate.json`, runs the deterministic tools **in the browser**, and pairs each
example question with its tool trace and a written answer.
**Why.** A FastAPI + LLM backend can't be hosted for free without a key and a server. A static
demo is genuinely live, shareable, and honest: the tool calls execute on the real sample data;
the natural-language answer is the representative agent output (the full agent runs locally with
a key). This is what earns the desktop icon on the portfolio.
**Trade-off.** The hosted page doesn't call Claude live; the README's local/Docker path does.
**Where.** `docs/`.

---

## 6. Known limitations / next steps
- **No live Sentinel feed** — swap the bundled JSON for the SkyPulse ingestion output to go live.
- **Embeddings are local** — fine for a small corpus; a larger knowledge base would warrant a
  hosted vector DB.
- **Eval is small** — 6 cases; the harness is built to grow (add rows to `cases.yaml`).
- **Hosted demo is client-side** — to make the agent itself callable, deploy `api.py` on a host
  (Render/Fly/HF Spaces) with `ANTHROPIC_API_KEY` set.
