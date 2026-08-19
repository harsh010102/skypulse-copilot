# Execution Flow — SkyPulse Copilot

How a question travels through the code. Read with [`decision.md`](./decision.md) for *why*.

---

## 1. Entry points

| Entry point | Command | What it does |
|---|---|---|
| **CLI** | `python -m skypulse_copilot.cli "<q>" [--trace]` | One question → printed answer (+ trace) |
| **API** | `uvicorn skypulse_copilot.api:app` | `POST /chat`, `GET /tiles` / `/regions` / `/health` |
| **Docker** | `docker compose up --build` | Builds the image (pre-downloads embed model) and serves the API on :8000 |
| **Eval** | `python eval/run_eval.py` | Runs the agent over `eval/cases.yaml`, scores tools + answers |
| **Demo** (read-only) | `docs/index.html` (GitHub Pages) | Runs the tools in-browser over the sample data |

All entry points call `load_dotenv()` first so `ANTHROPIC_API_KEY` is picked up.

---

## 2. Answering one question — `agent.answer()`

```
answer(question)                                   # agent.py
│
├─ build_agent()   (cached)                        # agent.py
│    ├─ _build_llm() picks the provider (D4):      # config.PROVIDER
│    │    ├─ anthropic → ChatAnthropic(model,      # langchain-anthropic → Anthropic SDK
│    │    │                max_tokens)             #   (no temperature / no budget_tokens — D4)
│    │    └─ openrouter/nvidia/openai →            # OpenAI-compatible via ChatOpenAI
│    │         ChatOpenAI(model, base_url,         #   timeout=180, max_retries=2 (NIM cold-start)
│    │                    api_key)
│    ├─ (OpenAI-compat) llm.bind_tools(            # parallel_tool_calls=False —
│    │        TOOLS, parallel_tool_calls=False)    #   NIM allows only one tool call per turn
│    └─ create_react_agent(model, TOOLS,           # langgraph.prebuilt
│                          prompt=SYSTEM_PROMPT)
│
├─ agent.invoke({"messages": [("user", question)]})
│    │   ReAct loop on Anthropic's side:
│    │   Claude reads SYSTEM_PROMPT + question → emits tool_calls
│    │        │
│    │        ├─ get_tile_landcover(tile)      ── data.find_tile()            # tools.py → data.py
│    │        ├─ search_tiles(class, region…)  ── data.load_tiles()
│    │        ├─ get_climate_risk(region)      ── data.load_climate()
│    │        ├─ compare_regions(a, b, metric) ── data.load_climate()
│    │        └─ retrieve_knowledge(query)     ── retriever.retrieve()        # Chroma + MiniLM
│    │   tool results go back to Claude → it may call more tools → final text
│    └─ returns {"messages": [...]}             # Human, AI(tool_calls), Tool, …, AI(text)
│
├─ final answer  = last AIMessage text block
└─ tool_trace    = _extract_trace(messages)     # [{tool, input, output}] in call order
```

**The Scout of this app is Claude itself** — it plans which tools to call. The tools are
deterministic; the LLM only orchestrates and phrases (D5).

---

## 3. RAG path — `retriever.retrieve()`

```
retrieve(query, k)                                 # retriever.py
│
└─ _collection()   (cached)
     ├─ chromadb.PersistentClient(config.CHROMA_DIR)
     ├─ SentenceTransformerEmbeddingFunction(all-MiniLM-L6-v2)   # local, no API key
     └─ if empty:  read data/knowledge/*.md
                    _chunk_markdown()  → chunks split at "## " headings, source = "file · heading"
                    col.add(docs, ids, metadatas)
     → col.query(query_texts=[query], n_results=k)
       → [{text, source}]   (source is cited back in the tool output)
```

Built once, persisted on disk; every later call is a vector query.

---

## 4. Data lookups — `data.py`

Pure, `lru_cache`d loaders over the two JSON files, plus helpers:
`find_tile(id-or-name)`, `tiles_in_region(region)`, `nearest_tile(lat, lon)` (haversine),
`region_names()`. No LLM, no I/O beyond the initial file read.

---

## 5. API surface — `api.py`

```
POST /chat  {question}      → agent.answer()          → {answer, tool_trace}
GET  /tiles                 → data.load_tiles()
GET  /regions               → data.load_climate()
GET  /health                → {status, #tiles, #regions}
```

---

## 6. Evaluation — `eval/run_eval.py`

```
load cases.yaml
for each case:
    res = agent.answer(question)
    used   = {step.tool for step in res.tool_trace}
    tools_pass  = expect_tools ⊆ used            # right tool(s) called
    answer_pass = all(sub in answer.lower())     # right facts present
    case_pass   = tools_pass and answer_pass
print accuracy, tool-usage rate, answer-content rate
```

Scoring the **trace**, not just the text, is what makes the eval catch "right answer, wrong
reason" (D8).

---

## 7. Hosted demo — `docs/index.html`

Static GitHub Pages page (read-only). Loads `tiles.json` + `climate.json`, reimplements the
deterministic tools in JS, and for each example question shows: the **tool calls executing on the
real sample data** + a written natural-language answer (the representative agent output). The
full LLM agent runs locally via the CLI/API with a key (D13).

---

## 8. File-responsibility map

| File | Responsibility |
|------|----------------|
| `agent.py` | Build the LangGraph agent (Claude + tools + system prompt); `answer()`; trace extraction |
| `tools.py` | The 5 LangChain tools the agent can call |
| `retriever.py` | Chroma vector store over the knowledge base (build + query) |
| `data.py` | Load/query `tiles.json` + `climate.json` (deterministic) |
| `config.py` | Env-driven config (model, paths, embed model, k) |
| `api.py` | FastAPI service |
| `cli.py` | One-shot CLI |
| `data/*.json` · `data/knowledge/*.md` | Sample tiles/regions + RAG corpus |
| `eval/cases.yaml` · `eval/run_eval.py` | Test cases + scorer |
| `docs/` | Hosted static demo |
| `Dockerfile` · `docker-compose.yml` | Container (pre-downloads embed model; persistent Chroma volume) |
