# SkyPulse Copilot 🛰️

A natural-language **RAG + tool-use agent** that answers land-cover and climate-risk questions
over satellite tiles. It's a self-contained slice of the **SkyPulse** Satellite-Data-Augmentation
work at **MPI-SWS** (Sentinel-2 ingestion, land-cover classification, climate fusion), turned
into an LLM app with a proper evaluation harness.

**Live demo:** https://harsh010102.github.io/skypulse-copilot/

```
"Which region is most exposed to flooding, and why?"
 → get_climate_risk(prince-edward-island) → retrieve_knowledge("flood buffering")
 → "Prince Edward Island (flood score 74). Its freshwater is rain/snow-fed with no
    reservoirs, so storm surge and a declining water table compound — no wetland buffer
    like the Rhine floodplain."
```

## What it does
- A **LangGraph** ReAct agent (Claude via `langchain-anthropic`) decides which tools to call.
- **Tools** run over the sample data: `get_tile_landcover`, `search_tiles`, `get_climate_risk`,
  `compare_regions`, and `retrieve_knowledge`.
- **RAG**: a **Chroma** vector store over a markdown knowledge base (class definitions,
  methodology, region notes), embedded locally with `sentence-transformers` — no embedding-API key.
- **FastAPI** service (`/chat`, `/tiles`, `/regions`, `/health`) and a **CLI**.
- An **evaluation harness** that scores each case on *tool usage* and *answer correctness*.
- **Docker** for a one-command run.

## Stack
Python · LangGraph · Anthropic (Claude) · Chroma + sentence-transformers · FastAPI · Docker.

## Quickstart
```bash
python -m venv .venv && . .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
cp .env.example .env      # add your ANTHROPIC_API_KEY

# ask a question
python -m skypulse_copilot.cli "What is the dominant land cover of tile PEI-01?" --trace

# or serve the API
uvicorn skypulse_copilot.api:app --reload
# POST /chat {"question": "Compare flood risk between prince-edward-island and saarland"}
```

### Docker
```bash
docker compose up --build      # serves on http://localhost:8000
```

### Evaluation
```bash
python eval/run_eval.py        # scores tool usage + answer correctness across eval/cases.yaml
```

## Layout
- `src/skypulse_copilot/` — `agent.py` (LangGraph + Claude), `tools.py`, `retriever.py` (Chroma RAG),
  `data.py`, `api.py` (FastAPI), `cli.py`, `config.py`
- `data/` — `tiles.json`, `climate.json`, `knowledge/*.md` (the RAG corpus)
- `eval/` — `cases.yaml` + `run_eval.py`
- `docs/` — the hosted demo page
- [`decision.md`](./decision.md) — every design decision with rationale
- [`flow.md`](./flow.md) — how a question flows through the code

## Data caveat
The bundled tiles and climate indicators are **synthetic but realistic** samples over regions from
the real work (Prince Edward Island, Saarland, Switzerland). The pipeline, tools, agent, and eval
are real and run against whatever tile set you load.

## Credits
Built by Harsh Parikh on the MPI-SWS / SkyPulse Satellite-Data-Augmentation project
(github.com/orgs/sky-pulse). Not affiliated with or endorsed by Armasuisse or MPI-SWS.
