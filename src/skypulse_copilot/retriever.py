"""Vector retrieval over the markdown knowledge base (data/knowledge/*.md).

Chroma persistent store + local sentence-transformers embeddings, so RAG runs fully offline
with no embedding-API key. The index is built lazily on first use and cached on disk.
"""
from __future__ import annotations

from functools import lru_cache

from . import config


def _chunk_markdown(text: str, source: str) -> list[dict]:
    """Split a markdown doc into chunks at level-2 headings; keep the H1 title as context."""
    lines = text.splitlines()
    title = next((ln[2:].strip() for ln in lines if ln.startswith("# ")), source)
    chunks, buf, heading = [], [], title
    for ln in lines:
        if ln.startswith("## "):
            if buf:
                chunks.append({"text": "\n".join(buf).strip(),
                               "source": f"{source} · {heading}"})
            heading, buf = ln[3:].strip(), [f"{title} — {ln[3:].strip()}"]
        else:
            buf.append(ln)
    if buf:
        chunks.append({"text": "\n".join(buf).strip(), "source": f"{source} · {heading}"})
    return [c for c in chunks if len(c["text"]) > 40]


@lru_cache(maxsize=1)
def _collection():
    import chromadb
    from chromadb.utils import embedding_functions

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=config.EMBED_MODEL)
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    col = client.get_or_create_collection("skypulse_knowledge", embedding_function=ef)
    if col.count() == 0:
        docs, ids, metas = [], [], []
        for md in sorted(config.KNOWLEDGE_DIR.glob("*.md")):
            for i, ch in enumerate(_chunk_markdown(md.read_text(encoding="utf-8"), md.stem)):
                docs.append(ch["text"]); metas.append({"source": ch["source"]})
                ids.append(f"{md.stem}-{i}")
        if docs:
            col.add(documents=docs, ids=ids, metadatas=metas)
    return col


def retrieve(query: str, k: int | None = None) -> list[dict]:
    """Return the top-k knowledge chunks for a query: [{text, source}]."""
    k = k or config.RETRIEVE_K
    res = _collection().query(query_texts=[query], n_results=k)
    out = []
    for text, meta in zip(res["documents"][0], res["metadatas"][0]):
        out.append({"text": text, "source": meta.get("source", "knowledge")})
    return out
