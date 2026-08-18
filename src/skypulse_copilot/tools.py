"""The tools the agent can call. Each is deterministic and grounded in the sample data /
knowledge base — the LLM decides which to call and how to combine them."""
from __future__ import annotations

import json

from langchain_core.tools import tool

from . import data, retriever


@tool
def get_tile_landcover(tile: str) -> str:
    """Get the land-cover breakdown for one satellite tile.

    `tile` is a tile id (e.g. "PEI-01") or part of a tile name (e.g. "Charlottetown").
    Returns the per-class percentages, the dominant class, region, date, and cloud cover.
    """
    t = data.find_tile(tile)
    if not t:
        return f"No tile matching '{tile}'. Known ids: {[x['id'] for x in data.load_tiles()]}"
    return json.dumps({
        "id": t["id"], "name": t["name"], "region": t["region"], "country": t["country"],
        "date": t["date"], "cloud_cover_pct": t["cloud_cover_pct"],
        "dominant_class": t["dominant_class"], "land_cover_pct": t["land_cover"],
    })


@tool
def search_tiles(land_cover_class: str = "", region: str = "", min_pct: float = 0.0) -> str:
    """Find tiles matching a land-cover class and/or region.

    - `land_cover_class`: one of water, forest, cropland, grassland, urban, wetland, barren, snow_ice.
    - `region`: e.g. prince-edward-island, saarland, swiss-plateau, swiss-alps, rhine-valley.
    - `min_pct`: only return tiles where the class covers at least this percentage.
    Returns matching tiles with that class's percentage, sorted high to low.
    """
    cls = land_cover_class.strip().lower()
    hits = []
    for t in data.load_tiles():
        if region and t["region"].lower() != region.strip().lower().replace(" ", "-"):
            continue
        pct = t["land_cover"].get(cls, 0) if cls else max(t["land_cover"].values())
        if cls and pct < min_pct:
            continue
        hits.append({"id": t["id"], "name": t["name"], "region": t["region"],
                     "pct": pct, "dominant_class": t["dominant_class"]})
    hits.sort(key=lambda h: h["pct"], reverse=True)
    return json.dumps(hits or {"note": "no tiles matched"})


@tool
def get_climate_risk(region: str) -> str:
    """Get the climate-risk indicators for a region (flood, drought, wildfire, coastal erosion,
    groundwater trend). `region` e.g. prince-edward-island, saarland, swiss-alps, rhine-valley."""
    r = region.strip().lower().replace(" ", "-")
    rec = data.load_climate().get(r)
    if not rec:
        return f"No region '{region}'. Known: {data.region_names()}"
    return json.dumps(rec)


@tool
def compare_regions(region_a: str, region_b: str, metric: str = "flood_risk") -> str:
    """Compare two regions on one climate metric.

    `metric`: flood_risk, drought_index, wildfire_risk, coastal_erosion_m_per_yr, or groundwater_trend.
    Returns both values and which region is more exposed.
    """
    clim = data.load_climate()
    ra = clim.get(region_a.strip().lower().replace(" ", "-"))
    rb = clim.get(region_b.strip().lower().replace(" ", "-"))
    if not ra or not rb:
        return f"Unknown region(s). Known: {data.region_names()}"

    def val(rec):
        m = rec.get(metric)
        return m["score"] if isinstance(m, dict) and "score" in m else m

    va, vb = val(ra), val(rb)
    result = {"metric": metric, region_a: va, region_b: vb}
    if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
        result["more_exposed"] = region_a if va > vb else region_b if vb > va else "tie"
    return json.dumps(result)


@tool
def retrieve_knowledge(query: str) -> str:
    """Search the SkyPulse knowledge base (land-cover class definitions, methodology, region
    descriptions, how to read climate-risk indicators). Use for 'what does X mean', 'how is Y
    computed', or to add context to a numeric answer. Returns the most relevant passages."""
    chunks = retriever.retrieve(query)
    return "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks) or "no matches"


TOOLS = [get_tile_landcover, search_tiles, get_climate_risk, compare_regions, retrieve_knowledge]
