"""Load and query the sample tile + climate data. Pure, deterministic — no LLM here."""
from __future__ import annotations

import json
import math
from functools import lru_cache

from . import config


@lru_cache(maxsize=1)
def load_tiles() -> list[dict]:
    with open(config.DATA_DIR / "tiles.json", encoding="utf-8") as f:
        return json.load(f)["tiles"]


@lru_cache(maxsize=1)
def load_climate() -> dict[str, dict]:
    with open(config.DATA_DIR / "climate.json", encoding="utf-8") as f:
        return json.load(f)["regions"]


def find_tile(ref: str) -> dict | None:
    """Look up a tile by exact id (case-insensitive) or by a substring of its name."""
    ref_l = ref.strip().lower()
    tiles = load_tiles()
    for t in tiles:
        if t["id"].lower() == ref_l:
            return t
    for t in tiles:
        if ref_l in t["name"].lower():
            return t
    return None


def tiles_in_region(region: str) -> list[dict]:
    r = region.strip().lower().replace(" ", "-")
    return [t for t in load_tiles() if t["region"].lower() == r]


def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def nearest_tile(lat: float, lon: float) -> dict:
    return min(load_tiles(), key=lambda t: _haversine(lat, lon, t["lat"], t["lon"]))


def region_names() -> list[str]:
    return sorted(load_climate().keys())
