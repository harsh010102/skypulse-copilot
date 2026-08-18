# Land-cover classes

SkyPulse Copilot classifies each satellite tile into eight land-cover classes. A tile's
`land_cover` field gives the percentage of the tile area in each class; percentages sum to
roughly 100. The `dominant_class` is the single largest class.

- **water** — open water: lakes, rivers, coastal sea, reservoirs. Detected from the near-infrared / green (NDWI) contrast.
- **forest** — closed and open tree canopy, coniferous or broadleaf.
- **cropland** — cultivated and managed agricultural land, including bare fields between rotations.
- **grassland** — pasture, meadow, and semi-natural grass; distinct from cropland by seasonal signal.
- **urban** — built-up: buildings, roads, sealed surfaces.
- **wetland** — marsh, bog, fen, and periodically inundated vegetation; a transitional water/vegetation signature.
- **barren** — rock, scree, bare soil, and sparsely vegetated high-altitude or arid terrain.
- **snow_ice** — persistent snow, glacier, and ice.

## Notes on interpretation

- A high **water + wetland** share on a floodplain tile is a flood-buffering signal, not a hazard by itself.
- **snow_ice** shrinking year-on-year in an Alpine tile is a meltwater and late-season-scarcity signal (see climate risk).
- **urban** share is the sealed-surface proxy used for runoff and heat estimates.
