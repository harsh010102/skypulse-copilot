# Methodology

SkyPulse Copilot answers land-cover and climate-risk questions over a set of satellite
**tiles**. It builds on the MPI-SWS Satellite-Data-Augmentation pipeline (SkyPulse): Sentinel-2
scenes are ingested, cloud-masked, and classified into the eight land-cover classes, then
fused with per-region climate indicators.

## Tiles

Each tile is one analysis footprint (a bounding box) derived from a Sentinel-2 Level-2A scene.
A tile record carries: an id, a human name, its region and country, a centre lat/lon and bbox,
the acquisition date, the source scene id, cloud cover, the per-class land-cover breakdown, and
the dominant class. Land-cover classification reaches ~95% accuracy on validation tiles.

## Climate-risk indicators

Each **region** (a group of tiles) carries risk indicators on a 0–100 scale (higher = more
exposed): flood risk, drought index, wildfire risk, plus coastal-erosion rate (m/yr) and a
qualitative groundwater trend. These are fused from hydrological, meteorological, and terrain
inputs — the same kind of watershed and coastal-erosion analysis done for Prince Edward Island.

## How the Copilot uses tools

The agent decides which tools to call for a question:
- land-cover questions → `get_tile_landcover`, `search_tiles`
- climate-risk questions → `get_climate_risk`, `compare_regions`
- "how / why / what does X mean" questions → `retrieve_knowledge` (this knowledge base)

It grounds every numeric claim in a tool result rather than answering from memory, and it says
so when the data doesn't support an answer.

## Data caveat

The bundled tiles and indicators are **synthetic but realistic** samples for demonstration.
The pipeline, tools, and evaluation harness are real and run against whatever tile set you load.
