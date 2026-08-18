# Climate-risk indicators

Each region carries five indicators. All scored 0–100 unless noted; higher = more exposed.

- **flood_risk** — likelihood and potential severity of inundation (riverine, coastal, or
  meltwater). Level buckets: low (<40), medium (40–65), high (>65).
- **drought_index** — water-stress exposure over the growing season. Higher means drier / more
  stressed.
- **wildfire_risk** — fire likelihood given fuel load, dryness, and terrain. Same low/medium/high buckets.
- **coastal_erosion_m_per_yr** — average shoreline retreat in metres per year (0 for inland regions).
- **groundwater_trend** — qualitative direction of the water table: `declining`, `stable`, or
  `n/a` where groundwater is not the relevant store (e.g. high Alps).

## Reading the indicators together

- **High flood + declining groundwater** (e.g. Prince Edward Island) is the "too much water at
  once, not enough over the year" pattern — surge and erosion events on top of a shrinking base store.
- **High flood in the Alps** is meltwater-driven and pairs with late-summer scarcity as snow_ice
  declines — the same glacier retreat shows up in the tile land cover.
- **A large wetland/water share** in a floodplain region lowers effective flood impact by buffering
  peak flows, even when the raw flood_risk score is high.

A question like "which region is most exposed to flooding, and why?" should combine the
`flood_risk` score with the land-cover context (wetland buffering, snow_ice, sealed urban surface).
