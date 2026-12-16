# AGENTS.md — Working Guide for AI Agents

This repository (`trail-finder`) discovers unmapped mountain bike trails from aerial imagery and 1 m bare-earth LiDAR using a local Python pipeline and Antigravity Vision LLMs.

---

## Quick Commands

Always use the project virtual environment: `.\.venv\Scripts\python.exe`.

```powershell
# 1. Fetch and cache imagery, 1m LiDAR DEM, WA DNR hillshade, and OSM ways (requires network)
.\.venv\Scripts\python.exe run_pipeline.py --lat 48.692923 --lon -122.372765 --radius 1200 --name target_48_693 --fetch-only

# 2. Run local LiDAR SLRM, clear-cut detection, Stage-3 ridge pre-filter, and composite tiling (offline)
.\.venv\Scripts\python.exe run_pipeline.py --lat 48.692923 --lon -122.372765 --radius 1200 --name target_48_693

# 3. Rebuild GeoJSON, GPX, and interactive Leaflet report.html after writing/editing analysis_results.json
.\.venv\Scripts\python.exe run_pipeline.py --name target_48_693 --report-only

# 4. Optional: Run autonomous Tier-1 + Tier-2 analysis via Antigravity Python SDK
.\.venv\Scripts\python.exe run_pipeline.py --name target_48_693 --analyze-sdk --max-tier2 12
```

---

## Agent Workflow for Inspecting a New Target Area

When asked to scout a new `(lat, lon)` area:

1. **Fetch Data (`--fetch-only`):**
   - Downloads are cached under `data/<run_name>/`. Keep concurrency at `max_workers=2` for USGS endpoints (`USGSNAIPImagery`, `3DEPElevation`) to avoid HTTP 502 responses.
   - Verify `osm_ways.json` has non-zero ways before tiling; `fetch.py` uses official OSM v0.6 (`api.openstreetmap.org/api/0.6/map.json`) for small AOIs and falls back to Overpass for large AOIs.
2. **Process & Tile (Offline):**
   - Run `run_pipeline.py --name <run_name>` without `--fetch-only` to generate `aoi_overview.png`, `tiles/tile_rXcY_composite.png`, `tiles/tile_rXcY_naip_dnr.png`, `contact_sheets/sheet_XX.png`, and `tiles_index.json`.
   - Inspect `aoi_overview.png` first to orient yourself to clear-cuts, ridge lines, and mapped OSM networks.
3. **Tier-1 Triage (High Recall):**
   - Inspect `contact_sheets/sheet_01.png .. sheet_NN.png` (each cell shows `[Esri RGB | WA DNR Bare-Earth LiDAR Hillshade]` with Cyan = OSM roads, Green = named official trails, Magenta = unnamed OSM paths — likely rider-traced unmarked trails, and an `A1..C3` 3×3 grid).
   - Do **not** mask out or ignore Magenta unnamed OSM paths; treat them as a positive unmarked-trail signal and look for unmapped branches/extensions nearby.
   - You may delegate forested/lower-priority sheets in parallel to `research` subagents so 100% of tiles are covered.
4. **Tier-2 Deep Verification (High Precision):**
   - For every promoted tile, inspect BOTH `tiles/tile_rXcY_composite.png` (`Esri RGB | 2.5m SLRM | WA DNR LiDAR`) and `tiles/tile_rXcY_naip_dnr.png` (`USGS NAIP Alt-Year | Multi-Dir Hillshade + 10m/50m Contours`).
   - Apply PNW/Bellingham domain filters rigorously:
     - **Promote (`mtb_singletrack` / `probable_singletrack`):** Narrow (~0.5–1.5 m), sinuous, contour-crossing bench-cuts, stacked switchbacks, berms, road-to-road connectors, or clear-cut edge continuations entering timber.
     - **Tag as `old_grade_or_connector`:** Wider (~2–3 m) overgrown historic grades/spurs that riders commonly link into loops.
     - **Reject (`logging_road` / `skid_trail` / `creek`):** Wide fresh logging spurs absent in older NAIP/LiDAR; straight parallel fall-line yarding corridors radiating from landings; dendritic V-gully drainages; broad (~25–40 m) parallel Chuckanut Formation sandstone strata ribs.
5. **Write `data/<run_name>/analysis_results.json` & Rebuild Reports:**
   - Trace 2–6 normalized `[x, y]` points (`0..1` left-to-right, top-to-bottom within a single panel) for each candidate so `report.py` converts them accurately into WGS84 GeoJSON/GPX polylines and computes 1 m LiDAR **gradient profiles + MTB difficulty ratings** (Easy / Intermediate / Hard / Extremely Difficult) for all AI candidates and all OSM trails (both unnamed paths and named benchmark trails like `"BR"`).
   - Run `--report-only` and verify `candidates.geojson`, `candidates.gpx`, and `report.html` are updated.

---

## Codebase Conventions & Guardrails

- **Keep Dependencies Lightweight:** Do not add GDAL or heavy C-extension packages unless explicitly requested (current local Python on this machine is 32-bit Python 3.14; `numpy`, `pillow`, `requests`, `tifffile` install cleanly via wheels).
- **Coordinate Accuracy:** All bounding boxes in `geo.py` operate in EPSG:3857 and scale ground meters by `1 / cos(lat)` so tile dimensions, scale bars, and slope angles are physically accurate at ~48.7° N.
- **No Unsanctioned Scraping:** Only use public/open geospatial endpoints (USGS 3DEP, USGS NAIP, WA DNR GIS, Esri World Imagery export, OSM API). Do not automate scraping of gated/ToS-restricted trail maps or heatmaps.
- **Output Schema Contract (`analysis_results.json`):** Every candidate must include `id`, `tile_id`, `title`, `classification`, `confidence` (`0.0..1.0`), `in_clearcut`, `visible_in_lidar`, `visible_in_rgb`, `grid_cells`, `pixel_points_norm`, and `rationale`.

---

## Known Benchmark / Validation Areas

- `target_48_693` (`48.692923, -122.372765`, radius 1200 m): Initial Bellingham/Lookout-south test AOI with active clear-cuts and Chuckanut sandstone strata.
- `anderson_mtn` (`48.656922, -122.233192`, radius 1400 m): Wickersham / Anderson Mountain ground-truth validation area with known unmarked trails west of Hwy 9 / Park Road.
- `lake_whatcom_sw` (`48.697612, -122.320499`, radius 1200 m): SW Lake Whatcom hillside with known unmarked switchbacking singletrack under dense mature canopy (ideal LiDAR-only recall benchmark).
