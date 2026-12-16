# Trail Finder — System Architecture

A local-first geospatial + LiDAR + Vision LLM pipeline for discovering **unmapped mountain bike singletrack trails** in forested and clear-cut Pacific Northwest terrain (calibrated on Bellingham / Whatcom County, WA).

---

## 1. Core Design Principle: Coarse-to-Fine Funnel

Singletrack trails are 0.5–1.5 m wide. Scanning whole mountain ranges directly with Vision LLMs is too slow and noisy, while pure computer vision struggles to distinguish MTB singletrack from logging skid trails, decommissioned spurs, creeks, and tilted sedimentary bedrock ridges (e.g., Bellingham's Chuckanut Formation).

This pipeline narrows the problem in **five stages**, combining free public multi-modal data (high-res multi-date RGB + 1 m bare-earth LiDAR) with fast local pre-filtering and two-tier Vision LLM verification:

```text
[Stage 1: Data Acquisition & Cache]  fetch.py
   ├── Esri World Imagery (0.6 m/px RGB — recent clear-cuts & tread)
   ├── USGS NAIP RGB + False-Color IR (alternate year — spots fresh harvests/trails)
   ├── USGS 3DEP 1 m Bare-Earth LiDAR DEM (Float32 GeoTIFF, WA_Western_North_2016)
   ├── WA DNR Native Bare-Earth LiDAR Hillshade (crispest under-canopy bench-cuts)
   └── OpenStreetMap v0.6 / Overpass API (3-tier split: Cyan roads, Green named trails, Magenta unnamed paths)
            │
            ▼
[Stage 2: Pure-NumPy Terrain & Clear-Cut Processing]  lidar_proc.py
   ├── Tight High-Pass SLRM (2.5 m Gaussian subtract — cancels ~30-40 m bedrock folds)
   ├── 4-Azimuth Multi-Directional Hillshade + 10 m / 50 m Elevation Contours
   ├── Clear-Cut / Open-Canopy Mask (Esri RGB + NAIP CIR pseudo-NDVI, excluding flat water <1.5° slope)
   └── Buffered OSM Exclusion Mask (~18 m radius on roads & named trails; unnamed paths stay unmasked!)
            │
            ▼
[Stage 3: Local Pre-Filter & Composite Tiling]  lidar_proc.py + tiler.py
   ├── Hessian Curvilinear Anisotropy Score (|λ1| - 1.5|λ2| on SLRM outside OSM buffer)
   ├── Overlapping 480 m × 480 m Tiles (~80 m overlap, 3×3 A1..C3 subgrid + 100 m scale bar)
   ├── Primary 3-Panel Composite: [Esri RGB | Tight 2.5 m SLRM | WA DNR LiDAR Hillshade]
   ├── Supplementary 2-Panel: [USGS NAIP Alt-Year RGB | Multi-Dir Hillshade + Contours]
   └── Tier-1 2×2 Contact Sheets (ranked by Stage-3 priority score)
            │
            ▼
[Stage 4: Two-Tier Antigravity Vision LLM Analysis]  analyze.py
   ├── Tier 1 (High-Recall Triage): Scans 2×2 contact sheets (4×–9× fewer calls)
   └── Tier 2 (Deep Verification): Inspects full 3-panel + NAIP/Contour supplementary
       images to separate MTB singletrack from skid trails, fresh logging spurs,
       V-gully creeks, and bedrock strata; emits normalized trace coordinates
            │
            ▼
[Stage 5: Geospatial Post-Processing, Gradient Profiling & Review UI]  report.py
   ├── Pixel/Grid → WGS84 coordinate projection & spatial clustering (240 m radius)
   ├── 1 m LiDAR Gradient Profiler (5 m bilinear DEM sampling, avg grade, steepest 30 m pitch, PNW MTB difficulty rating, inline color-coded SVG elevation chart for AI traces + all unnamed/named OSM trails)
   ├── GeoJSON export (QGIS / CalTopo) & GPX export (Gaia GPS / OnX / phone)
   └── Self-contained Leaflet map viewer (report.html) with opacity-blended rasters & tabs
```

---

## 2. Key Lessons Learned From Bellingham Calibration

1. **Bare-Earth LiDAR Beats RGB-Only — Even Outside Clear-Cuts:**
   - WA DNR Bare-Earth LiDAR Hillshade (`gis.dnr.wa.gov/site1/rest/services/Public_Geology/Lidar_Hillshade`) and USGS 3DEP 1 m DEM penetrate 100% closed Douglas-fir canopy, exposing hidden switchbacks and road-to-road connectors completely invisible in RGB.
2. **Tight High-Pass SLRM (`σ = 2.5 m`) Is Critical on Chuckanut Bedrock:**
   - Broad SLRM kernels (`σ ≥ 10 m`) amplify natural ~30–40 m parallel sandstone strata ribs into saturated black/white bands that obscure 1 m trail cuts. Tightening the high-pass filter to `2.5 m` removes bedrock folds while keeping bench-cuts sharp.
3. **Multi-Date RGB Diffing Catches Fresh Logging Spurs:**
   - Comparing recent Esri World Imagery against older USGS NAIP + 2016 LiDAR instantly reveals whether a curving clear-cut dirt line is a brand-new logging road built after the NAIP flight vs. a pre-existing or narrow singletrack tread.
4. **Zero-GDAL Windows Portability:**
   - By pulling Float32 GeoTIFFs via ArcGIS REST `exportImage` (parsed with `tifffile`) and running separable Gaussian blur, Hessian eigenvalues, and hillshades in pure `numpy` + `Pillow`, the entire pipeline installs in <2 seconds with zero native GDAL build pain.

---

## 3. Scaling Path With a Local RTX 5080 GPU

The current CPU pipeline processes a 2.4 km × 2.4 km (5.8 km²) AOI in ~25 seconds. To scale to county-wide scans (hundreds of km² across Whatcom/Skagit):

- **Stage 3 GPU Drop-In:** Replace or augment the Hessian ridge score in `lidar_proc.py` with a lightweight PyTorch/ONNX segmentation model (e.g., SegFormer-B0 or U-Net trained on WA DNR LiDAR + known OSM trails as positive labels) running on the RTX 5080 at hundreds of tiles/sec.
- **Tier-1 Local VLM Triage:** Point Tier 1 at a local OpenAI-compatible vision endpoint (e.g., Qwen2.5-VL / Gemma 3 vision via Ollama/vLLM on the 5080) to filter 95% of tiles at zero cloud token cost, reserving Antigravity LLMs for Tier-2 deep verification on the top ~5% candidates.
- **Feedback Loop:** Use the `report.html` review results (confirmed singletrack vs. rejected skid/strata false positives) as visual few-shot examples in `analyze.py` and training chips for the local GPU model.

---

## 4. Directory & Data Layout

```text
trail-finder/
├── run_pipeline.py     # Main CLI entrypoint
├── geo.py              # WGS84 <-> EPSG:3857 math with cos(lat) ground scaling
├── fetch.py            # Cached fetchers: Esri, NAIP RGB/CIR, 3DEP DEM, WA DNR, OSM
├── lidar_proc.py       # Pure-NumPy SLRM, hillshade, contours, clear-cut mask, Hessian filter
├── tiler.py            # Overlapping tiles, 3-panel composites, Tier-1 contact sheets
├── analyze.py          # Tier-1/Tier-2 prompts, JSON schema, Antigravity Python SDK runner
├── report.py           # Coordinate back-projection, clustering, GeoJSON/GPX/Leaflet HTML
├── requirements.txt    # Minimal dependencies (numpy, pillow, requests, tifffile)
├── ARCHITECTURE.md     # This document
├── AGENTS.md           # Operating instructions for AI agents working in this repo
└── data/<run_name>/    # Per-AOI cached rasters, tiles, analysis_results.json, and reports
```
