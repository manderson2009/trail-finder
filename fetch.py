"""Fetch and cache free aerial imagery, 3DEP/WA DNR LiDAR, and OSM trails/roads."""
from __future__ import annotations

import io
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
import tifffile
from PIL import Image

from geo import BBox3857

USER_AGENT = "TrailFinderLocal/0.1 (Whatcom MTB Geospatial Prototype)"

ESRI_WORLD_IMAGERY = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export"
USGS_NAIP = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"
USGS_NAIP_PLUS = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer/exportImage"
USGS_3DEP = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
WA_DNR_HILLSHADE = "https://gis.dnr.wa.gov/site1/rest/services/Public_Geology/Lidar_Hillshade/MapServer/export"
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]


def _make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept": "*/*"})
    return s


def _get_with_retries(session: requests.Session, url: str, params: dict, timeout: int = 45, retries: int = 3) -> bytes:
    last_err = None
    for attempt in range(retries):
        try:
            r = session.get(url, params=params, timeout=timeout)
            if r.status_code == 200 and len(r.content) > 500:
                ctype = r.headers.get("Content-Type", "")
                if "json" in ctype or "html" in ctype:
                    raise RuntimeError(f"Unexpected content-type {ctype}: {r.text[:250]}")
                return r.content
            last_err = RuntimeError(f"HTTP {r.status_code} ({len(r.content)} bytes): {r.text[:200]}")
        except Exception as e:
            last_err = e
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed fetching {url}: {last_err}")


def fetch_tiled_image(
    url: str,
    bbox: BBox3857,
    total_size: int,
    grid_n: int,
    extra_params: dict,
    out_path: Path,
    force: bool = False,
    max_workers: int = 2,
    fallback_url: Optional[str] = None,
) -> Path:
    """Fetch a high-res mosaic in `grid_n x grid_n` chunks and save as PNG."""
    if out_path.exists() and not force:
        print(f"  [cache] {out_path.name}")
        return out_path

    chunk_px = total_size // grid_n
    full_img = Image.new("RGB", (chunk_px * grid_n, chunk_px * grid_n))
    session = _make_session()

    def fetch_cell(row: int, col: int) -> Tuple[int, int, Image.Image]:
        sub = bbox.sub_bbox(col / grid_n, row / grid_n, (col + 1) / grid_n, (row + 1) / grid_n)
        params = {
            "bbox": sub.as_arcgis_str(),
            "bboxSR": "3857",
            "imageSR": "3857",
            "size": f"{chunk_px},{chunk_px}",
            "format": "png",
            "f": "image",
            **extra_params,
        }
        try:
            raw = _get_with_retries(session, url, params)
        except Exception:
            if not fallback_url:
                raise
            raw = _get_with_retries(session, fallback_url, params)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return row, col, img

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(fetch_cell, r, c) for r in range(grid_n) for c in range(grid_n)]
        for f in as_completed(futs):
            r, c, img = f.result()
            full_img.paste(img, (c * chunk_px, r * chunk_px))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    full_img.save(out_path, optimize=True)
    print(f"  [saved] {out_path.name} ({full_img.size[0]}x{full_img.size[1]})")
    return out_path


def fetch_tiled_dem_f32(
    bbox: BBox3857,
    total_size: int,
    grid_n: int,
    out_path: Path,
    force: bool = False,
) -> np.ndarray:
    """Fetch seamless USGS 3DEP Float32 bare-earth LiDAR DEM in chunks and save as .npy."""
    if out_path.exists() and not force:
        print(f"  [cache] {out_path.name}")
        return np.load(out_path)

    chunk_px = total_size // grid_n
    dem = np.zeros((chunk_px * grid_n, chunk_px * grid_n), dtype=np.float32)
    session = _make_session()

    def fetch_cell(row: int, col: int) -> Tuple[int, int, np.ndarray]:
        sub = bbox.sub_bbox(col / grid_n, row / grid_n, (col + 1) / grid_n, (row + 1) / grid_n)
        params = {
            "bbox": sub.as_arcgis_str(),
            "bboxSR": "3857",
            "imageSR": "3857",
            "size": f"{chunk_px},{chunk_px}",
            "format": "tiff",
            "pixelType": "F32",
            "interpolation": "RSP_BilinearInterpolation",
            "f": "image",
        }
        raw = _get_with_retries(session, USGS_3DEP, params, timeout=60)
        arr = tifffile.imread(io.BytesIO(raw)).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        return row, col, arr

    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(fetch_cell, r, c) for r in range(grid_n) for c in range(grid_n)]
        for f in as_completed(futs):
            r, c, arr = f.result()
            dem[r * chunk_px : (r + 1) * chunk_px, c * chunk_px : (c + 1) * chunk_px] = arr

    # Replace extreme NoData sentinels if any
    dem[dem < -1000.0] = np.nan
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, dem)
    print(
        f"  [saved] {out_path.name} ({dem.shape[1]}x{dem.shape[0]}, "
        f"elev {np.nanmin(dem):.1f}m..{np.nanmax(dem):.1f}m)"
    )
    return dem


def fetch_osm_ways(bbox: BBox3857, out_path: Path, force: bool = False) -> dict:
    """Fetch mapped OpenStreetMap trails, paths, tracks, and roads inside bbox."""
    if out_path.exists() and not force:
        cached = json.loads(out_path.read_text(encoding="utf-8"))
        if cached.get("way_count", 0) > 0:
            print(f"  [cache] {out_path.name} ({cached['way_count']} ways)")
            return cached

    south, west, north, east = bbox.to_wgs84_bounds()
    pad = 0.0015
    s_lat, w_lon, n_lat, e_lon = south - pad, west - pad, north + pad, east + pad

    session = _make_session()
    raw_json = None
    last_err = None

    # 1. Fast primary path for small AOIs (<0.15 deg): official OSM v0.6 map.json API
    if (n_lat - s_lat) < 0.15 and (e_lon - w_lon) < 0.15:
        osm_url = f"https://api.openstreetmap.org/api/0.6/map.json?bbox={w_lon:.6f},{s_lat:.6f},{e_lon:.6f},{n_lat:.6f}"
        try:
            r = session.get(osm_url, timeout=25)
            if r.status_code == 200:
                raw_json = r.json()
            else:
                last_err = f"OSM v0.6 HTTP {r.status_code}: {r.text[:150]}"
        except Exception as e:
            last_err = f"OSM v0.6 ERR: {e}"

    # 2. Fallback: Overpass API (for larger AOIs or if OSM v0.6 fails)
    if raw_json is None:
        query = f"""[out:json][timeout:30];
(
  way["highway"]({s_lat:.6f},{w_lon:.6f},{n_lat:.6f},{e_lon:.6f});
);
out body;
>;
out skel qt;"""
        for url in OVERPASS_URLS:
            for attempt in range(2):
                try:
                    r = session.post(url, data={"data": query}, timeout=35)
                    if r.status_code == 200 and r.text.strip().startswith("{"):
                        raw_json = r.json()
                        break
                    last_err = f"{url} HTTP {r.status_code}: {r.text[:150]}"
                except Exception as e:
                    last_err = f"{url} ERR: {e}"
                time.sleep(2.0)
            if raw_json is not None:
                break

    if raw_json is None:
        print(f"  [warn] OSM fetch failed ({last_err}); saving empty OSM overlay.")
        raw_json = {"elements": []}

    # Normalize into a clean list of highway ways with resolved (lon, lat) coordinates
    nodes: Dict[int, Tuple[float, float]] = {}
    for el in raw_json.get("elements", []):
        if el.get("type") == "node":
            nodes[el["id"]] = (el["lon"], el["lat"])

    ways: List[dict] = []
    for el in raw_json.get("elements", []):
        if el.get("type") == "way":
            tags = el.get("tags", {})
            if "highway" not in tags:
                continue
            coords = [nodes[nid] for nid in el.get("nodes", []) if nid in nodes]
            if len(coords) >= 2:
                hw = tags.get("highway", "unknown")
                name = tags.get("name", "").strip()
                is_trail = hw in {"path", "footway", "cycleway", "bridleway", "steps"}
                is_unnamed_path = is_trail and not name
                ways.append({
                    "id": el["id"],
                    "highway": hw,
                    "name": name,
                    "mtb_scale": tags.get("mtb:scale", ""),
                    "surface": tags.get("surface", ""),
                    "is_trail": is_trail,
                    "is_unnamed_path": is_unnamed_path,
                    "osm_class": "unnamed_path" if is_unnamed_path else ("named_trail" if is_trail else "road"),
                    "coords": coords,
                })

    result = {"bbox_wgs84": [south, west, north, east], "way_count": len(ways), "ways": ways}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    n_named = sum(1 for w in ways if w["osm_class"] == "named_trail")
    n_unnamed = sum(1 for w in ways if w["osm_class"] == "unnamed_path")
    print(f"  [saved] {out_path.name} ({len(ways)} OSM ways: {n_named} named trails, {n_unnamed} unnamed paths)")
    return result


def fetch_all(
    lat: float,
    lon: float,
    radius_m: float,
    out_dir: Path,
    force: bool = False,
) -> dict:
    """Download all imagery, LiDAR, and OSM layers for an AOI."""
    bbox = BBox3857.from_center(lat, lon, radius_m)
    out_dir.mkdir(parents=True, exist_ok=True)
    south, west, north, east = bbox.to_wgs84_bounds()

    meta = {
        "center_lat": lat,
        "center_lon": lon,
        "radius_m": radius_m,
        "ground_size_m": radius_m * 2.0,
        "bbox_3857": [bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax],
        "bbox_wgs84": [south, west, north, east],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Fetching data for ({lat:.6f}, {lon:.6f}), {radius_m*2:.0f}m x {radius_m*2:.0f}m AOI...")

    # 1. High-res RGB (Esri World Imagery): ~0.6m/px (4096x4096 via 2x2 of 2048)
    esri_rgb = fetch_tiled_image(
        ESRI_WORLD_IMAGERY, bbox, total_size=4096, grid_n=2, extra_params={},
        out_path=out_dir / "esri_rgb.png", force=force,
    )

    # 2. USGS NAIP RGB (alternate acquisition year): 2048x2048 via 2x2 (1024px chunks avoid USGS 502)
    naip_rgb = fetch_tiled_image(
        USGS_NAIP, bbox, total_size=2048, grid_n=2,
        extra_params={"renderingRule": json.dumps({"rasterFunction": "NaturalColor"})},
        out_path=out_dir / "naip_rgb.png", force=force, max_workers=2, fallback_url=USGS_NAIP_PLUS,
    )

    # 3. USGS NAIP False Color IR (NIR-R-G — bright red = dense veg, cyan/grey/tan = clear-cut/bare earth!)
    naip_cir = fetch_tiled_image(
        USGS_NAIP, bbox, total_size=1200, grid_n=2,
        extra_params={"renderingRule": json.dumps({"rasterFunction": "FalseColorComposite"})},
        out_path=out_dir / "naip_cir.png", force=force, max_workers=2, fallback_url=USGS_NAIP_PLUS,
    )

    # 4. Bare-earth LiDAR DEM (USGS 3DEP 1m QL1 WA_Western_North_2016)
    dem_px = int(round(radius_m * 2.0))  # ~1.0 m/px native LiDAR resolution
    dem_px = max(1024, min(3200, (dem_px // 2) * 2))
    dem = fetch_tiled_dem_f32(
        bbox, total_size=dem_px, grid_n=2,
        out_path=out_dir / "lidar_dem.npy", force=force,
    )

    # 5. WA DNR Native Bare-Earth LiDAR Hillshade
    dnr_hs = fetch_tiled_image(
        WA_DNR_HILLSHADE, bbox, total_size=2400, grid_n=2,
        extra_params={"transparent": "false"},
        out_path=out_dir / "wa_dnr_hillshade.png", force=force,
    )

    # 6. OpenStreetMap trails & roads
    osm = fetch_osm_ways(bbox, out_dir / "osm_ways.json", force=force)

    return {
        "meta": meta,
        "bbox": bbox,
        "esri_rgb": esri_rgb,
        "naip_rgb": naip_rgb,
        "naip_cir": naip_cir,
        "dem": dem,
        "dnr_hs": dnr_hs,
        "osm": osm,
    }
