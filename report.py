"""Cluster detections, compute 1m LiDAR gradient profiles & MTB difficulty ratings, export GeoJSON/GPX, and build report.html."""
from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from geo import BBox3857

GRID_CELL_CENTER = {
    "A1": (1 / 6, 1 / 6), "A2": (3 / 6, 1 / 6), "A3": (5 / 6, 1 / 6),
    "B1": (1 / 6, 3 / 6), "B2": (3 / 6, 3 / 6), "B3": (5 / 6, 3 / 6),
    "C1": (1 / 6, 5 / 6), "C2": (3 / 6, 5 / 6), "C3": (5 / 6, 5 / 6),
}


def _candidate_coords_wgs84(cand: dict, tile_bbox: BBox3857) -> Tuple[Tuple[float, float], List[Tuple[float, float]]]:
    """Convert normalized panel coords (or grid cells) to WGS84 (lat, lon) center and polyline."""
    pts_norm = cand.get("pixel_points_norm") or []
    line_lonlat: List[Tuple[float, float]] = []
    if len(pts_norm) >= 1:
        for p in pts_norm:
            nx = max(0.0, min(1.0, float(p[0])))
            ny = max(0.0, min(1.0, float(p[1])))
            lon, lat = tile_bbox.pixel_to_lonlat(nx * 1000.0, ny * 1000.0, 1000, 1000)
            line_lonlat.append((round(lon, 6), round(lat, 6)))
    else:
        cells = cand.get("grid_cells") or ["B2"]
        for cell in cells:
            nx, ny = GRID_CELL_CENTER.get(str(cell).upper(), (0.5, 0.5))
            lon, lat = tile_bbox.pixel_to_lonlat(nx * 1000.0, ny * 1000.0, 1000, 1000)
            line_lonlat.append((round(lon, 6), round(lat, 6)))

    avg_lon = sum(p[0] for p in line_lonlat) / len(line_lonlat)
    avg_lat = sum(p[1] for p in line_lonlat) / len(line_lonlat)
    return (round(avg_lat, 6), round(avg_lon, 6)), line_lonlat


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def _bilinear_sample(dem: np.ndarray, px: float, py: float) -> float:
    """Bilinear elevation sample (meters) from DEM array; returns NaN if out-of-bounds."""
    h, w = dem.shape
    if px < 0.0 or py < 0.0 or px > w - 1.0 or py > h - 1.0:
        return float("nan")
    x0 = int(math.floor(px))
    y0 = int(math.floor(py))
    x1 = min(w - 1, x0 + 1)
    y1 = min(h - 1, y0 + 1)
    fx = px - x0
    fy = py - y0
    v00 = float(dem[y0, x0])
    v10 = float(dem[y0, x1])
    v01 = float(dem[y1, x0])
    v11 = float(dem[y1, x1])
    if not (math.isfinite(v00) and math.isfinite(v10) and math.isfinite(v01) and math.isfinite(v11)):
        return float("nan")
    return (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy


def classify_mtb_difficulty(avg_grade_pct: float, max_30m_grade_pct: float) -> Dict[str, str]:
    """Classify MTB trail gradient difficulty calibrated for PNW/Bellingham singletrack."""
    if avg_grade_pct >= 20.0 or max_30m_grade_pct >= 30.0:
        return {"rating": "Extremely Difficult", "tier": "double_black", "symbol": "◆◆"}
    if avg_grade_pct >= 13.0 or max_30m_grade_pct >= 20.0:
        return {"rating": "Hard", "tier": "black", "symbol": "◆"}
    if avg_grade_pct >= 7.0 or max_30m_grade_pct >= 12.0:
        return {"rating": "Intermediate", "tier": "blue", "symbol": "■"}
    return {"rating": "Easy", "tier": "green", "symbol": "●"}


def compute_gradient_profile(
    line_lonlat: List[Tuple[float, float]],
    dem: Optional[np.ndarray],
    aoi_bbox: BBox3857,
    step_m: float = 5.0,
) -> Optional[dict]:
    """Sample 1m LiDAR DEM along a (lon, lat) polyline and compute gradient stats + SVG profile data."""
    if dem is None or len(line_lonlat) < 2:
        return None
    h, w = dem.shape

    # Resample polyline at ~step_m intervals, keeping only points inside AOI DEM
    dists: List[float] = []
    elevs: List[float] = []
    cum_d = 0.0

    for i in range(len(line_lonlat) - 1):
        lon0, lat0 = line_lonlat[i]
        lon1, lat1 = line_lonlat[i + 1]
        seg_len = _haversine_m(lat0, lon0, lat1, lon1)
        if seg_len < 0.5:
            continue
        n_sub = max(1, int(math.ceil(seg_len / step_m)))
        for k in range(n_sub + (1 if i == len(line_lonlat) - 2 else 0)):
            t = k / n_sub
            lon = lon0 + (lon1 - lon0) * t
            lat = lat0 + (lat1 - lat0) * t
            d_here = cum_d + seg_len * t
            px, py = aoi_bbox.lonlat_to_pixel(lon, lat, w, h)
            z = _bilinear_sample(dem, px, py)
            if math.isfinite(z):
                dists.append(d_here)
                elevs.append(z)
        cum_d += seg_len

    if len(dists) < 3:
        return None

    # Shift distance origin to 0 (in case polyline started outside AOI)
    d0 = dists[0]
    d_arr = np.array([d - d0 for d in dists], dtype=np.float64)
    z_raw = np.array(elevs, dtype=np.float64)
    total_len_m = float(d_arr[-1])
    if total_len_m < 15.0:
        return None

    # Smooth elevation gently (3-sample moving average ~15m window) to remove 1m LiDAR jitter
    if len(z_raw) >= 5:
        kernel = np.array([0.2, 0.6, 0.2], dtype=np.float64)
        z_sm = np.convolve(np.pad(z_raw, 1, mode="edge"), kernel, mode="valid")
    else:
        z_sm = z_raw

    # Orient profile downhill (high-to-low) for intuitive MTB descent reading if net drop
    if z_sm[0] < z_sm[-1]:
        z_sm = z_sm[::-1]
        d_arr = total_len_m - d_arr[::-1]

    dd = np.diff(d_arr)
    dz = np.diff(z_sm)
    valid_seg = dd > 0.5
    if not np.any(valid_seg):
        return None

    seg_grades = np.where(valid_seg, (dz / np.maximum(dd, 0.5)) * 100.0, 0.0)
    abs_grades = np.abs(seg_grades[valid_seg])
    avg_grade = float(np.average(abs_grades, weights=dd[valid_seg]))
    p90_grade = float(np.percentile(abs_grades, 90))

    # Sustained ~30m sliding window max grade (robust against 1-pixel LiDAR ledges)
    win = max(1, int(round(30.0 / step_m)))
    if len(z_sm) > win:
        dz_w = z_sm[win:] - z_sm[:-win]
        dd_w = np.maximum(d_arr[win:] - d_arr[:-win], 1.0)
        max_30m_grade = float(np.max(np.abs(dz_w / dd_w) * 100.0))
    else:
        max_30m_grade = float(abs((z_sm[-1] - z_sm[0]) / max(total_len_m, 1.0)) * 100.0)

    gain_m = float(np.sum(np.clip(dz[valid_seg], 0.0, None)))
    loss_m = float(np.sum(np.clip(-dz[valid_seg], 0.0, None)))
    net_m = float(z_sm[-1] - z_sm[0])

    diff = classify_mtb_difficulty(avg_grade, max_30m_grade)

    # Downsample to <= 55 points for compact JSON + crisp inline SVG chart
    n_out = min(55, len(d_arr))
    idxs = np.linspace(0, len(d_arr) - 1, n_out).round().astype(int)
    pts: List[List[float]] = []
    for k, idx in enumerate(idxs):
        if k == 0:
            g = float(seg_grades[0]) if len(seg_grades) else 0.0
        else:
            prev = idxs[k - 1]
            span_d = max(float(d_arr[idx] - d_arr[prev]), 0.5)
            g = float((z_sm[idx] - z_sm[prev]) / span_d * 100.0)
        pts.append([round(float(d_arr[idx]), 1), round(float(z_sm[idx]), 1), round(abs(g), 1)])

    return {
        "length_m": round(total_len_m, 1),
        "length_ft": int(round(total_len_m * 3.28084)),
        "elev_min_m": round(float(np.min(z_sm)), 1),
        "elev_max_m": round(float(np.max(z_sm)), 1),
        "elev_gain_m": round(gain_m, 1),
        "elev_loss_m": round(loss_m, 1),
        "elev_loss_ft": int(round(loss_m * 3.28084)),
        "net_elev_m": round(net_m, 1),
        "avg_grade_pct": round(avg_grade, 1),
        "p90_grade_pct": round(p90_grade, 1),
        "max_30m_grade_pct": round(max_30m_grade, 1),
        "difficulty": diff["rating"],
        "difficulty_tier": diff["tier"],
        "difficulty_symbol": diff["symbol"],
        "profile_pts": pts,
    }


def build_reports(out_dir: Path) -> Dict[str, Path]:
    """Generate candidates.geojson, candidates.gpx, and interactive report.html with gradient profiles."""
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    tiles_path = out_dir / "tiles_index.json"
    tiles_idx = json.loads(tiles_path.read_text(encoding="utf-8")) if tiles_path.exists() else {"tiles": []}
    osm_data = json.loads((out_dir / "osm_ways.json").read_text(encoding="utf-8"))

    dem_path = out_dir / "lidar_dem.npy"
    dem = np.load(dem_path) if dem_path.exists() else None

    analysis_path = out_dir / "analysis_results.json"
    if analysis_path.exists():
        analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    else:
        analysis = {"engine": "pending", "candidates": []}

    xmin, ymin, xmax, ymax = meta["bbox_3857"]
    aoi_bbox = BBox3857(
        xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax,
        center_lat=meta["center_lat"], center_lon=meta["center_lon"],
        ground_width_m=meta["ground_size_m"], ground_height_m=meta["ground_size_m"],
    )
    tiles_by_id = {t["tile_id"]: t for t in tiles_idx["tiles"]}

    # 1. Enrich AI candidates with WGS84 traces & LiDAR gradient profiles
    enriched: List[dict] = []
    for i, c in enumerate(analysis.get("candidates", []), start=1):
        tid = c["tile_id"]
        t = tiles_by_id.get(tid)
        if not t:
            continue
        x0, y0, x1, y1 = t["frac_bounds"]
        tbbox = aoi_bbox.sub_bbox(x0, y0, x1, y1)
        (clat, clon), line_lonlat = _candidate_coords_wgs84(c, tbbox)

        cls_name = c.get("classification", "probable_singletrack")
        conf = float(c.get("confidence", 0.5))
        is_mtb = cls_name in {"mtb_singletrack", "probable_singletrack", "old_grade_or_connector"}
        profile = compute_gradient_profile(line_lonlat, dem, aoi_bbox)

        enriched.append({
            "id": c.get("id") or f"cand_{i:02d}",
            "source_kind": "ai_candidate",
            "tile_id": tid,
            "title": c.get("title", f"Candidate in {tid}"),
            "classification": cls_name,
            "confidence": round(conf, 2),
            "is_mtb_candidate": is_mtb,
            "in_clearcut": bool(c.get("in_clearcut", False)),
            "visible_in_lidar": bool(c.get("visible_in_lidar", False)),
            "visible_in_rgb": bool(c.get("visible_in_rgb", False)),
            "grid_cells": c.get("grid_cells", []),
            "rationale": c.get("rationale", ""),
            "lat": clat,
            "lon": clon,
            "line_lonlat": line_lonlat,
            "clearcut_pct": t["clearcut_pct"],
            "slope_mean_deg": t["slope_mean_deg"],
            "composite_rel": f"tiles/tile_{tid}_composite.png",
            "supp_rel": f"tiles/tile_{tid}_naip_dnr.png",
            "gradient_profile": profile,
        })

    # Cluster nearby AI MTB candidates (within 240m)
    cluster_id = 0
    for c in enriched:
        c["cluster_id"] = None
    for idx_a, ca in enumerate(enriched):
        if not ca["is_mtb_candidate"] or ca["cluster_id"] is not None:
            continue
        cluster_id += 1
        ca["cluster_id"] = cluster_id
        for cb in enriched[idx_a + 1 :]:
            if cb["is_mtb_candidate"] and cb["cluster_id"] is None:
                if _haversine_m(ca["lat"], ca["lon"], cb["lat"], cb["lon"]) <= 240.0:
                    cb["cluster_id"] = cluster_id

    enriched.sort(key=lambda x: (x["is_mtb_candidate"], x["confidence"]), reverse=True)

    # 2. Compute LiDAR gradient profiles for ALL OSM trails (both unnamed paths and named trails like "BR")
    osm_trail_profiles: List[dict] = []
    for w in osm_data.get("ways", []):
        if not w.get("is_trail"):
            continue
        is_unnamed = w.get("is_unnamed_path", not str(w.get("name", "")).strip())
        coords = [(float(c[0]), float(c[1])) for c in w.get("coords", [])]
        prof = compute_gradient_profile(coords, dem, aoi_bbox)
        if not prof:
            continue
        mid = coords[len(coords) // 2]
        w_name = str(w.get("name", "")).strip()
        title = f"{w_name} (Named OSM Trail, way/{w['id']})" if w_name else f"Unnamed OSM {w.get('highway', 'path').title()} (way/{w['id']})"
        osm_trail_profiles.append({
            "id": f"osm_{w['id']}",
            "osm_id": w["id"],
            "name": w_name,
            "is_unnamed_path": is_unnamed,
            "source_kind": "unnamed_osm" if is_unnamed else "named_osm",
            "highway": w.get("highway", "path"),
            "title": title,
            "lat": round(mid[1], 6),
            "lon": round(mid[0], 6),
            "line_lonlat": coords,
            "gradient_profile": prof,
        })
    # Sort: unnamed paths first, then named trails (both by length desc)
    osm_trail_profiles.sort(key=lambda x: (x["is_unnamed_path"], x["gradient_profile"]["length_m"]), reverse=True)
    unnamed_profiles = osm_trail_profiles

    # 3. GeoJSON export (AI candidates + Unnamed OSM paths with gradient metrics)
    features = []
    for c in enriched:
        props = {k: v for k, v in c.items() if k not in {"line_lonlat", "gradient_profile"}}
        if c["gradient_profile"]:
            gp = c["gradient_profile"]
            props.update({
                "length_m": gp["length_m"],
                "elev_loss_m": gp["elev_loss_m"],
                "avg_grade_pct": gp["avg_grade_pct"],
                "max_30m_grade_pct": gp["max_30m_grade_pct"],
                "difficulty": gp["difficulty"],
            })
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [c["lon"], c["lat"]]},
            "properties": {**props, "geom_role": "marker"},
        })
        if len(c["line_lonlat"]) >= 2:
            features.append({
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": c["line_lonlat"]},
                "properties": {**props, "geom_role": "trace"},
            })

    for u in unnamed_profiles:
        gp = u["gradient_profile"]
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": u["line_lonlat"]},
            "properties": {
                "id": u["id"],
                "osm_id": u["osm_id"],
                "name": u.get("name", ""),
                "is_unnamed_path": u.get("is_unnamed_path", True),
                "source_kind": u.get("source_kind", "unnamed_osm"),
                "title": u["title"],
                "length_m": gp["length_m"],
                "elev_loss_m": gp["elev_loss_m"],
                "avg_grade_pct": gp["avg_grade_pct"],
                "p90_grade_pct": gp["p90_grade_pct"],
                "max_30m_grade_pct": gp["max_30m_grade_pct"],
                "difficulty": gp["difficulty"],
                "geom_role": "unnamed_osm_path" if u.get("is_unnamed_path", True) else "named_osm_trail",
            },
        })

    geojson_path = out_dir / "candidates.geojson"
    geojson_path.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, indent=2),
        encoding="utf-8",
    )

    # 4. GPX export (AI MTB candidates + Unnamed OSM paths with difficulty in name)
    gpx_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<gpx version="1.1" creator="TrailFinderLocal" xmlns="http://www.topografix.com/GPX/1/1">',
    ]
    for c in enriched:
        if not c["is_mtb_candidate"]:
            continue
        gp = c.get("gradient_profile")
        diff_tag = f" | {gp['difficulty']} (avg {gp['avg_grade_pct']}%, max30m {gp['max_30m_grade_pct']}%)" if gp else ""
        name = html.escape(f"[{int(c['confidence']*100)}%] {c['title']}{diff_tag}")
        desc = html.escape(f"{c['classification']} | Tile {c['tile_id']} | {c['rationale']}")
        gpx_lines.append(
            f'  <wpt lat="{c["lat"]}" lon="{c["lon"]}"><name>{name}</name><desc>{desc}</desc></wpt>'
        )
        if len(c["line_lonlat"]) >= 2:
            gpx_lines.append(f"  <trk><name>{name}</name><trkseg>")
            for lon, lat in c["line_lonlat"]:
                gpx_lines.append(f'    <trkpt lat="{lat}" lon="{lon}"/>')
            gpx_lines.append("  </trkseg></trk>")
    for u in unnamed_profiles:
        gp = u["gradient_profile"]
        name = html.escape(f"[OSM Unnamed | {gp['difficulty']} {gp['avg_grade_pct']}%] {u['title']}")
        gpx_lines.append(f"  <trk><name>{name}</name><trkseg>")
        for lon, lat in u["line_lonlat"]:
            gpx_lines.append(f'    <trkpt lat="{lat}" lon="{lon}"/>')
        gpx_lines.append("  </trkseg></trk>")
    gpx_lines.append("</gpx>")
    gpx_path = out_dir / "candidates.gpx"
    gpx_path.write_text("\n".join(gpx_lines), encoding="utf-8")

    # 5. Interactive Leaflet HTML viewer
    south, west, north, east = meta["bbox_wgs84"]
    html_text = _render_leaflet_html(
        meta=meta,
        bounds=[[south, west], [north, east]],
        tiles=tiles_idx["tiles"],
        osm_ways=osm_data.get("ways", []),
        candidates=enriched,
        unnamed_profiles=unnamed_profiles,
    )
    html_path = out_dir / "report.html"
    html_path.write_text(html_text, encoding="utf-8")

    print(
        f"Reports built ({len(enriched)} AI candidates, {len(unnamed_profiles)} profiled unnamed OSM paths):\n"
        f"  - {geojson_path}\n  - {gpx_path}\n  - {html_path}"
    )
    return {"geojson": geojson_path, "gpx": gpx_path, "html": html_path}


def _render_leaflet_html(
    meta: dict,
    bounds: List[List[float]],
    tiles: List[dict],
    osm_ways: List[dict],
    candidates: List[dict],
    unnamed_profiles: List[dict],
) -> str:
    payload = json.dumps({
        "meta": meta,
        "bounds": bounds,
        "tiles": tiles,
        "osm_ways": osm_ways,
        "candidates": candidates,
        "unnamed_profiles": unnamed_profiles,
    })
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Trail Finder — LiDAR + Aerial + Gradient Profiles</title>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: #0f1318; color: #e6edf3; display: flex; height: 100vh; overflow: hidden; }}
  #sidebar {{ width: 420px; background: #161b22; border-right: 1px solid #30363d; display: flex; flex-direction: column; overflow: hidden; }}
  #sidebar header {{ padding: 12px 16px; border-bottom: 1px solid #30363d; }}
  #sidebar h1 {{ margin: 0 0 4px 0; font-size: 16px; color: #f0f6fc; }}
  #sidebar .sub {{ font-size: 12px; color: #8b949e; }}
  #controls {{ padding: 10px 16px; border-bottom: 1px solid #30363d; background: #12171e; font-size: 12px; }}
  .ctrl-row {{ display: flex; align-items: center; justify-content: space-between; margin: 5px 0; gap: 8px; flex-wrap: wrap; }}
  select, input[type=range] {{ background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 5px; padding: 3px 6px; font-size: 12px; }}
  #tabs {{ display: flex; border-bottom: 1px solid #30363d; background: #0d1117; }}
  .tab {{ flex: 1; padding: 8px 6px; text-align: center; font-size: 12px; font-weight: 600; cursor: pointer; color: #8b949e; border-bottom: 2px solid transparent; }}
  .tab.active {{ color: #f0f6fc; border-bottom-color: #58a6ff; background: #161b22; }}
  #cand-list {{ flex: 1; overflow-y: auto; padding: 10px 12px; }}
  .card {{ background: #1c222b; border: 1px solid #30363d; border-left: 4px solid #3fb950; border-radius: 8px; padding: 10px 12px; margin-bottom: 10px; cursor: pointer; transition: background 0.15s; }}
  .card:hover {{ background: #222a35; }}
  .card.med {{ border-left-color: #d29922; }}
  .card.osm {{ border-left-color: #f472b6; }}
  .card.osm-named {{ border-left-color: #34d399; }}
  .card.reject {{ border-left-color: #6e7681; opacity: 0.72; }}
  .card-hdr {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; margin-bottom: 4px; }}
  .card-title {{ font-weight: 600; font-size: 13px; color: #f0f6fc; }}
  .badges {{ display: flex; gap: 4px; align-items: center; flex-shrink: 0; }}
  .badge {{ font-size: 11px; padding: 2px 6px; border-radius: 99px; font-weight: 600; white-space: nowrap; }}
  .b-high {{ background: #1f4d2e; color: #56d364; }}
  .b-med {{ background: #4d3812; color: #e3b341; }}
  .b-rej {{ background: #30363d; color: #8b949e; }}
  .d-green {{ background: #174428; color: #4ade80; }}
  .d-blue {{ background: #153459; color: #60a5fa; }}
  .d-black {{ background: #2d1b1b; color: #fb923c; border: 1px solid #9a3412; }}
  .d-double_black {{ background: #450a1f; color: #fb7185; border: 1px solid #be123c; }}
  .tags {{ font-size: 11px; color: #8b949e; margin-bottom: 5px; }}
  .rationale {{ font-size: 12px; color: #c9d1d9; line-height: 1.4; }}
  .prof-box {{ margin-top: 7px; background: #11161d; border: 1px solid #262e38; border-radius: 6px; padding: 6px 8px; }}
  .prof-stats {{ display: flex; justify-content: space-between; font-size: 11px; color: #9ca3af; margin-bottom: 4px; }}
  .prof-svg {{ width: 100%; height: 54px; display: block; }}
  .links {{ margin-top: 7px; display: flex; gap: 10px; font-size: 11px; }}
  .links a {{ color: #58a6ff; text-decoration: none; }}
  .links a:hover {{ text-decoration: underline; }}
  #map {{ flex: 1; position: relative; }}
  #modal {{ display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.85); z-index: 9999; align-items: center; justify-content: center; padding: 24px; }}
  #modal.open {{ display: flex; }}
  #modal-inner {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; max-width: 96vw; max-height: 94vh; overflow: auto; padding: 14px; }}
  #modal-inner img {{ max-width: 100%; height: auto; display: block; margin-bottom: 10px; border-radius: 6px; }}
  #modal-hdr {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }}
  button {{ background: #21262d; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 4px 10px; cursor: pointer; font-size: 12px; }}
  button:hover {{ background: #30363d; }}
</style>
</head>
<body>
<div id="sidebar">
  <header>
    <h1>MTB Trail Finder — LiDAR + Gradient Profiles</h1>
    <div class="sub" id="aoi-summary"></div>
  </header>
  <div id="controls">
    <div class="ctrl-row">
      <label>Base Raster:</label>
      <select id="base-select">
        <option value="esri">Esri High-Res Aerial</option>
        <option value="naip">USGS NAIP Aerial (Alt Year)</option>
        <option value="slrm">Tight LiDAR SLRM (2.5m)</option>
        <option value="hs">LiDAR Multi-Dir Hillshade</option>
        <option value="dnr">WA DNR LiDAR Hillshade</option>
      </select>
    </div>
    <div class="ctrl-row">
      <label>Blend Overlay:</label>
      <select id="overlay-select">
        <option value="dnr" selected>WA DNR LiDAR Hillshade</option>
        <option value="slrm">Tight LiDAR SLRM (2.5m)</option>
        <option value="hs">Multi-Dir Hillshade + Contours</option>
        <option value="clearcut">Clear-Cut Mask</option>
        <option value="ridge">Stage-3 Ridge Heatmap</option>
        <option value="none">None</option>
      </select>
    </div>
    <div class="ctrl-row">
      <label>Overlay Opacity: <span id="op-val">45%</span></label>
      <input type="range" id="op-slider" min="0" max="100" value="45"/>
    </div>
    <div class="ctrl-row">
      <label><input type="checkbox" id="chk-osm" checked/> OSM Rds/Named</label>
      <label><input type="checkbox" id="chk-unnamed" checked/> Unnamed Paths</label>
      <label><input type="checkbox" id="chk-grid"/> Grid</label>
      <label><input type="checkbox" id="chk-rej"/> Rej</label>
    </div>
  </div>
  <div id="tabs">
    <div class="tab active" data-tab="all" onclick="setTab('all')">All</div>
    <div class="tab" data-tab="ai" onclick="setTab('ai')">AI Unmapped</div>
    <div class="tab" data-tab="osm" onclick="setTab('osm')">OSM Trails (Profiled)</div>
  </div>
  <div id="cand-list"></div>
</div>
<div id="map"></div>
<div id="modal" onclick="if(event.target.id==='modal') closeModal()">
  <div id="modal-inner">
    <div id="modal-hdr">
      <strong id="modal-title">Tile Composite</strong>
      <button onclick="closeModal()">Close (Esc)</button>
    </div>
    <img id="modal-img1" src="" alt="3-panel composite"/>
    <img id="modal-img2" src="" alt="NAIP + Hillshade"/>
  </div>
</div>

<script>
const DATA = {payload};
const b = DATA.bounds;
const map = L.map('map', {{ maxZoom: 20, minZoom: 12 }}).fitBounds(b);

L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
  maxZoom: 19, opacity: 0.65, attribution: 'Esri, USGS 3DEP, WA DNR, OSM'
}}).addTo(map);

const rasterFiles = {{
  esri: 'esri_rgb.png',
  naip: 'naip_rgb.png',
  slrm: 'lidar_slrm.png',
  hs: 'lidar_hillshade_contours.png',
  dnr: 'wa_dnr_hillshade.png',
  clearcut: 'clearcut_overlay.png',
  ridge: 'ridge_heatmap.png'
}};

let baseLayer = L.imageOverlay(rasterFiles.esri, b, {{ opacity: 1.0 }}).addTo(map);
let blendLayer = L.imageOverlay(rasterFiles.dnr, b, {{ opacity: 0.45 }}).addTo(map);

function gradeColor(g) {{
  if (g >= 28) return '#fb7185';
  if (g >= 18) return '#fb923c';
  if (g >= 10) return '#60a5fa';
  return '#4ade80';
}}

function renderProfileSVG(gp) {{
  if (!gp || !gp.profile_pts || gp.profile_pts.length < 2) return '';
  const pts = gp.profile_pts;
  const W = 360, H = 54, padX = 4, padY = 6;
  const maxD = Math.max(pts[pts.length - 1][0], 1);
  let minZ = Infinity, maxZ = -Infinity;
  pts.forEach(p => {{ if (p[1] < minZ) minZ = p[1]; if (p[1] > maxZ) maxZ = p[1]; }});
  const spanZ = Math.max(maxZ - minZ, 5);

  const xy = pts.map(p => [
    padX + (p[0] / maxD) * (W - padX * 2),
    H - padY - ((p[1] - minZ) / spanZ) * (H - padY * 2),
    p[2]
  ]);

  let areaPts = `${{xy[0][0].toFixed(1)}},${{H - padY}} ` + xy.map(p => `${{p[0].toFixed(1)}},${{p[1].toFixed(1)}}`).join(' ') + ` ${{xy[xy.length-1][0].toFixed(1)}},${{H - padY}}`;
  let segs = '';
  for (let i = 1; i < xy.length; i++) {{
    segs += `<line x1="${{xy[i-1][0].toFixed(1)}}" y1="${{xy[i-1][1].toFixed(1)}}" x2="${{xy[i][0].toFixed(1)}}" y2="${{xy[i][1].toFixed(1)}}" stroke="${{gradeColor(xy[i][2])}}" stroke-width="2.4" stroke-linecap="round"/>`;
  }}

  return `
    <div class="prof-box">
      <div class="prof-stats">
        <span>Len: <b>${{gp.length_m}}m</b> (${{gp.length_ft}}ft)</span>
        <span>Drop: <b>-${{gp.elev_loss_m}}m</b> (-${{gp.elev_loss_ft}}ft)</span>
        <span>Avg: <b>${{gp.avg_grade_pct}}%</b> · Max30m: <b>${{gp.max_30m_grade_pct}}%</b></span>
      </div>
      <svg class="prof-svg" viewBox="0 0 ${{W}} ${{H}}" preserveAspectRatio="none">
        <polygon points="${{areaPts}}" fill="rgba(88,166,255,0.10)"/>
        ${{segs}}
      </svg>
    </div>`;
}}

// Official OSM roads (non-trail ways); trails are added below with full gradient popups
const osmGroup = L.layerGroup().addTo(map);
const unnamedGroup = L.layerGroup().addTo(map);
const unnamedLayerById = {{}};

DATA.osm_ways.forEach(w => {{
  if (w.is_trail) return;
  const latlngs = w.coords.map(c => [c[1], c[0]]);
  L.polyline(latlngs, {{
    color: '#38bdf8',
    weight: 2,
    opacity: 0.72
  }}).bindTooltip((w.name || w.highway) + ' (OSM Rd)').addTo(osmGroup);
}});

// Profiled OSM trails: Unnamed Paths (magenta) + Named Trails like "BR" (green), both with LiDAR gradient popups
DATA.unnamed_profiles.forEach(u => {{
  const gp = u.gradient_profile;
  const latlngs = u.line_lonlat.map(c => [c[1], c[0]]);
  const isUnnamed = u.is_unnamed_path !== false;
  const line = L.polyline(latlngs, {{
    color: isUnnamed ? '#f472b6' : '#34d399',
    weight: isUnnamed ? 3.5 : 3.0,
    opacity: 0.92,
    dashArray: isUnnamed ? '6 4' : '4 4'
  }}).bindPopup(`<b>${{u.title}}</b><br><span class="badge d-${{gp.difficulty_tier}}">${{gp.difficulty_symbol}} ${{gp.difficulty}}</span>${{renderProfileSVG(gp)}}`).addTo(isUnnamed ? unnamedGroup : osmGroup);
  unnamedLayerById[u.id] = line;
}});

// Tile grid overlay
const gridGroup = L.layerGroup();
DATA.tiles.forEach(t => {{
  const tb = [[t.bounds_wgs84[0], t.bounds_wgs84[1]], [t.bounds_wgs84[2], t.bounds_wgs84[3]]];
  L.rectangle(tb, {{ color: '#ffffff', weight: 1, fillOpacity: 0.03, dashArray: '3 5' }})
    .bindTooltip(`${{t.tile_id}} (#${{t.stage3_rank}}) | Clear-cut ${{t.clearcut_pct}}% | Ridge ${{t.ridge_p97}}`)
    .on('click', () => openModal(t.tile_id, `tiles/tile_${{t.tile_id}}_composite.png`, `tiles/tile_${{t.tile_id}}_naip_dnr.png`))
    .addTo(gridGroup);
}});

// Target center marker
L.circleMarker([DATA.meta.center_lat, DATA.meta.center_lon], {{
  radius: 6, color: '#ff7b72', fillColor: '#ff7b72', fillOpacity: 0.9, weight: 2
}}).bindTooltip('Target Coordinate').addTo(map);

// AI Candidates layer
const candGroup = L.layerGroup().addTo(map);
const rejGroup = L.layerGroup();
const candMarkerById = {{}};

DATA.candidates.forEach(c => {{
  const isHigh = c.is_mtb_candidate && c.confidence >= 0.7;
  const color = !c.is_mtb_candidate ? '#8b949e' : (isHigh ? '#3fb950' : '#e3b341');
  const grp = c.is_mtb_candidate ? candGroup : rejGroup;
  const gp = c.gradient_profile;
  const popHtml = `<b>${{c.title}}</b><br>${{c.classification}} (${{Math.round(c.confidence*100)}}%) ${{gp ? `· <b>${{gp.difficulty}}</b>` : ''}}<br><small>${{c.lat}}, ${{c.lon}}</small><br>${{c.rationale}}${{renderProfileSVG(gp)}}`;

  if (c.line_lonlat && c.line_lonlat.length >= 2) {{
    L.polyline(c.line_lonlat.map(p => [p[1], p[0]]), {{
      color, weight: isHigh ? 4 : 3, opacity: 0.92
    }}).bindPopup(popHtml).addTo(grp);
  }}
  const marker = L.circleMarker([c.lat, c.lon], {{
    radius: isHigh ? 8 : 6, color: '#0d1117', weight: 2, fillColor: color, fillOpacity: 0.95
  }}).bindPopup(popHtml).addTo(grp);
  candMarkerById[c.id] = marker;
}});

const mtbCount = DATA.candidates.filter(c => c.is_mtb_candidate).length;
document.getElementById('aoi-summary').textContent =
  `${{DATA.meta.center_lat.toFixed(5)}}, ${{DATA.meta.center_lon.toFixed(5)}} | ${{DATA.meta.ground_size_m}}m box | ${{mtbCount}} AI hits · ${{DATA.unnamed_profiles.length}} unnamed OSM paths`;

let activeTab = DATA.candidates.length > 0 ? 'all' : 'osm';
document.querySelectorAll('.tab').forEach(el => el.classList.toggle('active', el.dataset.tab === activeTab));
function setTab(tab) {{
  activeTab = tab;
  document.querySelectorAll('.tab').forEach(el => el.classList.toggle('active', el.dataset.tab === tab));
  renderList();
}}

function renderList() {{
  const listEl = document.getElementById('cand-list');
  listEl.innerHTML = '';

  if (activeTab === 'all' || activeTab === 'ai') {{
    DATA.candidates.forEach(c => {{
      const isHigh = c.is_mtb_candidate && c.confidence >= 0.7;
      const gp = c.gradient_profile;
      const card = document.createElement('div');
      card.className = 'card ' + (!c.is_mtb_candidate ? 'reject' : (isHigh ? '' : 'med'));
      const badgeCls = !c.is_mtb_candidate ? 'b-rej' : (isHigh ? 'b-high' : 'b-med');
      const diffBadge = gp ? `<span class="badge d-${{gp.difficulty_tier}}">${{gp.difficulty_symbol}} ${{gp.difficulty}}</span>` : '';
      const gmaps = `https://www.google.com/maps/@?api=1&map_action=map&center=${{c.lat}},${{c.lon}}&zoom=17&basemap=satellite`;
      const caltopo = `https://caltopo.com/map.html#ll=${{c.lat}},${{c.lon}}&z=16&b=sat`;
      card.innerHTML = `
        <div class="card-hdr">
          <div class="card-title">${{c.title}}</div>
          <div class="badges">${{diffBadge}}<span class="badge ${{badgeCls}}">${{Math.round(c.confidence*100)}}%</span></div>
        </div>
        <div class="tags">${{c.classification}} · Tile ${{c.tile_id}} (${{(c.grid_cells||[]).join(',')}}) · CC ${{c.clearcut_pct}}% ${{c.visible_in_lidar ? '· LiDAR ✓' : ''}}</div>
        <div class="rationale">${{c.rationale}}</div>
        ${{renderProfileSVG(gp)}}
        <div class="links">
          <a href="#" onclick="event.stopPropagation(); openModal('${{c.tile_id}} — ${{c.title.replace(/'/g, '')}}', '${{c.composite_rel}}', '${{c.supp_rel}}'); return false;">Inspect 3-Panel</a>
          <a href="${{gmaps}}" target="_blank" onclick="event.stopPropagation()">Google Maps</a>
          <a href="${{caltopo}}" target="_blank" onclick="event.stopPropagation()">CalTopo</a>
        </div>`;
      card.onclick = () => {{
        map.setView([c.lat, c.lon], 17);
        if (candMarkerById[c.id]) candMarkerById[c.id].openPopup();
      }};
      listEl.appendChild(card);
    }});
  }}

  if (activeTab === 'all' || activeTab === 'osm') {{
    DATA.unnamed_profiles.forEach(u => {{
      const gp = u.gradient_profile;
      const isUnnamed = u.is_unnamed_path !== false;
      const card = document.createElement('div');
      card.className = 'card ' + (isUnnamed ? 'osm' : 'osm-named');
      const gmaps = `https://www.google.com/maps/@?api=1&map_action=map&center=${{u.lat}},${{u.lon}}&zoom=16&basemap=satellite`;
      const osmLink = `https://www.openstreetmap.org/way/${{u.osm_id}}`;
      const subLabel = isUnnamed ? 'Unnamed OSM Path (likely rider-traced / unmarked trail)' : 'Named OSM Trail (reference downhill/climb profile)';
      card.innerHTML = `
        <div class="card-hdr">
          <div class="card-title">${{u.title}}</div>
          <div class="badges"><span class="badge d-${{gp.difficulty_tier}}">${{gp.difficulty_symbol}} ${{gp.difficulty}}</span></div>
        </div>
        <div class="tags">${{subLabel}} · Elev ${{gp.elev_min_m}}m–${{gp.elev_max_m}}m</div>
        ${{renderProfileSVG(gp)}}
        <div class="links">
          <a href="${{osmLink}}" target="_blank" onclick="event.stopPropagation()">OSM History</a>
          <a href="${{gmaps}}" target="_blank" onclick="event.stopPropagation()">Google Maps</a>
        </div>`;
      card.onclick = () => {{
        const layer = unnamedLayerById[u.id];
        if (layer) {{
          map.fitBounds(layer.getBounds(), {{ padding: [50, 50], maxZoom: 17 }});
          layer.openPopup();
        }}
      }};
      listEl.appendChild(card);
    }});
  }}
}}
renderList();

document.getElementById('base-select').onchange = e => baseLayer.setUrl(rasterFiles[e.target.value]);
document.getElementById('overlay-select').onchange = e => {{
  const v = e.target.value;
  if (v === 'none') map.removeLayer(blendLayer);
  else {{ blendLayer.setUrl(rasterFiles[v]); if (!map.hasLayer(blendLayer)) blendLayer.addTo(map); }}
}};
document.getElementById('op-slider').oninput = e => {{
  const val = Number(e.target.value);
  document.getElementById('op-val').textContent = val + '%';
  blendLayer.setOpacity(val / 100);
}};
document.getElementById('chk-osm').onchange = e => e.target.checked ? osmGroup.addTo(map) : map.removeLayer(osmGroup);
document.getElementById('chk-unnamed').onchange = e => e.target.checked ? unnamedGroup.addTo(map) : map.removeLayer(unnamedGroup);
document.getElementById('chk-grid').onchange = e => e.target.checked ? gridGroup.addTo(map) : map.removeLayer(gridGroup);
document.getElementById('chk-rej').onchange = e => e.target.checked ? rejGroup.addTo(map) : map.removeLayer(rejGroup);

function openModal(title, img1, img2) {{
  document.getElementById('modal-title').textContent = title;
  document.getElementById('modal-img1').src = img1;
  document.getElementById('modal-img2').src = img2;
  document.getElementById('modal').classList.add('open');
}}
function closeModal() {{ document.getElementById('modal').classList.remove('open'); }}
document.addEventListener('keydown', e => {{ if (e.key === 'Escape') closeModal(); }});
</script>
</body>
</html>
"""
