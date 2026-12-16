"""Build interactive Lookout Mountain 1m LiDAR gradient-highlighted trail & climb-planner map."""
from __future__ import annotations

import html
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from geo import BBox3857
from report import _bilinear_sample, _haversine_m, classify_mtb_difficulty

OUT_DIR = Path("data/lookout_mtn_zone")
META = json.loads((OUT_DIR / "meta.json").read_text(encoding="utf-8"))
DEM = np.load(OUT_DIR / "lidar_dem.npy")
RAW = json.loads((OUT_DIR / "osm_raw.json").read_text(encoding="utf-8"))

XMIN, YMIN, XMAX, YMAX = META["bbox_3857"]
AOI_BBOX = BBox3857(
    xmin=XMIN, ymin=YMIN, xmax=XMAX, ymax=YMAX,
    center_lat=META["center_lat"], center_lon=META["center_lon"],
    ground_width_m=META["ground_size_m"], ground_height_m=META["ground_size_m"],
)
S_B, W_B, N_B, E_B = META["bbox_wgs84"]
H_DEM, W_DEM = DEM.shape

NODES: Dict[int, Tuple[float, float]] = {
    el["id"]: (el["lon"], el["lat"])
    for el in RAW["elements"]
    if el["type"] == "node"
}
WAYS_RAW: Dict[int, dict] = {
    el["id"]: el
    for el in RAW["elements"]
    if el["type"] == "way"
}


def sample_elev(lon: float, lat: float) -> float:
    px, py = AOI_BBOX.lonlat_to_pixel(lon, lat, W_DEM, H_DEM)
    return _bilinear_sample(DEM, px, py)


def profile_polyline(
    coords_lonlat: List[Tuple[float, float]],
    step_m: float = 10.0,
    orient_downhill: bool = True,
    keep_exact_direction: bool = False,
) -> Optional[dict]:
    """Sample 1m LiDAR DEM along polyline and return full gradient stats + per-point profile array."""
    pts_lat: List[float] = []
    pts_lon: List[float] = []
    dists: List[float] = []
    elevs: List[float] = []
    cum_d = 0.0

    for i in range(len(coords_lonlat) - 1):
        lon0, lat0 = coords_lonlat[i]
        lon1, lat1 = coords_lonlat[i + 1]
        seg_len = _haversine_m(lat0, lon0, lat1, lon1)
        if seg_len < 0.4:
            continue
        n_sub = max(1, int(math.ceil(seg_len / step_m)))
        for k in range(n_sub + (1 if i == len(coords_lonlat) - 2 else 0)):
            t = k / n_sub
            lon = lon0 + (lon1 - lon0) * t
            lat = lat0 + (lat1 - lat0) * t
            z = sample_elev(lon, lat)
            if math.isfinite(z):
                pts_lat.append(lat)
                pts_lon.append(lon)
                dists.append(cum_d + seg_len * t)
                elevs.append(z)
        cum_d += seg_len

    if len(dists) < 3:
        return None

    d0 = dists[0]
    d_arr = np.array([d - d0 for d in dists], dtype=np.float64)
    z_raw = np.array(elevs, dtype=np.float64)
    total_len = float(d_arr[-1])
    if total_len < 25.0:
        return None

    # Smooth elevation gently (~20-30m window) to remove 1m LiDAR canopy/micro-jitter
    if len(z_raw) >= 5:
        kernel = np.array([0.2, 0.6, 0.2], dtype=np.float64)
        z_sm = np.convolve(np.pad(z_raw, 1, mode="edge"), kernel, mode="valid")
    else:
        z_sm = z_raw.copy()

    if not keep_exact_direction and orient_downhill and z_sm[0] < z_sm[-1]:
        z_sm = z_sm[::-1]
        d_arr = total_len - d_arr[::-1]
        pts_lat = pts_lat[::-1]
        pts_lon = pts_lon[::-1]

    dd = np.diff(d_arr)
    dz = np.diff(z_sm)
    valid = dd > 0.5
    if not np.any(valid):
        return None

    seg_grades = np.where(valid, (dz / np.maximum(dd, 0.5)) * 100.0, 0.0)
    abs_grades = np.abs(seg_grades[valid])
    weights = dd[valid]
    avg_grade = float(np.average(abs_grades, weights=weights))
    p90_grade = float(np.percentile(abs_grades, 90))

    win30 = max(1, int(round(30.0 / step_m)))
    if len(z_sm) > win30:
        dz_w = z_sm[win30:] - z_sm[:-win30]
        dd_w = np.maximum(d_arr[win30:] - d_arr[:-win30], 1.0)
        max_30m = float(np.max(np.abs(dz_w / dd_w) * 100.0))
    else:
        max_30m = float(abs((z_sm[-1] - z_sm[0]) / max(total_len, 1.0)) * 100.0)

    win50 = max(1, int(round(50.0 / step_m)))
    if len(z_sm) > win50:
        dz_w50 = z_sm[win50:] - z_sm[:-win50]
        dd_w50 = np.maximum(d_arr[win50:] - d_arr[:-win50], 1.0)
        max_50m = float(np.max(np.abs(dz_w50 / dd_w50) * 100.0))
    else:
        max_50m = max_30m

    pct_over_18 = float(np.sum(weights[abs_grades >= 18.0]) / np.sum(weights) * 100.0)
    pct_over_22 = float(np.sum(weights[abs_grades >= 22.0]) / np.sum(weights) * 100.0)
    pct_over_28 = float(np.sum(weights[abs_grades >= 28.0]) / np.sum(weights) * 100.0)

    gain_m = float(np.sum(np.clip(dz[valid], 0.0, None)))
    loss_m = float(np.sum(np.clip(-dz[valid], 0.0, None)))
    net_m = float(z_sm[-1] - z_sm[0])
    net_slope_pct = abs(net_m) / max(total_len, 1.0) * 100.0
    diff = classify_mtb_difficulty(avg_grade, max_30m)

    # Downsample to <= 160 points for smooth map segments & crisp SVG without huge HTML bloat
    n_pts = len(z_sm)
    if n_pts > 160:
        idxs = np.linspace(0, n_pts - 1, 160).round().astype(int)
        idxs = np.unique(idxs)
    else:
        idxs = np.arange(n_pts)

    # Compact point tuples: [lat, lon, dist_m, elev_m, grade_pct]
    out_pts: List[List[float]] = []
    for k, idx in enumerate(idxs):
        if k == 0:
            g = float(seg_grades[0]) if len(seg_grades) else 0.0
        else:
            prev = idxs[k - 1]
            span = max(float(d_arr[idx] - d_arr[prev]), 0.5)
            g = float((z_sm[idx] - z_sm[prev]) / span * 100.0)
        out_pts.append([
            round(float(pts_lat[idx]), 6),
            round(float(pts_lon[idx]), 6),
            round(float(d_arr[idx]), 1),
            round(float(z_sm[idx]), 1),
            round(g, 1),
        ])

    return {
        "length_m": round(total_len, 1),
        "length_mi": round(total_len / 1609.344, 2),
        "length_ft": int(round(total_len * 3.28084)),
        "elev_start_m": round(float(z_sm[0]), 1),
        "elev_end_m": round(float(z_sm[-1]), 1),
        "elev_min_m": round(float(np.min(z_sm)), 1),
        "elev_max_m": round(float(np.max(z_sm)), 1),
        "elev_min_ft": int(round(float(np.min(z_sm)) * 3.28084)),
        "elev_max_ft": int(round(float(np.max(z_sm)) * 3.28084)),
        "gain_m": round(gain_m, 1),
        "gain_ft": int(round(gain_m * 3.28084)),
        "loss_m": round(loss_m, 1),
        "loss_ft": int(round(loss_m * 3.28084)),
        "net_m": round(net_m, 1),
        "net_slope_pct": round(net_slope_pct, 1),
        "avg_grade_pct": round(avg_grade, 1),
        "p90_grade_pct": round(p90_grade, 1),
        "max_30m_grade_pct": round(max_30m, 1),
        "max_50m_grade_pct": round(max_50m, 1),
        "pct_over_18": round(pct_over_18, 1),
        "pct_over_22": round(pct_over_22, 1),
        "pct_over_28": round(pct_over_28, 1),
        "difficulty": diff["rating"],
        "difficulty_tier": diff["tier"],
        "difficulty_symbol": diff["symbol"],
        "points": out_pts,
    }


def classify_role(hw: str, prof: dict) -> Tuple[str, str]:
    """Return (role_code, human_reason) -> 'road' | 'climbing_trail' | 'downhill_trail'."""
    if hw in {"service", "track", "unclassified", "residential", "tertiary", "secondary"}:
        return "road", f"OSM {hw} road (avg {prof['avg_grade_pct']}%, max30m {prof['max_30m_grade_pct']}%)"

    # Downhill detection: overall pitch OR sustained steep pitches (>=22% mileage / 50m pitch)
    avg_g = prof["avg_grade_pct"]
    p22 = prof["pct_over_22"]
    p18 = prof["pct_over_18"]
    m50 = prof["max_50m_grade_pct"]
    net_s = prof["net_slope_pct"]

    if avg_g >= 12.0 or p22 >= 10.0 or (m50 >= 26.0 and p18 >= 15.0) or net_s >= 12.5:
        reasons = []
        if avg_g >= 12.0:
            reasons.append(f"steep avg {avg_g}%")
        if p22 >= 10.0:
            reasons.append(f"{p22}% of trail >=22%")
        if m50 >= 26.0:
            reasons.append(f"50m pitch {m50}%")
        return "downhill_trail", "Downhill (" + ", ".join(reasons[:2]) + ")"

    return (
        "climbing_trail",
        f"Pedalable / Two-Way (avg {avg_g}%, only {p22}% >=22%)",
    )


def zone_label(lat: float, lon: float) -> str:
    """Rough sub-zone tag for Lookout Mountain sidebar grouping."""
    if lat > 48.701 and lon < -122.382:
        return "South Galbraith (Border)"
    if lat > 48.703:
        return "North Lookout Preserve"
    if lat < 48.686 and lon > -122.381 and lon < -122.368:
        return "South Trails"
    if lon <= -122.381 and lat <= 48.696:
        return "West Trails / #5251282"
    if lon >= -122.369 and lat <= 48.703:
        return "Summit / East Ridge"
    return "Upper Lookout Ridge"


# 1. Profile all individual OSM trails & forest roads inside the Lookout Mountain zone
items: List[dict] = []
KEY_ROADS_ALLOW_RES = {5262976, 5258801, 258916690}  # Samish Way, Manley Rd, Plantation Rd

for wid, el in WAYS_RAW.items():
    tags = el.get("tags", {})
    hw = tags.get("highway")
    if not hw or hw in {"motorway", "motorway_link"}:
        continue
    is_trail = hw in {"path", "footway", "cycleway", "bridleway", "steps"}
    is_forest_road = hw in {"service", "track", "unclassified"} or wid in KEY_ROADS_ALLOW_RES
    if not (is_trail or is_forest_road):
        continue

    nds = [nid for nid in el.get("nodes", []) if nid in NODES]
    if len(nds) < 2:
        continue
    coords = [NODES[nid] for nid in nds]
    inside = [c for c in coords if S_B <= c[1] <= N_B and W_B <= c[0] <= E_B]
    if len(inside) < 2:
        continue

    mid_lon = sum(c[0] for c in inside) / len(inside)
    mid_lat = sum(c[1] for c in inside) / len(inside)
    # Exclude far-NE Sudden Valley subdivision driveways/trails & far-SW Lake Samish Park across I-5
    if mid_lat > 48.702 and mid_lon > -122.345 and not is_trail:
        continue
    if mid_lon < -122.398 and mid_lat < 48.682:
        continue

    prof = profile_polyline(coords, step_m=10.0, orient_downhill=True)
    if not prof or prof["length_m"] < 40.0:
        continue

    role, role_reason = classify_role(hw, prof)
    w_name = tags.get("name", "").strip()
    ztag = zone_label(mid_lat, mid_lon)

    # Give intuitive display titles to key unnamed ways
    custom_titles = {
        375553526: "South Trail West (way/375553526)",
        283336450: "South Trail East — Upper Ridge (way/283336450)",
        283336449: "South Trail East — Middle (way/283336449)",
        283336448: "South Trail East — Lower to Manley Rd (way/283336448)",
        384080449: "South Trail West — Lower Extension (way/384080449)",
        5251282: "Service Road #5251282 (Samish Way Climb)",
        381334494: "West Climb Road Link (way/381334494)",
        381334503: "West Upper Service Road (way/381334503)",
        381334518: "West Spur to Trail #283336466 (way/381334518)",
        381334522: "Upper Spur to Bridge #997240666 (way/381334522)",
        225433358: "Main West-to-Summit Gravel Track (way/225433358)",
        5250362: "LM-2000 Road (North Summit Climb)",
        997240666: "West-to-Bench Switchback Bridge (way/997240666)",
        283336505: "530m Contour Traverse (way/283336505)",
        1225801748: "Upper West Ridge Descent (way/1225801748)",
        1225801749: "Mid-West Ridge Descent (way/1225801749)",
        283336462: "Central West Steep Line (way/283336462)",
        283336466: "Mid-West Line from #381334518 (way/283336466)",
        1225801750: "Mid-West Parallel Chute (way/1225801750)",
        1225801751: "Lower West Line to #5251282 (way/1225801751)",
        381334489: "Lower SW Line inside #5251282 (way/381334489)",
        381334542: "Bottom SW Exit to #5251282 (way/381334542)",
        381334532: "Lower #5251282 Connector (way/381334532)",
        392509380: "NW Flank Descent (way/392509380)",
        375400722: "Far-West Line to Samish Way (way/375400722)",
        283336432: "Summit West Ridge Descent (way/283336432)",
        283336434: "Summit NE Ridge Descent (way/283336434)",
        1225801752: "North Fall-Line Chute (way/1225801752)",
    }

    if wid in custom_titles:
        title = custom_titles[wid]
    elif w_name:
        title = f"{w_name} (way/{wid})"
    else:
        title = f"Unnamed {hw.title()} (way/{wid})"

    items.append({
        "id": f"way_{wid}",
        "osm_id": wid,
        "title": title,
        "name": w_name,
        "highway": hw,
        "bicycle": tags.get("bicycle", ""),
        "role": role,
        "role_reason": role_reason,
        "zone": ztag,
        "is_featured_5251282": wid == 5251282,
        "mid_lat": round(mid_lat, 5),
        "mid_lon": round(mid_lon, 5),
        "profile": prof,
    })


# 2. Build Stitched Featured Routes (Two South Trails, West Lines, and 4 Climb Plans!)
def stitch_ways(way_slices: List[Tuple[int, Optional[int], Optional[int], bool]]) -> List[Tuple[float, float]]:
    """
    Concatenate ordered slices of OSM ways into one continuous (lon, lat) polyline.
    Each tuple: (way_id, start_node_id_or_None, end_node_id_or_None, reverse_if_no_nodes)
    """
    out: List[Tuple[float, float]] = []
    for wid, n_start, n_end, rev in way_slices:
        nds = [nid for nid in WAYS_RAW[wid]["nodes"] if nid in NODES]
        if n_start is not None or n_end is not None:
            i0 = nds.index(n_start) if n_start in nds else 0
            i1 = nds.index(n_end) if n_end in nds else len(nds) - 1
            if i0 <= i1:
                sub = nds[i0 : i1 + 1]
            else:
                sub = nds[i1 : i0 + 1][::-1]
        else:
            sub = nds[::-1] if rev else nds
        coords = [NODES[nid] for nid in sub]
        if out and _haversine_m(out[-1][1], out[-1][0], coords[0][1], coords[0][0]) < 1.0:
            coords = coords[1:]
        out.extend(coords)
    return out


def shared_node(w1: int, w2: int) -> Optional[int]:
    s2 = set(WAYS_RAW[w2]["nodes"])
    for n in WAYS_RAW[w1]["nodes"]:
        if n in s2:
            return n
    return None


# Verify key junction nodes dynamically so stitched routes are 100% exact
n_525_base = WAYS_RAW[5251282]["nodes"][-1]  # Samish Way junction
n_525_494 = shared_node(5251282, 381334494)
n_494_503 = shared_node(381334494, 381334503)
n_503_518 = shared_node(381334503, 381334518)
n_503_522 = shared_node(381334503, 381334522)
n_522_666 = shared_node(381334522, 997240666)
n_666_466 = shared_node(997240666, 668035466)
n_466_667 = shared_node(668035466, 997240667)
n_667_505 = shared_node(997240667, 283336505)
n_505_358 = shared_node(283336505, 225433358)
n_358_450 = shared_node(225433358, 283336450)
n_450_526 = shared_node(283336450, 375553526)
n_450_449 = shared_node(283336450, 283336449)
n_449_448 = shared_node(283336449, 283336448)
n_526_459 = shared_node(375553526, 283336459)
n_459_449l = shared_node(283336459, 384080449)
n_525_samish = shared_node(5251282, 5262976)
n_samish_722 = shared_node(5262976, 375400722)
n_722_358 = shared_node(375400722, 225433358)
n_748_749 = shared_node(1225801748, 1225801749)
n_749_462 = shared_node(1225801749, 283336462)
n_462_751 = shared_node(283336462, 1225801751)
n_466w_462 = shared_node(283336466, 283336462)

curated_defs = [
    {
        "id": "cur_south_west",
        "kind": "descent",
        "badge": "SOUTH TRAIL #1 (WEST)",
        "title": "South Trail West — Full Descent (way/375553526 → Lower)",
        "desc": "Starts at the 48.6841, -122.3743 junction (1,737 ft) and drops south via sustained 25–49% loam pitches and a 60% chute (way/375553526) down to the lower service spur & extension (way/384080449).",
        "coords": stitch_ways([
            (375553526, n_450_526, n_526_459, False),
            (283336459, n_526_459, n_459_449l, False),
            (384080449, n_459_449l, WAYS_RAW[384080449]["nodes"][-1], False),
        ]),
        "keep_dir": True,
    },
    {
        "id": "cur_south_east",
        "kind": "descent",
        "badge": "SOUTH TRAIL #2 (EAST)",
        "title": "South Trail East — Full Descent to Manley Rd (way/283336450 → 449 → 448)",
        "desc": "Starts at the same 48.6841, -122.3743 junction (1,737 ft) and plunges straight south down way/283336450 (south tail), way/283336449, and way/283336448 all the way to Manley Rd (427 ft).",
        "coords": stitch_ways([
            (283336450, n_450_526, n_450_449, False),
            (283336449, n_450_449, n_449_448, False),
            (283336448, n_449_448, WAYS_RAW[283336448]["nodes"][0], False),
        ]),
        "keep_dir": True,
    },
    {
        "id": "cur_west_full",
        "kind": "descent",
        "badge": "WEST FULL DESCENT",
        "title": "Upper West Ridge → #5251282 (way/1225801748 → 1749 → 462 → 1751)",
        "desc": "Full top-to-bottom west descent from the 528m (1,732 ft) bench down through the west trail hub (48.6836, -122.3863) back onto service road #5251282.",
        "coords": stitch_ways([
            (1225801748, WAYS_RAW[1225801748]["nodes"][0], n_748_749, False),
            (1225801749, n_748_749, n_749_462, False),
            (283336462, n_749_462, n_462_751, False),
            (1225801751, n_462_751, WAYS_RAW[1225801751]["nodes"][-1], False),
        ]),
        "keep_dir": True,
    },
    {
        "id": "cur_west_mid",
        "kind": "descent",
        "badge": "MID-WEST LAP",
        "title": "Mid-West Descent from Road #381334518 → #5251282 (way/283336466 → 462 → 1751)",
        "desc": "Direct lap served 100% by service road #5251282 → #381334503 → #381334518 (1,342 ft), dropping steep double-black singletrack back to #5251282.",
        "coords": stitch_ways([
            (283336466, WAYS_RAW[283336466]["nodes"][-1], n_466w_462, False),
            (283336462, n_466w_462, n_462_751, False),
            (1225801751, n_462_751, WAYS_RAW[1225801751]["nodes"][-1], False),
        ]),
        "keep_dir": True,
    },
    {
        "id": "cur_climb_a",
        "kind": "climb",
        "badge": "CLIMB PLAN A (100% ROAD)",
        "title": "Climb A: Road #5251282 → #381334494 → #381334503 → #381334518 (to 1,342 ft)",
        "desc": "100% gravel/service road climb starting right off Samish Way on #5251282. Steady 9–12% road grade directly to the top of the Mid-West trails (#283336466 / #1225801750 / #283336462).",
        "coords": stitch_ways([
            (5251282, n_525_base, n_525_494, False),
            (381334494, n_525_494, n_494_503, False),
            (381334503, n_494_503, n_503_518, False),
            (381334518, n_503_518, WAYS_RAW[381334518]["nodes"][-1], False),
        ]),
        "keep_dir": True,
    },
    {
        "id": "cur_climb_b",
        "kind": "climb",
        "badge": "CLIMB PLAN B (VIA #5251282 + BRIDGE)",
        "title": "Climb B: Road #5251282 → #381334503 → Switchback Bridge #997240666 → South Trails Top",
        "desc": "Bridges the upper road dead-end (#381334522, 1,385 ft) up to the 530m bench (#283336505) & Top of the Two South Trails via #997240666 (10.1% net, 2 short steep pitches) → #668035466 → #997240667 → #283336505 → #225433358 → upper #283336450.",
        "coords": stitch_ways([
            (5251282, n_525_base, n_525_494, False),
            (381334494, n_525_494, n_494_503, False),
            (381334503, n_494_503, n_503_522, False),
            (381334522, n_503_522, n_522_666, False),
            (997240666, n_522_666, n_666_466, False),
            (668035466, n_666_466, n_466_667, False),
            (997240667, n_466_667, n_667_505, False),
            (283336505, n_667_505, n_505_358, False),
            (225433358, n_505_358, n_358_450, False),
            (283336450, n_358_450, n_450_526, False),
        ]),
        "keep_dir": True,
    },
    {
        "id": "cur_climb_c",
        "kind": "climb",
        "badge": "CLIMB PLAN C (MAIN TRACK #225433358)",
        "title": "Climb C: Samish Way → #375400722 Bypass → Main Track #225433358 → South Trails Top",
        "desc": "Avoids the Plantation Rifle Range remediation closure on lower Plantation Rd: climb 780m up #375400722 (steep 16% push/climb) to hit the mellow 7.9% main gravel track #225433358 all the way to the 528m West Ridge top & 561m South Trails top.",
        "coords": stitch_ways([
            (5262976, n_525_samish, n_samish_722, False),
            (375400722, n_samish_722, n_722_358, False),
            (225433358, n_722_358, n_358_450, False),
            (283336450, n_358_450, n_450_526, False),
        ]),
        "keep_dir": True,
    },
    {
        "id": "cur_climb_d",
        "kind": "climb",
        "badge": "CLIMB PLAN D (LM-2000 SUMMIT)",
        "title": "Climb D: Main Gravel Track #225433358 Full Climb (Plantation Gate → 717m Upper Ridge)",
        "desc": "Full 7.8 km steady 7.9% gravel track (#225433358, bicycle=yes) from 743 ft up to 2,352 ft near Lookout Summit. Note: lower access via Plantation Rd passes the Plantation Rifle Range remediation project (check active gate/closure).",
        "coords": stitch_ways([
            (225433358, WAYS_RAW[225433358]["nodes"][-1], WAYS_RAW[225433358]["nodes"][0], False),
        ]),
        "keep_dir": True,
    },
]

curated_routes: List[dict] = []
for cd in curated_defs:
    prof = profile_polyline(cd["coords"], step_m=12.0, orient_downhill=False, keep_exact_direction=True)
    if prof:
        curated_routes.append({
            "id": cd["id"],
            "kind": cd["kind"],
            "badge": cd["badge"],
            "title": cd["title"],
            "desc": cd["desc"],
            "profile": prof,
        })

# Sort individual items: featured / south / west first, then by length desc
zone_priority = {
    "South Trails": 0,
    "West Trails / #5251282": 1,
    "Upper Lookout Ridge": 2,
    "Summit / East Ridge": 3,
    "North Lookout Preserve": 4,
    "South Galbraith (Border)": 5,
}
items.sort(key=lambda x: (0 if x["is_featured_5251282"] else 1, zone_priority.get(x["zone"], 9), -x["profile"]["length_m"]))

# Reference waypoints
waypoints = [
    {"lat": 48.68409, "lon": -122.37430, "color": "#f43f5e", "title": "Two South Trails Start", "desc": "Elev ~1,737 ft (529m). Junction of South Trail West (way/375553526) & South Trail East (way/283336450→449→448)."},
    {"lat": 48.68359, "lon": -122.38628, "color": "#fb923c", "title": "West Trails Hub", "desc": "Dense network of steep downhill singletrack (way/283336462, 466, 1225801748–1751) above service road #5251282."},
    {"lat": 48.68468, "lon": -122.39347, "color": "#facc15", "title": "Service Road #5251282 Start", "desc": "Elev 478 ft (146m) off Samish Way. Main southern gravel climb road (bicycle=yes, avg 9.0%)."},
    {"lat": 48.68866, "lon": -122.36073, "color": "#38bdf8", "title": "Lookout Mountain Summit", "desc": "Elev 2,677 ft (816m). Top of LM-2000 Road and summit descents (way/283336432 & 283336434)."},
    {"lat": 48.68964, "lon": -122.40125, "color": "#4ade80", "title": "Lake Samish Park & Ride", "desc": "Public WSDOT parking (19 spaces) right off South Samish Way & Plantation Rd."},
    {"lat": 48.69260, "lon": -122.39600, "color": "#ef4444", "title": "Plantation Rifle Range Closure", "desc": "OSM tags Plantation Rifle Range Environmental Remediation Project (construction) right at the lower end of Plantation Rd / way/225433358."},
]

# Export clean summary JSON
summary = {
    "counts": {
        "total": len(items),
        "roads": sum(1 for x in items if x["role"] == "road"),
        "climbing_trails": sum(1 for x in items if x["role"] == "climbing_trail"),
        "downhill_trails": sum(1 for x in items if x["role"] == "downhill_trail"),
    },
    "curated_routes": [
        {k: v for k, v in r.items() if k != "profile"} | {k: v for k, v in r["profile"].items() if k != "points"}
        for r in curated_routes
    ],
    "items": [
        {k: v for k, v in x.items() if k != "profile"} | {k: v for k, v in x["profile"].items() if k != "points"}
        for x in items
    ],
}
(OUT_DIR / "lookout_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

# Export GPX with curated climb/descent routes + all Lookout Mountain trails
gpx_lines = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<gpx version="1.1" creator="TrailFinderLookoutMtn" xmlns="http://www.topografix.com/GPX/1/1">',
]
for wp in waypoints:
    gpx_lines.append(f'  <wpt lat="{wp["lat"]}" lon="{wp["lon"]}"><name>{html.escape(wp["title"])}</name><desc>{html.escape(wp["desc"])}</desc></wpt>')
for r in curated_routes:
    p = r["profile"]
    nm = html.escape(f"[{r['badge']}] {r['title']} ({p['length_mi']}mi, +{p['gain_ft']}ft / -{p['loss_ft']}ft, avg {p['avg_grade_pct']}%)")
    gpx_lines.append(f"  <trk><name>{nm}</name><trkseg>")
    for pt in p["points"]:
        gpx_lines.append(f'    <trkpt lat="{pt[0]}" lon="{pt[1]}"><ele>{pt[3]}</ele></trkpt>')
    gpx_lines.append("  </trkseg></trk>")
for x in items:
    if x["role"] == "road" and not x["is_featured_5251282"] and x["osm_id"] not in {381334494, 381334503, 225433358, 5250362}:
        continue
    p = x["profile"]
    role_lbl = "ROAD" if x["role"] == "road" else ("CLIMB" if x["role"] == "climbing_trail" else "DH")
    nm = html.escape(f"[{role_lbl} | {p['difficulty']} {p['avg_grade_pct']}%] {x['title']}")
    gpx_lines.append(f"  <trk><name>{nm}</name><trkseg>")
    for pt in p["points"]:
        gpx_lines.append(f'    <trkpt lat="{pt[0]}" lon="{pt[1]}"><ele>{pt[3]}</ele></trkpt>')
    gpx_lines.append("  </trkseg></trk>")
gpx_lines.append("</gpx>")
(OUT_DIR / "lookout_mtn_zone.gpx").write_text("\n".join(gpx_lines), encoding="utf-8")

# Build interactive HTML viewer with segment-by-segment gradient highlighting + scrubbable elevation dock
payload = json.dumps({
    "bounds": [[S_B, W_B], [N_B, E_B]],
    "focus_bounds": [[48.667, -122.398], [48.704, -122.338]],
    "waypoints": waypoints,
    "curated": curated_routes,
    "items": items,
}, separators=(",", ":"))

html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Lookout Mountain Zone — 1m LiDAR Gradient Map &amp; Climb Planner</title>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: #0d1117; color: #e6edf3; display: flex; height: 100vh; overflow: hidden; }}
  #sidebar {{ width: 410px; background: #161b22; border-right: 1px solid #30363d; display: flex; flex-direction: column; overflow: hidden; flex-shrink: 0; z-index: 1200; }}
  #sidebar header {{ padding: 12px 14px; border-bottom: 1px solid #30363d; display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; }}
  #close-drawer {{ display: none; padding: 4px 8px; font-size: 13px; }}
  #menu-btn {{ display: none; }}
  #gps-btn.tracking {{ background: #153e75; border-color: #3b82f6; color: #93c5fd; }}
  #gps-btn.following {{ background: #1d4ed8; border-color: #60a5fa; color: #ffffff; }}
  #gps-toast {{ display: none; position: absolute; bottom: 12px; left: 50%; transform: translateX(-50%); z-index: 1000; background: rgba(22,27,34,0.95); border: 1px solid #30363d; color: #e6edf3; padding: 7px 12px; border-radius: 8px; font-size: 12px; max-width: 92%; text-align: center; box-shadow: 0 4px 14px rgba(0,0,0,0.45); }}
  #gps-toast.warn {{ border-color: #d29922; color: #facc15; }}
  #gps-toast.err {{ border-color: #f43f5e; color: #fda4af; }}
  .gps-dot-wrap {{ position: relative; width: 22px; height: 22px; }}
  .gps-pulse {{ position: absolute; inset: 0; border-radius: 50%; background: rgba(59,130,246,0.45); animation: gpsPulse 2s ease-out infinite; }}
  .gps-core {{ position: absolute; left: 4px; top: 4px; width: 14px; height: 14px; border-radius: 50%; background: #2563eb; border: 2.5px solid #ffffff; box-shadow: 0 0 6px rgba(0,0,0,0.6); }}
  @keyframes gpsPulse {{
    0% {{ transform: scale(0.7); opacity: 0.9; }}
    100% {{ transform: scale(2.4); opacity: 0; }}
  }}
  @media (max-width: 768px) {{
    #sidebar {{ position: fixed; inset: 0 auto 0 0; width: min(88vw, 370px); transform: translateX(-105%); transition: transform 0.2s ease; box-shadow: 6px 0 24px rgba(0,0,0,0.6); }}
    #sidebar.open {{ transform: translateX(0); }}
    #close-drawer, #menu-btn {{ display: inline-block; }}
    #legend {{ top: auto; bottom: 10px; right: 8px; padding: 6px 8px; font-size: 10px; line-height: 1.45; }}
    #profile-dock {{ height: 155px; padding: 6px 10px; }}
    #profile-dock.collapsed {{ height: 34px; overflow: hidden; }}
    #prof-hover {{ min-width: 0; text-align: left; font-size: 11px; }}
    #topbar {{ padding: 6px 8px; gap: 5px; }}
  }}
  #sidebar h1 {{ margin: 0 0 3px 0; font-size: 15px; color: #f0f6fc; }}
  #sidebar .sub {{ font-size: 11.5px; color: #8b949e; }}
  #filters {{ padding: 9px 12px; background: #12171e; border-bottom: 1px solid #30363d; font-size: 11.5px; }}
  .flt-row {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 6px; }}
  .flt-row:last-child {{ margin-bottom: 0; }}
  .pill {{ display: inline-flex; align-items: center; gap: 4px; background: #1c222b; border: 1px solid #30363d; border-radius: 99px; padding: 3px 9px; cursor: pointer; user-select: none; }}
  .pill input {{ margin: 0; cursor: pointer; }}
  select, input[type=text] {{ background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 4px 8px; font-size: 11.5px; }}
  #search-box {{ flex: 1; min-width: 120px; }}
  #tabs {{ display: flex; background: #0d1117; border-bottom: 1px solid #30363d; }}
  .tab {{ flex: 1; padding: 8px 4px; text-align: center; font-size: 11.5px; font-weight: 600; color: #8b949e; cursor: pointer; border-bottom: 2px solid transparent; }}
  .tab.active {{ color: #f0f6fc; border-bottom-color: #58a6ff; background: #161b22; }}
  #list {{ flex: 1; overflow-y: auto; padding: 8px 10px; }}
  .card {{ background: #1c222b; border: 1px solid #30363d; border-left: 4px solid #38bdf8; border-radius: 8px; padding: 9px 11px; margin-bottom: 8px; cursor: pointer; transition: background 0.12s, border-color 0.12s; }}
  .card:hover {{ background: #222a36; }}
  .card.selected {{ background: #1d2d44; border-color: #58a6ff; box-shadow: 0 0 0 1px #58a6ff; }}
  .card.role-climbing_trail {{ border-left-color: #4ade80; }}
  .card.role-downhill_trail {{ border-left-color: #f43f5e; }}
  .card.role-road {{ border-left-color: #38bdf8; }}
  .card.role-featured {{ border-left-color: #facc15; }}
  .card-hdr {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 6px; margin-bottom: 3px; }}
  .card-title {{ font-size: 12.5px; font-weight: 600; color: #f0f6fc; line-height: 1.3; }}
  .badges {{ display: flex; gap: 4px; flex-wrap: wrap; justify-content: flex-end; flex-shrink: 0; }}
  .badge {{ font-size: 10px; font-weight: 700; padding: 2px 6px; border-radius: 99px; white-space: nowrap; }}
  .b-road {{ background: #10324d; color: #38bdf8; }}
  .b-climb {{ background: #14432a; color: #4ade80; }}
  .b-dh {{ background: #471122; color: #fb7185; }}
  .b-gold {{ background: #4a3509; color: #facc15; }}
  .d-green {{ background: #174428; color: #4ade80; }}
  .d-blue {{ background: #153459; color: #60a5fa; }}
  .d-black {{ background: #3b200c; color: #fb923c; }}
  .d-double_black {{ background: #4c0d24; color: #fb7185; }}
  .meta {{ font-size: 11px; color: #9ca3af; line-height: 1.45; }}
  .desc {{ font-size: 11px; color: #c9d1d9; margin-top: 4px; line-height: 1.38; }}
  .stats-row {{ display: flex; gap: 10px; flex-wrap: wrap; font-size: 11px; color: #c9d1d9; margin-top: 4px; }}
  .stats-row b {{ color: #f0f6fc; }}
  #right {{ flex: 1; display: flex; flex-direction: column; min-width: 0; }}
  #topbar {{ display: flex; align-items: center; justify-content: space-between; padding: 7px 12px; background: #161b22; border-bottom: 1px solid #30363d; gap: 8px; flex-wrap: wrap; font-size: 12px; }}
  .btn-row {{ display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }}
  button {{ background: #21262d; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 4px 9px; cursor: pointer; font-size: 11.5px; font-weight: 600; }}
  button:hover {{ background: #30363d; }}
  button.active {{ background: #1f6feb; border-color: #388bfd; color: #fff; }}
  #map-wrap {{ flex: 1; position: relative; min-height: 0; }}
  #map {{ width: 100%; height: 100%; }}
  #legend {{ position: absolute; top: 10px; right: 10px; z-index: 800; background: rgba(22,27,34,0.93); border: 1px solid #30363d; border-radius: 8px; padding: 9px 11px; font-size: 11px; line-height: 1.65; }}
  .leg-row {{ display: flex; align-items: center; gap: 7px; }}
  .swatch {{ width: 18px; height: 4px; border-radius: 2px; display: inline-block; }}
  #profile-dock {{ height: 185px; background: #161b22; border-top: 1px solid #30363d; padding: 8px 14px 10px 14px; display: flex; flex-direction: column; flex-shrink: 0; }}
  #prof-hdr {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 4px; font-size: 12px; }}
  #prof-title {{ font-weight: 700; color: #f0f6fc; }}
  #prof-stats {{ display: flex; gap: 12px; flex-wrap: wrap; font-size: 11.5px; color: #c9d1d9; }}
  #prof-hover {{ font-size: 11.5px; color: #58a6ff; font-weight: 600; min-width: 260px; text-align: right; }}
  #chart-wrap {{ flex: 1; min-height: 0; position: relative; }}
  #elev-svg {{ width: 100%; height: 100%; display: block; cursor: crosshair; }}
</style>
</head>
<body>
<div id="sidebar">
  <header>
    <div>
      <h1>Lookout Mountain — 1m LiDAR Trail &amp; Climb Profiler</h1>
      <div class="sub" id="summary-sub"></div>
    </div>
    <button id="close-drawer" onclick="toggleDrawer(false)">✕</button>
  </header>
  <div id="filters">
    <div class="flt-row">
      <label class="pill"><input type="checkbox" id="f-dh" checked/> <span style="color:#fb7185">●</span> Downhill</label>
      <label class="pill"><input type="checkbox" id="f-climb" checked/> <span style="color:#4ade80">●</span> Climbing</label>
      <label class="pill"><input type="checkbox" id="f-road" checked/> <span style="color:#38bdf8">●</span> Roads</label>
      <label class="pill" title="Color roads segment-by-segment by grade instead of solid cyan"><input type="checkbox" id="f-road-grade"/> Grade-Color Roads</label>
    </div>
    <div class="flt-row">
      <select id="zone-sel">
        <option value="all">All Sub-Zones</option>
        <option value="South Trails">South Trails (48.684 S)</option>
        <option value="West Trails / #5251282">West Trails &amp; #5251282</option>
        <option value="Upper Lookout Ridge">Upper Lookout Ridge</option>
        <option value="Summit / East Ridge">Summit &amp; East Ridge</option>
        <option value="North Lookout Preserve">North Lookout Preserve</option>
        <option value="South Galbraith (Border)">South Galbraith (Border)</option>
      </select>
      <input type="text" id="search-box" placeholder="Search way ID or name..."/>
    </div>
  </div>
  <div id="tabs">
    <div class="tab active" data-tab="curated" onclick="setTab('curated')">Climb Plans &amp; Featured</div>
    <div class="tab" data-tab="trails" onclick="setTab('trails')">All Trails (<span id="cnt-trails"></span>)</div>
    <div class="tab" data-tab="roads" onclick="setTab('roads')">Roads (<span id="cnt-roads"></span>)</div>
  </div>
  <div id="list"></div>
</div>

<div id="right">
  <div id="topbar">
    <div class="btn-row">
      <button id="menu-btn" onclick="toggleDrawer(true)">☰ Trails</button>
      <button id="gps-btn" onclick="toggleGps()" title="Show your live device GPS location on the map">📍 GPS</button>
      <button id="gps-center-btn" onclick="centerOnGps()" style="display:none;" title="Re-center & follow live GPS">⌖</button>
      <button onclick="fitZone([48.667, -122.398], [48.704, -122.338])">Lookout Zone</button>
      <button onclick="fitZone([48.668, -122.382], [48.687, -122.371])">Two South Trails</button>
      <button onclick="fitZone([48.677, -122.396], [48.692, -122.380])">West &amp; #5251282</button>
      <button onclick="selectById('way_5251282')">Road #5251282</button>
    </div>
    <div class="btn-row">
      <select id="basemap-sel">
        <option value="cyclosm">CyclOSM (Bike)</option>
        <option value="topo" selected>OpenTopoMap (Contours)</option>
        <option value="esri">Esri Satellite</option>
        <option value="osm">OSM Standard</option>
      </select>
      <label><input type="checkbox" id="chk-dnr" checked/> LiDAR Hillshade</label>
      <input type="range" id="op-dnr" min="0" max="85" value="38" style="width:66px;" title="LiDAR Hillshade Opacity"/>
      <a href="lookout_mtn_zone.gpx" download style="color:#58a6ff;text-decoration:none;font-weight:600;margin-left:4px;">⬇ GPX</a>
    </div>
  </div>
  <div id="map-wrap">
    <div id="map"></div>
    <div id="gps-toast"></div>
    <div id="legend">
      <div style="font-weight:700;color:#f0f6fc;margin-bottom:2px;">1m LiDAR Gradient</div>
      <div class="leg-row"><span class="swatch" style="background:#4ade80;"></span> &lt; 10% (Green / Easy)</div>
      <div class="leg-row"><span class="swatch" style="background:#60a5fa;"></span> 10–18% (Blue / Mod)</div>
      <div class="leg-row"><span class="swatch" style="background:#fb923c;"></span> 18–28% (Black / Steep)</div>
      <div class="leg-row"><span class="swatch" style="background:#f43f5e;"></span> ≥ 28% (Dbl Black / Chute)</div>
      <div class="leg-row" style="margin-top:4px;"><span class="swatch" style="background:#38bdf8;"></span> Forest Road / Track</div>
      <div class="leg-row"><span class="swatch" style="background:#facc15;height:5px;"></span> Service Road #5251282</div>
    </div>
  </div>
  <div id="profile-dock">
    <div id="prof-hdr">
      <div>
        <button id="dock-toggle" onclick="toggleDock()" style="padding:2px 6px;font-size:10.5px;margin-right:6px;" title="Collapse/expand elevation chart">▾</button>
        <span id="prof-title">Click any trail, road, or Climb Plan to inspect its 1m LiDAR profile</span>
        <div id="prof-stats"></div>
      </div>
      <div id="prof-hover">Hover or drag elevation chart to scrub position &amp; grade</div>
    </div>
    <div id="chart-wrap">
      <svg id="elev-svg" preserveAspectRatio="none"></svg>
    </div>
  </div>
</div>

<script>
const DATA = {payload};
const map = L.map('map', {{ maxZoom: 19, minZoom: 12 }}).fitBounds(DATA.focus_bounds);

const basemaps = {{
  topo: L.tileLayer('https://{{s}}.tile.opentopomap.org/{{z}}/{{x}}/{{y}}.png', {{ maxZoom: 17, attribution: 'OpenTopoMap' }}),
  cyclosm: L.tileLayer('https://{{s}}.tile-cyclosm.openstreetmap.fr/cyclosm/{{z}}/{{x}}/{{y}}.png', {{ maxZoom: 19, attribution: 'CyclOSM / OSM' }}),
  esri: L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}', {{ maxZoom: 19, attribution: 'Esri' }}),
  osm: L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{ maxZoom: 19, attribution: 'OSM' }})
}};
let activeBase = basemaps.topo.addTo(map);
const dnrOverlay = L.imageOverlay('wa_dnr_hillshade.png', DATA.bounds, {{ opacity: 0.38 }}).addTo(map);

// Layers by role
const roadGroup = L.layerGroup().addTo(map);
const climbGroup = L.layerGroup().addTo(map);
const dhGroup = L.layerGroup().addTo(map);
const highlightGroup = L.layerGroup().addTo(map);
const wpGroup = L.layerGroup().addTo(map);

const hoverMarker = L.circleMarker([48.684, -122.375], {{
  radius: 7, color: '#ffffff', weight: 2.5, fillColor: '#ff7b72', fillOpacity: 1
}});

// Waypoints
DATA.waypoints.forEach(w => {{
  L.circleMarker([w.lat, w.lon], {{
    radius: 7, color: '#0d1117', weight: 2, fillColor: w.color, fillOpacity: 0.95
  }}).bindPopup(`<b>${{w.title}}</b><br>${{w.desc}}`).addTo(wpGroup);
}});

function gradeColor(gradePct) {{
  const g = Math.abs(gradePct);
  if (g >= 28) return '#f43f5e';
  if (g >= 18) return '#fb923c';
  if (g >= 10) return '#60a5fa';
  return '#4ade80';
}}

const itemById = {{}};
DATA.items.forEach(x => itemById[x.id] = x);
DATA.curated.forEach(x => itemById[x.id] = x);

function renderNetwork() {{
  roadGroup.clearLayers();
  climbGroup.clearLayers();
  dhGroup.clearLayers();
  const colorRoadsByGrade = document.getElementById('f-road-grade').checked;
  const zoneFilter = document.getElementById('zone-sel').value;

  DATA.items.forEach(item => {{
    if (zoneFilter !== 'all' && item.zone !== zoneFilter) return;
    const pts = item.profile.points;
    const grp = item.role === 'road' ? roadGroup : (item.role === 'climbing_trail' ? climbGroup : dhGroup);
    const tip = `<b>${{item.title}}</b><br>${{item.role_reason}}<br>Len: ${{item.profile.length_mi}} mi (${{item.profile.length_m}}m) · Avg ${{item.profile.avg_grade_pct}}% · Max30m ${{item.profile.max_30m_grade_pct}}%`;

    if (item.role === 'road' && !colorRoadsByGrade) {{
      const latlngs = pts.map(p => [p[0], p[1]]);
      const is525 = item.is_featured_5251282;
      if (is525) {{
        L.polyline(latlngs, {{ color: '#facc15', weight: 8, opacity: 0.55 }}).addTo(grp);
      }}
      const line = L.polyline(latlngs, {{
        color: is525 ? '#f59e0b' : '#38bdf8',
        weight: is525 ? 4.5 : 2.6,
        opacity: is525 ? 0.98 : 0.78,
        dashArray: is525 ? null : '5 4'
      }}).bindTooltip(tip, {{ sticky: true }}).on('click', () => selectById(item.id, false)).addTo(grp);
    }} else {{
      // Segment-by-segment gradient highlighting directly on the trail path!
      if (item.is_featured_5251282) {{
        L.polyline(pts.map(p => [p[0], p[1]]), {{ color: '#facc15', weight: 8, opacity: 0.45 }}).addTo(grp);
      }}
      const weight = item.role === 'road' ? 3.5 : (item.role === 'climbing_trail' ? 3.8 : 4.2);
      // Merge consecutive segments of identical grade color bucket for fast, crisp rendering
      let segCoords = [[pts[0][0], pts[0][1]]];
      let curCol = gradeColor(pts[1][4]);
      for (let i = 1; i < pts.length; i++) {{
        const col = gradeColor(pts[i][4]);
        if (col === curCol) {{
          segCoords.push([pts[i][0], pts[i][1]]);
        }} else {{
          L.polyline(segCoords, {{ color: curCol, weight, opacity: 0.92 }})
            .bindTooltip(tip, {{ sticky: true }})
            .on('click', () => selectById(item.id, false))
            .addTo(grp);
          segCoords = [[pts[i - 1][0], pts[i - 1][1]], [pts[i][0], pts[i][1]]];
          curCol = col;
        }}
      }}
      if (segCoords.length >= 2) {{
        L.polyline(segCoords, {{ color: curCol, weight, opacity: 0.92 }})
          .bindTooltip(tip, {{ sticky: true }})
          .on('click', () => selectById(item.id, false))
          .addTo(grp);
      }}
    }}
  }});
}}

let selectedId = null;

function selectById(id, doZoom = true) {{
  const obj = itemById[id];
  if (!obj) return;
  selectedId = id;
  document.querySelectorAll('.card').forEach(el => el.classList.toggle('selected', el.dataset.id === id));

  highlightGroup.clearLayers();
  const pts = obj.profile.points;
  const latlngs = pts.map(p => [p[0], p[1]]);
  // Crisp white halo underneath + thick gradient-colored path on top
  L.polyline(latlngs, {{ color: '#ffffff', weight: 9.5, opacity: 0.85 }}).addTo(highlightGroup);
  for (let i = 1; i < pts.length; i++) {{
    const a = pts[i - 1], b = pts[i];
    L.polyline([[a[0], a[1]], [b[0], b[1]]], {{
      color: gradeColor(b[4]),
      weight: 5.5,
      opacity: 1.0
    }}).bindTooltip(`${{obj.title}}<br>Elev ${{Math.round(b[3]*3.28084).toLocaleString()}} ft · Grade ${{b[4] > 0 ? '+' : ''}}${{b[4]}}%`, {{ sticky: true }}).addTo(highlightGroup);
  }}
  // Start (green) & End (red) markers
  L.circleMarker(latlngs[0], {{ radius: 6.5, color: '#0d1117', weight: 2, fillColor: '#22c55e', fillOpacity: 1 }}).bindTooltip('Start: ' + Math.round(pts[0][3]*3.28084) + ' ft').addTo(highlightGroup);
  L.circleMarker(latlngs[latlngs.length - 1], {{ radius: 6.5, color: '#0d1117', weight: 2, fillColor: '#ef4444', fillOpacity: 1 }}).bindTooltip('End: ' + Math.round(pts[pts.length-1][3]*3.28084) + ' ft').addTo(highlightGroup);

  if (doZoom) {{
    map.fitBounds(L.polyline(latlngs).getBounds(), {{ padding: [55, 55], maxZoom: 17 }});
    if (window.innerWidth <= 768) toggleDrawer(false);
  }}

  const p = obj.profile;
  document.getElementById('prof-title').textContent = obj.title;
  document.getElementById('prof-stats').innerHTML = `
    <span>Len: <b>${{p.length_mi}} mi</b> (${{p.length_m}}m)</span>
    <span>Gain/Drop: <b>+${{p.gain_ft.toLocaleString()}} / -${{p.loss_ft.toLocaleString()}} ft</b></span>
    <span>Elev: <b>${{p.elev_min_ft.toLocaleString()}}–${{p.elev_max_ft.toLocaleString()}} ft</b></span>
    <span>Avg: <b>${{p.avg_grade_pct}}%</b> · Net: <b>${{p.net_slope_pct}}%</b> · Max30m: <b>${{p.max_30m_grade_pct}}%</b> · ≥22%: <b>${{p.pct_over_22}}%</b></span>`;
  drawChart(obj);
}}

function drawChart(obj) {{
  const svg = document.getElementById('elev-svg');
  const pts = obj.profile.points;
  const W = 1100, H = 132, padL = 48, padR = 14, padT = 10, padB = 22;
  svg.setAttribute('viewBox', `0 0 ${{W}} ${{H}}`);

  const maxD = Math.max(pts[pts.length - 1][2], 1);
  let minZ = Infinity, maxZ = -Infinity;
  pts.forEach(p => {{ if (p[3] < minZ) minZ = p[3]; if (p[3] > maxZ) maxZ = p[3]; }});
  const spanZ = Math.max(maxZ - minZ, 12);

  const xy = pts.map(p => [
    padL + (p[2] / maxD) * (W - padL - padR),
    H - padB - ((p[3] - minZ) / spanZ) * (H - padT - padB),
    p
  ]);

  let grid = '';
  for (let i = 0; i <= 3; i++) {{
    const zVal = minZ + (spanZ * i / 3);
    const y = H - padB - (i / 3) * (H - padT - padB);
    grid += `<line x1="${{padL}}" y1="${{y}}" x2="${{W-padR}}" y2="${{y}}" stroke="#30363d" stroke-dasharray="3 4"/>`;
    grid += `<text x="${{padL-6}}" y="${{y+4}}" fill="#8b949e" font-size="11" text-anchor="end">${{Math.round(zVal*3.28084)}}ft</text>`;
  }}
  const ticks = 5;
  for (let i = 0; i <= ticks; i++) {{
    const dM = (maxD * i / ticks);
    const x = padL + (i / ticks) * (W - padL - padR);
    const lbl = maxD >= 1600 ? (dM / 1609.344).toFixed(2) + ' mi' : Math.round(dM) + 'm';
    grid += `<text x="${{x}}" y="${{H-5}}" fill="#8b949e" font-size="10.5" text-anchor="middle">${{lbl}}</text>`;
  }}

  const area = `${{xy[0][0].toFixed(1)}},${{H-padB}} ` + xy.map(p => `${{p[0].toFixed(1)}},${{p[1].toFixed(1)}}`).join(' ') + ` ${{xy[xy.length-1][0].toFixed(1)}},${{H-padB}}`;
  let segs = '';
  for (let i = 1; i < xy.length; i++) {{
    const col = gradeColor(xy[i][2][4]);
    segs += `<line x1="${{xy[i-1][0].toFixed(1)}}" y1="${{xy[i-1][1].toFixed(1)}}" x2="${{xy[i][0].toFixed(1)}}" y2="${{xy[i][1].toFixed(1)}}" stroke="${{col}}" stroke-width="3.2" stroke-linecap="round"/>`;
  }}

  svg.innerHTML = `${{grid}}<polygon points="${{area}}" fill="rgba(88,166,255,0.10)"/>${{segs}}<line id="scrub-line" x1="-10" y1="${{padT}}" x2="-10" y2="${{H-padB}}" stroke="#f8fafc" stroke-width="1.5" stroke-dasharray="3 3"/><circle id="scrub-dot" cx="-10" cy="-10" r="5" fill="#ff7b72" stroke="#fff" stroke-width="2"/>`;

  function scrubAtClientX(clientX) {{
    const rect = svg.getBoundingClientRect();
    const xSvg = ((clientX - rect.left) / rect.width) * W;
    const frac = Math.max(0, Math.min(1, (xSvg - padL) / (W - padL - padR)));
    const targetD = frac * maxD;
    let best = xy[0], bestDiff = Infinity;
    for (const item of xy) {{
      const diff = Math.abs(item[2][2] - targetD);
      if (diff < bestDiff) {{ bestDiff = diff; best = item; }}
    }}
    const [bx, by, p] = best;
    document.getElementById('scrub-line').setAttribute('x1', bx);
    document.getElementById('scrub-line').setAttribute('x2', bx);
    document.getElementById('scrub-dot').setAttribute('cx', bx);
    document.getElementById('scrub-dot').setAttribute('cy', by);
    hoverMarker.setLatLng([p[0], p[1]]);
    if (!map.hasLayer(hoverMarker)) hoverMarker.addTo(map);
    const mi = (p[2] / 1609.344).toFixed(2);
    const ft = Math.round(p[3] * 3.28084).toLocaleString();
    document.getElementById('prof-hover').textContent = `Mi ${{mi}} (${{Math.round(p[2])}}m) · ${{ft}} ft (${{p[3]}}m) · Grade ${{p[4] > 0 ? '+' : ''}}${{p[4]}}%`;
  }}
  svg.onmousemove = e => scrubAtClientX(e.clientX);
  svg.ontouchstart = e => {{ if (e.touches.length) scrubAtClientX(e.touches[0].clientX); }};
  svg.ontouchmove = e => {{ if (e.touches.length) {{ e.preventDefault(); scrubAtClientX(e.touches[0].clientX); }} }};
  svg.onmouseleave = () => {{
    if (map.hasLayer(hoverMarker)) map.removeLayer(hoverMarker);
  }};
}}

let activeTab = 'curated';
function setTab(t) {{
  activeTab = t;
  document.querySelectorAll('.tab').forEach(el => el.classList.toggle('active', el.dataset.tab === t));
  renderList();
}}

function renderList() {{
  const list = document.getElementById('list');
  list.innerHTML = '';
  const q = document.getElementById('search-box').value.trim().toLowerCase();
  const zf = document.getElementById('zone-sel').value;
  const showDh = document.getElementById('f-dh').checked;
  const showClimb = document.getElementById('f-climb').checked;
  const showRoad = document.getElementById('f-road').checked;

  if (activeTab === 'curated') {{
    DATA.curated.forEach(c => {{
      if (q && !c.title.toLowerCase().includes(q) && !c.desc.toLowerCase().includes(q)) return;
      const p = c.profile;
      const card = document.createElement('div');
      card.className = 'card ' + (c.kind === 'climb' ? 'role-featured' : 'role-downhill_trail') + (selectedId === c.id ? ' selected' : '');
      card.dataset.id = c.id;
      const badgeCls = c.kind === 'climb' ? 'b-gold' : 'b-dh';
      card.innerHTML = `
        <div class="card-hdr">
          <div class="card-title">${{c.title}}</div>
          <div class="badges">
            <span class="badge ${{badgeCls}}">${{c.badge}}</span>
            <span class="badge d-${{p.difficulty_tier}}">${{p.difficulty_symbol}} ${{p.difficulty}}</span>
          </div>
        </div>
        <div class="stats-row">
          <span><b>${{p.length_mi}} mi</b> (${{p.length_m}}m)</span>
          <span><b>+${{p.gain_ft.toLocaleString()}} / -${{p.loss_ft.toLocaleString()}} ft</b></span>
          <span>Avg <b>${{p.avg_grade_pct}}%</b> · Max30m <b>${{p.max_30m_grade_pct}}%</b></span>
        </div>
        <div class="desc">${{c.desc}}</div>`;
      card.onclick = () => selectById(c.id, true);
      list.appendChild(card);
    }});
    return;
  }}

  const filtered = DATA.items.filter(x => {{
    if (activeTab === 'trails' && x.role === 'road') return false;
    if (activeTab === 'roads' && x.role !== 'road') return false;
    if (x.role === 'downhill_trail' && !showDh) return false;
    if (x.role === 'climbing_trail' && !showClimb) return false;
    if (x.role === 'road' && !showRoad) return false;
    if (zf !== 'all' && x.zone !== zf) return false;
    if (q && !x.title.toLowerCase().includes(q) && !String(x.osm_id).includes(q) && !x.zone.toLowerCase().includes(q)) return false;
    return true;
  }});

  filtered.forEach(x => {{
    const p = x.profile;
    const card = document.createElement('div');
    const roleCls = x.is_featured_5251282 ? 'role-featured' : ('role-' + x.role);
    card.className = `card ${{roleCls}}` + (selectedId === x.id ? ' selected' : '');
    card.dataset.id = x.id;
    const roleBadge = x.role === 'road'
      ? `<span class="badge ${{x.is_featured_5251282 ? 'b-gold' : 'b-road'}}">ROAD (${{x.highway}})</span>`
      : (x.role === 'climbing_trail'
        ? `<span class="badge b-climb">CLIMB / 2-WAY</span>`
        : `<span class="badge b-dh">DOWNHILL</span>`);
    card.innerHTML = `
      <div class="card-hdr">
        <div class="card-title">${{x.title}}</div>
        <div class="badges">
          ${{roleBadge}}
          <span class="badge d-${{p.difficulty_tier}}">${{p.difficulty_symbol}} ${{p.difficulty}}</span>
        </div>
      </div>
      <div class="meta">${{x.zone}} · ${{x.role_reason}} · Elev ${{p.elev_min_ft.toLocaleString()}}–${{p.elev_max_ft.toLocaleString()}} ft</div>
      <div class="stats-row">
        <span><b>${{p.length_mi}} mi</b> (${{p.length_m}}m)</span>
        <span>Drop <b>-${{p.loss_ft.toLocaleString()}} ft</b></span>
        <span>Avg <b>${{p.avg_grade_pct}}%</b> · Net <b>${{p.net_slope_pct}}%</b> · Max30m <b>${{p.max_30m_grade_pct}}%</b></span>
      </div>`;
    card.onclick = () => selectById(x.id, true);
    list.appendChild(card);
  }});
}}

function fitZone(sw, ne) {{ map.fitBounds([sw, ne]); }}
function toggleDrawer(open) {{ document.getElementById('sidebar').classList.toggle('open', open); }}
function toggleDock() {{
  const dock = document.getElementById('profile-dock');
  const collapsed = dock.classList.toggle('collapsed');
  document.getElementById('dock-toggle').textContent = collapsed ? '▴' : '▾';
  setTimeout(() => map.invalidateSize(), 60);
}}

// Live Device GPS Location Marker (mobile + desktop browser Geolocation API)
let gpsWatchId = null;
let gpsFollow = false;
let gpsLastLatLng = null;
let gpsMarker = null;
let gpsAccuracyCircle = null;
let gpsToastTimer = null;

const gpsDotIcon = L.divIcon({{
  className: '',
  html: '<div class="gps-dot-wrap"><div class="gps-pulse"></div><div class="gps-core"></div></div>',
  iconSize: [22, 22],
  iconAnchor: [11, 11]
}});

function showGpsToast(msg, kind = '', ms = 4500) {{
  const el = document.getElementById('gps-toast');
  el.textContent = msg;
  el.className = kind;
  el.style.display = 'block';
  clearTimeout(gpsToastTimer);
  if (ms > 0) gpsToastTimer = setTimeout(() => {{ el.style.display = 'none'; }}, ms);
}}

function updateGpsUi() {{
  const btn = document.getElementById('gps-btn');
  const cbtn = document.getElementById('gps-center-btn');
  if (gpsWatchId === null) {{
    btn.className = '';
    btn.textContent = '📍 GPS';
    cbtn.style.display = 'none';
  }} else if (gpsFollow) {{
    btn.className = 'following';
    btn.textContent = '📍 GPS Live';
    cbtn.style.display = 'inline-block';
  }} else {{
    btn.className = 'tracking';
    btn.textContent = '📍 GPS On';
    cbtn.style.display = 'inline-block';
  }}
}}

function stopGps() {{
  if (gpsWatchId !== null) {{
    navigator.geolocation.clearWatch(gpsWatchId);
    gpsWatchId = null;
  }}
  gpsFollow = false;
  if (gpsMarker && map.hasLayer(gpsMarker)) map.removeLayer(gpsMarker);
  if (gpsAccuracyCircle && map.hasLayer(gpsAccuracyCircle)) map.removeLayer(gpsAccuracyCircle);
  updateGpsUi();
}}

function toggleGps() {{
  if (gpsWatchId !== null) {{
    stopGps();
    showGpsToast('GPS tracking stopped.', '', 2200);
    return;
  }}
  if (!navigator.geolocation) {{
    showGpsToast('Geolocation is not supported by this browser.', 'err', 6000);
    return;
  }}
  if (!window.isSecureContext) {{
    showGpsToast('GPS requires HTTPS (or localhost) on phones — serve via Tailscale HTTPS, Caddy, or a local TLS cert.', 'warn', 8000);
  }}
  gpsFollow = true;
  showGpsToast('Acquiring GPS fix…', '', 3000);
  gpsWatchId = navigator.geolocation.watchPosition(
    pos => {{
      const {{ latitude, longitude, accuracy, altitude }} = pos.coords;
      gpsLastLatLng = [latitude, longitude];
      const altTxt = altitude != null ? ` · Elev ${{Math.round(altitude * 3.28084).toLocaleString()}} ft` : '';
      const pop = `<b>Your GPS Location</b><br>${{latitude.toFixed(5)}}, ${{longitude.toFixed(5)}}<br>Accuracy: ±${{Math.round(accuracy)}}m${{altTxt}}`;
      if (!gpsMarker) {{
        gpsMarker = L.marker(gpsLastLatLng, {{ icon: gpsDotIcon, zIndexOffset: 2000 }}).bindPopup(pop).addTo(map);
      }} else {{
        gpsMarker.setLatLng(gpsLastLatLng).setPopupContent(pop);
        if (!map.hasLayer(gpsMarker)) gpsMarker.addTo(map);
      }}
      if (!gpsAccuracyCircle) {{
        gpsAccuracyCircle = L.circle(gpsLastLatLng, {{
          radius: accuracy, color: '#3b82f6', weight: 1.2, fillColor: '#3b82f6', fillOpacity: 0.14, interactive: false
        }}).addTo(map);
      }} else {{
        gpsAccuracyCircle.setLatLng(gpsLastLatLng).setRadius(accuracy);
        if (!map.hasLayer(gpsAccuracyCircle)) gpsAccuracyCircle.addTo(map);
      }}
      if (gpsFollow) {{
        map.setView(gpsLastLatLng, Math.max(map.getZoom(), 16));
      }}
      updateGpsUi();
    }},
    err => {{
      let msg = 'GPS error: ' + err.message;
      if (err.code === 1) msg = 'GPS permission denied. Allow Location in browser settings (requires HTTPS on mobile).';
      else if (err.code === 2) msg = 'GPS position unavailable — step outside or check device Location Services.';
      else if (err.code === 3) msg = 'GPS fix timed out — retrying…';
      showGpsToast(msg, 'err', 7000);
      if (err.code === 1) stopGps();
    }},
    {{ enableHighAccuracy: true, maximumAge: 3000, timeout: 15000 }}
  );
  updateGpsUi();
}}

function centerOnGps() {{
  if (!gpsLastLatLng) return;
  gpsFollow = true;
  map.setView(gpsLastLatLng, Math.max(map.getZoom(), 16));
  updateGpsUi();
}}

// Stop auto-centering if user manually drags the map so it doesn't fight panning
map.on('dragstart', () => {{
  if (gpsFollow) {{
    gpsFollow = false;
    updateGpsUi();
  }}
}});

const nRoads = DATA.items.filter(x => x.role === 'road').length;
const nClimb = DATA.items.filter(x => x.role === 'climbing_trail').length;
const nDh = DATA.items.filter(x => x.role === 'downhill_trail').length;
document.getElementById('cnt-trails').textContent = nClimb + nDh;
document.getElementById('cnt-roads').textContent = nRoads;
document.getElementById('summary-sub').textContent = `${{nDh}} Downhill · ${{nClimb}} Climbing/2-Way · ${{nRoads}} Roads & Tracks · 1m USGS 3DEP LiDAR`;

// Event wiring
document.getElementById('f-dh').onchange = e => {{ e.target.checked ? dhGroup.addTo(map) : map.removeLayer(dhGroup); renderList(); }};
document.getElementById('f-climb').onchange = e => {{ e.target.checked ? climbGroup.addTo(map) : map.removeLayer(climbGroup); renderList(); }};
document.getElementById('f-road').onchange = e => {{ e.target.checked ? roadGroup.addTo(map) : map.removeLayer(roadGroup); renderList(); }};
document.getElementById('f-road-grade').onchange = () => renderNetwork();
document.getElementById('zone-sel').onchange = () => {{ renderNetwork(); renderList(); }};
document.getElementById('search-box').oninput = () => renderList();
document.getElementById('basemap-sel').onchange = e => {{ map.removeLayer(activeBase); activeBase = basemaps[e.target.value].addTo(map); }};
document.getElementById('chk-dnr').onchange = e => {{ e.target.checked ? dnrOverlay.addTo(map) : map.removeLayer(dnrOverlay); }};
document.getElementById('op-dnr').oninput = e => dnrOverlay.setOpacity(Number(e.target.value) / 100);

renderNetwork();
renderList();
selectById('cur_south_west', false);
</script>
</body>
</html>
"""

html_path = OUT_DIR / "lookout_mtn_profiles.html"
html_path.write_text(html_doc, encoding="utf-8")

print(f"Built {html_path} ({html_path.stat().st_size / 1024:.1f} KB)")
print(f"Built {OUT_DIR / 'lookout_mtn_zone.gpx'}")
print(f"Counts: {summary['counts']}")
print("\n=== CURATED STITCHED ROUTES ===")
for r in summary["curated_routes"]:
    print(f"  [{r['badge']}] {r['title']}")
    print(f"    {r['length_mi']} mi ({r['length_m']}m) | +{r['gain_ft']}ft / -{r['loss_ft']}ft | elev {r['elev_min_ft']}..{r['elev_max_ft']}ft | avg {r['avg_grade_pct']}% | net {r['net_slope_pct']}% | max30m {r['max_30m_grade_pct']}% | >=22%: {r['pct_over_22']}% | {r['difficulty']}")
print("\n=== CLIMBING / TWO-WAY TRAILS IN LOOKOUT ZONE ===")
for x in summary["items"]:
    if x["role"] == "climbing_trail":
        print(f"  way/{x['osm_id']:10d} | {x['zone']:24s} | {x['title']:38s} | {x['length_m']:5.0f}m | avg {x['avg_grade_pct']:4.1f}% | max30m {x['max_30m_grade_pct']:4.1f}% | >=22%: {x['pct_over_22']:4.1f}%")
