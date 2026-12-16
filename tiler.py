"""Slice AOI into overlapping tiles, score with Stage 3 pre-filter, and render 3-panel LLM inspection composites."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geo import BBox3857

GRID_LABELS = [
    ["A1", "A2", "A3"],
    ["B1", "B2", "B3"],
    ["C1", "C2", "C3"],
]


def _get_font(size: int = 16) -> ImageFont.ImageFont:
    for name in ["arial.ttf", "DejaVuSans.ttf", "consola.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_osm_on_panel(
    panel: Image.Image,
    tile_bbox: BBox3857,
    osm_ways: List[dict],
) -> Image.Image:
    """Draw OSM roads (cyan), named trails (green), and unnamed paths (magenta — likely rider-traced unmarked trails)."""
    overlay = Image.new("RGBA", panel.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = panel.size
    for way in osm_ways:
        pts = [tile_bbox.lonlat_to_pixel(lon, lat, w, h) for lon, lat in way["coords"]]
        # Quick reject if completely outside panel
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if max(xs) < -20 or min(xs) > w + 20 or max(ys) < -20 or min(ys) > h + 20:
            continue
        is_unnamed = way.get("is_unnamed_path", bool(way.get("is_trail") and not str(way.get("name", "")).strip()))
        if is_unnamed:
            color = (255, 70, 210, 175)  # Magenta: unnamed OSM path (keep on radar!)
            width = 2
        elif way.get("is_trail"):
            color = (0, 255, 130, 145)   # Green: named/official OSM trail
            width = 2
        else:
            color = (0, 215, 255, 120)   # Cyan: OSM road / forest track
            width = 3
        draw.line(pts, fill=color, width=width)
    return Image.alpha_composite(panel.convert("RGBA"), overlay).convert("RGB")


def _draw_subgrid(panel: Image.Image, tile_bbox: BBox3857) -> Image.Image:
    """Draw a subtle 3x3 A1..C3 coordinate grid + 100m scale bar."""
    overlay = Image.new("RGBA", panel.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = panel.size
    font = _get_font(14)

    for i in (1, 2):
        x = int(round(w * i / 3.0))
        y = int(round(h * i / 3.0))
        draw.line([(x, 0), (x, h)], fill=(255, 255, 255, 70), width=1)
        draw.line([(0, y), (w, y)], fill=(255, 255, 255, 70), width=1)

    for r in range(3):
        for c in range(3):
            lbl = GRID_LABELS[r][c]
            lx = int(c * w / 3.0) + 6
            ly = int(r * h / 3.0) + 4
            draw.rectangle([lx - 2, ly - 1, lx + 24, ly + 17], fill=(0, 0, 0, 130))
            draw.text((lx, ly), lbl, fill=(255, 255, 255, 220), font=font)

    # 100m scale bar bottom-left
    px_per_m = w / tile_bbox.ground_width_m
    bar_px = int(round(100.0 * px_per_m))
    bx, by = 12, h - 18
    draw.rectangle([bx - 4, by - 16, bx + bar_px + 6, by + 6], fill=(0, 0, 0, 145))
    draw.line([(bx, by), (bx + bar_px, by)], fill=(255, 255, 255, 240), width=3)
    draw.text((bx, by - 15), "100m", fill=(255, 255, 255, 235), font=_get_font(12))

    return Image.alpha_composite(panel.convert("RGBA"), overlay).convert("RGB")


def _crop_frac(img: Image.Image, x0: float, y0: float, x1: float, y1: float, out_px: int) -> Image.Image:
    w, h = img.size
    box = (
        int(round(x0 * w)),
        int(round(y0 * h)),
        int(round(x1 * w)),
        int(round(y1 * h)),
    )
    return img.crop(box).resize((out_px, out_px), Image.Resampling.LANCZOS)


def generate_tiles(
    bbox: BBox3857,
    out_dir: Path,
    proc: Dict[str, object],
    osm_ways: List[dict],
    tile_size_m: float = 480.0,
    overlap_m: float = 80.0,
    panel_px: int = 540,
) -> List[dict]:
    """Create overlapping tiles, compute Stage-3 pre-filter scores, and write composites + contact sheets."""
    tiles_dir = out_dir / "tiles"
    sheets_dir = out_dir / "contact_sheets"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    esri_img = Image.open(out_dir / "esri_rgb.png").convert("RGB")
    naip_img = Image.open(out_dir / "naip_rgb.png").convert("RGB")
    slrm_img = Image.fromarray(proc["slrm_u8"], mode="L").convert("RGB")
    hs_cnt_img = Image.fromarray(proc["hs_contours_rgb"], mode="RGB")
    dnr_hs_img = Image.open(out_dir / "wa_dnr_hillshade.png").convert("RGB")

    clearcut_bool: np.ndarray = proc["clearcut_bool"]
    ridge_map: np.ndarray = proc["ridge_map"]
    slope_deg: np.ndarray = proc["slope_deg"]
    dh, dw = ridge_map.shape

    ground_w = bbox.ground_width_m
    step_m = tile_size_m - overlap_m
    n_steps = max(1, int(math.ceil((ground_w - tile_size_m) / step_m)) + 1)

    # Distribute tile origins evenly from 0 to ground_w - tile_size_m
    if n_steps == 1:
        starts_m = [0.0]
    else:
        starts_m = [i * (ground_w - tile_size_m) / (n_steps - 1) for i in range(n_steps)]

    tiles_meta: List[dict] = []
    title_font = _get_font(16)
    sub_font = _get_font(13)

    # Build a full-AOI overview image showing clear-cuts + tile grid + OSM
    overview = esri_img.resize((1200, 1200), Image.Resampling.LANCZOS)
    cc_ov = Image.open(out_dir / "clearcut_overlay.png").convert("RGBA").resize((1200, 1200), Image.Resampling.BILINEAR)
    overview = Image.alpha_composite(overview.convert("RGBA"), cc_ov).convert("RGB")
    overview = _draw_osm_on_panel(overview, bbox, osm_ways)
    ov_draw = ImageDraw.Draw(overview)

    print(f"Generating {n_steps}x{n_steps} = {n_steps*n_steps} overlapping tiles ({tile_size_m:.0f}m, ~{overlap_m:.0f}m overlap)...")

    for r, y0_m in enumerate(starts_m):
        for c, x0_m in enumerate(starts_m):
            tile_id = f"r{r}c{c}"
            x0_f = x0_m / ground_w
            y0_f = y0_m / ground_w
            x1_f = min(1.0, (x0_m + tile_size_m) / ground_w)
            y1_f = min(1.0, (y0_m + tile_size_m) / ground_w)
            tbbox = bbox.sub_bbox(x0_f, y0_f, x1_f, y1_f)

            # Slice numpy arrays for Stage 3 metrics
            px0, px1 = int(round(x0_f * dw)), int(round(x1_f * dw))
            py0, py1 = int(round(y0_f * dh)), int(round(y1_f * dh))
            cc_slice = clearcut_bool[py0:py1, px0:px1]
            rg_slice = ridge_map[py0:py1, px0:px1]
            sl_slice = slope_deg[py0:py1, px0:px1]

            clearcut_pct = float(cc_slice.mean() * 100.0) if cc_slice.size else 0.0
            # Top 3% ridge energy captures presence of distinct linear micro-relief even in a small corner
            ridge_p97 = float(np.percentile(rg_slice, 97)) if rg_slice.size else 0.0
            ridge_mean = float(rg_slice.mean()) if rg_slice.size else 0.0
            # Ridge energy specifically inside clear-cuts
            cc_rg = rg_slice[cc_slice]
            clearcut_ridge_p95 = float(np.percentile(cc_rg, 95)) if cc_rg.size > 50 else 0.0
            slope_mean = float(np.nanmean(sl_slice)) if sl_slice.size else 0.0

            # Priority score blends unmapped LiDAR micro-relief + clear-cut presence + rideable slope
            slope_bonus = 1.0 if 5.0 <= slope_mean <= 32.0 else 0.65
            priority = (ridge_p97 * 1.4 + clearcut_ridge_p95 * 0.8 + (clearcut_pct / 100.0) * 0.35) * slope_bonus

            # Render 3-panel composite: [Esri Aerial | Tight LiDAR SLRM | WA DNR LiDAR Hillshade]
            p_rgb = _draw_subgrid(_draw_osm_on_panel(_crop_frac(esri_img, x0_f, y0_f, x1_f, y1_f, panel_px), tbbox, osm_ways), tbbox)
            p_slrm = _draw_subgrid(_draw_osm_on_panel(_crop_frac(slrm_img, x0_f, y0_f, x1_f, y1_f, panel_px), tbbox, osm_ways), tbbox)
            p_dnr_panel = _draw_subgrid(_draw_osm_on_panel(_crop_frac(dnr_hs_img, x0_f, y0_f, x1_f, y1_f, panel_px), tbbox, osm_ways), tbbox)

            header_h = 34
            gap = 6
            comp_w = panel_px * 3 + gap * 2
            comp_h = panel_px + header_h
            comp = Image.new("RGB", (comp_w, comp_h), (18, 20, 24))
            comp.paste(p_rgb, (0, header_h))
            comp.paste(p_slrm, (panel_px + gap, header_h))
            comp.paste(p_dnr_panel, ((panel_px + gap) * 2, header_h))

            cdraw = ImageDraw.Draw(comp)
            cdraw.text(
                (10, 7),
                f"{tile_id} | RGB (Cyan=Rd, Grn=NamedTrl, Mag=UnnamedPath) | CC: {clearcut_pct:.0f}%",
                fill=(235, 240, 245), font=sub_font,
            )
            cdraw.text(
                (panel_px + gap + 10, 7),
                f"Tight LiDAR SLRM (2.5m High-Pass) | RidgeScore: {ridge_p97:.2f}",
                fill=(235, 240, 245), font=sub_font,
            )
            cdraw.text(
                ((panel_px + gap) * 2 + 10, 7),
                f"WA DNR Bare-Earth LiDAR Hillshade | Avg Slope: {slope_mean:.1f}°",
                fill=(235, 240, 245), font=sub_font,
            )

            comp_path = tiles_dir / f"tile_{tile_id}_composite.png"
            comp.save(comp_path, optimize=True)

            # Supplementary panel: USGS NAIP (Alternate Year) + Multi-Dir Hillshade w/ 10m/50m Contours
            p_naip = _draw_subgrid(_draw_osm_on_panel(_crop_frac(naip_img, x0_f, y0_f, x1_f, y1_f, panel_px), tbbox, osm_ways), tbbox)
            p_hs_cnt = _draw_subgrid(_draw_osm_on_panel(_crop_frac(hs_cnt_img, x0_f, y0_f, x1_f, y1_f, panel_px), tbbox, osm_ways), tbbox)
            supp = Image.new("RGB", (panel_px * 2 + gap, panel_px + header_h), (18, 20, 24))
            supp.paste(p_naip, (0, header_h))
            supp.paste(p_hs_cnt, (panel_px + gap, header_h))
            sdraw = ImageDraw.Draw(supp)
            sdraw.text((10, 7), f"{tile_id} | USGS NAIP RGB (Alternate Year — Spot New Cuts/Trails)", fill=(235, 240, 245), font=sub_font)
            sdraw.text((panel_px + gap + 10, 7), f"{tile_id} | Multi-Dir LiDAR Hillshade + 10m/50m Contours", fill=(235, 240, 245), font=sub_font)
            supp_path = tiles_dir / f"tile_{tile_id}_naip_dnr.png"
            supp.save(supp_path, optimize=True)

            # Draw box on overview
            ox0, oy0, ox1, oy1 = int(x0_f * 1200), int(y0_f * 1200), int(x1_f * 1200), int(y1_f * 1200)
            ov_draw.rectangle([ox0, oy0, ox1, oy1], outline=(255, 255, 255), width=1)
            ov_draw.rectangle([ox0 + 3, oy0 + 3, ox0 + 82, oy0 + 23], fill=(0, 0, 0))
            ov_draw.text((ox0 + 6, oy0 + 5), f"{tile_id} {clearcut_pct:.0f}%", fill=(255, 230, 90), font=_get_font(12))

            south, west, north, east = tbbox.to_wgs84_bounds()
            tiles_meta.append({
                "tile_id": tile_id,
                "row": r,
                "col": c,
                "center_lat": round(tbbox.center_lat, 6),
                "center_lon": round(tbbox.center_lon, 6),
                "bounds_wgs84": [round(south, 6), round(west, 6), round(north, 6), round(east, 6)],
                "frac_bounds": [round(x0_f, 5), round(y0_f, 5), round(x1_f, 5), round(y1_f, 5)],
                "clearcut_pct": round(clearcut_pct, 1),
                "ridge_p97": round(ridge_p97, 4),
                "ridge_mean": round(ridge_mean, 4),
                "clearcut_ridge_p95": round(clearcut_ridge_p95, 4),
                "slope_mean_deg": round(slope_mean, 1),
                "priority_score": round(priority, 4),
                "composite_path": str(comp_path),
                "supp_path": str(supp_path),
            })

    overview.save(out_dir / "aoi_overview.png", optimize=True)

    # Sort by priority descending for ranking, while also building Tier-1 contact sheets (4 tiles per sheet)
    tiles_ranked = sorted(tiles_meta, key=lambda t: t["priority_score"], reverse=True)
    for rank, t in enumerate(tiles_ranked, start=1):
        t["stage3_rank"] = rank

    # Build 2x2 contact sheets in ranked order (each cell shows RGB + SLRM side-by-side)
    cell_w, cell_h = 440, 440
    sheet_gap = 8
    sheet_hdr = 28
    sheet_paths: List[str] = []
    for idx in range(0, len(tiles_ranked), 4):
        batch = tiles_ranked[idx : idx + 4]
        sheet_w = (cell_w * 2 + 4) * 2 + sheet_gap
        sheet_h = (cell_h + sheet_hdr) * 2 + sheet_gap
        sheet = Image.new("RGB", (sheet_w, sheet_h), (14, 16, 20))
        sdraw = ImageDraw.Draw(sheet)

        for bi, t in enumerate(batch):
            sr, sc = divmod(bi, 2)
            ox = sc * (cell_w * 2 + 4 + sheet_gap)
            oy = sr * (cell_h + sheet_hdr + sheet_gap)
            comp = Image.open(t["composite_path"])
            # Extract left RGB panel and right WA DNR Bare-Earth LiDAR Hillshade panel
            rgb_p = comp.crop((0, 34, panel_px, 34 + panel_px)).resize((cell_w, cell_h), Image.Resampling.LANCZOS)
            dnr_p = comp.crop(((panel_px + 6) * 2, 34, panel_px * 3 + 12, 34 + panel_px)).resize((cell_w, cell_h), Image.Resampling.LANCZOS)
            sheet.paste(rgb_p, (ox, oy + sheet_hdr))
            sheet.paste(dnr_p, (ox + cell_w + 4, oy + sheet_hdr))
            sdraw.text(
                (ox + 6, oy + 5),
                f"#{t['stage3_rank']} {t['tile_id']} | Clear-cut {t['clearcut_pct']:.0f}% | Ridge {t['ridge_p97']:.2f} | Slope {t['slope_mean_deg']:.0f}°",
                fill=(255, 230, 120),
                font=title_font,
            )

        sp = sheets_dir / f"sheet_{idx // 4 + 1:02d}.png"
        sheet.save(sp, optimize=True)
        sheet_paths.append(str(sp))

    (out_dir / "tiles_index.json").write_text(
        json.dumps({"tiles": tiles_ranked, "contact_sheets": sheet_paths}, indent=2),
        encoding="utf-8",
    )
    print(f"  Saved {len(tiles_ranked)} tile composites, {len(sheet_paths)} Tier-1 contact sheets, and aoi_overview.png")
    return tiles_ranked
