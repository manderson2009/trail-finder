"""Pure-NumPy LiDAR terrain derivatives (SLRM, multi-dir hillshade, slope, clear-cut mask, ridge pre-filter)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

from geo import BBox3857


def gaussian_blur_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Fast separable 2D Gaussian blur in pure NumPy (NaN-safe via weighted normalization)."""
    if sigma <= 0.1:
        return arr.copy()
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()

    valid = np.isfinite(arr).astype(np.float32)
    filled = np.where(np.isfinite(arr), arr, 0.0).astype(np.float32)

    def blur_1d_h(a: np.ndarray) -> np.ndarray:
        padded = np.pad(a, ((0, 0), (radius, radius)), mode="edge")
        out = np.zeros_like(a, dtype=np.float32)
        w = a.shape[1]
        for i, k in enumerate(kernel):
            out += k * padded[:, i : i + w]
        return out

    def blur_1d_v(a: np.ndarray) -> np.ndarray:
        padded = np.pad(a, ((radius, radius), (0, 0)), mode="edge")
        out = np.zeros_like(a, dtype=np.float32)
        h = a.shape[0]
        for i, k in enumerate(kernel):
            out += k * padded[i : i + h, :]
        return out

    num = blur_1d_v(blur_1d_h(filled))
    den = blur_1d_v(blur_1d_h(valid))
    return np.where(den > 1e-4, num / np.maximum(den, 1e-4), np.nan)


def compute_slrm(dem: np.ndarray, cell_size_m: float) -> Tuple[np.ndarray, np.ndarray]:
    """Compute tight high-pass Simple Local Relief Model (meters) that removes broad bedrock ridges."""
    fine_sigma = max(1.5, 2.5 / cell_size_m)
    med_sigma = max(3.5, 5.5 / cell_size_m)
    slrm_fine = dem - gaussian_blur_2d(dem, fine_sigma)
    slrm_med = dem - gaussian_blur_2d(dem, med_sigma)
    slrm_blend = 0.85 * slrm_fine + 0.15 * slrm_med
    return slrm_fine, slrm_blend


def slrm_to_uint8(slrm: np.ndarray, clip_m: float = 0.35) -> np.ndarray:
    """Contrast-stretch tight high-pass SLRM into 0..255 grayscale (singletrack bench-cuts pop cleanly)."""
    clipped = np.clip(slrm, -clip_m, clip_m)
    norm = (clipped + clip_m) / (2.0 * clip_m)
    norm = np.where(np.isfinite(norm), norm, 0.5)
    return (norm * 255.0).astype(np.uint8)


def compute_multidir_hillshade(
    dem: np.ndarray,
    cell_size_m: float,
    z_factor: float = 1.8,
    altitude_deg: float = 35.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 4-azimuth multi-directional hillshade (0..255 uint8) and slope (degrees)."""
    # Slight nan fill
    med_val = float(np.nanmedian(dem))
    d = np.where(np.isfinite(dem), dem, med_val).astype(np.float32)

    dy, dx = np.gradient(d * z_factor, cell_size_m)
    slope_rad = np.arctan(np.hypot(dx, dy))
    aspect_rad = np.arctan2(-dx, dy)

    # True un-exaggerated slope in degrees
    dy_raw, dx_raw = np.gradient(d, cell_size_m)
    slope_deg = np.degrees(np.arctan(np.hypot(dx_raw, dy_raw))).astype(np.float32)

    alt_rad = math.radians(altitude_deg)
    zenith_rad = math.pi / 2.0 - alt_rad

    azimuths_weights = [
        (315.0, 0.35),
        (45.0, 0.25),
        (225.0, 0.25),
        (135.0, 0.15),
    ]
    hs = np.zeros_like(d, dtype=np.float32)
    for az_deg, w in azimuths_weights:
        az_rad = math.radians(az_deg)
        shaded = (
            math.cos(zenith_rad) * np.cos(slope_rad)
            + math.sin(zenith_rad) * np.sin(slope_rad) * np.cos(az_rad - aspect_rad)
        )
        hs += w * np.clip(shaded, 0.0, 1.0)

    # Gentle contrast stretch (2..98 percentile)
    p2, p98 = np.percentile(hs, [2, 98])
    hs_norm = np.clip((hs - p2) / max(p98 - p2, 1e-4), 0.0, 1.0)
    return (hs_norm * 255.0).astype(np.uint8), slope_deg


def compute_contour_overlay(dem: np.ndarray, interval_m: float = 10.0, index_m: float = 50.0) -> Tuple[np.ndarray, np.ndarray]:
    """Return boolean masks (minor_contours, major_contours) at exact elevation intervals."""
    q_minor = np.floor(dem / interval_m)
    q_major = np.floor(dem / index_m)

    minor = np.zeros(dem.shape, dtype=bool)
    minor[:-1, :] |= q_minor[:-1, :] != q_minor[1:, :]
    minor[:, :-1] |= q_minor[:, :-1] != q_minor[:, 1:]

    major = np.zeros(dem.shape, dtype=bool)
    major[:-1, :] |= q_major[:-1, :] != q_major[1:, :]
    major[:, :-1] |= q_major[:, :-1] != q_major[:, 1:]

    return minor, major


def compute_clearcut_mask(
    esri_rgb_path: Path,
    naip_cir_path: Path,
    target_shape: Tuple[int, int],
) -> np.ndarray:
    """Detect clear-cuts / bare earth / young reprod using Esri RGB + NAIP False-Color IR.

    Returns a float32 mask in [0, 1] at `target_shape` (H, W), where >0.5 indicates
    open/clear-cut/low-canopy terrain vs dark mature conifer forest.
    """
    h, w = target_shape
    rgb = np.asarray(Image.open(esri_rgb_path).convert("RGB").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
    cir = np.asarray(Image.open(naip_cir_path).convert("RGB").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)

    # 1. NAIP False Color IR: R=NIR, G=Red, B=Green -> pseudo-NDVI
    nir = cir[:, :, 0]
    red = cir[:, :, 1]
    ndvi_proxy = (nir - red) / (nir + red + 1e-4)
    # Bare dirt / fresh slash / young clear-cut tends to have lower NDVI_proxy than dense conifers
    low_ndvi = (ndvi_proxy < 0.14).astype(np.float32)

    # 2. Esri RGB: PNW mature conifers are dark green (low luma, G > R).
    # Clear-cuts & recent harvests are brighter, warmer/tanner/greyer (R >= G - 6 or bright).
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    warm_or_bright = ((r >= g - 4.0) & (luma > 68.0)) | (luma > 118.0)
    open_rgb = warm_or_bright.astype(np.float32)

    # Combine: strong signal if Esri RGB shows recent harvest (even if NAIP is older) OR CIR shows bare earth
    combined = np.clip(0.65 * open_rgb + 0.55 * low_ndvi, 0.0, 1.0)
    # Smooth over ~8m to merge slash/stumps into coherent clear-cut patches and drop tiny tree-gap noise
    smoothed = gaussian_blur_2d(combined, sigma=6.0)
    return np.clip(smoothed, 0.0, 1.0)


def rasterize_osm_buffer(
    osm_ways: List[dict],
    bbox: BBox3857,
    shape: Tuple[int, int],
    buffer_px: int = 18,
    exclude_unnamed_paths: bool = False,
) -> np.ndarray:
    """Rasterize known OSM roads and named trails with a pixel buffer so Stage 3 ignores official features.

    By default, unnamed OSM `highway=path` segments are NOT masked out so likely rider-traced
    unmarked trails remain visible to Stage-3 scoring.
    """
    h, w = shape
    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)
    line_width = max(3, buffer_px * 2)
    for way in osm_ways:
        is_unnamed = way.get("is_unnamed_path", bool(way.get("is_trail") and not str(way.get("name", "")).strip()))
        if is_unnamed and not exclude_unnamed_paths:
            continue
        pts = [bbox.lonlat_to_pixel(lon, lat, w, h) for lon, lat in way["coords"]]
        if len(pts) >= 2:
            draw.line(pts, fill=255, width=line_width)
    return np.asarray(img, dtype=np.uint8) > 0


def compute_unmapped_ridge_map(
    slrm_fine: np.ndarray,
    osm_mask: np.ndarray,
    cell_size_m: float,
) -> np.ndarray:
    """Stage 3 local pre-filter: Hessian curvilinear ridge response on fine LiDAR SLRM.

    Highlights narrow 1-3m linear micro-topography (singletrack bench-cuts, berms, old treads)
    while masking out already-mapped OSM trails and roads.
    """
    # Smooth slightly to suppress 1px LiDAR jitter
    s = gaussian_blur_2d(slrm_fine, sigma=max(1.0, 1.4 / cell_size_m))
    sy, sx = np.gradient(s, cell_size_m)
    syy, syx = np.gradient(sy, cell_size_m)
    sxy, sxx = np.gradient(sx, cell_size_m)

    # 2x2 symmetric Hessian eigenvalues:
    # trace = sxx + syy, disc = sqrt((sxx - syy)^2 + 4*sxy^2)
    trace = sxx + syy
    disc = np.sqrt(np.maximum((sxx - syy) ** 2 + 4.0 * (sxy ** 2), 0.0))
    lam1 = 0.5 * (trace + disc)
    lam2 = 0.5 * (trace - disc)

    # Order by magnitude: |a1| >= |a2|
    a1 = np.maximum(np.abs(lam1), np.abs(lam2))
    a2 = np.minimum(np.abs(lam1), np.abs(lam2))

    # Linear tube/bench-cut signature: strong cross-curvature (a1), weak along-curvature (a2)
    anisotropy = np.clip(a1 - 1.5 * a2, 0.0, None)
    # Zero out known OSM corridors + thin 6px border artifact
    anisotropy[osm_mask] = 0.0
    anisotropy[:6, :] = 0.0
    anisotropy[-6:, :] = 0.0
    anisotropy[:, :6] = 0.0
    anisotropy[:, -6:] = 0.0
    return anisotropy.astype(np.float32)


def process_all(
    dem: np.ndarray,
    bbox: BBox3857,
    esri_rgb_path: Path,
    naip_cir_path: Path,
    osm_ways: List[dict],
    out_dir: Path,
) -> Dict[str, object]:
    """Run all LiDAR & clear-cut processing and save visualization layers."""
    h, w = dem.shape
    cell_size_m = bbox.ground_width_m / float(w)
    print(f"Processing LiDAR DEM ({w}x{h}, {cell_size_m:.2f} m/px)...")

    slrm_fine, slrm_blend = compute_slrm(dem, cell_size_m)
    slrm_u8 = slrm_to_uint8(slrm_blend, clip_m=0.32)

    hs_u8, slope_deg = compute_multidir_hillshade(dem, cell_size_m, z_factor=1.8, altitude_deg=35.0)
    minor_c, major_c = compute_contour_overlay(dem, interval_m=10.0, index_m=50.0)

    # Build RGB hillshade with crisp amber contours
    hs_rgb = np.stack([hs_u8, hs_u8, hs_u8], axis=-1)
    # Minor 10m contours: subtle warm amber
    hs_rgb[minor_c] = (0.55 * hs_rgb[minor_c] + 0.45 * np.array([255, 190, 60])).astype(np.uint8)
    # Major 50m contours: stronger orange-gold
    hs_rgb[major_c] = np.array([245, 145, 25], dtype=np.uint8)

    clearcut_prob = compute_clearcut_mask(esri_rgb_path, naip_cir_path, (h, w))
    # Exclude flat water bodies (lakes/ponds have low NDVI like bare dirt, but near-zero slope)
    clearcut_bool = (clearcut_prob >= 0.48) & (slope_deg >= 1.5)
    clearcut_pct = float(clearcut_bool.mean() * 100.0)
    print(f"  Clear-cut / open-canopy area detected: {clearcut_pct:.1f}% of AOI")

    osm_mask = rasterize_osm_buffer(osm_ways, bbox, (h, w), buffer_px=max(8, int(round(18.0 / cell_size_m))))
    ridge_map = compute_unmapped_ridge_map(slrm_fine, osm_mask, cell_size_m)

    # Save full-AOI PNG overlays for the Leaflet map viewer
    Image.fromarray(slrm_u8, mode="L").save(out_dir / "lidar_slrm.png", optimize=True)
    Image.fromarray(hs_u8, mode="L").save(out_dir / "lidar_multidir_hillshade.png", optimize=True)
    Image.fromarray(hs_rgb, mode="RGB").save(out_dir / "lidar_hillshade_contours.png", optimize=True)

    # Semi-transparent magenta/yellow clear-cut overlay PNG (RGBA)
    cc_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    cc_rgba[clearcut_bool, 0] = 255
    cc_rgba[clearcut_bool, 1] = 210
    cc_rgba[clearcut_bool, 2] = 40
    cc_rgba[clearcut_bool, 3] = 95
    Image.fromarray(cc_rgba, mode="RGBA").save(out_dir / "clearcut_overlay.png", optimize=True)

    # Unmapped ridge heatmap PNG (RGBA) for Leaflet debugging
    r99 = float(np.percentile(ridge_map[ridge_map > 0], 99)) if np.any(ridge_map > 0) else 1.0
    rn = np.clip(ridge_map / max(r99, 1e-4), 0.0, 1.0)
    ridge_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    hot = rn > 0.25
    ridge_rgba[hot, 0] = 255
    ridge_rgba[hot, 1] = (255 * (1.0 - rn[hot])).astype(np.uint8)
    ridge_rgba[hot, 2] = 40
    ridge_rgba[hot, 3] = (210 * rn[hot]).astype(np.uint8)
    Image.fromarray(ridge_rgba, mode="RGBA").save(out_dir / "ridge_heatmap.png", optimize=True)

    print("  Saved lidar_slrm.png, lidar_multidir_hillshade.png, lidar_hillshade_contours.png, clearcut_overlay.png, ridge_heatmap.png")

    return {
        "cell_size_m": cell_size_m,
        "slrm_u8": slrm_u8,
        "hs_u8": hs_u8,
        "hs_contours_rgb": hs_rgb,
        "slope_deg": slope_deg,
        "clearcut_prob": clearcut_prob,
        "clearcut_bool": clearcut_bool,
        "osm_mask": osm_mask,
        "ridge_map": ridge_map,
    }
