"""Main CLI entrypoint for the Bellingham LiDAR + Aerial MTB Trail Finder pipeline."""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from analyze import run_sdk_analysis
from fetch import fetch_all
from lidar_proc import process_all
from report import build_reports
from tiler import generate_tiles

DEFAULT_LAT = 48.692923330806124
DEFAULT_LON = -122.37276520404575


def main() -> None:
    parser = argparse.ArgumentParser(description="Find unmapped MTB trails using Aerial RGB + 1m Bare-Earth LiDAR + Antigravity LLMs.")
    parser.add_argument("--lat", type=float, default=DEFAULT_LAT, help="Target center latitude")
    parser.add_argument("--lon", type=float, default=DEFAULT_LON, help="Target center longitude")
    parser.add_argument("--radius", type=float, default=1200.0, help="Half-width of square AOI in ground meters (default: 1200 -> 2.4km x 2.4km)")
    parser.add_argument("--name", type=str, default="target_48_693", help="Run folder name inside ./data/")
    parser.add_argument("--tile-size", type=float, default=480.0, help="Tile size in ground meters (default: 480)")
    parser.add_argument("--overlap", type=float, default=80.0, help="Overlap between adjacent tiles in meters (default: 80)")
    parser.add_argument("--force-fetch", action="store_true", help="Re-download cached imagery/LiDAR/OSM")
    parser.add_argument("--fetch-only", action="store_true", help="Only fetch and cache remote imagery/LiDAR/OSM")
    parser.add_argument("--osm-profile-only", action="store_true", help="Fast mode: fetch only OSM + 1m LiDAR DEM + Esri/DNR basemaps and build gradient profiles (skip tiling & AI)")
    parser.add_argument("--analyze-sdk", action="store_true", help="Run Tier 1 + Tier 2 LLM inspection via google-antigravity SDK")
    parser.add_argument("--max-tier2", type=int, default=12, help="Max tiles promoted to Tier 2 deep analysis")
    parser.add_argument("--report-only", action="store_true", help="Rebuild GeoJSON, GPX, and report.html from existing data & analysis_results.json")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir / "data" / args.name

    if args.report_only:
        build_reports(out_dir)
        return

    if args.osm_profile_only:
        from fetch import ESRI_WORLD_IMAGERY, WA_DNR_HILLSHADE, fetch_osm_ways, fetch_tiled_dem_f32, fetch_tiled_image
        from geo import BBox3857
        import json

        bbox = BBox3857.from_center(args.lat, args.lon, args.radius)
        out_dir.mkdir(parents=True, exist_ok=True)
        south, west, north, east = bbox.to_wgs84_bounds()
        meta = {
            "center_lat": args.lat,
            "center_lon": args.lon,
            "radius_m": args.radius,
            "ground_size_m": args.radius * 2.0,
            "bbox_3857": [bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax],
            "bbox_wgs84": [south, west, north, east],
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Fast OSM + LiDAR Profile Mode for ({args.lat:.5f}, {args.lon:.5f}), {args.radius*2:.0f}m box...")
        fetch_osm_ways(bbox, out_dir / "osm_ways.json", force=args.force_fetch)
        dem_px = max(1200, min(3200, (int(round(args.radius * 2.0)) // 2) * 2))
        fetch_tiled_dem_f32(bbox, total_size=dem_px, grid_n=2, out_path=out_dir / "lidar_dem.npy", force=args.force_fetch)
        fetch_tiled_image(ESRI_WORLD_IMAGERY, bbox, total_size=2048, grid_n=1, extra_params={}, out_path=out_dir / "esri_rgb.png", force=args.force_fetch)
        fetch_tiled_image(WA_DNR_HILLSHADE, bbox, total_size=2048, grid_n=1, extra_params={"transparent": "false"}, out_path=out_dir / "wa_dnr_hillshade.png", force=args.force_fetch)
        build_reports(out_dir)
        return

    # Stage 1 & 2: Fetch Esri RGB, NAIP RGB/CIR, 3DEP 1m LiDAR DEM, WA DNR Hillshade, OSM
    data = fetch_all(args.lat, args.lon, args.radius, out_dir, force=args.force_fetch)
    if args.fetch_only:
        print("Fetch complete (--fetch-only).")
        return

    # Stage 2b & 3: LiDAR SLRM, Multi-Dir Hillshade, Clear-Cut Mask, Unmapped Hessian Ridge Pre-Filter
    proc = process_all(
        dem=data["dem"],
        bbox=data["bbox"],
        esri_rgb_path=data["esri_rgb"],
        naip_cir_path=data["naip_cir"],
        osm_ways=data["osm"]["ways"],
        out_dir=out_dir,
    )

    # Stage 3b: Overlapping tiles, 3-panel composites, Tier 1 contact sheets
    tiles_ranked = generate_tiles(
        bbox=data["bbox"],
        out_dir=out_dir,
        proc=proc,
        osm_ways=data["osm"]["ways"],
        tile_size_m=args.tile_size,
        overlap_m=args.overlap,
    )

    print("\nTop 10 Stage-3 Priority Tiles (LiDAR Micro-Relief + Clear-Cut):")
    for t in tiles_ranked[:10]:
        print(
            f"  #{t['stage3_rank']:2d} {t['tile_id']} | priority={t['priority_score']:.3f} | "
            f"clearcut={t['clearcut_pct']:4.1f}% | ridge97={t['ridge_p97']:.3f} | slope={t['slope_mean_deg']:4.1f}°"
        )

    # Stage 4: Optional standalone Antigravity SDK analysis
    if args.analyze_sdk:
        asyncio.run(run_sdk_analysis(out_dir, max_tier2=args.max_tier2))

    # Stage 5: Build GeoJSON, GPX, and interactive Leaflet map viewer
    build_reports(out_dir)


if __name__ == "__main__":
    main()
