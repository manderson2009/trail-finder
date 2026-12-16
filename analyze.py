"""Antigravity LLM analysis module (standalone Python SDK runner + shared prompt & schema)."""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Dict, List

TIER1_PROMPT = """You are an expert Pacific Northwest (Bellingham / Whatcom County, WA) geospatial analyst specializing in discovering UNMAPPED mountain bike singletrack trails from aerial imagery and 1m bare-earth LiDAR.

You are looking at a 2x2 contact sheet of 4 tiles. Each tile shows:
- LEFT: High-res RGB aerial imagery (Cyan = OSM roads, Green = Named official OSM trails, Magenta = Unnamed OSM paths — likely rider-traced unmarked trails!)
- RIGHT: WA DNR Bare-Earth LiDAR Hillshade (singletrack bench-cuts, berms, switchbacks, and rollers appear as crisp narrow lines even under dense forest canopy!)

A 3x3 coordinate grid (A1..C3) and 100m scale bar are overlaid on every panel.

YOUR TASK (Tier 1 High-Recall Triage):
Inspect ALL 4 tiles on this sheet. Ignore lines already covered by Cyan (OSM road) or Green (named official OSM trail). DO NOT ignore Magenta (unnamed OSM paths) — flag unmapped singletrack, extensions/branches off Magenta paths, AND notable Magenta unnamed trail networks!
Flag ANY tile containing unmapped narrow linear features that COULD be mountain bike singletrack, hand-built trail, or trail connectors — especially:
- Sinuous / contour-following narrow paths (~0.5-2m wide) in clear-cuts OR visible in bare-earth LiDAR under canopy
- Switchbacks, berms, rhythmic flow turns, or narrow tread exiting a clear-cut into standing trees
- Narrow singletrack branching off a mapped road/landing

Down-rank (do not confuse with MTB trails):
- Wide (>3m) graded logging spurs / landings
- Straight parallel fall-line yarding/skidder corridors radiating from a landing
- Natural dendritic creeks/gullies strictly confined to steep V-shaped valley bottoms

Respond with ONLY valid JSON:
{
  "sheet": "<filename>",
  "tiles": [
    {
      "tile_id": "rXcY",
      "promote_to_tier2": true,
      "initial_class": "mtb_singletrack | probable_singletrack | old_grade | skid_trail | creek | none",
      "confidence": 0.0,
      "grid_cells": ["B2", "C2"],
      "notes": "Brief visual evidence from RGB and/or LiDAR SLRM"
    }
  ]
}
"""

TIER2_PROMPT = """You are a senior Pacific Northwest trail scout verifying candidate UNMAPPED mountain bike trails near Bellingham, WA.

You are given TWO composite images for tile `{tile_id}` (480m x 480m, 3x3 grid A1..C3, 100m scale bar):
1. Primary 3-panel composite:
   - LEFT: Esri High-Res RGB Aerial (Cyan = mapped OSM road, Green = mapped OSM trail)
   - CENTER: 1m Bare-Earth LiDAR SLRM (bench-cuts, berms, switchbacks pop out sharply even under trees!)
   - RIGHT: Multi-Directional LiDAR Hillshade + 10m/50m elevation contours (shows slope, ridgelines, valley drainages)
2. Supplementary 2-panel composite:
   - LEFT: USGS NAIP RGB (alternate acquisition year — great for spotting fresh trails or newer clear-cuts!)
   - RIGHT: WA DNR Native Bare-Earth LiDAR Hillshade

CRITICAL DISTINCTIONS (Bellingham / Whatcom clear-cuts & timberland):
- **MTB Singletrack (HIGH VALUE):** Narrow (~0.5-1.5m), sinuous, crosses contour lines at rideable grades rather than plunging straight down a V-gully, has deliberate flow turns/berms/switchbacks, often enters timber at a clear-cut edge or links upper/lower logging roads.
- **Skid Trail / Yarding Corridor (FALSE POSITIVE):** Straight or fan-shaped radiating from a log landing, rough wide ruts, goes directly up/down the fall line, abruptly terminates inside the clear-cut.
- **Creek / Gully (FALSE POSITIVE):** Strictly follows concave contour V-notches (drainage bottoms), dendritic branching.
- **Logging Road / Decommissioned Spur:** Wide (3-5m+), uniform wide bench, dead-ends at a circular landing (though note if singletrack branches OFF an old spur!).

Ignore any trail/road already marked in Cyan (OSM road) or Green (named official trail). Note Magenta lines as unnamed OSM paths (likely rider-traced unmarked trails) and prioritize both completely unmapped LiDAR/RGB singletrack AND unmapped branches/extensions connecting to Magenta paths.
For EVERY distinct unmapped candidate feature in this tile (0, 1, or more), trace 2-5 normalized `(x, y)` points along the feature where `x in [0,1]` left-to-right and `y in [0,1]` top-to-bottom within a single panel!

Respond with ONLY valid JSON:
{
  "tile_id": "{tile_id}",
  "candidates": [
    {
      "title": "Short descriptive title (e.g., Sinuous switchbacks entering timber on SW clear-cut edge)",
      "classification": "mtb_singletrack | probable_singletrack | old_grade_or_connector | skid_trail | logging_road | creek",
      "confidence": 0.0,
      "in_clearcut": true,
      "visible_in_lidar": true,
      "visible_in_rgb": true,
      "grid_cells": ["B1", "B2"],
      "pixel_points_norm": [[0.22, 0.45], [0.48, 0.55], [0.65, 0.42]],
      "rationale": "Specific evidence comparing RGB, LiDAR SLRM, and contours (and why it is/isn't a skid trail or creek)."
    }
  ]
}
"""


def _extract_json(text: str) -> dict:
    """Robustly extract a JSON object from LLM output."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start : end + 1]
    return json.loads(text)


async def run_sdk_analysis(
    out_dir: Path,
    max_tier2: int = 12,
    concurrency: int = 3,
) -> Dict[str, Any]:
    """Run two-tier Vision LLM analysis via the local Antigravity Python SDK (`pip install google-antigravity`)."""
    try:
        from google.antigravity import Agent, LocalAgentConfig
    except ImportError as e:
        raise RuntimeError(
            "Antigravity Python SDK not installed in this venv. "
            "Install with `pip install google-antigravity` or run analysis via Antigravity CLI."
        ) from e

    idx = json.loads((out_dir / "tiles_index.json").read_text(encoding="utf-8"))
    tiles_by_id = {t["tile_id"]: t for t in idx["tiles"]}
    sheets: List[str] = idx["contact_sheets"]

    sem = asyncio.Semaphore(concurrency)
    tier1_results: List[dict] = []

    async def inspect_sheet(sheet_path: str) -> dict:
        async with sem:
            cfg = LocalAgentConfig(
                system_instructions="You are a concise geospatial image analyst. Always read the requested image file and output ONLY valid JSON.",
            )
            async with Agent(cfg) as agent:
                prompt = f"{TIER1_PROMPT}\n\nRead and inspect this contact sheet image: {sheet_path}"
                resp = await agent.chat(prompt)
                chunks = [tok async for tok in resp]
                return _extract_json("".join(chunks))

    print(f"Tier 1 (Antigravity SDK): inspecting {len(sheets)} contact sheets...")
    t1_raw = await asyncio.gather(*(inspect_sheet(s) for s in sheets), return_exceptions=True)
    promoted_ids: List[str] = []
    for item in t1_raw:
        if isinstance(item, Exception):
            print(f"  [warn] Tier 1 sheet failed: {item}")
            continue
        tier1_results.append(item)
        for t in item.get("tiles", []):
            if t.get("promote_to_tier2") and t.get("tile_id") in tiles_by_id:
                promoted_ids.append(t["tile_id"])

    # Deduplicate and cap to max_tier2, prioritizing higher Stage 3 rank
    promoted_ids = sorted(set(promoted_ids), key=lambda tid: tiles_by_id[tid]["stage3_rank"])[:max_tier2]
    print(f"Tier 2 (Antigravity SDK): deep-verifying {len(promoted_ids)} promoted tiles...")

    async def inspect_tile(tile_id: str) -> dict:
        t = tiles_by_id[tile_id]
        async with sem:
            cfg = LocalAgentConfig(
                system_instructions="You are a concise geospatial image analyst. Read both requested tile images and output ONLY valid JSON.",
            )
            async with Agent(cfg) as agent:
                prompt = (
                    TIER2_PROMPT.replace("{tile_id}", tile_id)
                    + f"\n\nRead BOTH images:\n1. Primary 3-panel composite: {t['composite_path']}\n2. Supplementary NAIP + WA DNR Hillshade: {t['supp_path']}"
                )
                resp = await agent.chat(prompt)
                chunks = [tok async for tok in resp]
                return _extract_json("".join(chunks))

    t2_raw = await asyncio.gather(*(inspect_tile(tid) for tid in promoted_ids), return_exceptions=True)
    all_candidates: List[dict] = []
    cid = 1
    for tid, item in zip(promoted_ids, t2_raw):
        if isinstance(item, Exception):
            print(f"  [warn] Tier 2 tile {tid} failed: {item}")
            continue
        for c in item.get("candidates", []):
            c["id"] = f"cand_{cid:02d}"
            c["tile_id"] = tid
            all_candidates.append(c)
            cid += 1

    out = {
        "engine": "google-antigravity-sdk",
        "tier1_sheets": tier1_results,
        "promoted_tiles": promoted_ids,
        "candidates": all_candidates,
    }
    (out_dir / "analysis_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {len(all_candidates)} verified candidates to analysis_results.json")
    return out
