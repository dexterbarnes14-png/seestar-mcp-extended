"""Mega Photo: chunked ultra-high-resolution deep-space mosaic + 360 surroundings + whole-sky pre-capture."""

from __future__ import annotations

import asyncio
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2

from seestar_mcp._ext_common import (
    S30_PLUS_TELE_FOV_DEG,
    check_solar_safety,
    load_state,
    start_background_job,
)
from seestar_mcp.safety import require_confirm
from seestar_mcp.tools.library import resolve_unsorted_bundle
from seestar_mcp.tools.media import make_stack_progress_gif_tool, stitch_images_tool
from seestar_mcp.tools.movement import scope_goto_altaz_tool, set_view_mode_tool
from seestar_mcp.tools.pointing import goto_target_tool
from seestar_mcp.tools.video import capture_snapshot_tool


async def plan_mega_photo_tool(
    name: str,
    center_ra_hours: float,
    center_dec_deg: float,
    width_deg: float = 6.0,
    height_deg: float = 4.5,
    overlap: float = 0.20,
    panel_minutes: int = 10,
    filter_slot: int = 2,
) -> dict[str, Any]:
    """Plan a chunked Mega Photo grid and save manifest.json in unsorted/ (ready for review before running)."""
    step_deg = max(1.0, S30_PLUS_TELE_FOV_DEG * (1.0 - max(0.05, min(0.5, float(overlap)))))
    cols = max(1, int(math.ceil(float(width_deg) / step_deg)))
    rows = max(1, int(math.ceil(float(height_deg) / step_deg)))
    cos_dec = max(0.15, math.cos(math.radians(center_dec_deg)))

    tiles: list[dict[str, Any]] = []
    idx = 0
    for r in range(rows):
        dec_off = (r - (rows - 1) / 2.0) * step_deg
        dec = max(-89.0, min(89.0, center_dec_deg + dec_off))
        for c in range(cols):
            idx += 1
            ra_deg_off = (c - (cols - 1) / 2.0) * (step_deg / cos_dec)
            ra_h = (center_ra_hours + ra_deg_off / 15.0) % 24.0
            tiles.append(
                {
                    "id": f"tile_{idx:03d}_r{r+1}c{c+1}",
                    "row": r + 1,
                    "col": c + 1,
                    "ra_hours": round(ra_h, 5),
                    "dec_deg": round(dec, 5),
                    "status": "pending",
                    "image_path": None,
                }
            )

    bundle = resolve_unsorted_bundle(f"MegaPhoto_{name}")
    (bundle / "single_tiles").mkdir(exist_ok=True)
    (bundle / "surroundings_360").mkdir(exist_ok=True)
    (bundle / "whole_sky_before").mkdir(exist_ok=True)

    manifest = {
        "name": name,
        "status": "planned",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "center_ra_hours": center_ra_hours,
        "center_dec_deg": center_dec_deg,
        "width_deg": width_deg,
        "height_deg": height_deg,
        "overlap": overlap,
        "panel_minutes": panel_minutes,
        "filter_slot": filter_slot,
        "total_tiles": len(tiles),
        "estimated_hours": round((len(tiles) * panel_minutes) / 60.0, 2),
        "surroundings_360_done": False,
        "whole_sky_before_done": False,
        "tiles": tiles,
    }
    manifest_path = bundle / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    meta = {
        "location_label": load_state().get("location_label", "default"),
        "category": "space",
        "subcategory": "ultra_mosaic",
        "target": name,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "status": "in_progress",
        "filter": "LP" if filter_slot == 2 else "IR-cut",
        "exposure": f"{panel_minutes}min/tile x {len(tiles)} tiles",
    }
    (bundle / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "bundle_dir": str(bundle),
        "manifest_path": str(manifest_path),
        "single_tiles_dir": str(bundle / "single_tiles"),
        "surroundings_360_dir": str(bundle / "surroundings_360"),
        "whole_sky_before_dir": str(bundle / "whole_sky_before"),
        "manifest": manifest,
        "decision_required": "Review tile count, duration, and pre-capture 360°/whole-sky plan before calling run_mega_photo(..., confirm=true).",
    }


async def run_mega_photo_tool(
    manifest_path: str,
    capture_360_before: bool = True,
    capture_whole_sky_before: bool = True,
    max_panels_tonight: int = 6,
    solar_filter_confirmed: bool = False,
    background: bool = False,
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Run a planned Mega Photo: 360° surroundings -> whole-sky dome -> chunked tiles saved in single_tiles/ -> stitch."""
    gated = require_confirm(
        "run_mega_photo",
        confirm,
        "run_mega_photo captures a 360° panorama, whole-sky dome, and multi-panel deep-sky grid; pass confirm=true.",
    )
    if gated:
        return gated
    if background:
        return start_background_job(
            "mega_photo",
            lambda: run_mega_photo_tool(
                manifest_path=manifest_path,
                capture_360_before=capture_360_before,
                capture_whole_sky_before=capture_whole_sky_before,
                max_panels_tonight=max_panels_tonight,
                solar_filter_confirmed=solar_filter_confirmed,
                background=False,
                confirm=True,
                telescope_id=telescope_id,
            ),
        )

    mf_path = Path(manifest_path)
    if not mf_path.exists():
        return {"ok": False, "error": f"Manifest not found: {manifest_path}"}
    bundle = mf_path.parent
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    manifest["status"] = "in_progress"
    mf_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 1. Pre-run full 360° surroundings panorama (where the Seestar was sitting)
    if capture_360_before and not manifest.get("surroundings_360_done"):
        sur_dir = bundle / "surroundings_360"
        sur_dir.mkdir(exist_ok=True)
        await set_view_mode_tool("wide", telescope_id=telescope_id)
        for az in range(0, 360, 36):  # 10 wide 43.5° frames = full 360° ring
            if check_solar_safety(12.0, float(az), solar_filter_confirmed=solar_filter_confirmed):
                continue
            await scope_goto_altaz_tool(12.0, float(az), f"360_az{az}", solar_filter_confirmed, telescope_id)
            await asyncio.sleep(1.2)
            await capture_snapshot_tool(str(sur_dir / f"ring_az_{az:03d}.jpg"), camera="wide", telescope_id=telescope_id)
        await stitch_images_tool(str(sur_dir), str(bundle / "surroundings_360.jpg"), mode="panorama")
        manifest["surroundings_360_done"] = True
        mf_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 2. Pre-run "Whole Sky" wide-angle dome snapshot
    if capture_whole_sky_before and not manifest.get("whole_sky_before_done"):
        sky_dir = bundle / "whole_sky_before"
        sky_dir.mkdir(exist_ok=True)
        await set_view_mode_tool("wide", telescope_id=telescope_id)
        for alt in (35.0, 70.0):
            for az in range(0, 360, 45):
                if check_solar_safety(alt, float(az), solar_filter_confirmed=solar_filter_confirmed):
                    continue
                await scope_goto_altaz_tool(alt, float(az), f"sky_a{int(alt)}_z{az}", solar_filter_confirmed, telescope_id)
                await asyncio.sleep(1.2)
                await capture_snapshot_tool(str(sky_dir / f"sky_alt{int(alt):02d}_az{az:03d}.jpg"), camera="wide", telescope_id=telescope_id)
        await stitch_images_tool(str(sky_dir), str(bundle / "whole_sky_before.jpg"), mode="panorama")
        manifest["whole_sky_before_done"] = True
        mf_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 3. Capture pending high-resolution telephoto chunks into single_tiles/
    single_dir = bundle / "single_tiles"
    single_dir.mkdir(exist_ok=True)
    await set_view_mode_tool("stargazing", telescope_id=telescope_id)
    captured_this_run = 0
    for tile in manifest["tiles"]:
        if tile["status"] == "done":
            continue
        if captured_this_run >= int(max_panels_tonight):
            break
        await goto_target_tool(tile["id"], str(tile["ra_hours"]), str(tile["dec_deg"]), telescope_id=telescope_id)
        await asyncio.sleep(2.0)
        tile_path = single_dir / f"{tile['id']}.jpg"
        snap = await capture_snapshot_tool(str(tile_path), camera="tele", telescope_id=telescope_id)
        if snap.get("ok"):
            tile["status"] = "done"
            tile["image_path"] = str(tile_path)
            captured_this_run += 1
        mf_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    done_count = sum(1 for t in manifest["tiles"] if t["status"] == "done")
    if done_count == manifest["total_tiles"]:
        manifest["status"] = "completed"
        meta_path = bundle / "metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["status"] = "completed"
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    mf_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    stitched = await stitch_mega_photo_tool(str(mf_path)) if done_count >= 2 else None
    return {
        "ok": True,
        "manifest_status": manifest["status"],
        "captured_this_run": captured_this_run,
        "done_tiles": done_count,
        "total_tiles": manifest["total_tiles"],
        "stitched": stitched,
    }


async def stitch_mega_photo_tool(manifest_path: str) -> dict[str, Any]:
    """Stitch all single_tiles/ into mega_photo.png + web preview + progress GIF."""
    mf_path = Path(manifest_path)
    if not mf_path.exists():
        return {"ok": False, "error": f"Manifest not found: {manifest_path}"}
    bundle = mf_path.parent
    single_dir = bundle / "single_tiles"
    res = await stitch_images_tool(str(single_dir), str(bundle / "mega_photo.png"), mode="panorama")
    if res.get("ok"):
        img = cv2.imread(res["output_path"])
        if img is not None:
            h, w = img.shape[:2]
            scale = min(1.0, 1600.0 / max(1, max(h, w)))
            preview = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))
            cv2.imwrite(str(bundle / "mega_photo_preview.jpg"), preview)
    gif = await make_stack_progress_gif_tool(str(single_dir), str(bundle / "progress.gif"))
    return {"ok": res.get("ok", False), "stitch": res, "progress_gif": gif}


def register(mcp: Any) -> None:
    mcp.tool(name="plan_mega_photo")(plan_mega_photo_tool)
    mcp.tool(name="run_mega_photo")(run_mega_photo_tool)
    mcp.tool(name="stitch_mega_photo")(stitch_mega_photo_tool)
