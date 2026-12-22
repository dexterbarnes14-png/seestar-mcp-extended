"""Automatic garden spotters for Seestar S30 Plus:
- auto_bird_spotter : Wide (43.5°) watch -> center -> tele (3.0°) burst + species tag -> flight clip -> return to wide
- pet_dog_watch  : Wide watch tuned for pets/dogs with anti-'empty photo' subject & sharpness gate + cute best-shot picker
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from seestar_mcp._ext_common import (
    fetch_live_stream_jpeg,
    load_state,
    start_background_job,
    timestamp_slug,
)
from seestar_mcp.safety import require_confirm
from seestar_mcp.tools.active_track import start_active_track_tool
from seestar_mcp.tools.library import resolve_unsorted_bundle
from seestar_mcp.tools.movement import scope_speed_move_tool, set_view_mode_tool
from seestar_mcp.tools.sky_extras import classify_wildlife_frame_tool
from seestar_mcp.tools.video import capture_burst_tool, load_focus_preset_tool, record_video_tool
from seestar_mcp.tools.vision_assist import apply_cinematic_bokeh_tool


def score_pet_frame(frame: np.ndarray, prev_gray: np.ndarray | None = None, min_blob_area_px: int = 250) -> dict[str, Any]:
    """Score a frame for subject presence, sharpness, exposure, and centeredness (prevents 'photo of nothing')."""
    if frame is None or frame.size == 0:
        return {"keep": False, "score": 0.0, "reason": "empty_frame"}

    small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_luma = float(np.mean(gray))

    if mean_luma < 25.0:
        return {"keep": False, "score": 0.0, "reason": "too_dark", "mean_luma": round(mean_luma, 1)}
    if mean_luma > 235.0:
        return {"keep": False, "score": 0.0, "reason": "overexposed", "mean_luma": round(mean_luma, 1)}
    if sharpness < 18.0:
        return {"keep": False, "score": 0.0, "reason": "too_blurry", "sharpness": round(sharpness, 1)}

    has_subject = False
    center_bonus = 0.5
    blob_area = 0.0
    if prev_gray is not None and prev_gray.shape == gray.shape:
        diff = cv2.absdiff(prev_gray, gray)
        _, mask = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            big = max(cnts, key=cv2.contourArea)
            blob_area = float(cv2.contourArea(big))
            if blob_area >= float(min_blob_area_px):
                has_subject = True
                x, y, bw, bh = cv2.boundingRect(big)
                cx_n = (x + bw / 2.0) / 320.0
                cy_n = (y + bh / 2.0) / 180.0
                dist = math.hypot(cx_n - 0.5, cy_n - 0.5)
                center_bonus = max(0.1, 1.0 - dist * 1.4)
    else:
        # No previous frame -> rely on edge richness so flat walls/sky don't trigger
        edges = cv2.Canny(gray, 60, 150)
        edge_pct = float(np.count_nonzero(edges)) / float(gray.size) * 100.0
        has_subject = edge_pct >= 2.5

    if not has_subject:
        return {
            "keep": False,
            "score": 0.0,
            "reason": "no_subject_detected",
            "blob_area_px": round(blob_area, 1),
            "sharpness": round(sharpness, 1),
        }

    # Exposure sweet spot near 120 luma
    exp_bonus = max(0.2, 1.0 - abs(mean_luma - 120.0) / 140.0)
    total_score = round(sharpness * center_bonus * exp_bonus, 2)
    return {
        "keep": True,
        "score": total_score,
        "reason": "subject_confirmed",
        "blob_area_px": round(blob_area, 1),
        "sharpness": round(sharpness, 1),
        "mean_luma": round(mean_luma, 1),
        "center_bonus": round(center_bonus, 2),
    }


async def auto_bird_spotter_tool(
    duration_minutes: int = 15,
    max_events: int = 5,
    try_flight_clip: bool = True,
    flight_clip_s: float = 6.0,
    min_motion_area_px: int = 25,
    background: bool = True,
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Automatic bird spotter: watch wide (43.5°) -> center -> flip tele (3.0°) burst + species tag -> optional flight clip -> return to wide."""
    gated = require_confirm(
        "auto_bird_spotter",
        confirm,
        "auto_bird_spotter monitors the garden, flips between wide/telephoto, and captures bird photos; pass confirm=true.",
    )
    if gated:
        return gated

    dur_s = max(15.0, min(7200.0, float(duration_minutes) * 60.0))

    async def _run() -> dict[str, Any]:
        deadline = time.monotonic() + dur_s
        events: list[dict[str, Any]] = []
        prev_gray: np.ndarray | None = None
        state = load_state()
        cal = state.get("dual_camera_offset") or {}
        dx_off_deg = float(cal.get("dx_deg", 0.0)) if cal.get("calibrated") else 0.0
        dy_off_deg = float(cal.get("dy_deg", 0.0)) if cal.get("calibrated") else 0.0

        await set_view_mode_tool("wide", telescope_id=telescope_id)
        try:
            while time.monotonic() < deadline and len(events) < int(max_events):
                raw, err = await fetch_live_stream_jpeg(telescope_id=telescope_id, timeout=2.0)
                if not raw:
                    if err and ("unreachable" in err.lower() or "connect" in err.lower()):
                        return {"ok": False, "error": f"Bird spotter stopped: {err}", "events": events}
                    await asyncio.sleep(0.25)
                    continue

                arr = np.frombuffer(raw, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None or frame.size == 0:
                    continue
                small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                if prev_gray is None:
                    prev_gray = gray
                    continue

                diff = cv2.absdiff(prev_gray, gray)
                prev_gray = gray
                _, mask = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
                cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not cnts:
                    await asyncio.sleep(0.15)
                    continue
                big = max(cnts, key=cv2.contourArea)
                if cv2.contourArea(big) < float(min_motion_area_px):
                    await asyncio.sleep(0.15)
                    continue

                # Center detected bird before flipping to telephoto
                x, y, bw, bh = cv2.boundingRect(big)
                adj_dx = ((x + bw / 2.0) / 320.0 - 0.5) + (dx_off_deg / 43.5)
                adj_dy = ((y + bh / 2.0) / 180.0 - 0.5) + (dy_off_deg / 43.5)
                mag = math.hypot(adj_dx, adj_dy)
                if mag > 0.04:
                    ang = int(round(math.degrees(math.atan2(-adj_dy, adj_dx)))) % 360
                    spd = max(60, min(1100, int(round(mag * 1600.0))))
                    await scope_speed_move_tool(angle=ang, speed=spd, duration_s=0.3, telescope_id=telescope_id)

                bundle = resolve_unsorted_bundle(f"bird_{timestamp_slug()}")
                await load_focus_preset_tool("feeder_50m", telescope_id=telescope_id)
                await set_view_mode_tool("scenery", telescope_id=telescope_id)

                # Capture perched close-up burst
                burst = await capture_burst_tool(count=4, interval_ms=200, output_dir=str(bundle / "raw"), telescope_id=telescope_id)
                species_info: dict[str, Any] | None = None
                saved = burst.get("files") or burst.get("saved") or []
                if saved and Path(saved[0]).exists():
                    species_info = await classify_wildlife_frame_tool(str(saved[0]), write_metadata=True)

                # Optional flight-capture video clip
                flight_res: dict[str, Any] | None = None
                if try_flight_clip:
                    vid_path = bundle / "flight_attempt.mp4"
                    flight_res = await record_video_tool(duration_s=float(flight_clip_s), output_path=str(vid_path), telescope_id=telescope_id)

                # Always write metadata.json and return immediately to Ultra-Wide state
                meta_path = bundle / "metadata.json"
                if not meta_path.exists():
                    meta = {
                        "location_label": load_state().get("location_label", "default"),
                        "category": "wildlife",
                        "subcategory": "birds/unidentified",
                        "target": "GardenBird",
                        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                        "status": "ready",
                    }
                    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

                events.append(
                    {
                        "bundle_dir": str(bundle),
                        "burst": burst,
                        "species": species_info,
                        "flight_clip": flight_res,
                    }
                )
                await set_view_mode_tool("wide", telescope_id=telescope_id)
                prev_gray = None
                await asyncio.sleep(2.0)
        finally:
            await set_view_mode_tool("wide", telescope_id=telescope_id)

        return {"ok": True, "events_captured": len(events), "returned_to_wide": True, "events": events}

    if background:
        return start_background_job("auto_bird_spotter", _run, total_steps=max(1, int(max_events)), eta_hint_s=dur_s)
    return await _run()


async def pet_dog_watch_tool(
    dog_name: str = "dog",
    duration_minutes: int = 20,
    apply_bokeh: bool = True,
    min_blob_area_px: int = 250,
    background: bool = True,
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Watch the garden in wide mode for a dog/pet, track it smoothly, and save ONLY real sharp subject photos."""
    gated = require_confirm(
        "pet_dog_watch",
        confirm,
        f"pet_dog_watch monitors and actively tracks {dog_name} in wide mode; pass confirm=true.",
    )
    if gated:
        return gated

    slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in dog_name.strip().lower()) or "dog"
    dur_s = max(15.0, min(7200.0, float(duration_minutes) * 60.0))

    async def _run() -> dict[str, Any]:
        bundle = resolve_unsorted_bundle(f"{slug}_{timestamp_slug()}")
        raw_dir = bundle / "raw"
        raw_dir.mkdir(exist_ok=True)

        await set_view_mode_tool("wide", telescope_id=telescope_id)
        deadline = time.monotonic() + dur_s
        prev_gray: np.ndarray | None = None
        best_score = -1.0
        best_path: Path | None = None
        kept_count = 0
        skipped_empty = 0

        while time.monotonic() < deadline:
            raw, err = await fetch_live_stream_jpeg(telescope_id=telescope_id, timeout=2.0)
            if not raw:
                if err and ("unreachable" in err.lower() or "connect" in err.lower()):
                    return {
                        "ok": False,
                        "error": f"{dog_name} watch stopped: {err}",
                        "kept_photos": kept_count,
                        "skipped_empty_frames": skipped_empty,
                    }
                await asyncio.sleep(0.25)
                continue

            arr = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None or frame.size == 0:
                continue

            q = score_pet_frame(frame, prev_gray=prev_gray, min_blob_area_px=min_blob_area_px)
            small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            prev_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            if not q["keep"]:
                skipped_empty += 1
                await asyncio.sleep(0.2)
                continue

            # Confirmed subject! Save frame & kick off a short ActiveTrack burst for dog
            kept_count += 1
            fp = raw_dir / f"{slug}_{kept_count:03d}.jpg"
            cv2.imwrite(str(fp), frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
            if q["score"] > best_score:
                best_score = q["score"]
                best_path = fp

            if kept_count == 1:
                # Start short non-blocking ActiveTrack clip following the dog in wide mode
                await start_active_track_tool(
                    subject_type="dog",
                    camera="wide",
                    zoom_level=1.2,
                    duration_s=20.0,
                    record_output=True,
                    background=False,
                    confirm=True,
                    telescope_id=telescope_id,
                )
            await asyncio.sleep(0.8)

        final_photo: str | None = None
        bokeh_res: dict[str, Any] | None = None
        if best_path is not None and best_path.exists():
            best_dest = bundle / f"best_{slug}.jpg"
            img = cv2.imread(str(best_path))
            if img is not None:
                cv2.imwrite(str(best_dest), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                final_photo = str(best_dest)
                if apply_bokeh:
                    bokeh_res = await apply_cinematic_bokeh_tool(str(best_dest), str(bundle / f"best_{slug}_cinematic.jpg"))

        meta = {
            "location_label": load_state().get("location_label", "default"),
            "category": "wildlife",
            "subcategory": f"dogs/{slug}",
            "target": dog_name,
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "status": "ready",
            "kept_photos": kept_count,
            "skipped_empty_frames": skipped_empty,
            "best_score": round(best_score, 2) if best_score > 0 else 0.0,
        }
        (bundle / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {
            "ok": True,
            "dog_name": dog_name,
            "bundle_dir": str(bundle),
            "kept_photos": kept_count,
            "skipped_empty_frames": skipped_empty,
            "best_photo": final_photo,
            "cinematic_bokeh": bokeh_res,
        }

    if background:
        return start_background_job(f"dog_watch_{slug}", _run, total_steps=max(1, int(duration_minutes)), eta_hint_s=dur_s)
    return await _run()


def register(mcp: Any) -> None:
    mcp.tool(name="auto_bird_spotter")(auto_bird_spotter_tool)
    mcp.tool(name="pet_dog_watch")(pet_dog_watch_tool)
