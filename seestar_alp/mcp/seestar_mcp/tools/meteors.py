"""Shower-aware all-night meteor/fireball streak watcher with timelapse & photo mixing."""

from __future__ import annotations

import asyncio
import json
import math
import time
from datetime import datetime, timezone
from typing import Any

import cv2
import ephem
import numpy as np

from seestar_mcp._ext_common import (
    fetch_live_stream_jpeg,
    get_observer_config,
    load_state,
    make_ephem_observer,
    start_background_job,
    timestamp_slug,
)
from seestar_mcp.safety import require_confirm
from seestar_mcp.tools.library import resolve_unsorted_bundle
from seestar_mcp.tools.movement import set_view_mode_tool

# Annual major meteor showers (month, day) active windows + peak + ZHR + radiant RA/Dec
_METEOR_SHOWERS: tuple[dict[str, Any], ...] = (
    {"name": "Quadrantids", "start": (12, 28), "peak": (1, 3), "end": (1, 12), "zhr": 120, "ra": 15.33, "dec": 49.0},
    {"name": "Lyrids", "start": (4, 16), "peak": (4, 22), "end": (4, 25), "zhr": 18, "ra": 18.07, "dec": 34.0},
    {"name": "Eta Aquariids", "start": (4, 19), "peak": (5, 6), "end": (5, 28), "zhr": 50, "ra": 22.53, "dec": -1.0},
    {"name": "Perseids", "start": (7, 17), "peak": (8, 12), "end": (8, 24), "zhr": 100, "ra": 3.20, "dec": 58.0},
    {"name": "Draconids", "start": (10, 6), "peak": (10, 8), "end": (10, 10), "zhr": 10, "ra": 17.47, "dec": 54.0},
    {"name": "Orionids", "start": (10, 2), "peak": (10, 21), "end": (11, 7), "zhr": 20, "ra": 6.33, "dec": 16.0},
    {"name": "Leonids", "start": (11, 6), "peak": (11, 17), "end": (11, 30), "zhr": 15, "ra": 10.13, "dec": 22.0},
    {"name": "Geminids", "start": (12, 4), "peak": (12, 14), "end": (12, 20), "zhr": 150, "ra": 7.47, "dec": 33.0},
    {"name": "Ursids", "start": (12, 17), "peak": (12, 22), "end": (12, 26), "zhr": 10, "ra": 14.47, "dec": 76.0},
)


def _date_in_window(month: int, day: int, start: tuple[int, int], end: tuple[int, int]) -> bool:
    cur = (month, day)
    if start <= end:
        return start <= cur <= end
    return cur >= start or cur <= end


def detect_meteor_streak(prev_bgr: np.ndarray, curr_bgr: np.ndarray, diff_thresh: int = 45, min_len: int = 35) -> list[list[int]]:
    """Detect sudden bright linear streaks (meteors/fireballs) using frame-diff + HoughLinesP."""
    g1 = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)
    diff = cv2.subtract(g2, g1)
    _, thresh = cv2.threshold(diff, diff_thresh, 255, cv2.THRESH_BINARY)
    lines = cv2.HoughLinesP(thresh, 1, np.pi / 180.0, threshold=25, minLineLength=min_len, maxLineGap=10)
    if lines is None:
        return []
    return [[int(x1), int(y1), int(x2), int(y2)] for x1, y1, x2, y2 in lines[:, 0]]


async def check_active_meteor_showers_tool(date: str = "today") -> dict[str, Any]:
    """Check the annual meteor shower calendar to see if any shower is active/peaking tonight."""
    if date.strip().lower() == "today":
        dt = datetime.now(timezone.utc)
    else:
        try:
            dt = datetime.strptime(date.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            return {"ok": False, "error": "date must be 'today' or YYYY-MM-DD"}

    obs_cfg = get_observer_config()
    active: list[dict[str, Any]] = []
    for sh in _METEOR_SHOWERS:
        if not _date_in_window(dt.month, dt.day, sh["start"], sh["end"]):
            continue
        is_peak = abs((dt.month, dt.day)[1] - sh["peak"][1]) <= 2 and dt.month == sh["peak"][0]
        radiant_alt: float | None = None
        if obs_cfg.get("configured"):
            obs = make_ephem_observer(dt, obs_cfg)
            body = ephem.FixedBody()
            body._ra = ephem.hours(str(sh["ra"]))
            body._dec = ephem.degrees(str(sh["dec"]))
            body.compute(obs)
            radiant_alt = round(math.degrees(float(body.alt)), 1)
        active.append(
            {
                "name": sh["name"],
                "zhr": sh["zhr"],
                "is_near_peak": is_peak,
                "radiant_ra_h": sh["ra"],
                "radiant_dec_deg": sh["dec"],
                "radiant_alt_deg": radiant_alt,
            }
        )

    return {
        "ok": True,
        "date": dt.strftime("%Y-%m-%d"),
        "shower_active": bool(active),
        "active_showers": active,
    }


async def start_meteor_shower_night_tool(
    min_zhr: int = 10,
    duration_hours: float = 6.0,
    mix_timelapse: bool = True,
    timelapse_interval_s: float = 15.0,
    mix_photos: bool = True,
    force: bool = False,
    background: bool = False,
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """All-night adaptive meteor shower watcher. Only runs if a shower is active (unless force=true)."""
    gated = require_confirm(
        "start_meteor_shower_night",
        confirm,
        "start_meteor_shower_night runs an all-night wide-angle capture loop; pass confirm=true.",
    )
    if gated:
        return gated

    check = await check_active_meteor_showers_tool()
    qualifying = [s for s in check.get("active_showers", []) if s["zhr"] >= int(min_zhr)]
    if not qualifying and not force:
        return {
            "ok": False,
            "error": "No qualifying meteor shower is active tonight. Pass force=true to run anyway.",
            "checked": check,
        }

    if background:
        return start_background_job(
            "meteor_shower_night",
            lambda: start_meteor_shower_night_tool(
                min_zhr=min_zhr,
                duration_hours=duration_hours,
                mix_timelapse=mix_timelapse,
                timelapse_interval_s=timelapse_interval_s,
                mix_photos=mix_photos,
                force=force,
                background=False,
                confirm=True,
                telescope_id=telescope_id,
            ),
        )

    shower_name = qualifying[0]["name"] if qualifying else "Sporadic_Watch"
    bundle = resolve_unsorted_bundle(f"meteors_{shower_name}")
    raw_dir = bundle / "raw"
    tl_dir = bundle / "timelapse_frames"
    raw_dir.mkdir(exist_ok=True)
    if mix_timelapse:
        tl_dir.mkdir(exist_ok=True)

    await set_view_mode_tool("wide", telescope_id=telescope_id)
    prev_frame: np.ndarray | None = None
    streaks_found: list[dict[str, Any]] = []
    tl_frames = 0
    last_tl = 0.0
    deadline = time.monotonic() + max(60.0, float(duration_hours) * 3600.0)

    while time.monotonic() < deadline:
        jpeg_bytes, _ = await fetch_live_stream_jpeg(telescope_id=telescope_id)
        if jpeg_bytes:
            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None:
                now = time.monotonic()
                if prev_frame is not None:
                    lines = detect_meteor_streak(prev_frame, frame)
                    if lines:
                        slug = timestamp_slug()
                        out_p = raw_dir / f"meteor_{slug}.jpg"
                        cv2.imwrite(str(out_p), frame)
                        streaks_found.append({"timestamp": slug, "lines": len(lines), "path": str(out_p)})
                if mix_timelapse and (now - last_tl) >= float(timelapse_interval_s):
                    cv2.imwrite(str(tl_dir / f"tl_{tl_frames:05d}.jpg"), frame)
                    tl_frames += 1
                    last_tl = now
                prev_frame = frame
        await asyncio.sleep(0.5)

    meta = {
        "location_label": load_state().get("location_label", "default"),
        "category": "space",
        "subcategory": f"meteors/{shower_name}",
        "target": shower_name,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "streaks_captured": len(streaks_found),
        "timelapse_frames": tl_frames,
        "mix_photos": mix_photos,
    }
    (bundle / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"ok": True, "bundle_dir": str(bundle), "metadata": meta, "streaks": streaks_found}


def register(mcp: Any) -> None:
    mcp.tool(name="check_active_meteor_showers")(check_active_meteor_showers_tool)
    mcp.tool(name="start_meteor_shower_night")(start_meteor_shower_night_tool)
