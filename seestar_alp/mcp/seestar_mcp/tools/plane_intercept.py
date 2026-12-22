"""Modular 3-stage plane intercept commands for Seestar S30 Plus:
1. plane_scan_incoming  - Wide-radius ADS-B CPA scan (horizon + solar keep-out checked)
2. plane_wide_acquire   - Wait in wide (43.5°) mode, spot motion, center target
3. plane_tele_closeup   - Lead-flip to telephoto (3.0°), fast shutter, smooth track + video + best frame
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np

from seestar_mcp._ext_common import (
    check_solar_safety,
    ensure_media_dir,
    fetch_live_stream_jpeg,
    get_observer_config,
    haversine_bearing_alt_deg,
    load_state,
    start_background_job,
    timestamp_slug,
)
from seestar_mcp.safety import require_confirm
from seestar_mcp.tools.movement import scope_goto_altaz_tool, scope_speed_move_tool, set_view_mode_tool
from seestar_mcp.tools.sky_extras import get_horizon_min_alt
from seestar_mcp.tools.tracking import _compute_plane_velocity_cmd, _fetch_adsb_aircraft, _project_latlon
from seestar_mcp.tools.video import load_focus_preset_tool, record_video_tool
from seestar_mcp.tools.vision_assist import best_plane_frame_selector_tool, plane_exposure_tuner_tool


async def plane_scan_incoming_tool(
    radius_km: float = 120.0,
    lookahead_minutes: float = 10.0,
    min_peak_alt_deg: float = 25.0,
    max_angular_speed_dps: float = 2.0,
    max_results: int = 5,
    provider: str = "auto",
) -> dict[str, Any]:
    """Scan wide-radius ADS-B for incoming aircraft predicted to pass overhead within lookahead_minutes.

    Computes Closest Point of Approach (CPA), checks horizon_mask.json clearance and 15° solar keep-out cone,
    and returns ranked intercept candidates ready for plane_wide_acquire / plane_tele_closeup.
    """
    obs = get_observer_config()
    if not obs.get("configured"):
        return {"ok": False, "error": "Observer location not configured. Call set_observer_location first."}

    try:
        raw, source = await _fetch_adsb_aircraft(obs["lat"], obs["lon"], radius_km, provider=provider)
    except Exception as exc:
        return {"ok": False, "error": f"ADS-B fetch failed: {exc}"}

    max_s = max(60.0, min(1800.0, float(lookahead_minutes) * 60.0))
    step_s = 15.0
    candidates: list[dict[str, Any]] = []

    for ac in raw:
        speed_mps = float(ac.get("speed_mps", 0.0))
        if speed_mps < 20.0:
            continue
        best_dist = 1e9
        best_t = 0.0
        best_alt = -90.0
        best_az = 0.0
        t = 0.0
        while t <= max_s:
            plat, plon = _project_latlon(ac["lat"], ac["lon"], ac["heading_deg"], speed_mps, t)
            az, alt, dist_km = haversine_bearing_alt_deg(
                obs["lat"], obs["lon"], obs["elevation_m"],
                plat, plon, ac["alt_m"],
            )
            if dist_km < best_dist:
                best_dist, best_t, best_alt, best_az = dist_km, t, alt, az
            t += step_s

        if best_alt < float(min_peak_alt_deg):
            continue

        # Estimate angular speed at CPA
        p1_lat, p1_lon = _project_latlon(ac["lat"], ac["lon"], ac["heading_deg"], speed_mps, best_t)
        p2_lat, p2_lon = _project_latlon(ac["lat"], ac["lon"], ac["heading_deg"], speed_mps, best_t + 1.0)
        az1, alt1, _ = haversine_bearing_alt_deg(obs["lat"], obs["lon"], obs["elevation_m"], p1_lat, p1_lon, ac["alt_m"])
        az2, alt2, _ = haversine_bearing_alt_deg(obs["lat"], obs["lon"], obs["elevation_m"], p2_lat, p2_lon, ac["alt_m"])
        daz = ((az2 - az1 + 180.0) % 360.0) - 180.0
        ang_dps = math.hypot(daz, alt2 - alt1)
        if ang_dps > float(max_angular_speed_dps):
            continue

        hz_min = get_horizon_min_alt(best_az)
        if hz_min is not None and best_alt < hz_min:
            continue
        if check_solar_safety(best_alt, best_az, solar_filter_confirmed=False):
            continue

        candidates.append(
            {
                "hex": ac["hex"],
                "callsign": (ac.get("callsign") or ac["hex"]).replace(" ", ""),
                "type": ac.get("type", ""),
                "alt_ft": ac.get("alt_ft", 0),
                "eta_cpa_s": round(best_t, 1),
                "cpa_distance_km": round(best_dist, 2),
                "cpa_alt_deg": round(best_alt, 1),
                "cpa_az_deg": round(best_az, 1),
                "cpa_ang_speed_dps": round(ang_dps, 2),
                "horizon_min_alt_deg": hz_min,
            }
        )

    candidates.sort(key=lambda c: (c["cpa_distance_km"], c["eta_cpa_s"]))
    return {
        "ok": True,
        "provider": source,
        "radius_km": float(radius_km),
        "lookahead_minutes": float(lookahead_minutes),
        "count": len(candidates),
        "incoming": candidates[: max(1, int(max_results))],
    }


async def plane_wide_acquire_tool(
    intercept_alt_deg: float,
    intercept_az_deg: float,
    label: str = "incoming_plane",
    timeout_s: float = 45.0,
    solar_filter_confirmed: bool = False,
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Stage 2: Slew to intercept point in WIDE (43.5°) mode, spot moving plane, and nudge it dead-center."""
    gated = require_confirm(
        "plane_wide_acquire",
        confirm,
        "plane_wide_acquire slews the telescope to the intercept point in wide mode; pass confirm=true.",
    )
    if gated:
        return gated

    blocked = check_solar_safety(float(intercept_alt_deg), float(intercept_az_deg), solar_filter_confirmed)
    if blocked:
        return blocked

    await set_view_mode_tool("wide", telescope_id=telescope_id)
    slew = await scope_goto_altaz_tool(
        alt_deg=float(intercept_alt_deg),
        az_deg=float(intercept_az_deg),
        target_name=label,
        solar_filter_confirmed=solar_filter_confirmed,
        telescope_id=telescope_id,
    )

    # Apply calibrated dual-camera offset if saved
    state = load_state()
    cal = state.get("dual_camera_offset") or {}
    dx_off_deg = float(cal.get("dx_deg", 0.0)) if cal.get("calibrated") else 0.0
    dy_off_deg = float(cal.get("dy_deg", 0.0)) if cal.get("calibrated") else 0.0

    deadline = time.monotonic() + max(5.0, min(180.0, float(timeout_s)))
    prev_gray: np.ndarray | None = None
    acquired = False
    offset_norm: list[float] | None = None
    nudge_result: dict[str, Any] | None = None

    while time.monotonic() < deadline:
        raw, err = await fetch_live_stream_jpeg(telescope_id=telescope_id, timeout=2.0)
        if not raw:
            if err and ("unreachable" in err.lower() or "connect" in err.lower()):
                return {"ok": False, "error": f"Wide acquire aborted: {err}", "slew": slew}
            await asyncio.sleep(0.15)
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
        _, mask = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            big = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(big) >= 18:
                x, y, bw, bh = cv2.boundingRect(big)
                cx_n = (x + bw / 2.0) / 320.0
                cy_n = (y + bh / 2.0) / 180.0
                # Apply calibrated wide->tele offset
                adj_dx = (cx_n - 0.5) + (dx_off_deg / 43.5)
                adj_dy = (cy_n - 0.5) + (dy_off_deg / 43.5)
                offset_norm = [round(adj_dx, 3), round(adj_dy, 3)]
                mag = math.hypot(adj_dx, adj_dy)
                if mag > 0.03:
                    ang = int(round(math.degrees(math.atan2(-adj_dy, adj_dx)))) % 360
                    spd = max(60, min(1200, int(round(mag * 1800.0))))
                    nudge_result = await scope_speed_move_tool(angle=ang, speed=spd, duration_s=0.35, telescope_id=telescope_id)
                acquired = True
                break
        await asyncio.sleep(0.08)

    return {
        "ok": True,
        "acquired": acquired,
        "label": label,
        "intercept_alt_deg": float(intercept_alt_deg),
        "intercept_az_deg": float(intercept_az_deg),
        "offset_norm": offset_norm,
        "dual_camera_offset_applied": bool(cal.get("calibrated")),
        "nudge": nudge_result,
        "next_step": "Call plane_tele_closeup(icao_hex=..., confirm=true) immediately for the lead-flip close-up.",
    }


async def plane_tele_closeup_tool(
    icao_hex: str,
    lead_flip_s: float = 2.0,
    record_s: float = 20.0,
    solar_filter_confirmed: bool = False,
    background: bool = True,
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Stage 3: Pre-load infinity_day + fast shutter, lead-flip to telephoto (3.0°), smoothly track, record & pick best frame."""
    gated = require_confirm(
        "plane_tele_closeup",
        confirm,
        "plane_tele_closeup switches to telephoto, slews ahead, tracks aircraft, and records video; pass confirm=true.",
    )
    if gated:
        return gated

    obs = get_observer_config()
    if not obs.get("configured"):
        return {"ok": False, "error": "Observer location not configured. Call set_observer_location first."}

    target_hex = icao_hex.strip().lower()
    dur = max(5.0, min(120.0, float(record_s)))

    async def _run() -> dict[str, Any]:
        save_root = ensure_media_dir("", subdir=f"plane_closeup_{target_hex}_{timestamp_slug()}")

        # 1. Pre-load daylight focus & tune fast shutter BEFORE flipping to tele (minimizes post-flip delay)
        focus_res = await load_focus_preset_tool("infinity_day", telescope_id=telescope_id)
        shutter_res = await plane_exposure_tuner_tool(cloud_pct=20.0)

        # 2. Fetch target telemetry and lead-flip ahead of the switch time
        raw0, _ = await _fetch_adsb_aircraft(obs["lat"], obs["lon"], 120.0)
        match0 = next((a for a in raw0 if a["hex"] == target_hex), None)
        if not match0:
            return {"ok": False, "error": f"Aircraft '{target_hex}' not currently in ADS-B range."}

        plat0, plon0 = _project_latlon(match0["lat"], match0["lon"], match0["heading_deg"], match0["speed_mps"], lead_flip_s)
        az0, alt0, _ = haversine_bearing_alt_deg(obs["lat"], obs["lon"], obs["elevation_m"], plat0, plon0, match0["alt_m"])
        blocked = check_solar_safety(alt0, az0, solar_filter_confirmed)
        if blocked:
            return blocked

        await scope_goto_altaz_tool(alt0, az0, f"leadflip_{target_hex}", solar_filter_confirmed, telescope_id)
        await set_view_mode_tool("scenery", telescope_id=telescope_id)

        # 3. Record full-res video concurrently while matching velocity via scope_speed_move
        clip_path = save_root / f"{target_hex}_closeup.mp4"
        rec_task = asyncio.create_task(record_video_tool(duration_s=dur, output_path=str(clip_path), telescope_id=telescope_id))

        deadline = time.monotonic() + dur
        prev_az, prev_alt, prev_t = az0, alt0, time.monotonic()
        velocity_steps = 0

        while time.monotonic() < deadline:
            await asyncio.sleep(1.2)
            try:
                raw, _ = await _fetch_adsb_aircraft(obs["lat"], obs["lon"], 120.0)
            except Exception:
                continue
            m = next((a for a in raw if a["hex"] == target_hex), None)
            if not m:
                break
            plat, plon = _project_latlon(m["lat"], m["lon"], m["heading_deg"], m["speed_mps"], lead_flip_s)
            az, alt, _ = haversine_bearing_alt_deg(obs["lat"], obs["lon"], obs["elevation_m"], plat, plon, m["alt_m"])
            if check_solar_safety(alt, az, solar_filter_confirmed):
                break
            now = time.monotonic()
            dt = max(0.3, now - prev_t)
            daz = ((az - prev_az + 180.0) % 360.0) - 180.0
            spd, ang = _compute_plane_velocity_cmd(daz / dt, (alt - prev_alt) / dt)
            if spd > 0:
                await scope_speed_move_tool(angle=int(round(ang)) % 360, speed=spd, duration_s=1.0, telescope_id=telescope_id)
            prev_az, prev_alt, prev_t = az, alt, now
            velocity_steps += 1

        vid = await rec_task
        best_frame = None
        if vid.get("ok") and clip_path.exists():
            best_frame = await best_plane_frame_selector_tool(str(clip_path), output_dir=str(save_root / "best_frames"))

        meta = {
            "location_label": load_state().get("location_label", "default"),
            "category": "planes",
            "subcategory": "tele_closeup",
            "target": (match0.get("callsign") or target_hex).replace(" ", ""),
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "status": "ready",
        }
        (save_root / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {
            "ok": True,
            "icao_hex": target_hex,
            "focus": focus_res,
            "shutter_tune": shutter_res,
            "velocity_steps": velocity_steps,
            "video": vid,
            "best_frames": best_frame,
            "output_dir": str(save_root),
        }

    if background:
        return start_background_job("plane_tele_closeup", _run, total_steps=max(1, int(dur / 1.2)), eta_hint_s=dur)
    return await _run()


def register(mcp: Any) -> None:
    mcp.tool(name="plane_scan_incoming")(plane_scan_incoming_tool)
    mcp.tool(name="plane_wide_acquire")(plane_wide_acquire_tool)
    mcp.tool(name="plane_tele_closeup")(plane_tele_closeup_tool)
