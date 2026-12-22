"""Extended movement, camera-mode, speaker, album, job-status, and observer-config tools (Phase 1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from seestar_mcp._ext_common import (
    DEFAULT_MIN_ALT_DEG,
    alpaca_method,
    alpaca_put_action,
    altaz_to_radec_hours_deg,
    cancel_job,
    check_solar_safety,
    ensure_media_dir,
    get_job_progress,
    get_job_status,
    list_jobs,
    load_state,
    save_state,
)

VALID_VIEW_MODES: frozenset[str] = frozenset(
    {"star", "stargazing", "scenery", "solar", "lunar", "planetary", "wide", "none"}
)


async def set_observer_location_tool(
    lat: float,
    lon: float,
    elevation_m: float = 0.0,
    timezone_name: str = "UTC",
    solar_keepout_deg: float = 15.0,
    seestar_ip: str = "",
) -> dict[str, Any]:
    """Save observer location (lat/lon/elev) and optional Seestar IP for Alt/Az math, tracking, weather, and downloads."""
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return {"ok": False, "error": "lat must be in [-90, 90] and lon in [-180, 180]"}
    state = load_state()
    state["observer"] = {
        "lat": float(lat),
        "lon": float(lon),
        "elevation_m": float(elevation_m),
        "timezone": timezone_name,
        "configured": True,
    }
    state["solar_keepout_deg"] = max(5.0, float(solar_keepout_deg))
    if seestar_ip:
        state["seestar_ip"] = seestar_ip.strip()
    save_state(state)
    return {
        "ok": True,
        "observer": state["observer"],
        "solar_keepout_deg": state["solar_keepout_deg"],
        "seestar_ip": state.get("seestar_ip", ""),
    }


async def scope_speed_move_tool(
    angle: int,
    speed: int = 720,
    duration_s: float = 1.0,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Smooth variable-speed directional move/jog (angle 0-360°, native firmware speed 1-1440, duration seconds)."""
    if not (0 <= angle <= 360):
        return {"ok": False, "error": "angle must be between 0 and 360 degrees"}
    if not (1 <= speed <= 1440):
        return {"ok": False, "error": "speed must be between 1 and 1440 (Seestar native firmware units)"}
    dur = max(0.1, min(30.0, float(duration_s)))
    return await alpaca_method(
        "scope_speed_move",
        {
            "speed": int(speed),
            "angle": int(angle),
            "dur_sec": dur,
        },
        telescope_id=telescope_id,
    )


async def scope_goto_altaz_tool(
    alt_deg: float,
    az_deg: float,
    target_name: str = "altaz_target",
    solar_filter_confirmed: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Slew to a local compass Azimuth/Altitude (deg). Uses Alpaca goto_target and enforces horizon + solar safety."""
    state = load_state()
    if not state["observer"].get("configured"):
        return {
            "ok": False,
            "error": "Observer location not configured. Call set_observer_location(lat, lon, elevation_m) first.",
        }
    min_alt = float(state.get("min_alt_deg", DEFAULT_MIN_ALT_DEG))
    if alt_deg < min_alt or alt_deg > 90.0:
        return {
            "ok": False,
            "error": f"Altitude {alt_deg:.1f}° out of safe bounds [{min_alt:.1f}°, 90.0°].",
        }
    blocked = check_solar_safety(alt_deg, az_deg, solar_filter_confirmed=solar_filter_confirmed)
    if blocked:
        return blocked

    ra_hours, dec_deg = altaz_to_radec_hours_deg(alt_deg, az_deg)
    # Match device/telescope.py:244 -> action "goto_target" with is_j2000, ra, dec, target_name
    res = await alpaca_put_action(
        "goto_target",
        {
            "is_j2000": False,
            "ra": ra_hours,
            "dec": dec_deg,
            "target_name": target_name,
        },
        telescope_id=telescope_id,
    )
    res["computed_ra_hours"] = round(ra_hours, 5)
    res["computed_dec_deg"] = round(dec_deg, 5)
    res["target_alt_deg"] = round(alt_deg, 2)
    res["target_az_deg"] = round(az_deg, 2)
    return res


async def scope_sync_tool(
    ra_hours: float,
    dec_deg: float,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Sync the telescope's mount coordinates to the given RA (hours) and Dec (degrees)."""
    # Match device/seestar_device.py:1723 -> params dict {"ra": ..., "dec": ...}
    return await alpaca_method(
        "scope_sync",
        {"ra": float(ra_hours), "dec": float(dec_deg)},
        telescope_id=telescope_id,
    )


async def set_view_mode_tool(
    mode: str,
    target_type: str = "",
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Switch Seestar viewing mode: stargazing | scenery | solar | lunar | planetary | wide."""
    norm = mode.strip().lower()
    if norm not in VALID_VIEW_MODES:
        return {
            "ok": False,
            "error": f"Unsupported mode '{mode}'. Choose one of: {sorted(VALID_VIEW_MODES)}",
        }
    if norm == "stargazing":
        norm = "star"
    params: dict[str, Any] = {"mode": norm}
    if target_type:
        params["target_type"] = target_type
    return await alpaca_method("iscope_start_view", params, telescope_id=telescope_id)


async def set_control_value_tool(
    name: str,
    value: Any,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Set a Seestar camera/device control value (e.g., exposure, gain, wb_r, wb_b)."""
    return await alpaca_method(
        "set_control_value",
        [name, value],
        telescope_id=telescope_id,
    )


async def play_sound_tool(
    sound_id: int = 80,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Play a built-in chime/audio cue on the Seestar speaker (e.g. 80 = alert beep)."""
    return await alpaca_put_action("play_sound", {"id": int(sound_id)}, telescope_id=telescope_id)


async def list_albums_tool(telescope_id: int = 1) -> dict[str, Any]:
    """Browse saved photo/video albums stored on the Seestar."""
    return await alpaca_method("get_albums", {}, telescope_id=telescope_id)


async def download_media_tool(
    remote_path: str,
    dest_dir: str = "",
    seestar_ip: str = "",
) -> dict[str, Any]:
    """Download a photo/video file directly from the Seestar's SMB/HTTP share (requires seestar_ip)."""
    state = load_state()
    host = (seestar_ip or state.get("seestar_ip") or "").strip()
    if not host:
        return {
            "ok": False,
            "error": (
                "seestar_alp does not expose an Alpaca /download endpoint. Pass seestar_ip "
                "(or save it via set_observer_location(..., seestar_ip='192.168.x.x')) to fetch "
                "directly from the telescope."
            ),
        }
    out_dir = ensure_media_dir(dest_dir, subdir="downloads")
    rel = remote_path.lstrip("/")
    filename = Path(rel).name or "download.bin"
    dest_file = out_dir / filename
    url = f"http://{host}/{rel}"
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            dest_file.write_bytes(resp.content)
        return {"ok": True, "saved_to": str(dest_file), "bytes": len(resp.content), "source_url": url}
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Direct HTTP download failed ({exc}). On Windows you can also copy from \\\\{host}\\EMMC Images\\.",
            "source_url": url,
        }


async def get_job_status_tool(job_id: str) -> dict[str, Any]:
    """Check the status and result of a background job started with background=true."""
    return get_job_status(job_id)


async def list_jobs_tool() -> dict[str, Any]:
    """List all background jobs started in this MCP session."""
    return list_jobs()


async def cancel_job_tool(job_id: str) -> dict[str, Any]:
    """Cleanly cancel a running background job by job_id."""
    return cancel_job(job_id)


async def get_job_progress_tool(job_id: str = "") -> dict[str, Any]:
    """Check exactly what's done, what's remaining, elapsed time, and predicted ETA for one or all jobs."""
    return get_job_progress(job_id)


def register(mcp: Any) -> None:
    mcp.tool(name="set_observer_location")(set_observer_location_tool)
    mcp.tool(name="scope_speed_move")(scope_speed_move_tool)
    mcp.tool(name="scope_goto_altaz")(scope_goto_altaz_tool)
    mcp.tool(name="scope_sync")(scope_sync_tool)
    mcp.tool(name="set_view_mode")(set_view_mode_tool)
    mcp.tool(name="set_control_value")(set_control_value_tool)
    mcp.tool(name="play_sound")(play_sound_tool)
    mcp.tool(name="list_albums")(list_albums_tool)
    mcp.tool(name="download_media")(download_media_tool)
    mcp.tool(name="get_job_status")(get_job_status_tool)
    mcp.tool(name="list_jobs")(list_jobs_tool)
    mcp.tool(name="cancel_job")(cancel_job_tool)
    mcp.tool(name="get_job_progress")(get_job_progress_tool)
