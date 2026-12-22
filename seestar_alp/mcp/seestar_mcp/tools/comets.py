"""Comet, asteroid, variable-star, and exoplanet transit helper tools."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from typing import Any

import ephem
import httpx

from seestar_mcp._ext_common import (
    DISK_CACHE_MAX_AGE_S,
    disk_cache_get,
    disk_cache_set,
    get_observer_config,
    load_state,
    make_ephem_observer,
)
from seestar_mcp.safety import require_confirm
from seestar_mcp.tools.imaging import set_exposure_tool, set_gain_tool, start_stack_tool
from seestar_mcp.tools.library import resolve_unsorted_bundle
from seestar_mcp.tools.pointing import goto_target_tool

MPC_COMETS_URL = "https://www.minorplanetcenter.net/iau/Ephemerides/Comets/Soft03Cmt.txt"


async def _fetch_comet_lines() -> tuple[list[str], str]:
    cache_key = "mpc_comets_soft03"
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(MPC_COMETS_URL)
            resp.raise_for_status()
            lines = [ln for ln in resp.text.splitlines() if ln.strip() and not ln.startswith("#")]
        disk_cache_set(cache_key, lines)
        return lines, "mpc_live"
    except Exception:
        cached, _ = disk_cache_get(cache_key, max_age_s=DISK_CACHE_MAX_AGE_S)
        if cached is not None:
            return cached, "disk_cache_offline"
        return [], "unavailable"


async def find_visible_comets_tool(
    max_mag: float = 12.0,
    min_alt_deg: float = 20.0,
    max_results: int = 10,
) -> dict[str, Any]:
    """Fetch fresh comet elements from MPC (24h cached offline) and list visible comets with drift rate."""
    obs_cfg = get_observer_config()
    if not obs_cfg.get("configured"):
        return {
            "ok": False,
            "error": "Observer location not configured. Call set_observer_location(lat, lon, elevation_m) first.",
        }
    lines, source = await _fetch_comet_lines()
    if not lines:
        return {"ok": False, "error": "Could not load MPC comet catalog (live or 24h cache)."}

    now = datetime.now(timezone.utc)
    obs = make_ephem_observer(now, obs_cfg)
    obs_later = make_ephem_observer(now + timedelta(minutes=10), obs_cfg)
    moon = ephem.Moon()
    moon.compute(obs)

    found: list[dict[str, Any]] = []
    for ln in lines[:200]:
        try:
            comet = ephem.readdb(ln)
            comet.compute(obs)
            alt_deg = math.degrees(float(comet.alt))
            mag = float(comet.mag)
            if alt_deg < min_alt_deg or mag > max_mag:
                continue
            ra1, dec1 = float(comet.ra), float(comet.dec)
            moon_sep = math.degrees(float(ephem.separation(comet, moon)))
            comet.compute(obs_later)
            drift_arcmin_per_10m = math.degrees(float(ephem.separation((ra1, dec1), (comet.ra, comet.dec)))) * 60.0
            found.append(
                {
                    "name": comet.name,
                    "mag": round(mag, 1),
                    "alt_deg": round(alt_deg, 1),
                    "az_deg": round(math.degrees(float(comet.az)), 1),
                    "ra_hours": round(math.degrees(ra1) / 15.0, 4),
                    "dec_deg": round(math.degrees(dec1), 4),
                    "moon_sep_deg": round(moon_sep, 1),
                    "drift_arcsec_per_min": round((drift_arcmin_per_10m * 60.0) / 10.0, 2),
                }
            )
        except Exception:
            continue

    found.sort(key=lambda c: c["mag"])
    return {"ok": True, "source": source, "count": len(found), "comets": found[: max(1, int(max_results))]}


async def track_comet_session_tool(
    name: str,
    duration_min: int = 20,
    exp_ms: int = 10000,
    gain: int = 80,
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Point at a visible comet with shorter sub-exposures to keep the nucleus sharp and save into unsorted/."""
    gated = require_confirm(
        "track_comet_session",
        confirm,
        "track_comet_session slews the telescope and starts stacking; pass confirm=true.",
    )
    if gated:
        return gated

    res = await find_visible_comets_tool(max_mag=16.0, min_alt_deg=10.0, max_results=50)
    if not res.get("ok"):
        return res
    match = next((c for c in res["comets"] if name.lower() in c["name"].lower()), None)
    if not match:
        return {"ok": False, "error": f"Comet '{name}' not found among visible comets."}

    bundle = resolve_unsorted_bundle(f"comet_{match['name']}")
    (bundle / "raw").mkdir(exist_ok=True)
    goto_res = await goto_target_tool(match["name"], str(match["ra_hours"]), str(match["dec_deg"]), telescope_id=telescope_id)
    await set_exposure_tool(int(exp_ms), 1000, telescope_id=telescope_id)
    await set_gain_tool(int(gain), telescope_id=telescope_id)
    stack_res = await start_stack_tool(int(gain), telescope_id=telescope_id)

    meta = {
        "location_label": load_state().get("location_label", "default"),
        "category": "space",
        "subcategory": "comets",
        "target": match["name"],
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "exposure": f"{exp_ms}ms",
        "gain": gain,
        "duration_min": duration_min,
        "drift_arcsec_per_min": match["drift_arcsec_per_min"],
    }
    (bundle / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"ok": True, "bundle_dir": str(bundle), "comet": match, "goto": goto_res, "stack": stack_res}


async def plan_exoplanet_or_variable_tool(
    target: str,
    start_utc: str = "",
    duration_min: int = 120,
    exp_ms: int = 10000,
    gain: int = 60,
) -> dict[str, Any]:
    """Generate a fixed-exposure, fixed-gain photometry plan for variable stars or exoplanet transits."""
    start_dt = (
        datetime.fromisoformat(start_utc.replace("Z", "+00:00"))
        if start_utc
        else datetime.now(timezone.utc)
    )
    end_dt = start_dt + timedelta(minutes=max(15, int(duration_min)))
    est_frames = int(round((duration_min * 60.0) / max(1.0, exp_ms / 1000.0)))
    return {
        "ok": True,
        "target": target,
        "mode": "photometry_time_series",
        "start_utc": start_dt.isoformat(),
        "end_utc": end_dt.isoformat(),
        "duration_min": duration_min,
        "exp_ms": exp_ms,
        "gain": gain,
        "filter_slot": 1,
        "est_frames": est_frames,
        "note": "Keep gain, exposure, and IR-cut filter locked for consistent differential photometry.",
    }


def register(mcp: Any) -> None:
    mcp.tool(name="find_visible_comets")(find_visible_comets_tool)
    mcp.tool(name="track_comet_session")(track_comet_session_tool)
    mcp.tool(name="plan_exoplanet_or_variable")(plan_exoplanet_or_variable_tool)
