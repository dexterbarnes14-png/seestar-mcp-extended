"""Plane spotting (ADS-B) and satellite/ISS tracking (TLE) tools (Phases 3 & 4)."""

from __future__ import annotations

import asyncio
import math
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import ephem
import httpx

from seestar_mcp._ext_common import (
    angular_separation_deg,
    cache_get,
    cache_set,
    check_solar_safety,
    ensure_media_dir,
    get_observer_config,
    haversine_bearing_alt_deg,
    make_ephem_observer,
    start_background_job,
    sun_altaz_deg,
    timestamp_slug,
)
from seestar_mcp.safety import require_confirm
from seestar_mcp.tools.movement import scope_goto_altaz_tool, set_view_mode_tool
from seestar_mcp.tools.video import capture_snapshot_tool, record_video_tool

CELESTRAK_STATIONS_URL = "https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=tle"
CELESTRAK_BRIGHT_URL = "https://celestrak.org/NORAD/elements/gp.php?GROUP=visual&FORMAT=tle"
FT_TO_M = 0.3048
KT_TO_MPS = 0.514444


def _project_latlon(lat: float, lon: float, heading_deg: float, speed_mps: float, dt_s: float) -> tuple[float, float]:
    """Simple great-circle dead reckoning for lead-pursuit aircraft prediction."""
    if speed_mps <= 0 or dt_s <= 0:
        return lat, lon
    dist_m = speed_mps * dt_s
    r = 6_371_000.0
    ang = dist_m / r
    brng = math.radians(heading_deg)
    lat1, lon1 = math.radians(lat), math.radians(lon)
    lat2 = math.asin(math.sin(lat1) * math.cos(ang) + math.cos(lat1) * math.sin(ang) * math.cos(brng))
    lon2 = lon1 + math.atan2(
        math.sin(brng) * math.sin(ang) * math.cos(lat1),
        math.cos(ang) - math.sin(lat1) * math.sin(lat2),
    )
    return math.degrees(lat2), math.degrees(lon2)


async def _fetch_adsb_aircraft(lat: float, lon: float, radius_km: float, provider: str = "auto") -> tuple[list[dict[str, Any]], str]:
    """Fetch live aircraft around (lat, lon) from adsb.fi (primary) or OpenSky (fallback, cached 5s)."""
    radius_nm = max(5, min(250, int(round(radius_km / 1.852))))
    cache_key = f"adsb:{lat:.2f}:{lon:.2f}:{radius_nm}:{provider}"
    cached = cache_get(cache_key)
    if cached is not None:
        return cached

    async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
        adsb_skip_key = f"adsb_skip:{lat:.1f}:{lon:.1f}"
        if provider in {"auto", "adsb.fi"} and not cache_get(adsb_skip_key):
            try:
                url = f"https://api.adsb.fi/v2/lat/{lat:.4f}/lon/{lon:.4f}/dist/{radius_nm}"
                resp = await client.get(url)
                if resp.status_code == 404:
                    cache_set(adsb_skip_key, True, ttl_s=60.0)
                    raise httpx.HTTPStatusError("404", request=resp.request, response=resp)
                resp.raise_for_status()
                raw = resp.json().get("ac", [])
                out: list[dict[str, Any]] = []
                for ac in raw:
                    if "lat" not in ac or "lon" not in ac:
                        continue
                    alt_baro = ac.get("alt_baro")
                    if alt_baro == "ground" or alt_baro is None:
                        continue
                    out.append(
                        {
                            "hex": str(ac.get("hex", "")).lower(),
                            "callsign": str(ac.get("flight", "")).strip() or str(ac.get("r", "")).strip(),
                            "type": str(ac.get("t", "")).strip(),
                            "lat": float(ac["lat"]),
                            "lon": float(ac["lon"]),
                            "alt_m": float(alt_baro) * FT_TO_M,
                            "alt_ft": int(round(float(alt_baro))),
                            "speed_mps": float(ac.get("gs", 0.0) or 0.0) * KT_TO_MPS,
                            "heading_deg": float(ac.get("track", 0.0) or 0.0),
                        }
                    )
                res = (out, "adsb.fi")
                cache_set(cache_key, res, ttl_s=1.5)
                return res
            except Exception:
                if provider == "adsb.fi":
                    raise

        # Fallback: OpenSky Network (cached 5s to avoid strict unauth rate limits)
        os_key = f"opensky:{lat:.2f}:{lon:.2f}:{radius_nm}"
        os_cached = cache_get(os_key)
        if os_cached is not None:
            return os_cached
        deg_pad = radius_km / 111.0
        url = "https://opensky-network.org/api/states/all"
        params = {
            "lamin": lat - deg_pad,
            "lamax": lat + deg_pad,
            "lomin": lon - deg_pad / max(0.2, math.cos(math.radians(lat))),
            "lomax": lon + deg_pad / max(0.2, math.cos(math.radians(lat))),
        }
        resp = await client.get(url, params=params)
        resp.raise_for_status()
        states = resp.json().get("states") or []
        out = []
        for s in states:
            if s[5] is None or s[6] is None or s[8]:
                continue
            alt_m = float(s[7] or s[13] or 0.0)
            out.append(
                {
                    "hex": str(s[0] or "").lower(),
                    "callsign": str(s[1] or "").strip(),
                    "type": "",
                    "lat": float(s[6]),
                    "lon": float(s[5]),
                    "alt_m": alt_m,
                    "alt_ft": int(round(alt_m / FT_TO_M)),
                    "speed_mps": float(s[9] or 0.0),
                    "heading_deg": float(s[10] or 0.0),
                }
            )
        res = (out, "opensky")
        cache_set(os_key, res, ttl_s=5.0)
        return res


async def find_nearby_aircraft_tool(
    radius_km: float = 50.0,
    min_alt_deg: float = 15.0,
    max_results: int = 15,
    provider: str = "auto",
) -> dict[str, Any]:
    """Find nearby aircraft via ADS-B, compute Az/Alt, angular speed (°/s), solar safety, and trackability."""
    obs = get_observer_config()
    if not obs.get("configured"):
        return {
            "ok": False,
            "error": "Observer location not configured. Call set_observer_location(lat, lon, elevation_m) first.",
        }
    try:
        raw, source = await _fetch_adsb_aircraft(obs["lat"], obs["lon"], radius_km, provider=provider)
    except Exception as exc:
        return {"ok": False, "error": f"ADS-B fetch failed: {exc}"}

    sun_alt, sun_az = sun_altaz_deg()
    ranked: list[dict[str, Any]] = []
    for ac in raw:
        az, alt, slant_km = haversine_bearing_alt_deg(
            obs["lat"], obs["lon"], obs["elevation_m"],
            ac["lat"], ac["lon"], ac["alt_m"],
        )
        if alt < min_alt_deg or slant_km > radius_km * 1.5:
            continue
        # Predict 1s ahead to estimate angular crossing speed (°/s)
        plat, plon = _project_latlon(ac["lat"], ac["lon"], ac["heading_deg"], ac["speed_mps"], 1.0)
        az2, alt2, _ = haversine_bearing_alt_deg(
            obs["lat"], obs["lon"], obs["elevation_m"],
            plat, plon, ac["alt_m"],
        )
        ang_speed_dps = angular_separation_deg(alt, az, alt2, az2)
        solar_sep = angular_separation_deg(alt, az, sun_alt, sun_az) if sun_alt > -2.0 else 180.0
        trackable = ang_speed_dps <= 3.0 and solar_sep >= 15.0
        ranked.append(
            {
                "hex": ac["hex"],
                "callsign": ac["callsign"] or ac["hex"],
                "type": ac["type"],
                "alt_ft": ac["alt_ft"],
                "distance_km": round(slant_km, 2),
                "az_deg": round(az, 1),
                "alt_deg": round(alt, 1),
                "angular_speed_dps": round(ang_speed_dps, 2),
                "solar_separation_deg": round(solar_sep, 1),
                "trackable": trackable,
            }
        )

    ranked.sort(key=lambda r: (not r["trackable"], r["distance_km"]))
    return {
        "ok": True,
        "provider": source,
        "count": len(ranked),
        "aircraft": ranked[: max(1, int(max_results))],
    }


async def track_aircraft_tool(
    icao_hex: str,
    record_s: float = 20.0,
    lead_s: float = 1.5,
    solar_filter_confirmed: bool = False,
    background: bool = False,
    confirm: bool = False,
    out_dir: str = "",
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Closed-loop plane spotter: polls ADS-B, predicts lead position, checks solar safety, slews, and records CONCURRENTLY."""
    gated = require_confirm(
        "track_aircraft",
        confirm,
        "track_aircraft actively slews the mount to track an aircraft; pass confirm=true to start.",
    )
    if gated:
        return gated
    if background:
        return start_background_job(
            f"track_aircraft_{icao_hex}",
            lambda: track_aircraft_tool(
                icao_hex=icao_hex,
                record_s=record_s,
                lead_s=lead_s,
                solar_filter_confirmed=solar_filter_confirmed,
                background=False,
                confirm=True,
                out_dir=out_dir,
                telescope_id=telescope_id,
            ),
        )

    obs = get_observer_config()
    if not obs.get("configured"):
        return {
            "ok": False,
            "error": "Observer location not configured. Call set_observer_location(lat, lon, elevation_m) first.",
        }

    target_hex = icao_hex.strip().lower()
    dur = max(5.0, min(180.0, float(record_s)))
    save_root = ensure_media_dir(out_dir, subdir=f"plane_{target_hex}_{timestamp_slug()}")
    await set_view_mode_tool("scenery", telescope_id=telescope_id)

    # Record live video CONCURRENTLY while tracking loop slews the mount
    clip_path = save_root / f"{target_hex}_track.mp4"
    record_task = asyncio.create_task(
        record_video_tool(duration_s=dur, output_path=str(clip_path), telescope_id=telescope_id)
    )

    deadline = time.monotonic() + dur
    updates: list[dict[str, Any]] = []
    label = target_hex

    while time.monotonic() < deadline:
        try:
            raw, _ = await _fetch_adsb_aircraft(obs["lat"], obs["lon"], 80.0)
        except Exception as exc:
            updates.append({"ok": False, "error": str(exc)})
            await asyncio.sleep(1.5)
            continue

        match = next((a for a in raw if a["hex"] == target_hex), None)
        if not match:
            updates.append({"ok": False, "error": "Aircraft left ADS-B range"})
            break

        label = f"{match['callsign'] or target_hex}_{match['type']}_{match['alt_ft']}ft".replace(" ", "")
        plat, plon = _project_latlon(match["lat"], match["lon"], match["heading_deg"], match["speed_mps"], lead_s)
        az, alt, slant_km = haversine_bearing_alt_deg(
            obs["lat"], obs["lon"], obs["elevation_m"],
            plat, plon, match["alt_m"],
        )
        blocked = check_solar_safety(alt, az, solar_filter_confirmed=solar_filter_confirmed)
        if blocked:
            updates.append(blocked)
            break

        slew = await scope_goto_altaz_tool(
            alt_deg=alt,
            az_deg=az,
            target_name=label,
            solar_filter_confirmed=solar_filter_confirmed,
            telescope_id=telescope_id,
        )
        snap = await capture_snapshot_tool(
            save_path=str(save_root / f"{label}_{timestamp_slug()}.jpg"),
            telescope_id=telescope_id,
        )
        updates.append(
            {
                "ok": slew.get("ok", False),
                "az_deg": round(az, 1),
                "alt_deg": round(alt, 1),
                "distance_km": round(slant_km, 2),
                "snapshot": snap.get("saved_to"),
            }
        )
        await asyncio.sleep(1.5)

    vid = await record_task
    return {
        "ok": True,
        "icao_hex": target_hex,
        "label": label,
        "output_dir": str(save_root),
        "tracking_steps": len(updates),
        "video": vid,
        "updates": updates,
    }


async def auto_plane_spotter_tool(
    max_planes: int = 3,
    radius_km: float = 40.0,
    min_alt_deg: float = 20.0,
    max_ang_speed_dps: float = 2.5,
    out_dir: str = "",
    solar_filter_confirmed: bool = False,
    background: bool = False,
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Automatically find and intercept the best trackable overhead aircraft."""
    gated = require_confirm(
        "auto_plane_spotter",
        confirm,
        "auto_plane_spotter runs an autonomous plane-tracking loop; pass confirm=true to start.",
    )
    if gated:
        return gated
    if background:
        return start_background_job(
            "auto_plane_spotter",
            lambda: auto_plane_spotter_tool(
                max_planes=max_planes,
                radius_km=radius_km,
                min_alt_deg=min_alt_deg,
                max_ang_speed_dps=max_ang_speed_dps,
                out_dir=out_dir,
                solar_filter_confirmed=solar_filter_confirmed,
                background=False,
                confirm=True,
                telescope_id=telescope_id,
            ),
        )

    nearby = await find_nearby_aircraft_tool(radius_km=radius_km, min_alt_deg=min_alt_deg, max_results=20)
    if not nearby.get("ok"):
        return nearby

    candidates = [
        a for a in nearby["aircraft"]
        if a["trackable"] and a["angular_speed_dps"] <= max_ang_speed_dps
    ][: max(1, int(max_planes))]

    results: list[dict[str, Any]] = []
    for ac in candidates:
        res = await track_aircraft_tool(
            icao_hex=ac["hex"],
            record_s=15.0,
            solar_filter_confirmed=solar_filter_confirmed,
            confirm=True,
            out_dir=out_dir,
            telescope_id=telescope_id,
        )
        results.append({"target": ac, "result": res})

    return {
        "ok": True,
        "candidates_found": len(candidates),
        "captured": results,
    }


async def _fetch_tles(url: str) -> list[tuple[str, str, str]]:
    cache_key = f"tle:{url}"
    cached = cache_get(cache_key)
    if cached is not None:
        return cached
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
    tles: list[tuple[str, str, str]] = []
    for i in range(0, len(lines) - 2, 3):
        if lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
            tles.append((lines[i], lines[i + 1], lines[i + 2]))
    cache_set(cache_key, tles, ttl_s=1800.0)
    return tles


async def find_satellite_passes_tool(
    name: str = "ISS",
    hours: float = 24.0,
    min_alt_deg: float = 25.0,
) -> dict[str, Any]:
    """Fetch fresh CelesTrak TLEs and compute upcoming visible satellite/ISS passes."""
    obs_cfg = get_observer_config()
    if not obs_cfg.get("configured"):
        return {
            "ok": False,
            "error": "Observer location not configured. Call set_observer_location(lat, lon, elevation_m) first.",
        }
    try:
        tles = await _fetch_tles(CELESTRAK_STATIONS_URL)
        query = name.strip().upper()
        matched = [t for t in tles if query in t[0].upper()]
        if not matched:
            tles = await _fetch_tles(CELESTRAK_BRIGHT_URL)
            matched = [t for t in tles if query in t[0].upper()]
        if not matched:
            return {"ok": False, "error": f"No satellite matching '{name}' found in CelesTrak."}
    except Exception as exc:
        return {"ok": False, "error": f"TLE fetch failed: {exc}"}

    sat_name, l1, l2 = matched[0]
    norad_id = l1.split()[1] if len(l1.split()) > 1 else ""
    sat = ephem.readtle(sat_name, l1, l2)
    obs = make_ephem_observer(datetime.now(timezone.utc), obs_cfg)
    end_dt = datetime.now(timezone.utc) + timedelta(hours=max(1.0, min(72.0, float(hours))))

    passes: list[dict[str, Any]] = []
    for _ in range(12):
        try:
            tr, azr, tt, altt, ts, azs = obs.next_pass(sat)
        except Exception:
            break
        rise_dt = tr.datetime().replace(tzinfo=timezone.utc)
        if rise_dt > end_dt:
            break
        max_alt_deg = math.degrees(float(altt))
        if max_alt_deg >= min_alt_deg:
            passes.append(
                {
                    "name": sat_name,
                    "norad_id": norad_id,
                    "rise_utc": rise_dt.isoformat(),
                    "rise_az_deg": round(math.degrees(float(azr)), 1),
                    "peak_utc": tt.datetime().replace(tzinfo=timezone.utc).isoformat(),
                    "peak_alt_deg": round(max_alt_deg, 1),
                    "set_utc": ts.datetime().replace(tzinfo=timezone.utc).isoformat(),
                    "set_az_deg": round(math.degrees(float(azs)), 1),
                }
            )
        obs.date = ts + ephem.minute * 5

    return {"ok": True, "satellite": sat_name, "norad_id": norad_id, "passes": passes}


async def track_satellite_tool(
    norad_id: str,
    record_s: float = 45.0,
    lead_s: float = 1.0,
    solar_filter_confirmed: bool = False,
    background: bool = False,
    confirm: bool = False,
    out_dir: str = "",
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Track a satellite/ISS by NORAD ID using fresh TLEs, lead prediction, and solar safety."""
    gated = require_confirm(
        "track_satellite",
        confirm,
        "track_satellite actively slews the mount along a satellite pass; pass confirm=true to start.",
    )
    if gated:
        return gated
    if background:
        return start_background_job(
            f"track_sat_{norad_id}",
            lambda: track_satellite_tool(
                norad_id=norad_id,
                record_s=record_s,
                lead_s=lead_s,
                solar_filter_confirmed=solar_filter_confirmed,
                background=False,
                confirm=True,
                out_dir=out_dir,
                telescope_id=telescope_id,
            ),
        )

    obs_cfg = get_observer_config()
    if not obs_cfg.get("configured"):
        return {
            "ok": False,
            "error": "Observer location not configured. Call set_observer_location(lat, lon, elevation_m) first.",
        }

    try:
        tles = await _fetch_tles(f"https://celestrak.org/NORAD/elements/gp.php?CATNR={norad_id}&FORMAT=tle")
        if not tles:
            return {"ok": False, "error": f"No TLE found for NORAD ID {norad_id}"}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    sat_name, l1, l2 = tles[0]
    sat = ephem.readtle(sat_name, l1, l2)
    save_root = ensure_media_dir(out_dir, subdir=f"sat_{norad_id}_{timestamp_slug()}")
    await set_view_mode_tool("scenery", telescope_id=telescope_id)

    steps: list[dict[str, Any]] = []
    deadline = time.monotonic() + max(5.0, min(300.0, float(record_s)))
    while time.monotonic() < deadline:
        when = datetime.now(timezone.utc) + timedelta(seconds=float(lead_s))
        obs = make_ephem_observer(when, obs_cfg)
        sat.compute(obs)
        alt_deg = math.degrees(float(sat.alt))
        az_deg = math.degrees(float(sat.az))
        if alt_deg < 5.0:
            steps.append({"ok": False, "error": f"{sat_name} below 5° ({alt_deg:.1f}°)"})
            break
        blocked = check_solar_safety(alt_deg, az_deg, solar_filter_confirmed=solar_filter_confirmed)
        if blocked:
            steps.append(blocked)
            break
        slew = await scope_goto_altaz_tool(
            alt_deg=alt_deg,
            az_deg=az_deg,
            solar_filter_confirmed=solar_filter_confirmed,
            telescope_id=telescope_id,
        )
        steps.append({"ok": slew.get("ok", False), "alt_deg": round(alt_deg, 1), "az_deg": round(az_deg, 1)})
        await asyncio.sleep(1.5)

    return {
        "ok": True,
        "satellite": sat_name,
        "norad_id": norad_id,
        "output_dir": str(save_root),
        "steps": len(steps),
        "log": steps,
    }


def _compute_plane_velocity_cmd(
    daz_dps: float,
    dalt_dps: float,
) -> tuple[int, float]:
    """Convert angular velocity (dAz/dt, dAlt/dt in deg/s) to native Seestar (speed 0..1440, angle_deg)."""
    mag_dps = math.hypot(float(daz_dps), float(dalt_dps))
    if mag_dps < 0.02:
        return 0, 0.0
    # Seestar native speed ~1440 ≈ ~6 deg/s max practical slew rate
    speed = int(round(min(1440.0, max(30.0, (mag_dps / 6.0) * 1440.0))))
    angle_deg = math.degrees(math.atan2(float(dalt_dps), float(daz_dps))) % 360.0
    return speed, round(angle_deg, 1)


async def auto_plane_watch_tool(
    radius_km: float = 50.0,
    min_alt_deg: float = 25.0,
    max_ang_speed_dps: float = 1.5,
    lead_s: float = 4.0,
    record_s: float = 25.0,
    solar_filter_confirmed: bool = False,
    background: bool = True,
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Hands-off autonomous plane tracker: picks best high airliner, intercepts ahead, smoothly tracks via scope_speed_move, records MP4."""
    gated = require_confirm(
        "auto_plane_watch",
        confirm,
        "auto_plane_watch autonomously finds and smoothly tracks overhead aircraft; pass confirm=true to start.",
    )
    if gated:
        return gated

    obs = get_observer_config()
    if not obs.get("configured"):
        return {"ok": False, "error": "Observer location not configured. Call set_observer_location first."}

    async def _run() -> dict[str, Any]:
        nearby = await find_nearby_aircraft_tool(radius_km=radius_km, min_alt_deg=min_alt_deg, max_results=20)
        if not nearby.get("ok") or not nearby.get("aircraft"):
            return {"ok": False, "error": "No trackable aircraft currently in range", "nearby": nearby}

        # Pick best candidate visible above horizon_mask.json (not behind trees/house)
        from seestar_mcp.tools.sky_extras import get_horizon_min_alt

        def _is_clear_of_horizon(ac: dict[str, Any]) -> bool:
            hz_min = get_horizon_min_alt(float(ac.get("az_deg", 0.0)))
            if hz_min is None:
                return True
            return float(ac.get("alt_deg", 0.0)) >= hz_min

        scored = [
            a for a in nearby["aircraft"]
            if float(a.get("alt_deg", 0.0)) >= float(min_alt_deg)
            and float(a.get("angular_speed_dps", 99.0)) <= float(max_ang_speed_dps)
            and a.get("trackable", True)
            and _is_clear_of_horizon(a)
        ]
        if not scored:
            visible = [a for a in nearby["aircraft"] if _is_clear_of_horizon(a)]
            if not visible:
                return {"ok": False, "error": "Aircraft detected, but all are currently blocked by your horizon mask (trees/house)."}
            summary = visible[0]
        else:
            summary = scored[0]
        target_hex = str(summary["hex"]).strip().lower()
        callsign = str(summary.get("callsign") or target_hex).replace(" ", "")
        save_root = ensure_media_dir("", subdir=f"plane_watch_{callsign}_{timestamp_slug()}")

        # Fetch raw ADS-B telemetry (contains lat, lon, heading_deg, speed_mps, alt_m)
        try:
            raw0, _ = await _fetch_adsb_aircraft(obs["lat"], obs["lon"], radius_km + 20.0)
        except Exception as exc:
            return {"ok": False, "error": f"Failed to fetch raw ADS-B telemetry for {callsign}: {exc}"}
        target = next((a for a in raw0 if a["hex"] == target_hex), None)
        if not target:
            return {"ok": False, "error": f"Selected aircraft {callsign} ({target_hex}) left range before intercept"}

        from seestar_mcp.tools.movement import scope_speed_move_tool

        # Initial predictive intercept slew (ahead by lead_s)
        plat0, plon0 = _project_latlon(target["lat"], target["lon"], target["heading_deg"], target["speed_mps"], lead_s)
        az0, alt0, _ = haversine_bearing_alt_deg(obs["lat"], obs["lon"], obs["elevation_m"], plat0, plon0, target["alt_m"])
        blocked = check_solar_safety(alt0, az0, solar_filter_confirmed=solar_filter_confirmed)
        if blocked:
            return blocked

        await set_view_mode_tool("scenery", telescope_id=telescope_id)
        await scope_goto_altaz_tool(alt0, az0, f"intercept_{callsign}", solar_filter_confirmed, telescope_id)

        dur = max(5.0, min(120.0, float(record_s)))
        clip_path = save_root / f"{callsign}_watch.mp4"
        rec_task = asyncio.create_task(record_video_tool(duration_s=dur, output_path=str(clip_path), telescope_id=telescope_id))

        deadline = time.monotonic() + dur
        prev_az, prev_alt = az0, alt0
        prev_t = time.monotonic()
        velocity_steps = 0

        while time.monotonic() < deadline:
            await asyncio.sleep(1.5)
            try:
                raw, _ = await _fetch_adsb_aircraft(obs["lat"], obs["lon"], radius_km + 20.0)
            except Exception:
                continue
            match = next((a for a in raw if a["hex"] == target_hex), None)
            if not match:
                break
            plat, plon = _project_latlon(match["lat"], match["lon"], match["heading_deg"], match["speed_mps"], lead_s)
            az, alt, _ = haversine_bearing_alt_deg(obs["lat"], obs["lon"], obs["elevation_m"], plat, plon, match["alt_m"])
            if check_solar_safety(alt, az, solar_filter_confirmed=solar_filter_confirmed):
                break
            now = time.monotonic()
            dt = max(0.3, now - prev_t)
            daz = ((az - prev_az + 180.0) % 360.0) - 180.0
            dalt = alt - prev_alt
            spd, ang = _compute_plane_velocity_cmd(daz / dt, dalt / dt)
            if spd > 0:
                await scope_speed_move_tool(
                    angle=int(round(ang)) % 360,
                    speed=max(1, min(1440, int(spd))),
                    duration_s=1.2,
                    telescope_id=telescope_id,
                )
            prev_az, prev_alt, prev_t = az, alt, now
            velocity_steps += 1

        vid = await rec_task
        return {
            "ok": True,
            "target": target,
            "callsign": callsign,
            "velocity_steps": velocity_steps,
            "output_dir": str(save_root),
            "video": vid,
        }

    if background:
        return start_background_job("auto_plane_watch", _run, total_steps=max(1, int(record_s / 1.5)), eta_hint_s=float(record_s))
    return await _run()


def register(mcp: Any) -> None:
    mcp.tool(name="find_nearby_aircraft")(find_nearby_aircraft_tool)
    mcp.tool(name="track_aircraft")(track_aircraft_tool)
    mcp.tool(name="auto_plane_spotter")(auto_plane_spotter_tool)
    mcp.tool(name="auto_plane_watch")(auto_plane_watch_tool)
    mcp.tool(name="find_satellite_passes")(find_satellite_passes_tool)
    mcp.tool(name="track_satellite")(track_satellite_tool)
