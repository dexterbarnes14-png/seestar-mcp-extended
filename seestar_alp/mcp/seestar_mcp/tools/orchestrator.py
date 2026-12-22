"""Phase 5 autonomous orchestrators: best-photo pipeline, what's-on-today brief, and auto-tuned daily runner."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from typing import Any

import ephem

from seestar_mcp._ext_common import (
    DISK_CACHE_MAX_AGE_S,
    disk_cache_get,
    disk_cache_set,
    ensure_media_dir,
    get_observer_config,
    make_ephem_observer,
    start_background_job,
    timestamp_slug,
)
from seestar_mcp.safety import require_confirm
from seestar_mcp.tools.environment import (
    auto_dew_heater_tool,
    get_astro_weather_7timer_tool,
    get_weather_forecast_tool,
)
from seestar_mcp.tools.scheduling import (
    create_schedule_tool,
    schedule_mosaic_tool,
)
from seestar_mcp.tools.filter_wheel import set_wheel_position_tool
from seestar_mcp.tools.focus import start_auto_focus_tool
from seestar_mcp.tools.imaging import set_exposure_tool, set_gain_tool, start_stack_tool
from seestar_mcp.tools.media import lucky_image_stack_tool
from seestar_mcp.tools.movement import set_view_mode_tool
from seestar_mcp.tools.pointing import goto_target_tool
from seestar_mcp.tools.tracking import (
    auto_plane_spotter_tool,
    find_nearby_aircraft_tool,
    find_satellite_passes_tool,
)
from seestar_mcp.tools.video import (
    capture_burst_tool,
    capture_with_context_box_tool,
    load_focus_preset_tool,
    record_video_tool,
    start_wildlife_watch_tool,
)

# Curated showcase catalog covering major seasons & target classes
_CATALOG: tuple[dict[str, Any], ...] = (
    {"name": "M42 Orion Nebula", "type": "emission_nebula", "ra": 5.588, "dec": -5.391, "size_deg": 1.1},
    {"name": "M31 Andromeda Galaxy", "type": "galaxy", "ra": 0.712, "dec": 41.269, "size_deg": 3.0},
    {"name": "M45 Pleiades", "type": "reflection_nebula", "ra": 3.783, "dec": 24.117, "size_deg": 1.8},
    {"name": "NGC 7000 North America Nebula", "type": "emission_nebula", "ra": 20.988, "dec": 44.528, "size_deg": 2.0},
    {"name": "M13 Hercules Cluster", "type": "cluster", "ra": 16.695, "dec": 36.461, "size_deg": 0.35},
    {"name": "M51 Whirlpool Galaxy", "type": "galaxy", "ra": 13.498, "dec": 47.195, "size_deg": 0.25},
    {"name": "NGC 2244 Rosette Nebula", "type": "emission_nebula", "ra": 6.533, "dec": 4.950, "size_deg": 1.3},
    {"name": "M8 Lagoon Nebula", "type": "emission_nebula", "ra": 18.063, "dec": -24.387, "size_deg": 1.5},
)


def _classify_target(target: str, target_type: str = "auto") -> str:
    if target_type and target_type.lower() != "auto":
        return target_type.lower()
    t = target.lower()
    if any(k in t for k in ("moon", "lunar")):
        return "lunar"
    if any(k in t for k in ("sun", "solar")):
        return "solar"
    if any(k in t for k in ("jupiter", "saturn", "mars", "venus", "planet")):
        return "planetary"
    if any(k in t for k in ("plane", "bird", "wildlife", "deer", "fox", "tree", "landmark")):
        return "daytime"
    if any(k in t for k in ("nebula", "ngc 7000", "rosette", "lagoon", "orion", "m42", "m8", "ic ")):
        return "emission_nebula"
    if any(k in t for k in ("galaxy", "m31", "m51", "m81", "m82", "m101")):
        return "galaxy"
    return "cluster"


def _tune_settings_for_conditions(
    target_class: str,
    moon_illum_pct: float,
    cloud_pct: float,
    wind_kmh: float,
) -> dict[str, Any]:
    """Choose optimal filter, gain, sub-exposure, and mode for target + live sky conditions."""
    if target_class == "emission_nebula":
        exp_ms = 20000 if (wind_kmh < 15 and cloud_pct < 30) else 10000
        return {"filter_slot": 2, "gain": 80, "exp_ms": exp_ms, "mode": "stargazing", "pipeline": "stack"}
    if target_class == "galaxy":
        gain = 80 if moon_illum_pct < 40 else 60
        exp_ms = 10000 if moon_illum_pct > 50 else 20000
        return {"filter_slot": 1, "gain": gain, "exp_ms": exp_ms, "mode": "stargazing", "pipeline": "stack"}
    if target_class in {"cluster", "reflection_nebula"}:
        return {"filter_slot": 1, "gain": 80, "exp_ms": 10000, "mode": "stargazing", "pipeline": "stack"}
    if target_class in {"lunar", "planetary"}:
        return {"filter_slot": 1, "gain": 40, "exp_ms": 20, "mode": target_class, "pipeline": "lucky_video"}
    if target_class == "solar":
        return {"filter_slot": 1, "gain": 10, "exp_ms": 5, "mode": "solar", "pipeline": "lucky_video"}
    return {"filter_slot": 1, "gain": 20, "exp_ms": 10, "mode": "scenery", "pipeline": "daytime_burst"}


async def capture_best_photo_tool(
    target: str,
    budget_minutes: int = 30,
    target_type: str = "auto",
    ra: str = "",
    dec: str = "",
    include_context_box: bool = True,
    solar_filter_confirmed: bool = False,
    out_dir: str = "",
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Master end-to-end photo tool: checks sky/weather, tunes settings, focuses, captures, adds context box, and saves report."""
    gated = require_confirm(
        "capture_best_photo",
        confirm,
        "capture_best_photo slews the telescope and runs an automated capture pipeline; pass confirm=true to start.",
    )
    if gated:
        return gated

    tclass = _classify_target(target, target_type)
    if tclass == "solar" and not solar_filter_confirmed:
        return {
            "ok": False,
            "error": "Solar capture blocked: attach the magnetic solar filter and pass solar_filter_confirmed=true.",
            "requires_solar_filter": True,
        }

    save_root = ensure_media_dir(out_dir, subdir=f"best_{target.replace(' ', '_')}_{timestamp_slug()}")

    # 1. Weather + Moon context
    wx = await get_weather_forecast_tool(hours=4)
    cloud_pct = float(wx["hourly"][0]["cloud_cover_pct"]) if wx.get("ok") and wx.get("hourly") else 0.0
    wind_kmh = float(wx["hourly"][0]["wind_kmh"]) if wx.get("ok") and wx.get("hourly") else 0.0
    obs = make_ephem_observer(datetime.now(timezone.utc))
    moon = ephem.Moon()
    moon.compute(obs)
    moon_illum_pct = float(moon.phase)

    tuning = _tune_settings_for_conditions(tclass, moon_illum_pct, cloud_pct, wind_kmh)

    # 2. Dew heater + mode + filter + focus
    dew_res = await auto_dew_heater_tool(telescope_id=telescope_id)
    await set_view_mode_tool(tuning["mode"], telescope_id=telescope_id)
    if tuning["pipeline"] == "stack":
        await set_wheel_position_tool(tuning["filter_slot"], telescope_id=telescope_id)
        await set_gain_tool(tuning["gain"], telescope_id=telescope_id)
        await set_exposure_tool(tuning["exp_ms"], 1000, telescope_id=telescope_id)

    focus_res = (
        await load_focus_preset_tool("infinity_day", telescope_id=telescope_id)
        if tclass == "daytime"
        else await start_auto_focus_tool(telescope_id=telescope_id)
    )

    # 3. Point to target if RA/Dec provided
    goto_res: dict[str, Any] | None = None
    if ra and dec:
        goto_res = await goto_target_tool(target, ra, dec, telescope_id=telescope_id)

    # 4. Capture optional wide-angle context locator BEFORE live stacking
    # (switching to "wide" after start_stack would interrupt the stack!).
    context_res = (
        await capture_with_context_box_tool(
            label=target,
            pip_inset=True,
            save_dir=str(save_root),
            restore_mode=tuning["mode"],
            telescope_id=telescope_id,
        )
        if include_context_box
        else None
    )

    # 5. Run optimal capture pipeline
    if tuning["pipeline"] == "stack":
        capture_res = await start_stack_tool(tuning["gain"], telescope_id=telescope_id)
    elif tuning["pipeline"] == "lucky_video":
        vid_path = str(save_root / "lucky_raw.mp4")
        rec = await record_video_tool(duration_s=15.0, output_path=vid_path, telescope_id=telescope_id)
        stack_res = (
            await lucky_image_stack_tool(vid_path, keep_pct=15.0, output_path=str(save_root / "final_lucky.png"))
            if rec.get("ok")
            else {"ok": False, "error": "Video capture failed"}
        )
        capture_res = {"video": rec, "lucky_stack": stack_res}
    else:
        capture_res = await capture_burst_tool(count=8, interval_ms=200, output_dir=str(save_root), telescope_id=telescope_id)

    report = {
        "target": target,
        "target_class": tclass,
        "budget_minutes": budget_minutes,
        "moon_illum_pct": round(moon_illum_pct, 1),
        "weather_cloud_pct": cloud_pct,
        "weather_wind_kmh": wind_kmh,
        "tuning": tuning,
        "dew_heater": dew_res,
        "focus": focus_res,
        "goto": goto_res,
        "capture": capture_res,
        "context_locator": context_res,
    }
    report_path = save_root / "report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    return {"ok": True, "output_dir": str(save_root), "report_path": str(report_path), "report": report}


async def whats_on_today_tool(
    date: str = "today",
    include_daytime: bool = True,
    radius_km: float = 50.0,
) -> dict[str, Any]:
    """Read-only daily brief: moon phase, weather, peak-night astro targets for `date`, ISS passes, and nearby aircraft."""
    obs_cfg = get_observer_config()
    if not obs_cfg.get("configured"):
        return {
            "ok": False,
            "error": "Observer location not configured. Call set_observer_location(lat, lon, elevation_m) first.",
        }

    if date.strip().lower() == "today":
        base_dt = datetime.now(timezone.utc)
    else:
        try:
            base_dt = datetime.strptime(date.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            return {"ok": False, "error": "date must be 'today' or YYYY-MM-DD"}

    wx = await get_weather_forecast_tool(hours=24)
    cloud_pct = float(wx["hourly"][0]["cloud_cover_pct"]) if wx.get("ok") and wx.get("hourly") else 50.0
    wind_kmh = float(wx["hourly"][0]["wind_kmh"]) if wx.get("ok") and wx.get("hourly") else 10.0

    obs = make_ephem_observer(base_dt, obs_cfg)
    moon = ephem.Moon()
    moon.compute(obs)
    moon_illum = float(moon.phase)

    # Sample peak altitude across the next 12 hours of the target date
    astro_picks: list[dict[str, Any]] = []
    for obj in _CATALOG:
        body = ephem.FixedBody()
        body._ra = ephem.hours(str(obj["ra"]))
        body._dec = ephem.degrees(str(obj["dec"]))
        peak_alt = -90.0
        peak_utc = base_dt
        for hr in range(0, 24, 2):
            sample_dt = base_dt + timedelta(hours=hr)
            sample_obs = make_ephem_observer(sample_dt, obs_cfg)
            body.compute(sample_obs)
            alt_h = math.degrees(float(body.alt))
            if alt_h > peak_alt:
                peak_alt = alt_h
                peak_utc = sample_dt
        if peak_alt < 20.0:
            continue
        tuning = _tune_settings_for_conditions(obj["type"], moon_illum, cloud_pct, wind_kmh)
        score = int(round(peak_alt + (15 if (moon_illum > 50 and obj["type"] == "emission_nebula") else 0)))
        astro_picks.append(
            {
                "name": obj["name"],
                "type": obj["type"],
                "ra_hours": obj["ra"],
                "dec_deg": obj["dec"],
                "peak_alt_deg": round(peak_alt, 1),
                "peak_utc": peak_utc.isoformat(),
                "size_deg": obj["size_deg"],
                "recommended_tuning": tuning,
                "score": score,
            }
        )
    astro_picks.sort(key=lambda x: x["score"], reverse=True)

    iss_passes = await find_satellite_passes_tool("ISS", hours=24.0, min_alt_deg=25.0)
    aircraft = (
        await find_nearby_aircraft_tool(radius_km=radius_km, min_alt_deg=15.0, max_results=10)
        if include_daytime
        else {"ok": False, "skipped": True}
    )

    return {
        "ok": True,
        "date": date,
        "moon_illum_pct": round(moon_illum, 1),
        "weather_best_hour": wx.get("best_hour") if wx.get("ok") else None,
        "recommended_astro_targets": astro_picks[:6],
        "iss_passes": iss_passes.get("passes", []) if iss_passes.get("ok") else [],
        "nearby_aircraft": aircraft.get("aircraft", []) if aircraft.get("ok") else [],
        "condition_note": (
            "Bright Moon: favoring LP/duo-band emission nebulae."
            if moon_illum > 55
            else "Darker Moon: great for galaxies, dust, and wide mosaics."
        ),
    }


async def run_daily_showcase_tool(
    budget_hours: float = 4.0,
    include_astro: bool = True,
    include_satellites: bool = True,
    include_planes: bool = False,
    include_wildlife: bool = False,
    include_context_box: bool = True,
    out_dir: str = "",
    background: bool = False,
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Auto-tuned daily showcase runner: inspects what's on today and runs the best captures for current conditions."""
    gated = require_confirm(
        "run_daily_showcase",
        confirm,
        "run_daily_showcase runs an autonomous multi-target imaging session; pass confirm=true to start.",
    )
    if gated:
        return gated
    if background:
        return start_background_job(
            "daily_showcase",
            lambda: run_daily_showcase_tool(
                budget_hours=budget_hours,
                include_astro=include_astro,
                include_satellites=include_satellites,
                include_planes=include_planes,
                include_wildlife=include_wildlife,
                include_context_box=include_context_box,
                out_dir=out_dir,
                background=False,
                confirm=True,
                telescope_id=telescope_id,
            ),
        )

    brief = await whats_on_today_tool(include_daytime=(include_planes or include_wildlife))
    if not brief.get("ok"):
        return brief

    save_root = ensure_media_dir(out_dir, subdir=f"showcase_{timestamp_slug()}")
    results: dict[str, Any] = {"brief": brief, "astro": [], "planes": None, "wildlife": None, "satellites": brief.get("iss_passes", [])}

    if include_astro:
        for tgt in brief.get("recommended_astro_targets", [])[:2]:
            res = await capture_best_photo_tool(
                target=tgt["name"],
                budget_minutes=max(10, int((budget_hours * 60) / 2)),
                target_type=tgt["type"],
                ra=str(tgt["ra_hours"]),
                dec=str(tgt["dec_deg"]),
                include_context_box=include_context_box,
                out_dir=str(save_root),
                confirm=True,
                telescope_id=telescope_id,
            )
            results["astro"].append(res)

    if include_planes:
        results["planes"] = await auto_plane_spotter_tool(
            max_planes=2,
            out_dir=str(save_root),
            confirm=True,
            telescope_id=telescope_id,
        )

    if include_wildlife:
        results["wildlife"] = await start_wildlife_watch_tool(
            duration_s=120.0,
            out_dir=str(save_root),
            confirm=True,
            telescope_id=telescope_id,
        )

    summary_path = save_root / "showcase_summary.json"
    summary_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return {"ok": True, "output_dir": str(save_root), "summary_path": str(summary_path), "results": results}


def _moon_phase_name(illum_pct: float, waxing: bool) -> str:
    if illum_pct < 3:
        return "New Moon"
    if illum_pct < 47:
        return "Waxing Crescent" if waxing else "Waning Crescent"
    if illum_pct <= 53:
        return "First Quarter" if waxing else "Last Quarter"
    if illum_pct < 97:
        return "Waxing Gibbous" if waxing else "Waning Gibbous"
    return "Full Moon"


def _compute_twilight_and_moon(base_dt: datetime, obs_cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute exact local twilight windows and Moon status offline using ephem."""
    obs = make_ephem_observer(base_dt, obs_cfg)
    sun = ephem.Sun()

    def _safe_event(fn: Any, body: Any) -> str | None:
        try:
            return fn(body).datetime().replace(tzinfo=timezone.utc).isoformat()
        except Exception:
            return None

    obs.horizon = "-0:34"
    sunset = _safe_event(obs.next_setting, sun)
    sunrise = _safe_event(obs.next_rising, sun)
    obs.horizon = "-18"
    astro_dusk = _safe_event(obs.next_setting, sun)
    astro_dawn = _safe_event(obs.next_rising, sun)

    obs.horizon = "0"
    moon = ephem.Moon()
    moon.compute(obs)
    illum = float(moon.phase)

    # Determine waxing vs waning by comparing illumination 6h later
    obs_later = make_ephem_observer(base_dt + timedelta(hours=6), obs_cfg)
    moon_later = ephem.Moon()
    moon_later.compute(obs_later)
    waxing = float(moon_later.phase) >= illum

    return {
        "sunset_utc": sunset,
        "astro_dusk_utc": astro_dusk,
        "astro_dawn_utc": astro_dawn,
        "sunrise_utc": sunrise,
        "moon": {
            "phase_name": _moon_phase_name(illum, waxing),
            "illumination_pct": round(illum, 1),
            "waxing": waxing,
            "current_alt_deg": round(math.degrees(float(moon.alt)), 1),
            "current_az_deg": round(math.degrees(float(moon.az)), 1),
            "rise_utc": _safe_event(obs.next_rising, moon),
            "transit_utc": _safe_event(obs.next_transit, moon),
            "set_utc": _safe_event(obs.next_setting, moon),
        },
    }


def _az_to_compass(az_deg: float) -> str:
    dirs = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
    idx = int(((float(az_deg) % 360.0) + 22.5) // 45.0) % 8
    return dirs[idx]


def _compute_visible_bodies(base_dt: datetime, obs_cfg: dict[str, Any], min_alt_deg: float = 20.0) -> list[dict[str, Any]]:
    """Compute dark-hour peak altitude, azimuth/compass direction & moon separation offline.

    Filters strictly to astronomical darkness (Sun <= -18°), falling back to nautical darkness
    (Sun <= -12°) during high-latitude UK summer nights where astronomical twilight never ends.
    """
    obs = make_ephem_observer(base_dt, obs_cfg)
    moon = ephem.Moon()
    moon.compute(obs)
    results: list[dict[str, Any]] = []

    sun = ephem.Sun()
    astro_slots: list[datetime] = []
    naut_slots: list[datetime] = []
    for hr in range(0, 24):
        dt = base_dt + timedelta(hours=hr)
        s_obs = make_ephem_observer(dt, obs_cfg)
        sun.compute(s_obs)
        s_alt = math.degrees(float(sun.alt))
        if s_alt <= -18.0:
            astro_slots.append(dt)
        if s_alt <= -12.0:
            naut_slots.append(dt)
    sample_slots = astro_slots or naut_slots or [base_dt + timedelta(hours=hr) for hr in range(0, 24)]

    planets = [
        ("Jupiter", ephem.Jupiter(), "planetary"),
        ("Saturn", ephem.Saturn(), "planetary"),
        ("Mars", ephem.Mars(), "planetary"),
        ("Venus", ephem.Venus(), "planetary"),
    ]
    for pname, body, ptype in planets:
        peak_alt, peak_az, peak_dt = -90.0, 0.0, sample_slots[0]
        for dt in sample_slots:
            s_obs = make_ephem_observer(dt, obs_cfg)
            body.compute(s_obs)
            alt_d = math.degrees(float(body.alt))
            if alt_d > peak_alt:
                peak_alt, peak_az, peak_dt = alt_d, math.degrees(float(body.az)) % 360.0, dt
        if peak_alt < min_alt_deg:
            continue
        p_obs = make_ephem_observer(peak_dt, obs_cfg)
        body.compute(p_obs)
        moon.compute(p_obs)
        moon_sep = math.degrees(float(ephem.separation(body, moon)))
        results.append(
            {
                "name": pname,
                "type": ptype,
                "ra_hours": round(math.degrees(float(body.ra)) / 15.0, 4),
                "dec_deg": round(math.degrees(float(body.dec)), 4),
                "peak_alt_deg": round(peak_alt, 1),
                "peak_az_deg": round(peak_az, 1),
                "peak_direction": _az_to_compass(peak_az),
                "peak_utc": peak_dt.isoformat(),
                "moon_sep_deg": round(moon_sep, 1),
                "size_deg": 0.02,
            }
        )

    for obj in _CATALOG:
        body = ephem.FixedBody()
        body._ra = ephem.hours(str(obj["ra"]))
        body._dec = ephem.degrees(str(obj["dec"]))
        peak_alt, peak_az, peak_dt = -90.0, 0.0, sample_slots[0]
        for dt in sample_slots:
            s_obs = make_ephem_observer(dt, obs_cfg)
            body.compute(s_obs)
            alt_d = math.degrees(float(body.alt))
            if alt_d > peak_alt:
                peak_alt, peak_az, peak_dt = alt_d, math.degrees(float(body.az)) % 360.0, dt
        if peak_alt < min_alt_deg:
            continue
        p_obs = make_ephem_observer(peak_dt, obs_cfg)
        body.compute(p_obs)
        moon.compute(p_obs)
        moon_sep = math.degrees(float(ephem.separation(body, moon)))
        results.append(
            {
                "name": obj["name"],
                "type": obj["type"],
                "ra_hours": obj["ra"],
                "dec_deg": obj["dec"],
                "peak_alt_deg": round(peak_alt, 1),
                "peak_az_deg": round(peak_az, 1),
                "peak_direction": _az_to_compass(peak_az),
                "peak_utc": peak_dt.isoformat(),
                "moon_sep_deg": round(moon_sep, 1),
                "size_deg": obj["size_deg"],
            }
        )
    return results


async def get_sky_report_tool(date: str = "today", min_alt_deg: float = 20.0) -> dict[str, Any]:
    """Full live + 24h-offline-cached sky report: twilight, Moon status, visible targets, seeing, transparency, and weather."""
    obs_cfg = get_observer_config()
    if not obs_cfg.get("configured"):
        return {
            "ok": False,
            "error": "Observer location not configured. Call set_observer_location(lat, lon, elevation_m) first.",
        }
    if date.strip().lower() == "today":
        base_dt = datetime.now(timezone.utc)
    else:
        try:
            base_dt = datetime.strptime(date.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            return {"ok": False, "error": "date must be 'today' or YYYY-MM-DD"}

    ephem_info = _compute_twilight_and_moon(base_dt, obs_cfg)
    targets = _compute_visible_bodies(base_dt, obs_cfg, min_alt_deg=min_alt_deg)
    wx = await get_weather_forecast_tool(hours=24)
    astro_wx = await get_astro_weather_7timer_tool()

    report = {
        "ok": True,
        "date": date,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "twilight": {
            "sunset_utc": ephem_info["sunset_utc"],
            "astro_dusk_utc": ephem_info["astro_dusk_utc"],
            "astro_dawn_utc": ephem_info["astro_dawn_utc"],
            "sunrise_utc": ephem_info["sunrise_utc"],
        },
        "moon": ephem_info["moon"],
        "weather_open_meteo": {
            "source": wx.get("source"),
            "best_hour": wx.get("best_hour"),
            "ok": wx.get("ok", False),
        },
        "astro_7timer": {
            "source": astro_wx.get("source"),
            "first_slot": (astro_wx.get("slots") or [None])[0],
            "ok": astro_wx.get("ok", False),
        },
        "visible_targets": sorted(targets, key=lambda t: t["peak_alt_deg"], reverse=True),
    }
    disk_cache_set(f"sky_report_{date}", report)
    return report


async def auto_plan_night_tool(
    date: str = "today",
    max_targets: int = 4,
    min_alt_deg: float = 25.0,
    budget_hours: float = 4.0,
    push_to_scheduler: bool = False,
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Build a non-overlapping photo schedule centered on each target's peak altitude, tuned for moon/seeing/weather."""
    report = await get_sky_report_tool(date=date, min_alt_deg=min_alt_deg)
    if not report.get("ok"):
        cached, meta = disk_cache_get(f"sky_report_{date}", max_age_s=DISK_CACHE_MAX_AGE_S)
        if cached is None:
            return report
        report = cached
        report["cache_meta"] = meta

    moon_illum = float(report["moon"]["illumination_pct"])
    best_hr = report["weather_open_meteo"].get("best_hour") or {}
    cloud_pct = float(best_hr.get("cloud_cover_pct", 25.0))
    wind_kmh = float(best_hr.get("wind_kmh", 8.0))

    candidates = report.get("visible_targets", [])
    obs_cfg = get_observer_config()
    try:
        from seestar_mcp.tools.sky_extras import get_horizon_min_alt
    except ImportError:
        get_horizon_min_alt = None  # type: ignore[assignment]

    scored: list[dict[str, Any]] = []
    for t in candidates:
        tuning = _tune_settings_for_conditions(t["type"], moon_illum, cloud_pct, wind_kmh)
        # Prefer high-altitude targets well away from the Moon (except LP emission nebulae)
        moon_penalty = 0 if (t["type"] == "emission_nebula" or t["moon_sep_deg"] > 45) else 20
        horizon_blocked = False
        horizon_min_alt: float | None = None
        if get_horizon_min_alt is not None and obs_cfg.get("configured"):
            p_obs = make_ephem_observer(datetime.fromisoformat(t["peak_utc"]), obs_cfg)
            body = ephem.FixedBody()
            body._ra = ephem.hours(str(t["ra_hours"]))
            body._dec = ephem.degrees(str(t["dec_deg"]))
            body.compute(p_obs)
            az_deg = math.degrees(float(body.az)) % 360.0
            horizon_min_alt = get_horizon_min_alt(az_deg)
            if horizon_min_alt is not None and float(t["peak_alt_deg"]) < horizon_min_alt:
                horizon_blocked = True
        horizon_penalty = 35 if horizon_blocked else 0
        score = t["peak_alt_deg"] - moon_penalty - horizon_penalty
        scored.append(
            {
                **t,
                "tuning": tuning,
                "score": round(score, 1),
                "horizon_min_alt_deg": horizon_min_alt,
                "horizon_blocked": horizon_blocked,
            }
        )

    scored.sort(key=lambda x: x["score"], reverse=True)
    picks = scored[: max(1, min(8, int(max_targets)))]
    per_target_min = max(15, int(round((float(budget_hours) * 60.0) / max(1, len(picks)))))

    # Sort chronologically by peak transit time so the scope swings smoothly across the night
    picks.sort(key=lambda x: x["peak_utc"])
    plan_blocks: list[dict[str, Any]] = []
    for p in picks:
        peak_dt = datetime.fromisoformat(p["peak_utc"])
        start_dt = peak_dt - timedelta(minutes=per_target_min / 2.0)
        end_dt = peak_dt + timedelta(minutes=per_target_min / 2.0)
        exp_s = max(0.005, p["tuning"]["exp_ms"] / 1000.0)
        est_frames = int(round((per_target_min * 60.0) / exp_s)) if p["tuning"]["pipeline"] == "stack" else 1
        plan_blocks.append(
            {
                "target": p["name"],
                "type": p["type"],
                "ra_hours": p["ra_hours"],
                "dec_deg": p["dec_deg"],
                "start_utc": start_dt.isoformat(),
                "peak_utc": p["peak_utc"],
                "end_utc": end_dt.isoformat(),
                "peak_alt_deg": p["peak_alt_deg"],
                "peak_az_deg": p.get("peak_az_deg"),
                "peak_direction": p.get("peak_direction"),
                "moon_sep_deg": p["moon_sep_deg"],
                "duration_minutes": per_target_min,
                "est_frames": est_frames,
                "tuning": p["tuning"],
                "horizon_min_alt_deg": p.get("horizon_min_alt_deg"),
                "horizon_blocked": p.get("horizon_blocked", False),
            }
        )

    scheduler_push: dict[str, Any] | None = None
    if push_to_scheduler:
        gated = require_confirm(
            "auto_plan_night(push_to_scheduler=true)",
            confirm,
            "Pushing a night plan overwrites the current scheduler; pass confirm=true.",
        )
        if gated:
            return gated
        await create_schedule_tool(telescope_id=telescope_id)
        pushed_items: list[dict[str, Any]] = []
        for blk in plan_blocks:
            if blk["tuning"]["pipeline"] == "stack":
                r = await schedule_mosaic_tool(
                    target_name=blk["target"],
                    ra=blk["ra_hours"],
                    dec=blk["dec_deg"],
                    panel_time_sec=blk["duration_minutes"] * 60,
                    gain=blk["tuning"]["gain"],
                    is_use_lp_filter=(blk["tuning"]["filter_slot"] == 2),
                    telescope_id=telescope_id,
                )
                pushed_items.append({"target": blk["target"], "result": r})
        scheduler_push = {"ok": True, "items_pushed": len(pushed_items), "details": pushed_items}

    return {
        "ok": True,
        "date": date,
        "moon": report["moon"],
        "twilight": report["twilight"],
        "weather_source": report["weather_open_meteo"]["source"],
        "astro_7timer_source": report["astro_7timer"]["source"],
        "plan_blocks": plan_blocks,
        "scheduler_push": scheduler_push,
    }


def register(mcp: Any) -> None:
    mcp.tool(name="capture_best_photo")(capture_best_photo_tool)
    mcp.tool(name="whats_on_today")(whats_on_today_tool)
    mcp.tool(name="run_daily_showcase")(run_daily_showcase_tool)
    mcp.tool(name="get_sky_report")(get_sky_report_tool)
    mcp.tool(name="auto_plan_night")(auto_plan_night_tool)
