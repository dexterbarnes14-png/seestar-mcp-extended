"""Weather, 7Timer! ASTRO seeing/transparency, 24-hour offline disk cache, and dew heater tools."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from seestar_mcp._ext_common import (
    DISK_CACHE_MAX_AGE_S,
    alpaca_method,
    cache_get,
    cache_set,
    disk_cache_get,
    disk_cache_set,
    get_observer_config,
    start_background_job,
)
from seestar_mcp.safety import require_confirm

# Human-readable labels for 7Timer! ASTRO scale values
_CLOUD_MAP = {
    1: "0-6%", 2: "6-19%", 3: "19-31%", 4: "31-44%", 5: "44-56%",
    6: "56-69%", 7: "69-81%", 8: "81-94%", 9: "94-100%",
}
_SEEING_MAP = {
    1: "<0.5\" (excellent)", 2: "0.5-0.75\" (great)", 3: "0.75-1.0\" (good)",
    4: "1.0-1.25\" (average)", 5: "1.25-1.5\" (fair)", 6: "1.5-2.0\" (poor)",
    7: "2.0-2.5\" (bad)", 8: ">2.5\" (very bad)",
}
_TRANS_MAP = {
    1: "<0.3 (excellent)", 2: "0.3-0.4 (great)", 3: "0.4-0.5 (good)",
    4: "0.5-0.6 (average)", 5: "0.6-0.7 (hazy)", 6: "0.7-0.85 (poor)",
    7: "0.85-1.0 (very hazy)", 8: ">1.0 (opaque)",
}


async def get_weather_forecast_tool(hours: int = 24, force_refresh: bool = False) -> dict[str, Any]:
    """Fetch hourly weather/cloud/humidity/dew-point/wind from Open-Meteo with 24-hour offline disk cache."""
    obs = get_observer_config()
    if not obs.get("configured"):
        return {
            "ok": False,
            "error": "Observer location not configured. Call set_observer_location(lat, lon, elevation_m) first.",
        }
    n_hours = max(1, min(72, int(hours)))
    cache_key = f"wx_{obs['lat']:.3f}_{obs['lon']:.3f}_{n_hours}"
    if not force_refresh:
        mem = cache_get(cache_key)
        if mem is not None:
            return mem

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": obs["lat"],
        "longitude": obs["lon"],
        "hourly": "temperature_2m,relative_humidity_2m,dew_point_2m,cloud_cover,wind_speed_10m,precipitation_probability",
        "forecast_hours": n_hours,
        "timezone": "auto",
    }
    try:
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
        hourly = data.get("hourly", {})
        times = hourly.get("time", [])
        rows: list[dict[str, Any]] = []
        for i, t in enumerate(times):
            cloud = hourly.get("cloud_cover", [100])[i]
            precip = hourly.get("precipitation_probability", [0])[i]
            wind = hourly.get("wind_speed_10m", [0])[i]
            temp = hourly.get("temperature_2m", [0])[i]
            dew = hourly.get("dew_point_2m", [0])[i]
            clear_score = max(
                0,
                min(100, int(round((100 - cloud) * 0.7 + (100 - precip) * 0.2 + max(0, 30 - wind) * 0.33))),
            )
            rows.append(
                {
                    "time": t,
                    "cloud_cover_pct": cloud,
                    "humidity_pct": hourly.get("relative_humidity_2m", [0])[i],
                    "temp_c": temp,
                    "dew_point_c": dew,
                    "dew_delta_c": round(float(temp) - float(dew), 1),
                    "wind_kmh": wind,
                    "precip_prob_pct": precip,
                    "clear_sky_score": clear_score,
                }
            )
        best = max(rows, key=lambda r: r["clear_sky_score"]) if rows else None
        result = {"ok": True, "source": "open_meteo_live", "hours": len(rows), "best_hour": best, "hourly": rows}
        cache_set(cache_key, result, ttl_s=600.0)
        disk_cache_set(cache_key, result)
        return result
    except Exception as exc:
        cached, meta = disk_cache_get(cache_key, max_age_s=DISK_CACHE_MAX_AGE_S)
        if cached is not None:
            fallback = dict(cached)
            fallback["source"] = "disk_cache_offline"
            fallback["cache_meta"] = meta
            fallback["live_error"] = str(exc)
            return fallback
        return {"ok": False, "error": f"Live fetch failed and no 24h cache available: {exc}"}


async def get_astro_weather_7timer_tool(force_refresh: bool = False) -> dict[str, Any]:
    """Fetch 7Timer! ASTRO forecast (seeing, transparency, cloud cover, humidity, wind) with 24h offline disk cache."""
    obs = get_observer_config()
    if not obs.get("configured"):
        return {
            "ok": False,
            "error": "Observer location not configured. Call set_observer_location(lat, lon, elevation_m) first.",
        }
    cache_key = f"7timer_astro_{obs['lat']:.3f}_{obs['lon']:.3f}"
    if not force_refresh:
        mem = cache_get(cache_key)
        if mem is not None:
            return mem

    url = "https://www.7timer.info/bin/api.pl"
    params = {
        "lon": round(float(obs["lon"]), 4),
        "lat": round(float(obs["lat"]), 4),
        "product": "astro",
        "output": "json",
    }
    try:
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
        series = data.get("dataseries", [])
        slots: list[dict[str, Any]] = []
        for s in series[:16]:  # next ~48 hours in 3-hour blocks
            cc = int(s.get("cloudcover", 9))
            see = int(s.get("seeing", 6))
            tr = int(s.get("transparency", 6))
            slots.append(
                {
                    "timepoint_h": s.get("timepoint"),
                    "cloudcover_scale": cc,
                    "cloudcover_est": _CLOUD_MAP.get(cc, "?"),
                    "seeing_scale": see,
                    "seeing": _SEEING_MAP.get(see, "?"),
                    "transparency_scale": tr,
                    "transparency": _TRANS_MAP.get(tr, "?"),
                    "humidity_pct": s.get("rh2m"),
                    "temp_c": s.get("temp2m"),
                    "prec_type": s.get("prec_type", "none"),
                    "wind": s.get("wind10m"),
                }
            )
        result = {
            "ok": True,
            "source": "7timer_astro_live",
            "init": data.get("init"),
            "slots": slots,
        }
        cache_set(cache_key, result, ttl_s=1800.0)
        disk_cache_set(cache_key, result)
        return result
    except Exception as exc:
        cached, meta = disk_cache_get(cache_key, max_age_s=DISK_CACHE_MAX_AGE_S)
        if cached is not None:
            fallback = dict(cached)
            fallback["source"] = "disk_cache_offline"
            fallback["cache_meta"] = meta
            fallback["live_error"] = str(exc)
            return fallback
        return {"ok": False, "error": f"7Timer fetch failed and no 24h cache available: {exc}"}


async def refresh_sky_cache_tool() -> dict[str, Any]:
    """Prefetch and persist Open-Meteo + 7Timer! ASTRO forecasts to the 24-hour offline disk cache."""
    wx = await get_weather_forecast_tool(hours=24, force_refresh=True)
    astro = await get_astro_weather_7timer_tool(force_refresh=True)
    return {
        "ok": bool(wx.get("ok") or astro.get("ok")),
        "open_meteo_ok": wx.get("ok", False),
        "open_meteo_source": wx.get("source"),
        "seven_timer_ok": astro.get("ok", False),
        "seven_timer_source": astro.get("source"),
        "cache_ttl_hours": 24,
    }


async def auto_dew_heater_tool(
    delta_c: float = 3.0,
    heater_level: int = 50,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Enable/disable the dew heater using onboard Seestar temp telemetry first, else Open-Meteo dew margin."""
    source = "onboard"
    onboard_temp: float | None = None
    onboard_res = await alpaca_method("get_device_state", {"keys": ["pi_status"]}, telescope_id=telescope_id)
    if onboard_res.get("ok") and isinstance(onboard_res.get("value"), dict):
        pi_status = onboard_res["value"].get("result", {}).get("pi_status", {})
        if isinstance(pi_status, dict) and pi_status.get("temp") is not None:
            try:
                onboard_temp = float(pi_status["temp"])
            except (TypeError, ValueError):
                onboard_temp = None

    wx = await get_weather_forecast_tool(hours=2)
    if not wx.get("ok"):
        return wx
    cur = wx["hourly"][0]
    dew_point_c = float(cur["dew_point_c"])
    if onboard_temp is not None:
        effective_temp = onboard_temp
    else:
        source = wx.get("source", "open_meteo_forecast")
        effective_temp = float(cur["temp_c"])

    dew_delta = round(effective_temp - dew_point_c, 1)
    need_heater = dew_delta <= float(delta_c)
    level = int(max(10, min(100, heater_level))) if need_heater else 0
    res = await alpaca_method(
        "pi_output_set2",
        {"heater": {"state": need_heater, "value": level}},
        telescope_id=telescope_id,
    )
    return {
        "ok": res.get("ok", False),
        "temp_source": source,
        "heater_on": need_heater,
        "heater_level": level,
        "temp_c": effective_temp,
        "dew_point_c": dew_point_c,
        "dew_delta_c": dew_delta,
        "device_response": res,
    }


async def battery_and_weather_watchdog_tool(
    min_battery_pct: int = 15,
    max_rain_pct: int = 40,
    max_wind_kmh: float = 35.0,
    poll_s: float = 60.0,
    duration_hours: float = 6.0,
    background: bool = True,
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Overnight safety watchdog: monitors battery, rain probability, and wind; auto-stops and parks if unsafe."""
    gated = require_confirm(
        "battery_and_weather_watchdog",
        confirm,
        "battery_and_weather_watchdog can automatically stop imaging and park the mount; pass confirm=true.",
    )
    if gated:
        return gated
    if background:
        return start_background_job(
            "safety_watchdog",
            lambda: battery_and_weather_watchdog_tool(
                min_battery_pct=min_battery_pct,
                max_rain_pct=max_rain_pct,
                max_wind_kmh=max_wind_kmh,
                poll_s=poll_s,
                duration_hours=duration_hours,
                background=False,
                confirm=True,
                telescope_id=telescope_id,
            ),
            eta_hint_s=float(duration_hours) * 3600.0,
        )

    import time

    deadline = time.monotonic() + max(10.0, float(duration_hours) * 3600.0)
    checks = 0
    while time.monotonic() < deadline:
        checks += 1
        reasons: list[str] = []

        # 1. Check onboard battery if reachable
        state_res = await alpaca_method("get_device_state", {"keys": ["pi_status"]}, telescope_id=telescope_id)
        if state_res.get("ok") and isinstance(state_res.get("value"), dict):
            pi = state_res["value"].get("result", {}).get("pi_status", {})
            bat = pi.get("battery_capacity") if isinstance(pi, dict) else None
            if bat is not None:
                try:
                    if float(bat) <= float(min_battery_pct):
                        reasons.append(f"Battery low: {bat}% <= {min_battery_pct}%")
                except (TypeError, ValueError):
                    pass

        # 2. Check forecast rain & wind
        wx = await get_weather_forecast_tool(hours=2)
        if wx.get("ok") and wx.get("hourly"):
            cur = wx["hourly"][0]
            rain = float(cur.get("precip_prob_pct", 0) or 0)
            wind = float(cur.get("wind_kmh", 0) or 0)
            if rain >= float(max_rain_pct):
                reasons.append(f"Rain risk: {rain:.0f}% >= {max_rain_pct}%")
            if wind >= float(max_wind_kmh):
                reasons.append(f"Wind spike: {wind:.1f} km/h >= {max_wind_kmh:.1f} km/h")

        if reasons:
            await alpaca_method("iscope_stop_view", {}, telescope_id=telescope_id)
            park_res = await alpaca_method("scope_park", {}, telescope_id=telescope_id)
            return {
                "ok": True,
                "triggered": True,
                "reasons": reasons,
                "checks": checks,
                "park_response": park_res,
            }

        await asyncio.sleep(max(5.0, float(poll_s)))

    return {"ok": True, "triggered": False, "checks": checks}


def register(mcp: Any) -> None:
    mcp.tool(name="get_weather_forecast")(get_weather_forecast_tool)
    mcp.tool(name="get_astro_weather_7timer")(get_astro_weather_7timer_tool)
    mcp.tool(name="refresh_sky_cache")(refresh_sky_cache_tool)
    mcp.tool(name="auto_dew_heater")(auto_dew_heater_tool)
    mcp.tool(name="battery_and_weather_watchdog")(battery_and_weather_watchdog_tool)
