"""Parallel sky intelligence (weather, dew, aurora, transients) with TTL cache & offline fallback."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from seestar_v2.config.settings import Settings
from seestar_v2.core.cache import TTLCache
from seestar_v2.core.state import StateStore
from seestar_v2.safety.errors import ok


class SkyIntel:
    """Fetches all sky/weather feeds concurrently via asyncio.gather with disk cache fallback."""

    def __init__(self, settings: Settings, state: StateStore, cache: TTLCache) -> None:
        self._settings = settings
        self._state = state
        self._cache = cache
        self._client: httpx.AsyncClient | None = None

    def _http(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=6.0,
                limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def get_weather_and_dew(self, *, force_refresh: bool = False) -> dict[str, Any]:
        obs = self._state.load().get("observer", {})
        lat = float(obs.get("lat", 0.0))
        lon = float(obs.get("lon", 0.0))
        key = f"open_meteo_weather_{lat:.3f}_{lon:.3f}"
        if not force_refresh:
            hit = self._cache.get(key)
            if hit is not None:
                return {**hit, "source": "cache"}

        url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&hourly=temperature_2m,dew_point_2m,cloud_cover,precipitation_probability&forecast_hours=6"
        )
        try:
            resp = await self._http().get(url)
            resp.raise_for_status()
            raw = resp.json()
            hourly = raw.get("hourly", {})
            temps = hourly.get("temperature_2m", [0.0])
            dews = hourly.get("dew_point_2m", [0.0])
            clouds = hourly.get("cloud_cover", [0])
            rain = hourly.get("precipitation_probability", [0])
            spread = round(float(temps[0]) - float(dews[0]), 2) if temps and dews else None
            payload = {
                "temp_c": temps[0] if temps else None,
                "dew_point_c": dews[0] if dews else None,
                "dew_spread_c": spread,
                "cloud_cover_pct": clouds[0] if clouds else None,
                "rain_prob_pct": rain[0] if rain else None,
                "dew_risk": "high" if (spread is not None and spread <= 2.0) else "low",
            }
            self._cache.set(key, payload, ttl_s=1800.0)
            return {**payload, "source": "live"}
        except Exception as exc:
            stale = self._cache.get(key, allow_stale=True)
            if stale is not None:
                return {**stale, "source": "stale_cache", "warning": str(exc)}
            return {"source": "unavailable", "error": str(exc)}

    async def get_aurora(self, *, force_refresh: bool = False) -> dict[str, Any]:
        key = "noaa_aurora_kp"
        if not force_refresh:
            hit = self._cache.get(key)
            if hit is not None:
                return {**hit, "source": "cache"}
        try:
            r = await self._http().get("https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json")
            r.raise_for_status()
            rows = r.json()
            if not isinstance(rows, list) or not rows:
                raise ValueError("Empty NOAA Kp response")
            latest = rows[-1]
            if isinstance(latest, dict):
                raw_kp = latest.get("Kp")
            elif isinstance(latest, list | tuple) and len(latest) >= 2:
                raw_kp = latest[1]
            else:
                raise ValueError(f"Unexpected NOAA Kp row: {latest!r}")
            if raw_kp is None:
                raise ValueError("Missing Kp value in NOAA response")
            kp = float(raw_kp)
            payload = {"kp": kp, "aurora_watch": kp >= 5.0}
            self._cache.set(key, payload, ttl_s=1800.0)
            return {**payload, "source": "live"}
        except Exception as exc:
            stale = self._cache.get(key, allow_stale=True)
            if stale is not None:
                return {**stale, "source": "stale_cache", "warning": str(exc)}
            return {"source": "unavailable", "error": str(exc)}

    async def plan_tonight_parallel(self, *, force_refresh: bool = False) -> dict[str, Any]:
        """Fan out weather/dew + aurora concurrently and return unified safety-aware summary."""
        weather, aurora = await asyncio.gather(
            self.get_weather_and_dew(force_refresh=force_refresh),
            self.get_aurora(force_refresh=force_refresh),
        )
        is_indoors = bool(self._state.load().get("is_indoors", False))
        rain_pct = weather.get("rain_prob_pct")
        weather_available = rain_pct is not None
        safe_to_observe = weather_available and float(rain_pct) < 50.0 and not is_indoors
        return ok(
            safe_to_observe=safe_to_observe,
            weather_available=weather_available,
            is_indoors=is_indoors,
            min_alt_deg=self._settings.min_alt_deg,
            zenith_limit_deg=self._settings.zenith_limit_deg,
            weather=weather,
            aurora=aurora,
        )
