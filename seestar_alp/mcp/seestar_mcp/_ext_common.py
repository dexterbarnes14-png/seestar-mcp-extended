"""Shared helpers for extended Seestar S30 Plus MCP modules.

Provides:
- Persistent local state (observer location, focus presets, dual-camera offset)
- Solar keep-out cone check (hard safety gate using ephem)
- Alt/Az <-> RA/Dec conversion using observer lat/lon/elev
- Lightweight Alpaca HTTP / RPC action helper
- Real seestar_alp imaging port (7556) snapshot + continuous MJPEG streaming
- Simple TTL cache (prevents rate limits on ADS-B / CelesTrak)
- In-process background job runner for long captures/tracking loops
- S30 Plus optical constants and default media output directory
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import ephem
import httpx

# S30 Plus optical constants (degrees / pixels)
S30_PLUS_TELE_FOV_DEG = 3.0
S30_PLUS_WIDE_FOV_DEG = 43.5
S30_PLUS_RESOLUTION = (1440, 2560)  # (width, height) vertical native

DEFAULT_SOLAR_KEEPOUT_DEG = 15.0
DEFAULT_MIN_ALT_DEG = 5.0

STATE_PATH = Path.home() / ".config" / "seestar_mcp" / "state.json"
CACHE_DIR = Path.home() / ".config" / "seestar_mcp" / "cache"
DEFAULT_MEDIA_DIR = Path.home() / "Pictures" / "Seestar_MCP"
DISK_CACHE_MAX_AGE_S = 86400.0  # 24 hours offline fallback

# Lightweight in-memory TTL cache: key -> (expires_monotonic, value)
_TTL_CACHE: dict[str, tuple[float, Any]] = {}

# In-process background jobs for long-running tools
_JOBS: dict[str, dict[str, Any]] = {}
_JOB_TASKS: dict[str, asyncio.Task[Any]] = {}


# Fast-fail circuit breaker for unreachable device/imaging servers (avoids stacked 2s TCP waits)
_DOWN_UNTIL: dict[str, float] = {}
_DOWN_COOLDOWN_S = 10.0


def _server_down_err(server_key: str) -> str | None:
    until = _DOWN_UNTIL.get(server_key, 0.0)
    if time.monotonic() < until:
        return f"Server '{server_key}' recently unreachable (fast-fail circuit breaker active)"
    return None


def _mark_server_down(server_key: str) -> None:
    _DOWN_UNTIL[server_key] = time.monotonic() + _DOWN_COOLDOWN_S


def _mark_server_up(server_key: str) -> None:
    _DOWN_UNTIL.pop(server_key, None)


def cache_get(key: str) -> Any | None:
    entry = _TTL_CACHE.get(key)
    if not entry:
        return None
    expires_at, value = entry
    if time.monotonic() > expires_at:
        _TTL_CACHE.pop(key, None)
        return None
    return value


def cache_set(key: str, value: Any, ttl_s: float) -> None:
    _TTL_CACHE[key] = (time.monotonic() + max(0.5, float(ttl_s)), value)


def _disk_cache_path(key: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in key)
    return CACHE_DIR / f"{safe}.json"


def disk_cache_set(key: str, value: Any) -> None:
    """Persist JSON data to disk with UTC timestamp for 24-hour offline resilience."""
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "saved_epoch": time.time(),
            "saved_utc": datetime.now(timezone.utc).isoformat(),
            "data": value,
        }
        _disk_cache_path(key).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    except OSError:
        pass


def disk_cache_get(
    key: str,
    max_age_s: float = DISK_CACHE_MAX_AGE_S,
) -> tuple[Any | None, dict[str, Any]]:
    """Load persisted JSON cache if within max_age_s (default 24h). Returns (data, meta)."""
    path = _disk_cache_path(key)
    if not path.exists():
        return None, {"hit": False}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        saved_epoch = float(raw.get("saved_epoch", 0.0))
        age_s = max(0.0, time.time() - saved_epoch)
        meta = {
            "hit": age_s <= max_age_s,
            "saved_utc": raw.get("saved_utc"),
            "age_minutes": round(age_s / 60.0, 1),
            "expired": age_s > max_age_s,
        }
        if age_s <= max_age_s:
            return raw.get("data"), meta
        return None, meta
    except (OSError, json.JSONDecodeError, ValueError):
        return None, {"hit": False}


def start_background_job(
    name: str,
    coro_factory: Callable[[], Awaitable[dict[str, Any]]],
    total_steps: int = 1,
    eta_hint_s: float = 0.0,
) -> dict[str, Any]:
    """Launch a long-running coroutine as a background task with live progress & ETA tracking."""
    job_id = f"{name}_{uuid.uuid4().hex[:8]}"
    record: dict[str, Any] = {
        "job_id": job_id,
        "name": name,
        "status": "running",
        "started_epoch": time.time(),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "finished_utc": None,
        "completed_steps": 0,
        "total_steps": max(1, int(total_steps)),
        "current_step": "starting",
        "eta_hint_s": float(eta_hint_s),
        "result": None,
        "error": None,
    }
    _JOBS[job_id] = record

    async def _runner() -> None:
        try:
            res = await coro_factory()
            record["status"] = "completed" if res.get("ok", True) else "failed"
            record["completed_steps"] = record["total_steps"]
            record["current_step"] = "done" if record["status"] == "completed" else "failed"
            record["result"] = res
        except asyncio.CancelledError:
            record["status"] = "cancelled"
            record["current_step"] = "cancelled"
        except Exception as exc:
            record["status"] = "failed"
            record["current_step"] = "error"
            record["error"] = str(exc)
        finally:
            record["finished_utc"] = datetime.now(timezone.utc).isoformat()
            _JOB_TASKS.pop(job_id, None)

    _JOB_TASKS[job_id] = asyncio.create_task(_runner())
    return {"ok": True, "background": True, "job_id": job_id, "status": "running"}


def update_job_progress(
    job_id: str,
    completed_steps: int | None = None,
    total_steps: int | None = None,
    current_step: str = "",
) -> None:
    record = _JOBS.get(job_id)
    if not record:
        return
    if completed_steps is not None:
        record["completed_steps"] = max(0, int(completed_steps))
    if total_steps is not None:
        record["total_steps"] = max(1, int(total_steps))
    if current_step:
        record["current_step"] = current_step


def cancel_job(job_id: str) -> dict[str, Any]:
    """Cancel a running background job cleanly."""
    record = _JOBS.get(job_id)
    if not record:
        return {"ok": False, "error": f"Unknown job_id '{job_id}'"}
    task = _JOB_TASKS.get(job_id)
    if task is None or task.done():
        return {"ok": False, "error": f"Job '{job_id}' is not running (status={record['status']})"}
    task.cancel()
    record["status"] = "cancelling"
    record["current_step"] = "cancelling"
    return {"ok": True, "job_id": job_id, "status": "cancelling"}


def _format_progress(record: dict[str, Any]) -> dict[str, Any]:
    elapsed_s = max(0.0, time.time() - float(record.get("started_epoch", time.time())))
    done = int(record.get("completed_steps", 0))
    total = max(1, int(record.get("total_steps", 1)))
    remaining = max(0, total - done)
    pct = round(min(100.0, (done / total) * 100.0), 1)
    if record["status"] in {"completed", "failed", "cancelled"}:
        eta_s: float | None = 0.0
    elif done > 0 and elapsed_s > 0:
        eta_s = round((elapsed_s / done) * remaining, 1)
    elif float(record.get("eta_hint_s", 0.0)) > 0:
        eta_s = round(max(0.0, float(record["eta_hint_s"]) - elapsed_s), 1)
    else:
        eta_s = None
    return {
        "job_id": record["job_id"],
        "name": record["name"],
        "status": record["status"],
        "percent_done": pct,
        "completed_steps": done,
        "remaining_steps": remaining,
        "total_steps": total,
        "current_step": record.get("current_step", ""),
        "elapsed_s": round(elapsed_s, 1),
        "predicted_remaining_s": eta_s,
    }


def get_job_progress(job_id: str = "") -> dict[str, Any]:
    """Return % done, completed vs remaining steps, elapsed time, and predicted ETA."""
    if job_id:
        record = _JOBS.get(job_id)
        if not record:
            return {"ok": False, "error": f"Unknown job_id '{job_id}'"}
        return {"ok": True, "progress": _format_progress(record)}
    items = [_format_progress(r) for r in _JOBS.values()]
    running = sum(1 for i in items if i["status"] == "running")
    return {"ok": True, "running_count": running, "total_jobs": len(items), "jobs": items}


def get_job_status(job_id: str) -> dict[str, Any]:
    record = _JOBS.get(job_id)
    if not record:
        return {"ok": False, "error": f"Unknown job_id '{job_id}'"}
    return {"ok": True, "job": record}


def list_jobs() -> dict[str, Any]:
    return {"ok": True, "count": len(_JOBS), "jobs": list(_JOBS.values())}


def base_url() -> str:
    """Resolve the running seestar_alp device server URL (default port 5555)."""
    url = os.environ.get("SEESTAR_BASE_URL")
    if url:
        return url.rstrip("/")
    host = os.environ.get("SSALP_HOST", "localhost")
    port = os.environ.get("SSALP_PORT", "5555")
    return f"http://{host}:{port}"


def imaging_base_url() -> str:
    """Resolve the seestar_alp imaging server URL (default imgport = 7556)."""
    url = os.environ.get("SEESTAR_IMAGING_URL")
    if url:
        return url.rstrip("/")
    host = os.environ.get("SSALP_HOST", "localhost")
    port = os.environ.get("SEESTAR_IMAGING_PORT", "7556")
    return f"http://{host}:{port}"


def load_state() -> dict[str, Any]:
    """Load persisted MCP extension state (observer, focus presets, calibration, date auto-switch)."""
    default: dict[str, Any] = {
        "observer": {
            "lat": float(os.environ.get("SEESTAR_LAT", "0.0")),
            "lon": float(os.environ.get("SEESTAR_LON", "0.0")),
            "elevation_m": float(os.environ.get("SEESTAR_ELEV_M", "0.0")),
            "timezone": os.environ.get("SEESTAR_TZ", "UTC"),
            "configured": bool(
                os.environ.get("SEESTAR_LAT") and os.environ.get("SEESTAR_LON")
            ),
        },
        "seestar_ip": os.environ.get("SEESTAR_IP", ""),
        "focus_presets": {},
        "dual_camera_offset": {
            "dx": 0.0,
            "dy": 0.0,
            "rotation_deg": 0.0,
            "calibrated": False,
        },
        "solar_keepout_deg": DEFAULT_SOLAR_KEEPOUT_DEG,
        "min_alt_deg": DEFAULT_MIN_ALT_DEG,
    }
    if not STATE_PATH.exists():
        return default
    try:
        data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        for key, val in default.items():
            if key not in data:
                data[key] = val
            elif isinstance(val, dict) and isinstance(data[key], dict):
                for sub_k, sub_v in val.items():
                    data[key].setdefault(sub_k, sub_v)

        # Optional date-based location profile switch
        auto = data.get("auto_switch")
        profiles = data.get("location_profiles", {})
        if isinstance(auto, dict) and not auto.get("applied"):
            switch_date = str(auto.get("date", ""))
            target_profile = str(auto.get("target_profile", ""))
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if switch_date and today >= switch_date and target_profile in profiles:
                prof = profiles[target_profile]
                data["observer"] = {
                    "lat": float(prof["lat"]),
                    "lon": float(prof["lon"]),
                    "elevation_m": float(prof.get("elevation_m", 0.0)),
                    "timezone": str(prof.get("timezone", "UTC")),
                    "configured": True,
                }
                data["location_label"] = target_profile
                auto["applied"] = True
                auto["applied_utc"] = datetime.now(timezone.utc).isoformat()
                save_state(data)
        return data
    except (OSError, json.JSONDecodeError):
        return default


def save_state(state: dict[str, Any]) -> None:
    """Persist MCP extension state."""
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def get_observer_config() -> dict[str, Any]:
    """Return observer location dict."""
    return load_state()["observer"]


def ensure_media_dir(dest_dir: str = "", subdir: str = "") -> Path:
    """Create and return an output directory for captures/videos/reports."""
    root = Path(dest_dir) if dest_dir else DEFAULT_MEDIA_DIR
    if subdir:
        root = root / subdir
    root.mkdir(parents=True, exist_ok=True)
    return root


def timestamp_slug() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def make_ephem_observer(
    when: datetime | None = None,
    observer_cfg: dict[str, Any] | None = None,
) -> ephem.Observer:
    cfg = observer_cfg or get_observer_config()
    obs = ephem.Observer()
    obs.lat = str(cfg["lat"])
    obs.lon = str(cfg["lon"])
    obs.elevation = float(cfg.get("elevation_m", 0.0))
    obs.date = when or datetime.now(timezone.utc)
    return obs


def angular_separation_deg(
    alt1_deg: float, az1_deg: float, alt2_deg: float, az2_deg: float
) -> float:
    """Great-circle angular distance between two Alt/Az coordinates in degrees."""
    a1, z1 = math.radians(alt1_deg), math.radians(az1_deg)
    a2, z2 = math.radians(alt2_deg), math.radians(az2_deg)
    cos_sep = math.sin(a1) * math.sin(a2) + math.cos(a1) * math.cos(a2) * math.cos(
        z1 - z2
    )
    cos_sep = max(-1.0, min(1.0, cos_sep))
    return math.degrees(math.acos(cos_sep))


def sun_altaz_deg(when: datetime | None = None) -> tuple[float, float]:
    """Return current (alt_deg, az_deg) of the Sun for the configured observer."""
    obs = make_ephem_observer(when)
    sun = ephem.Sun()
    sun.compute(obs)
    return math.degrees(float(sun.alt)), math.degrees(float(sun.az))


def check_solar_safety(
    alt_deg: float,
    az_deg: float,
    solar_filter_confirmed: bool = False,
    keepout_deg: float | None = None,
) -> dict[str, Any] | None:
    """Return a refusal dict if (alt_deg, az_deg) is inside the solar keep-out cone."""
    state = load_state()
    if not state["observer"].get("configured"):
        return {
            "ok": False,
            "error": (
                "Observer location not configured; cannot verify solar keep-out cone. "
                "Call set_observer_location(lat, lon, elevation_m) first."
            ),
            "requires_observer_location": True,
        }
    cone = (
        float(keepout_deg)
        if keepout_deg is not None
        else float(state.get("solar_keepout_deg", DEFAULT_SOLAR_KEEPOUT_DEG))
    )
    sun_alt, sun_az = sun_altaz_deg()
    if sun_alt < -2.0:
        return None  # Sun is below horizon
    sep = angular_separation_deg(alt_deg, az_deg, sun_alt, sun_az)
    if sep < cone and not solar_filter_confirmed:
        return {
            "ok": False,
            "error": (
                f"Blocked by solar safety keep-out cone: target is {sep:.1f}° from the Sun "
                f"(minimum safe angle: {cone:.1f}°). Attach the magnetic solar filter and "
                f"pass solar_filter_confirmed=true to override."
            ),
            "sun_alt_deg": round(sun_alt, 2),
            "sun_az_deg": round(sun_az, 2),
            "solar_separation_deg": round(sep, 2),
            "requires_solar_filter": True,
        }
    return None


def altaz_to_radec_hours_deg(
    alt_deg: float,
    az_deg: float,
    when: datetime | None = None,
) -> tuple[float, float]:
    """Convert local Alt/Az (deg) to (RA hours, Dec deg) for the configured observer."""
    obs = make_ephem_observer(when)
    ra_rad, dec_rad = obs.radec_of(math.radians(az_deg), math.radians(alt_deg))
    ra_hours = (math.degrees(float(ra_rad)) / 15.0) % 24.0
    dec_deg = math.degrees(float(dec_rad))
    return ra_hours, dec_deg


async def alpaca_put_action(
    action: str,
    parameters: dict[str, Any] | None = None,
    telescope_id: int = 1,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Invoke a seestar_alp Alpaca telescope Action endpoint (with fast-fail circuit breaker)."""
    root = base_url()
    down = _server_down_err(root)
    if down:
        return {"ok": False, "error": down, "connection_error": True}

    url = f"{root}/api/v1/telescope/{telescope_id}/action"
    payload = {
        "Action": action,
        "Parameters": json.dumps(parameters or {}),
        "ClientID": 1,
        "ClientTransactionID": 1,
    }
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.put(url, data=payload)
            resp.raise_for_status()
            _mark_server_up(root)
            data = resp.json()
            if data.get("ErrorNumber", 0) != 0:
                return {
                    "ok": False,
                    "error": data.get("ErrorMessage") or f"Alpaca error {data.get('ErrorNumber')}",
                    "raw": data,
                }
            return {"ok": True, "value": data.get("Value"), "raw": data}
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        _mark_server_down(root)
        return {"ok": False, "error": str(exc), "connection_error": True}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


async def alpaca_method(
    method: str,
    params: dict[str, Any] | list[Any] | None = None,
    telescope_id: int = 1,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Call a raw Seestar RPC method via seestar_alp's ``method_sync`` action."""
    body: dict[str, Any] = {"method": method}
    if params is not None:
        body["params"] = params
    return await alpaca_put_action("method_sync", body, telescope_id=telescope_id, timeout=timeout)


async def iter_mjpeg_frames(
    telescope_id: int = 1,
    max_frames: int | None = None,
    timeout_s: float = 30.0,
) -> AsyncIterator[bytes]:
    """Stream individual JPEG frames from seestar_alp's MJPEG endpoint (/{dev_num}/vid on port 7556)."""
    url = f"{imaging_base_url()}/{telescope_id}/vid"
    yielded = 0
    buf = bytearray()
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, read=timeout_s)) as client:
        async with client.stream("GET", url) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_bytes(chunk_size=16384):
                buf.extend(chunk)
                while True:
                    start = buf.find(b"\xff\xd8")
                    if start == -1:
                        if len(buf) > 4:
                            del buf[:-2]
                        break
                    end = buf.find(b"\xff\xd9", start + 2)
                    if end == -1:
                        if start > 0:
                            del buf[:start]
                        break
                    frame = bytes(buf[start : end + 2])
                    del buf[: end + 2]
                    yield frame
                    yielded += 1
                    if max_frames is not None and yielded >= max_frames:
                        return


async def fetch_live_stream_jpeg(
    telescope_id: int = 1,
    timeout: float = 10.0,
) -> tuple[bytes | None, str | None]:
    """Fetch a single JPEG frame from seestar_alp's real imaging server (port 7556).

    1. Tries ``/{telescope_id}/snapshot.jpg`` (fast, cached by root_app.py)
    2. Falls back to grabbing 1 frame from the live MJPEG stream ``/{telescope_id}/vid``
       (skipped immediately on ConnectError/ConnectTimeout via circuit breaker).
    """
    img_root = imaging_base_url()
    down = _server_down_err(img_root)
    if down:
        return None, down

    snap_url = f"{img_root}/{telescope_id}/snapshot.jpg"
    last_err = "No live frame endpoint responded"
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            resp = await client.get(snap_url)
            _mark_server_up(img_root)
            if resp.status_code == 200 and resp.content[:2] == b"\xff\xd8":
                return resp.content, None
            last_err = f"{snap_url} returned HTTP {resp.status_code}"
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            _mark_server_down(img_root)
            return None, f"{snap_url}: {exc}"
        except Exception as exc:
            last_err = f"{snap_url}: {exc}"

    try:
        async for frame in iter_mjpeg_frames(telescope_id=telescope_id, max_frames=1, timeout_s=timeout):
            _mark_server_up(img_root)
            return frame, None
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        _mark_server_down(img_root)
        last_err = f"{last_err}; mjpeg /vid connect failed: {exc}"
    except Exception as exc:
        last_err = f"{last_err}; mjpeg /vid fallback failed: {exc}"
    return None, last_err


def haversine_bearing_alt_deg(
    obs_lat: float,
    obs_lon: float,
    obs_alt_m: float,
    tgt_lat: float,
    tgt_lon: float,
    tgt_alt_m: float,
) -> tuple[float, float, float]:
    """Return (azimuth_deg, elevation_deg, slant_distance_km) from observer to target."""
    earth_r_m = 6_371_000.0
    lat1, lon1 = math.radians(obs_lat), math.radians(obs_lon)
    lat2, lon2 = math.radians(tgt_lat), math.radians(tgt_lon)
    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    horiz_m = earth_r_m * c

    y = math.sin(dlon) * math.cos(lat2)
    x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    az_deg = (math.degrees(math.atan2(y, x)) + 360.0) % 360.0

    # Account for Earth curvature drop over horizontal distance
    drop_m = (horiz_m ** 2) / (2.0 * earth_r_m)
    d_alt = (tgt_alt_m - obs_alt_m) - drop_m
    alt_deg = math.degrees(math.atan2(d_alt, max(1.0, horiz_m)))
    slant_km = math.hypot(horiz_m, d_alt) / 1000.0
    return az_deg, alt_deg, slant_km
