"""Built-in v2 plugin (Batch 2): 360° horizon mapper, meteors, comets, SGP4 satellites, aurora watch & transients."""

from __future__ import annotations

import asyncio
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from seestar_v2.context import AppContext
from seestar_v2.core import create_bundle, list_images, read_image
from seestar_v2.safety import ErrorCode, altaz_to_radec, err, gmst_deg, ok
from seestar_v2.safety.ephemeris import parse_dec_deg, parse_ra_hours

try:
    import cv2 as _cv2
    import numpy as _np
except ImportError:
    _cv2 = None
    _np = None

try:
    from sgp4.api import Satrec as _Satrec
    from sgp4.api import jday as _jday
except ImportError:
    _Satrec = None
    _jday = None

MPC_COMETS_URL = "https://www.minorplanetcenter.net/iau/Ephemerides/Comets/Soft03Cmt.txt"
ROCHESTER_TRANSIENTS_URL = "https://www.rochesterastronomy.org/snimages/sndate.html"

_METEOR_SHOWERS = [
    {"name": "Quadrantids", "start": (12, 28), "peak": (1, 3), "end": (1, 12), "zhr": 80},
    {"name": "Lyrids", "start": (4, 16), "peak": (4, 22), "end": (4, 25), "zhr": 18},
    {"name": "Eta Aquariids", "start": (4, 19), "peak": (5, 6), "end": (5, 28), "zhr": 50},
    {"name": "Perseids", "start": (7, 17), "peak": (8, 12), "end": (8, 24), "zhr": 100},
    {"name": "Draconids", "start": (10, 6), "peak": (10, 8), "end": (10, 10), "zhr": 10},
    {"name": "Orionids", "start": (10, 2), "peak": (10, 21), "end": (11, 7), "zhr": 20},
    {"name": "Leonids", "start": (11, 6), "peak": (11, 17), "end": (11, 30), "zhr": 15},
    {"name": "Geminids", "start": (12, 4), "peak": (12, 14), "end": (12, 17), "zhr": 120},
    {"name": "Ursids", "start": (12, 17), "peak": (12, 22), "end": (12, 26), "zhr": 10},
]


def is_in_date_window(md: tuple[int, int], start: tuple[int, int], end: tuple[int, int]) -> bool:
    """Inclusive (month, day) check supporting Dec -> Jan wrap-around windows."""
    if start <= end:
        return start <= md <= end
    return md >= start or md <= end


def _estimate_horizon_alt_deg(img: Any, fov_v_deg: float = 25.0) -> float:
    """Fast Canny-edge skyline elevation estimator for a wide-angle image."""
    gray = img if img.ndim == 2 else _cv2.cvtColor(img, _cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    edges = _cv2.Canny(gray, 50, 150)
    col_tops = []
    step = max(1, w // 32)
    for x in range(0, w, step):
        ys = _np.where(edges[:, x] > 0)[0]
        if ys.size:
            col_tops.append(float(ys[0]))
    if not col_tops:
        return 10.0
    median_y = float(_np.median(col_tops))
    frac_from_bottom = max(0.0, min(1.0, (h - median_y) / float(max(1, h))))
    return round(min(75.0, frac_from_bottom * fov_v_deg + 5.0), 1)


def _map_horizon_dir_sync(files: list[Path]) -> list[float]:
    with ThreadPoolExecutor(max_workers=4) as ex:
        imgs = [im for im in ex.map(read_image, files) if im is not None]
        if not imgs:
            return []
        return list(ex.map(_estimate_horizon_alt_deg, imgs))


def _strip_html(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip()


def _teme_to_altaz(r_km: tuple[float, float, float], dt: datetime, lat_deg: float, lon_deg: float, elev_m: float = 0.0) -> tuple[float, float, float]:
    """Convert satellite TEME ECI position (km) to topocentric (alt_deg, az_deg, range_km)."""
    theta = math.radians(gmst_deg(dt))
    ct, st = math.cos(theta), math.sin(theta)
    x_ecef = r_km[0] * ct + r_km[1] * st
    y_ecef = -r_km[0] * st + r_km[1] * ct
    z_ecef = r_km[2]

    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    re_km = 6378.137 + elev_m / 1000.0
    ox = re_km * math.cos(lat) * math.cos(lon)
    oy = re_km * math.cos(lat) * math.sin(lon)
    oz = re_km * math.sin(lat)

    dx, dy, dz = x_ecef - ox, y_ecef - oy, z_ecef - oz
    east = -math.sin(lon) * dx + math.cos(lon) * dy
    north = -math.sin(lat) * math.cos(lon) * dx - math.sin(lat) * math.sin(lon) * dy + math.cos(lat) * dz
    up = math.cos(lat) * math.cos(lon) * dx + math.cos(lat) * math.sin(lon) * dy + math.sin(lat) * dz

    rng = math.sqrt(east * east + north * north + up * up)
    alt = math.degrees(math.asin(max(-1.0, min(1.0, up / max(rng, 1e-6)))))
    az = (math.degrees(math.atan2(east, north)) + 360.0) % 360.0
    return alt, az, rng


def _propagate_instant(tle_lines: list[str], lat_deg: float, lon_deg: float, elev_m: float = 0.0) -> tuple[float, float, float] | None:
    if _Satrec is None or _jday is None or len(tle_lines) < 2:
        return None
    sat = _Satrec.twoline2rv(tle_lines[-2], tle_lines[-1])
    t = datetime.now(UTC)
    jd, fr = _jday(t.year, t.month, t.day, t.hour, t.minute, t.second + t.microsecond / 1e6)
    e, r, _v = sat.sgp4(jd, fr)
    if e != 0:
        return None
    return _teme_to_altaz(r, t, lat_deg, lon_deg, elev_m)


def _predict_passes_from_tle(
    tle_lines: list[str],
    lat_deg: float,
    lon_deg: float,
    elev_m: float = 0.0,
    hours: int = 24,
    min_alt_deg: float = 10.0,
) -> list[dict[str, Any]]:
    """Compute upcoming satellite passes using SGP4 over the next `hours` hours."""
    if _Satrec is None or _jday is None or len(tle_lines) < 2:
        return []
    line1, line2 = tle_lines[-2], tle_lines[-1]
    sat = _Satrec.twoline2rv(line1, line2)
    t0 = datetime.now(UTC)
    passes: list[dict[str, Any]] = []
    in_pass: dict[str, Any] | None = None
    steps = max(1, hours * 240)  # 15-second propagation steps so short LEO passes are never missed
    for s in range(steps):
        t = t0 + timedelta(seconds=s * 15)
        jd, fr = _jday(t.year, t.month, t.day, t.hour, t.minute, t.second + t.microsecond / 1e6)
        e, r, _v = sat.sgp4(jd, fr)
        if e != 0:
            continue
        alt, az, rng = _teme_to_altaz(r, t, lat_deg, lon_deg, elev_m)
        if alt >= min_alt_deg:
            if in_pass is None:
                in_pass = {
                    "rise_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "rise_az_deg": round(az, 1),
                    "max_alt_deg": round(alt, 1),
                    "culmination_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "min_range_km": round(rng, 1),
                    "set_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            else:
                in_pass["set_utc"] = t.strftime("%Y-%m-%dT%H:%M:%SZ")
                if alt > in_pass["max_alt_deg"]:
                    in_pass["max_alt_deg"] = round(alt, 1)
                    in_pass["culmination_utc"] = t.strftime("%Y-%m-%dT%H:%M:%SZ")
                    in_pass["min_range_km"] = round(rng, 1)
        elif in_pass is not None:
            passes.append(in_pass)
            in_pass = None
            if len(passes) >= 6:
                break
    if in_pass is not None and len(passes) < 6:
        passes.append(in_pass)
    return passes


def _parse_ra_dec_from_text(text: str) -> tuple[float, float] | None:
    """Extract decimal OR sexagesimal (compact or spaced) 'ra=..., dec=...' without truncation."""
    m_ra = re.search(r"\bra\s*=\s*(.+?)(?=\s+dec\s*=|[,;]|$)", text, flags=re.IGNORECASE)
    m_dec = re.search(r"\bdec\s*=\s*(.+?)(?=\s+ra\s*=|[,;]|$)", text, flags=re.IGNORECASE)
    if not m_ra or not m_dec:
        return None
    ra_h = parse_ra_hours(m_ra.group(1).strip())
    dec_d = parse_dec_deg(m_dec.group(1).strip())
    if ra_h is None or dec_d is None:
        return None
    return ra_h, dec_d


def register_plugin(mcp: Any, ctx: AppContext) -> None:
    """Register Batch 2 sky watch & ephemeris tools."""

    async def _fetch_tle(nid: int) -> tuple[list[str] | None, str]:
        cache_key = f"tle_{nid}"
        tle_lines = ctx.cache.get(cache_key)
        if tle_lines is not None:
            return tle_lines, "cache"
        url = f"https://celestrak.org/NORAD/elements/gp.php?CATNR={nid}&FORMAT=TLE"
        try:
            async with httpx.AsyncClient(timeout=4.0, follow_redirects=True) as client:
                r = await client.get(url)
                r.raise_for_status()
            lines = [ln.strip() for ln in r.text.splitlines() if ln.strip()]
            if len(lines) >= 2:
                tle_lines = lines[-3:] if len(lines) >= 3 else lines[-2:]
                ctx.cache.set(cache_key, tle_lines, ttl_s=21_600.0)
                return tle_lines, "celestrak_live"
            return None, "no_tle"
        except Exception:
            stale = ctx.cache.get(cache_key, allow_stale=True)
            return stale, ("stale_cache" if stale is not None else "offline_no_tle")

    @mcp.tool()
    async def horizon(
        action: str = "get",
        images_dir: str = "",
        confirm: bool = False,
    ) -> dict[str, Any]:
        """360° horizon mask: action='get' | 'map' (supports offline images_dir, parallel Canny edges)."""
        a = action.strip().lower()
        mask_path = ctx.settings.horizon_mask_path
        if a == "get":
            if not mask_path.exists():
                return ok(configured=False, points=[], path=str(mask_path))
            try:
                data = json.loads(mask_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                return err(ErrorCode.INVALID_INPUT, f"Corrupted horizon mask file: {exc}", path=str(mask_path))
            return ok(configured=True, mask=data, path=str(mask_path))
        if a == "map":
            if not images_dir:
                gated = ctx.guard.require_confirm("horizon.map", confirm)
                if gated:
                    return gated
                sw_res = await ctx.switch_view("wide")
                if not sw_res.get("ok"):
                    return sw_res
                ctx.arm_watchdog()
                return ok(action="map", status="wide_ready", note="Pass images_dir for offline parallel Canny mapping.")
            if _cv2 is None or _np is None:
                return err(ErrorCode.DEPENDENCY_MISSING, "opencv-python is required for horizon mapping.")
            src = Path(images_dir)
            if not src.exists():
                return err(ErrorCode.NOT_FOUND, f"images_dir not found: {src}")
            files = list_images(src)
            if not files:
                return err(ErrorCode.INVALID_INPUT, f"No images found in {src}.")
            alts = await asyncio.to_thread(_map_horizon_dir_sync, files)
            if not alts:
                return err(ErrorCode.INVALID_INPUT, f"No readable images found in {src}.")
            step_az = 360.0 / float(len(alts))
            points = [{"az_deg": round(i * step_az, 1), "min_alt_deg": alt} for i, alt in enumerate(alts)]
            payload = {"created_utc": datetime.now(UTC).isoformat(), "samples": len(points), "points": points}
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            mask_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            ctx.events.publish("horizon_updated", {"samples": len(points)})
            return ok(action="map", samples=len(points), path=str(mask_path), points=points)
        return err(ErrorCode.INVALID_INPUT, f"Unknown horizon action {action!r}.")

    @mcp.tool()
    async def comets(action: str = "list", name: str = "", confirm: bool = False) -> dict[str, Any]:
        """Comet tracking: action='list' (cached MPC feed) | 'track' (solar-safe goto when coords known + stack)."""
        a = action.strip().lower()
        if a == "list":
            cached = ctx.cache.get("mpc_comets")
            if cached is not None:
                return ok(source="cache", count=len(cached), comets=cached[:15])
            try:
                async with httpx.AsyncClient(timeout=8.0) as client:
                    r = await client.get(MPC_COMETS_URL)
                    r.raise_for_status()
                lines = [ln.strip() for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#")]
                items = [{"name": ln[:42].strip(), "raw": ln} for ln in lines[:30]]
                ctx.cache.set("mpc_comets", items, ttl_s=86_400.0)
                return ok(source="live", count=len(items), comets=items[:15])
            except Exception as exc:
                stale = ctx.cache.get("mpc_comets", allow_stale=True)
                if stale is not None:
                    return ok(source="stale_cache", count=len(stale), comets=stale[:15], warning=str(exc))
                return err(ErrorCode.DEVICE_OFFLINE, f"MPC comet feed unreachable: {exc}", retryable=True)
        if a == "track":
            gated = ctx.guard.require_confirm("comets.track", confirm)
            if gated:
                return gated
            target = name.strip()
            if not target:
                return err(ErrorCode.INVALID_INPUT, "Comet name (or 'Name ra=... dec=...') is required.")
            coords = _parse_ra_dec_from_text(target)
            if coords is None:
                return err(
                    ErrorCode.INVALID_INPUT,
                    f"No coordinates supplied for comet {target!r}; pass 'Name ra=<hours> dec=<deg>' so the scope can slew safely.",
                )
            solar = ctx.guard.check_solar_keepout(coords[0], coords[1])
            if solar:
                return solar
            ctx.arm_watchdog()

            async def _comet_job() -> dict[str, Any]:
                ctx.watchdog.heartbeat()
                goto_res = await ctx.driver.goto(target, coords[0], coords[1])
                if not goto_res.get("ok"):
                    raise RuntimeError(f"Comet goto failed: {goto_res.get('error', 'device_error')}")
                stack_res = await ctx.driver.start_stack(gain=100)
                if not stack_res.get("ok"):
                    raise RuntimeError(f"Comet stack failed: {stack_res.get('error', 'device_error')}")
                return {"comet": target, "slewed": True, "stack_started": True}

            job = ctx.jobs.start(f"comet_{target}", _comet_job)
            return ok(
                action="track",
                comet=target,
                slews_to_coords=True,
                status="armed",
                job_id=job["job_id"],
            )
        return err(ErrorCode.INVALID_INPUT, f"Unknown comets action {action!r}.")

    @mcp.tool()
    async def satellites(action: str = "passes", norad_id: int = 25544, confirm: bool = False) -> dict[str, Any]:
        """Satellites: action='passes' (SGP4 + CelesTrak TLE cache) | 'track' (solar-safe SGP4 loop; default ISS 25544)."""
        a = action.strip().lower()
        bad_id = ctx.guard.check_finite("norad_id", norad_id, min_v=1, max_v=999_999, int_only=True)
        if bad_id:
            return bad_id
        nid = int(norad_id)
        if a == "passes":
            obs = ctx.state.load().get("observer", {})
            lat, lon = float(obs.get("lat", 0.0)), float(obs.get("lon", 0.0))
            elev = float(obs.get("elevation_m", 0.0))
            tle_lines, source = await _fetch_tle(nid)
            passes = (
                _predict_passes_from_tle(tle_lines, lat, lon, elev)
                if tle_lines is not None and _Satrec is not None
                else []
            )
            return ok(
                norad_id=nid,
                observer=obs,
                source=source,
                sgp4_installed=_Satrec is not None,
                pass_count=len(passes),
                passes=passes,
            )
        if a == "track":
            gated = ctx.guard.require_confirm("satellites.track", confirm)
            if gated:
                return gated
            sw_res = await ctx.switch_view("wide")
            if not sw_res.get("ok"):
                return sw_res
            ctx.arm_watchdog()
            obs = ctx.state.load().get("observer", {})
            lat, lon = float(obs.get("lat", 0.0)), float(obs.get("lon", 0.0))
            elev = float(obs.get("elevation_m", 0.0))
            tle_lines, source = await _fetch_tle(nid)

            async def _sat_job() -> dict[str, Any]:
                is_mock = getattr(ctx.driver, "name", "") == "mock"
                max_steps = 2 if is_mock else 180
                min_slew_interval_s = 0.0 if is_mock else 15.0
                min_sep_deg = 2.0
                slews = 0
                slew_errors = 0
                frames = 0
                blocked_solar = False
                last_slew_t = -1e9
                last_radec: tuple[float, float] | None = None
                for _ in range(max_steps):
                    ctx.watchdog.heartbeat()
                    now_t = asyncio.get_running_loop().time()
                    if tle_lines is not None and (now_t - last_slew_t) >= min_slew_interval_s:
                        pos = _propagate_instant(tle_lines, lat, lon, elev)
                        if pos is not None and pos[0] >= 10.0:
                            ra_h, dec_d = altaz_to_radec(pos[0], pos[1], lat, lon)
                            moved_enough = last_radec is None or math.hypot(
                                (ra_h - last_radec[0]) * 15.0 * math.cos(math.radians(dec_d)),
                                dec_d - last_radec[1],
                            ) >= min_sep_deg
                            if moved_enough:
                                if ctx.guard.check_solar_keepout(ra_h, dec_d) is None:
                                    g_res = await ctx.driver.goto(f"NORAD-{nid}", ra_h, dec_d)
                                    last_slew_t = now_t
                                    if g_res.get("ok"):
                                        slews += 1
                                        last_radec = (ra_h, dec_d)
                                    else:
                                        slew_errors += 1
                                else:
                                    blocked_solar = True
                                    break
                    pkt = await ctx.stream.pull_once()
                    if pkt is not None:
                        frames += 1
                    await asyncio.sleep(0.02 if is_mock else 1.0)
                return {
                    "norad_id": nid,
                    "tle_source": source,
                    "slews": slews,
                    "slew_errors": slew_errors,
                    "frames": frames,
                    "blocked_solar": blocked_solar,
                }

            job = ctx.jobs.start(f"sat_track_{nid}", _sat_job)
            return ok(
                action="track",
                norad_id=nid,
                tle_source=source,
                status="armed",
                job_id=job["job_id"],
                active_camera="wide",
            )
        return err(ErrorCode.INVALID_INPUT, f"Unknown satellites action {action!r}.")

    @mcp.tool()
    async def aurora_watch(action: str = "check", kp_threshold: float = 5.0, confirm: bool = False) -> dict[str, Any]:
        """Aurora watch: action='check' (live NOAA Kp) | 'start' (wide-angle cancellable watch loop with auto-capture)."""
        a = action.strip().lower()
        bad_kp = ctx.guard.check_finite("kp_threshold", kp_threshold, min_v=0.0, max_v=9.0)
        if bad_kp:
            return bad_kp
        thresh = float(kp_threshold)
        if a == "check":
            data = await ctx.sky.get_aurora()
            kp = float(data.get("kp", 0.0) or 0.0)
            return ok(**data, triggered=kp >= thresh, kp_threshold=thresh)
        if a == "start":
            gated = ctx.guard.require_confirm("aurora_watch.start", confirm)
            if gated:
                return gated
            sw_res = await ctx.switch_view("wide")
            if not sw_res.get("ok"):
                return sw_res
            ctx.arm_watchdog()

            async def _aurora_loop() -> dict[str, Any]:
                is_mock = getattr(ctx.driver, "name", "") == "mock"
                max_polls = 2 if is_mock else 120
                polls = 0
                captures = 0
                last_kp = 0.0
                for _ in range(max_polls):
                    ctx.watchdog.heartbeat()
                    data = await ctx.sky.get_aurora(force_refresh=(polls > 0 and not is_mock))
                    last_kp = float(data.get("kp", 0.0) or 0.0)
                    polls += 1
                    if last_kp >= thresh:
                        ctx.events.publish("aurora_triggered", {"kp": last_kp, "threshold": thresh})
                        pkt = await ctx.stream.pull_once()
                        if pkt is not None:
                            bundle = create_bundle(ctx.settings.unsorted_dir, "aurora", {"kp": last_kp, "category": "aurora"})
                            fp = bundle / "aurora_wide.jpg"
                            fp.write_bytes(pkt.jpeg)
                            captures += 1
                            ctx.events.publish("capture_saved", {"path": str(fp), "category": "aurora"})
                    if is_mock:
                        await asyncio.sleep(0.02)
                    else:
                        # Sleep in short chunks so the watchdog heartbeat stays fresh and cancel is responsive
                        for _ in range(30):
                            await asyncio.sleep(10.0)
                            ctx.watchdog.heartbeat()
                return {"polls": polls, "last_kp": last_kp, "captures": captures, "triggered": last_kp >= thresh}

            job = ctx.jobs.start("aurora_watch", _aurora_loop)
            return ok(action="start", status="armed", job_id=job["job_id"], kp_threshold=thresh, active_camera="wide")
        return err(ErrorCode.INVALID_INPUT, f"Unknown aurora_watch action {action!r}.")
