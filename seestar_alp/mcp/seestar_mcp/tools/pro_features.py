"""Pro smart-telescope features inspired by Vespera, Unistellar, Celestron Origin & N.I.N.A./ASIAIR:
- set_scope_environment + dew_risk_forecast (indoor-aware dew-heater protection)
- check_transient_alerts (bright novae / supernovae / outbursting comets)
- plan_safe_alt_window (alt-az zenith "Dobson's hole" avoidance)
- reject_bad_subframes (non-destructive wind-trail / cloud / streak quality gate)
- annotate_astro_image (clean planetarium-style labeled postcard copy)
"""

from __future__ import annotations

import json
import math
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import ephem
import httpx
import numpy as np

from seestar_mcp._ext_common import (
    DISK_CACHE_MAX_AGE_S,
    S30_PLUS_TELE_FOV_DEG,
    cache_get,
    cache_set,
    disk_cache_get,
    disk_cache_set,
    get_observer_config,
    load_state,
    make_ephem_observer,
    save_state,
)
from seestar_mcp.safety import require_confirm
from seestar_mcp.tools.environment import get_weather_forecast_tool
from seestar_mcp.tools.system import set_heater_tool

# Small curated bright-DSO catalog for planetarium-style image annotation
_ANNOTATE_CATALOG: tuple[dict[str, Any], ...] = (
    {"name": "M31 Andromeda", "ra_h": 0.712, "dec_d": 41.269, "mag": 3.4, "kind": "galaxy"},
    {"name": "M32", "ra_h": 0.712, "dec_d": 40.865, "mag": 8.1, "kind": "galaxy"},
    {"name": "M110", "ra_h": 0.673, "dec_d": 41.685, "mag": 8.5, "kind": "galaxy"},
    {"name": "M42 Orion Nebula", "ra_h": 5.588, "dec_d": -5.391, "mag": 4.0, "kind": "nebula"},
    {"name": "M43 De Mairan", "ra_h": 5.592, "dec_d": -5.268, "mag": 9.0, "kind": "nebula"},
    {"name": "NGC 1977 Running Man", "ra_h": 5.590, "dec_d": -4.835, "mag": 7.0, "kind": "nebula"},
    {"name": "M45 Pleiades", "ra_h": 3.783, "dec_d": 24.117, "mag": 1.6, "kind": "cluster"},
    {"name": "M51 Whirlpool", "ra_h": 13.498, "dec_d": 47.195, "mag": 8.4, "kind": "galaxy"},
    {"name": "NGC 5195", "ra_h": 13.500, "dec_d": 47.266, "mag": 9.6, "kind": "galaxy"},
    {"name": "M8 Lagoon", "ra_h": 18.063, "dec_d": -24.387, "mag": 6.0, "kind": "nebula"},
    {"name": "M20 Trifid", "ra_h": 18.040, "dec_d": -23.030, "mag": 6.3, "kind": "nebula"},
    {"name": "M13 Hercules", "ra_h": 16.695, "dec_d": 36.461, "mag": 5.8, "kind": "cluster"},
    {"name": "NGC 7000 N. America", "ra_h": 20.988, "dec_d": 44.528, "mag": 4.0, "kind": "nebula"},
    {"name": "IC 5070 Pelican", "ra_h": 20.847, "dec_d": 44.367, "mag": 8.0, "kind": "nebula"},
    {"name": "NGC 2244 Rosette", "ra_h": 6.533, "dec_d": 4.950, "mag": 4.8, "kind": "nebula"},
    {"name": "M81 Bode's", "ra_h": 9.926, "dec_d": 69.065, "mag": 6.9, "kind": "galaxy"},
    {"name": "M82 Cigar", "ra_h": 9.931, "dec_d": 69.680, "mag": 8.4, "kind": "galaxy"},
)


async def set_scope_environment_tool(is_indoors: bool, note: str = "") -> dict[str, Any]:
    """Record whether the Seestar S30 Plus is currently indoors or outdoors (locks dew heater OFF indoors)."""
    state = load_state()
    state["scope_environment"] = {
        "is_indoors": bool(is_indoors),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "note": note.strip(),
    }
    save_state(state)
    return {"ok": True, "scope_environment": state["scope_environment"]}


async def dew_risk_forecast_tool(
    hours: int = 6,
    warn_spread_c: float = 3.0,
    auto_enable: bool = False,
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Forecast dew risk from Open-Meteo temp - dew_point spread (indoor-aware: never heats indoors)."""
    state = load_state()
    env = state.get("scope_environment") or {"is_indoors": True}
    is_indoors = bool(env.get("is_indoors", True))

    wx = await get_weather_forecast_tool(hours=max(1, min(24, int(hours))))
    if not wx.get("ok"):
        return {"ok": False, "error": f"Weather forecast unavailable: {wx.get('error')}"}

    slots: list[dict[str, Any]] = []
    first_risk: dict[str, Any] | None = None
    for row in (wx.get("hourly") or [])[:hours]:
        temp_c = float(row.get("temp_c", 10.0))
        dew_c = float(row.get("dew_point_c", 5.0))
        spread = round(temp_c - dew_c, 2)
        risk = "high" if spread <= 1.5 else ("moderate" if spread <= float(warn_spread_c) else "low")
        item = {"time": row.get("time"), "temp_c": temp_c, "dew_point_c": dew_c, "spread_c": spread, "risk": risk}
        slots.append(item)
        if first_risk is None and risk in {"high", "moderate"}:
            first_risk = item

    heater_action: dict[str, Any] = {"triggered": False, "reason": "forecast_only"}
    if auto_enable:
        if is_indoors:
            heater_action = {
                "triggered": False,
                "blocked_indoors": True,
                "reason": "Scope is marked INDOORS; dew heater kept OFF to save battery. Call set_scope_environment(is_indoors=false) when outside.",
            }
        else:
            gated = require_confirm(
                "dew_risk_forecast(auto_enable=true)",
                confirm,
                "Enabling the built-in dew heater draws extra battery; pass confirm=true.",
            )
            if gated:
                return gated
            if first_risk is not None:
                power = 90 if first_risk["risk"] == "high" else 55
                hres = await set_heater_tool(state=True, value=power, telescope_id=telescope_id)
                heater_action = {"triggered": True, "power": power, "result": hres}
            else:
                heater_action = {"triggered": False, "reason": "dew_risk_low"}

    return {
        "ok": True,
        "is_indoors": is_indoors,
        "weather_source": wx.get("source"),
        "warn_spread_c": float(warn_spread_c),
        "first_risk_window": first_risk,
        "prewarm_recommended": bool(not is_indoors and first_risk is not None),
        "heater_action": heater_action,
        "slots": slots,
        "recommendation": (
            "Scope is marked indoors — dew heater locked OFF."
            if is_indoors
            else (
                f"Dew risk ({first_risk['risk']}) starting around {first_risk['time']} (spread {first_risk['spread_c']}°C). Pre-warm dew heater 20 min early."
                if first_risk
                else "Low dew risk across the next few hours."
            )
        ),
    }


async def check_transient_alerts_tool(max_mag: float = 13.5, min_alt_deg: float = 15.0) -> dict[str, Any]:
    """Check bright astronomical transient alerts (novae/supernovae feed + bright MPC comets) visible tonight."""
    obs_cfg = get_observer_config()
    if not obs_cfg.get("configured"):
        return {"ok": False, "error": "Observer location not configured. Call set_observer_location first."}

    cache_key = "transient_alerts_feed"
    cached = cache_get(cache_key)
    if cached is not None:
        return {**cached, "source": "memory_cache"}

    obs = make_ephem_observer(datetime.now(timezone.utc), obs_cfg)
    alerts: list[dict[str, Any]] = []
    feed_source = "none"

    # Primary: Rochester Astronomy bright supernovae/novae RSS/page (lightweight text check)
    try:
        async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as client:
            resp = await client.get("https://www.rochesterastronomy.org/snimages/sndate.html")
        if resp.status_code == 200 and resp.text:
            import re
            feed_source = "rochester_supernovae_live"
            # Strip HTML tags cleanly and extract recent bright SN/AT/Nova alert lines
            plain_text = re.sub(r"<[^>]+>", " ", resp.text)
            for line in plain_text.splitlines():
                if "SN" in line or "AT" in line or "Nova" in line:
                    clean = " ".join(line.split())
                    if 16 < len(clean) < 180 and any(ch.isdigit() for ch in clean):
                        alerts.append({"kind": "transient_note", "summary": clean})
                if len(alerts) >= 6:
                    break
    except Exception:
        pass

    # Always supplement with visible bright comets from existing MPC 24h cache
    mpc_data, _ = disk_cache_get("mpc_comets_soft03", max_age_s=DISK_CACHE_MAX_AGE_S * 3)
    if isinstance(mpc_data, dict):
        mpc_items = mpc_data.get("comets") or mpc_data.get("items") or []
    elif isinstance(mpc_data, list):
        mpc_items = mpc_data
    else:
        mpc_items = []
    for c in mpc_items[:12]:
        if not isinstance(c, dict):
            continue
        try:
            mag = float(c.get("mag", 99.0))
            if mag <= float(max_mag):
                alerts.append(
                    {
                        "kind": "bright_comet",
                        "name": c.get("name"),
                        "mag": mag,
                        "alt_deg": c.get("alt_deg"),
                        "ra_hours": c.get("ra_hours"),
                        "dec_deg": c.get("dec_deg"),
                    }
                )
        except (TypeError, ValueError):
            continue

    result = {
        "ok": True,
        "source": feed_source if feed_source != "none" else "offline_mpc_fallback",
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "max_mag": float(max_mag),
        "min_alt_deg": float(min_alt_deg),
        "observer_lat": round(math.degrees(float(obs.lat)), 4),
        "alert_count": len(alerts),
        "alerts": alerts,
    }
    cache_set(cache_key, result, ttl_s=1800.0)
    disk_cache_set(cache_key, result)
    return result


async def plan_safe_alt_window_tool(
    ra_hours: float,
    dec_deg: float,
    date: str = "today",
    min_alt_deg: float = 20.0,
    zenith_limit_deg: float = 80.0,
    step_minutes: int = 10,
) -> dict[str, Any]:
    """Compute safe alt-az imaging windows avoiding both the low horizon and the zenith blind spot (>= 80°)."""
    obs_cfg = get_observer_config()
    if not obs_cfg.get("configured"):
        return {"ok": False, "error": "Observer location not configured. Call set_observer_location first."}

    if date.strip().lower() == "today":
        base_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    else:
        try:
            base_dt = datetime.strptime(date.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            return {"ok": False, "error": "date must be 'today' or YYYY-MM-DD"}

    body = ephem.FixedBody()
    body._ra = ephem.hours(str(float(ra_hours)))
    body._dec = ephem.degrees(str(float(dec_deg)))

    step = max(5, min(30, int(step_minutes)))
    safe_windows: list[dict[str, Any]] = []
    zenith_blocks: list[dict[str, Any]] = []
    cur_safe_start: datetime | None = None
    cur_zen_start: datetime | None = None
    peak_alt = -90.0

    for mins in range(0, 24 * 60, step):
        t = base_dt + timedelta(minutes=mins)
        obs = make_ephem_observer(t, obs_cfg)
        body.compute(obs)
        alt_d = math.degrees(float(body.alt))
        peak_alt = max(peak_alt, alt_d)
        is_safe = float(min_alt_deg) <= alt_d < float(zenith_limit_deg)
        is_zen = alt_d >= float(zenith_limit_deg)

        if is_safe and cur_safe_start is None:
            cur_safe_start = t
        elif not is_safe and cur_safe_start is not None:
            safe_windows.append({"start_utc": cur_safe_start.isoformat(), "end_utc": t.isoformat()})
            cur_safe_start = None

        if is_zen and cur_zen_start is None:
            cur_zen_start = t
        elif not is_zen and cur_zen_start is not None:
            zenith_blocks.append({"pause_utc": cur_zen_start.isoformat(), "resume_utc": t.isoformat()})
            cur_zen_start = None

    if cur_safe_start is not None:
        safe_windows.append({"start_utc": cur_safe_start.isoformat(), "end_utc": (base_dt + timedelta(hours=24)).isoformat()})
    if cur_zen_start is not None:
        zenith_blocks.append({"pause_utc": cur_zen_start.isoformat(), "resume_utc": (base_dt + timedelta(hours=24)).isoformat()})

    return {
        "ok": True,
        "ra_hours": float(ra_hours),
        "dec_deg": float(dec_deg),
        "peak_alt_deg": round(peak_alt, 1),
        "hits_zenith_hole": len(zenith_blocks) > 0,
        "zenith_limit_deg": float(zenith_limit_deg),
        "min_alt_deg": float(min_alt_deg),
        "safe_windows": safe_windows,
        "zenith_pause_windows": zenith_blocks,
    }


async def reject_bad_subframes_tool(
    frames_dir: str,
    min_sharpness_ratio: float = 0.55,
    max_line_streaks: int = 2,
    max_bg_brightness: float = 195.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Scan raw PNG/JPG subframes for wind trails, clouds, or satellite streaks; move bad ones to rejected/."""
    root = Path(frames_dir)
    if not root.exists():
        return {"ok": False, "error": f"frames_dir not found: {frames_dir}"}

    files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not files:
        return {"ok": False, "error": f"No PNG/JPG subframes found in {frames_dir}"}

    stats: list[dict[str, Any]] = []
    for fp in files:
        img = cv2.imread(str(fp))
        if img is None or img.size == 0:
            stats.append({"path": fp, "readable": False})
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_bg = float(np.mean(gray))
        edges = cv2.Canny(gray, 80, 180)
        min_len = max(40, int(min(gray.shape[:2]) * 0.35))
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=70, minLineLength=min_len, maxLineGap=10)
        n_lines = int(len(lines)) if lines is not None else 0
        stats.append({"path": fp, "readable": True, "sharpness": sharp, "mean_bg": mean_bg, "streaks": n_lines})

    valid_sharp = [s["sharpness"] for s in stats if s["readable"]]
    median_sharp = float(np.median(valid_sharp)) if valid_sharp else 0.0
    sharp_floor = median_sharp * float(min_sharpness_ratio)

    kept: list[str] = []
    rejected: list[dict[str, Any]] = []
    rej_dir = root / "rejected"

    for s in stats:
        reasons: list[str] = []
        if not s["readable"]:
            reasons.append("unreadable")
        else:
            if median_sharp > 0 and s["sharpness"] < sharp_floor:
                reasons.append(f"blur_or_wind_trail ({s['sharpness']:.1f} < {sharp_floor:.1f})")
            if s["streaks"] >= int(max_line_streaks):
                reasons.append(f"satellite_or_plane_streak ({s['streaks']})")
            if s["mean_bg"] > float(max_bg_brightness):
                reasons.append(f"cloud_or_bright_sky ({s['mean_bg']:.1f})")
        if reasons:
            dest = rej_dir / s["path"].name
            if not dry_run:
                rej_dir.mkdir(exist_ok=True)
                shutil.move(str(s["path"]), str(dest))
            rejected.append({"file": s["path"].name, "reasons": reasons, "moved_to": str(dest) if not dry_run else None})
        else:
            kept.append(s["path"].name)

    report = {
        "ok": True,
        "dry_run": dry_run,
        "median_sharpness": round(median_sharp, 2),
        "kept_count": len(kept),
        "rejected_count": len(rejected),
        "kept": kept,
        "rejected": rejected,
    }
    if not dry_run:
        (root / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


async def annotate_astro_image_tool(
    image_path: str,
    center_ra_hours: float,
    center_dec_deg: float,
    fov_deg: float = S30_PLUS_TELE_FOV_DEG,
    output_path: str = "",
) -> dict[str, Any]:
    """Create a clean planetarium-style *_annotated.jpg copy with labels for known objects in the FOV."""
    src = Path(image_path)
    if not src.exists():
        return {"ok": False, "error": f"Image not found: {image_path}"}
    img = cv2.imread(str(src))
    if img is None or img.size == 0:
        return {"ok": False, "error": f"Could not decode image: {image_path}"}

    h, w = img.shape[:2]
    px_per_deg = float(min(w, h)) / max(0.2, float(fov_deg))
    cos_dec = max(0.15, math.cos(math.radians(float(center_dec_deg))))

    out = img.copy()
    labels_drawn: list[dict[str, Any]] = []
    for obj in _ANNOTATE_CATALOG:
        dra_deg = ((float(obj["ra_h"]) - float(center_ra_hours) + 12.0) % 24.0 - 12.0) * 15.0 * cos_dec
        ddec_deg = float(obj["dec_d"]) - float(center_dec_deg)
        x = int(round(w / 2.0 - dra_deg * px_per_deg))
        y = int(round(h / 2.0 - ddec_deg * px_per_deg))
        if 10 <= x < w - 10 and 10 <= y < h - 10:
            cv2.circle(out, (x, y), 18, (140, 220, 255), 1, cv2.LINE_AA)
            label = f"{obj['name']} (mag {obj['mag']})"
            cv2.putText(out, label, (x + 22, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, label, (x + 22, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 240, 255), 1, cv2.LINE_AA)
            labels_drawn.append({"name": obj["name"], "mag": obj["mag"], "px": [x, y]})

    out_p = Path(output_path) if output_path else src.with_name(f"{src.stem}_annotated.jpg")
    cv2.imwrite(str(out_p), out, [cv2.IMWRITE_JPEG_QUALITY, 94])
    return {"ok": True, "input_path": str(src), "output_path": str(out_p), "labels_drawn": labels_drawn}


def register(mcp: Any) -> None:
    mcp.tool(name="set_scope_environment")(set_scope_environment_tool)
    mcp.tool(name="dew_risk_forecast")(dew_risk_forecast_tool)
    mcp.tool(name="check_transient_alerts")(check_transient_alerts_tool)
    mcp.tool(name="plan_safe_alt_window")(plan_safe_alt_window_tool)
    mcp.tool(name="reject_bad_subframes")(reject_bad_subframes_tool)
    mcp.tool(name="annotate_astro_image")(annotate_astro_image_tool)
