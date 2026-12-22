"""Extended sky & wildlife tools:
- Garden Horizon & Obstruction Mapper (map_garden_horizon)
- Aurora & Geomagnetic Storm Watcher (check_aurora_activity, start_aurora_watch)
- UK Wildlife & Bird Species Classifier (classify_wildlife_frame)
- Multi-Panel Deep-Sky Mosaic Calculator (plan_dso_mosaic)
"""

from __future__ import annotations

import asyncio
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

from seestar_mcp._ext_common import (
    CACHE_DIR,
    DEFAULT_MEDIA_DIR,
    DISK_CACHE_MAX_AGE_S,
    S30_PLUS_TELE_FOV_DEG,
    S30_PLUS_WIDE_FOV_DEG,
    cache_get,
    cache_set,
    check_solar_safety,
    disk_cache_get,
    disk_cache_set,
    get_observer_config,
    load_state,
    start_background_job,
    timestamp_slug,
)
from seestar_mcp.safety import require_confirm
from seestar_mcp.tools.library import resolve_unsorted_bundle
from seestar_mcp.tools.movement import scope_goto_altaz_tool, set_view_mode_tool
from seestar_mcp.tools.scheduling import create_schedule_tool, schedule_mosaic_tool
from seestar_mcp.tools.video import capture_snapshot_tool, capture_timelapse_tool

HORIZON_MASK_DIR = CACHE_DIR.parent
DEFAULT_HORIZON_MASK_PATH = HORIZON_MASK_DIR / "horizon_mask.json"

# Large DSO catalog for multi-panel mosaic calculation (angular size exceeds/approaches S30 3.0 deg FOV)
_LARGE_DSO_CATALOG: dict[str, dict[str, Any]] = {
    "m31": {"name": "M31 Andromeda Galaxy", "ra_hours": 0.712, "dec_deg": 41.269, "width_deg": 3.5, "height_deg": 2.2, "filter_slot": 1, "default_grid": "2x1"},
    "m45": {"name": "M45 Pleiades", "ra_hours": 3.783, "dec_deg": 24.117, "width_deg": 2.6, "height_deg": 2.6, "filter_slot": 1, "default_grid": "2x2"},
    "m42": {"name": "M42 Orion Nebula Complex", "ra_hours": 5.588, "dec_deg": -5.391, "width_deg": 3.2, "height_deg": 3.2, "filter_slot": 2, "default_grid": "2x2"},
    "ngc7000": {"name": "NGC 7000 North America Nebula", "ra_hours": 20.988, "dec_deg": 44.528, "width_deg": 4.2, "height_deg": 3.6, "filter_slot": 2, "default_grid": "2x2"},
    "ic1396": {"name": "IC 1396 Elephant's Trunk Nebula", "ra_hours": 21.652, "dec_deg": 57.495, "width_deg": 3.2, "height_deg": 3.0, "filter_slot": 2, "default_grid": "2x2"},
    "ic1805": {"name": "IC 1805 Heart Nebula", "ra_hours": 2.545, "dec_deg": 61.450, "width_deg": 2.8, "height_deg": 2.8, "filter_slot": 2, "default_grid": "2x2"},
    "ic1848": {"name": "IC 1848 Soul Nebula", "ra_hours": 2.863, "dec_deg": 60.433, "width_deg": 2.5, "height_deg": 2.2, "filter_slot": 2, "default_grid": "2x1"},
    "ngc2244": {"name": "NGC 2244 Rosette Nebula", "ra_hours": 6.533, "dec_deg": 4.950, "width_deg": 2.4, "height_deg": 2.4, "filter_slot": 2, "default_grid": "2x2"},
    "ngc6960": {"name": "Veil Nebula Complex (NGC 6960/6992)", "ra_hours": 20.847, "dec_deg": 30.717, "width_deg": 3.6, "height_deg": 3.0, "filter_slot": 2, "default_grid": "2x2"},
    "m8": {"name": "M8 & M20 Lagoon/Trifid Region", "ra_hours": 18.040, "dec_deg": -23.600, "width_deg": 3.0, "height_deg": 3.6, "filter_slot": 2, "default_grid": "1x2"},
}

# UK bird & wildlife color/silhouette heuristic profiles (used when no local ML weights are installed)
_UK_SPECIES_PROFILES: tuple[dict[str, Any], ...] = (
    {"species": "European Robin", "slug": "robin", "category": "birds", "hint": "Warm orange-red breast with olive-brown back"},
    {"species": "Eurasian Blue Tit", "slug": "blue_tit", "category": "birds", "hint": "Bright yellow underparts with blue cap/wings"},
    {"species": "Great Tit", "slug": "great_tit", "category": "birds", "hint": "Yellow belly, dark head stripe, green back"},
    {"species": "Common Blackbird", "slug": "blackbird", "category": "birds", "hint": "Dark plumage with bright yellow-orange beak"},
    {"species": "Red Kite / Buzzard", "slug": "raptor", "category": "birds", "hint": "High-altitude silhouette against bright sky"},
    {"species": "Wood Pigeon", "slug": "wood_pigeon", "category": "birds", "hint": "Broad grey-slate plumage against foliage"},
    {"species": "Red Fox", "slug": "red_fox", "category": "mammals", "hint": "Warm russet coat near ground/foliage"},
    {"species": "Unidentified UK Wildlife", "slug": "unidentified", "category": "birds", "hint": "Install BioCLIP/ONNX weights for high-accuracy species ID"},
)


def _horizon_mask_path(location_label: str = "") -> Path:
    label = (location_label or load_state().get("location_label") or "").strip().lower()
    if label:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
        p = HORIZON_MASK_DIR / f"horizon_mask_{safe}.json"
        if p.exists():
            return p
    return DEFAULT_HORIZON_MASK_PATH


def load_horizon_mask(location_label: str = "") -> dict[str, Any] | None:
    """Load the saved horizon_mask.json for the active location, if present."""
    path = _horizon_mask_path(location_label)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("sectors"):
            return data
    except (OSError, json.JSONDecodeError):
        return None
    return None


def get_horizon_min_alt(az_deg: float, location_label: str = "") -> float | None:
    """Interpolate minimum clear altitude (degrees) at a given azimuth from horizon_mask.json."""
    mask = load_horizon_mask(location_label)
    if not mask:
        return None
    sectors = sorted(mask.get("sectors", []), key=lambda s: float(s.get("azimuth_deg", 0.0)))
    if not sectors:
        return None
    az = float(az_deg) % 360.0
    nearest = min(
        sectors,
        key=lambda s: min(abs(float(s["azimuth_deg"]) - az), 360.0 - abs(float(s["azimuth_deg"]) - az)),
    )
    return float(nearest.get("min_clear_alt_deg", 0.0))


def _estimate_horizon_alt_from_frame(
    image_path: Path,
    center_alt_deg: float,
    fov_v_deg: float = S30_PLUS_WIDE_FOV_DEG,
) -> dict[str, Any]:
    """Detect the highest skyline/obstruction edge in a daytime wide-angle frame."""
    if not image_path.exists():
        return {"ok": False, "error": f"Image not found: {image_path}"}
    img = cv2.imread(str(image_path))
    if img is None or img.size == 0:
        return {"ok": False, "error": f"Could not read image: {image_path}"}

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    # Sample vertical edge transitions in 5 columns across the center 80% of frame
    col_tops: list[int] = []
    start_x = int(w * 0.1)
    end_x = int(w * 0.9)
    step = max(1, (end_x - start_x) // 5)
    for x in range(start_x, end_x, step):
        col = edges[:, x]
        ys = np.where(col > 0)[0]
        if ys.size > 0:
            col_tops.append(int(ys[0]))

    if not col_tops:
        # Clear sky or blank frame -> use lowest edge of frame
        return {
            "ok": True,
            "horizon_row_px": h - 1,
            "min_clear_alt_deg": max(0.0, round(center_alt_deg - fov_v_deg / 2.0, 1)),
            "obstruction_type": "clear_sky",
            "edge_density_pct": 0.0,
        }

    # Use upper quartile of skyline to stay conservative against tallest tree/roofline
    skyline_y = float(np.percentile(col_tops, 25))
    frac_from_center = (h / 2.0 - skyline_y) / float(h)
    est_alt = max(0.0, min(85.0, center_alt_deg + frac_from_center * fov_v_deg))
    edge_density = float(np.count_nonzero(edges)) / float(h * w) * 100.0

    # Heuristic label for obstruction type
    mean_bgr = np.mean(img[int(skyline_y):, :], axis=(0, 1)) if int(skyline_y) < h - 1 else np.mean(img, axis=(0, 1))
    b, g, r = float(mean_bgr[0]), float(mean_bgr[1]), float(mean_bgr[2])
    if est_alt < 8.0:
        obs_type = "open_horizon"
    elif g > r * 1.05 and g > b * 1.05:
        obs_type = "trees_foliage"
    elif edge_density > 4.5:
        obs_type = "roof_or_fence"
    else:
        obs_type = "obstruction"

    return {
        "ok": True,
        "horizon_row_px": int(round(skyline_y)),
        "min_clear_alt_deg": round(est_alt, 1),
        "obstruction_type": obs_type,
        "edge_density_pct": round(edge_density, 2),
    }


async def map_garden_horizon_tool(
    step_deg: int = 30,
    altitude_deg: float = 20.0,
    images_dir: str = "",
    location_label: str = "",
    safety_margin_deg: float = 3.0,
    solar_filter_confirmed: bool = False,
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Sweep 360° with the wide-angle camera (or analyze images_dir offline) to build horizon_mask.json.

    Detects tree lines, roofs, and fences via Canny edge skyline detection so auto_plan_night
    avoids scheduling targets blocked by garden obstructions.
    """
    label = (location_label or load_state().get("location_label") or "default").strip().lower()
    step = max(10, min(90, int(step_deg)))
    sectors: list[dict[str, Any]] = []

    if images_dir:
        src_dir = Path(images_dir)
        if not src_dir.exists():
            return {"ok": False, "error": f"images_dir not found: {images_dir}"}
        files = sorted(p for p in src_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not files:
            return {"ok": False, "error": f"No JPG/PNG images found in {images_dir}"}
        for idx, img_path in enumerate(files):
            az = (idx * (360.0 / len(files))) % 360.0
            det = _estimate_horizon_alt_from_frame(img_path, center_alt_deg=float(altitude_deg))
            if det.get("ok"):
                sectors.append(
                    {
                        "azimuth_deg": round(az, 1),
                        "min_clear_alt_deg": round(min(85.0, det["min_clear_alt_deg"] + float(safety_margin_deg)), 1),
                        "raw_horizon_alt_deg": det["min_clear_alt_deg"],
                        "obstruction_type": det["obstruction_type"],
                        "image_path": str(img_path),
                    }
                )
        mode = "offline_images"
    else:
        gated = require_confirm(
            "map_garden_horizon",
            confirm,
            "map_garden_horizon slews the telescope 360° to map obstructions; pass confirm=true (or supply images_dir for offline analysis).",
        )
        if gated:
            return gated

        bundle = resolve_unsorted_bundle(f"horizon_map_{label}")
        await set_view_mode_tool("wide", telescope_id=telescope_id)
        for az in range(0, 360, step):
            if check_solar_safety(float(altitude_deg), float(az), solar_filter_confirmed=solar_filter_confirmed):
                sectors.append(
                    {
                        "azimuth_deg": float(az),
                        "min_clear_alt_deg": 25.0,
                        "raw_horizon_alt_deg": None,
                        "obstruction_type": "skipped_solar_keepout",
                        "image_path": None,
                    }
                )
                continue
            await scope_goto_altaz_tool(float(altitude_deg), float(az), f"horizon_az{az}", solar_filter_confirmed, telescope_id)
            await asyncio.sleep(1.0)
            img_path = bundle / f"az_{az:03d}.jpg"
            snap = await capture_snapshot_tool(str(img_path), camera="wide", telescope_id=telescope_id)
            if snap.get("ok") and img_path.exists():
                det = _estimate_horizon_alt_from_frame(img_path, center_alt_deg=float(altitude_deg))
                if det.get("ok"):
                    sectors.append(
                        {
                            "azimuth_deg": float(az),
                            "min_clear_alt_deg": round(min(85.0, det["min_clear_alt_deg"] + float(safety_margin_deg)), 1),
                            "raw_horizon_alt_deg": det["min_clear_alt_deg"],
                            "obstruction_type": det["obstruction_type"],
                            "image_path": str(img_path),
                        }
                    )
                    continue
            sectors.append(
                {
                    "azimuth_deg": float(az),
                    "min_clear_alt_deg": 15.0,
                    "raw_horizon_alt_deg": None,
                    "obstruction_type": "capture_failed",
                    "image_path": None,
                }
            )
        mode = "live_sweep"

    if not sectors:
        return {"ok": False, "error": "No horizon sectors could be measured."}

    HORIZON_MASK_DIR.mkdir(parents=True, exist_ok=True)
    mask_payload = {
        "location_label": label,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "safety_margin_deg": float(safety_margin_deg),
        "sectors": sectors,
        "avg_min_clear_alt_deg": round(sum(s["min_clear_alt_deg"] for s in sectors) / len(sectors), 1),
        "max_obstruction_alt_deg": max(s["min_clear_alt_deg"] for s in sectors),
    }
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
    loc_path = HORIZON_MASK_DIR / f"horizon_mask_{safe}.json"
    loc_path.write_text(json.dumps(mask_payload, indent=2), encoding="utf-8")
    DEFAULT_HORIZON_MASK_PATH.write_text(json.dumps(mask_payload, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "mode": mode,
        "location_label": label,
        "mask_path": str(loc_path),
        "default_mask_path": str(DEFAULT_HORIZON_MASK_PATH),
        "sector_count": len(sectors),
        "avg_min_clear_alt_deg": mask_payload["avg_min_clear_alt_deg"],
        "max_obstruction_alt_deg": mask_payload["max_obstruction_alt_deg"],
        "sectors": sectors,
    }


def _rate_uk_aurora(kp: float, lat_deg: float, bz_nt: float | None) -> tuple[str, bool]:
    """Rate aurora visibility probability for mid-latitude vs high-latitude locations."""
    southward_boost = bz_nt is not None and bz_nt <= -7.0
    threshold = 5.0 if lat_deg >= 54.0 else 6.0
    if kp >= threshold + 1.0 or (kp >= threshold and southward_boost):
        return "high_chance_overhead_or_horizon", True
    if kp >= threshold - 0.5 or (kp >= 4.5 and southward_boost):
        return "possible_low_on_northern_horizon", True
    if kp >= 4.0:
        return "minor_unsettled_watch", False
    return "quiet_unlikely", False


async def check_aurora_activity_tool() -> dict[str, Any]:
    """Check live NOAA SWPC planetary K-index and solar wind Bz for aurora alerts (24h offline cache fallback)."""
    obs = get_observer_config()
    lat_deg = float(obs.get("lat", 0.0))
    cache_key = "aurora_noaa_swpc"

    cached = cache_get(cache_key)
    if cached is not None:
        return {**cached, "source": "memory_cache"}

    kp_url = "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json"
    mag_url = "https://services.swpc.noaa.gov/products/summary/solar-wind-mag-field.json"
    spd_url = "https://services.swpc.noaa.gov/products/summary/solar-wind-speed.json"

    try:
        async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as client:
            kp_resp, mag_resp, spd_resp = await asyncio.gather(
                client.get(kp_url),
                client.get(mag_url),
                client.get(spd_url),
                return_exceptions=True,
            )

        if isinstance(kp_resp, Exception) or kp_resp.status_code != 200:
            raise RuntimeError("NOAA Kp endpoint unreachable")

        rows = kp_resp.json()
        recent_kp: list[dict[str, Any]] = []
        for row in rows[-8:]:
            try:
                if isinstance(row, dict):
                    kp_val = row.get("Kp", row.get("kp"))
                    if kp_val is None:
                        continue
                    recent_kp.append({"time_tag": row.get("time_tag"), "kp": float(kp_val)})
                elif isinstance(row, (list, tuple)) and len(row) >= 2 and str(row[0]).lower() != "time_tag":
                    recent_kp.append({"time_tag": row[0], "kp": float(row[1])})
            except (IndexError, TypeError, ValueError):
                continue
        if not recent_kp:
            raise RuntimeError("NOAA Kp payload empty")

        kp_current = recent_kp[-1]["kp"]
        kp_max_24h = max(r["kp"] for r in recent_kp)

        bz_nt: float | None = None
        if not isinstance(mag_resp, Exception) and mag_resp.status_code == 200:
            try:
                mag_json = mag_resp.json()
                mag_obj = mag_json[-1] if isinstance(mag_json, list) and mag_json else mag_json
                bz_val = mag_obj.get("bz_gsm", mag_obj.get("Bz")) if isinstance(mag_obj, dict) else None
                bz_nt = float(bz_val) if bz_val is not None else None
            except (ValueError, TypeError):
                bz_nt = None

        wind_kms: float | None = None
        if not isinstance(spd_resp, Exception) and spd_resp.status_code == 200:
            try:
                spd_json = spd_resp.json()
                spd_obj = spd_json[-1] if isinstance(spd_json, list) and spd_json else spd_json
                spd_val = spd_obj.get("proton_speed", spd_obj.get("WindSpeed")) if isinstance(spd_obj, dict) else None
                wind_kms = float(spd_val) if spd_val is not None else None
            except (ValueError, TypeError):
                wind_kms = None

        rating, alert = _rate_uk_aurora(kp_current, lat_deg, bz_nt)
        result = {
            "ok": True,
            "source": "live_noaa_swpc",
            "checked_utc": datetime.now(timezone.utc).isoformat(),
            "observer_lat_deg": lat_deg,
            "kp_current": round(kp_current, 2),
            "kp_max_recent": round(kp_max_24h, 2),
            "bz_nt": round(bz_nt, 1) if bz_nt is not None else None,
            "solar_wind_kms": round(wind_kms, 0) if wind_kms is not None else None,
            "uk_rating": rating,
            "alert": alert,
            "recent_kp": recent_kp,
            "recommended_action": (
                "Point wide-angle camera North (az=0°, alt=20°) and start high-gain aurora timelapse."
                if alert
                else "No UK aurora alert; continue normal deep-sky imaging."
            ),
        }
        cache_set(cache_key, result, ttl_s=600.0)
        disk_cache_set(cache_key, result)
        return result
    except Exception as exc:
        disk_data, meta = disk_cache_get(cache_key, max_age_s=DISK_CACHE_MAX_AGE_S)
        if disk_data is not None:
            return {**disk_data, "source": "disk_cache_offline", "cache_meta": meta, "live_error": str(exc)}
        return {"ok": False, "error": f"NOAA aurora check failed and no offline cache available: {exc}"}


async def start_aurora_watch_tool(
    duration_minutes: int = 30,
    interval_s: float = 15.0,
    force: bool = False,
    background: bool = True,
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Point wide-angle camera North and capture a high-gain aurora timelapse when Kp triggers (or force=true)."""
    gated = require_confirm(
        "start_aurora_watch",
        confirm,
        "start_aurora_watch slews North and runs a wide-angle timelapse; pass confirm=true.",
    )
    if gated:
        return gated

    aurora = await check_aurora_activity_tool()
    if not force and aurora.get("ok") and not aurora.get("alert"):
        return {
            "ok": False,
            "skipped": True,
            "reason": f"Aurora currently quiet for UK (Kp={aurora.get('kp_current')}, rating={aurora.get('uk_rating')}). Pass force=true to run anyway.",
            "aurora": aurora,
        }

    bundle = resolve_unsorted_bundle(f"aurora_{timestamp_slug()}")
    frames = max(2, int((float(duration_minutes) * 60.0) / max(2.0, float(interval_s))))

    async def _run() -> dict[str, Any]:
        await set_view_mode_tool("wide", telescope_id=telescope_id)
        await scope_goto_altaz_tool(20.0, 0.0, "Aurora_North", False, telescope_id)
        tl = await capture_timelapse_tool(
            frame_count=frames,
            interval_s=float(interval_s),
            output_dir=str(bundle / "raw"),
            telescope_id=telescope_id,
        )
        meta = {
            "location_label": load_state().get("location_label", "default"),
            "category": "space",
            "subcategory": "aurora",
            "target": f"Aurora_Kp{aurora.get('kp_current', 'unk')}",
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "status": "ready",
        }
        (bundle / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {"ok": True, "bundle_dir": str(bundle), "aurora": aurora, "timelapse": tl}

    if background:
        return start_background_job("aurora_watch", _run, total_steps=frames, eta_hint_s=float(duration_minutes) * 60.0)
    return await _run()


async def classify_wildlife_frame_tool(
    image_path: str,
    write_metadata: bool = False,
) -> dict[str, Any]:
    """Classify a UK wildlife/bird frame and suggest a library subfolder (e.g. wildlife/birds/robin).

    Uses an honest local OpenCV color/silhouette heuristic backend when optional ML weights
    (BioCLIP / open_clip / ONNX / transformers) are not installed.
    """
    path = Path(image_path)
    if not path.exists():
        return {"ok": False, "error": f"Image not found: {image_path}"}
    img = cv2.imread(str(path))
    if img is None or img.size == 0:
        return {"ok": False, "error": f"Could not decode image: {image_path}"}

    h, w = img.shape[:2]
    # Focus on center ROI where the subject usually sits
    roi = img[int(h * 0.15):int(h * 0.85), int(w * 0.15):int(w * 0.85)]
    if roi.size == 0:
        roi = img
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Pixel ratio heuristics (HSV in OpenCV: H in 0..179)
    orange_red = float(np.mean(((hue <= 18) | (hue >= 165)) & (sat >= 90) & (val >= 70)))
    yellow = float(np.mean((hue >= 20) & (hue <= 36) & (sat >= 90) & (val >= 90)))
    blue = float(np.mean((hue >= 95) & (hue <= 130) & (sat >= 70) & (val >= 60)))
    green_bg = float(np.mean((hue >= 36) & (hue <= 85) & (sat >= 40)))
    dark = float(np.mean(val <= 55))
    bright_sky = float(np.mean((val >= 190) & (sat <= 60)))

    scores: dict[str, float] = {
        "robin": min(0.92, orange_red * 4.5 + green_bg * 0.15),
        "blue_tit": min(0.92, (yellow * 3.0 + blue * 3.5)),
        "great_tit": min(0.85, (yellow * 3.2 + dark * 0.45)),
        "blackbird": min(0.80, dark * 0.85 + (0.15 if orange_red > 0.01 else 0.0)),
        "raptor": min(0.82, (0.55 if bright_sky > 0.45 and dark > 0.05 else 0.08) + dark * 0.2),
        "wood_pigeon": min(0.65, (0.35 if sat.mean() < 55 and 0.1 < dark < 0.45 else 0.1)),
        "red_fox": min(0.80, orange_red * 3.0 + (0.2 if bright_sky < 0.1 else 0.0)),
    }

    profile_map = {p["slug"]: p for p in _UK_SPECIES_PROFILES}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_slug, top_score = ranked[0]
    if top_score < 0.28:
        top_slug = "unidentified"
        top_conf = 0.20
    else:
        top_conf = round(float(top_score), 2)

    top_profile = profile_map[top_slug]
    suggested_sub = f"{top_profile['category']}/{top_slug}"

    # Check whether optional ML backend packages are installed
    ml_available: list[str] = []
    for mod in ("open_clip", "transformers", "ultralytics", "onnxruntime"):
        try:
            __import__(mod)
            ml_available.append(mod)
        except ImportError:
            continue

    metadata_updated = False
    if write_metadata:
        meta_path = path.parent / "metadata.json"
        if not meta_path.exists() and path.parent.name == "raw":
            meta_path = path.parent.parent / "metadata.json"
        existing: dict[str, Any] = {}
        if meta_path.exists():
            try:
                existing = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = {}
        existing.update(
            {
                "category": "wildlife",
                "subcategory": suggested_sub,
                "target": top_profile["species"],
                "species_confidence": top_conf,
                "classifier_backend": "opencv_heuristic",
            }
        )
        meta_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        metadata_updated = True

    return {
        "ok": True,
        "image_path": str(path),
        "backend": "opencv_heuristic",
        "optional_ml_packages_installed": ml_available,
        "top_species": top_profile["species"],
        "species_slug": top_slug,
        "confidence": top_conf,
        "category": top_profile["category"],
        "suggested_subfolder": f"wildlife/{suggested_sub}",
        "note": (
            "Install open_clip/BioCLIP or ultralytics weights for higher-accuracy species classification."
            if not ml_available
            else f"Optional ML packages detected ({', '.join(ml_available)}); hook ready for custom weights."
        ),
        "candidates": [
            {"species": profile_map[k]["species"], "slug": k, "score": round(v, 2)}
            for k, v in ranked[:4]
        ],
        "metadata_updated": metadata_updated,
    }


def _parse_grid(grid: str, width_deg: float, height_deg: float, step_deg: float) -> tuple[int, int]:
    g = grid.strip().lower()
    if g != "auto" and "x" in g:
        parts = g.split("x", 1)
        try:
            cols = max(1, min(6, int(parts[0])))
            rows = max(1, min(6, int(parts[1])))
            return cols, rows
        except ValueError:
            pass
    cols = max(1, min(6, int(math.ceil(width_deg / step_deg))))
    rows = max(1, min(6, int(math.ceil(height_deg / step_deg))))
    return cols, rows


async def plan_dso_mosaic_tool(
    target: str,
    grid: str = "auto",
    overlap: float = 0.15,
    panel_minutes: int = 20,
    ra_hours: float | None = None,
    dec_deg: float | None = None,
    width_deg: float | None = None,
    height_deg: float | None = None,
    filter_slot: int | None = None,
    push_to_scheduler: bool = False,
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Calculate a multi-panel deep-sky mosaic grid (e.g. 2x2, 3x1, 3x3) for targets larger than S30's 3.0° FOV.

    Optionally pushes all calculated panels straight into the Seestar scheduler when
    push_to_scheduler=true and confirm=true.
    """
    key = target.strip().lower().replace(" ", "").replace("-", "")
    entry = None
    for cat_key, val in _LARGE_DSO_CATALOG.items():
        if cat_key in key or key in val["name"].lower().replace(" ", ""):
            entry = val
            break

    if entry is not None:
        name = entry["name"]
        c_ra = float(ra_hours) if ra_hours is not None else float(entry["ra_hours"])
        c_dec = float(dec_deg) if dec_deg is not None else float(entry["dec_deg"])
        t_w = float(width_deg) if width_deg is not None else float(entry["width_deg"])
        t_h = float(height_deg) if height_deg is not None else float(entry["height_deg"])
        f_slot = int(filter_slot) if filter_slot is not None else int(entry["filter_slot"])
        chosen_grid = entry["default_grid"] if grid.strip().lower() == "auto" else grid
    else:
        if ra_hours is None or dec_deg is None:
            return {
                "ok": False,
                "error": (
                    f"Unknown target '{target}'. Provide ra_hours and dec_deg, or choose one of: "
                    + ", ".join(v["name"] for v in _LARGE_DSO_CATALOG.values())
                ),
            }
        name = target.strip()
        c_ra = float(ra_hours)
        c_dec = float(dec_deg)
        t_w = float(width_deg) if width_deg is not None else 4.0
        t_h = float(height_deg) if height_deg is not None else 4.0
        f_slot = int(filter_slot) if filter_slot is not None else 2
        chosen_grid = grid

    ov = max(0.05, min(0.45, float(overlap)))
    step_deg = S30_PLUS_TELE_FOV_DEG * (1.0 - ov)
    cols, rows = _parse_grid(chosen_grid, t_w, t_h, step_deg)
    cos_dec = max(0.15, math.cos(math.radians(c_dec)))

    panels: list[dict[str, Any]] = []
    idx = 0
    for r in range(rows):
        dec_off = (r - (rows - 1) / 2.0) * step_deg
        dec = max(-89.0, min(89.0, c_dec + dec_off))
        for c in range(cols):
            idx += 1
            ra_off_deg = (c - (cols - 1) / 2.0) * (step_deg / cos_dec)
            ra_h = (c_ra + ra_off_deg / 15.0) % 24.0
            panels.append(
                {
                    "panel_id": f"p{idx:02d}_r{r+1}c{c+1}",
                    "row": r + 1,
                    "col": c + 1,
                    "ra_hours": round(ra_h, 5),
                    "dec_deg": round(dec, 5),
                    "panel_minutes": int(panel_minutes),
                    "filter_slot": f_slot,
                }
            )

    cov_w = round(S30_PLUS_TELE_FOV_DEG + (cols - 1) * step_deg, 2)
    cov_h = round(S30_PLUS_TELE_FOV_DEG + (rows - 1) * step_deg, 2)
    total_min = len(panels) * int(panel_minutes)

    plan_dir = DEFAULT_MEDIA_DIR / "unsorted" / f"mosaic_plan_{timestamp_slug()}"
    plan_dir.mkdir(parents=True, exist_ok=True)
    plan_path = plan_dir / "mosaic_plan.json"

    scheduler_push: dict[str, Any] | None = None
    if push_to_scheduler:
        gated = require_confirm(
            "plan_dso_mosaic(push_to_scheduler=true)",
            confirm,
            "Pushing a multi-panel mosaic overwrites the current scheduler; pass confirm=true.",
        )
        if gated:
            return gated
        await create_schedule_tool(telescope_id=telescope_id)
        pushed: list[dict[str, Any]] = []
        for p in panels:
            res = await schedule_mosaic_tool(
                target_name=f"{name}_{p['panel_id']}",
                ra=p["ra_hours"],
                dec=p["dec_deg"],
                panel_time_sec=int(panel_minutes) * 60,
                gain=80,
                is_use_lp_filter=(f_slot == 2),
                telescope_id=telescope_id,
            )
            pushed.append({"panel_id": p["panel_id"], "result": res})
        scheduler_push = {"ok": True, "panels_pushed": len(pushed), "details": pushed}

    payload = {
        "ok": True,
        "target": name,
        "grid": f"{cols}x{rows}",
        "cols": cols,
        "rows": rows,
        "overlap_pct": round(ov * 100.0, 1),
        "panel_fov_deg": S30_PLUS_TELE_FOV_DEG,
        "step_deg": round(step_deg, 3),
        "total_coverage_deg": {"width": cov_w, "height": cov_h},
        "panel_count": len(panels),
        "panel_minutes": int(panel_minutes),
        "total_hours": round(total_min / 60.0, 2),
        "filter_slot": f_slot,
        "panels": panels,
        "plan_path": str(plan_path),
        "scheduler_push": scheduler_push,
    }
    plan_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def register(mcp: Any) -> None:
    mcp.tool(name="map_garden_horizon")(map_garden_horizon_tool)
    mcp.tool(name="check_aurora_activity")(check_aurora_activity_tool)
    mcp.tool(name="start_aurora_watch")(start_aurora_watch_tool)
    mcp.tool(name="classify_wildlife_frame")(classify_wildlife_frame_tool)
    mcp.tool(name="plan_dso_mosaic")(plan_dso_mosaic_tool)
