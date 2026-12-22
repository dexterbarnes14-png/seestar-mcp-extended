"""Closed-loop AI vision, focus, exposure, tracking-offset, and cinematic bokeh helpers.

Grouped by capture domain:
- Solar / Moon: auto_center_disk, solar_focus_assist, limb_darkening_and_false_color,
  measure_frame_exposure, check_cloud_drift_or_obstruction
- Planes: measure_angular_offset_in_frame, predict_intercept_window,
  best_plane_frame_selector, plane_exposure_tuner
- Wildlife: score_focus_region, auto_exposure_highlight_guard,
  measure_motion_vector, smart_subject_crop
- Cinematic: apply_cinematic_bokeh (smooth background bokeh for planes & wildlife)
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from seestar_mcp._ext_common import (
    S30_PLUS_TELE_FOV_DEG,
    alpaca_method,
    angular_separation_deg,
    ensure_media_dir,
    fetch_live_stream_jpeg,
    get_observer_config,
    haversine_bearing_alt_deg,
    timestamp_slug,
)
from seestar_mcp.tools.imaging import set_exposure_tool, set_gain_tool
from seestar_mcp.tools.movement import scope_speed_move_tool
from seestar_mcp.tools.tracking import _fetch_adsb_aircraft, _project_latlon


def _load_bgr(image_path: str = "", telescope_id: int = 1) -> tuple[np.ndarray | None, str | None]:
    """Load BGR image from disk (with safe exists check) or grab a live frame."""
    if image_path:
        p = Path(image_path)
        if not p.exists():
            return None, f"Image file does not exist: {image_path}"
        img = cv2.imread(str(p))
        if img is None:
            return None, f"Failed to decode image: {image_path}"
        return img, None
    return None, "no_path"


async def _load_bgr_or_live(image_path: str = "", telescope_id: int = 1) -> tuple[np.ndarray | None, str | None]:
    if image_path:
        return _load_bgr(image_path, telescope_id=telescope_id)
    jpeg_bytes, err = await fetch_live_stream_jpeg(telescope_id=telescope_id)
    if jpeg_bytes is None:
        return None, f"Live frame unavailable: {err}"
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None, "Failed to decode live JPEG frame"
    return img, None


def _sharpness_score(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _find_bright_disk(gray: np.ndarray) -> tuple[float, float, float] | None:
    """Find (cx, cy, radius) of the Sun or Moon disk using Otsu threshold + contour fallback."""
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    if area < 100:
        return None
    (cx, cy), radius = cv2.minEnclosingCircle(largest)
    return float(cx), float(cy), float(radius)


# ---------------------------------------------------------------------------
# Solar / Moon helpers
# ---------------------------------------------------------------------------

async def auto_center_disk_tool(
    image_path: str = "",
    max_iters: int = 3,
    tolerance_px: int = 25,
    nudge: bool = True,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Find the Sun or Moon disk centroid and optionally nudge it dead-center via scope_speed_move."""
    moves: list[dict[str, Any]] = []
    iters = 1 if image_path else max(1, min(6, int(max_iters)))
    last_info: dict[str, Any] = {}

    for i in range(iters):
        img, err = await _load_bgr_or_live(image_path=image_path, telescope_id=telescope_id)
        if img is None:
            return {"ok": False, "error": err, "moves": moves}
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        disk = _find_bright_disk(gray)
        if disk is None:
            return {"ok": False, "error": "No bright solar/lunar disk detected in frame", "moves": moves}

        cx, cy, radius = disk
        h, w = gray.shape[:2]
        dx = cx - (w / 2.0)
        dy = (h / 2.0) - cy
        dist_px = math.hypot(dx, dy)
        angle_deg = int(round((math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0))
        dx_deg = (dx / max(1.0, w)) * S30_PLUS_TELE_FOV_DEG
        dy_deg = (dy / max(1.0, h)) * S30_PLUS_TELE_FOV_DEG

        last_info = {
            "iteration": i + 1,
            "center_px": [round(cx, 1), round(cy, 1)],
            "radius_px": round(radius, 1),
            "offset_px": [round(dx, 1), round(dy, 1)],
            "offset_deg": [round(dx_deg, 3), round(dy_deg, 3)],
            "distance_px": round(dist_px, 1),
            "centered": dist_px <= tolerance_px,
            "recommended_angle_deg": angle_deg,
        }
        if dist_px <= tolerance_px or not nudge or image_path:
            break
        speed = int(max(120, min(900, dist_px * 3.0)))
        res = await scope_speed_move_tool(angle=angle_deg, speed=speed, duration_s=0.4, telescope_id=telescope_id)
        moves.append({"iter": i + 1, "angle_deg": angle_deg, "speed": speed, "ok": res.get("ok", False)})
        await asyncio.sleep(0.6)

    return {"ok": True, **last_info, "moves": moves}


async def solar_focus_assist_tool(
    start_step: int | None = None,
    span: int = 40,
    step_size: int = 10,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Sweep a narrow focuser band and pick the sharpest step using solar/lunar limb-edge Sobel+Laplacian score."""
    if start_step is None:
        pos_res = await alpaca_method("get_focuser_position", {}, telescope_id=telescope_id)
        if not pos_res.get("ok"):
            return pos_res
        val = pos_res.get("value")
        start_step = int(val.get("result", 0)) if isinstance(val, dict) else int(val or 0)

    step = max(2, int(step_size))
    half = max(step, abs(int(span)) // 2)
    targets = list(range(int(start_step) - half, int(start_step) + half + 1, step))
    samples: list[dict[str, Any]] = []

    for tgt in targets:
        mv = await alpaca_method("move_focuser", {"step": tgt, "ret_step": True}, telescope_id=telescope_id)
        if not mv.get("ok"):
            return {"ok": False, "error": f"Focuser move failed at step {tgt}: {mv.get('error')}", "samples": samples}
        await asyncio.sleep(0.6)
        img, err = await _load_bgr_or_live(telescope_id=telescope_id)
        if img is None:
            return {"ok": False, "error": err, "samples": samples}
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edge_score = float(np.mean(np.hypot(sx, sy)))
        lap_score = _sharpness_score(gray)
        combo = edge_score * 0.5 + math.sqrt(max(0.0, lap_score)) * 2.0
        samples.append({"step": tgt, "edge_score": round(edge_score, 2), "laplacian": round(lap_score, 2), "score": round(combo, 2)})

    best = max(samples, key=lambda s: s["score"])
    await alpaca_method("move_focuser", {"step": best["step"], "ret_step": True}, telescope_id=telescope_id)
    return {"ok": True, "best_step": best["step"], "best_score": best["score"], "samples": samples}


async def limb_darkening_and_false_color_tool(
    image_path: str,
    output_path: str = "",
    warm_tint: bool = True,
    crop_disk: bool = True,
) -> dict[str, Any]:
    """Enhance solar granulation/sunspots, balance limb darkening via CLAHE, tint golden, and crop around the disk."""
    img, err = _load_bgr(image_path)
    if img is None:
        return {"ok": False, "error": err}

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    disk = _find_bright_disk(gray)

    if crop_disk and disk is not None:
        cx, cy, r = disk
        pad = r * 1.22
        h, w = img.shape[:2]
        x1 = max(0, int(round(cx - pad)))
        y1 = max(0, int(round(cy - pad)))
        x2 = min(w, int(round(cx + pad)))
        y2 = min(h, int(round(cy + pad)))
        img = img[y1:y2, x1:x2]
        gray = gray[y1:y2, x1:x2]

    # CLAHE balances limb darkening and pops sunspots/faculae
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    eq = clahe.apply(gray)
    blur = cv2.GaussianBlur(eq, (0, 0), 2.0)
    sharp = np.clip(cv2.addWeighted(eq, 1.45, blur, -0.45, 0), 0, 255).astype(np.uint8)

    if warm_tint:
        # Classic H-alpha / golden solar false color
        norm = sharp.astype(np.float32) / 255.0
        b = np.clip((norm ** 2.2) * 210.0, 0, 255)
        g = np.clip((norm ** 1.15) * 235.0, 0, 255)
        r_ch = np.clip((norm ** 0.78) * 255.0, 0, 255)
        out = np.stack([b, g, r_ch], axis=-1).astype(np.uint8)
    else:
        out = cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)

    out_file = (
        Path(output_path)
        if output_path
        else ensure_media_dir(subdir="solar_enhanced") / f"solar_{timestamp_slug()}.png"
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_file), out)
    return {"ok": True, "output_path": str(out_file), "warm_tint": warm_tint, "cropped": bool(crop_disk and disk is not None)}


async def measure_frame_exposure_tool(
    image_path: str = "",
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Return histogram exposure stats (clipped white/black %, median/mean brightness, SNR estimate)."""
    img, err = await _load_bgr_or_live(image_path=image_path, telescope_id=telescope_id)
    if img is None:
        return {"ok": False, "error": err}
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    total = float(gray.size)
    clipped_white = float(np.sum(gray >= 252)) / total * 100.0
    clipped_black = float(np.sum(gray <= 3)) / total * 100.0
    median = float(np.median(gray))
    mean = float(np.mean(gray))
    std = float(np.std(gray))
    return {
        "ok": True,
        "median_brightness": round(median, 1),
        "mean_brightness": round(mean, 1),
        "std_dev": round(std, 1),
        "clipped_white_pct": round(clipped_white, 2),
        "clipped_black_pct": round(clipped_black, 2),
        "snr_est": round(mean / max(1.0, std), 2),
        "sharpness": round(_sharpness_score(gray.astype(np.uint8)), 2),
    }


async def check_cloud_drift_or_obstruction_tool(
    image_path: str = "",
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Detect if lens cap, trees, or thick clouds are obstructing the frame."""
    img, err = await _load_bgr_or_live(image_path=image_path, telescope_id=telescope_id)
    if img is None:
        return {"ok": False, "error": err}
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean = float(np.mean(gray))
    std = float(np.std(gray))
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.sum(edges > 0)) / float(edges.size) * 100.0

    status = "clear"
    if mean < 8.0 and std < 6.0:
        status = "cap_or_pitch_dark"
    elif std < 12.0 and edge_density < 0.3:
        status = "likely_thick_cloud_or_fog"
    elif edge_density > 18.0:
        status = "likely_branch_or_foreground_obstruction"

    return {
        "ok": True,
        "status": status,
        "obstructed": status != "clear",
        "mean_brightness": round(mean, 1),
        "std_dev": round(std, 1),
        "edge_density_pct": round(edge_density, 2),
    }


# ---------------------------------------------------------------------------
# Plane helpers
# ---------------------------------------------------------------------------

async def measure_angular_offset_in_frame_tool(
    image_path: str = "",
    min_area: int = 40,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Locate a plane silhouette against sky and return angular offset (dx_deg, dy_deg) + move vector."""
    img, err = await _load_bgr_or_live(image_path=image_path, telescope_id=telescope_id)
    if img is None:
        return {"ok": False, "error": err}
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    bg_med = float(np.median(gray))
    diff = cv2.absdiff(gray, np.full_like(gray, int(bg_med)))
    _, mask = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not valid:
        return {"ok": False, "error": "No plane/subject silhouette detected against sky"}
    best = max(valid, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(best)
    cx, cy = x + bw / 2.0, y + bh / 2.0
    dx_px = cx - w / 2.0
    dy_px = h / 2.0 - cy
    dx_deg = (dx_px / max(1.0, w)) * S30_PLUS_TELE_FOV_DEG
    dy_deg = (dy_px / max(1.0, h)) * S30_PLUS_TELE_FOV_DEG
    angle_deg = int(round((math.degrees(math.atan2(dx_px, dy_px)) + 360.0) % 360.0))
    roi = gray[y : y + bh, x : x + bw]
    return {
        "ok": True,
        "bbox": [int(x), int(y), int(bw), int(bh)],
        "area_px": round(float(cv2.contourArea(best)), 1),
        "offset_deg": [round(dx_deg, 3), round(dy_deg, 3)],
        "recommended_angle_deg": angle_deg,
        "subject_sharpness": round(_sharpness_score(roi), 2) if roi.size else 0.0,
    }


async def predict_intercept_window_tool(
    icao_hex: str,
    max_ang_speed_dps: float = 2.5,
    horizon_s: int = 180,
) -> dict[str, Any]:
    """Predict T-minus seconds to peak elevation and whether the mount can keep up with the aircraft."""
    obs = get_observer_config()
    if not obs.get("configured"):
        return {"ok": False, "error": "Observer location not configured."}
    try:
        raw, source = await _fetch_adsb_aircraft(obs["lat"], obs["lon"], 100.0)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    target = next((a for a in raw if a["hex"] == icao_hex.strip().lower()), None)
    if not target:
        return {"ok": False, "error": f"Aircraft '{icao_hex}' not currently in ADS-B range"}

    best_t, best_alt, best_az, best_speed = 0, -90.0, 0.0, 0.0
    for dt in range(0, max(10, int(horizon_s)) + 1, 5):
        lat1, lon1 = _project_latlon(target["lat"], target["lon"], target["heading_deg"], target["speed_mps"], dt)
        lat2, lon2 = _project_latlon(target["lat"], target["lon"], target["heading_deg"], target["speed_mps"], dt + 1.0)
        az1, alt1, _ = haversine_bearing_alt_deg(obs["lat"], obs["lon"], obs["elevation_m"], lat1, lon1, target["alt_m"])
        az2, alt2, _ = haversine_bearing_alt_deg(obs["lat"], obs["lon"], obs["elevation_m"], lat2, lon2, target["alt_m"])
        spd = angular_separation_deg(alt1, az1, alt2, az2)
        if alt1 > best_alt:
            best_t, best_alt, best_az, best_speed = dt, alt1, az1, spd

    return {
        "ok": True,
        "provider": source,
        "callsign": target["callsign"] or target["hex"],
        "t_minus_peak_s": best_t,
        "peak_alt_deg": round(best_alt, 1),
        "peak_az_deg": round(best_az, 1),
        "angular_speed_at_peak_dps": round(best_speed, 2),
        "trackable": best_speed <= max_ang_speed_dps and best_alt >= 15.0,
    }


async def best_plane_frame_selector_tool(
    input_path: str,
    top_k: int = 3,
    output_dir: str = "",
) -> dict[str, Any]:
    """Rank frames in a burst folder or video by sharpness and save the top K crispest shots."""
    src = Path(input_path)
    if not src.exists():
        return {"ok": False, "error": f"Path not found: {input_path}"}

    scored: list[tuple[float, np.ndarray, str]] = []
    if src.is_dir():
        for p in sorted(src.iterdir()):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            im = cv2.imread(str(p))
            if im is not None:
                scored.append((_sharpness_score(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)), im, p.name))
    else:
        cap = cv2.VideoCapture(str(src))
        idx = 0
        while True:
            ok, im = cap.read()
            if not ok:
                break
            idx += 1
            scored.append((_sharpness_score(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)), im, f"frame_{idx:04d}.jpg"))
        cap.release()

    if not scored:
        return {"ok": False, "error": "No readable frames found"}

    scored.sort(key=lambda x: x[0], reverse=True)
    out = ensure_media_dir(output_dir, subdir=f"best_planes_{timestamp_slug()}")
    picked: list[dict[str, Any]] = []
    for rank, (score, im, orig_name) in enumerate(scored[: max(1, int(top_k))], start=1):
        out_p = out / f"rank{rank}_{orig_name}"
        cv2.imwrite(str(out_p), im)
        picked.append({"rank": rank, "source": orig_name, "sharpness": round(score, 2), "saved_to": str(out_p)})
    return {"ok": True, "total_frames": len(scored), "output_dir": str(out), "best": picked}


async def plane_exposure_tuner_tool(
    target_median: float = 128.0,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Read sky brightness and tune fast daytime shutter + low gain to freeze planes without clipping white."""
    exp = await measure_frame_exposure_tool(telescope_id=telescope_id)
    if not exp.get("ok"):
        return exp
    med = max(1.0, float(exp["median_brightness"]))
    suggested_exp_ms = int(max(1, min(30, round(5.0 * (target_median / med)))))
    suggested_gain = 10 if exp["clipped_white_pct"] > 1.0 else 20
    await set_gain_tool(suggested_gain, telescope_id=telescope_id)
    await set_exposure_tool(suggested_exp_ms, suggested_exp_ms, telescope_id=telescope_id)
    return {
        "ok": True,
        "measured_median": med,
        "clipped_white_pct": exp["clipped_white_pct"],
        "applied_exp_ms": suggested_exp_ms,
        "applied_gain": suggested_gain,
    }


# ---------------------------------------------------------------------------
# Wildlife helpers
# ---------------------------------------------------------------------------

async def score_focus_region_tool(
    crop_box: list[int],
    image_path: str = "",
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Measure Laplacian focus sharpness strictly inside a subject crop_box [x1, y1, x2, y2]."""
    if len(crop_box) != 4:
        return {"ok": False, "error": "crop_box must be [x1, y1, x2, y2]"}
    img, err = await _load_bgr_or_live(image_path=image_path, telescope_id=telescope_id)
    if img is None:
        return {"ok": False, "error": err}
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in crop_box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return {"ok": False, "error": "crop_box is empty or out of bounds"}
    roi = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    return {"ok": True, "crop_box": [x1, y1, x2, y2], "sharpness": round(_sharpness_score(roi), 2)}


async def auto_exposure_highlight_guard_tool(
    max_clip_pct: float = 2.0,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Check live highlight clipping and recommend/apply a lower exposure if feathers/fur/sky blow out."""
    exp = await measure_frame_exposure_tool(telescope_id=telescope_id)
    if not exp.get("ok"):
        return exp
    clip = float(exp["clipped_white_pct"])
    action = "ok"
    if clip > float(max_clip_pct):
        action = "reduced_gain_and_exposure"
        await set_gain_tool(10, telescope_id=telescope_id)
        await set_exposure_tool(5, 5, telescope_id=telescope_id)
    return {"ok": True, "clipped_white_pct": clip, "max_clip_pct": max_clip_pct, "action": action}


async def measure_motion_vector_tool(
    prev_image_path: str,
    curr_image_path: str,
) -> dict[str, Any]:
    """Measure average subject motion vector (dx_px, dy_px, speed, angle_deg) between two frames."""
    p1, e1 = _load_bgr(prev_image_path)
    p2, e2 = _load_bgr(curr_image_path)
    if p1 is None or p2 is None:
        return {"ok": False, "error": e1 or e2}
    g1 = cv2.cvtColor(p1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(p2, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    dx = float(np.median(flow[..., 0]))
    dy = float(np.median(flow[..., 1]))
    speed = math.hypot(dx, dy)
    angle = (math.degrees(math.atan2(dx, -dy)) + 360.0) % 360.0
    return {"ok": True, "dx_px": round(dx, 2), "dy_px": round(dy, 2), "speed_px": round(speed, 2), "angle_deg": round(angle, 1)}


async def smart_subject_crop_tool(
    image_path: str,
    bbox: list[int] | None = None,
    padding_pct: float = 35.0,
    output_path: str = "",
) -> dict[str, Any]:
    """Crop cleanly around a wildlife/plane subject with padding, gentle denoise, and crisp sharpening."""
    img, err = _load_bgr(image_path)
    if img is None:
        return {"ok": False, "error": err}
    h, w = img.shape[:2]

    if bbox and len(bbox) == 4:
        x1, y1, x2, y2 = [int(v) for v in bbox]
    else:
        # Auto-detect highest-contrast subject region
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        bg = float(np.median(gray))
        diff = cv2.absdiff(gray, np.full_like(gray, int(bg)))
        _, m = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            x, y, bw, bh = cv2.boundingRect(max(cnts, key=cv2.contourArea))
            x1, y1, x2, y2 = x, y, x + bw, y + bh
        else:
            x1, y1, x2, y2 = w // 4, h // 4, (3 * w) // 4, (3 * h) // 4

    pw = int((x2 - x1) * (float(padding_pct) / 100.0))
    ph = int((y2 - y1) * (float(padding_pct) / 100.0))
    cx1, cy1 = max(0, x1 - pw), max(0, y1 - ph)
    cx2, cy2 = min(w, x2 + pw), min(h, y2 + ph)
    crop = img[cy1:cy2, cx1:cx2]
    crop = cv2.bilateralFilter(crop, d=5, sigmaColor=15, sigmaSpace=15)
    blur = cv2.GaussianBlur(crop, (0, 0), 1.2)
    crop = cv2.addWeighted(crop, 1.3, blur, -0.3, 0)

    out_file = Path(output_path) if output_path else ensure_media_dir(subdir="crops") / f"crop_{timestamp_slug()}.jpg"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_file), crop)
    return {"ok": True, "output_path": str(out_file), "crop_box": [cx1, cy1, cx2, cy2]}


# ---------------------------------------------------------------------------
# Cinematic Background Bokeh (Planes & Wildlife)
# ---------------------------------------------------------------------------

async def apply_cinematic_bokeh_tool(
    image_path: str,
    subject_bbox: list[int] | None = None,
    blur_strength: int = 25,
    mode: str = "auto",
    vignette: bool = True,
    output_path: str = "",
) -> dict[str, Any]:
    """Blur the background smoothly while keeping a plane or wildlife subject tack-sharp (cinematic bokeh)."""
    img, err = _load_bgr(image_path)
    if img is None:
        return {"ok": False, "error": err}

    h, w = img.shape[:2]
    k = max(5, int(blur_strength) | 1)  # enforce odd kernel size
    bg_blur = cv2.GaussianBlur(img, (k, k), 0)

    # Build soft subject alpha mask (0 = blurred bg, 1 = sharp subject)
    mask = np.zeros((h, w), dtype=np.float32)
    if subject_bbox and len(subject_bbox) == 4:
        x1, y1, x2, y2 = [max(0, int(v)) for v in subject_bbox]
        x2, y2 = min(w, x2), min(h, y2)
        cv2.ellipse(
            mask,
            ((x1 + x2) // 2, (y1 + y2) // 2),
            (max(8, (x2 - x1) // 2), max(8, (y2 - y1) // 2)),
            0, 0, 360, 1.0, -1,
        )
    elif mode.lower() == "plane":
        # Sky-contrast silhouette mask for aircraft
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        bg_med = float(np.median(gray))
        diff = cv2.absdiff(gray, np.full_like(gray, int(bg_med)))
        _, th = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
        th = cv2.dilate(th, np.ones((9, 9), np.uint8), iterations=2)
        mask = th.astype(np.float32) / 255.0
    else:
        # Center-weighted smooth elliptical portrait mask (wildlife/auto fallback)
        cv2.ellipse(mask, (w // 2, h // 2), (max(12, w // 4), max(12, h // 4)), 0, 0, 360, 1.0, -1)

    # Feather mask edges cleanly so bokeh transition looks natural
    feather = max(15, (min(h, w) // 10) | 1)
    alpha = cv2.GaussianBlur(mask, (feather, feather), 0)[..., None]
    comp = (img.astype(np.float32) * alpha + bg_blur.astype(np.float32) * (1.0 - alpha))

    if vignette:
        yy, xx = np.ogrid[:h, :w]
        dist = ((xx - w / 2.0) / (w / 2.0)) ** 2 + ((yy - h / 2.0) / (h / 2.0)) ** 2
        vig = np.clip(1.0 - 0.22 * dist, 0.72, 1.0).astype(np.float32)[..., None]
        comp *= vig

    out_img = np.clip(comp, 0, 255).astype(np.uint8)
    out_file = (
        Path(output_path)
        if output_path
        else ensure_media_dir(subdir="cinematic") / f"bokeh_{timestamp_slug()}.jpg"
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_file), out_img)
    return {
        "ok": True,
        "output_path": str(out_file),
        "mode": mode,
        "blur_kernel": k,
        "vignette": vignette,
    }


def register(mcp: Any) -> None:
    # Solar / Moon
    mcp.tool(name="auto_center_disk")(auto_center_disk_tool)
    mcp.tool(name="solar_focus_assist")(solar_focus_assist_tool)
    mcp.tool(name="limb_darkening_and_false_color")(limb_darkening_and_false_color_tool)
    mcp.tool(name="measure_frame_exposure")(measure_frame_exposure_tool)
    mcp.tool(name="check_cloud_drift_or_obstruction")(check_cloud_drift_or_obstruction_tool)
    # Planes
    mcp.tool(name="measure_angular_offset_in_frame")(measure_angular_offset_in_frame_tool)
    mcp.tool(name="predict_intercept_window")(predict_intercept_window_tool)
    mcp.tool(name="best_plane_frame_selector")(best_plane_frame_selector_tool)
    mcp.tool(name="plane_exposure_tuner")(plane_exposure_tuner_tool)
    # Wildlife
    mcp.tool(name="score_focus_region")(score_focus_region_tool)
    mcp.tool(name="auto_exposure_highlight_guard")(auto_exposure_highlight_guard_tool)
    mcp.tool(name="measure_motion_vector")(measure_motion_vector_tool)
    mcp.tool(name="smart_subject_crop")(smart_subject_crop_tool)
    # Cinematic bokeh
    mcp.tool(name="apply_cinematic_bokeh")(apply_cinematic_bokeh_tool)
