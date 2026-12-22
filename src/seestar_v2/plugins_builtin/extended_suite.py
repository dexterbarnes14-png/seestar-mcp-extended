"""Built-in v2 plugin (Batch 1): full DJI ActiveTrack + AI/Re-ID, plane intercept, wildlife spotters, 8K mosaics & post-FX."""

from __future__ import annotations

import asyncio
import math
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from seestar_v2.context import AppContext
from seestar_v2.core import create_bundle, list_images, read_image, stitch_panels_to_width, write_image
from seestar_v2.safety import ErrorCode, err, ok
from seestar_v2.vision import (
    DJIActiveTracker,
    OptionalAIDetector,
    TargetReID,
    batch_score_frames,
    crop_box,
    decode_jpeg_bgr,
    score_frame,
)

try:
    import cv2 as _cv2
    import numpy as _np
except ImportError:
    _cv2 = None
    _np = None


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(max(0.0, min(1.0, a))))


def _detect_motion_center(frame: Any, prev_gray: Any) -> tuple[bool, float, float, float, Any]:
    """Fast 320px frame-diff motion detector returning (hit, cx_norm, cy_norm, area_px, gray)."""
    small = _cv2.resize(frame, (320, 180), interpolation=_cv2.INTER_AREA)
    gray = small if small.ndim == 2 else _cv2.cvtColor(small, _cv2.COLOR_BGR2GRAY)
    if prev_gray is None:
        return False, 0.5, 0.5, 0.0, gray
    diff = _cv2.absdiff(gray, prev_gray)
    _, thresh = _cv2.threshold(diff, 22, 255, _cv2.THRESH_BINARY)
    contours, _ = _cv2.findContours(thresh, _cv2.RETR_EXTERNAL, _cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False, 0.5, 0.5, 0.0, gray
    best = max(contours, key=_cv2.contourArea)
    area = float(_cv2.contourArea(best))
    if area < 60.0:
        return False, 0.5, 0.5, area, gray
    x, y, w, h = _cv2.boundingRect(best)
    return True, (x + w / 2.0) / 320.0, (y + h / 2.0) / 180.0, area, gray


def _ensure_bgr(img: Any) -> Any:
    if img.ndim == 2:
        return _cv2.cvtColor(img, _cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:
        return _cv2.cvtColor(img, _cv2.COLOR_BGRA2BGR)
    return img


def _apply_cinematic_bokeh(img: Any, blur_strength: int = 31) -> Any:
    """Fast elliptical center-focus depth blur creating cinematic subject separation (2D-safe)."""
    bgr = _ensure_bgr(img)
    k = max(5, int(blur_strength) | 1)
    h, w = bgr.shape[:2]
    blurred = _cv2.GaussianBlur(bgr, (k, k), 0)
    mask = _np.zeros((h, w), dtype=_np.float32)
    _cv2.ellipse(mask, (w // 2, h // 2), (int(w * 0.28), int(h * 0.32)), 0, 0, 360, 1.0, -1)
    mask = _cv2.GaussianBlur(mask, (51, 51), 0)[:, :, None]
    out = bgr.astype(_np.float32) * mask + blurred.astype(_np.float32) * (1.0 - mask)
    return _np.clip(out, 0, 255).astype(_np.uint8)


def _ascii_label(text: str) -> str:
    """Convert common Unicode astronomy symbols to clean ASCII so cv2.putText never renders '???'."""
    for src_ch, dst_ch in (
        ("°", " deg"),
        ("×", "x"),
        ("–", "-"),
        ("—", "-"),
        ("’", "'"),
        ("“", '"'),
        ("”", '"'),
        ("…", "..."),
        ("★", "*"),
    ):
        text = text.replace(src_ch, dst_ch)
    return text.encode("ascii", errors="ignore").decode("ascii").strip()


def _annotate_postcard(img: Any, title: str, subtitle: str = "") -> Any:
    """Add clean dark-strip planetarium postcard footer without altering source image (2D & Unicode-safe)."""
    bgr = _ensure_bgr(img)
    h, w = bgr.shape[:2]
    strip_h = max(48, int(h * 0.10))
    canvas = _np.zeros((h + strip_h, w, 3), dtype=_np.uint8)
    canvas[:h, :] = bgr
    canvas[h:, :] = (18, 22, 30)
    scale = max(0.55, w / 1600.0)
    safe_title = _ascii_label(title)
    safe_sub = _ascii_label(subtitle)
    _cv2.putText(canvas, safe_title, (24, h + int(strip_h * 0.48)), _cv2.FONT_HERSHEY_SIMPLEX, scale, (240, 244, 250), 2, _cv2.LINE_AA)
    if safe_sub:
        _cv2.putText(canvas, safe_sub, (24, h + int(strip_h * 0.82)), _cv2.FONT_HERSHEY_SIMPLEX, scale * 0.65, (160, 175, 195), 1, _cv2.LINE_AA)
    return canvas


def _norm_box_from_xyxy(bbox_xyxy: tuple[int, int, int, int], shape: tuple[int, ...]) -> list[float]:
    h, w = max(1, shape[0]), max(1, shape[1])
    x1, y1, x2, y2 = bbox_xyxy
    nx = max(0.0, min(1.0, x1 / float(w)))
    ny = max(0.0, min(1.0, y1 / float(h)))
    nw = max(0.02, min(1.0 - nx, (x2 - x1) / float(w)))
    nh = max(0.02, min(1.0 - ny, (y2 - y1) / float(h)))
    return [round(nx, 4), round(ny, 4), round(nw, 4), round(nh, 4)]


def _norm_box_from_center(cx: float, cy: float, size: float = 0.14) -> list[float]:
    half = size / 2.0
    nx = max(0.0, min(1.0 - size, cx - half))
    ny = max(0.0, min(1.0 - size, cy - half))
    return [round(nx, 4), round(ny, 4), round(size, 4), round(size, 4)]


async def _grab_live_bgr(ctx: AppContext) -> Any | None:
    pkt = await ctx.stream.pull_once()
    if pkt is None:
        return None
    return decode_jpeg_bgr(pkt.jpeg)


def _stitch_dir_sync(src: Path, target_width: int) -> tuple[Any, str, int]:
    files = list_images(src)
    with ThreadPoolExecutor(max_workers=4) as ex:
        panels = [p for p in ex.map(read_image, files) if p is not None]
    if len(panels) < 2:
        return None, "", len(panels)
    pano, method = stitch_panels_to_width(panels, target_width=target_width)
    return pano, method, len(panels)


def register_plugin(mcp: Any, ctx: AppContext) -> None:
    """Register optimized Batch 1 specialized tools onto the v2 MCP server."""
    tracker = DJIActiveTracker()
    ai_detector = OptionalAIDetector()

    @mcp.tool()
    async def dji_activetrack(
        action: str = "step",
        subject_type: str = "auto",
        detected: bool = True,
        meas_cx: float = 0.5,
        meas_cy: float = 0.5,
        dt: float = 0.066,
        zoom_level: float = 1.0,
        image_path: str = "",
        label: str = "",
        mode: str = "auto",
        stationary: bool = False,
        execute: bool = False,
        confirm: bool = False,
    ) -> dict[str, Any]:
        """DJI-style Kalman ActiveTrack + optional AI/Re-ID: action='step' | 'reset' | 'status' | 'ai_status' | 'lock_target' | 'detect_step'."""
        nonlocal tracker
        act = action.strip().lower()
        if act == "reset":
            tracker = DJIActiveTracker(subject_type=subject_type)
            ai_detector.reset_all()
            ctx.publish_track(None)
            return ok(reset=True, subject_type=subject_type)
        if act == "ai_status":
            return ok(**ai_detector.status())
        if act == "status":
            return ok(
                state=tracker.state,
                subject_type=tracker.subject_type,
                active_camera=tracker.active_camera,
                frames_locked=tracker.frames_locked,
                frames_coasted=tracker.frames_coasted,
                camera_switches=tracker.camera_switches,
                **ai_detector.status(),
            )
        if act == "lock_target":
            if _cv2 is None or _np is None:
                return err(ErrorCode.DEPENDENCY_MISSING, "opencv-python is required to lock a Re-ID signature.")
            if image_path and image_path.strip():
                img_p = Path(image_path)
                if not img_p.is_file():
                    return err(ErrorCode.NOT_FOUND, f"image_path not found: {img_p}")
                frame = read_image(img_p)
                if frame is None:
                    return err(ErrorCode.INVALID_INPUT, f"Could not decode image_path: {img_p}")
            else:
                frame = await _grab_live_bgr(ctx)
                if frame is None:
                    return err(ErrorCode.NOT_FOUND, "No live frame available to lock target.")

            # Crop to the best AI detection for subject_type using confirm tier; fallback to centered 50% crop
            lock_crop = None
            lock_source = "center_crop"
            locked_track_id: int | None = None
            locked_cls = subject_type.lower().strip()
            avail = ai_detector.is_available()
            if avail.get("available"):
                dets, _, _ = await asyncio.to_thread(
                    ai_detector.detect_smart,
                    frame,
                    tracker_state="holding",
                    mode="confirm",
                )
                best = ai_detector.best_for_subject(dets, subject_type)
                if best is not None:
                    lock_crop = crop_box(frame, best.bbox_xyxy)
                    if lock_crop is not None:
                        lock_source = "ai_bbox"
                        locked_track_id = best.track_id
                        locked_cls = best.cls_name
                        ctx.publish_track(
                            _norm_box_from_xyxy(best.bbox_xyxy, frame.shape),
                            state="locked",
                            cls_name=best.cls_name,
                            camera=tracker.active_camera,
                        )
            if lock_crop is None:
                h, w = frame.shape[:2]
                y1, y2 = max(0, h // 4), max(1, (3 * h) // 4)
                x1, x2 = max(0, w // 4), max(1, (3 * w) // 4)
                lock_crop = frame[y1:y2, x1:x2]

            tracker = DJIActiveTracker(subject_type=subject_type)
            ai_detector.reset_track_id()
            ok_lock = ai_detector.reid.lock(lock_crop, cls_name=locked_cls, label=label or locked_cls)
            if not ok_lock:
                return err(ErrorCode.INVALID_INPUT, "Could not compute appearance signature from frame.")
            ai_detector.locked_class = locked_cls
            ai_detector.locked_track_id = locked_track_id
            ai_detector._awaiting_track_id_bind = locked_track_id is None
            return ok(locked=True, lock_source=lock_source, **ai_detector.status())

        if act == "detect_step":
            for nm, val, lo, hi in (
                ("dt", dt, 0.001, 5.0),
                ("zoom_level", zoom_level, 1.0, 20.0),
            ):
                bad = ctx.guard.check_finite(nm, val, min_v=lo, max_v=hi)
                if bad:
                    return bad
            if execute:
                gated = ctx.guard.require_confirm("dji_activetrack", confirm)
                if gated:
                    return gated
            avail = ai_detector.is_available()
            if not avail["available"]:
                return ok(
                    used_ai=False,
                    fallback="classical_or_manual_step",
                    hint=avail["reason"],
                    **ai_detector.status(),
                )
            if _cv2 is None or _np is None:
                return err(ErrorCode.DEPENDENCY_MISSING, "opencv-python is required for detect_step.")
            if image_path and image_path.strip():
                img_p = Path(image_path)
                if not img_p.is_file():
                    return err(ErrorCode.NOT_FOUND, f"image_path not found: {img_p}")
                frame = read_image(img_p)
                if frame is None:
                    return err(ErrorCode.INVALID_INPUT, f"Could not decode image_path: {img_p}")
            else:
                frame = await _grab_live_bgr(ctx)
                if frame is None:
                    return err(ErrorCode.NOT_FOUND, "No frame available for AI detect_step.")

            dets, tier_used, tier_reason = await asyncio.to_thread(
                ai_detector.detect_smart,
                frame,
                tracker_state=tracker.state,
                mode=mode,
                stationary=stationary,
            )
            picked = ai_detector.pick_target(frame, dets, subject_type=subject_type)
            hit = picked.detection is not None
            if hit:
                ai_detector.last_conf = picked.detection.conf
            dec = tracker.step(
                detected=hit,
                meas_cx=picked.detection.cx_norm if hit else 0.5,
                meas_cy=picked.detection.cy_norm if hit else 0.5,
                dt=dt,
                rtt_ms=ctx.driver.last_rtt_ms,
                zoom_level=zoom_level,
            )
            if hit:
                ctx.publish_track(
                    _norm_box_from_xyxy(picked.detection.bbox_xyxy, frame.shape),
                    state=dec.state,
                    cls_name=picked.detection.cls_name,
                    camera=dec.active_camera,
                )
            elif dec.state == "coasting":
                ctx.publish_track(
                    _norm_box_from_center(dec.pred_center_norm[0], dec.pred_center_norm[1]),
                    state=dec.state,
                    camera=dec.active_camera,
                )
            else:
                ctx.publish_track(None)

            if execute:
                if dec.switch_to:
                    sw_res = await ctx.switch_view("scenery" if dec.switch_to == "tele" else "wide")
                    if not sw_res.get("ok"):
                        return sw_res
                    ctx.arm_watchdog()
                    ai_detector.reset_track_id()
                    ctx.events.publish("camera_switched", {"mode": dec.switch_to, "source": "dji_activetrack"})
                if dec.speed > 0:
                    mv_res = await ctx.driver.speed_move(dec.angle_deg, dec.speed, 0.35)
                    if not mv_res.get("ok"):
                        return mv_res
                    ctx.arm_watchdog()
            elif dec.switch_to:
                ai_detector.reset_track_id()
            return ok(
                used_ai=True,
                tier_used=tier_used,
                tier_reason=tier_reason,
                detected=hit,
                relocked=picked.relocked,
                record_updated=picked.record_updated,
                rejected_decoys=picked.rejected_decoys,
                detections_total=len(dets),
                cls_name=picked.detection.cls_name if hit else "",
                conf=round(picked.detection.conf, 3) if hit else 0.0,
                track_id=picked.detection.track_id if hit else None,
                reid_score=round(picked.detection.reid_score, 3) if hit else 0.0,
                state=dec.state,
                active_camera=dec.active_camera,
                switch_to=dec.switch_to,
                speed=dec.speed,
                angle_deg=dec.angle_deg,
                pred_center_norm=dec.pred_center_norm,
                reid=ai_detector.reid.summary(),
            )

        if act == "step":
            for nm, val, lo, hi in (
                ("meas_cx", meas_cx, -1.0, 2.0),
                ("meas_cy", meas_cy, -1.0, 2.0),
                ("dt", dt, 0.001, 5.0),
                ("zoom_level", zoom_level, 1.0, 20.0),
            ):
                bad = ctx.guard.check_finite(nm, val, min_v=lo, max_v=hi)
                if bad:
                    return bad
            if execute:
                gated = ctx.guard.require_confirm("dji_activetrack", confirm)
                if gated:
                    return gated
            tracker.subject_type = subject_type
            dec = tracker.step(
                detected=detected,
                meas_cx=float(meas_cx),
                meas_cy=float(meas_cy),
                dt=float(dt),
                rtt_ms=ctx.driver.last_rtt_ms,
                zoom_level=float(zoom_level),
            )
            if dec.state in ("locked", "coasting"):
                ctx.publish_track(
                    _norm_box_from_center(dec.pred_center_norm[0], dec.pred_center_norm[1]),
                    state=dec.state,
                    camera=dec.active_camera,
                )
            else:
                ctx.publish_track(None)
            if execute:
                if dec.switch_to:
                    sw_res = await ctx.switch_view("scenery" if dec.switch_to == "tele" else "wide")
                    if not sw_res.get("ok"):
                        return sw_res
                    ctx.arm_watchdog()
                    ai_detector.reset_track_id()
                    ctx.events.publish("camera_switched", {"mode": dec.switch_to, "source": "dji_activetrack"})
                if dec.speed > 0:
                    mv_res = await ctx.driver.speed_move(dec.angle_deg, dec.speed, 0.35)
                    if not mv_res.get("ok"):
                        return mv_res
                    ctx.arm_watchdog()
            elif dec.switch_to:
                ai_detector.reset_track_id()
            return ok(
                state=dec.state,
                active_camera=dec.active_camera,
                switch_to=dec.switch_to,
                speed=dec.speed,
                angle_deg=dec.angle_deg,
                pred_center_norm=dec.pred_center_norm,
                velocity_norm_s=dec.velocity_norm_s,
                lost_elapsed_s=dec.lost_elapsed_s,
                rtt_ms=ctx.driver.last_rtt_ms,
            )
        return err(ErrorCode.INVALID_INPUT, f"Unknown dji_activetrack action {action!r}.")

    @mcp.tool()
    async def plane_intercept(
        mode: str = "scan",
        radius_km: float = 120.0,
        max_frames: int = 8,
        confirm: bool = False,
    ) -> dict[str, Any]:
        """Aircraft intercept: mode='scan' (ADS-B CPA) | 'acquire' (wide) | 'closeup' (tele lead-flip) | 'watch'."""
        m = mode.strip().lower()
        if m == "scan":
            bad_r = ctx.guard.check_finite("radius_km", radius_km, min_v=1.0, max_v=500.0)
            if bad_r:
                return bad_r
            obs = ctx.state.load().get("observer", {})
            lat, lon = float(obs.get("lat", 0.0)), float(obs.get("lon", 0.0))
            url = f"https://api.adsb.lol/v2/lat/{lat}/lon/{lon}/dist/{int(max(10, min(250, radius_km)))}"
            try:
                async with httpx.AsyncClient(timeout=6.0) as client:
                    r = await client.get(url)
                    r.raise_for_status()
                    ac_list = r.json().get("ac", [])
            except Exception as exc:
                return err(ErrorCode.DEVICE_OFFLINE, f"ADS-B scan failed: {exc}", retryable=True)
            parsed = []
            for ac in ac_list:
                alat, alon = ac.get("lat"), ac.get("lon")
                if alat is None or alon is None:
                    continue
                dist = _haversine_km(lat, lon, float(alat), float(alon))
                parsed.append({
                    "callsign": (ac.get("flight") or ac.get("hex") or "").strip(),
                    "distance_km": round(dist, 1),
                    "alt_ft": ac.get("alt_baro"),
                    "speed_kt": ac.get("gs"),
                    "heading_deg": ac.get("track"),
                })
            parsed.sort(key=lambda x: x["distance_km"])
            return ok(count=len(parsed), aircraft=parsed[:15])

        if m in ("acquire", "closeup", "watch"):
            bad_mf = ctx.guard.check_finite("max_frames", max_frames, min_v=1, max_v=60, int_only=True)
            if bad_mf:
                return bad_mf
            gated = ctx.guard.require_confirm(f"plane_intercept.{m}", confirm)
            if gated:
                return gated
            cam = "scenery" if m == "closeup" else "wide"
            sw_res = await ctx.switch_view(cam)
            if not sw_res.get("ok"):
                return sw_res
            ctx.arm_watchdog()
            ctx.events.publish("camera_switched", {"mode": "tele" if cam == "scenery" else "wide", "source": "plane_intercept"})

            pt = DJIActiveTracker(
                subject_type="plane",
                active_camera="tele" if cam == "scenery" else "wide",
                started_in_wide=(cam == "wide"),
            )
            use_ai = ai_detector.is_available().get("available", False) and getattr(ctx.driver, "name", "") != "mock"
            prev_gray = None
            captured = 0
            best_score = -1.0
            best_path: str | None = None
            bundle = create_bundle(ctx.settings.unsorted_dir, f"plane_{m}", {"mode": m, "category": "planes"})

            for _ in range(int(max_frames)):
                ctx.watchdog.heartbeat()
                pkt = await ctx.stream.pull_once()
                if pkt is None:
                    await asyncio.sleep(0.05)
                    continue
                captured += 1
                frame = decode_jpeg_bgr(pkt.jpeg)
                if frame is not None:
                    hit = False
                    cx, cy = 0.5, 0.5
                    bbox_norm = None
                    if use_ai:
                        # Stateless detect never mutates dji_activetrack's ByteTrack or Re-ID state
                        dets = await asyncio.to_thread(ai_detector.detect_stateless, frame, mode="fast")
                        best_det = ai_detector.best_for_subject(dets, "plane")
                        if best_det is not None:
                            hit, cx, cy = True, best_det.cx_norm, best_det.cy_norm
                            bbox_norm = _norm_box_from_xyxy(best_det.bbox_xyxy, frame.shape)
                    if not hit:
                        hit, cx, cy, _area, prev_gray = _detect_motion_center(frame, prev_gray)
                        if hit:
                            bbox_norm = _norm_box_from_center(cx, cy)
                    dec = pt.step(detected=hit, meas_cx=cx, meas_cy=cy, rtt_ms=ctx.driver.last_rtt_ms)
                    ctx.publish_track(bbox_norm, state=dec.state, camera=dec.active_camera, source="plane_intercept")
                    if dec.speed > 0:
                        mv_res = await ctx.driver.speed_move(dec.angle_deg, dec.speed, 0.25)
                        if not mv_res.get("ok"):
                            ctx.publish_track(None)
                            return mv_res
                    q = score_frame(frame)
                    if q["keep"] and q["sharpness"] > best_score:
                        fp = bundle / "best_plane.jpg"
                        if write_image(fp, frame) is None:
                            best_score = q["sharpness"]
                            best_path = str(fp)
            ctx.publish_track(None)
            if captured == 0:
                return err(
                    ErrorCode.DEVICE_OFFLINE,
                    f"No frames received during plane_intercept.{m} ({ctx.stream.last_error or 'no frame'}).",
                    retryable=True,
                )
            if best_path:
                ctx.events.publish("capture_saved", {"path": best_path, "category": "planes"})
            return ok(
                mode=m,
                active_camera=pt.active_camera,
                used_ai=use_ai,
                frames_processed=captured,
                best_photo=best_path,
                best_sharpness=round(best_score, 2) if best_score > 0 else 0.0,
                bundle_dir=str(bundle),
            )
        return err(ErrorCode.INVALID_INPUT, f"Unknown plane_intercept mode {mode!r}.")

    @mcp.tool()
    async def wildlife_spot(
        mode: str = "bird",
        pet_name: str = "pet",
        max_frames: int = 6,
        apply_bokeh: bool = True,
        confirm: bool = False,
    ) -> dict[str, Any]:
        """Wildlife & pet spotter: mode='bird' | 'dog' (anti-empty gate, ActiveTrack, isolated AI/Re-ID, tele closeup, bokeh)."""
        m = mode.strip().lower()
        if m not in ("bird", "dog"):
            return err(ErrorCode.INVALID_INPUT, f"Unknown wildlife_spot mode {mode!r}; use 'bird' or 'dog'.")
        bad_mf = ctx.guard.check_finite("max_frames", max_frames, min_v=1, max_v=60, int_only=True)
        if bad_mf:
            return bad_mf
        gated = ctx.guard.require_confirm(f"wildlife_spot.{m}", confirm)
        if gated:
            return gated
        sw_res = await ctx.switch_view("wide")
        if not sw_res.get("ok"):
            return sw_res
        ctx.arm_watchdog()
        wt = DJIActiveTracker(subject_type=m, active_camera="wide")
        local_reid = TargetReID()  # isolated per-run Re-ID so dji_activetrack's locked target is never overwritten
        use_ai = ai_detector.is_available().get("available", False) and getattr(ctx.driver, "name", "") != "mock"
        prev_gray = None
        kept = 0
        skipped_empty = 0
        switched_to_tele = False
        best_score = -1.0
        best_frame = None
        bundle = create_bundle(
            ctx.settings.unsorted_dir,
            f"{m}_{pet_name}",
            {"mode": m, "target": pet_name, "category": "wildlife"},
        )

        try:
            for _ in range(int(max_frames)):
                ctx.watchdog.heartbeat()
                pkt = await ctx.stream.pull_once()
                if pkt is None:
                    continue
                if _cv2 is None or _np is None:
                    kept += 1
                    continue
                frame = decode_jpeg_bgr(pkt.jpeg)
                if frame is None:
                    continue
                q = score_frame(frame)
                hit = False
                cx, cy, area = 0.5, 0.5, 0.0
                bbox_norm = None

                if use_ai:
                    dets = await asyncio.to_thread(ai_detector.detect_stateless, frame, mode="fast")
                    cand = ai_detector.best_for_subject(dets, m)
                    if cand is not None:
                        crop = crop_box(frame, cand.bbox_xyxy)
                        if not local_reid.is_locked and crop is not None:
                            local_reid.lock(crop, cls_name=cand.cls_name, label=pet_name if m == "dog" else m)
                        elif crop is not None:
                            local_reid.update(crop, conf=cand.conf)
                        hit = True
                        cx, cy = cand.cx_norm, cand.cy_norm
                        x1, y1, x2, y2 = cand.bbox_xyxy
                        area = float(max(0, x2 - x1) * max(0, y2 - y1))
                        bbox_norm = _norm_box_from_xyxy(cand.bbox_xyxy, frame.shape)
                if not hit:
                    hit, cx, cy, area, prev_gray = _detect_motion_center(frame, prev_gray)
                    if hit:
                        bbox_norm = _norm_box_from_center(cx, cy)

                if not q["keep"] or (m == "dog" and not hit and area < 120.0):
                    skipped_empty += 1
                    continue
                kept += 1
                if hit:
                    dec = wt.step(detected=True, meas_cx=cx, meas_cy=cy, rtt_ms=ctx.driver.last_rtt_ms)
                    ctx.publish_track(bbox_norm, state=dec.state, camera=wt.active_camera, source=f"wildlife_{m}")
                    if dec.speed > 0:
                        mv_res = await ctx.driver.speed_move(dec.angle_deg, dec.speed, 0.25)
                        if not mv_res.get("ok"):
                            return mv_res
                    if m == "bird" and not switched_to_tele and wt.frames_locked >= 2:
                        tele_res = await ctx.switch_view("scenery")
                        if tele_res.get("ok"):
                            wt.active_camera = "tele"
                            switched_to_tele = True
                            ctx.events.publish("camera_switched", {"mode": "tele", "source": "wildlife_bird_closeup"})
                if q["sharpness"] >= best_score:
                    best_score = q["sharpness"]
                    best_frame = frame

            if kept == 0 and skipped_empty == 0:
                return err(
                    ErrorCode.DEVICE_OFFLINE,
                    f"No frames received during wildlife_spot.{m} ({ctx.stream.last_error or 'no frame'}).",
                    retryable=True,
                )
            best_path: str | None = None
            bokeh_path: str | None = None
            if best_frame is not None and _cv2 is not None:
                bp = bundle / f"best_{m}.jpg"
                werr = write_image(bp, best_frame)
                if werr is None:
                    best_path = str(bp)
                    if apply_bokeh:
                        bk = bundle / f"best_{m}_cinematic.jpg"
                        if write_image(bk, _apply_cinematic_bokeh(best_frame)) is None:
                            bokeh_path = str(bk)
                    ctx.events.publish("capture_saved", {"path": best_path, "category": "wildlife"})
            ret_res = await ctx.switch_view("wide")
            switched_to_tele = False
            return ok(
                mode=m,
                pet_name=pet_name if m == "dog" else None,
                used_ai=use_ai,
                switched_to_tele=wt.active_camera == "tele",
                kept_photos=kept,
                skipped_empty=skipped_empty,
                best_photo=best_path,
                bokeh_photo=bokeh_path,
                returned_to_wide=bool(ret_res.get("ok")),
                bundle_dir=str(bundle),
            )
        finally:
            ctx.publish_track(None)
            if switched_to_tele:
                await ctx.switch_view("wide")

    @mcp.tool()
    async def mosaic(
        kind: str = "milky_way",
        action: str = "plan",
        target_name: str = "",
        panels_x: int = 3,
        panels_y: int = 2,
        input_dir: str = "",
        output_path: str = "",
        target_width: int = 7680,
        confirm: bool = False,
    ) -> dict[str, Any]:
        """Mosaic planner/runner/8K stitcher: kind='milky_way' | 'milky_way_arch' | 'dso', action='plan' | 'run' | 'stitch'."""
        k, a = kind.strip().lower(), action.strip().lower()
        if k not in ("milky_way", "milky_way_arch", "dso"):
            return err(ErrorCode.INVALID_INPUT, f"Unknown mosaic kind {kind!r}.")
        if a == "plan":
            for nm, val in (("panels_x", panels_x), ("panels_y", panels_y)):
                bad = ctx.guard.check_finite(nm, val, min_v=1, max_v=10, int_only=True)
                if bad:
                    return bad
            px, py = int(panels_x), int(panels_y)
            if k == "milky_way_arch":
                n_arch = max(5, px * py)
                grid = [
                    {
                        "panel": i + 1,
                        "az_deg": round((180.0 * i) / max(1, n_arch - 1), 1),
                        "alt_deg": round(20.0 + 48.0 * math.sin(math.pi * i / max(1, n_arch - 1)), 1),
                        "row": 0,
                        "col": i,
                    }
                    for i in range(n_arch)
                ]
                return ok(
                    kind=k,
                    action="plan",
                    target_name=target_name or "180° Milky Way Arch",
                    panels=len(grid),
                    arch_span_deg=180.0,
                    target_width=int(target_width),
                    grid=grid,
                )
            step_az = 30.0 if k == "milky_way" else 2.4
            step_alt = 18.0 if k == "milky_way" else 1.8
            grid = [
                {
                    "row": r,
                    "col": c,
                    "az_offset_deg": round((c - (px - 1) / 2.0) * step_az, 2),
                    "alt_offset_deg": round((r - (py - 1) / 2.0) * step_alt, 2),
                }
                for r in range(py)
                for c in range(px)
            ]
            return ok(
                kind=k,
                target_name=target_name or k,
                panels_x=px,
                panels_y=py,
                total_panels=px * py,
                output_width_px=7680 if k == "milky_way" else px * 1920,
                grid=grid,
            )
        if a == "run":
            for nm, val in (("panels_x", panels_x), ("panels_y", panels_y)):
                bad = ctx.guard.check_finite(nm, val, min_v=1, max_v=6, int_only=True)
                if bad:
                    return bad
            gated = ctx.guard.require_confirm("mosaic.run", confirm)
            if gated:
                return gated
            ctx.arm_watchdog()
            px, py = int(panels_x), int(panels_y)
            total = px * py
            bundle = create_bundle(ctx.settings.unsorted_dir, f"mosaic_{k}", {"kind": k, "target": target_name or k})
            panels_dir = bundle / "single_panels"
            panels_dir.mkdir(exist_ok=True)
            saved = 0
            slews = 0
            is_mock = getattr(ctx.driver, "name", "") == "mock"
            slew_speed = 900 if k == "milky_way" else 350
            slew_dur = 0.6 if k == "milky_way" else 0.3
            for r in range(py):
                cols = range(px) if r % 2 == 0 else range(px - 1, -1, -1)
                for step_i, _c in enumerate(cols):
                    ctx.watchdog.heartbeat()
                    pkt = await ctx.stream.pull_once()
                    if pkt is not None:
                        (panels_dir / f"panel_{saved + 1:02d}.jpg").write_bytes(pkt.jpeg)
                        saved += 1
                    if step_i + 1 < px:
                        az_angle = 0 if r % 2 == 0 else 180
                        mv_res = await ctx.driver.speed_move(az_angle, slew_speed, slew_dur)
                        if not mv_res.get("ok"):
                            return mv_res
                        slews += 1
                        if not is_mock:
                            await asyncio.sleep(slew_dur + 0.3)
                if r + 1 < py:
                    mv_res = await ctx.driver.speed_move(90, slew_speed, slew_dur)
                    if not mv_res.get("ok"):
                        return mv_res
                    slews += 1
                    if not is_mock:
                        await asyncio.sleep(slew_dur + 0.3)
            if saved == 0:
                return err(
                    ErrorCode.DEVICE_OFFLINE,
                    f"No mosaic panels captured ({ctx.stream.last_error or 'no frame'}).",
                    retryable=True,
                )
            return ok(
                kind=k,
                action="run",
                planned_panels=total,
                panels_saved=saved,
                slews_issued=slews,
                panels_dir=str(panels_dir),
                bundle_dir=str(bundle),
            )
        if a == "stitch":
            bad_w = ctx.guard.check_finite("target_width", target_width, min_v=0, max_v=16384, int_only=True)
            if bad_w:
                return bad_w
            if _cv2 is None or _np is None:
                return err(ErrorCode.DEPENDENCY_MISSING, "opencv-python is required for stitching.")
            if not input_dir.strip():
                return err(ErrorCode.INVALID_INPUT, "input_dir is required.")
            src = Path(input_dir)
            if not src.is_dir():
                return err(ErrorCode.NOT_FOUND, f"input_dir not found: {src}")
            pano, method, n_panels = await asyncio.to_thread(_stitch_dir_sync, src, int(target_width))
            if pano is None:
                return err(ErrorCode.INVALID_INPUT, f"Need at least 2 valid panels to stitch (found {n_panels}).")
            dest = Path(output_path) if output_path else (src / f"{k}_stitched.jpg")
            werr = await asyncio.to_thread(write_image, dest, pano, jpeg_quality=94)
            if werr:
                return err(ErrorCode.DEVICE_ERROR, werr)
            return ok(kind=k, action="stitch", method=method, panels_used=n_panels, output_path=str(dest), shape=list(pano.shape))
        return err(ErrorCode.INVALID_INPUT, f"Unknown mosaic action {action!r}.")

    @mcp.tool()
    def post_process(
        action: str = "reject_bad",
        input_path: str = "",
        output_path: str = "",
        title: str = "Seestar Capture",
        subtitle: str = "",
        blur_strength: int = 31,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Post-processing: action='reject_bad' (moves bad frames to rejected/) | 'annotate'."""
        a = action.strip().lower()
        if not input_path or not input_path.strip():
            return err(ErrorCode.INVALID_INPUT, "input_path is required.")
        src = Path(input_path)
        if not src.exists():
            return err(ErrorCode.NOT_FOUND, f"Path not found: {src}")
        if _cv2 is None or _np is None:
            return err(ErrorCode.DEPENDENCY_MISSING, "opencv-python is required for post_process.")

        if a == "reject_bad":
            if not src.is_dir():
                return err(ErrorCode.INVALID_INPUT, f"reject_bad requires a directory path (got {src}).")
            imgs = list_images(src)
            with ThreadPoolExecutor(max_workers=4) as ex:
                loaded = list(ex.map(lambda f: (f, read_image(f)), imgs))
            valid = [(f, im) for f, im in loaded if im is not None]
            scores = batch_score_frames([im for _, im in valid], max_workers=4)
            bad_files = [f for (f, _), sc in zip(valid, scores, strict=True) if not sc["keep"]]
            moved: list[str] = []
            if not dry_run and bad_files:
                rej_dir = src / "rejected"
                rej_dir.mkdir(exist_ok=True)
                for bf in bad_files:
                    dest = rej_dir / bf.name
                    if dest.exists():
                        dest = rej_dir / f"{bf.stem}_{len(moved) + 1}{bf.suffix}"
                    shutil.move(str(bf), str(dest))
                    moved.append(str(dest))
            return ok(
                action=a,
                dry_run=dry_run,
                scanned=len(valid),
                bad_count=len(bad_files),
                kept_count=len(valid) - len(bad_files),
                moved_files=moved,
            )

        if a == "annotate":
            if not src.is_file():
                return err(ErrorCode.INVALID_INPUT, f"annotate requires an image file path (got {src}).")
            img = read_image(src)
            if img is None:
                return err(ErrorCode.INVALID_INPUT, f"Could not read image: {src}")
            dest = Path(output_path) if output_path else src.with_name(f"{src.stem}_annotated.jpg")
            clean_title = re.sub(r"\s+", " ", title).strip()
            out_img = _annotate_postcard(img, clean_title, subtitle=subtitle)
            werr = write_image(dest, out_img, jpeg_quality=94)
            if werr:
                return err(ErrorCode.DEVICE_ERROR, werr)
            return ok(action=a, output_path=str(dest))

        return err(ErrorCode.INVALID_INPUT, f"Unknown post_process action {action!r}.")
