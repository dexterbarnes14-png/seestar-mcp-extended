"""Live view, dual-camera ping-pong, context locator box, video, timelapse, burst, and wildlife tools (Phase 2)."""

from __future__ import annotations

import asyncio
import base64
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from seestar_mcp._ext_common import (
    S30_PLUS_TELE_FOV_DEG,
    S30_PLUS_WIDE_FOV_DEG,
    alpaca_method,
    check_solar_safety,
    ensure_media_dir,
    fetch_live_stream_jpeg,
    iter_mjpeg_frames,
    load_state,
    save_state,
    start_background_job,
    timestamp_slug,
)
from seestar_mcp.safety import require_confirm
from seestar_mcp.tools.movement import (
    play_sound_tool,
    scope_goto_altaz_tool,
    set_view_mode_tool,
)


def _decode_jpeg(jpeg_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _resize_max(img: np.ndarray, max_px: int) -> np.ndarray:
    h, w = img.shape[:2]
    longest = max(h, w)
    if max_px <= 0 or longest <= max_px:
        return img
    scale = max_px / float(longest)
    return cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))


def _apply_crop(img: np.ndarray, crop_box: list[int] | None) -> np.ndarray:
    if not crop_box or len(crop_box) != 4:
        return img
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in crop_box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return img
    return img[y1:y2, x1:x2]


def _encode_jpeg_b64(img: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def render_context_overlay(
    wide_img: np.ndarray,
    tele_img: np.ndarray,
    label: str = "",
    pip_inset: bool = True,
    dx: float = 0.0,
    dy: float = 0.0,
    tele_fov_deg: float = S30_PLUS_TELE_FOV_DEG,
    wide_fov_deg: float = S30_PLUS_WIDE_FOV_DEG,
) -> np.ndarray:
    """Draw the proportional telephoto bounding box on the wide-angle frame + optional PiP inset."""
    canvas = wide_img.copy()
    wh, ww = canvas.shape[:2]

    ratio = max(0.02, min(0.9, tele_fov_deg / wide_fov_deg))
    box_w = max(12, int(round(ww * ratio)))
    box_h = max(12, int(round(wh * ratio)))

    cx = int(round(ww / 2.0 + dx))
    cy = int(round(wh / 2.0 + dy))
    x1 = max(0, min(ww - box_w, cx - box_w // 2))
    y1 = max(0, min(wh - box_h, cy - box_h // 2))
    x2 = x1 + box_w
    y2 = y1 + box_h

    # High-contrast locator box + crosshair ticks
    color = (0, 235, 255)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 0), 4)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

    caption = label or f"TELE {tele_fov_deg:.1f}°"
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_y = y1 - 10 if y1 > 28 else y2 + 22
    cv2.putText(canvas, caption, (x1, text_y), font, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, caption, (x1, text_y), font, 0.55, color, 1, cv2.LINE_AA)

    if pip_inset:
        inset_w = max(140, int(ww * 0.28))
        th, tw = tele_img.shape[:2]
        inset_h = max(80, int(inset_w * (th / max(1, tw))))
        inset = cv2.resize(tele_img, (inset_w, inset_h))
        pad = 16
        ix1 = ww - inset_w - pad
        iy1 = pad
        ix2 = ix1 + inset_w
        iy2 = iy1 + inset_h
        if ix1 > 0 and iy2 < wh:
            # Callout lines linking the box to the PiP inset
            cv2.line(canvas, (x2, y1), (ix1, iy1), color, 1, cv2.LINE_AA)
            cv2.line(canvas, (x2, y2), (ix1, iy2), color, 1, cv2.LINE_AA)
            canvas[iy1:iy2, ix1:ix2] = inset
            cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), color, 2)

    return canvas


async def get_live_frame_tool(
    camera: str = "tele",
    max_px: int = 1024,
    crop_box: list[int] | None = None,
    return_base64: bool = True,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Zero-storage live frame grab from the RTSP/stream buffer (no photo saved to Seestar or disk)."""
    cam = camera.strip().lower()
    if cam not in {"tele", "wide"}:
        return {"ok": False, "error": "camera must be 'tele' or 'wide'"}
    if cam == "wide":
        await set_view_mode_tool("wide", telescope_id=telescope_id)
        await asyncio.sleep(0.4)

    jpeg_bytes, err = await fetch_live_stream_jpeg(telescope_id=telescope_id)
    if jpeg_bytes is None:
        return {"ok": False, "error": f"Could not grab live frame: {err}"}

    img = _decode_jpeg(jpeg_bytes)
    if img is None:
        return {"ok": False, "error": "Failed to decode live JPEG frame"}

    img = _apply_crop(img, crop_box)
    img = _resize_max(img, max_px)
    h, w = img.shape[:2]
    result: dict[str, Any] = {
        "ok": True,
        "camera": cam,
        "width": w,
        "height": h,
        "stored_to_disk": False,
        "fov_deg": S30_PLUS_WIDE_FOV_DEG if cam == "wide" else S30_PLUS_TELE_FOV_DEG,
    }
    if return_base64:
        result["jpeg_base64"] = _encode_jpeg_b64(img, quality=82)
    return result


async def watch_dual_live_tool(
    dwell_s: float = 1.0,
    cycles: int = 2,
    save_dir: str = "",
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Rapid wide-angle -> telephoto ping-pong live watch (S30 Plus workaround for dual-camera viewing)."""
    frames: list[dict[str, Any]] = []
    out_dir = ensure_media_dir(save_dir, subdir="dual_live") if save_dir else None
    n_cycles = max(1, min(20, int(cycles)))
    dwell = max(0.3, min(10.0, float(dwell_s)))

    for i in range(n_cycles):
        for cam in ("wide", "tele"):
            mode = "wide" if cam == "wide" else "scenery"
            mode_res = await set_view_mode_tool(mode, telescope_id=telescope_id)
            if mode_res.get("connection_error"):
                return {
                    "ok": False,
                    "error": f"Device unreachable during watch_dual_live: {mode_res.get('error')}",
                    "frames": frames,
                }
            await asyncio.sleep(dwell)
            jpeg_bytes, err = await fetch_live_stream_jpeg(telescope_id=telescope_id)
            entry: dict[str, Any] = {"cycle": i + 1, "camera": cam, "timestamp": time.time()}
            if jpeg_bytes:
                entry["ok"] = True
                entry["bytes"] = len(jpeg_bytes)
                if out_dir is not None:
                    p = out_dir / f"c{i+1:02d}_{cam}_{timestamp_slug()}.jpg"
                    p.write_bytes(jpeg_bytes)
                    entry["saved_to"] = str(p)
            else:
                entry["ok"] = False
                entry["error"] = err
                frames.append(entry)
                return {
                    "ok": False,
                    "error": f"Imaging server unreachable during watch_dual_live: {err}",
                    "frames": frames,
                }
            frames.append(entry)

    return {
        "ok": True,
        "note": "S30 Plus switches sequentially between wide-angle and telephoto (~1-2s gap).",
        "cycles": n_cycles,
        "frames": frames,
    }


async def detect_motion_in_live_tool(
    duration_s: float = 5.0,
    camera: str = "wide",
    min_area: int = 200,
    sample_interval_s: float = 0.25,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Run OpenCV motion/centroid detection on the in-memory live feed and return angular offsets."""
    cam = camera.strip().lower()
    fov_deg = S30_PLUS_WIDE_FOV_DEG if cam == "wide" else S30_PLUS_TELE_FOV_DEG
    if cam == "wide":
        await set_view_mode_tool("wide", telescope_id=telescope_id)
        await asyncio.sleep(0.4)

    subtractor = cv2.createBackgroundSubtractorMOG2(history=20, varThreshold=28, detectShadows=False)
    detections: list[dict[str, Any]] = []
    deadline = time.monotonic() + max(1.0, min(60.0, float(duration_s)))
    frames_checked = 0
    consecutive_failures = 0

    while time.monotonic() < deadline:
        jpeg_bytes, err = await fetch_live_stream_jpeg(telescope_id=telescope_id)
        if jpeg_bytes:
            consecutive_failures = 0
            frame = _decode_jpeg(jpeg_bytes)
            if frame is not None:
                frames_checked += 1
                h, w = frame.shape[:2]
                mask = subtractor.apply(frame)
                mask = cv2.medianBlur(mask, 5)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if frames_checked > 2:  # let background model settle
                    for cnt in contours:
                        area = cv2.contourArea(cnt)
                        if area < min_area:
                            continue
                        x, y, bw, bh = cv2.boundingRect(cnt)
                        cx, cy = x + bw / 2.0, y + bh / 2.0
                        dx_deg = ((cx - w / 2.0) / max(1.0, w)) * fov_deg
                        dy_deg = ((h / 2.0 - cy) / max(1.0, h)) * fov_deg
                        detections.append(
                            {
                                "frame": frames_checked,
                                "bbox": [int(x), int(y), int(bw), int(bh)],
                                "area": round(float(area), 1),
                                "offset_az_deg": round(dx_deg, 2),
                                "offset_alt_deg": round(dy_deg, 2),
                            }
                        )
        else:
            consecutive_failures += 1
            if consecutive_failures >= 2 and frames_checked == 0:
                return {"ok": False, "error": f"Live stream unreachable: {err}", "frames_checked": 0}
        await asyncio.sleep(max(0.05, float(sample_interval_s)))

    return {
        "ok": True,
        "camera": cam,
        "frames_checked": frames_checked,
        "detection_count": len(detections),
        "detections": detections[:50],
    }


async def capture_snapshot_tool(
    save_path: str = "",
    crop_box: list[int] | None = None,
    camera: str = "tele",
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Capture and save a single still frame from the live stream to disk."""
    cam = camera.strip().lower()
    if cam == "wide":
        await set_view_mode_tool("wide", telescope_id=telescope_id)
        await asyncio.sleep(0.4)
    jpeg_bytes, err = await fetch_live_stream_jpeg(telescope_id=telescope_id)
    if jpeg_bytes is None:
        return {"ok": False, "error": err}
    img = _decode_jpeg(jpeg_bytes)
    if img is None:
        return {"ok": False, "error": "Failed to decode JPEG"}
    img = _apply_crop(img, crop_box)
    out_file = (
        Path(save_path)
        if save_path
        else ensure_media_dir(subdir="snapshots") / f"snap_{cam}_{timestamp_slug()}.jpg"
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_file), img)
    h, w = img.shape[:2]
    return {"ok": True, "saved_to": str(out_file), "width": w, "height": h, "camera": cam}


async def capture_with_context_box_tool(
    label: str = "",
    pip_inset: bool = True,
    save_dir: str = "",
    restore_mode: str = "scenery",
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Take a telephoto shot + wide-angle context shot, render proportional bounding box, and restore mode."""
    out_dir = ensure_media_dir(save_dir, subdir=f"context_{timestamp_slug()}")

    # 1. Capture telephoto frame
    tele_bytes, tele_err = await fetch_live_stream_jpeg(telescope_id=telescope_id)
    if tele_bytes is None:
        return {"ok": False, "error": f"Telephoto frame failed: {tele_err}"}
    tele_img = _decode_jpeg(tele_bytes)
    if tele_img is None:
        return {"ok": False, "error": "Failed to decode telephoto JPEG"}

    # 2. Switch to wide-angle and grab context frame (~1-2s gap on S30 Plus)
    await set_view_mode_tool("wide", telescope_id=telescope_id)
    await asyncio.sleep(1.0)
    wide_bytes, wide_err = await fetch_live_stream_jpeg(telescope_id=telescope_id)
    if restore_mode:
        await set_view_mode_tool(restore_mode, telescope_id=telescope_id)
    if wide_bytes is None:
        return {"ok": False, "error": f"Wide-angle frame failed: {wide_err}"}
    wide_img = _decode_jpeg(wide_bytes)
    if wide_img is None:
        return {"ok": False, "error": "Failed to decode wide-angle JPEG"}

    # 3. Render composite with saved dual-camera offset calibration
    cal = load_state().get("dual_camera_offset", {})
    overlay = render_context_overlay(
        wide_img=wide_img,
        tele_img=tele_img,
        label=label,
        pip_inset=pip_inset,
        dx=float(cal.get("dx", 0.0)),
        dy=float(cal.get("dy", 0.0)),
    )

    tele_path = out_dir / "tele_full.jpg"
    wide_path = out_dir / "wide_context.jpg"
    overlay_path = out_dir / "context_overlay.jpg"
    cv2.imwrite(str(tele_path), tele_img)
    cv2.imwrite(str(wide_path), wide_img)
    cv2.imwrite(str(overlay_path), overlay)

    return {
        "ok": True,
        "tele_path": str(tele_path),
        "wide_path": str(wide_path),
        "overlay_path": str(overlay_path),
        "calibrated": bool(cal.get("calibrated", False)),
        "restored_mode": restore_mode,
        "box_scale_pct": round((S30_PLUS_TELE_FOV_DEG / S30_PLUS_WIDE_FOV_DEG) * 100.0, 2),
    }


async def calibrate_dual_camera_offset_tool(
    save: bool = True,
    min_confidence: float = 0.55,
    restore_mode: str = "scenery",
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Compute pixel offset (dx, dy) between telephoto and wide-angle lenses via template matching."""
    tele_bytes, tele_err = await fetch_live_stream_jpeg(telescope_id=telescope_id)
    if tele_bytes is None:
        return {"ok": False, "error": f"Telephoto frame failed: {tele_err}"}
    await set_view_mode_tool("wide", telescope_id=telescope_id)
    await asyncio.sleep(1.0)
    wide_bytes, wide_err = await fetch_live_stream_jpeg(telescope_id=telescope_id)
    if restore_mode:
        await set_view_mode_tool(restore_mode, telescope_id=telescope_id)
    if wide_bytes is None:
        return {"ok": False, "error": f"Wide-angle frame failed: {wide_err}"}

    tele_img = _decode_jpeg(tele_bytes)
    wide_img = _decode_jpeg(wide_bytes)
    if tele_img is None or wide_img is None:
        return {"ok": False, "error": "Failed to decode camera frames"}

    wh, ww = wide_img.shape[:2]
    ratio = S30_PLUS_TELE_FOV_DEG / S30_PLUS_WIDE_FOV_DEG
    tmpl_w = max(12, int(round(ww * ratio)))
    tmpl_h = max(12, int(round(wh * ratio)))
    tmpl = cv2.resize(tele_img, (tmpl_w, tmpl_h))

    wide_gray = cv2.cvtColor(wide_img, cv2.COLOR_BGR2GRAY)
    tmpl_gray = cv2.cvtColor(tmpl, cv2.COLOR_BGR2GRAY)
    res = cv2.matchTemplate(wide_gray, tmpl_gray, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)

    cx = max_loc[0] + tmpl_w / 2.0
    cy = max_loc[1] + tmpl_h / 2.0
    dx = cx - ww / 2.0
    dy = cy - wh / 2.0

    ok_match = float(max_val) >= float(min_confidence)
    cal = {
        "dx": round(float(dx), 2),
        "dy": round(float(dy), 2),
        "rotation_deg": 0.0,
        "confidence": round(float(max_val), 3),
        "min_confidence": float(min_confidence),
        "calibrated": bool(ok_match),
    }
    if save and ok_match:
        state = load_state()
        state["dual_camera_offset"] = cal
        save_state(state)

    return {"ok": True, "calibration": cal, "saved": bool(save and ok_match)}


async def record_video_tool(
    duration_s: float = 10.0,
    output_path: str = "",
    fps: float = 15.0,
    stabilize: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Record live MJPEG stream (/{id}/vid on port 7556) with snapshot fallback and real-time FPS calibration."""
    dur = max(1.0, min(600.0, float(duration_s)))
    target_fps = max(1.0, min(60.0, float(fps)))
    out_file = (
        Path(output_path)
        if output_path
        else ensure_media_dir(subdir="videos") / f"video_{timestamp_slug()}.mp4"
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)

    captured_frames: list[np.ndarray] = []
    prev_gray: np.ndarray | None = None
    start_t = time.monotonic()
    deadline = start_t + dur
    source = "mjpeg_vid"

    def _stabilize(frame: np.ndarray) -> np.ndarray:
        nonlocal prev_gray
        h, w = frame.shape[:2]
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if stabilize and prev_gray is not None:
            try:
                shift, _ = cv2.phaseCorrelate(np.float32(prev_gray), np.float32(curr_gray))
                mat = np.float32([[1, 0, -shift[0]], [0, 1, -shift[1]]])
                frame = cv2.warpAffine(frame, mat, (w, h))
            except Exception:
                pass
        if stabilize:
            prev_gray = curr_gray
        return frame

    try:
        async for jpeg_bytes in iter_mjpeg_frames(telescope_id=telescope_id, timeout_s=min(15.0, dur + 5.0)):
            frame = _decode_jpeg(jpeg_bytes)
            if frame is not None:
                captured_frames.append(_stabilize(frame))
            if time.monotonic() >= deadline:
                break
    except Exception:
        source = "snapshot_fallback"

    if not captured_frames:
        source = "snapshot_fallback"
        interval = 1.0 / target_fps
        consecutive_failures = 0
        while time.monotonic() < deadline:
            t0 = time.monotonic()
            jpeg_bytes, err = await fetch_live_stream_jpeg(telescope_id=telescope_id)
            if jpeg_bytes:
                consecutive_failures = 0
                frame = _decode_jpeg(jpeg_bytes)
                if frame is not None:
                    captured_frames.append(_stabilize(frame))
            else:
                consecutive_failures += 1
                if consecutive_failures >= 2 and not captured_frames:
                    return {"ok": False, "error": f"Live stream unreachable: {err}"}
            sleep_s = interval - (time.monotonic() - t0)
            if sleep_s > 0:
                await asyncio.sleep(sleep_s)

    if not captured_frames:
        return {"ok": False, "error": "No live frames received during recording window."}

    elapsed_s = max(0.2, time.monotonic() - start_t)
    actual_fps = max(1.0, min(60.0, len(captured_frames) / elapsed_s))
    h, w = captured_frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_file), fourcc, actual_fps, (w, h))
    for frame in captured_frames:
        writer.write(frame)
    writer.release()

    return {
        "ok": True,
        "source": source,
        "output_path": str(out_file),
        "frames_written": len(captured_frames),
        "elapsed_s": round(elapsed_s, 2),
        "actual_fps": round(actual_fps, 2),
        "stabilized": stabilize,
    }


async def capture_timelapse_tool(
    interval_s: float = 5.0,
    count: int = 12,
    output_path: str = "",
    fps: float = 15.0,
    background: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Capture periodic frames and compile them into an MP4 timelapse (supports background=true)."""
    if background:
        return start_background_job(
            "timelapse",
            lambda: capture_timelapse_tool(
                interval_s=interval_s,
                count=count,
                output_path=output_path,
                fps=fps,
                background=False,
                telescope_id=telescope_id,
            ),
        )
    n = max(2, min(1000, int(count)))
    gap = max(0.5, min(3600.0, float(interval_s)))
    out_file = (
        Path(output_path)
        if output_path
        else ensure_media_dir(subdir="timelapse") / f"timelapse_{timestamp_slug()}.mp4"
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)

    writer: cv2.VideoWriter | None = None
    captured = 0
    consecutive_failures = 0
    for i in range(n):
        jpeg_bytes, err = await fetch_live_stream_jpeg(telescope_id=telescope_id)
        if jpeg_bytes:
            consecutive_failures = 0
            frame = _decode_jpeg(jpeg_bytes)
            if frame is not None:
                h, w = frame.shape[:2]
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_file), fourcc, float(fps), (w, h))
                writer.write(frame)
                captured += 1
        else:
            consecutive_failures += 1
            if consecutive_failures >= 2 and captured == 0:
                return {"ok": False, "error": f"Live stream unreachable for timelapse: {err}"}
        if i < n - 1:
            await asyncio.sleep(gap)

    if writer is not None:
        writer.release()
    if captured == 0:
        return {"ok": False, "error": "No frames captured for timelapse."}
    return {"ok": True, "output_path": str(out_file), "frames_captured": captured, "interval_s": gap}


async def capture_burst_tool(
    count: int = 5,
    interval_ms: int = 250,
    output_dir: str = "",
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Rapid burst capture for fast-moving subjects (birds, planes, Moon transits)."""
    n = max(1, min(100, int(count)))
    gap_s = max(0.02, float(interval_ms) / 1000.0)
    out_dir = ensure_media_dir(output_dir, subdir=f"burst_{timestamp_slug()}")
    saved: list[str] = []
    consecutive_failures = 0
    for i in range(n):
        jpeg_bytes, err = await fetch_live_stream_jpeg(telescope_id=telescope_id)
        if jpeg_bytes:
            consecutive_failures = 0
            p = out_dir / f"frame_{i+1:03d}.jpg"
            p.write_bytes(jpeg_bytes)
            saved.append(str(p))
        else:
            consecutive_failures += 1
            if consecutive_failures >= 2 and not saved:
                return {"ok": False, "error": f"Live stream unreachable for burst: {err}"}
        if i < n - 1:
            await asyncio.sleep(gap_s)
    return {"ok": bool(saved), "count": len(saved), "output_dir": str(out_dir), "files": saved}


async def start_wildlife_watch_tool(
    duration_s: float = 60.0,
    min_motion_area: int = 350,
    clip_s: float = 6.0,
    out_dir: str = "",
    focus_preset: str = "",
    play_alert: bool = False,
    background: bool = False,
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Wildlife Mode: watches live stream with motion detection and records clips + thumbnails on triggers."""
    gated = require_confirm(
        "start_wildlife_watch",
        confirm,
        "start_wildlife_watch runs an autonomous monitoring loop; pass confirm=true to start.",
    )
    if gated:
        return gated
    if background:
        return start_background_job(
            "wildlife_watch",
            lambda: start_wildlife_watch_tool(
                duration_s=duration_s,
                min_motion_area=min_motion_area,
                clip_s=clip_s,
                out_dir=out_dir,
                focus_preset=focus_preset,
                play_alert=play_alert,
                background=False,
                confirm=True,
                telescope_id=telescope_id,
            ),
        )

    await set_view_mode_tool("scenery", telescope_id=telescope_id)
    if focus_preset:
        await load_focus_preset_tool(focus_preset, telescope_id=telescope_id)

    save_root = ensure_media_dir(out_dir, subdir=f"wildlife_{timestamp_slug()}")
    subtractor = cv2.createBackgroundSubtractorMOG2(history=25, varThreshold=30, detectShadows=False)
    clips: list[dict[str, Any]] = []
    deadline = time.monotonic() + max(5.0, min(3600.0, float(duration_s)))
    checked = 0

    while time.monotonic() < deadline:
        jpeg_bytes, _ = await fetch_live_stream_jpeg(telescope_id=telescope_id)
        if jpeg_bytes:
            frame = _decode_jpeg(jpeg_bytes)
            if frame is not None:
                checked += 1
                mask = subtractor.apply(frame)
                mask = cv2.medianBlur(mask, 5)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                max_area = max((cv2.contourArea(c) for c in contours), default=0.0)
                if checked > 4 and max_area >= min_motion_area:
                    slug = timestamp_slug()
                    thumb = save_root / f"wildlife_{slug}_thumb.jpg"
                    cv2.imwrite(str(thumb), frame)
                    if play_alert:
                        await play_sound_tool(80, telescope_id=telescope_id)
                    clip_path = save_root / f"wildlife_{slug}.mp4"
                    rec = await record_video_tool(
                        duration_s=clip_s,
                        output_path=str(clip_path),
                        telescope_id=telescope_id,
                    )
                    clips.append(
                        {
                            "timestamp": slug,
                            "max_motion_area": round(float(max_area), 1),
                            "thumbnail": str(thumb),
                            "video": rec.get("output_path"),
                            "recorded_ok": rec.get("ok", False),
                        }
                    )
        await asyncio.sleep(0.25)

    return {
        "ok": True,
        "frames_checked": checked,
        "triggers": len(clips),
        "output_dir": str(save_root),
        "clips": clips,
    }


async def save_focus_preset_tool(
    name: str,
    step: int | None = None,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Save a named focus step preset (e.g., infinity_day, trees_200m, feeder_50m, astro)."""
    if step is None:
        res = await alpaca_method("get_focuser_position", {}, telescope_id=telescope_id)
        if not res.get("ok"):
            return res
        val = res.get("value")
        if isinstance(val, dict):
            step = int(val.get("result", val.get("position", 0)))
        else:
            step = int(val or 0)
    state = load_state()
    state["focus_presets"][name] = int(step)
    save_state(state)
    return {"ok": True, "preset": name, "step": int(step)}


async def load_focus_preset_tool(name: str, telescope_id: int = 1) -> dict[str, Any]:
    """Move the focuser to a previously saved focus preset step."""
    state = load_state()
    presets = state.get("focus_presets", {})
    if name not in presets:
        return {"ok": False, "error": f"Unknown preset '{name}'. Available: {sorted(presets)}"}
    step = int(presets[name])
    res = await alpaca_method("move_focuser", {"step": step, "ret_step": True}, telescope_id=telescope_id)
    res["preset"] = name
    res["target_step"] = step
    return res


async def list_focus_presets_tool() -> dict[str, Any]:
    """List all saved focus presets."""
    return {"ok": True, "presets": load_state().get("focus_presets", {})}


async def scan_pan_sweep_tool(
    start_az: float,
    end_az: float,
    step_deg: float = 15.0,
    alt_deg: float = 10.0,
    dwell_s: float = 2.0,
    out_dir: str = "",
    solar_filter_confirmed: bool = False,
    background: bool = False,
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Motorized horizon/treeline pan sweep capturing a still at each azimuth step."""
    gated = require_confirm(
        "scan_pan_sweep",
        confirm,
        "scan_pan_sweep moves the mount across multiple azimuths; pass confirm=true to start.",
    )
    if gated:
        return gated
    if background:
        return start_background_job(
            "pan_sweep",
            lambda: scan_pan_sweep_tool(
                start_az=start_az,
                end_az=end_az,
                step_deg=step_deg,
                alt_deg=alt_deg,
                dwell_s=dwell_s,
                out_dir=out_dir,
                solar_filter_confirmed=solar_filter_confirmed,
                background=False,
                confirm=True,
                telescope_id=telescope_id,
            ),
        )

    step = max(2.0, abs(float(step_deg)))
    direction = 1.0 if end_az >= start_az else -1.0
    az_list: list[float] = []
    cur = float(start_az)
    while (direction > 0 and cur <= end_az + 1e-6) or (direction < 0 and cur >= end_az - 1e-6):
        az_list.append(cur % 360.0)
        cur += direction * step

    # Pre-check every step against solar keep-out cone
    for az in az_list:
        blocked = check_solar_safety(alt_deg, az, solar_filter_confirmed=solar_filter_confirmed)
        if blocked:
            blocked["blocked_az_deg"] = round(az, 2)
            return blocked

    save_root = ensure_media_dir(out_dir, subdir=f"sweep_{timestamp_slug()}")
    shots: list[dict[str, Any]] = []
    for az in az_list:
        goto_res = await scope_goto_altaz_tool(
            alt_deg=alt_deg,
            az_deg=az,
            solar_filter_confirmed=solar_filter_confirmed,
            telescope_id=telescope_id,
        )
        await asyncio.sleep(max(0.5, float(dwell_s)))
        snap = await capture_snapshot_tool(
            save_path=str(save_root / f"az_{az:05.1f}_alt_{alt_deg:04.1f}.jpg"),
            telescope_id=telescope_id,
        )
        shots.append({"az_deg": round(az, 1), "goto_ok": goto_res.get("ok", False), "snapshot": snap})

    return {"ok": True, "output_dir": str(save_root), "shots": shots}


def register(mcp: Any) -> None:
    mcp.tool(name="get_live_frame")(get_live_frame_tool)
    mcp.tool(name="watch_dual_live")(watch_dual_live_tool)
    mcp.tool(name="detect_motion_in_live")(detect_motion_in_live_tool)
    mcp.tool(name="capture_snapshot")(capture_snapshot_tool)
    mcp.tool(name="capture_with_context_box")(capture_with_context_box_tool)
    mcp.tool(name="calibrate_dual_camera_offset")(calibrate_dual_camera_offset_tool)
    mcp.tool(name="record_video")(record_video_tool)
    mcp.tool(name="capture_timelapse")(capture_timelapse_tool)
    mcp.tool(name="capture_burst")(capture_burst_tool)
    mcp.tool(name="start_wildlife_watch")(start_wildlife_watch_tool)
    mcp.tool(name="save_focus_preset")(save_focus_preset_tool)
    mcp.tool(name="load_focus_preset")(load_focus_preset_tool)
    mcp.tool(name="list_focus_presets")(list_focus_presets_tool)
    mcp.tool(name="scan_pan_sweep")(scan_pan_sweep_tool)
