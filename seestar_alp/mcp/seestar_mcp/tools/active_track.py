"""Fast, low-latency ActiveTrack for humans, dogs, birds & planes on Seestar S30 Plus.

Designed for minimal loop overhead:
- Downscales frames to 320px wide for sub-5ms tracking updates
- Uses fastest available OpenCV tracker (KCF -> CSRT -> fast template matching fallback)
- Applies velocity deadband before sending scope_speed_move (avoids flooding Wi-Fi HTTP/RPC)
- Live digital zoom (1.0x - 4.0x) adjustable mid-session via set_active_track_zoom
- Lost-subject / behind-tree memory: brief look-ahead along last (vx, vy), then HOLDS position
  right where the subject disappeared instead of spinning blindly.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from datetime import datetime, timezone
from typing import Any

import cv2
import httpx
import numpy as np

from seestar_mcp._ext_common import (
    imaging_base_url,
    load_state,
    start_background_job,
    timestamp_slug,
)
from seestar_mcp.safety import require_confirm
from seestar_mcp.tools.library import resolve_unsorted_bundle
from seestar_mcp.tools.movement import scope_speed_move_tool, set_view_mode_tool

# Live adjustable session state (updated instantly by set_active_track_zoom)
_ACTIVE_STATE: dict[str, Any] = {
    "running": False,
    "zoom_level": 1.0,
    "active_camera": "wide",
    "auto_switch_tele": True,
    "subject_type": "auto",
    "status": "idle",
    "last_center_norm": None,
    "last_bbox_norm": None,
    "last_velocity_norm_s": [0.0, 0.0],
    "frames_tracked": 0,
    "frames_lost": 0,
}

# Tuned per-subject tracking profiles (gain, deadband, look-ahead seconds)
_SUBJECT_PROFILES: dict[str, dict[str, float]] = {
    "auto": {"gain": 1.0, "deadband": 0.05, "lookahead_s": 3.0, "max_speed": 900.0},
    "human": {"gain": 1.0, "deadband": 0.05, "lookahead_s": 3.5, "max_speed": 800.0},
    "dog": {"gain": 1.35, "deadband": 0.04, "lookahead_s": 2.5, "max_speed": 1200.0},
    "bird": {"gain": 1.45, "deadband": 0.035, "lookahead_s": 2.0, "max_speed": 1440.0},
    "plane": {"gain": 1.15, "deadband": 0.03, "lookahead_s": 4.0, "max_speed": 1100.0},
}


def apply_digital_zoom(frame: np.ndarray, zoom_level: float) -> np.ndarray:
    """Fast center digital crop + Lanczos/linear upscale to simulate smooth 1.0x-4.0x zoom."""
    z = max(1.0, min(4.0, float(zoom_level)))
    if z <= 1.01:
        return frame
    h, w = frame.shape[:2]
    cw = max(32, int(round(w / z)))
    ch = max(32, int(round(h / z)))
    x0 = (w - cw) // 2
    y0 = (h - ch) // 2
    crop = frame[y0:y0 + ch, x0:x0 + cw]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)


def _create_fast_tracker(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[str, Any]:
    """Instantiate the fastest available tracker (KCF -> CSRT -> lightweight template matcher)."""
    fh, fw = frame.shape[:2]
    x, y, bw, bh = bbox
    x = max(0, min(fw - 4, int(x)))
    y = max(0, min(fh - 4, int(y)))
    bw = max(4, min(fw - x, int(bw)))
    bh = max(4, min(fh - y, int(bh)))
    safe_bbox = (x, y, bw, bh)

    for attr_name in ("TrackerKCF_create", "TrackerCSRT_create"):
        factory = getattr(cv2, attr_name, None) or getattr(getattr(cv2, "legacy", None), attr_name, None)
        if factory is not None:
            try:
                trk = factory()
                trk.init(frame, safe_bbox)
                return attr_name, trk
            except Exception:
                continue

    # Zero-dependency ultra-fast normalized cross-correlation template matcher fallback
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    tpl = gray[y:y + bh, x:x + bw].copy()
    return "fast_template_ncc", {"template": tpl, "bbox": safe_bbox}


def _update_tracker(
    backend: str,
    tracker: Any,
    frame: np.ndarray,
    min_score: float = 0.45,
) -> tuple[bool, tuple[int, int, int, int], float]:
    """Update active tracker and return (ok, (x, y, w, h), confidence)."""
    if backend != "fast_template_ncc":
        ok, box = tracker.update(frame)
        if not ok:
            return False, (0, 0, 0, 0), 0.0
        x, y, bw, bh = (int(round(v)) for v in box)
        return True, (x, y, max(4, bw), max(4, bh)), 0.85

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    tpl = tracker["template"]
    th, tw = tpl.shape[:2]
    fh, fw = gray.shape[:2]
    if th < 4 or tw < 4 or th >= fh or tw >= fw:
        return False, (0, 0, 0, 0), 0.0

    # Local search window around previous bbox for maximum speed
    px, py, pw, ph = tracker["bbox"]
    pad = max(24, max(pw, ph))
    sx0 = max(0, px - pad)
    sy0 = max(0, py - pad)
    sx1 = min(fw, px + pw + pad)
    sy1 = min(fh, py + ph + pad)
    roi = gray[sy0:sy1, sx0:sx1]
    if roi.shape[0] < th or roi.shape[1] < tw:
        return False, (0, 0, 0, 0), 0.0

    res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if float(max_val) < min_score:
        return False, (0, 0, 0, 0), float(max_val)

    nx = sx0 + int(max_loc[0])
    ny = sy0 + int(max_loc[1])
    new_box = (nx, ny, tw, th)
    tracker["bbox"] = new_box
    return True, new_box, float(max_val)


def _auto_init_bbox(frame: np.ndarray, prev_gray: np.ndarray | None = None) -> tuple[int, int, int, int]:
    """Select initial bounding box: largest moving blob if prev_gray provided, else center ROI."""
    h, w = frame.shape[:2]
    if prev_gray is not None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        diff = cv2.absdiff(prev_gray, gray)
        _, mask = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            big = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(big) >= 60:
                x, y, bw, bh = cv2.boundingRect(big)
                return (x, y, max(16, bw), max(16, bh))
    # Default: center box
    bw, bh = max(24, w // 4), max(24, h // 4)
    return ((w - bw) // 2, (h - bh) // 2, bw, bh)


def compute_pan_command(
    cx_norm: float,
    cy_norm: float,
    vx_norm_s: float = 0.0,
    vy_norm_s: float = 0.0,
    subject_type: str = "auto",
) -> tuple[int, float]:
    """Convert normalized offset (-0.5..+0.5) to native Seestar (speed 0..1440, angle_deg 0..360)."""
    prof = _SUBJECT_PROFILES.get(subject_type.lower(), _SUBJECT_PROFILES["auto"])
    dx = (float(cx_norm) - 0.5) + float(vx_norm_s) * 0.12
    dy = (float(cy_norm) - 0.5) + float(vy_norm_s) * 0.12
    mag = math.hypot(dx, dy)
    if mag < prof["deadband"]:
        return 0, 0.0
    speed = int(round(min(prof["max_speed"], max(60.0, mag * prof["gain"] * 2200.0))))
    # Mount angle: 0=right/E, 90=up/N, 180=left/W, 270=down/S
    angle_deg = math.degrees(math.atan2(-dy, dx)) % 360.0
    return speed, round(angle_deg, 1)


async def set_active_track_zoom_tool(zoom_level: float) -> dict[str, Any]:
    """Adjust live ActiveTrack digital zoom (1.0x to 4.0x) immediately without stopping tracking."""
    z = max(1.0, min(4.0, round(float(zoom_level), 2)))
    _ACTIVE_STATE["zoom_level"] = z
    return {
        "ok": True,
        "zoom_level": z,
        "active_running": bool(_ACTIVE_STATE["running"]),
        "status": _ACTIVE_STATE["status"],
        "note": "Digital crop zoom applied live (S30 Plus has fixed optics).",
    }


async def _iter_keepalive_frames(
    client: httpx.AsyncClient,
    telescope_id: int = 1,
):
    """Yield raw JPEG frames over a single persistent HTTP keep-alive connection.

    1. Streams straight off ``/{dev}/vid`` MJPEG (zero per-frame TCP/HTTP handshake).
    2. Falls back to keep-alive polling ``/{dev}/snapshot.jpg`` on the same client.
    """
    img_root = imaging_base_url()
    vid_url = f"{img_root}/{telescope_id}/vid"
    snap_url = f"{img_root}/{telescope_id}/snapshot.jpg"

    try:
        async with client.stream("GET", vid_url, timeout=httpx.Timeout(connect=1.5, read=2.5, write=1.5, pool=1.5)) as resp:
            if resp.status_code == 200:
                buf = bytearray()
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
                        frame = bytes(buf[start:end + 2])
                        del buf[:end + 2]
                        yield frame, None
                return
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        yield None, f"unreachable: {exc}"
        return
    except Exception:
        pass

    # Fallback: keep-alive snapshot polling on the exact same persistent AsyncClient
    while True:
        try:
            resp = await client.get(snap_url, timeout=1.5)
            if resp.status_code == 200 and resp.content[:2] == b"\xff\xd8":
                yield resp.content, None
            else:
                yield None, f"HTTP {resp.status_code}"
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            yield None, f"unreachable: {exc}"
            return
        except Exception as exc:
            yield None, str(exc)


async def start_active_track_tool(
    subject_type: str = "auto",
    camera: str = "wide",
    zoom_level: float = 1.0,
    auto_switch_tele_at_zoom: float = 2.0,
    duration_s: float = 60.0,
    record_output: bool = True,
    initial_bbox_norm: list[float] | None = None,
    background: bool = True,
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Fast visual ActiveTrack for humans, dogs, birds & planes with digital zoom and occlusion hold.

    Automatically switches from wide (43.5°) to telephoto (3.0°) when zoom passes
    ``auto_switch_tele_at_zoom`` (default 2.0x; set 0 to disable), and switches
    back to wide when zoom drops below the hysteresis threshold.

    If the subject disappears behind a tree/corner:
      1. Looks ahead along the last velocity vector (vx, vy) for ~2-4 seconds.
      2. If still not re-acquired, stops slewing and HOLDS right where the subject vanished.
    """
    gated = require_confirm(
        "start_active_track",
        confirm,
        "start_active_track actively slews the telescope to follow a subject; pass confirm=true to start.",
    )
    if gated:
        return gated

    stype = subject_type.strip().lower()
    if stype not in _SUBJECT_PROFILES:
        stype = "auto"
    prof = _SUBJECT_PROFILES[stype]
    zoom = max(1.0, min(4.0, float(zoom_level)))
    dur = max(5.0, min(600.0, float(duration_s)))
    switch_threshold = float(auto_switch_tele_at_zoom)
    auto_switch = switch_threshold > 0.0
    start_cam = "tele" if (camera != "wide" or (auto_switch and zoom > switch_threshold)) else "wide"

    _ACTIVE_STATE.update(
        {
            "running": True,
            "zoom_level": zoom,
            "active_camera": start_cam,
            "auto_switch_tele": auto_switch,
            "subject_type": stype,
            "status": "acquiring",
            "frames_tracked": 0,
            "frames_lost": 0,
        }
    )

    bundle = resolve_unsorted_bundle(f"activetrack_{stype}_{timestamp_slug()}")

    async def _loop() -> dict[str, Any]:
        writer: cv2.VideoWriter | None = None
        move_task: asyncio.Task[Any] | None = None

        def _dispatch_move(speed: int, angle_deg: float, dur_s: float) -> None:
            nonlocal move_task
            if move_task is not None and not move_task.done():
                return  # Previous command still in flight; skip to avoid Wi-Fi backlog
            move_task = asyncio.create_task(
                scope_speed_move_tool(
                    angle=int(round(angle_deg)) % 360,
                    speed=max(1, min(1440, int(speed))),
                    duration_s=dur_s,
                    telescope_id=telescope_id,
                )
            )

        try:
            active_cam = start_cam
            await set_view_mode_tool("wide" if active_cam == "wide" else "scenery", telescope_id=telescope_id)
            deadline = time.monotonic() + dur
            track_backend = ""
            tracker: Any = None
            prev_gray: np.ndarray | None = None
            prev_center: tuple[float, float] | None = None
            prev_zoom = zoom
            prev_box: tuple[int, int, int, int] | None = None
            prev_ts = time.monotonic()
            last_vel = (0.0, 0.0)
            lost_since: float | None = None
            last_cmd: tuple[int, float] = (0, 0.0)
            out_vid = bundle / "activetrack.mp4"
            tracked_frames = 0
            lost_events = 0
            camera_switches = 0

            limits = httpx.Limits(max_keepalive_connections=4, max_connections=6)
            async with httpx.AsyncClient(limits=limits) as client:
                async for raw_bytes, err in _iter_keepalive_frames(client, telescope_id=telescope_id):
                    if time.monotonic() >= deadline or not _ACTIVE_STATE["running"]:
                        break
                    if not raw_bytes:
                        if err and ("unreachable" in err.lower() or "connect" in err.lower()):
                            _ACTIVE_STATE["status"] = "device_unreachable"
                            break
                        await asyncio.sleep(0.05)
                        continue

                    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                    full_frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if full_frame is None or full_frame.size == 0:
                        continue

                    # Apply live adjustable digital zoom + auto wide <-> tele handoff with hysteresis
                    cur_zoom = float(_ACTIVE_STATE["zoom_level"])
                    if auto_switch:
                        down_threshold = max(1.0, switch_threshold - 0.2)
                        want_cam: str | None = None
                        if active_cam == "wide" and cur_zoom > switch_threshold:
                            want_cam = "tele"
                        elif active_cam == "tele" and camera == "wide" and cur_zoom <= down_threshold:
                            want_cam = "wide"
                        if want_cam is not None:
                            await set_view_mode_tool(
                                "scenery" if want_cam == "tele" else "wide",
                                telescope_id=telescope_id,
                            )
                            active_cam = want_cam
                            _ACTIVE_STATE["active_camera"] = active_cam
                            _ACTIVE_STATE["status"] = f"switched_to_{active_cam}"
                            camera_switches += 1
                            # Reset tracker so it cleanly re-acquires on the new lens FOV
                            tracker = None
                            prev_box = None
                            prev_center = None
                            prev_gray = None
                            lost_since = None
                            last_cmd = (0, 0.0)
                            continue

                    zoomed = apply_digital_zoom(full_frame, cur_zoom)

                    # Downscale to 320px wide for ultra-fast ~1ms tracking step
                    zh, zw = zoomed.shape[:2]
                    t_scale = 320.0 / float(max(1, zw))
                    small = cv2.resize(zoomed, (320, max(180, int(round(zh * t_scale)))), interpolation=cv2.INTER_AREA)
                    sh, sw = small.shape[:2]
                    now = time.monotonic()

                    # If live digital zoom changed mid-session, rescale bbox & re-init tracker so lock is kept
                    if tracker is not None and abs(cur_zoom - prev_zoom) > 0.05 and prev_box is not None:
                        ratio = cur_zoom / max(0.1, prev_zoom)
                        bx, by, bw, bh = prev_box
                        cx = bx + bw / 2.0
                        cy = by + bh / 2.0
                        nw = max(12, min(sw, int(round(bw * ratio))))
                        nh = max(12, min(sh, int(round(bh * ratio))))
                        ncx = sw / 2.0 + (cx - sw / 2.0) * ratio
                        ncy = sh / 2.0 + (cy - sh / 2.0) * ratio
                        re_box = (int(round(ncx - nw / 2.0)), int(round(ncy - nh / 2.0)), nw, nh)
                        track_backend, tracker = _create_fast_tracker(small, re_box)
                        prev_box = re_box
                        prev_zoom = cur_zoom

                    if tracker is None:
                        if initial_bbox_norm and len(initial_bbox_norm) == 4:
                            nx, ny, nw, nh = initial_bbox_norm
                            init_box = (
                                int(max(0, nx * sw)),
                                int(max(0, ny * sh)),
                                int(max(16, nw * sw)),
                                int(max(16, nh * sh)),
                            )
                        else:
                            init_box = _auto_init_bbox(small, prev_gray)
                        track_backend, tracker = _create_fast_tracker(small, init_box)
                        prev_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                        prev_box = init_box
                        prev_zoom = cur_zoom
                        _ACTIVE_STATE["status"] = "tracking"
                        prev_ts = now
                        continue

                    hit, box, _conf = _update_tracker(track_backend, tracker, small)
                    if hit:
                        prev_box = box
                    dt = max(0.02, now - prev_ts)
                    prev_ts = now

                    if hit:
                        lost_since = None
                        tracked_frames += 1
                        bx, by, bw, bh = box
                        cx_n = (bx + bw / 2.0) / float(sw)
                        cy_n = (by + bh / 2.0) / float(sh)
                        if prev_center is not None:
                            vx = 0.6 * last_vel[0] + 0.4 * ((cx_n - prev_center[0]) / dt)
                            vy = 0.6 * last_vel[1] + 0.4 * ((cy_n - prev_center[1]) / dt)
                            last_vel = (vx, vy)
                        prev_center = (cx_n, cy_n)
                        _ACTIVE_STATE["status"] = "tracking"
                        _ACTIVE_STATE["last_center_norm"] = [round(cx_n, 3), round(cy_n, 3)]
                        _ACTIVE_STATE["last_bbox_norm"] = [
                            round(bx / float(sw), 3),
                            round(by / float(sh), 3),
                            round(bw / float(sw), 3),
                            round(bh / float(sh), 3),
                        ]
                        _ACTIVE_STATE["last_velocity_norm_s"] = [round(last_vel[0], 3), round(last_vel[1], 3)]
                        _ACTIVE_STATE["frames_tracked"] = tracked_frames

                        spd, ang = compute_pan_command(cx_n, cy_n, last_vel[0], last_vel[1], stype)
                        # Deadband command throttle + non-blocking dispatch prevents flooding Wi-Fi
                        if spd > 0 and (abs(spd - last_cmd[0]) > 40 or abs(ang - last_cmd[1]) > 8.0):
                            _dispatch_move(spd, ang, 0.35)
                            last_cmd = (spd, ang)
                        elif spd == 0:
                            last_cmd = (0, 0.0)
                    else:
                        if lost_since is None:
                            lost_since = now
                            lost_events += 1
                        lost_elapsed = now - lost_since
                        _ACTIVE_STATE["frames_lost"] = lost_events

                        if lost_elapsed <= prof["lookahead_s"]:
                            # Phase 1: brief look-ahead in last moving direction
                            _ACTIVE_STATE["status"] = "lost_lookahead"
                            spd, ang = compute_pan_command(0.5 + last_vel[0] * 0.25, 0.5 + last_vel[1] * 0.25, 0.0, 0.0, stype)
                            if spd > 0:
                                _dispatch_move(min(spd, 600), ang, 0.3)
                        else:
                            # Phase 2: HOLD EXACTLY where the subject disappeared (no further move commands)
                            _ACTIVE_STATE["status"] = "lost_holding_position"
                            last_cmd = (0, 0.0)

                    if record_output:
                        if writer is None:
                            writer = cv2.VideoWriter(str(out_vid), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (zw, zh))
                        writer.write(zoomed)

            meta = {
                "location_label": load_state().get("location_label", "default"),
                "category": "wildlife" if stype in {"dog", "bird", "human"} else "planes",
                "subcategory": f"activetrack/{stype}",
                "target": f"ActiveTrack_{stype}",
                "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                "status": "ready",
            }
            (bundle / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            return {
                "ok": True,
                "backend": track_backend or "none",
                "stream_mode": "keepalive_mjpeg",
                "subject_type": stype,
                "final_status": _ACTIVE_STATE["status"],
                "zoom_level": _ACTIVE_STATE["zoom_level"],
                "active_camera": active_cam,
                "camera_switches": camera_switches,
                "frames_tracked": tracked_frames,
                "lost_events": lost_events,
                "bundle_dir": str(bundle),
                "video_path": str(out_vid) if writer is not None else None,
            }
        finally:
            if move_task is not None and not move_task.done():
                move_task.cancel()
            if writer is not None:
                writer.release()
            _ACTIVE_STATE["running"] = False

    if background:
        return start_background_job("active_track", _loop, total_steps=int(dur), eta_hint_s=dur)
    return await _loop()


def register(mcp: Any) -> None:
    mcp.tool(name="start_active_track")(start_active_track_tool)
    mcp.tool(name="set_active_track_zoom")(set_active_track_zoom_tool)
