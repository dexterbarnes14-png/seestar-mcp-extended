"""Built-in v2 plugin (Batch 3): Mega Photo 360°+sky, HDR Moon, burst/timelapse/pano/context, lucky stack & pro astro."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from seestar_v2.context import AppContext
from seestar_v2.core import (
    create_bundle,
    list_images,
    read_image,
    stitch_panels_to_width,
    write_image,
    write_metadata,
)
from seestar_v2.safety import ErrorCode, err, ok
from seestar_v2.vision import batch_score_frames

try:
    import cv2 as _cv2
    import numpy as _np
except ImportError:
    _cv2 = None
    _np = None

_HDR_MOON_EXPOSURES_MS = (10, 30, 80, 200, 500)

_MEGA_VARIANTS = ("hyper_360", "sky_mega", "hybrid_crisp", "custom")
_MEGA_PRESETS: dict[str, dict[str, Any]] = {
    "hyper_360": {
        "ground_panels": 12,
        "sky_panels": 12,
        "ground_lens": "wide",
        "sky_lens": "wide",
        "sky_stack_frames": 3,
        "ground_stack_frames": 1,
        "ground_rtsp_zoom": 0,
        "apply_bortle_buster": False,
        "est_resolution": "~12K (~55-75 MP)",
        "est_capture_time": "2-4 min",
    },
    "sky_mega": {
        "ground_panels": 0,
        "sky_panels": 24,
        "ground_lens": "wide",
        "sky_lens": "wide",
        "sky_stack_frames": 5,
        "ground_stack_frames": 0,
        "ground_rtsp_zoom": 0,
        "apply_bortle_buster": True,
        "est_resolution": "~45-56 MP (wide) / ~30-43 MP (tele)",
        "est_capture_time": "3-6 min",
    },
    "hybrid_crisp": {
        "ground_panels": 12,
        "sky_panels": 12,
        "ground_lens": "wide",
        "sky_lens": "tele",
        "sky_stack_frames": 5,
        "ground_stack_frames": 1,
        "ground_rtsp_zoom": 1,
        "apply_bortle_buster": True,
        "est_resolution": "~12K-16K composite",
        "est_capture_time": "3-8 min",
    },
}


def _ensure_bgr_3ch(img: Any) -> Any:
    if img.ndim == 2:
        return _cv2.cvtColor(img, _cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:
        return _cv2.cvtColor(img, _cv2.COLOR_BGRA2BGR)
    return img


def _lucky_stack_frames(frames: list[Any], keep_fraction: float = 0.35) -> tuple[Any, int]:
    scores = batch_score_frames(frames, max_workers=4)
    ranked = sorted(
        [(sc["sharpness"], i) for i, sc in enumerate(scores) if sc["keep"]],
        key=lambda x: x[0],
        reverse=True,
    )
    if not ranked:
        ranked = [(0.0, i) for i in range(len(frames))]
    keep_n = max(1, int(round(len(ranked) * max(0.05, min(1.0, keep_fraction)))))
    base_h, base_w = frames[ranked[0][1]].shape[:2]
    chosen = []
    for _, idx in ranked[:keep_n]:
        fr = _ensure_bgr_3ch(frames[idx]) if _cv2 is not None else frames[idx]
        if _cv2 is not None and fr.shape[:2] != (base_h, base_w):
            fr = _cv2.resize(fr, (base_w, base_h), interpolation=_cv2.INTER_AREA)
        chosen.append(fr.astype(_np.float32))
    avg = _np.mean(chosen, axis=0)
    return _np.clip(avg, 0, 255).astype(_np.uint8), keep_n


def _pro_stretch(img: Any) -> Any:
    """Fast auto-stretch + edge-preserving bilateral denoise (~300x faster than NLM, preserves stars)."""
    f = img.astype(_np.float32)
    lo = float(_np.percentile(f, 1.0))
    hi = float(_np.percentile(f, 99.6))
    if hi <= lo:
        return img
    norm = _np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    stretched = _np.power(norm, 0.72) * 255.0
    out = _np.clip(stretched, 0, 255).astype(_np.uint8)
    return _cv2.bilateralFilter(out, d=5, sigmaColor=25, sigmaSpace=25) if out.ndim == 3 else out


def _normalize_frame_stack(frames: list[Any]) -> tuple[list[Any], int, int]:
    """Ensure every frame is 3-channel BGR at the first frame's resolution."""
    base_h, base_w = frames[0].shape[:2]
    normed: list[Any] = []
    for fr in frames:
        bgr = _ensure_bgr_3ch(fr)
        if bgr.shape[:2] != (base_h, base_w):
            bgr = _cv2.resize(bgr, (base_w, base_h), interpolation=_cv2.INTER_AREA)
        normed.append(bgr)
    return normed, base_h, base_w


def _star_trails_stack(frames: list[Any]) -> Any:
    """Lighten (per-pixel max) blend combining wide-angle frames into crisp star trails."""
    normed, _, _ = _normalize_frame_stack(frames)
    acc = normed[0].copy()
    for fr in normed[1:]:
        acc = _np.maximum(acc, fr)
    return acc


def _render_star_trails_video(frames: list[Any], dest: Path, *, fade: float = 0.88, fps: int = 15) -> str | None:
    """Render progressive comet-fade star-trail animation as .mp4 (OpenCV) or .gif (Pillow)."""
    normed, h, w = _normalize_frame_stack(frames)
    fade_c = max(0.5, min(1.0, float(fade)))
    trail = _np.zeros((h, w, 3), dtype=_np.float32)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix.lower() == ".gif":
        try:
            from PIL import Image
        except ImportError:
            return "Pillow is required for .gif output; use .mp4 instead."
        pil_frames = []
        for fr in normed:
            trail = _np.maximum(trail * fade_c, fr.astype(_np.float32))
            rgb = _cv2.cvtColor(_np.clip(trail, 0, 255).astype(_np.uint8), _cv2.COLOR_BGR2RGB)
            pil_frames.append(Image.fromarray(rgb))
        pil_frames[0].save(
            str(dest),
            save_all=True,
            append_images=pil_frames[1:],
            duration=max(20, int(round(1000 / max(1, fps)))),
            loop=0,
        )
        return None
    fourcc = _cv2.VideoWriter_fourcc(*"mp4v")
    writer = _cv2.VideoWriter(str(dest), fourcc, float(max(1, fps)), (w, h))
    if not writer.isOpened():
        return f"Could not open MP4 writer for {dest}"
    try:
        for fr in normed:
            trail = _np.maximum(trail * fade_c, fr.astype(_np.float32))
            writer.write(_np.clip(trail, 0, 255).astype(_np.uint8))
    finally:
        writer.release()
    return None


def _nightscape_dual_stack(frames: list[Any]) -> tuple[Any, int]:
    """Separate moving sky from static foreground (median ground + max/bright sky w/ soft blend)."""
    normed, h, w = _normalize_frame_stack(frames)
    arr = _np.stack([fr.astype(_np.float32) for fr in normed], axis=0)
    fg_median = _np.median(arr, axis=0)
    sky_max = _np.max(arr, axis=0)
    # Detect horizon row via vertical brightness/edge drop on the median frame
    gray = _cv2.cvtColor(_np.clip(fg_median, 0, 255).astype(_np.uint8), _cv2.COLOR_BGR2GRAY)
    row_means = gray.mean(axis=1)
    # Search middle band (30%..85% height) for sharpest transition; fallback to 65%
    lo, hi = int(h * 0.30), int(h * 0.85)
    if hi > lo + 2:
        grad = _np.abs(_np.diff(row_means[lo:hi]))
        horizon_y = lo + int(_np.argmax(grad))
    else:
        horizon_y = int(h * 0.65)
    # Build smooth vertical feather mask: 1.0 = sky (top), 0.0 = foreground (bottom)
    feather = max(8, int(h * 0.05))
    ys = _np.arange(h, dtype=_np.float32)
    mask_1d = _np.clip((horizon_y + feather - ys) / max(1.0, 2.0 * feather), 0.0, 1.0)
    mask = mask_1d[:, None, None]
    blended = sky_max * mask + fg_median * (1.0 - mask)
    return _np.clip(blended, 0, 255).astype(_np.uint8), int(horizon_y)


def _drizzle_2x_stack(frames: list[Any]) -> tuple[Any, list[list[float]]]:
    """2x super-resolution drizzle stack using sub-pixel phase correlation registration."""
    normed, h, w = _normalize_frame_stack(frames)
    h2, w2 = h * 2, w * 2
    ref_up = _cv2.resize(normed[0], (w2, h2), interpolation=_cv2.INTER_CUBIC)
    ref_gray = _cv2.cvtColor(ref_up, _cv2.COLOR_BGR2GRAY).astype(_np.float32)
    acc = ref_up.astype(_np.float32)
    shifts: list[list[float]] = [[0.0, 0.0]]
    win = _cv2.createHanningWindow((w2, h2), _cv2.CV_32F)
    for fr in normed[1:]:
        up = _cv2.resize(fr, (w2, h2), interpolation=_cv2.INTER_CUBIC)
        g = _cv2.cvtColor(up, _cv2.COLOR_BGR2GRAY).astype(_np.float32)
        (dx, dy), _resp = _cv2.phaseCorrelate(ref_gray, g, win)
        # Clamp extreme spurious shifts (>10% frame size) so bad frames never smear the stack
        if abs(dx) > w2 * 0.10 or abs(dy) > h2 * 0.10 or not (_np.isfinite(dx) and _np.isfinite(dy)):
            dx, dy = 0.0, 0.0
        shifts.append([round(float(dx), 2), round(float(dy), 2)])
        m = _np.float32([[1.0, 0.0, -dx], [0.0, 1.0, -dy]])
        aligned = _cv2.warpAffine(up, m, (w2, h2), flags=_cv2.INTER_LINEAR, borderMode=_cv2.BORDER_REPLICATE)
        acc += aligned.astype(_np.float32)
    out = _np.clip(acc / float(len(normed)), 0, 255).astype(_np.uint8)
    return out, shifts


def _bortle_buster(img: Any) -> Any:
    """Light-pollution gradient removal + star-preserving denoise + gentle auto-stretch."""
    bgr = _ensure_bgr_3ch(img).astype(_np.float32)
    h, w = bgr.shape[:2]
    k = max(31, (min(h, w) // 6) | 1)
    # Estimate smooth sky-glow gradient per channel via large Gaussian blur
    bg = _cv2.GaussianBlur(bgr, (k, k), 0)
    floor = _np.percentile(bg, 15, axis=(0, 1), keepdims=True)
    flat = _np.clip(bgr - bg + floor, 0.0, 255.0)
    # Gentle percentile stretch + fast bilateral chroma/luma denoise
    lo = float(_np.percentile(flat, 1.0))
    hi = float(_np.percentile(flat, 99.6))
    if hi > lo:
        norm = _np.clip((flat - lo) / (hi - lo), 0.0, 1.0)
        flat = _np.power(norm, 0.78) * 255.0
    out = _np.clip(flat, 0, 255).astype(_np.uint8)
    return _cv2.bilateralFilter(out, d=5, sigmaColor=22, sigmaSpace=22)


def _resolution_tier(width: int) -> str:
    if width >= 14500:
        return "~16K"
    if width >= 10500:
        return "~12K"
    if width >= 7000:
        return "~8K"
    if width >= 3600:
        return "~4K"
    return "<4K"


def _decode_jpeg_bgr(jpeg_bytes: bytes) -> Any:
    if _cv2 is None or _np is None:
        return None
    arr = _np.frombuffer(jpeg_bytes, dtype=_np.uint8)
    img = _cv2.imdecode(arr, _cv2.IMREAD_COLOR)
    return img


def _resolve_mega_cfg(
    variant: str,
    ground_panels: int,
    sky_panels: int,
    lens: str,
    sky_stack_frames: int,
    ground_stack_frames: int,
    ground_rtsp_zoom: int,
    apply_bortle_buster: bool | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    v = (variant or "custom").strip().lower()
    if v not in _MEGA_VARIANTS:
        return None, err(
            ErrorCode.INVALID_INPUT,
            f"Unknown mega_photo variant {variant!r}; use hyper_360 | sky_mega | hybrid_crisp | custom.",
        )
    lens_norm = (lens or "wide").strip().lower()
    if lens_norm not in ("wide", "tele", "scenery"):
        return None, err(ErrorCode.INVALID_INPUT, f"Unknown lens {lens!r}; use wide | tele.")
    if lens_norm == "scenery":
        lens_norm = "tele"

    if v in _MEGA_PRESETS:
        preset = _MEGA_PRESETS[v]
        gp = int(preset["ground_panels"])
        sp = int(preset["sky_panels"])
        g_lens = str(preset["ground_lens"])
        s_lens = lens_norm if v == "sky_mega" else str(preset["sky_lens"])
        s_stack = int(sky_stack_frames) if int(sky_stack_frames) > 0 else int(preset["sky_stack_frames"])
        g_stack = int(ground_stack_frames) if int(ground_stack_frames) > 0 else int(preset["ground_stack_frames"])
        g_zoom = int(ground_rtsp_zoom) if int(ground_rtsp_zoom) >= 0 else int(preset["ground_rtsp_zoom"])
        bortle = bool(preset["apply_bortle_buster"]) if apply_bortle_buster is None else bool(apply_bortle_buster)
        est_res = str(preset["est_resolution"])
        est_time = str(preset["est_capture_time"])
    else:
        gp = int(ground_panels)
        sp = int(sky_panels)
        g_lens = "wide"
        s_lens = lens_norm
        s_stack = int(sky_stack_frames) if int(sky_stack_frames) > 0 else (3 if sp > 0 else 1)
        g_stack = int(ground_stack_frames) if int(ground_stack_frames) > 0 else 1
        g_zoom = int(ground_rtsp_zoom) if int(ground_rtsp_zoom) >= 0 else 0
        bortle = False if apply_bortle_buster is None else bool(apply_bortle_buster)
        est_res = "depends on panel count"
        est_time = "variable"

    return {
        "variant": v,
        "ground_panels": gp,
        "sky_panels": sp,
        "ground_lens": g_lens,
        "sky_lens": s_lens,
        "sky_stack_frames": max(1, min(8, s_stack)),
        "ground_stack_frames": max(0, min(5, g_stack)),
        "ground_rtsp_zoom": max(0, min(3, g_zoom)),
        "apply_bortle_buster": bortle,
        "est_resolution": est_res,
        "est_capture_time": est_time,
    }, None


def _blend_hybrid_crisp(
    ground_pano: Any,
    sky_plate: Any,
    *,
    dx: float = 0.0,
    dy: float = 0.0,
    rotation_deg: float = 0.0,
) -> Any:
    """Composite a crisp stacked tele sky plate above a stitched wide ground panorama with soft feathering.

    Preserves the sky plate's true relative aspect ratio instead of stretching a narrow tele patch
    across the full 360° ground width, and caps canvas growth to keep RAM bounded.
    """
    g_bgr = _ensure_bgr_3ch(ground_pano).astype(_np.float32)
    s_bgr = _ensure_bgr_3ch(sky_plate).astype(_np.float32)
    gh, gw = g_bgr.shape[:2]
    sh, sw = s_bgr.shape[:2]

    if abs(rotation_deg) > 0.05:
        rot_m = _cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), float(rotation_deg), 1.0)
        s_bgr = _cv2.warpAffine(s_bgr, rot_m, (sw, sh), borderMode=_cv2.BORDER_REFLECT_101)

    # Full-width sky plates (>=80% ground width) span the panorama; narrow tele hero patches keep native width
    if sw >= int(gw * 0.8):
        target_sw = gw
        target_sh = max(1, int(round(sh * (target_sw / float(max(1, sw))))))
    else:
        target_sw = max(1, min(gw, sw))
        target_sh = max(1, int(round(sh * (target_sw / float(max(1, sw))))))

    # Cap sky height to 1.35x ground height so narrow/tall sky plates never blow up RAM
    max_sh = max(gh, int(round(gh * 1.35)))
    if target_sh > max_sh:
        cap_scale = max_sh / float(target_sh)
        target_sh = max_sh
        target_sw = max(1, int(round(target_sw * cap_scale)))

    sky_scaled = (
        s_bgr
        if (target_sw == sw and target_sh == sh)
        else _cv2.resize(s_bgr, (target_sw, target_sh), interpolation=_cv2.INTER_CUBIC)
    )

    # Create composite canvas: ground anchored at bottom, sky plate centered/aligned above horizon
    overlap = max(12, min(int(gh * 0.18), int(target_sh * 0.35)))
    total_h = max(gh, target_sh + gh - overlap)
    canvas = _np.zeros((total_h, gw, 3), dtype=_np.float32)
    g_top = total_h - gh
    canvas[g_top:, :, :] = g_bgr

    # Horizontal placement (centered for narrow hero patch, clamped safely within canvas)
    x_center = (gw - target_sw) // 2 + int(round(dx))
    x0 = max(0, min(gw - target_sw, x_center))
    y0 = max(0, min(total_h - target_sh, int(round(dy))))

    # Smooth vertical feather at horizon seam + soft horizontal feather when sky is a narrow patch
    ys = _np.arange(target_sh, dtype=_np.float32)
    fade_y_start = max(0, target_sh - overlap)
    alpha_y = _np.ones(target_sh, dtype=_np.float32)
    if target_sh > fade_y_start:
        alpha_y[fade_y_start:] = _np.clip((target_sh - ys[fade_y_start:]) / float(max(1, target_sh - fade_y_start)), 0.0, 1.0)

    alpha_x = _np.ones(target_sw, dtype=_np.float32)
    if target_sw < gw:
        side_feather = max(8, int(target_sw * 0.10))
        xs = _np.arange(target_sw, dtype=_np.float32)
        left_ramp = _np.clip(xs / float(side_feather), 0.0, 1.0)
        right_ramp = _np.clip((target_sw - 1.0 - xs) / float(side_feather), 0.0, 1.0)
        alpha_x = _np.minimum(left_ramp, right_ramp)

    alpha = (alpha_y[:, None] * alpha_x[None, :])[:, :, None]
    base_region = canvas[y0 : y0 + target_sh, x0 : x0 + target_sw, :]
    canvas[y0 : y0 + target_sh, x0 : x0 + target_sw, :] = sky_scaled * alpha + base_region * (1.0 - alpha)
    return _np.clip(canvas, 0, 255).astype(_np.uint8)


_GENERATED_PANEL_NAMES = frozenset({"ground_stitched", "sky_plate"})


def _is_raw_mega_panel(path: Path) -> bool:
    stem = path.stem.lower()
    if stem in _GENERATED_PANEL_NAMES or stem.endswith("_stitched"):
        return False
    return True


def _detect_bundle_variant(src: Path, requested_variant: str, files: list[Path]) -> str:
    if requested_variant != "custom":
        return requested_variant
    for meta_p in (src / "metadata.json", src.parent / "metadata.json"):
        if meta_p.is_file():
            try:
                import json

                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                mv = str(meta.get("variant", "")).strip().lower()
                if mv in _MEGA_VARIANTS and mv != "custom":
                    return mv
            except (OSError, ValueError):
                pass
    has_g = any(f.name.lower().startswith("ground_") for f in files)
    has_s = any(f.name.lower().startswith("sky_") for f in files)
    if has_g and has_s:
        return "hybrid_crisp"
    return requested_variant


def _stitch_mega_sync(
    src: Path,
    *,
    variant: str = "custom",
    apply_bortle_buster: bool = False,
    dual_offset: dict[str, Any] | None = None,
) -> tuple[Any, str, int, dict[str, Any]]:
    raw_files = [f for f in list_images(src) if _is_raw_mega_panel(f)]
    eff_variant = _detect_bundle_variant(src, variant, raw_files)
    extra: dict[str, Any] = {"effective_variant": eff_variant}
    if eff_variant == "hybrid_crisp":
        g_files = [f for f in raw_files if f.name.lower().startswith("ground_")]
        s_files = [f for f in raw_files if f.name.lower().startswith("sky_")]
        if g_files and s_files:
            with ThreadPoolExecutor(max_workers=4) as ex:
                g_panels = [p for p in ex.map(read_image, g_files) if p is not None]
                s_panels = [p for p in ex.map(read_image, s_files) if p is not None]
            if g_panels and s_panels:
                g_pano = g_panels[0] if len(g_panels) == 1 else stitch_panels_to_width(g_panels, target_width=0)[0]
                s_plate = s_panels[0] if len(s_panels) == 1 else stitch_panels_to_width(s_panels, target_width=0)[0]
                if apply_bortle_buster:
                    s_plate = _bortle_buster(s_plate)
                plates_dir = src.parent if src.name.lower() == "single_panels" else src
                g_out = plates_dir / "ground_stitched.png"
                s_out = plates_dir / "sky_plate.png"
                write_image(g_out, g_pano)
                write_image(s_out, s_plate)
                off = dual_offset or {}
                comp = _blend_hybrid_crisp(
                    g_pano,
                    s_plate,
                    dx=float(off.get("dx", 0.0)),
                    dy=float(off.get("dy", 0.0)),
                    rotation_deg=float(off.get("rotation_deg", 0.0)),
                )
                extra.update({
                    "ground_panels_used": len(g_panels),
                    "sky_panels_used": len(s_panels),
                    "ground_stitched_path": str(g_out),
                    "sky_plate_path": str(s_out),
                })
                return comp, "hybrid_crisp_blend", len(g_panels) + len(s_panels), extra

    with ThreadPoolExecutor(max_workers=4) as ex:
        panels = [p for p in ex.map(read_image, raw_files) if p is not None]
    if len(panels) < 2:
        return None, "", len(panels), extra
    pano, method = stitch_panels_to_width(panels, target_width=0)
    if apply_bortle_buster:
        pano = _bortle_buster(pano)
    return pano, method, len(panels), extra


async def _capture_stacked_panel(
    ctx: AppContext,
    count: int,
    *,
    use_drizzle: bool = False,
    apply_bortle_buster: bool = False,
) -> tuple[Any, bytes | None, int]:
    """Capture 1..N frames for a single mega_photo panel and optionally lucky/drizzle stack them."""
    raw_frames: list[Any] = []
    first_jpeg: bytes | None = None
    target_n = max(1, int(count))
    for _ in range(target_n):
        ctx.watchdog.heartbeat()
        pkt = await ctx.stream.pull_once()
        if pkt is None:
            continue
        if first_jpeg is None:
            first_jpeg = pkt.jpeg
        if _cv2 is not None and _np is not None:
            dec = _decode_jpeg_bgr(pkt.jpeg)
            if dec is not None:
                raw_frames.append(dec)
    if not raw_frames:
        return None, first_jpeg, (1 if first_jpeg is not None else 0)
    if len(raw_frames) == 1:
        img = _bortle_buster(raw_frames[0]) if apply_bortle_buster else raw_frames[0]
        return img, first_jpeg, 1
    if use_drizzle:
        img, _ = _drizzle_2x_stack(raw_frames)
        kept = len(raw_frames)
    else:
        keep_frac = 0.5 if len(raw_frames) <= 3 else 0.35
        img, kept = _lucky_stack_frames(raw_frames, keep_fraction=keep_frac)
    if apply_bortle_buster:
        img = _bortle_buster(img)
    return img, first_jpeg, kept


def register_plugin(mcp: Any, ctx: AppContext) -> None:
    """Register Batch 3 Mega Photo, capture, and astro-processing tools."""

    @mcp.tool()
    async def mega_photo(
        action: str = "plan",
        variant: str = "custom",
        ground_panels: int = 8,
        sky_panels: int = 6,
        lens: str = "wide",
        sky_stack_frames: int = 0,
        ground_stack_frames: int = 0,
        ground_rtsp_zoom: int = -1,
        use_drizzle: bool = False,
        apply_bortle_buster: bool | None = None,
        input_dir: str = "",
        output_path: str = "",
        confirm: bool = False,
    ) -> dict[str, Any]:
        """Mega Photo suite: variant='hyper_360' | 'sky_mega' | 'hybrid_crisp' | 'custom'; action='plan' | 'run' | 'stitch'."""
        a = action.strip().lower()
        cfg, cfg_err = _resolve_mega_cfg(
            variant,
            ground_panels,
            sky_panels,
            lens,
            sky_stack_frames,
            ground_stack_frames,
            ground_rtsp_zoom,
            apply_bortle_buster,
        )
        if cfg_err:
            return cfg_err
        assert cfg is not None

        if a == "plan":
            if cfg["variant"] == "custom":
                bad_g = ctx.guard.check_finite("ground_panels", cfg["ground_panels"], min_v=0, max_v=24, int_only=True)
                if bad_g:
                    return bad_g
                bad_s = ctx.guard.check_finite("sky_panels", cfg["sky_panels"], min_v=0, max_v=24, int_only=True)
                if bad_s:
                    return bad_s
            gp, sp = int(cfg["ground_panels"]), int(cfg["sky_panels"])
            if gp + sp == 0:
                return err(ErrorCode.INVALID_INPUT, "At least 1 panel is required (ground_panels + sky_panels > 0).")
            return ok(
                action="plan",
                **cfg,
                total_panels=gp + sp,
                total_exposures=gp * max(1, int(cfg["ground_stack_frames"])) + sp * int(cfg["sky_stack_frames"]),
                az_step_deg=round(360.0 / gp, 1) if gp > 0 else 0.0,
                use_drizzle=bool(use_drizzle),
            )

        if a == "run":
            gp, sp = int(cfg["ground_panels"]), int(cfg["sky_panels"])
            if cfg["variant"] == "custom":
                bad_g = ctx.guard.check_finite("ground_panels", gp, min_v=0, max_v=24, int_only=True)
                if bad_g:
                    return bad_g
                bad_s = ctx.guard.check_finite("sky_panels", sp, min_v=0, max_v=24, int_only=True)
                if bad_s:
                    return bad_s
            if gp + sp == 0:
                return err(ErrorCode.INVALID_INPUT, "At least 1 panel is required (ground_panels + sky_panels > 0).")
            gated = ctx.guard.require_confirm("mega_photo.run", confirm)
            if gated:
                return gated

            # Switch initial lens BEFORE creating the bundle so offline failures leave zero orphan folders
            first_lens = ("wide" if cfg["ground_lens"] == "wide" else "scenery") if gp > 0 else ("scenery" if cfg["sky_lens"] == "tele" else "wide")
            sw_init = await ctx.switch_view(first_lens)
            if not sw_init.get("ok"):
                return sw_init

            ctx.arm_watchdog()
            bundle = create_bundle(
                ctx.settings.unsorted_dir,
                f"mega_{cfg['variant']}",
                {"category": "mega_photo", **cfg, "use_drizzle": bool(use_drizzle)},
            )
            singles = bundle / "single_panels"
            singles.mkdir(exist_ok=True)
            saved_ground = 0
            saved_sky = 0
            sky_frames_kept = 0
            slews = 0
            rtsp_zoom_applied = False
            is_mock = getattr(ctx.driver, "name", "") == "mock"
            slew_dur = 0.8
            g_zoom = int(cfg["ground_rtsp_zoom"])
            g_stack = max(1, int(cfg["ground_stack_frames"]))
            s_stack = int(cfg["sky_stack_frames"])

            try:
                if gp > 0:
                    if g_zoom > 0:
                        z_res = await ctx.driver.call_method("set_setting", {"rtsp_roi_index": g_zoom})
                        if z_res.get("ok"):
                            rtsp_zoom_applied = True
                    for i in range(gp):
                        img, raw_jpg, _ = await _capture_stacked_panel(
                            ctx,
                            g_stack,
                            use_drizzle=False,
                            apply_bortle_buster=False,
                        )
                        if img is not None:
                            fname = f"ground_{saved_ground + 1:02d}.png" if cfg["variant"] == "hybrid_crisp" else f"mega_{saved_ground + 1:02d}.png"
                            werr = write_image(singles / fname, img)
                            if werr is None:
                                saved_ground += 1
                        elif raw_jpg is not None:
                            fname = f"ground_{saved_ground + 1:02d}.jpg" if cfg["variant"] == "hybrid_crisp" else f"mega_{saved_ground + 1:02d}.jpg"
                            (singles / fname).write_bytes(raw_jpg)
                            saved_ground += 1
                        if i + 1 < gp:
                            mv_res = await ctx.driver.speed_move(0, 900, slew_dur)
                            if not mv_res.get("ok"):
                                return mv_res
                            slews += 1
                            if not is_mock:
                                await asyncio.sleep(slew_dur + 0.3)
                if rtsp_zoom_applied:
                    await ctx.driver.call_method("set_setting", {"rtsp_roi_index": 0})
                    rtsp_zoom_applied = False

                if sp > 0:
                    if gp > 0:
                        mv_res = await ctx.driver.speed_move(90, 900, slew_dur)
                        if not mv_res.get("ok"):
                            return mv_res
                        slews += 1
                        if not is_mock:
                            await asyncio.sleep(slew_dur + 0.3)
                        sw_s = await ctx.switch_view("scenery" if cfg["sky_lens"] == "tele" else "wide")
                        if not sw_s.get("ok"):
                            return sw_s
                    sky_speed = 250 if cfg["sky_lens"] == "tele" else 900
                    sky_dur = 0.25 if cfg["sky_lens"] == "tele" else slew_dur
                    for j in range(sp):
                        img, raw_jpg, kept = await _capture_stacked_panel(
                            ctx,
                            s_stack,
                            use_drizzle=bool(use_drizzle),
                            apply_bortle_buster=bool(cfg["apply_bortle_buster"]),
                        )
                        sky_frames_kept += kept
                        idx_num = saved_sky + 1 if cfg["variant"] == "hybrid_crisp" else saved_ground + saved_sky + 1
                        if img is not None:
                            fname = f"sky_{idx_num:02d}.png" if cfg["variant"] == "hybrid_crisp" else f"mega_{idx_num:02d}.png"
                            werr = write_image(singles / fname, img)
                            if werr is None:
                                saved_sky += 1
                        elif raw_jpg is not None:
                            fname = f"sky_{idx_num:02d}.jpg" if cfg["variant"] == "hybrid_crisp" else f"mega_{idx_num:02d}.jpg"
                            (singles / fname).write_bytes(raw_jpg)
                            saved_sky += 1
                        if j + 1 < sp:
                            mv_res = await ctx.driver.speed_move(180, sky_speed, sky_dur)
                            if not mv_res.get("ok"):
                                return mv_res
                            slews += 1
                            if not is_mock:
                                await asyncio.sleep(sky_dur + 0.3)
            finally:
                if rtsp_zoom_applied:
                    await ctx.driver.call_method("set_setting", {"rtsp_roi_index": 0})

            saved = saved_ground + saved_sky
            if saved == 0:
                return err(
                    ErrorCode.DEVICE_OFFLINE,
                    f"No mega_photo panels captured ({ctx.stream.last_error or 'no frame'}).",
                    retryable=True,
                )
            meta = {
                "category": "mega_photo",
                **cfg,
                "use_drizzle": bool(use_drizzle),
                "saved_ground": saved_ground,
                "saved_sky": saved_sky,
                "sky_frames_kept": sky_frames_kept,
                "slews_issued": slews,
                "intermediate_format": "png" if _cv2 is not None else "jpg",
            }
            write_metadata(bundle, meta)
            return ok(
                action="run",
                variant=cfg["variant"],
                saved=saved,
                saved_ground=saved_ground,
                saved_sky=saved_sky,
                sky_stack_frames=s_stack,
                sky_frames_kept=sky_frames_kept,
                ground_rtsp_zoom=g_zoom,
                slews_issued=slews,
                single_panels_dir=str(singles),
                bundle_dir=str(bundle),
            )

        if a == "stitch":
            if _cv2 is None or _np is None:
                return err(ErrorCode.DEPENDENCY_MISSING, "opencv-python is required for stitching.")
            if not input_dir.strip():
                return err(ErrorCode.INVALID_INPUT, "input_dir is required.")
            src = Path(input_dir)
            if not src.is_dir():
                return err(ErrorCode.NOT_FOUND, f"input_dir not found: {src}")
            dual_offset = ctx.state.load().get("dual_camera_offset", {})
            bortle_stitch = bool(apply_bortle_buster) if apply_bortle_buster is not None else False
            pano, method, n_panels, extra = await asyncio.to_thread(
                _stitch_mega_sync,
                src,
                variant=cfg["variant"],
                apply_bortle_buster=bortle_stitch,
                dual_offset=dual_offset,
            )
            if pano is None:
                return err(ErrorCode.INVALID_INPUT, "Need at least 2 panels to stitch.")
            dest = Path(output_path) if output_path else src / f"mega_{cfg['variant']}_stitched.jpg"
            werr = await asyncio.to_thread(write_image, dest, pano, jpeg_quality=96)
            if werr:
                return err(ErrorCode.DEVICE_ERROR, werr)
            h, w = int(pano.shape[0]), int(pano.shape[1])
            mp = round((h * w) / 1_000_000.0, 2)
            eff_variant = extra.pop("effective_variant", cfg["variant"])
            return ok(
                action="stitch",
                variant=eff_variant,
                method=method,
                panels_used=n_panels,
                output_path=str(dest),
                shape=list(pano.shape),
                megapixels=mp,
                resolution_tier=_resolution_tier(w),
                **extra,
            )

        return err(ErrorCode.INVALID_INPUT, f"Unknown mega_photo action {action!r}.")

    @mcp.tool()
    async def capture(
        mode: str = "burst",
        count: int = 5,
        interval_s: float = 0.2,
        confirm: bool = False,
    ) -> dict[str, Any]:
        """Unified capture tool: mode='burst' | 'hdr_moon' (bracketed) | 'timelapse' | 'panorama' (slewed) | 'context_box'."""
        m = mode.strip().lower()
        if m not in ("burst", "hdr_moon", "timelapse", "panorama", "context_box"):
            return err(ErrorCode.INVALID_INPUT, f"Unknown capture mode {mode!r}.")
        bad_c = ctx.guard.check_finite("count", count, min_v=1, max_v=30, int_only=True)
        if bad_c:
            return bad_c
        bad_i = ctx.guard.check_finite("interval_s", interval_s, min_v=0.0, max_v=5.0)
        if bad_i:
            return bad_i
        gated = ctx.guard.require_confirm(f"capture.{m}", confirm)
        if gated:
            return gated
        bundle = create_bundle(ctx.settings.unsorted_dir, f"capture_{m}", {"mode": m})
        n = int(count)
        delay = float(interval_s)
        saved: list[str] = []
        if m == "context_box":
            sw_w = await ctx.switch_view("wide")
            if not sw_w.get("ok"):
                return sw_w
            ctx.arm_watchdog()
            pkt_w = await ctx.stream.pull_once()
            if pkt_w:
                pw = bundle / "wide_context.jpg"
                pw.write_bytes(pkt_w.jpeg)
                saved.append(str(pw))
            sw_t = await ctx.switch_view("scenery")
            if not sw_t.get("ok"):
                return sw_t
            pkt_t = await ctx.stream.pull_once()
            if pkt_t:
                pt = bundle / "tele_closeup.jpg"
                pt.write_bytes(pkt_t.jpeg)
                saved.append(str(pt))
            if not saved:
                return err(
                    ErrorCode.DEVICE_OFFLINE,
                    f"No frames captured for context_box ({ctx.stream.last_error or 'no frame'}).",
                    retryable=True,
                )
            return ok(mode=m, saved=saved, bundle_dir=str(bundle))

        brackets_used: list[int] = []
        slews = 0
        is_mock = getattr(ctx.driver, "name", "") == "mock"
        try:
            for i in range(n):
                ctx.watchdog.heartbeat()
                if m == "hdr_moon":
                    exp_ms = _HDR_MOON_EXPOSURES_MS[i % len(_HDR_MOON_EXPOSURES_MS)]
                    exp_res = await ctx.driver.set_exposure(10_000, exp_ms)
                    if not exp_res.get("ok"):
                        return exp_res
                    ctx.arm_watchdog()
                    brackets_used.append(exp_ms)
                    if not is_mock:
                        await asyncio.sleep(0.25)
                pkt = await ctx.stream.pull_once()
                if pkt is not None:
                    ctx.arm_watchdog()
                    fp = bundle / f"{m}_{i + 1:03d}.jpg"
                    fp.write_bytes(pkt.jpeg)
                    saved.append(str(fp))
                if m == "panorama" and i + 1 < n:
                    mv_res = await ctx.driver.speed_move(0, 600, 0.5)
                    if not mv_res.get("ok"):
                        return mv_res
                    slews += 1
                    if not is_mock:
                        await asyncio.sleep(0.8)
                if delay > 0 and i + 1 < n:
                    await asyncio.sleep(delay)
        finally:
            if m == "hdr_moon" and brackets_used and not is_mock:
                await ctx.driver.set_exposure(10_000, 100)
        if not saved:
            return err(
                ErrorCode.DEVICE_OFFLINE,
                f"No frames captured for {m} ({ctx.stream.last_error or 'no frame'}).",
                retryable=True,
            )
        if saved:
            ctx.events.publish("capture_saved", {"path": saved[0], "mode": m, "count": len(saved)})
        extra: dict[str, Any] = {}
        if brackets_used:
            extra["exposures_ms"] = brackets_used
        if slews:
            extra["slews_issued"] = slews
        return ok(mode=m, count=len(saved), saved=saved, bundle_dir=str(bundle), **extra)

    @mcp.tool()
    def process_astro(
        action: str = "lucky_stack",
        input_path: str = "",
        output_path: str = "",
        keep_fraction: float = 0.35,
    ) -> dict[str, Any]:
        """Astro processing: action='lucky_stack' | 'pro_deep_sky' | 'star_trails' | 'star_trails_video' | 'nightscape_dual' | 'bortle_buster' | 'drizzle_2x'."""
        a = action.strip().lower()
        if not input_path or not input_path.strip():
            return err(ErrorCode.INVALID_INPUT, "input_path is required.")
        src = Path(input_path)
        if not src.exists():
            return err(ErrorCode.NOT_FOUND, f"Path not found: {src}")
        if _cv2 is None or _np is None:
            return err(ErrorCode.DEPENDENCY_MISSING, "opencv-python is required for process_astro.")

        if a == "lucky_stack":
            if not src.is_dir():
                return err(ErrorCode.INVALID_INPUT, f"lucky_stack requires a directory path (got {src}).")
            bad_f = ctx.guard.check_finite("keep_fraction", keep_fraction, min_v=0.05, max_v=1.0)
            if bad_f:
                return bad_f
            files = list_images(src)
            with ThreadPoolExecutor(max_workers=4) as ex:
                frames = [f for f in ex.map(read_image, files) if f is not None]
            if not frames:
                return err(ErrorCode.INVALID_INPUT, "No readable images in input_path.")
            stacked, kept = _lucky_stack_frames(frames, keep_fraction=float(keep_fraction))
            dest = Path(output_path) if output_path else src / "lucky_stacked.jpg"
            werr = write_image(dest, stacked, jpeg_quality=95)
            if werr:
                return err(ErrorCode.DEVICE_ERROR, werr)
            return ok(action=a, input_frames=len(frames), kept_stacked=kept, output_path=str(dest))

        if a in ("pro_deep_sky", "bortle_buster"):
            img = read_image(src)
            if img is None:
                return err(ErrorCode.INVALID_INPUT, f"Could not read image: {src}")
            if a == "pro_deep_sky":
                out_img, suffix = _pro_stretch(img), "pro"
            else:
                out_img, suffix = _bortle_buster(img), "bortle_buster"
            dest = Path(output_path) if output_path else src.with_name(f"{src.stem}_{suffix}.jpg")
            werr = write_image(dest, out_img, jpeg_quality=95)
            if werr:
                return err(ErrorCode.DEVICE_ERROR, werr)
            return ok(action=a, output_path=str(dest))

        if a in ("star_trails", "star_trails_video", "nightscape_dual", "drizzle_2x"):
            if not src.is_dir():
                return err(ErrorCode.INVALID_INPUT, f"{a} requires a directory path (got {src}).")
            files = list_images(src)
            with ThreadPoolExecutor(max_workers=4) as ex:
                frames = [f for f in ex.map(read_image, files) if f is not None]
            if not frames:
                return err(ErrorCode.INVALID_INPUT, "No readable images in input_path.")
            if a == "drizzle_2x":
                out_img, shifts = _drizzle_2x_stack(frames)
                dest = Path(output_path) if output_path else src / "drizzle_2x.jpg"
                werr = write_image(dest, out_img, jpeg_quality=95)
                if werr:
                    return err(ErrorCode.DEVICE_ERROR, werr)
                return ok(
                    action=a,
                    input_frames=len(frames),
                    shape=list(out_img.shape),
                    shifts_px=shifts,
                    output_path=str(dest),
                )
            if a == "star_trails":
                out_img = _star_trails_stack(frames)
                dest = Path(output_path) if output_path else src / "star_trails.jpg"
                werr = write_image(dest, out_img, jpeg_quality=95)
                if werr:
                    return err(ErrorCode.DEVICE_ERROR, werr)
                return ok(action=a, input_frames=len(frames), output_path=str(dest))
            if a == "star_trails_video":
                dest = Path(output_path) if output_path else src / "star_trails.mp4"
                verr = _render_star_trails_video(frames, dest, fade=0.88, fps=15)
                if verr:
                    return err(ErrorCode.DEVICE_ERROR, verr)
                return ok(action=a, input_frames=len(frames), output_path=str(dest))
            out_img, horizon_y = _nightscape_dual_stack(frames)
            dest = Path(output_path) if output_path else src / "nightscape_dual.jpg"
            werr = write_image(dest, out_img, jpeg_quality=95)
            if werr:
                return err(ErrorCode.DEVICE_ERROR, werr)
            return ok(action=a, input_frames=len(frames), horizon_row_px=horizon_y, output_path=str(dest))

        return err(ErrorCode.INVALID_INPUT, f"Unknown process_astro action {action!r}.")
