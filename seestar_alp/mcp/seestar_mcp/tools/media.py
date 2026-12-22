"""Media processing tools: panorama/Milky Way arch stitching, lucky imaging, and FITS auto-processing (Phase 4)."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from seestar_mcp._ext_common import (
    S30_PLUS_TELE_FOV_DEG,
    S30_PLUS_WIDE_FOV_DEG,
    check_solar_safety,
    ensure_media_dir,
    start_background_job,
    timestamp_slug,
)
from seestar_mcp.safety import require_confirm
from seestar_mcp.tools.imaging import set_exposure_tool, set_gain_tool
from seestar_mcp.tools.library import resolve_unsorted_bundle
from seestar_mcp.tools.movement import scope_goto_altaz_tool, set_view_mode_tool
from seestar_mcp.tools.video import capture_snapshot_tool


async def stitch_images_tool(
    input_dir: str,
    output_path: str = "",
    mode: str = "panorama",
) -> dict[str, Any]:
    """Stitch overlapping wide-angle or telephoto images into a panorama or Milky Way arch."""
    src = Path(input_dir)
    if not src.exists():
        return {"ok": False, "error": f"Input directory does not exist: {input_dir}"}

    files = sorted(
        p for p in src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    )
    if len(files) < 2:
        return {"ok": False, "error": f"Need at least 2 images to stitch; found {len(files)}."}

    imgs = [cv2.imread(str(p)) for p in files]
    imgs = [im for im in imgs if im is not None]
    if len(imgs) < 2:
        return {"ok": False, "error": "Failed to decode at least 2 images."}

    stitch_mode = cv2.Stitcher_PANORAMA if mode.lower() in {"panorama", "milkyway"} else cv2.Stitcher_SCANS
    stitcher = cv2.Stitcher_create(stitch_mode)
    status, pano = stitcher.stitch(imgs)
    if status != cv2.Stitcher_OK or pano is None:
        return {"ok": False, "error": f"OpenCV stitcher failed with status code {status}."}

    out_file = (
        Path(output_path)
        if output_path
        else ensure_media_dir(subdir="panoramas") / f"{mode}_{timestamp_slug()}.jpg"
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_file), pano)
    h, w = pano.shape[:2]
    return {"ok": True, "output_path": str(out_file), "width": w, "height": h, "inputs": len(imgs)}


async def capture_panorama_tool(
    az_start: float,
    az_end: float,
    alt_start: float,
    alt_end: float,
    overlap: float = 0.25,
    camera: str = "wide",
    out_dir: str = "",
    solar_filter_confirmed: bool = False,
    background: bool = False,
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Capture an overlapping sky/landscape grid and stitch it into a panorama or Milky Way arch."""
    gated = require_confirm(
        "capture_panorama",
        confirm,
        "capture_panorama slews across a grid of sky coordinates; pass confirm=true to start.",
    )
    if gated:
        return gated
    if background:
        return start_background_job(
            "panorama",
            lambda: capture_panorama_tool(
                az_start=az_start,
                az_end=az_end,
                alt_start=alt_start,
                alt_end=alt_end,
                overlap=overlap,
                camera=camera,
                out_dir=out_dir,
                solar_filter_confirmed=solar_filter_confirmed,
                background=False,
                confirm=True,
                telescope_id=telescope_id,
            ),
        )

    cam = camera.strip().lower()
    fov = S30_PLUS_WIDE_FOV_DEG if cam == "wide" else S30_PLUS_TELE_FOV_DEG
    step = max(1.0, fov * (1.0 - max(0.05, min(0.7, float(overlap)))))

    az_vals: list[float] = []
    cur = float(az_start)
    az_dir = 1.0 if az_end >= az_start else -1.0
    while (az_dir > 0 and cur <= az_end + 1e-6) or (az_dir < 0 and cur >= az_end - 1e-6):
        az_vals.append(cur % 360.0)
        cur += az_dir * step

    alt_vals: list[float] = []
    cur_alt = float(alt_start)
    alt_dir = 1.0 if alt_end >= alt_start else -1.0
    while (alt_dir > 0 and cur_alt <= alt_end + 1e-6) or (alt_dir < 0 and cur_alt >= alt_end - 1e-6):
        alt_vals.append(max(5.0, min(88.0, cur_alt)))
        cur_alt += alt_dir * step

    for alt in alt_vals:
        for az in az_vals:
            blocked = check_solar_safety(alt, az, solar_filter_confirmed=solar_filter_confirmed)
            if blocked:
                return blocked

    await set_view_mode_tool("wide" if cam == "wide" else "scenery", telescope_id=telescope_id)
    save_root = ensure_media_dir(out_dir, subdir=f"pano_{timestamp_slug()}")
    tiles: list[str] = []
    idx = 0
    for alt in alt_vals:
        for az in az_vals:
            idx += 1
            await scope_goto_altaz_tool(
                alt_deg=alt,
                az_deg=az,
                solar_filter_confirmed=solar_filter_confirmed,
                telescope_id=telescope_id,
            )
            await asyncio.sleep(1.5)
            snap = await capture_snapshot_tool(
                save_path=str(save_root / f"tile_{idx:03d}_az{az:05.1f}_alt{alt:04.1f}.jpg"),
                camera=cam,
                telescope_id=telescope_id,
            )
            if snap.get("ok"):
                tiles.append(snap["saved_to"])

    stitched = await stitch_images_tool(str(save_root), mode="panorama")
    return {
        "ok": stitched.get("ok", False),
        "tiles_captured": len(tiles),
        "tile_dir": str(save_root),
        "stitch_result": stitched,
    }


async def lucky_image_stack_tool(
    video_path: str,
    keep_pct: float = 15.0,
    output_path: str = "",
    sharpen: bool = True,
) -> dict[str, Any]:
    """Rank video frames by sharpness (Laplacian variance), align, stack top %, and optionally sharpen."""
    vp = Path(video_path)
    if not vp.exists():
        return {"ok": False, "error": f"Video not found: {video_path}"}

    cap = cv2.VideoCapture(str(vp))
    scored: list[tuple[float, np.ndarray]] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        scored.append((sharp, frame))
    cap.release()

    if not scored:
        return {"ok": False, "error": "No readable frames in video."}

    scored.sort(key=lambda item: item[0], reverse=True)
    keep_n = max(1, int(round(len(scored) * (max(1.0, min(100.0, float(keep_pct))) / 100.0))))
    top = scored[:keep_n]

    ref_gray = np.float32(cv2.cvtColor(top[0][1], cv2.COLOR_BGR2GRAY))
    h, w = top[0][1].shape[:2]
    acc = np.zeros_like(top[0][1], dtype=np.float64)

    for _, frame in top:
        gray = np.float32(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        try:
            shift, _ = cv2.phaseCorrelate(ref_gray, gray)
            mat = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
            aligned = cv2.warpAffine(frame, mat, (w, h), borderMode=cv2.BORDER_REFLECT)
        except Exception:
            aligned = frame
        acc += aligned.astype(np.float64)

    stacked = np.clip(acc / float(len(top)), 0, 255).astype(np.uint8)
    if sharpen:
        blur = cv2.GaussianBlur(stacked, (0, 0), 1.5)
        stacked = cv2.addWeighted(stacked, 1.45, blur, -0.45, 0)

    out_file = (
        Path(output_path)
        if output_path
        else ensure_media_dir(subdir="lucky_stacks") / f"lucky_{timestamp_slug()}.png"
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_file), stacked)
    return {
        "ok": True,
        "output_path": str(out_file),
        "total_frames": len(scored),
        "frames_stacked": len(top),
        "best_sharpness": round(top[0][0], 2),
    }


async def auto_process_fits_tool(
    target_dir: str,
    output_path: str = "",
) -> dict[str, Any]:
    """Post-process FITS frames using Siril/GraXpert if installed, else astropy percentile autostretch."""
    src = Path(target_dir)
    if not src.exists():
        return {"ok": False, "error": f"Directory not found: {target_dir}"}

    fits_files = sorted(p for p in src.iterdir() if p.suffix.lower() in {".fit", ".fits"})
    if not fits_files:
        return {"ok": False, "error": f"No FITS files found in {target_dir}"}

    out_file = (
        Path(output_path)
        if output_path
        else ensure_media_dir(subdir="processed") / f"processed_{timestamp_slug()}.png"
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)

    siril = shutil.which("siril-cli") or shutil.which("siril")
    if siril:
        script = out_file.with_suffix(".ssf")
        script.write_text(
            f"requires 1.2.0\ncd \"{src}\"\nload \"{fits_files[-1].name}\"\n"
            f"autostretch\nsavepng \"{out_file}\"\nclose\n",
            encoding="utf-8",
        )
        try:
            subprocess.run([siril, "-s", str(script)], check=True, timeout=180)
            if out_file.exists():
                return {"ok": True, "engine": "siril", "output_path": str(out_file)}
        except Exception:
            pass

    # Fallback: astropy median stack + percentile stretch
    try:
        from astropy.io import fits

        stack_data: list[np.ndarray] = []
        for f in fits_files[:30]:
            with fits.open(f) as hdul:
                data = hdul[0].data
                if data is not None:
                    stack_data.append(np.asarray(data, dtype=np.float32))
        if not stack_data:
            return {"ok": False, "error": "FITS files contained no image data."}
        combined = np.median(np.stack(stack_data, axis=0), axis=0)
        lo, hi = np.percentile(combined, [0.5, 99.8])
        norm = np.clip((combined - lo) / max(1e-6, (hi - lo)), 0.0, 1.0)
        img8 = (norm ** 0.55 * 255.0).astype(np.uint8)
        if img8.ndim == 3 and img8.shape[0] in (3, 4):
            img8 = np.transpose(img8[:3], (1, 2, 0))
            img8 = cv2.cvtColor(img8, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_file), img8)
        return {
            "ok": True,
            "engine": "astropy_fallback",
            "frames_used": len(stack_data),
            "output_path": str(out_file),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


async def check_processing_tools_tool() -> dict[str, Any]:
    """Check which external astrophotography CLIs (Siril, GraXpert, StarNet++) are installed."""
    siril = shutil.which("siril-cli") or shutil.which("siril")
    graxpert = shutil.which("graxpert") or shutil.which("GraXpert")
    starnet = shutil.which("starnet++") or shutil.which("starnet")
    return {
        "ok": True,
        "siril": siril or None,
        "graxpert": graxpert or None,
        "starnet": starnet or None,
        "note": "Missing CLIs fall back cleanly to built-in astropy/OpenCV processing.",
    }


async def make_before_after_tool(
    raw_path: str,
    final_path: str,
    output_path: str = "",
) -> dict[str, Any]:
    """Generate a side-by-side comparison image: RAW / SINGLE FRAME vs FINAL PROCESSED."""
    if not Path(raw_path).exists() or not Path(final_path).exists():
        return {"ok": False, "error": "raw_path or final_path does not exist"}
    raw = cv2.imread(raw_path)
    fin = cv2.imread(final_path)
    if raw is None or fin is None:
        return {"ok": False, "error": "Could not read raw_path or final_path"}
    h = max(raw.shape[0], fin.shape[0])
    w1 = int(round(raw.shape[1] * (h / max(1, raw.shape[0]))))
    w2 = int(round(fin.shape[1] * (h / max(1, fin.shape[0]))))
    r_res = cv2.resize(raw, (w1, h))
    f_res = cv2.resize(fin, (w2, h))
    cv2.putText(r_res, "RAW / BEFORE", (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(r_res, "RAW / BEFORE", (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(f_res, "FINAL / AFTER", (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(f_res, "FINAL / AFTER", (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 235, 255), 2, cv2.LINE_AA)
    divider = np.full((h, 4, 3), 255, dtype=np.uint8)
    combo = np.hstack([r_res, divider, f_res])
    out_file = (
        Path(output_path)
        if output_path
        else Path(final_path).parent / "before_after.jpg"
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_file), combo)
    return {"ok": True, "output_path": str(out_file), "width": int(combo.shape[1]), "height": int(combo.shape[0])}


async def make_stack_progress_gif_tool(
    frames_dir: str,
    output_path: str = "",
    max_frames: int = 30,
    fps: int = 8,
) -> dict[str, Any]:
    """Create an animated progress GIF showing frames stacking up from frame 1 -> N."""
    from PIL import Image

    src = Path(frames_dir)
    if not src.exists():
        return {"ok": False, "error": f"Directory not found: {frames_dir}"}
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(files) < 2:
        return {"ok": False, "error": f"Need at least 2 images; found {len(files)}"}

    step = max(1, len(files) // max(2, int(max_frames)))
    picked = files[::step][: int(max_frames)]
    pil_frames: list[Image.Image] = []
    target_w = 640
    for p in picked:
        im = Image.open(p).convert("RGB")
        new_h = max(1, int(round(im.height * (target_w / max(1, im.width)))))
        pil_frames.append(im.resize((target_w, new_h)))

    out_file = (
        Path(output_path)
        if output_path
        else src.parent / "progress.gif"
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(40, int(round(1000.0 / max(1, int(fps)))))
    pil_frames[0].save(
        str(out_file),
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )
    return {"ok": True, "output_path": str(out_file), "frames_used": len(pil_frames)}


async def pro_process_deep_sky_tool(
    target_dir: str,
    run_graxpert: bool = True,
    run_starnet: bool = True,
    nebula_boost: float = 1.25,
) -> dict[str, Any]:
    """Run Siril -> GraXpert (bg extraction/denoise) -> StarNet++ (starless nebula boost) with graceful fallbacks."""
    src = Path(target_dir)
    if not src.exists():
        return {"ok": False, "error": f"Directory not found: {target_dir}"}

    stages: list[str] = []
    base = await auto_process_fits_tool(target_dir, output_path=str(src / "stacked.png"))
    if not base.get("ok"):
        return base
    current = Path(base["output_path"])
    stages.append(f"stack:{base.get('engine')}")

    graxpert = shutil.which("graxpert") or shutil.which("GraXpert")
    if run_graxpert and graxpert:
        bg_out = src / "background_extracted.png"
        try:
            subprocess.run([graxpert, "-cli", "-cmd", "background-extraction", str(current)], check=True, timeout=180)
            if bg_out.exists():
                current = bg_out
            stages.append("graxpert_cli")
        except Exception:
            stages.append("graxpert_failed_fallback")
    elif run_graxpert:
        # Built-in gentle bilateral denoise + local background flattening fallback
        img = cv2.imread(str(current))
        if img is not None:
            denoised = cv2.bilateralFilter(img, d=5, sigmaColor=20, sigmaSpace=20)
            bg_out = src / "background_extracted.png"
            cv2.imwrite(str(bg_out), denoised)
            current = bg_out
            stages.append("opencv_denoise_fallback")

    starnet = shutil.which("starnet++") or shutil.which("starnet")
    if run_starnet and starnet:
        starless_out = src / "starless.png"
        try:
            subprocess.run([starnet, str(current), str(starless_out)], check=True, timeout=240)
            if starless_out.exists():
                sl = cv2.imread(str(starless_out)).astype(np.float32)
                orig = cv2.imread(str(current)).astype(np.float32)
                stars = np.clip(orig - sl, 0, 255)
                boosted = np.clip(sl * float(nebula_boost) + stars, 0, 255).astype(np.uint8)
                fin = src / "final.png"
                cv2.imwrite(str(fin), boosted)
                current = fin
                stages.append("starnet_reblend")
        except Exception:
            stages.append("starnet_failed_fallback")
    elif run_starnet:
        stages.append("starnet_not_installed")

    final_path = src / "final.png"
    if current != final_path:
        shutil.copy2(str(current), str(final_path))

    ba = await make_before_after_tool(str(src / "stacked.png"), str(final_path), str(src / "before_after.jpg"))
    return {
        "ok": True,
        "stages": stages,
        "final_path": str(final_path),
        "before_after": ba.get("output_path"),
    }


async def capture_hdr_moon_tool(
    brackets_ms: list[int] | None = None,
    gain: int = 20,
    output_dir: str = "",
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Auto-HDR Moon/Eclipse mode: brackets short + long exposures and fuses them via Mertens HDR."""
    gated = require_confirm(
        "capture_hdr_moon",
        confirm,
        "capture_hdr_moon switches exposure brackets on the live telescope; pass confirm=true.",
    )
    if gated:
        return gated

    import json
    from datetime import datetime, timezone
    from seestar_mcp._ext_common import load_state

    exp_list = brackets_ms or [1, 10, 50, 250, 500]
    bundle = Path(output_dir) if output_dir else resolve_unsorted_bundle("HDR_Moon")
    raw_dir = bundle / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    await set_view_mode_tool("lunar", telescope_id=telescope_id)
    await set_gain_tool(int(gain), telescope_id=telescope_id)

    imgs: list[np.ndarray] = []
    saved_raw: list[str] = []
    for ms in exp_list:
        await set_exposure_tool(int(ms), int(ms), telescope_id=telescope_id)
        await asyncio.sleep(0.5)
        snap = await capture_snapshot_tool(save_path=str(raw_dir / f"moon_{ms:04d}ms.jpg"), telescope_id=telescope_id)
        if snap.get("ok"):
            im = cv2.imread(snap["saved_to"])
            if im is not None:
                imgs.append(im)
                saved_raw.append(snap["saved_to"])

    if len(imgs) < 2:
        return {"ok": False, "error": f"Need at least 2 bracket frames for HDR; got {len(imgs)}."}

    merge = cv2.createMergeMertens()
    hdr = merge.process(imgs)
    hdr8 = np.clip(hdr * 255.0, 0, 255).astype(np.uint8)
    final_path = bundle / "final.png"
    cv2.imwrite(str(final_path), hdr8)
    ba = await make_before_after_tool(saved_raw[len(saved_raw) // 2], str(final_path), str(bundle / "before_after.jpg"))

    meta = {
        "location_label": load_state().get("location_label", "default"),
        "category": "space",
        "subcategory": "solar_system/moon",
        "target": "HDR_Moon",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "exposure": f"HDR {exp_list}ms",
        "gain": gain,
    }
    (bundle / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {
        "ok": True,
        "bundle_dir": str(bundle),
        "final_path": str(final_path),
        "before_after": ba.get("output_path"),
        "brackets_captured": len(imgs),
    }


def register(mcp: Any) -> None:
    mcp.tool(name="stitch_images")(stitch_images_tool)
    mcp.tool(name="capture_panorama")(capture_panorama_tool)
    mcp.tool(name="lucky_image_stack")(lucky_image_stack_tool)
    mcp.tool(name="auto_process_fits")(auto_process_fits_tool)
    mcp.tool(name="check_processing_tools")(check_processing_tools_tool)
    mcp.tool(name="make_before_after")(make_before_after_tool)
    mcp.tool(name="make_stack_progress_gif")(make_stack_progress_gif_tool)
    mcp.tool(name="pro_process_deep_sky")(pro_process_deep_sky_tool)
    mcp.tool(name="capture_hdr_moon")(capture_hdr_moon_tool)
