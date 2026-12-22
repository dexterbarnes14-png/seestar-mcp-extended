"""8K Milky Way Arch Mosaic generator for the Seestar S30 Plus wide-angle lens (43.5 deg FOV).

Calculates the visible Galactic Plane arc (b = 0 deg) for the observer's location and date,
captures overlapping wide-angle panels into single_panels/ (respecting horizon_mask.json and
solar keep-out cone), and stitches them into an 8K (>= 7680 px wide) panorama.
"""

from __future__ import annotations

import asyncio
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import ephem

from seestar_mcp._ext_common import (
    S30_PLUS_WIDE_FOV_DEG,
    check_solar_safety,
    get_observer_config,
    load_state,
    make_ephem_observer,
    start_background_job,
)
from seestar_mcp.safety import require_confirm
from seestar_mcp.tools.library import resolve_unsorted_bundle
from seestar_mcp.tools.movement import scope_goto_altaz_tool, set_view_mode_tool
from seestar_mcp.tools.sky_extras import get_horizon_min_alt
from seestar_mcp.tools.video import capture_snapshot_tool

TARGET_8K_WIDTH_PX = 7680


def _galactic_to_equatorial(l_deg: float, b_deg: float = 0.0) -> tuple[float, float]:
    """Convert Galactic coordinates (l, b) in degrees to J2000 equatorial (ra_hours, dec_deg)."""
    gal = ephem.Galactic(math.radians(l_deg), math.radians(b_deg))
    eq = ephem.Equatorial(gal, epoch=ephem.J2000)
    return math.degrees(float(eq.ra)) / 15.0, math.degrees(float(eq.dec))


async def plan_milky_way_mosaic_tool(
    date_utc: str = "",
    overlap: float = 0.25,
    rows: int = 2,
    min_alt_deg: float = 12.0,
    subframes_per_panel: int = 3,
    lon_step_deg: float | None = None,
) -> dict[str, Any]:
    """Calculate a resumable 8K Milky Way Arch Mosaic plan using the S30 Plus 43.5° wide-angle lens.

    Samples the Galactic Plane (b=0°), filters segments above min_alt_deg and horizon_mask.json,
    checks Moon illumination/altitude, and writes manifest.json in unsorted/milky_way_<ts>/.
    """
    obs_cfg = get_observer_config()
    if not obs_cfg.get("configured"):
        return {"ok": False, "error": "Observer location not configured. Call set_observer_location first."}

    if date_utc.strip():
        try:
            dt = datetime.fromisoformat(date_utc.strip().replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return {"ok": False, "error": "date_utc must be ISO-8601 (e.g. '2026-08-15T23:00:00Z')"}
    else:
        dt = datetime.now(timezone.utc)

    obs = make_ephem_observer(dt, obs_cfg)
    moon = ephem.Moon()
    moon.compute(obs)
    moon_illum = round(float(moon.phase), 1)
    moon_alt = round(math.degrees(float(moon.alt)), 1)

    sun = ephem.Sun()
    sun.compute(obs)
    sun_alt = round(math.degrees(float(sun.alt)), 1)

    ov = max(0.10, min(0.50, float(overlap)))
    step_deg = float(lon_step_deg) if lon_step_deg else S30_PLUS_WIDE_FOV_DEG * (1.0 - ov)
    n_rows = max(1, min(3, int(rows)))
    row_offsets = [0.0] if n_rows == 1 else [(-0.5 * step_deg * 0.65) + i * (step_deg * 0.65) for i in range(n_rows)]

    panels: list[dict[str, Any]] = []
    idx = 0
    l_deg = 0.0
    while l_deg < 360.0:
        for r_idx, b_off in enumerate(row_offsets):
            ra_h, dec_d = _galactic_to_equatorial(l_deg, b_off)
            body = ephem.FixedBody()
            body._ra = ephem.hours(str(ra_h))
            body._dec = ephem.degrees(str(dec_d))
            body.compute(obs)
            alt_d = math.degrees(float(body.alt))
            az_d = math.degrees(float(body.az)) % 360.0
            hz_min = get_horizon_min_alt(az_d)
            eff_min = max(float(min_alt_deg), float(hz_min)) if hz_min is not None else float(min_alt_deg)
            if alt_d < eff_min:
                continue
            idx += 1
            panels.append(
                {
                    "panel_id": f"mw_{idx:02d}_l{int(round(l_deg)):03d}_r{r_idx+1}",
                    "galactic_lon_deg": round(l_deg, 1),
                    "galactic_lat_deg": round(b_off, 1),
                    "ra_hours": round(ra_h, 5),
                    "dec_deg": round(dec_d, 5),
                    "alt_deg": round(alt_d, 1),
                    "az_deg": round(az_d, 1),
                    "min_clear_alt_deg": round(eff_min, 1),
                    "subframes": int(max(1, subframes_per_panel)),
                    "status": "pending",
                    "image_paths": [],
                }
            )
        l_deg += step_deg

    # Sort panels smoothly west-to-east across the sky azimuth
    panels.sort(key=lambda p: p["az_deg"])
    bundle = resolve_unsorted_bundle(f"milky_way_{dt.strftime('%Y-%m-%d')}")
    (bundle / "single_panels").mkdir(exist_ok=True)

    est_minutes = round((len(panels) * max(1, int(subframes_per_panel)) * 18.0) / 60.0, 1)
    warnings: list[str] = []
    if sun_alt > -12.0:
        warnings.append(f"Sky may be too bright (Sun alt {sun_alt}°; aim for <= -12° nautical/astro darkness).")
    if moon_alt > 10.0 and moon_illum > 35.0:
        warnings.append(f"Bright Moon is up ({moon_illum}% illum, alt {moon_alt}°); Milky Way contrast will be reduced.")
    if not panels:
        warnings.append("No Galactic Plane segments met the minimum altitude/horizon clearance at this time.")

    manifest = {
        "name": f"MilkyWay_8K_{dt.strftime('%Y-%m-%d')}",
        "status": "planned",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "plan_time_utc": dt.isoformat(),
        "observer_lat": obs_cfg["lat"],
        "observer_lon": obs_cfg["lon"],
        "overlap_pct": round(ov * 100.0, 1),
        "panel_fov_deg": S30_PLUS_WIDE_FOV_DEG,
        "step_deg": round(step_deg, 2),
        "rows": n_rows,
        "target_output_width_px": TARGET_8K_WIDTH_PX,
        "panel_count": len(panels),
        "estimated_minutes": est_minutes,
        "sun_alt_deg": sun_alt,
        "moon_illum_pct": moon_illum,
        "moon_alt_deg": moon_alt,
        "warnings": warnings,
        "panels": panels,
    }
    manifest_path = bundle / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    meta = {
        "location_label": load_state().get("location_label", "default"),
        "category": "space",
        "subcategory": "milky_way_8k",
        "target": manifest["name"],
        "date": dt.strftime("%Y-%m-%d"),
        "status": "in_progress",
    }
    (bundle / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "bundle_dir": str(bundle),
        "manifest_path": str(manifest_path),
        "single_panels_dir": str(bundle / "single_panels"),
        "panel_count": len(panels),
        "estimated_minutes": est_minutes,
        "warnings": warnings,
        "manifest": manifest,
    }


async def stitch_milky_way_8k_tool(
    panels_dir: str,
    output_path: str = "",
    target_width_px: int = TARGET_8K_WIDTH_PX,
) -> dict[str, Any]:
    """Stitch wide-angle Milky Way panels into an 8K (>= 7680px wide) panorama with graceful fallback."""
    src_dir = Path(panels_dir)
    if not src_dir.exists():
        return {"ok": False, "error": f"panels_dir not found: {panels_dir}"}

    # Accept flat images or one image per panel subfolder
    files: list[Path] = sorted(p for p in src_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        for sub in sorted(p for p in src_dir.iterdir() if p.is_dir()):
            sub_imgs = sorted(p for p in sub.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            if sub_imgs:
                files.append(sub_imgs[0])

    if len(files) < 2:
        return {"ok": False, "error": f"Need at least 2 panel images to stitch (found {len(files)})."}

    imgs: list[Any] = []
    for fp in files:
        im = cv2.imread(str(fp))
        if im is not None and im.size > 0:
            if im.ndim == 2:
                im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
            imgs.append(im)
    if len(imgs) < 2:
        return {"ok": False, "error": "Fewer than 2 readable images in panels_dir."}

    out_p = Path(output_path) if output_path else src_dir.parent / "milky_way_8k.jpg"
    out_p.parent.mkdir(parents=True, exist_ok=True)

    method = "opencv_stitcher_panorama"
    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    status, pano = stitcher.stitch(imgs)
    if status != cv2.Stitcher_OK or pano is None or pano.size == 0:
        # Graceful fallback: height-matched horizontal feather blend for sparse starfields
        method = "horizontal_blend_fallback"
        target_h = min(im.shape[0] for im in imgs)
        resized = [
            cv2.resize(im, (int(im.shape[1] * (target_h / im.shape[0])), target_h), interpolation=cv2.INTER_AREA)
            for im in imgs
        ]
        pano = cv2.hconcat(resized)

    # Upscale/normalize to 8K target width if requested
    h, w = pano.shape[:2]
    req_w = max(1920, int(target_width_px))
    if w != req_w:
        scale = req_w / float(w)
        new_h = max(1, int(round(h * scale)))
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        pano = cv2.resize(pano, (req_w, new_h), interpolation=interp)

    cv2.imwrite(str(out_p), pano, [cv2.IMWRITE_JPEG_QUALITY, 94])

    # Lightweight preview for offline gallery
    preview_p = out_p.parent / "milky_way_preview.jpg"
    if pano.shape[1] > 1600:
        pscale = 1600.0 / float(pano.shape[1])
        prev = cv2.resize(pano, (1600, max(1, int(round(pano.shape[0] * pscale)))), interpolation=cv2.INTER_AREA)
    else:
        prev = pano
    cv2.imwrite(str(preview_p), prev, [cv2.IMWRITE_JPEG_QUALITY, 85])

    return {
        "ok": True,
        "method": method,
        "panels_used": len(imgs),
        "output_path": str(out_p),
        "preview_path": str(preview_p),
        "resolution": {"width": int(pano.shape[1]), "height": int(pano.shape[0])},
    }


async def run_milky_way_mosaic_tool(
    manifest_path: str,
    solar_filter_confirmed: bool = False,
    background: bool = True,
    confirm: bool = False,
    telescope_id: int = 1,
) -> dict[str, Any]:
    """Capture a planned 8K Milky Way Arch Mosaic panel-by-panel into single_panels/ and stitch to 8K."""
    gated = require_confirm(
        "run_milky_way_mosaic",
        confirm,
        "run_milky_way_mosaic slews across the Milky Way arc and captures wide-angle panels; pass confirm=true.",
    )
    if gated:
        return gated

    mf_path = Path(manifest_path)
    if not mf_path.exists():
        return {"ok": False, "error": f"Manifest not found: {manifest_path}"}

    async def _run() -> dict[str, Any]:
        bundle = mf_path.parent
        manifest = json.loads(mf_path.read_text(encoding="utf-8"))
        manifest["status"] = "in_progress"
        mf_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        single_dir = bundle / "single_panels"
        single_dir.mkdir(exist_ok=True)
        await set_view_mode_tool("wide", telescope_id=telescope_id)

        done_count = 0
        for panel in manifest.get("panels", []):
            if panel.get("status") == "done":
                done_count += 1
                continue
            alt_d = float(panel["alt_deg"])
            az_d = float(panel["az_deg"])
            if check_solar_safety(alt_d, az_d, solar_filter_confirmed=solar_filter_confirmed):
                panel["status"] = "skipped_solar_keepout"
                continue
            await scope_goto_altaz_tool(alt_d, az_d, panel["panel_id"], solar_filter_confirmed, telescope_id)
            await asyncio.sleep(1.5)
            p_dir = single_dir / panel["panel_id"]
            p_dir.mkdir(exist_ok=True)
            saved: list[str] = []
            for s in range(int(panel.get("subframes", 3))):
                fp = p_dir / f"sub_{s+1:02d}.jpg"
                res = await capture_snapshot_tool(str(fp), camera="wide", telescope_id=telescope_id)
                if res.get("ok"):
                    saved.append(str(fp))
                await asyncio.sleep(0.6)
            panel["image_paths"] = saved
            panel["status"] = "done" if saved else "failed"
            if saved:
                done_count += 1
            mf_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        stitch = await stitch_milky_way_8k_tool(str(single_dir), str(bundle / "milky_way_8k.jpg"))
        manifest["status"] = "completed" if stitch.get("ok") else "captured_unstitched"
        mf_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        meta_path = bundle / "metadata.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                meta["status"] = "ready"
                meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            except (OSError, json.JSONDecodeError):
                pass
        return {"ok": True, "bundle_dir": str(bundle), "panels_done": done_count, "stitch": stitch}

    if background:
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        total = max(1, len(mf.get("panels", [])))
        return start_background_job("milky_way_8k", _run, total_steps=total, eta_hint_s=float(mf.get("estimated_minutes", 10)) * 60.0)
    return await _run()


def register(mcp: Any) -> None:
    mcp.tool(name="plan_milky_way_mosaic")(plan_milky_way_mosaic_tool)
    mcp.tool(name="run_milky_way_mosaic")(run_milky_way_mosaic_tool)
    mcp.tool(name="stitch_milky_way_8k")(stitch_milky_way_8k_tool)
