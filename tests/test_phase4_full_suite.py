"""Phase 4 comprehensive offline tests covering Batches 1-5 (excluding control deck)."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from seestar_v2.config import Settings
from seestar_v2.context import build_context
from seestar_v2.core.profile import apply_external_profile
from seestar_v2.driver import MockSeestarDriver
from seestar_v2.plugins import load_plugins
from seestar_v2.safety import ErrorCode, approx_sun_radec
from seestar_v2.server import register_tools
from seestar_v2.viewer import VIEWER_HTML, build_status_snapshot, make_viewer_handler


def _make_img(path: Path, val: int = 120, sharp: bool = True) -> None:
    img = np.full((120, 160, 3), val, dtype=np.uint8)
    if sharp:
        cv2.rectangle(img, (40, 30), (120, 90), (240, 240, 240), 2)
        cv2.circle(img, (80, 60), 18, (255, 255, 255), -1)
    cv2.imwrite(str(path), img)


async def run_all() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        settings = Settings(
            data_dir=root / "data",
            media_dir=root / "media",
            driver_mode="mock",
        )
        mock = MockSeestarDriver(battery_pct=92)
        ctx = build_context(settings, driver=mock)
        tools: dict[str, object] = {}

        class DummyMCP:
            def tool(self, name: str | None = None):
                def dec(fn):
                    tools[name or fn.__name__] = fn
                    return fn
                return dec

        dummy = DummyMCP()
        register_tools(dummy, ctx)
        builtin_dir = Path(__file__).resolve().parents[1] / "src" / "seestar_v2" / "plugins_builtin"
        loaded = load_plugins(builtin_dir, dummy, ctx)
        assert {"extended_suite", "sky_watches", "imaging_pro", "library_suite", "device_ops"}.issubset(set(loaded))
        print(f"[PASS] 1. Loaded all {len(loaded)} builtin plugins ({len(tools)} total consolidated tools)")

        # Batch 1: real plane_intercept, wildlife_spot, mosaic stitch, post_process
        pi = await tools["plane_intercept"](mode="closeup", max_frames=3, confirm=True)
        assert pi["ok"] is True and pi["active_camera"] == "tele"
        ws = await tools["wildlife_spot"](mode="dog", pet_name="buddy", max_frames=3, apply_bokeh=True, confirm=True)
        assert ws["ok"] is True and ws["returned_to_wide"] is True

        pdir = root / "panels"
        pdir.mkdir()
        _make_img(pdir / "p1.jpg", 90)
        _make_img(pdir / "p2.jpg", 130)
        st = await tools["mosaic"](kind="milky_way", action="stitch", input_dir=str(pdir), target_width=1280)
        assert st["ok"] is True and Path(st["output_path"]).exists()

        rej_dir = root / "rej"
        rej_dir.mkdir()
        _make_img(rej_dir / "good.jpg", 100, sharp=True)
        _make_img(rej_dir / "dark.jpg", 2, sharp=False)
        rp = tools["post_process"](action="reject_bad", input_path=str(rej_dir), dry_run=False)
        assert rp["ok"] is True and rp["bad_count"] == 1 and (rej_dir / "rejected" / "dark.jpg").exists()
        an = tools["post_process"](action="annotate", input_path=str(rej_dir / "good.jpg"), title="M42 Test")
        assert Path(an["output_path"]).exists()
        print("[PASS] 2. Batch 1 verified (plane_intercept, wildlife_spot, mosaic stitch, reject_bad, annotate)")

        # Batch 2: horizon offline map, satellites, aurora
        hdir = root / "hz"
        hdir.mkdir()
        for i in range(4):
            _make_img(hdir / f"h{i}.jpg", 110)
        hz = await tools["horizon"](action="map", images_dir=str(hdir))
        assert hz["ok"] is True and hz["samples"] == 4 and settings.horizon_mask_path.exists()
        assert (await tools["satellites"](action="passes"))["ok"] is True
        assert (await tools["aurora_watch"](action="start", confirm=True))["ok"] is True
        print("[PASS] 3. Batch 2 verified (parallel Canny horizon map, satellites, aurora_watch)")

        # Batch 3: mega_photo, capture context_box, lucky_stack & pro_deep_sky & bortle_buster
        mp = await tools["mega_photo"](action="run", ground_panels=2, sky_panels=1, confirm=True)
        assert mp["ok"] is True and mp["saved"] == 3
        cb = await tools["capture"](mode="context_box", confirm=True)
        assert cb["ok"] is True and len(cb["saved"]) == 2
        ls = tools["process_astro"](action="lucky_stack", input_path=str(pdir))
        pd = tools["process_astro"](action="pro_deep_sky", input_path=str(pdir / "p1.jpg"))
        bb = tools["process_astro"](action="bortle_buster", input_path=str(pdir / "p1.jpg"))
        assert Path(ls["output_path"]).exists() and Path(pd["output_path"]).exists() and Path(bb["output_path"]).exists()
        print("[PASS] 4. Batch 3 verified (mega_photo, context_box, lucky_stack, pro_deep_sky, bortle_buster)")

        # Batch 4: library sort/gallery/before_after, scheduler, device_ops, external profile date switch
        lb_rev = tools["library"](action="review")
        assert lb_rev["ok"] is True and lb_rev["count"] >= 1
        lb_sort = tools["library"](action="sort", dry_run=False)
        assert lb_sort["ok"] is True and lb_sort["count"] >= 1
        gal = tools["library"](action="gallery_html")
        ba = tools["library"](action="before_after", before_path=str(pdir / "p1.jpg"), after_path=str(pdir / "p2.jpg"))
        assert Path(gal["output_path"]).exists() and Path(ba["output_path"]).exists()

        sun_ra, sun_dec = approx_sun_radec()
        assert (await tools["scheduler"](action="add", target_name="Sun", ra=sun_ra, dec=sun_dec))["code"] == ErrorCode.SOLAR_BLOCKED
        assert (await tools["scheduler"](action="add", target_name="M42", ra=5.58, dec=-5.39))["ok"] is True
        assert (await tools["scheduler"](action="start", confirm=False))["code"] == ErrorCode.NEEDS_CONFIRM
        assert (await tools["scheduler"](action="start", confirm=True))["ok"] is True
        assert (await tools["device_ops"](action="reboot", confirm=False))["code"] == ErrorCode.NEEDS_CONFIRM
        assert (await tools["device_ops"](action="calibrate_dual", dx=2.5, dy=-1.0))["ok"] is True

        prof_path = root / "personal_profile.json"
        prof_path.write_text(
            json.dumps({
                "default_location": "site_a",
                "locations": {
                    "site_a": {"lat": 10.0, "lon": 10.0, "elevation_m": 50, "timezone": "UTC"},
                    "site_b": {"lat": 20.0, "lon": 20.0, "elevation_m": 25, "timezone": "UTC"},
                },
                "auto_switch": {"date": "2020-01-01", "target_location": "site_b"},
            }),
            encoding="utf-8",
        )
        sw = apply_external_profile(prof_path, ctx.state)
        assert sw["applied"] is True and sw["location_label"] == "site_b"
        print("[PASS] 5. Batch 4 verified (library sort/gallery/before_after, scheduler, device_ops, date auto-switch)")

        # Batch 5: pure read-only :8765 Live Viewer (zero mutating handlers)
        snap = build_status_snapshot(ctx)
        assert snap["read_only"] is True
        handler = make_viewer_handler(ctx)
        assert hasattr(handler, "do_GET") and not hasattr(handler, "do_POST")
        assert "Read-Only" in VIEWER_HTML and "EventSource('/api/stream')" in VIEWER_HTML
        print("[PASS] 6. Batch 5 verified (read-only :8765 SSE Live Viewer, zero POST/control endpoints)")

        await ctx.watchdog.stop()
        for j in ctx.jobs.list_all():
            await ctx.jobs.cancel(j["job_id"])


if __name__ == "__main__":
    asyncio.run(run_all())
