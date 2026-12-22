"""Permanent Round-3 regression suite: real HTTP/1.1 keep-alive viewer pulls, offline error propagation,
watchdog outage/backup storm protection, media crashes, AI detector reset/path hygiene, sky & profile safety."""

from __future__ import annotations

import asyncio
import math
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from seestar_v2.config import Settings
from seestar_v2.context import build_context
from seestar_v2.core.media import stitch_panels_to_width
from seestar_v2.core.profile import apply_external_profile
from seestar_v2.driver import AlpacaDriver, MockSeestarDriver
from seestar_v2.plugins import load_plugins
from seestar_v2.safety import ErrorCode
from seestar_v2.server import register_tools
from seestar_v2.sky import SkyIntel
from seestar_v2.viewer import (
    _PersistentLoopRunner,
    _ReusableDaemonHTTPServer,
    _run_pull_sync,
    build_status_snapshot,
    make_viewer_handler,
)
from seestar_v2.vision import OptionalAIDetector, score_frame


class _Collector:
    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def tool(self, name: str | None = None):
        def dec(fn: Any) -> Any:
            self.tools[name or fn.__name__] = fn
            return fn

        return dec


def _make_jpeg() -> bytes:
    ok_enc, buf = cv2.imencode(".jpg", np.full((60, 80, 3), 120, dtype=np.uint8))
    assert ok_enc
    return buf.tobytes()


async def test_viewer_keepalive_modes_and_shutdown() -> None:
    """Verify Findings #3, #5, #6 against a real HTTP/1.1 keep-alive MJPEG/snapshot server."""
    jpg = _make_jpeg()

    class KeepAliveImg(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if "snapshot" in self.path:
                body = jpg
                ct = "image/jpeg"
            else:
                body = b"\r\n--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n--frame\r\n"
                ct = "multipart/x-mixed-replace; boundary=frame"
            self.send_response(200)
            self.send_header("Content-Type", ct)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)

    img_srv = ThreadingHTTPServer(("127.0.0.1", 0), KeepAliveImg)
    img_port = img_srv.server_address[1]
    threading.Thread(target=img_srv.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Persistent loop runner handles 5 consecutive HTTP/1.1 keep-alive pulls for both /vid and /snapshot.jpg
            for mode in ("vid", "snapshot"):
                cfg = Settings(
                    data_dir=Path(tmp) / f"d_{mode}",
                    media_dir=Path(tmp) / f"m_{mode}",
                    driver_mode="alpaca",
                    frame_source=mode,
                    imaging_url_override=f"http://127.0.0.1:{img_port}",
                    frame_timeout_s=2.0,
                )
                ctx = build_context(cfg)
                runner = _PersistentLoopRunner()
                try:
                    for i in range(5):
                        out = _run_pull_sync(ctx, runner=runner)
                        assert out is not None and len(out) == len(jpg), (
                            f"Keep-alive pull #{i + 1} failed for {mode}: {ctx.stream.last_error}"
                        )
                finally:
                    runner.run(ctx.driver.close(), timeout=2.0)
                    runner.close()

            # 2. Camera indicator ordering & telephoto mode normalization
            c1 = build_context(Settings(data_dir=Path(tmp) / "c1", media_dir=Path(tmp) / "m1", driver_mode="mock"))
            c1.events.publish("camera_switched", {"mode": "tele"})
            c1.events.publish("goto_completed", {"target": "M42"})
            assert build_status_snapshot(c1)["active_camera"] == "tele"

            c2 = build_context(Settings(data_dir=Path(tmp) / "c2", media_dir=Path(tmp) / "m2", driver_mode="mock"))
            c2.events.publish("camera_switched", {"mode": "tele"})
            c2.events.publish("camera_switched", {"mode": "wide"})
            assert build_status_snapshot(c2)["active_camera"] == "wide"

            c3 = build_context(Settings(data_dir=Path(tmp) / "c3", media_dir=Path(tmp) / "m3", driver_mode="mock"))
            c3.events.publish("camera_switched", {"mode": "star"})
            assert build_status_snapshot(c3)["active_camera"] == "tele"

            # 3. Clean fast shutdown even while an SSE client tab is connected
            stop_event = threading.Event()
            runner_sse = _PersistentLoopRunner()
            v_srv = _ReusableDaemonHTTPServer(
                ("127.0.0.1", 0),
                make_viewer_handler(c3, stop_event=stop_event, loop_runner=runner_sse),
            )
            v_port = v_srv.server_address[1]
            v_thread = threading.Thread(target=v_srv.serve_forever, daemon=True)
            v_thread.start()
            sse_ready = threading.Event()

            def _open_sse() -> None:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{v_port}/api/stream", timeout=3.0) as r:
                        _ = r.readline()
                        sse_ready.set()
                        while not stop_event.is_set():
                            if not r.readline():
                                break
                except Exception:
                    sse_ready.set()

            sse_t = threading.Thread(target=_open_sse, daemon=True)
            sse_t.start()
            assert sse_ready.wait(timeout=2.0)
            t0 = time.monotonic()
            stop_event.set()
            v_srv.shutdown()
            v_srv.server_close()
            runner_sse.close()
            dt = time.monotonic() - t0
            assert dt < 2.0, f"Viewer shutdown hung with open SSE client: {dt:.2f}s"
    finally:
        img_srv.shutdown()
        img_srv.server_close()
    print("[PASS] 1. Viewer HTTP/1.1 keep-alive pulls, camera mode ordering & clean SSE shutdown verified")


async def test_watchdog_offline_cooldown_and_single_backup() -> None:
    """Verify Findings #1, #2, #17: healthy link never killed, offline park cools down with <=1 backup, stop() short-circuits."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg = Settings(
            data_dir=root / "data",
            media_dir=root / "media",
            driver_mode="alpaca",
            base_url_override="http://127.0.0.1:59997",
            disconnect_park_s=0.05,
            offline_cooldown_s=15.0,
            request_timeout_s=0.2,
        )
        assert Settings().request_timeout_s >= 12.0
        ctx = build_context(cfg)
        try:
            await asyncio.sleep(0.08)
            r1 = await ctx.watchdog.check_once()
            r2 = await ctx.watchdog.check_once()
            r3 = await ctx.watchdog.check_once()
            assert r1 is not None and r1["ok"] is False
            assert r2 is None and r3 is None, "Offline watchdog retry storm not cooled down!"
            bk_dir = root / "backups"
            if bk_dir.exists():
                assert len(list(bk_dir.glob("*.zip"))) <= 1, "Offline outage created multiple backups!"
            # stop() short-circuits on DEVICE_OFFLINE
            stop_res = await ctx.driver.stop()
            assert stop_res["ok"] is False and stop_res["code"] == ErrorCode.DEVICE_OFFLINE
        finally:
            await ctx.driver.close()
    print("[PASS] 2. Watchdog offline cooldown, single outage backup & stop() short-circuit verified")


async def test_offline_error_propagation_and_fuzz() -> None:
    """Verify Findings #4, #7, #8, #9, #12, #13, #14, #15, #16, #18, #19."""
    builtin = Path(__file__).resolve().parents[1] / "src" / "seestar_v2" / "plugins_builtin"
    jpg = _make_jpeg()

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        # --- Offline Alpaca error propagation (#4, #8) ---
        cfg_off = Settings(
            data_dir=root / "off_data",
            media_dir=root / "off_media",
            driver_mode="alpaca",
            base_url_override="http://127.0.0.1:59996",
            imaging_url_override="http://127.0.0.1:59995",
            request_timeout_s=0.15,
            frame_timeout_s=0.15,
        )
        ctx_off = build_context(cfg_off)
        col_off = _Collector()
        register_tools(col_off, ctx_off)
        load_plugins(builtin, col_off, ctx_off)
        t_off = col_off.tools
        try:
            assert (await t_off["scheduler"](action="get"))["ok"] is False
            assert (await t_off["scheduler"](action="create"))["ok"] is False
            assert (await t_off["scheduler"](action="add", target_name="M31", ra=0.71, dec=41.26))["ok"] is False
            assert (await t_off["scheduler"](action="start", confirm=True))["ok"] is False
            assert (await t_off["scheduler"](action="pause"))["ok"] is False
            assert not (cfg_off.data_dir / "schedule.json").exists(), "Offline add/create mutated schedule.json!"
            dji_off = await t_off["dji_activetrack"](action="step", detected=True, meas_cx=0.9, meas_cy=0.5, zoom_level=2.5, execute=True, confirm=True)
            assert dji_off["ok"] is False
            assert all(e["type"] != "camera_switched" for e in ctx_off.events.recent(20))
            assert (await t_off["mosaic"](kind="milky_way", action="run", panels_x=2, panels_y=1, confirm=True))["ok"] is False
            assert (await t_off["mega_photo"](action="run", ground_panels=2, sky_panels=0, confirm=True))["ok"] is False
            assert (await t_off["comets"](action="track", name="C/2023 A3", confirm=True))["code"] == ErrorCode.INVALID_INPUT
            r_com = await t_off["comets"](action="track", name="C/2023 A3 ra=5.58 dec=-5.39", confirm=True)
            assert r_com["ok"] is True
            await asyncio.sleep(0.1)
            j_com = await t_off["jobs"](action="get", job_id=r_com["job_id"])
            assert j_com["job"]["status"] == "failed", f"Expected failed comet job offline, got {j_com}"
        finally:
            await ctx_off.watchdog.stop()
            await ctx_off.driver.close()

        # Alpaca create_schedule string error rejected
        t_str = httpx.MockTransport(lambda req: httpx.Response(200, json={"Value": "scheduler is still active", "ErrorNumber": 0}))
        drv_str = AlpacaDriver(Settings(), transport=t_str)
        try:
            assert (await drv_str.call_action("create_schedule"))["ok"] is False
        finally:
            await drv_str.close()

        # --- Mock fuzz & media safety (#7, #9, #12, #13, #18, #19) ---
        cfg = Settings(data_dir=root / "d", media_dir=root / "m", driver_mode="mock")
        ctx = build_context(cfg, driver=MockSeestarDriver(battery_pct=90))
        col = _Collector()
        register_tools(col, ctx)
        load_plugins(builtin, col, ctx)
        tools = col.tools

        # lucky_stack mixed resolutions
        mix = root / "mix"
        mix.mkdir()
        cv2.imwrite(str(mix / "a.jpg"), np.full((100, 100, 3), 120, dtype=np.uint8))
        cv2.imwrite(str(mix / "b.jpg"), np.full((120, 160, 3), 120, dtype=np.uint8))
        assert tools["process_astro"](action="lucky_stack", input_path=str(mix), keep_fraction=1.0)["ok"] is True

        # stitch BGRA + BGR
        pano, _ = stitch_panels_to_width(
            [np.full((60, 80, 4), 100, dtype=np.uint8), np.full((60, 80, 3), 100, dtype=np.uint8)],
            target_width=0,
        )
        assert pano.ndim == 3 and pano.shape[2] == 3

        # before_after extreme aspect ratios
        p1, p2 = root / "tall.png", root / "wide.png"
        cv2.imwrite(str(p1), np.full((1000, 2, 3), 100, dtype=np.uint8))
        cv2.imwrite(str(p2), np.full((2, 1000, 3), 100, dtype=np.uint8))
        assert tools["library"](action="before_after", before_path=str(p1), after_path=str(p2))["ok"] is True

        # score_frame BGRA
        assert score_frame(np.full((60, 80, 4), 120, dtype=np.uint8))["keep"] is True

        # Explicit missing image_path rejected (no silent fallback to live frame)
        assert (await tools["dji_activetrack"](action="lock_target", image_path=str(root / "NOPE.jpg")))["code"] == ErrorCode.NOT_FOUND
        assert (await tools["dji_activetrack"](action="detect_step", image_path=str(root / "NOPE.jpg")))["code"] == ErrorCode.NOT_FOUND

        # dji_activetrack rejects bool/NaN strictly
        assert (await tools["dji_activetrack"](action="step", meas_cx=math.nan))["code"] == ErrorCode.INVALID_INPUT
        assert (await tools["dji_activetrack"](action="step", meas_cx=True))["code"] == ErrorCode.INVALID_INPUT
        assert (await tools["dji_activetrack"](action="step", dt=True))["code"] == ErrorCode.INVALID_INPUT
        assert (await tools["dji_activetrack"](action="step", zoom_level=math.inf))["code"] == ErrorCode.INVALID_INPUT

        # post_process(reject_bad) rejects single file
        assert tools["post_process"](action="reject_bad", input_path=str(p1))["code"] == ErrorCode.INVALID_INPUT

        # library(sort) collision adds _1 instead of nesting
        b1 = cfg.unsorted_dir / "dup_bundle"
        b1.mkdir(parents=True)
        (b1 / "metadata.json").write_text('{"location_label":"home","category":"misc"}', encoding="utf-8")
        (b1 / "a.jpg").write_bytes(jpg)
        dest_existing = cfg.media_dir / "home" / "misc" / "dup_bundle"
        dest_existing.mkdir(parents=True)
        (dest_existing / "old.jpg").write_bytes(jpg)
        sr = tools["library"](action="sort", dry_run=False)
        assert sr["ok"] is True
        assert not (dest_existing / "dup_bundle").exists()
        assert (cfg.media_dir / "home" / "misc" / "dup_bundle_1").exists()

        # library(gallery_html) & daily_showcase exclude rejected/
        rej_dir = dest_existing / "rejected"
        rej_dir.mkdir()
        cv2.imwrite(str(rej_dir / "bad.jpg"), np.full((60, 80, 3), 100, dtype=np.uint8))
        gal = tools["library"](action="gallery_html")
        show = tools["library"](action="daily_showcase")
        assert not any("rejected" in p.lower() for p in show["latest"])
        assert gal["images"] == show["total_images"] == 2

        # AI detector reset_all clears tier_calls (#14)
        det = OptionalAIDetector()
        det.tier_calls["scout_n320"] = 42
        det.reset_all()
        assert all(v == 0 for v in det.tier_calls.values())

        # Malformed profile handled safely without crash (#16)
        bad_prof = root / "bad_profile.json"
        bad_prof.write_text('{"default_location":"home","locations":{"home":{"lat":"not_a_num"}}}', encoding="utf-8")
        prof_res = apply_external_profile(bad_prof, ctx.state)
        assert prof_res["applied"] is False

        # SkyIntel safe_to_observe is False when weather is unavailable (#15)
        sky = SkyIntel(cfg, ctx.state, ctx.cache)
        ctx.state.update({"is_indoors": False})
        orig_w = sky.get_weather_and_dew
        orig_a = sky.get_aurora

        async def _no_weather(*, force_refresh: bool = False) -> dict[str, Any]:
            return {"source": "unavailable", "error": "offline"}

        async def _ok_aurora(*, force_refresh: bool = False) -> dict[str, Any]:
            return {"source": "cache", "kp": 2.0, "aurora_watch": False}

        sky.get_weather_and_dew = _no_weather  # type: ignore[method-assign]
        sky.get_aurora = _ok_aurora  # type: ignore[method-assign]
        plan = await sky.plan_tonight_parallel()
        sky.get_weather_and_dew = orig_w  # type: ignore[method-assign]
        sky.get_aurora = orig_a  # type: ignore[method-assign]
        assert plan["safe_to_observe"] is False and plan["weather_available"] is False

        await ctx.watchdog.stop()
    print("[PASS] 3. Offline error propagation, create_schedule string error, media/AI/profile/sky fuzz regressions verified")


async def test_round4_regressions() -> None:
    """Permanent regression checks for every Round-4 finding (P0-P3)."""
    import json

    from seestar_v2.plugins_builtin.sky_watches import _parse_ra_dec_from_text
    from seestar_v2.vision import Detection

    builtin = Path(__file__).resolve().parents[1] / "src" / "seestar_v2" / "plugins_builtin"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        # 1. Watchdog heartbeat() MUST NOT mask real link loss; rain_spike retries quickly (<=5s)
        cfg_wd = Settings(
            data_dir=root / "wd",
            media_dir=root / "wm",
            driver_mode="alpaca",
            base_url_override="http://127.0.0.1:59994",
            disconnect_park_s=0.12,
            request_timeout_s=0.1,
        )
        ctx_wd = build_context(cfg_wd)
        try:
            await asyncio.sleep(0.16)
            ctx_wd.watchdog.heartbeat()
            res_disc = await ctx_wd.watchdog.check_once()
            assert res_disc is not None and res_disc["reason"] == "disconnect_timeout"
        finally:
            await ctx_wd.driver.close()

        mock_r = MockSeestarDriver(battery_pct=90)
        await mock_r.goto("M42", 5.58, -5.39)
        orig_park = mock_r.park

        async def _busy_park() -> dict[str, Any]:
            return {"ok": False, "code": ErrorCode.DEVICE_ERROR, "error": "mount busy"}

        mock_r.park = _busy_park  # type: ignore[method-assign]
        ctx_r = build_context(Settings(data_dir=root / "rd", media_dir=root / "rm", driver_mode="mock"), driver=mock_r)
        ctx_r.watchdog.set_rain_alert(True)
        rr1 = await ctx_r.watchdog.check_once()
        assert rr1 is not None and rr1["ok"] is False
        retry_in = ctx_r.watchdog._park_retry_after - time.monotonic()
        assert retry_in <= 5.5, f"rain_spike retry cooldown too long: {retry_in:.1f}s"
        mock_r.park = orig_park  # type: ignore[method-assign]
        await ctx_r.watchdog.stop()

        # 2. Comet sexagesimal parsing does NOT truncate minutes/seconds
        parsed = _parse_ra_dec_from_text("C/2023 A3 ra=05h35m17s dec=-05d23m28s")
        assert parsed is not None and abs(parsed[0] - 5.588055) < 0.001 and abs(parsed[1] + 5.391111) < 0.001

        # 3. AI detector does NOT count fake relocks on stateless initial acquire / verifier refresh
        det = OptionalAIDetector(relock_threshold=0.72)
        scene = np.full((360, 640, 3), (45, 75, 45), dtype=np.uint8)
        cv2.rectangle(scene, (200, 150), (300, 200), (55, 145, 225), -1)
        cv2.rectangle(scene, (200, 200), (300, 250), (40, 110, 190), -1)
        det.pick_target(scene, [Detection("dog", 0.9, (200, 150, 300, 250), 0.39, 0.56, track_id=None)], subject_type="dog")
        p2 = det.pick_target(scene, [Detection("dog", 0.9, (200, 150, 300, 250), 0.39, 0.56, track_id=1)], subject_type="dog")
        p20 = det.pick_target(scene, [Detection("dog", 0.9, (200, 150, 300, 250), 0.39, 0.56, track_id=None)], subject_type="dog")
        p21 = det.pick_target(scene, [Detection("dog", 0.9, (200, 150, 300, 250), 0.39, 0.56, track_id=1)], subject_type="dog")
        assert not p2.relocked and not p20.relocked and not p21.relocked and det.relocks_count == 0

        # 4. Viewer stale track box cannot override newer camera_switched('wide'); bad ts never crashes
        c_v = build_context(Settings(data_dir=root / "vd", media_dir=root / "vm", driver_mode="mock"))
        c_v.publish_track([0.2, 0.2, 0.2, 0.2], camera="tele")
        await asyncio.sleep(0.01)
        c_v.events.publish("camera_switched", {"mode": "wide"})
        assert build_status_snapshot(c_v)["active_camera"] == "wide"
        c_v.last_track = {"bbox_norm": [0.1, 0.1, 0.2, 0.2], "ts": "not_a_float"}
        assert build_status_snapshot(c_v)["tracking_box"] is None

        # 5. Alpaca Value: None rejected in get_state() & get_focus()
        t_none = httpx.MockTransport(lambda req: httpx.Response(200, json={"ErrorNumber": 0, "Value": None}))
        drv_none = AlpacaDriver(Settings(), transport=t_none)
        try:
            assert (await drv_none.get_state())["ok"] is False
            assert (await drv_none.get_focus())["ok"] is False
        finally:
            await drv_none.close()

        # 6. Remaining offline tools fail cleanly & goto(offline) does NOT arm watchdog
        cfg_off = Settings(
            data_dir=root / "od",
            media_dir=root / "om",
            driver_mode="alpaca",
            base_url_override="http://127.0.0.1:59993",
            imaging_url_override="http://127.0.0.1:59992",
            request_timeout_s=0.1,
            frame_timeout_s=0.1,
        )
        ctx_off = build_context(cfg_off)
        col_off = _Collector()
        register_tools(col_off, ctx_off)
        load_plugins(builtin, col_off, ctx_off)
        t_off = col_off.tools
        try:
            assert (await t_off["wildlife_spot"](mode="bird", max_frames=1, confirm=True))["ok"] is False
            assert (await t_off["plane_intercept"](mode="acquire", max_frames=1, confirm=True))["ok"] is False
            assert (await t_off["capture"](mode="context_box", confirm=True))["ok"] is False
            assert (await t_off["horizon"](action="map", confirm=True))["ok"] is False
            assert (await t_off["aurora_watch"](action="start", confirm=True))["ok"] is False
            assert (await t_off["satellites"](action="track", confirm=True))["ok"] is False
            assert (await t_off["goto"](target_name="M42", ra=5.58, dec=-5.39, confirm=True))["ok"] is False
            assert ctx_off.watchdog.running is False
        finally:
            await ctx_off.watchdog.stop()
            await ctx_off.driver.close()

        # 7. scheduler sexagesimal add + remote-synced import; gallery_html truncation metadata; dir/file checks; broken plugin isolation
        c_m = build_context(Settings(data_dir=root / "md", media_dir=root / "mm", driver_mode="mock"))
        cm = _Collector()
        register_tools(cm, c_m)
        load_plugins(builtin, cm, c_m)
        r_sex = await cm.tools["scheduler"](action="add", target_name="M42", ra="05h35m17s", dec="-05d23m28s")
        assert r_sex["ok"] is True and abs(r_sex["added"]["ra"] - 5.5881) < 0.001
        imp = root / "imp.json"
        imp.write_text(json.dumps([{"target_name": "M31", "ra": 0.71, "dec": 41.27, "duration_s": 120}]), encoding="utf-8")
        c_m.driver.call_log.clear()
        r_imp = await cm.tools["scheduler"](action="import", file_path=str(imp))
        assert r_imp["ok"] is True and r_imp["synced_remote"] is True and "action:add_schedule_item" in c_m.driver.call_log

        gdir = c_m.settings.media_dir / "cap"
        gdir.mkdir(parents=True)
        tiny = np.full((8, 8, 3), 100, dtype=np.uint8)
        for i in range(105):
            cv2.imwrite(str(gdir / f"i_{i:03d}.jpg"), tiny)
        r_gal = cm.tools["library"](action="gallery_html")
        assert r_gal["images"] == 105 and r_gal["shown"] == 100 and r_gal["truncated"] is True

        assert cm.tools["post_process"](action="annotate", input_path=str(gdir))["code"] == ErrorCode.INVALID_INPUT
        assert cm.tools["process_astro"](action="lucky_stack", input_path=str(gdir / "i_000.jpg"))["code"] == ErrorCode.INVALID_INPUT

        bad_pdir = root / "bad_plugins"
        bad_pdir.mkdir()
        (bad_pdir / "broken.py").write_text("raise RuntimeError('boom')\n", encoding="utf-8")
        assert load_plugins(bad_pdir, cm, c_m) == []
        assert any(e["type"] == "plugin_load_error" for e in c_m.events.recent(10))
        await c_m.watchdog.stop()
    print("[PASS] 4. Round-4 regressions (watchdog heartbeat/rain retry, comet/scheduler sexagesimal, AI relock, viewer ts/cam, Value:null, offline tools, gallery, plugin isolation) verified")


async def test_round5_regressions() -> None:
    """Permanent regression checks for all 10 Round-5 edge-case fixes."""
    import json

    from seestar_v2.core import JobManager, TTLCache, write_image
    from seestar_v2.plugins_builtin.extended_suite import _ascii_label
    from seestar_v2.plugins_builtin.sky_watches import _parse_ra_dec_from_text
    from seestar_v2.vision import Detection, TargetReID

    builtin = Path(__file__).resolve().parents[1] / "src" / "seestar_v2" / "plugins_builtin"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        # 1. Spaced sexagesimal comet parsing (forward & reversed order)
        p1 = _parse_ra_dec_from_text("C/2023 A3 ra=05h 35m 17s dec=-05d 23m 28s")
        p2 = _parse_ra_dec_from_text("C/2023 A3 dec=-05d 23m 28s ra=05h 35m 17s")
        assert p1 is not None and abs(p1[0] - 5.588055) < 0.001 and abs(p1[1] + 5.391111) < 0.001
        assert p2 == p1

        # 2. scheduler(export) dir rejection & scheduler(import) remote rollback on partial failure
        c_s = build_context(Settings(data_dir=root / "sd", media_dir=root / "sm", driver_mode="mock"))
        cs = _Collector()
        register_tools(cs, c_s)
        load_plugins(builtin, cs, c_s)
        exp_dir = root / "exp_dir"
        exp_dir.mkdir()
        assert (await cs.tools["scheduler"](action="export", file_path=str(exp_dir)))["code"] == ErrorCode.INVALID_INPUT

        imp2 = root / "imp2.json"
        imp2.write_text(
            json.dumps([
                {"target_name": "M42", "ra": 5.58, "dec": -5.39, "duration_s": 120},
                {"target_name": "M31", "ra": 0.71, "dec": 41.27, "duration_s": 120},
            ]),
            encoding="utf-8",
        )
        create_calls = [0]
        add_calls = [0]
        orig_ca = c_s.driver.call_action

        async def _fail_second(action: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
            if action == "create_schedule":
                create_calls[0] += 1
            if action == "add_schedule_item":
                add_calls[0] += 1
                if add_calls[0] == 2:
                    return {"ok": False, "code": ErrorCode.DEVICE_ERROR, "error": "rejected #2"}
            return await orig_ca(action, params)

        c_s.driver.call_action = _fail_second  # type: ignore[method-assign]
        r_imp = await cs.tools["scheduler"](action="import", file_path=str(imp2))
        c_s.driver.call_action = orig_ca  # type: ignore[method-assign]
        assert r_imp["ok"] is False and create_calls[0] == 2, "import must roll back partial remote items!"

        # 3. AI detector counts real confirm_m640 recovery relock exactly ONCE (no double-count on scout bind)
        det = OptionalAIDetector(relock_threshold=0.72)
        scene = np.full((360, 640, 3), (45, 75, 45), dtype=np.uint8)
        cv2.rectangle(scene, (200, 150), (300, 200), (55, 145, 225), -1)
        cv2.rectangle(scene, (200, 200), (300, 250), (40, 110, 190), -1)
        det.pick_target(scene, [Detection("dog", 0.9, (200, 150, 300, 250), 0.39, 0.56, track_id=1)], subject_type="dog")
        det.reset_track_id()
        p_rec = det.pick_target(scene, [Detection("dog", 0.9, (200, 150, 300, 250), 0.39, 0.56, track_id=None)], subject_type="dog")
        p_bind = det.pick_target(scene, [Detection("dog", 0.9, (200, 150, 300, 250), 0.39, 0.56, track_id=2)], subject_type="dog")
        assert p_rec.relocked is True and p_bind.relocked is False and det.relocks_count == 1

        # 4. write_image supports Windows Unicode/non-ASCII paths
        uni_path = root / "café_dir" / "photo_★.jpg"
        assert write_image(uni_path, np.full((32, 32, 3), 120, dtype=np.uint8)) is None and uni_path.exists()

        # 5. safe_park short-circuits on DEVICE_OFFLINE (no second force=True timeout)
        off_drv = AlpacaDriver(Settings(base_url_override="http://127.0.0.1:59991", request_timeout_s=0.1))
        ctx_p = build_context(Settings(data_dir=root / "pd", media_dir=root / "pm", driver_mode="alpaca"), driver=off_drv)
        sent: list[str] = []
        orig_put = off_drv._put

        async def _log_put(action: str, params: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
            sent.append(action)
            return await orig_put(action, params, **kw)

        off_drv._put = _log_put  # type: ignore[method-assign]
        try:
            await ctx_p.watchdog.safe_park("disconnect_timeout")
        finally:
            await off_drv.close()
        assert sent == ["force_stop_goto"], f"Expected short-circuit after DEVICE_OFFLINE, got {sent}"

        # 6. Standalone viewer merges remote events even after local event; rejects bad bbox_norm
        cfg_v = Settings(data_dir=root / "vd5", media_dir=root / "vm5", driver_mode="mock")
        mcp_ctx = build_context(cfg_v)
        mcp_ctx.events.publish("goto_completed", {"target": "M42"})
        mcp_ctx.events.publish("camera_switched", {"mode": "tele"})
        viewer_ctx = build_context(cfg_v)
        viewer_ctx.events.set_on_publish(None)  # matches standalone serve_viewer() read-only mode
        viewer_ctx.events.publish("plugin_load_error", {"plugin": "x", "error": "y"})
        viewer_ctx.last_track = {"bbox_norm": [math.nan, -5.0, "bad", 9.0], "ts": time.time()}
        snap = build_status_snapshot(viewer_ctx)
        ev_types = {e["type"] for e in snap["events"]}
        assert {"goto_completed", "camera_switched", "plugin_load_error"}.issubset(ev_types)
        assert snap["active_camera"] == "tele" and snap["tracking_box"] is None

        # 7. TargetReID.load handles corrupted JSON safely without crashing
        bad_reid = root / "bad_reid.json"
        bad_reid.write_text('{"anchor_sig": "not_a_list", "gallery": 123, "relock_threshold": "bad"}', encoding="utf-8")
        reid = TargetReID.load(bad_reid)
        assert reid.is_locked is False and reid.gallery == []

        # 8. Postcard Unicode sanitizer converts degree sign cleanly
        assert "deg" in _ascii_label("Alt 35°") and "°" not in _ascii_label("Alt 35°")

        # 9. JobManager & TTLCache bound memory cleanly
        jm = JobManager(max_history=10)
        for i in range(25):
            jm.start(f"j{i}", lambda: asyncio.sleep(0.0))
        await asyncio.sleep(0.05)
        jm.start("final", lambda: asyncio.sleep(0.0))
        await asyncio.sleep(0.02)
        assert len(jm.list_all()) <= 11

        cc = TTLCache(root / "cc", max_mem_entries=16)
        for i in range(30):
            cc.set(f"k{i}", {"i": i}, ttl_s=60.0)
        assert len(cc._mem) <= 16

        # 10. Final 5 nitpicks: rollback restores prior item, bool ts/box clamp, handler.close_runner, ReID floor, NaN TTL, cancel timeout
        await cs.tools["scheduler"](action="add", target_name="OLD_M42", ra=5.58, dec=-5.39)
        rb_cnt = [0]
        rb_log: list[str] = []
        orig_ca2 = c_s.driver.call_action

        async def _fail_imp2(action: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
            rb_log.append(action)
            if action == "add_schedule_item":
                rb_cnt[0] += 1
                if rb_cnt[0] == 2:
                    return {"ok": False, "code": ErrorCode.DEVICE_ERROR, "error": "fail #2"}
            return await orig_ca2(action, params)

        c_s.driver.call_action = _fail_imp2  # type: ignore[method-assign]
        r_rb = await cs.tools["scheduler"](action="import", file_path=str(imp2))
        c_s.driver.call_action = orig_ca2  # type: ignore[method-assign]
        assert r_rb["ok"] is False and rb_log.count("create_schedule") == 2 and rb_log[-1] == "add_schedule_item"
        assert [x["target_name"] for x in (await cs.tools["scheduler"](action="get"))["items"]] == ["OLD_M42"]

        viewer_ctx.viewer_state_path.write_text(
            json.dumps({"events": [{"ts": True, "type": "b"}, {"ts": 100.0, "type": "a"}], "last_track": {"bbox_norm": [0.9, 0.9, 0.5, 0.5], "ts": time.time()}}),
            encoding="utf-8",
        )
        viewer_ctx.last_track = None
        snap6 = build_status_snapshot(viewer_ctx)
        assert snap6["tracking_box"] == [0.9, 0.9, 0.1, 0.1]
        h_cls = make_viewer_handler(viewer_ctx)
        assert hasattr(h_cls, "close_runner")
        h_cls.close_runner()

        p_zero = root / "reid_zero.json"
        p_zero.write_text(json.dumps({"anchor_sig": [1.0, 0.0], "relock_threshold": 0.0}), encoding="utf-8")
        assert TargetReID.load(p_zero).relock_threshold >= 0.3

        cc.set("nan_ttl", {"ok": 1}, ttl_s=math.nan)
        assert cc.get("nan_ttl") == {"ok": 1}

        await c_s.watchdog.stop()
    print("[PASS] 5. Round-5 regressions (spaced comet coords, import rollback, export dir, confirm relock count, Unicode write_image, safe_park short-circuit, viewer merge/bbox, corrupt ReID, bounded caches) verified")


async def run_all() -> None:
    await test_viewer_keepalive_modes_and_shutdown()
    await test_watchdog_offline_cooldown_and_single_backup()
    await test_offline_error_propagation_and_fuzz()
    await test_round4_regressions()
    await test_round5_regressions()


if __name__ == "__main__":
    asyncio.run(run_all())
