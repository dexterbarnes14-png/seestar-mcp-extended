"""Wire-contract & regression tests verifying seestar_alp protocol fidelity and every P0-P3 audit fix."""

from __future__ import annotations

import asyncio
import json
import math
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import cv2
import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from seestar_v2.config import Settings
from seestar_v2.context import build_context
from seestar_v2.core import EventBus, StateStore, TTLCache, create_bundle, list_images, write_image
from seestar_v2.core.profile import apply_external_profile
from seestar_v2.driver import AlpacaDriver, MockSeestarDriver
from seestar_v2.driver.normalize import extract_battery, extract_focus, extract_parked
from seestar_v2.plugins import load_plugins
from seestar_v2.plugins_builtin.extended_suite import _annotate_postcard, _apply_cinematic_bokeh
from seestar_v2.plugins_builtin.sky_watches import is_in_date_window
from seestar_v2.safety import ErrorCode, SafetyGuard
from seestar_v2.safety.ephemeris import parse_dec_deg, parse_ra_hours
from seestar_v2.safety.preflight import run_preflight
from seestar_v2.server import register_tools
from seestar_v2.viewer import VIEWER_HTML, _fetch_latest_or_pull, build_status_snapshot
from seestar_v2.vision import OptionalAIDetector

REAL_ALPACA_ACTIONS = frozenset({
    "method_sync",
    "method_async",
    "goto_target",
    "force_stop_goto",
    "adjust_focus",
    "start_stack",
    "play_sound",
    "get_schedule",
    "create_schedule",
    "add_schedule_item",
    "remove_schedule_item",
    "start_scheduler",
    "pause_scheduler",
    "stop_scheduler",
})

REQUIRED_MOSAIC_KEYS = frozenset({
    "target_name",
    "ra",
    "dec",
    "is_j2000",
    "is_use_lp_filter",
    "panel_time_sec",
    "ra_num",
    "dec_num",
    "panel_overlap_percent",
    "gain",
})


def _make_fake_jpeg_with_exif_thumb() -> bytes:
    img = np.full((120, 160, 3), (40, 80, 140), dtype=np.uint8)
    cv2.circle(img, (80, 60), 22, (240, 220, 180), -1)
    ok_enc, buf = cv2.imencode(".jpg", img)
    assert ok_enc
    raw = buf.tobytes()
    thumb = b"\xff\xd8\x00\x01\x02\xff\xd9"
    app1_payload = b"Exif\x00\x00" + thumb
    app1 = b"\xff\xe1" + (len(app1_payload) + 2).to_bytes(2, "big") + app1_payload
    return raw[:2] + app1 + raw[2:]


async def test_alpaca_wire_contract() -> None:
    """Verify AlpacaDriver against a strict replica of smart-underworld/seestar_alp :5555 & :7556."""
    seen: list[tuple[str, dict[str, Any]]] = []
    jpeg_bytes = _make_fake_jpeg_with_exif_thumb()
    flaky_503_once = {"done": False}
    fail_img_port = {"down": False}
    goto_busy = {"busy": False}
    schedule_list: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 7556:
            if fail_img_port["down"]:
                raise httpx.ConnectError("simulated imaging port outage")
            if request.url.path.endswith("/snapshot.jpg"):
                return httpx.Response(503, text="stack not running")
            if request.url.path.endswith("/vid"):
                boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n--frame--\r\n"
                return httpx.Response(200, content=boundary, headers={"Content-Type": "multipart/x-mixed-replace; boundary=frame"})
            return httpx.Response(404)

        assert request.method == "PUT"
        assert request.url.path == "/api/v1/telescope/1/action"
        form = {k: v[0] for k, v in parse_qs(request.content.decode("utf-8")).items()}
        assert "ClientID" in form and "ClientTransactionID" in form
        action = form["Action"]
        assert action in REAL_ALPACA_ACTIONS, f"INVALID seestar_alp Action: {action!r}"
        params = json.loads(form["Parameters"])
        seen.append((action, params))

        if action == "method_sync" and params.get("method") == "get_device_state" and not flaky_503_once["done"]:
            flaky_503_once["done"] = True
            return httpx.Response(503, text="transient busy")

        if action == "goto_target" and goto_busy["busy"]:
            return httpx.Response(200, json={"ErrorNumber": 0, "Value": False})

        if action == "add_schedule_item":
            assert params.get("action") == "start_mosaic"
            mp = params["params"]
            missing = REQUIRED_MOSAIC_KEYS - set(mp.keys())
            assert not missing, f"seestar_alp start_mosaic_item missing keys: {missing}"
            entry = {"schedule_item_id": "item-uuid-1234", **params}
            schedule_list.append(entry)
            return httpx.Response(200, json={"ErrorNumber": 0, "Value": {"list": schedule_list}})

        if action == "remove_schedule_item":
            assert "schedule_item_id" in params and params["schedule_item_id"]
            return httpx.Response(200, json={"ErrorNumber": 0, "Value": {"list": []}})

        if action == "method_sync":
            method = params["method"]
            if method == "iscope_stop_view":
                assert "params" in params and "stage" in params["params"]
            if method == "iscope_start_view":
                mode = params["params"]["mode"]
                assert mode in ("star", "scenery", "sun", "moon"), f"Invalid firmware view mode: {mode!r}"
            if method == "get_device_state":
                return httpx.Response(
                    200,
                    json={
                        "ErrorNumber": 0,
                        "Value": {
                            "jsonrpc": "2.0",
                            "code": 0,
                            "result": {
                                "pi_status": {"battery_capacity": 83, "temp": 26.5, "charger_status": "Discharging"},
                                "mount": {"close": True},
                            },
                        },
                    },
                )
            if method == "get_focuser_position":
                return httpx.Response(
                    200,
                    json={"ErrorNumber": 0, "Value": {"jsonrpc": "2.0", "code": 0, "result": 1620}},
                )
            if method == "trigger_fw_error":
                return httpx.Response(
                    200,
                    json={"ErrorNumber": 0, "Value": {"code": 207, "error": "mount busy"}},
                )
            return httpx.Response(200, json={"ErrorNumber": 0, "Value": {"code": 0, "result": "ok"}})

        return httpx.Response(200, json={"ErrorNumber": 0, "Value": {"code": 0, "result": "ok"}})

    settings = Settings(alpaca_host="127.0.0.1", alpaca_port=5555, imaging_port=7556, offline_cooldown_s=10.0)
    drv = AlpacaDriver(settings, transport=httpx.MockTransport(handler))
    try:
        st = await drv.get_state()
        assert st["ok"] is True and st["battery_pct"] == 83 and extract_battery(st) == 83
        assert st["parked"] is True and extract_parked(st) is True

        foc = await drv.get_focus()
        assert foc["ok"] is True and foc["focus_pos"] == 1620 and extract_focus(foc) == 1620

        assert (await drv.goto("M42", 5.58, -5.39))["ok"] is True
        goto_busy["busy"] = True
        assert (await drv.goto("M31", 0.71, 41.27))["ok"] is False
        goto_busy["busy"] = False
        assert (await drv.speed_move(90, 400, 0.3))["ok"] is True
        assert (await drv.set_view_mode("wide"))["ok"] is True
        assert (await drv.set_view_mode("scenery"))["ok"] is True
        assert (await drv.set_view_mode("solar"))["firmware_mode"] == "sun"
        assert (await drv.set_view_mode("lunar"))["firmware_mode"] == "moon"
        assert (await drv.adjust_focus(25))["ok"] is True
        assert (await drv.set_gain(100))["ok"] is True
        assert (await drv.set_exposure(10_000, 100))["ok"] is True
        assert (await drv.start_stack(100))["ok"] is True
        assert (await drv.set_heater(True))["ok"] is True

        fw_err = await drv.call_method("trigger_fw_error")
        assert fw_err["ok"] is False and "mount busy" in fw_err["error"]

        frame, why = await drv.get_frame()
        assert frame is not None and why is None and len(frame) == len(jpeg_bytes)
        assert cv2.imdecode(np.frombuffer(frame, dtype=np.uint8), cv2.IMREAD_COLOR) is not None

        fail_img_port["down"] = True
        bad_frame, _ = await drv.get_frame()
        assert bad_frame is None
        assert (await drv.get_state())["ok"] is True

        drv._mark_ctrl_down()
        assert (await drv.get_state())["code"] == ErrorCode.DEVICE_OFFLINE
        assert (await drv.stop())["ok"] is True
        assert (await drv.park())["ok"] is True

        with tempfile.TemporaryDirectory() as tmp:
            drv._ctrl_down_until = 0.0
            s2 = Settings(data_dir=Path(tmp) / "d", media_dir=Path(tmp) / "m")
            pf = await run_preflight(s2, StateStore(s2), drv)
            batt_chk = next(c for c in pf["checks"] if c["name"] == "battery")
            assert pf["ok"] is True and pf["ready"] is True and batt_chk["status"] == "green" and "83%" in batt_chk["detail"]

            ctx2 = build_context(s2, driver=drv)
            t2: dict[str, Any] = {}

            class _M:
                def tool(self, name: str | None = None):
                    def dec(fn):
                        t2[name or fn.__name__] = fn
                        return fn

                    return dec

            load_plugins(Path(__file__).resolve().parents[1] / "src" / "seestar_v2" / "plugins_builtin", _M(), ctx2)
            added = await t2["scheduler"](action="add", target_name="M42", ra=5.58, dec=-5.39, duration_s=300)
            assert added["ok"] is True and added["added"]["schedule_item_id"] == "item-uuid-1234"
            removed = await t2["scheduler"](action="remove", index=0)
            assert removed["ok"] is True
    finally:
        await drv.close()
    print(f"[PASS] 1. AlpacaDriver strict seestar_alp contract verified ({len(seen)} real RPCs, EXIF-safe MJPEG, scheduler schema, force_stop_goto, Value:False)")


async def test_safety_state_and_regressions() -> None:
    """Verify every P0-P3 safety, watchdog, state, cache, ActiveTrack, I/O, viewer, and plugin regression fix."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        settings = Settings(
            data_dir=root / "data",
            media_dir=root / "media",
            driver_mode="mock",
            disconnect_park_s=0.12,
        )
        mock = MockSeestarDriver(battery_pct=91)
        ctx = build_context(settings, driver=mock)

        assert ctx.state.load()["is_indoors"] is True
        assert parse_dec_deg("-05d23m28s") is not None and abs(parse_dec_deg("-05d23m28s") + 5.39111) < 0.001
        assert parse_ra_hours("05h99m00s") is None
        assert parse_ra_hours(math.nan) is None
        assert parse_ra_hours(True) is None
        assert parse_dec_deg(math.nan) is None
        assert parse_dec_deg(95.0) is None

        guard = SafetyGuard(settings, ctx.state)
        assert guard.require_confirm("goto", "yes") is not None
        assert guard.check_heater_allowed(True)["code"] == ErrorCode.DEW_LOCKED_INDOORS
        assert guard.check_gain(True) is not None
        assert guard.check_observer(math.nan, 0.0) is not None
        print("[PASS] 2. Safe indoor default, d/m/s Dec parsing, sexagesimal bounds & strict guards verified")

        await mock.goto("M42", 5.58, -5.39)
        ctx.watchdog.heartbeat()
        ctx.watchdog.start(poll_interval_s=0.08)
        await asyncio.sleep(0.25)
        assert mock.call_log.count("park") == 0, "Healthy responding scope must NOT be auto-parked!"

        orig_gs = mock.get_state
        async def _dead_gs() -> dict[str, Any]:
            return {"ok": False, "code": ErrorCode.DEVICE_OFFLINE, "error": "link down"}
        mock.get_state = _dead_gs  # type: ignore[method-assign]
        try:
            await asyncio.sleep(0.35)
        finally:
            mock.get_state = orig_gs  # type: ignore[method-assign]
            await ctx.watchdog.stop()
        assert mock.call_log.count("park") == 1
        print("[PASS] 3. Watchdog preserves healthy sessions & single-shot latches link loss (park count = 1)")

        st1 = ctx.state.load()
        st1["observer"]["lat"] = 999.0
        assert ctx.state.load()["observer"]["lat"] != 999.0

        c = TTLCache(settings.cache_dir)
        c.set("k", {"v": 1})
        got = c.get("k")
        got["v"] = 999
        assert c.get("k")["v"] == 1
        assert c._file_for("a/b") != c._file_for("a:b")

        b1 = create_bundle(settings.unsorted_dir, "snap", {"n": 1})
        b2 = create_bundle(settings.unsorted_dir, "snap", {"n": 2})
        assert b1 != b2

        eb = EventBus()
        eb.publish("x", {})
        assert eb.recent(0) == []
        print("[PASS] 4. StateStore/TTLCache isolation, unique bundles & EventBus(0) verified")

        tools: dict[str, Any] = {}

        class DummyMCP:
            def tool(self, name: str | None = None):
                def dec(fn):
                    tools[name or fn.__name__] = fn
                    return fn

                return dec

        dummy = DummyMCP()
        register_tools(dummy, ctx)
        load_plugins(Path(__file__).resolve().parents[1] / "src" / "seestar_v2" / "plugins_builtin", dummy, ctx)

        orig_avail = OptionalAIDetector.is_available
        OptionalAIDetector.is_available = lambda self: {"available": False, "backend": "fallback_cv", "tiers": {}, "reason": "offline_test"}  # type: ignore[method-assign]
        try:
            assert (await tools["move"](90, 100, duration_s=math.nan, confirm=True))["code"] == ErrorCode.INVALID_INPUT
            assert (await tools["mosaic"](action="plan", panels_x=-5))["code"] == ErrorCode.INVALID_INPUT
            assert (await tools["mosaic"](action="stitch", input_dir=str(root), target_width=-10))["code"] == ErrorCode.INVALID_INPUT
            assert (await tools["capture"](mode="burst", count=True, confirm=True))["code"] == ErrorCode.INVALID_INPUT
            assert (await tools["capture"](mode="burst", count=2, interval_s=math.nan, confirm=True))["code"] == ErrorCode.INVALID_INPUT
            assert (await tools["scheduler"](action="import", file_path=""))["code"] == ErrorCode.INVALID_INPUT
            assert (await tools["device_ops"](action="play_sound", value="-1"))["code"] == ErrorCode.INVALID_INPUT
            assert (await tools["aurora_watch"](action="check", kp_threshold=math.nan))["code"] == ErrorCode.INVALID_INPUT
            assert (await tools["satellites"](action="passes", norad_id=-999))["code"] == ErrorCode.INVALID_INPUT
            assert tools["events"](limit=0)["events"] == []

            await tools["dji_activetrack"](action="reset", subject_type="dog")
            gated = await tools["dji_activetrack"](action="step", detected=True, meas_cx=0.7, meas_cy=0.5, execute=True, confirm=False)
            assert gated["code"] == ErrorCode.NEEDS_CONFIRM
            assert (await tools["dji_activetrack"](action="status"))["frames_locked"] == 0
            lk = await tools["dji_activetrack"](action="lock_target", subject_type="dog", label="test_dog")
            assert lk["ok"] is True and lk["locked"] is True and lk["lock_source"] == "center_crop"
            ds = await tools["dji_activetrack"](action="detect_step", subject_type="dog", execute=False)
            assert ds["ok"] is True and ds["used_ai"] is False
        finally:
            OptionalAIDetector.is_available = orig_avail  # type: ignore[method-assign]

        hdr = await tools["capture"](mode="hdr_moon", count=3, interval_s=0.0, confirm=True)
        assert hdr["ok"] is True and len(hdr["exposures_ms"]) == 3
        pano = await tools["capture"](mode="panorama", count=3, interval_s=0.0, confirm=True)
        assert pano["ok"] is True and pano["slews_issued"] == 2

        await tools["dji_activetrack"](action="step", detected=True, meas_cx=0.55, meas_cy=0.45, execute=False)
        standalone_ctx = build_context(settings, driver=mock)
        snap = build_status_snapshot(standalone_ctx)
        assert snap["tracking_box"] is not None and len(snap["tracking_box"]) == 4
        assert len(snap["events"]) >= 1
        assert "innerHTML" not in VIEWER_HTML
        pulled = _fetch_latest_or_pull(standalone_ctx, threading.Lock(), [0.0])
        assert pulled is not None and pulled[:2] == b"\xff\xd8"

        gray = np.full((80, 100), 120, dtype=np.uint8)
        assert _apply_cinematic_bokeh(gray).shape == (80, 100, 3)
        assert _annotate_postcard(gray, "Test").shape[2] == 3
        img_dir = root / "case_imgs"
        img_dir.mkdir()
        arr = np.full((64, 64, 3), 128, dtype=np.uint8)
        assert write_image(img_dir / "nested" / "PHOTO.JPG", arr) is None
        assert write_image(img_dir / "UPPER.PNG", arr) is None
        assert write_image(img_dir / "bad.notanext", arr) is not None
        assert len(list_images(img_dir, recursive=True)) == 2
        assert tools["post_process"](action="bokeh", input_path=str(img_dir / "UPPER.PNG"), blur_strength=math.nan)["code"] == ErrorCode.INVALID_INPUT
        assert tools["process_astro"](action="lucky_stack", input_path=str(img_dir), keep_fraction=math.nan)["code"] == ErrorCode.INVALID_INPUT

        prof = root / "prof.json"
        custom_media = root / "custom_media"
        prof.write_text(json.dumps({"media_dir": str(custom_media), "default_location": "a", "locations": {"a": {"lat": 10.0, "lon": 10.0}}}), encoding="utf-8")
        s_prof = Settings(data_dir=root / "d_prof", media_dir=root / "m_prof", driver_mode="mock")
        apply_external_profile(prof, StateStore(s_prof), settings=s_prof)
        assert s_prof.media_dir == custom_media

        assert is_in_date_window((12, 30), (12, 28), (1, 12)) is True
        assert is_in_date_window((1, 3), (12, 28), (1, 12)) is True
        assert is_in_date_window((2, 1), (12, 28), (1, 12)) is False

        assert (await tools["device_ops"](action="filter_wheel", value="lp"))["ok"] is True
        assert (await tools["device_ops"](action="polar_align", confirm=True))["ok"] is True
        assert (await tools["device_ops"](action="play_sound", value="beep"))["ok"] is True
        assert "rpc:set_wheel_position" in mock.call_log
        assert "rpc:start_polar_align" in mock.call_log
        assert "action:play_sound" in mock.call_log
        print("[PASS] 5. Adversarial edge cases, HDR/pano capture, standalone viewer bridge, 2D gray, profile media_dir & RPCs verified")

        await ctx.watchdog.stop()
        for j in ctx.jobs.list_all():
            await ctx.jobs.cancel(j["job_id"])


async def run_all() -> None:
    await test_alpaca_wire_contract()
    await test_safety_state_and_regressions()


if __name__ == "__main__":
    asyncio.run(run_all())
