"""Phase 2 tests: Watchdog/Auto-Park, preflight(), FrameRingBuffer, RTT lead tracker, quality, and SkyIntel."""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from seestar_v2.config import Settings
from seestar_v2.core import EventBus, StateStore, TTLCache
from seestar_v2.driver import MockSeestarDriver
from seestar_v2.safety.preflight import run_preflight
from seestar_v2.safety.watchdog import ScopeWatchdog
from seestar_v2.sky import SkyIntel
from seestar_v2.vision import (
    FrameRingBuffer,
    batch_score_frames,
    choose_lens_handoff,
    compute_lead_pan_command,
    score_frame,
)


async def run_all() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        settings = Settings(
            data_dir=root / "data",
            media_dir=root / "media",
            low_battery_park_pct=15,
            disconnect_park_s=0.1,
        )
        store = StateStore(settings)
        bus = EventBus()
        cache = TTLCache(settings.cache_dir)
        mock = MockSeestarDriver(battery_pct=85)

        # 1. Watchdog auto-park on low battery + event
        events_q = bus.subscribe("auto_parked")
        wd = ScopeWatchdog(settings, mock, bus)
        await mock.goto("M42", 5.58, -5.39)
        mock.battery_pct = 12
        res_batt = await wd.check_once()
        assert res_batt is not None and res_batt["reason"] == "low_battery"
        assert mock.parked is True
        evt = events_q.get_nowait()
        assert evt["payload"]["reason"] == "low_battery"
        print("[PASS] 1. Watchdog auto-parks on low battery (12%) + emits event")

        # 2. Watchdog auto-park on rain spike
        await mock.goto("M31", 0.71, 41.27)
        wd.set_rain_alert(True)
        res_rain = await wd.check_once()
        assert res_rain is not None and res_rain["reason"] == "rain_spike"
        assert mock.parked is True
        wd.set_rain_alert(False)
        print("[PASS] 2. Watchdog auto-parks on rain spike")

        # 3. Watchdog run_guarded auto-parks on session completion AND on crash
        mock.battery_pct = 80
        wd.heartbeat()
        out = await wd.run_guarded(lambda: asyncio.sleep(0.01, result="ok_done"))
        assert out == "ok_done" and wd.last_park_reason == "session_complete" and mock.parked is True
        try:
            async def _boom() -> None:
                await mock.goto("M45", 3.79, 24.12)
                raise RuntimeError("simulated crash")
            await wd.run_guarded(_boom)
        except RuntimeError:
            pass
        assert wd.last_park_reason == "fault_crash" and mock.parked is True
        print("[PASS] 3. Watchdog auto-parks on session_complete & fault_crash")

        # 4. Watchdog stays alive when link is healthy, and auto-parks ONLY on sustained link loss
        await mock.goto("M42", 5.58, -5.39)
        wd.heartbeat()
        await asyncio.sleep(0.15)
        assert await wd.check_once() is None and mock.parked is False

        orig_get_state = mock.get_state
        async def _offline_state() -> dict[str, object]:
            return {"ok": False, "code": "DEVICE_OFFLINE", "error": "simulated link loss"}
        mock.get_state = _offline_state  # type: ignore[method-assign]
        try:
            await asyncio.sleep(0.15)
            res_disc = await wd.check_once()
        finally:
            mock.get_state = orig_get_state  # type: ignore[method-assign]
        assert res_disc is not None and res_disc["reason"] == "disconnect_timeout"
        print("[PASS] 4. Watchdog keeps healthy sessions alive and auto-parks on sustained link loss")

        # 5. preflight() go/no-go check
        pf = await run_preflight(settings, store, mock)
        assert pf["ok"] is True and pf["overall"] in ("green", "yellow") and pf["ready"] is True
        mock.battery_pct = 10
        pf_low = await run_preflight(settings, store, mock)
        assert pf_low["overall"] == "red" and pf_low["ready"] is False
        print("[PASS] 5. preflight() reports ready/red accurately")

        # 6. Shared FrameRingBuffer (single pull serves consumers)
        ring = FrameRingBuffer(mock, maxlen=4)
        pkt = await ring.pull_once()
        assert pkt is not None and pkt.seq == 1 and pkt.jpeg[:2] == b"\xff\xd8"
        assert ring.latest() is pkt
        print("[PASS] 6. FrameRingBuffer shares single stream cleanly")

        # 7. RTT lead-prediction & auto wide <-> tele hysteresis
        spd0, _ = compute_lead_pan_command(0.50, 0.50, 0.0, 0.0, rtt_ms=150.0, subject_type="dog")
        assert spd0 == 0
        spd_lead, ang_lead = compute_lead_pan_command(0.52, 0.50, 0.4, 0.0, rtt_ms=200.0, subject_type="dog")
        assert spd_lead > 0 and ang_lead == 0
        d1 = choose_lens_handoff("wide", 2.2)
        assert d1.active_camera == "tele" and d1.switch_to == "tele"
        d2 = choose_lens_handoff("tele", 1.9)  # inside hysteresis band -> stay tele
        assert d2.active_camera == "tele" and d2.switch_to is None
        d3 = choose_lens_handoff("tele", 1.8)  # drops below 1.8 -> switch back wide
        assert d3.active_camera == "wide" and d3.switch_to == "wide"
        print("[PASS] 7. RTT lead-prediction & 2.0x/1.8x hysteresis handoff")

        # 8. Vectorized & parallel frame quality scoring
        dark = np.zeros((100, 100), dtype=np.uint8)
        bright = np.full((100, 100), 230, dtype=np.uint8)
        sharp = np.zeros((100, 100), dtype=np.uint8)
        sharp[::2, ::2] = 180
        assert score_frame(dark)["reason"] == "too_dark"
        assert score_frame(bright)["reason"] == "bright_cloud_washout"
        assert score_frame(sharp)["keep"] is True
        batch = batch_score_frames([dark, bright, sharp], max_workers=2)
        assert [b["keep"] for b in batch] == [False, False, True]
        print("[PASS] 8. Vectorized + multi-core frame quality scoring")

        # 9. Parallel SkyIntel (seeded lat/lon cache -> instant parallel plan)
        store.update({"is_indoors": False})
        cache.set("open_meteo_weather_0.000_0.000", {"temp_c": 8.0, "dew_point_c": 5.0, "dew_spread_c": 3.0, "cloud_cover_pct": 10, "rain_prob_pct": 5, "dew_risk": "low"})
        cache.set("noaa_aurora_kp", {"kp": 3.0, "aurora_watch": False})
        sky = SkyIntel(settings, store, cache)
        plan = await sky.plan_tonight_parallel()
        assert plan["ok"] is True and plan["safe_to_observe"] is True
        assert plan["weather"]["source"] == "cache" and plan["aurora"]["source"] == "cache"
        print("[PASS] 9. Parallel SkyIntel returns cached safety-aware night summary")


if __name__ == "__main__":
    asyncio.run(run_all())
