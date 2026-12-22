"""Phase 1 tests: config, core utilities, SafetyGuard, Alpaca fast-fail, and MockSeestarDriver."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from seestar_v2.config import Settings
from seestar_v2.core import (
    EventBus,
    JobManager,
    StateStore,
    TTLCache,
    create_bundle,
)
from seestar_v2.driver import AlpacaDriver, MockSeestarDriver
from seestar_v2.safety import ErrorCode, SafetyGuard, approx_sun_radec


async def run_all() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        settings = Settings(
            data_dir=root / "data",
            media_dir=root / "media",
        )
        store = StateStore(settings)
        guard = SafetyGuard(settings, store)

        # 1. Atomic state store
        store.update({"location_label": "test_site", "is_indoors": True})
        loaded = store.load()
        assert loaded["location_label"] == "test_site"
        assert loaded["is_indoors"] is True
        print("[PASS] 1. StateStore atomic update & load")

        # 2. TTLCache memory + disk + stale fallback
        cache = TTLCache(settings.cache_dir)
        cache.set("weather", {"clouds": 12}, ttl_s=60)
        assert cache.get("weather") == {"clouds": 12}
        cache2 = TTLCache(settings.cache_dir)
        assert cache2.get("weather") == {"clouds": 12}
        cache2.set("old", {"k": 1}, ttl_s=-1)
        assert cache2.get("old") is None
        assert cache2.get("old", allow_stale=True) == {"k": 1}
        print("[PASS] 2. TTLCache memory, disk persistence & stale fallback")

        # 3. EventBus pub/sub
        bus = EventBus()
        q = bus.subscribe("target_locked")
        bus.publish("target_locked", {"name": "M42"})
        evt = q.get_nowait()
        assert evt["type"] == "target_locked" and evt["payload"]["name"] == "M42"
        bus.unsubscribe(q, "target_locked")
        print("[PASS] 3. EventBus publish/subscribe")

        # 4. JobManager async execution & cancel
        jm = JobManager()
        j = jm.start("quick", lambda: asyncio.sleep(0.01, result={"done": True}))
        await asyncio.sleep(0.05)
        rec = jm.get(j["job_id"])
        assert rec is not None and rec["status"] == "done" and rec["result"] == {"done": True}
        print("[PASS] 4. JobManager start/complete")

        # 5. Non-destructive bundle creation
        bdir = create_bundle(settings.unsorted_dir, "Moon HDR", {"target": "Moon"})
        assert bdir.exists() and (bdir / "metadata.json").exists()
        print("[PASS] 5. Media bundle creator")

        # 6. SafetyGuard centralized checks & structured error codes
        assert guard.require_confirm("goto", False)["code"] == ErrorCode.NEEDS_CONFIRM
        assert guard.require_confirm("goto", True) is None
        sun_ra, sun_dec = approx_sun_radec()
        sb = guard.check_solar_keepout(sun_ra, sun_dec, solar_filter_confirmed=False)
        assert sb is not None and sb["code"] == ErrorCode.SOLAR_BLOCKED
        assert guard.check_solar_keepout(sun_ra, sun_dec, solar_filter_confirmed=True) is None
        assert guard.check_heater_allowed(True)["code"] == ErrorCode.DEW_LOCKED_INDOORS
        store.update({"is_indoors": False})
        assert guard.check_heater_allowed(True) is None
        assert guard.check_gain(401)["code"] == ErrorCode.INVALID_INPUT
        assert guard.check_gain(True)["code"] == ErrorCode.INVALID_INPUT
        assert guard.check_exposure(50, 100)["code"] == ErrorCode.INVALID_INPUT
        assert guard.check_focus_delta(5000)["code"] == ErrorCode.INVALID_INPUT
        assert guard.check_move_speed(0, 0)["code"] == ErrorCode.INVALID_INPUT
        print("[PASS] 7. SafetyGuard enforces confirm, solar cone, indoor dew lock & bounds")

        # 8. MockSeestarDriver end-to-end simulation
        mock = MockSeestarDriver(battery_pct=92)
        assert (await mock.goto("M42", 5.58, -5.39))["ok"] is True
        assert mock.parked is False
        assert (await mock.set_view_mode("wide"))["view_mode"] == "wide"
        assert (await mock.start_stack(120))["stacking"] is True
        raw, err_s = await mock.get_frame()
        assert err_s is None and raw is not None and raw[:2] == b"\xff\xd8"
        assert (await mock.park())["home_position"] is True
        assert mock.parked is True and mock.stacking is False
        print("[PASS] 8. MockSeestarDriver full goto/stack/frame/park cycle")

        # 9. AlpacaDriver offline fast-fail circuit breaker
        alp = AlpacaDriver(Settings(alpaca_port=59999, offline_cooldown_s=10.0, request_timeout_s=0.5))
        try:
            r1 = await alp.get_state()
            assert r1["ok"] is False and r1["code"] == ErrorCode.DEVICE_OFFLINE
            t0 = time.monotonic()
            r2 = await alp.get_state()
            dt_ms = (time.monotonic() - t0) * 1000.0
            assert r2["ok"] is False and r2["code"] == ErrorCode.DEVICE_OFFLINE and dt_ms < 50.0
            print(f"[PASS] 9. AlpacaDriver offline fast-fail ({dt_ms:.2f} ms)")
        finally:
            await alp.close()


if __name__ == "__main__":
    asyncio.run(run_all())
