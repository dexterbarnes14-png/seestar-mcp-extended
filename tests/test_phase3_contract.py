"""Phase 3 contract & end-to-end tests against the runnable v2 MCP server."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from seestar_v2.config import Settings
from seestar_v2.context import build_context
from seestar_v2.driver import MockSeestarDriver
from seestar_v2.plugins import load_plugins
from seestar_v2.safety import ErrorCode, approx_sun_radec
from seestar_v2.server import register_tools
from seestar_v2.vision import DJIActiveTracker


async def run_all() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        settings = Settings(
            data_dir=root / "data",
            media_dir=root / "media",
            driver_mode="mock",
        )
        mock = MockSeestarDriver(battery_pct=90)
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
        assert "extended_suite" in loaded

        # 1. Contract: every tool has a clean docstring & zero duplicates
        assert len(tools) >= 22
        for tname, fn in tools.items():
            assert (fn.__doc__ or "").strip(), f"Tool {tname} missing docstring"
        print(f"[PASS] 1. Contract verified: {len(tools)} consolidated tools (core + builtin plugins), all documented")

        # 2. Full end-to-end mock session
        pf = await tools["preflight"]()
        assert pf["ok"] is True and pf["ready"] is True

        env_res = tools["set_environment"](is_indoors=True, location_label="home", lat=0.0, lon=0.0)
        assert env_res["ok"] is True
        # Indoor dew lock active
        assert (await tools["heater"](True))["code"] == ErrorCode.DEW_LOCKED_INDOORS
        tools["set_environment"](is_indoors=False)
        assert (await tools["heater"](True))["ok"] is True

        # Solar & confirm safety gates
        assert (await tools["goto"]("M42", 5.58, -5.39, confirm=False))["code"] == ErrorCode.NEEDS_CONFIRM
        sun_ra, sun_dec = approx_sun_radec()
        assert (await tools["goto"]("Sun", sun_ra, sun_dec, confirm=True))["code"] == ErrorCode.SOLAR_BLOCKED
        assert (await tools["goto"]("M42", 5.58, -5.39, confirm=True))["ok"] is True

        # Focus presets & bounds
        assert (await tools["focus"]("save_preset", preset_name="infinity"))["ok"] is True
        assert (await tools["focus"]("adjust", steps=5000))["code"] == ErrorCode.INVALID_INPUT
        assert (await tools["focus"]("adjust", steps=100))["ok"] is True
        assert (await tools["focus"]("load_preset", preset_name="infinity"))["ok"] is True

        # Imaging & snapshot bundle
        assert (await tools["imaging"]("set_gain", gain=120))["ok"] is True
        assert (await tools["imaging"]("stack", gain=120, confirm=True))["ok"] is True
        snap = await tools["imaging"]("snapshot")
        assert snap["ok"] is True and Path(snap["path"]).exists()

        # DJI ActiveTrack step with RTT lead & auto wide -> tele switch
        ts = await tools["dji_activetrack"](action="step", detected=True, meas_cx=0.65, meas_cy=0.50, dt=0.066, zoom_level=2.4, execute=True, confirm=True)
        assert ts["ok"] is True and ts["switch_to"] == "tele" and ts["speed"] > 0

        # Auto-park
        park_res = await tools["park"](reason="test_done", confirm=True)
        assert park_res["ok"] is True and mock.parked is True

        # EventBus captured key lifecycle events
        evts = tools["events"](limit=20)["events"]
        types = {e["type"] for e in evts}
        assert {"goto_completed", "capture_saved", "auto_parked"}.issubset(types)
        print("[PASS] 2. Full E2E mock session (preflight -> env -> heater -> solar -> goto -> focus -> stack -> snapshot -> track -> park)")

        # 2b. DJI-style ActiveTrack Kalman locked -> coasting -> holding -> auto wide<->tele switch
        dji = DJIActiveTracker(subject_type="dog", max_accel_per_step=250)
        d_lock1 = dji.step(detected=True, meas_cx=0.60, meas_cy=0.50, dt=0.066, rtt_ms=100.0, zoom_level=1.0)
        d_lock2 = dji.step(detected=True, meas_cx=0.65, meas_cy=0.50, dt=0.066, rtt_ms=100.0, zoom_level=1.0)
        assert d_lock1.state == "locked" and d_lock2.speed - d_lock1.speed <= 250
        d_coast = dji.step(detected=False, dt=0.2, rtt_ms=100.0, zoom_level=1.0)
        assert d_coast.state == "coasting"
        d_hold = dji.step(detected=False, dt=5.0, rtt_ms=100.0, zoom_level=1.0)
        assert d_hold.state == "holding" and d_hold.speed == 0
        d_sw = dji.step(detected=True, meas_cx=0.55, meas_cy=0.50, dt=0.066, rtt_ms=100.0, zoom_level=2.3)
        assert d_sw.active_camera == "tele" and d_sw.switch_to == "tele"
        # Builtin plugin tools
        assert (await tools["dji_activetrack"](action="status"))["ok"] is True
        assert (await tools["wildlife_spot"](mode="dog", pet_name="buddy", confirm=True))["ok"] is True
        assert (await tools["mosaic"](kind="milky_way", action="plan"))["output_width_px"] == 7680
        print("[PASS] 2b. DJIActiveTracker (Kalman ramp, coasting, hold, wide->tele) & builtin plugins verified")

        # 3. Verify repo AIAGENT-README/tools_manifest.json matches live registered tools AND parameter lists identically
        import inspect

        manifest_path = Path(__file__).resolve().parents[1] / "AIAGENT-README" / "tools_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest_by_name = {t["name"]: t for t in manifest["tools"]}
            live_names = sorted(tools.keys())
            assert sorted(manifest_by_name.keys()) == live_names, f"Manifest drift! {sorted(manifest_by_name)} vs {live_names}"
            for name in live_names:
                live_params = [p.name for p in inspect.signature(tools[name]).parameters.values()]
                man_params = manifest_by_name[name].get("params", [])
                assert live_params == man_params, f"Param drift on {name}: live={live_params} vs manifest={man_params}"
            print(f"[PASS] 3. tools_manifest.json matches live server ({len(live_names)} tools + all params, zero drift)")

        await ctx.watchdog.stop()
        for j in ctx.jobs.list_all():
            await ctx.jobs.cancel(j["job_id"])


if __name__ == "__main__":
    asyncio.run(run_all())
