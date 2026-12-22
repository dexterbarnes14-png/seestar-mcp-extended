"""Single-command benchmark for Seestar MCP v2: local timings, tool pings, and external feed pings.

Usage:
    python benchmark.py            # full benchmark (local + live external endpoint pings)
    python benchmark.py --offline  # local-only benchmark (skips external HTTP pings)
    python benchmark.py --json     # emit machine-readable JSON output
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seestar_v2.config import Settings
from seestar_v2.context import build_context
from seestar_v2.core import StateStore
from seestar_v2.driver import AlpacaDriver, MockSeestarDriver
from seestar_v2.plugins import load_plugins
from seestar_v2.safety import SafetyGuard, approx_sun_radec
from seestar_v2.server import register_tools
from seestar_v2.vision import DJIActiveTracker, score_frame

EXTERNAL_FEEDS: list[tuple[str, str]] = [
    ("NOAA SWPC Aurora", "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json"),
    ("MPC Comets", "https://www.minorplanetcenter.net/iau/Ephemerides/Comets/Soft03Cmt.txt"),
    ("Open-Meteo", "https://api.open-meteo.com/v1/forecast?latitude=0&longitude=0&current=cloud_cover"),
    ("adsb.lol Aircraft", "https://api.adsb.lol/v2/lat/0.0/lon/0.0/dist/10"),
]


class _BenchMCP:
    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def tool(self, name: str | None = None):
        def dec(fn: Any) -> Any:
            self.tools[name or fn.__name__] = fn
            return fn

        return dec


def _schema_stats(tools: dict[str, Any]) -> dict[str, int]:
    manifest = []
    for name, fn in sorted(tools.items()):
        sig = inspect.signature(fn)
        manifest.append(
            {
                "name": name,
                "doc": (fn.__doc__ or "").strip(),
                "params": [p.name for p in sig.parameters.values()],
            }
        )
    raw = json.dumps(manifest, separators=(",", ":"))
    return {
        "tool_count": len(tools),
        "schema_bytes": len(raw.encode("utf-8")),
        "approx_tokens": round(len(raw) / 4),
    }


async def _ping_external(name: str, url: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=4.0, follow_redirects=True) as client:
            r = await client.get(url)
        ms = (time.perf_counter() - t0) * 1000.0
        return {"name": name, "status": r.status_code, "ok": r.status_code < 400, "ms": round(ms, 1)}
    except Exception as exc:
        ms = (time.perf_counter() - t0) * 1000.0
        return {"name": name, "status": 0, "ok": False, "ms": round(ms, 1), "error": type(exc).__name__}


async def _call_tool(fn: Any, kwargs: dict[str, Any]) -> tuple[bool, float, str]:
    t0 = time.perf_counter()
    try:
        res = fn(**kwargs)
        if inspect.isawaitable(res):
            res = await res
        ms = (time.perf_counter() - t0) * 1000.0
        if isinstance(res, dict):
            ok_flag = bool(res.get("ok", True))
            detail = "" if ok_flag else str(res.get("code") or res.get("error") or "ERR")
            return ok_flag, ms, detail
        return True, ms, ""
    except Exception as exc:
        ms = (time.perf_counter() - t0) * 1000.0
        return False, ms, type(exc).__name__


async def run_benchmark(*, offline: bool = False) -> dict[str, Any]:
    results: dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        settings = Settings(data_dir=root / "data", media_dir=root / "media", driver_mode="mock")
        mock = MockSeestarDriver(battery_pct=92)
        ctx = build_context(settings, driver=mock)

        # 1. Tool registration + schema size
        t0 = time.perf_counter()
        mcp = _BenchMCP()
        register_tools(mcp, ctx)
        builtin_dir = SRC / "seestar_v2" / "plugins_builtin"
        plugins = load_plugins(builtin_dir, mcp, ctx)
        reg_ms = (time.perf_counter() - t0) * 1000.0
        schema = _schema_stats(mcp.tools)
        results["registration"] = {
            "ms": round(reg_ms, 2),
            "plugins": sorted(plugins),
            **schema,
        }

        # 2. Core micro-benchmarks
        store = StateStore(settings)
        store.update({"location_label": "bench"})
        t0 = time.perf_counter()
        for _ in range(500):
            store.load()
        state_us = ((time.perf_counter() - t0) * 1_000_000.0) / 500.0

        guard = SafetyGuard(settings, store)
        sun_ra, sun_dec = approx_sun_radec()
        t0 = time.perf_counter()
        for _ in range(1000):
            guard.check_solar_keepout(sun_ra, sun_dec, solar_filter_confirmed=False)
        solar_us = ((time.perf_counter() - t0) * 1_000_000.0) / 1000.0

        # Offline Alpaca cold & warm fast-fail
        dead_settings = Settings(alpaca_host="127.0.0.1", alpaca_port=59999, request_timeout_s=0.4)
        dead_driver = AlpacaDriver(dead_settings)
        t0 = time.perf_counter()
        await dead_driver.get_state()
        cold_fail_ms = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        await dead_driver.get_state()
        warm_fail_ms = (time.perf_counter() - t0) * 1000.0
        await dead_driver.close()

        # DJIActiveTracker step speed
        dji = DJIActiveTracker(subject_type="bird")
        t0 = time.perf_counter()
        for i in range(500):
            dji.step(detected=True, meas_cx=0.5 + (i % 10) * 0.005, meas_cy=0.5, dt=0.066, rtt_ms=50.0)
        dji_us = ((time.perf_counter() - t0) * 1_000_000.0) / 500.0

        # Frame quality scoring (40 x 640x360 BGR)
        rng = np.random.default_rng(42)
        frames = [rng.integers(0, 255, size=(360, 640, 3), dtype=np.uint8) for _ in range(40)]
        t0 = time.perf_counter()
        for fr in frames:
            score_frame(fr)
        quality_ms = (time.perf_counter() - t0) * 1000.0

        results["core"] = {
            "state_load_us": round(state_us, 2),
            "solar_guard_us": round(solar_us, 2),
            "alpaca_cold_fail_ms": round(cold_fail_ms, 2),
            "alpaca_warm_fail_ms": round(warm_fail_ms, 4),
            "dji_step_us": round(dji_us, 2),
            "dji_steps_per_sec": round(1_000_000.0 / max(dji_us, 0.01)),
            "quality_40_frames_ms": round(quality_ms, 1),
        }

        # 3. Safe local mock ping across all registered tools
        sample_img = root / "sample_frame.png"
        try:
            import cv2

            cv2.imwrite(str(sample_img), frames[0])
        except Exception:
            pass
        sample_str = str(sample_img) if sample_img.exists() else ""

        # In --offline mode seed local caches so ZERO outbound HTTP sockets are opened during local tool pings
        if offline:
            ctx.cache.set("open_meteo_weather_0.000_0.000", {"temp_c": 10.0, "dew_point_c": 6.0, "dew_spread_c": 4.0, "cloud_cover_pct": 15, "rain_prob_pct": 5, "dew_risk": "low"}, ttl_s=3600.0)
            ctx.cache.set("noaa_aurora_kp", {"kp": 3.0, "aurora_watch": False}, ttl_s=3600.0)
            ctx.cache.set("mpc_comets", [{"name": "C/2023 A3", "raw": "synthetic offline entry"}], ttl_s=3600.0)
            ctx.cache.set("tle_25544", ["ISS (ZARYA)", "1 25544U 98067A   25001.50000000  .00016717  00000-0  29812-3 0  9997", "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"], ttl_s=3600.0)
            ctx.cache.set("rochester_transients", [{"id": "SN 2025A"}], ttl_s=3600.0)

        safe_calls: dict[str, dict[str, Any]] = {
            "aurora_watch": {"action": "check"},
            "capture": {"mode": "burst", "count": 1, "confirm": True},
            "comets": {"action": "list"},
            "device_ops": {"action": "plate_solve", "confirm": True},
            "dji_activetrack": {"action": "status"},
            "events": {"limit": 5},
            "focus": {"action": "get"},
            "goto": {"target_name": "M42", "ra": 5.58, "dec": -5.39, "confirm": True},
            "heater": {"enabled": False},
            "horizon": {"action": "get"},
            "imaging": {"action": "snapshot"},
            "jobs": {"action": "list"},
            "library": {"action": "review"},
            "mega_photo": {"action": "plan"},
            "mosaic": {"kind": "milky_way", "action": "plan"},
            "move": {"angle_deg": 90, "speed": 100, "duration_s": 0.1, "confirm": True},
            "park": {"reason": "bench", "confirm": True},
            "plan_night": {},
            "plane_intercept": {"mode": "acquire", "max_frames": 1, "confirm": True} if offline else {"mode": "scan"},
            "post_process": {"action": "annotate", "input_path": sample_str, "output_path": str(root / "annotated.png")},
            "preflight": {},
            "process_astro": {"action": "lucky_stack", "input_path": str(root), "output_path": str(root / "lucky.png")},
            "satellites": {"action": "passes"},
            "scheduler": {"action": "get"},
            "scope_status": {},
            "set_environment": {"is_indoors": True},
            "stop": {},
            "view_mode": {"mode": "wide"},
            "wildlife_spot": {"mode": "bird", "confirm": True},
        }
        tool_pings: list[dict[str, Any]] = []
        for name in sorted(mcp.tools):
            kwargs = safe_calls.get(name, {})
            ok_flag, ms, detail = await _call_tool(mcp.tools[name], kwargs)
            item: dict[str, Any] = {"tool": name, "ok": ok_flag, "ms": round(ms, 3)}
            if detail:
                item["detail"] = detail
            tool_pings.append(item)

        await ctx.watchdog.stop()
        for j in ctx.jobs.list_all():
            await ctx.jobs.cancel(j["job_id"])

        latencies = [p["ms"] for p in tool_pings]
        results["tool_pings"] = {
            "count": len(tool_pings),
            "avg_ms": round(sum(latencies) / max(1, len(latencies)), 3),
            "min_ms": round(min(latencies), 3) if latencies else 0.0,
            "max_ms": round(max(latencies), 3) if latencies else 0.0,
            "items": tool_pings,
        }

    # 4. External feed pings (parallel)
    if offline:
        results["external_feeds"] = []
    else:
        results["external_feeds"] = list(
            await asyncio.gather(*(_ping_external(name, url) for name, url in EXTERNAL_FEEDS))
        )

    return results


def _print_report(data: dict[str, Any]) -> None:
    reg = data["registration"]
    core = data["core"]
    tp = data["tool_pings"]

    print("=== SEESTAR MCP v2 BENCHMARK ===")
    print(
        f"Registration : {reg['ms']:.2f} ms | {reg['tool_count']} tools | "
        f"{len(reg['plugins'])} plugins | ~{reg['approx_tokens']} schema tok ({reg['schema_bytes']} B)"
    )
    print(f"State load   : {core['state_load_us']:.2f} us/op (500x)")
    print(f"Solar guard  : {core['solar_guard_us']:.2f} us/op (1000x)")
    print(f"Alpaca fail  : cold {core['alpaca_cold_fail_ms']:.2f} ms | warm {core['alpaca_warm_fail_ms']:.4f} ms")
    print(f"DJI Kalman   : {core['dji_step_us']:.2f} us/step (~{core['dji_steps_per_sec']:,} steps/s)")
    print(f"Frame score  : {core['quality_40_frames_ms']:.1f} ms (40 x 640x360 BGR)")

    print(f"\n--- Local Tool Pings ({tp['count']} tools | avg {tp['avg_ms']:.3f} ms | max {tp['max_ms']:.3f} ms) ---")
    for item in tp["items"]:
        mark = "OK " if item["ok"] else "---"
        extra = f"  ({item['detail']})" if item.get("detail") else ""
        print(f"  [{mark}] {item['tool']:<22} {item['ms']:>8.3f} ms{extra}")

    feeds = data["external_feeds"]
    if feeds:
        print("\n--- External Endpoint Pings ---")
        for f in feeds:
            st = f"HTTP {f['status']}" if f["status"] else f.get("error", "ERR")
            print(f"  [{'OK ' if f['ok'] else 'ERR'}] {f['name']:<22} {f['ms']:>7.1f} ms  ({st})")
    else:
        print("\n--- External Endpoint Pings: skipped (--offline) ---")


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-command benchmark for Seestar MCP v2.")
    parser.add_argument("--offline", action="store_true", help="Skip live external HTTP endpoint pings.")
    parser.add_argument("--json", action="store_true", help="Print results as JSON.")
    args = parser.parse_args()

    data = asyncio.run(run_benchmark(offline=args.offline))
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        _print_report(data)


if __name__ == "__main__":
    main()
