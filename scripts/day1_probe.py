"""Day-1 physical S30 Plus hardware probe (RTT, wide_cam toggle speed, rtsp_roi_index support).

Usage (with seestar_alp root_app.py running on :5555):
    python scripts/day1_probe.py
    python scripts/day1_probe.py --mock   # dry-run against MockSeestarDriver
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seestar_v2.config import load_settings  # noqa: E402
from seestar_v2.driver import AlpacaDriver, MockSeestarDriver  # noqa: E402


async def run_probe(*, use_mock: bool = False) -> int:
    settings = load_settings()
    settings.driver_mode = "mock" if use_mock else "alpaca"
    driver = MockSeestarDriver(battery_pct=90) if use_mock else AlpacaDriver(settings)

    try:
        endpoint = "mock" if use_mock else f"{settings.base_url} (id={settings.telescope_id}, img={settings.imaging_url})"
        print(f"=== S30 Plus Day-1 Probe (driver={driver.name}, target={endpoint}) ===")

        # 1. Control link & telemetry RTT
        t0 = time.perf_counter()
        st = await driver.get_state()
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        if not st.get("ok"):
            print(f"[FAIL] get_state: {st.get('error')}")
            return 1
        print(
            f"[OK]   get_state: {rtt_ms:.1f} ms | battery={st.get('battery_pct')}% "
            f"| focus={st.get('focus_pos')} | parked={st.get('parked')}"
        )

        # 2. wide_cam toggle round-trip latency (wide -> scenery/tele -> wide)
        for label, mode in (("wide->tele", "scenery"), ("tele->wide", "wide")):
            t0 = time.perf_counter()
            res = await driver.set_view_mode(mode)
            ms = (time.perf_counter() - t0) * 1000.0
            status = "OK" if res.get("ok") else "FAIL"
            print(f"[{status}]   {label}: {ms:.1f} ms ({res.get('via') or res.get('error') or 'ok'})")

        # 3. Hardware RTSP ROI zoom support check (always resets to 0)
        t0 = time.perf_counter()
        z1 = await driver.call_method("set_setting", {"rtsp_roi_index": 1})
        z_ms = (time.perf_counter() - t0) * 1000.0
        z0 = await driver.call_method("set_setting", {"rtsp_roi_index": 0})
        if z1.get("ok") and z0.get("ok"):
            print(f"[OK]   rtsp_roi_index=1->0: {z_ms:.1f} ms (hardware ROI zoom supported)")
        else:
            print(f"[WARN] rtsp_roi_index unsupported or refused: {z1.get('error') or z0.get('error')}")

        # 4. Single live frame grab latency
        t0 = time.perf_counter()
        frame, why = await driver.get_frame()
        f_ms = (time.perf_counter() - t0) * 1000.0
        if frame:
            print(f"[OK]   get_frame: {f_ms:.1f} ms ({len(frame):,} bytes)")
        else:
            print(f"[WARN] get_frame: {f_ms:.1f} ms ({why})")

        rec_settle = max(0.35, round((rtt_ms * 3.0) / 1000.0, 2))
        print(f"\nRecommended SEESTAR_VIEW_SETTLE_S={rec_settle}")
        return 0
    finally:
        await driver.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Day-1 S30 Plus hardware probe.")
    parser.add_argument("--mock", action="store_true", help="Run dry-run against MockSeestarDriver.")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run_probe(use_mock=args.mock)))


if __name__ == "__main__":
    main()
