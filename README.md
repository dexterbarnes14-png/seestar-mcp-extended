# Seestar MCP v2

Clean-sheet, modular, offline-testable **Model Context Protocol (MCP) v2** architecture for **ZWO Seestar** smart telescopes (wraps [`smart-underworld/seestar_alp`](https://github.com/smart-underworld/seestar_alp) behind a swappable `ScopeDriver` adapter with a built-in `MockSeestarDriver`).

> **AI Agents:** Read [`AIAGENT-README/MASTER_HANDBOOK.md`](./AIAGENT-README/MASTER_HANDBOOK.md) for the complete operational manual, [`AIAGENT-README/README.md`](./AIAGENT-README/README.md) for the quick table, and [`AIAGENT-README/tools_manifest.json`](./AIAGENT-README/tools_manifest.json) for the machine-readable schema.

## Key Upgrades Over v1
- **Consolidated high-signal tool surface** (`action`/`mode` dispatch) — faster AI turns & fewer wrong picks.
- **Centralized `SafetyGuard`** — single source of truth for `confirm=true`, `15°` solar keep-out cone, indoor dew-heater lock, and input bounds.
- **Structured error codes** — `{ ok, code, error, retryable, hint }` for smarter AI recovery.
- **Dead-man's Watchdog + Auto-Park (`scope_park`)** — auto-stops and returns to closed home position on session finish, low battery (`≤15%`), rain spike, disconnect timeout, or crash/fault.
- **`ScopeDriver` adapter + `MockSeestarDriver`** — 100% offline testing with **`< 0.02 ms`** Alpaca offline warm fast-fail.
- **Shared `FrameRingBuffer` + RTT Lead-Prediction** — single stream, `pos + vel × RTT` prediction, and `2.0× / 1.8×` hysteresis wide ↔ tele handoff.
- **Parallel `SkyIntel`** — concurrent `asyncio.gather` weather/dew + NOAA aurora with disk TTL cache & stale offline fallback.
- **Optional `plugins/` loader** — drop in future extensions without touching core files.

## Quick Start
```bash
pip install -e ".[vision,dev]"
# Run offline against the built-in mock S30 Plus simulator:
SEESTAR_DRIVER=mock python -m seestar_v2
# Connect to the bundled seestar_alp instance (already included in seestar_alp/ — no separate clone needed):
#   1. Put your Seestar IP in seestar_alp/device/config.toml and start seestar_alp/root_app.py
#   2. Launch MCP v2:
SEESTAR_DRIVER=alpaca SEESTAR_BASE_URL=http://localhost:5555 python -m seestar_v2
```

## Run Tests & Benchmark
```bash
python tests/test_phase1.py
python tests/test_phase2.py
python tests/test_phase3_contract.py
python tests/test_phase4_full_suite.py
python tests/test_ai_activetrack.py
python tests/test_alpaca_contract.py
python tests/test_round3_regressions.py
python benchmark.py            # local + live external endpoint pings
python benchmark.py --offline  # local-only benchmark
python benchmark.py --json     # machine-readable JSON output
```
