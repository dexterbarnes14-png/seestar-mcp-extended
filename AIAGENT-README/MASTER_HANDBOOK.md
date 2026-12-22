# Seestar MCP v2 — Master AI Agent Handbook

> **Purpose:** Complete operational manual for AI agents (and human operators) controlling **ZWO Seestar** smart telescopes through **Seestar MCP v2** (**consolidated high-signal tools**, **5 builtin plugins**, zero hardcoded personal data in core).
>
> **Companion files:**
> - [`AIAGENT-README/README.md`](./README.md) — auto-generated quick-reference table (zero drift)
> - [`AIAGENT-README/tools_manifest.json`](./tools_manifest.json) — machine-readable contract (exact tool names + parameter lists)
> - [`benchmark.py`](../benchmark.py) — single-command latency, tool ping, and live external feed benchmark

---

## 1. Architecture at a Glance

```text
AI Client (MCP)
      │
      ▼
seestar_v2/server.py  (core tools + MCP 1.x/2.x shim)
      ├── plugins_builtin/ (5 auto-loaded plugins, 17 tools)
      │     ├── extended_suite.py  (dji_activetrack, plane_intercept, wildlife_spot, mosaic, post_process)
      │     ├── sky_watches.py     (horizon, comets, satellites, aurora_watch)
      │     ├── imaging_pro.py     (mega_photo, capture, process_astro)
      │     ├── library_suite.py   (library)
      │     └── device_ops.py      (scheduler, device_ops)
      ├── safety/  (SafetyGuard, ephemeris, ScopeWatchdog single-shot latch, preflight, ErrorCode)
      ├── vision/  (FrameRingBuffer, DJIActiveTracker Kalman2D, 3-tier optional YOLO11/ByteTrack/Re-ID, Laplacian quality)
      ├── sky/     (parallel SkyIntel: lat/lon-keyed Open-Meteo weather/dew + NOAA SWPC aurora + locked TTL cache)
      ├── core/    (StateStore deepcopy cache, TTLCache, EventBus, JobManager, media bundles, optional profile)
      ├── driver/  (ScopeDriver -> AlpacaDriver real seestar_alp wire protocol | MockSeestarDriver)
      └── viewer.py (strictly READ-ONLY :8765 SSE live stream, cross-process viewer_state.json bridge & /api/frame)
```

### Dual-Lens Optics (Seestar S30 / S30 Plus Reference)
| Lens | Approx FOV | Best Use | Switching |
|---|---|---|---|
| **Wide** (`view_mode("wide")`) | `~43.5°` | Wide acquisition, Milky Way, aurora, initial bird/plane/pet lock | Default acquisition mode (`set_setting.wide_cam`) |
| **Telephoto** (`view_mode("scenery"\|"star"\|"sun"\|"moon")`) | `~3.0°` | Close-ups, deep-sky stacking, lunar/solar/planetary, zoomed tracking | ~14× optical jump (`solar`→`sun`, `lunar`→`moon`) |

**Auto Wide ↔ Tele Handoff (Hysteresis):**
- Switches **`wide → tele`** past `2.0×` zoom (`switch_threshold`).
- Switches **`tele → wide`** at `≤ 1.8×` (`0.2×` hysteresis prevents oscillation).
- Clears Ultralytics ByteTrack IDs on physical lens switches while keeping the adaptive `TargetReID` signature alive.

---

## 2. Non-Negotiable Safety Invariants

1. **Explicit Confirmation (`confirm=True`):** Physical motion, imaging stacks, tracking execution, polar alignment, reboot/shutdown, scheduler execution, and autonomous watches strictly require boolean `confirm=True` (evaluated *before* mutating any state).
2. **15° Solar Keep-Out Cone:** `SafetyGuard` blocks slews within `15°` of the live Sun (`SOLAR_BLOCKED`) unless `solar_filter_confirmed=True` after confirming a physical certified solar filter is fitted.
3. **Safe Indoor Dew-Heater Lock (Default):** Fresh state defaults to `is_indoors=True`, locking `heater(True)` OFF (`DEW_LOCKED_INDOORS`) until `set_environment(is_indoors=False)` is explicitly called outdoors.
4. **Dead-Man's Watchdog & Single-Shot Auto-Park (`scope_park`):** Auto-arms on motion/stacking commands; safely stops (`force_stop_goto` + stage `Stack`) and parks once on `low_battery` (`≤ 15%`), `rain_spike`, `disconnect_timeout` (`90 s`), `session_complete`, or `fault_crash` without repeating park storms. Emergency `stop()` and `park()` bypass offline cooldowns.
5. **Non-Destructive Media Handling:** `post_process("reject_bad")` moves rejected frames into `rejected/` (never deletes); `mosaic`/`mega_photo` keep `single_panels/`; `library("sort")` and `reject_bad` default to `dry_run=True`.
6. **Strictly Read-Only Viewer (`:8765`):** Exposes **only** GET/SSE routes (`/`, `/api/status`, `/api/frame`, `/api/stream`) with zero POST/PUT/DELETE endpoints and XSS-safe DOM rendering.
7. **Strict Finite Bounds:** All numeric parameters reject `bool`, `NaN`, `Inf`, and out-of-range values with `INVALID_INPUT` (gain `0..400`, stack `100..60000 ms`, cont `1..60000 ms`, focus delta `-2000..2000`, move angle `0..359°`, speed `1..1440`, duration `0.05..10.0 s`, RA `[0, 24] h`, Dec `[-90, 90]°` decimal or `d/m/s`).

---

## 3. Structured Error Codes & Recovery Playbook

| Code | Meaning | Agent Recovery |
|---|---|---|
| `NEEDS_CONFIRM` | Physical/autonomous tool called without `confirm=True` | Ask user for explicit approval, then retry with `confirm=True`. |
| `SOLAR_BLOCKED` | Target is inside `15°` Sun keep-out cone | **STOP.** Never override without confirmed physical solar filter (`solar_filter_confirmed=True`). |
| `DEW_LOCKED_INDOORS` | `heater(True)` blocked while `is_indoors=True` | Confirm scope is outdoors, then call `set_environment(is_indoors=False)`. |
| `INVALID_INPUT` | Out-of-bounds/NaN/bool argument, unknown `action`/`mode`, bad JSON/path | Fix argument and retry once. |
| `DEVICE_OFFLINE` | `seestar_alp` unreachable (split control/imaging cooldowns, default `15 s`) | Check `seestar_alp` (`:5555` / `:7556`) or use `SEESTAR_DRIVER=mock`. |
| `TIMEOUT` | Request exceeded `request_timeout_s` (default `12.0 s`) | Retry read-only calls; verify Wi-Fi link before retrying slews. |
| `DEVICE_ERROR` | Firmware error code, `Value: false` busy reply, or disk write failure | Inspect `error` text; stop active goto/stack or check disk permissions. |
| `DEPENDENCY_MISSING` | Optional package (`opencv-python`, `ultralytics`, `sgp4`) not installed | Install optional extra (`pip install -e ".[vision,ai,satellites]"`). |
| `NOT_FOUND` | Missing preset, job ID, schedule index, or file path | Inspect via `focus("list_presets")`, `jobs("list")`, or `library("review")`. |

---

## 4. Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `SEESTAR_DRIVER` | `alpaca` | `alpaca` (live `seestar_alp`) or `mock` (offline S30 Plus sim) |
| `SSALP_HOST` / `SSALP_PORT` / `SSALP_IMAGING_PORT` | `localhost` / `5555` / `7556` | `seestar_alp` host & control/imaging ports |
| `SEESTAR_BASE_URL` / `SEESTAR_IMAGING_URL` | *(empty)* | Full URL overrides for control / imaging endpoints |
| `SEESTAR_DEVICE_ID` | `1` | Alpaca telescope device ID |
| `SEESTAR_V2_DATA_DIR` / `SEESTAR_V2_MEDIA_DIR` | `~/.seestar_mcp_v2` / `~/SeestarMedia` | State/cache/horizon directory & media root |
| `SEESTAR_LAT` / `SEESTAR_LON` / `SEESTAR_ELEV_M` / `SEESTAR_TZ` | `0.0` / `0.0` / `0.0` / `UTC` | Observer site coordinates & timezone |
| `SEESTAR_LOCATION_LABEL` | `default` | Active observing site label |
| `SEESTAR_FRAME_SOURCE` | `auto` | `auto` (multipart MJPEG `/vid` then `snapshot.jpg`) \| `vid` \| `snapshot` |
| `SEESTAR_FRAME_TIMEOUT_S` | `2.5` | Live frame fetch timeout (s) |
| `SEESTAR_VIEW_SETTLE_S` | `2.0` | Post wide ↔ tele switch settle delay (s; `0` in mock) |
| `SEESTAR_ANGLE_OFFSET_DEG` | `0.0` | Calibration offset for `scope_speed_move` angle convention |
| `SEESTAR_HEATER_PCT` | `90` | Dew heater power (`1..100%`) |
| `SEESTAR_REQUEST_TIMEOUT_S` | `12.0` | Alpaca HTTP request timeout (s) |
| `SEESTAR_SOLAR_KEEPOUT_DEG` / `SEESTAR_MIN_ALT_DEG` / `SEESTAR_ZENITH_LIMIT_DEG` | `15.0` / `20.0` / `80.0` | Observing safety & altitude limits |
| `SEESTAR_LOW_BATTERY_PCT` / `SEESTAR_DISCONNECT_PARK_S` | `15` / `90.0` | Watchdog auto-park thresholds |

---

## 5. Key Tool Highlights (See `AIAGENT-README/README.md` for Full Table)

- **ActiveTrack (`dji_activetrack`):** Actions `'step' | 'reset' | 'status' | 'ai_status' | 'lock_target' | 'detect_step'`. Supports `mode='auto' | 'fast' | 'verifier' | 'confirm' | 'accurate'` and `stationary=bool` across the optional 3-tier YOLO11 cascade (`yolo11n@320` → `yolo11s@416` → `yolo11m@640`, thread-safe LRU cap of 3 resident models) + adaptive multi-view `TargetReID`.
- **Jobs (`jobs`):** Actions `'list' | 'get' | 'cancel'` for managing background watch tasks (`aurora_watch`, `comets`, `satellites`).
- **Sky & Ephemeris:** `plan_night` (parallel Open-Meteo + NOAA Kp), `comets` (`Soft03Cmt.txt` + solar-safe `track`), `satellites` (live CelesTrak TLE + `sgp4` pass prediction + solar-safe `track`), `aurora_watch` (cancellable NOAA Kp loop + wide auto-capture), `horizon` (offloaded parallel Canny skyline mapper).
- **Capture & Astro Processing:** `capture` (`burst`, exposure-bracketed `hdr_moon`, `timelapse`, slewed `panorama`, `context_box`), `mosaic` (`milky_way`, `milky_way_arch`, `dso`) & `mega_photo` (`hyper_360`, `sky_mega`, `hybrid_crisp`, `custom` with sky stacking & optional `drizzle_2x`), `process_astro` (`lucky_stack`, fast bilateral `pro_deep_sky`, `star_trails`, `star_trails_video`, `nightscape_dual`, `bortle_buster`, `drizzle_2x`), `post_process` (`reject_bad`, 2D-safe `annotate`), `library` (`review`, `sort`, `gallery_html`, `before_after`, `daily_showcase`).
- **Scheduler & Device Ops:** `scheduler` persists `schedule.json` and forwards full `seestar_alp` `start_mosaic` schemas + `schedule_item_id` UUIDs + `dawn_guard`; `device_ops` dispatches real RPCs (`set_wheel_position`, `start_polar_align`, `start_solve`, `play_sound`, `pi_reboot`, `pi_shutdown`, `calibrate_dual`, `rtsp_zoom`).

---

## 6. Read-Only Live Viewer (`:8765`) & Benchmark

```bash
# Start read-only live viewer (bridges live events & tracking box via viewer_state.json + live /vid frames):
python -c "from seestar_v2.viewer import serve_viewer; serve_viewer()"
# Routes (GET only): / , /api/status , /api/frame , /api/stream

# Single-command benchmark:
python benchmark.py            # local + live external endpoint pings
python benchmark.py --offline  # local-only benchmark
python benchmark.py --json     # machine-readable JSON output
```
