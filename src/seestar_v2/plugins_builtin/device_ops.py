"""Built-in v2 plugin (Batch 4b): persisted Alpaca scheduler (full seestar_alp schema), real hardware RPC ops, dual-camera cal."""

from __future__ import annotations

import json
import math
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from seestar_v2.context import AppContext
from seestar_v2.safety import ErrorCode, err, ok
from seestar_v2.safety.ephemeris import approx_sun_radec, parse_dec_deg, parse_ra_hours, radec_to_altaz

_FILTER_WHEEL_MAP = {
    "dark": 0,
    "0": 0,
    "ir": 1,
    "uvir": 1,
    "uv_ir": 1,
    "1": 1,
    "lp": 2,
    "dualband": 2,
    "dual_band": 2,
    "2": 2,
}

_SOUND_NAME_MAP = {
    "beep": 80,
    "chime": 81,
    "alarm": 82,
}


def _load_schedule(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) and all(isinstance(x, dict) for x in data) else []
    except (OSError, json.JSONDecodeError):
        return []


def _save_schedule(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(items, indent=2), encoding="utf-8")
    tmp.replace(path)


def _extract_remote_item_id(remote: dict[str, Any]) -> str:
    """Pull the newest ``schedule_item_id`` returned by seestar_alp's ``add_schedule_item``, or generate one."""
    val = remote.get("value")
    if isinstance(val, dict):
        items = val.get("list")
        if isinstance(items, list) and items:
            last = items[-1]
            if isinstance(last, dict) and last.get("schedule_item_id"):
                return str(last["schedule_item_id"])
    return str(uuid.uuid4())


def register_plugin(mcp: Any, ctx: AppContext) -> None:
    """Register Batch 4b scheduler & device operations tools."""
    sched_path = ctx.settings.data_dir / "schedule.json"
    schedule_items: list[dict[str, Any]] = _load_schedule(sched_path)

    @mcp.tool()
    async def scheduler(
        action: str = "get",
        target_name: str = "",
        ra: str | float = 0.0,
        dec: str | float = 0.0,
        duration_s: int = 300,
        index: int = 0,
        file_path: str = "",
        confirm: bool = False,
    ) -> dict[str, Any]:
        """Unified persisted scheduler (full seestar_alp schema): action='get' | 'create' | 'add' | 'remove' | 'start' | 'pause' | 'export' | 'import' | 'dawn_guard'."""
        nonlocal schedule_items
        a = action.strip().lower()
        if a == "get":
            remote = await ctx.driver.call_action("get_schedule")
            if not remote.get("ok"):
                return {**remote, "local_count": len(schedule_items), "local_items": list(schedule_items)}
            return ok(count=len(schedule_items), items=list(schedule_items), remote=remote)
        if a == "create":
            remote = await ctx.driver.call_action("create_schedule")
            if not remote.get("ok"):
                return remote
            schedule_items = []
            _save_schedule(sched_path, schedule_items)
            return ok(created=True, items=[], remote=remote)
        if a == "add":
            ra_h = parse_ra_hours(ra)
            dec_d = parse_dec_deg(dec)
            if ra_h is None or dec_d is None:
                return err(ErrorCode.INVALID_INPUT, f"Invalid RA/Dec ({ra!r}, {dec!r}).")
            solar = ctx.guard.check_solar_keepout(ra_h, dec_d)
            if solar:
                return solar
            bad_dur = ctx.guard.check_finite("duration_s", duration_s, min_v=1, max_v=43_200, int_only=True)
            if bad_dur:
                return bad_dur
            # Send EVERY key required by seestar_alp/device/seestar_device.py::start_mosaic_item()
            remote = await ctx.driver.call_action(
                "add_schedule_item",
                {
                    "action": "start_mosaic",
                    "params": {
                        "target_name": target_name or "target",
                        "ra": float(ra_h),
                        "dec": float(dec_d),
                        "is_j2000": False,
                        "is_use_lp_filter": False,
                        "panel_time_sec": int(duration_s),
                        "ra_num": 1,
                        "dec_num": 1,
                        "panel_overlap_percent": 20,
                        "gain": 80,
                        "is_use_autofocus": False,
                    },
                },
            )
            if not remote.get("ok"):
                return remote
            item_id = _extract_remote_item_id(remote)
            item = {
                "schedule_item_id": item_id,
                "target_name": target_name or "target",
                "ra": float(ra_h),
                "dec": float(dec_d),
                "duration_s": int(duration_s),
            }
            schedule_items.append(item)
            _save_schedule(sched_path, schedule_items)
            return ok(added=item, count=len(schedule_items), remote=remote)
        if a == "remove":
            bad_idx = ctx.guard.check_finite("index", index, min_v=0, int_only=True)
            if bad_idx:
                return bad_idx
            idx = int(index)
            if 0 <= idx < len(schedule_items):
                candidate = schedule_items[idx]
                # Real seestar_alp requires schedule_item_id (UUID string), not numeric index
                remote = await ctx.driver.call_action(
                    "remove_schedule_item",
                    {"schedule_item_id": str(candidate.get("schedule_item_id", ""))},
                )
                if not remote.get("ok"):
                    return remote
                removed = schedule_items.pop(idx)
                _save_schedule(sched_path, schedule_items)
                return ok(removed=removed, count=len(schedule_items), remote=remote)
            return err(ErrorCode.NOT_FOUND, f"Schedule index {index} out of range.")
        if a == "start":
            gated = ctx.guard.require_confirm("scheduler.start", confirm)
            if gated:
                return gated
            remote = await ctx.driver.call_action("start_scheduler")
            if not remote.get("ok"):
                return remote
            ctx.arm_watchdog()
            ctx.events.publish("scheduler_started", {"count": len(schedule_items)})
            return ok(status="started", count=len(schedule_items), remote=remote)
        if a == "pause":
            remote = await ctx.driver.call_action("pause_scheduler")
            if not remote.get("ok"):
                return remote
            ctx.events.publish("scheduler_paused", {})
            return ok(status="paused", remote=remote)
        if a == "export":
            dest = Path(file_path) if file_path.strip() else ctx.settings.data_dir / "schedule_export.json"
            if dest.exists() and dest.is_dir():
                return err(ErrorCode.INVALID_INPUT, f"export file_path must be a file, not a directory: {dest}")
            try:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(json.dumps(schedule_items, indent=2), encoding="utf-8")
            except OSError as exc:
                return err(ErrorCode.DEVICE_ERROR, f"Failed to export schedule to {dest}: {exc}")
            return ok(exported=str(dest), count=len(schedule_items))
        if a == "import":
            if not file_path or not file_path.strip():
                return err(ErrorCode.INVALID_INPUT, "file_path is required for scheduler import.")
            src = Path(file_path)
            if not src.is_file():
                return err(ErrorCode.NOT_FOUND, f"Schedule file not found: {src}")
            try:
                loaded = json.loads(src.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                return err(ErrorCode.INVALID_INPUT, f"Invalid schedule JSON: {exc}")
            if not isinstance(loaded, list) or not all(isinstance(x, dict) for x in loaded):
                return err(ErrorCode.INVALID_INPUT, "Schedule JSON must be a list of item objects.")
            validated: list[dict[str, Any]] = []
            for entry in loaded:
                ra_h = parse_ra_hours(entry.get("ra"))
                dec_d = parse_dec_deg(entry.get("dec"))
                if ra_h is None or dec_d is None:
                    return err(ErrorCode.INVALID_INPUT, f"Imported item has invalid RA/Dec: {entry!r}")
                solar = ctx.guard.check_solar_keepout(ra_h, dec_d)
                if solar:
                    return solar
                dur = entry.get("duration_s", 300)
                bad_dur = ctx.guard.check_finite("duration_s", dur, min_v=1, max_v=43_200, int_only=True)
                if bad_dur:
                    return bad_dur
                validated.append(
                    {
                        "target_name": str(entry.get("target_name") or "target"),
                        "ra": float(ra_h),
                        "dec": float(dec_d),
                        "duration_s": int(dur),
                    }
                )
            # Sync to seestar_alp first so scheduler(start) actually runs the imported plan
            prev_items = list(schedule_items)
            created_res = await ctx.driver.call_action("create_schedule")
            if not created_res.get("ok"):
                return created_res
            synced: list[dict[str, Any]] = []
            for item in validated:
                add_res = await ctx.driver.call_action(
                    "add_schedule_item",
                    {
                        "action": "start_mosaic",
                        "params": {
                            "target_name": item["target_name"],
                            "ra": item["ra"],
                            "dec": item["dec"],
                            "is_j2000": False,
                            "is_use_lp_filter": False,
                            "panel_time_sec": item["duration_s"],
                            "ra_num": 1,
                            "dec_num": 1,
                            "panel_overlap_percent": 20,
                            "gain": 80,
                            "is_use_autofocus": False,
                        },
                    },
                )
                if not add_res.get("ok"):
                    # Roll back remote schedule and restore prior items so local & remote stay in sync
                    await ctx.driver.call_action("create_schedule")
                    restored: list[dict[str, Any]] = []
                    for old in prev_items:
                        rb = await ctx.driver.call_action(
                            "add_schedule_item",
                            {
                                "action": "start_mosaic",
                                "params": {
                                    "target_name": str(old.get("target_name") or "target"),
                                    "ra": float(old.get("ra", 0.0)),
                                    "dec": float(old.get("dec", 0.0)),
                                    "is_j2000": False,
                                    "is_use_lp_filter": False,
                                    "panel_time_sec": int(old.get("duration_s", 300)),
                                    "ra_num": 1,
                                    "dec_num": 1,
                                    "panel_overlap_percent": 20,
                                    "gain": 80,
                                    "is_use_autofocus": False,
                                },
                            },
                        )
                        if not rb.get("ok"):
                            break
                        restored.append({**old, "schedule_item_id": _extract_remote_item_id(rb)})
                    schedule_items = restored if len(restored) == len(prev_items) else []
                    _save_schedule(sched_path, schedule_items)
                    return add_res
                synced.append({"schedule_item_id": _extract_remote_item_id(add_res), **item})
            schedule_items = synced
            _save_schedule(sched_path, schedule_items)
            return ok(imported=str(src), count=len(schedule_items), synced_remote=True)
        if a == "dawn_guard":
            obs = ctx.state.load().get("observer", {})
            lat = float(obs.get("lat", 0.0))
            lon = float(obs.get("lon", 0.0))
            dawn_limit = -18.0  # astronomical twilight boundary
            now = datetime.now(UTC)
            s_ra, s_dec = approx_sun_radec(now)
            sun_alt, _ = radec_to_altaz(s_ra, s_dec, lat, lon, now)
            is_dawn_or_day = sun_alt >= dawn_limit
            next_dawn_utc: str | None = None
            prev_alt = sun_alt
            for step in range(1, 145):  # scan next 24h in 10-min increments
                t = now + timedelta(minutes=10 * step)
                sr, sd = approx_sun_radec(t)
                alt_t, _ = radec_to_altaz(sr, sd, lat, lon, t)
                if prev_alt < dawn_limit <= alt_t:
                    next_dawn_utc = t.isoformat()
                    break
                prev_alt = alt_t
            parked = False
            if is_dawn_or_day and confirm:
                await ctx.driver.call_action("pause_scheduler")
                park_res = await ctx.watchdog.safe_park("astronomical_dawn")
                parked = bool(park_res.get("ok"))
            return ok(
                action=a,
                sun_alt_deg=round(sun_alt, 2),
                dawn_limit_deg=dawn_limit,
                is_dawn_or_day=is_dawn_or_day,
                next_dawn_utc=next_dawn_utc,
                auto_parked=parked,
            )
        return err(ErrorCode.INVALID_INPUT, f"Unknown scheduler action {action!r}.")

    @mcp.tool()
    async def device_ops(
        action: str = "calibrate_dual",
        value: str = "",
        dx: float = 0.0,
        dy: float = 0.0,
        rotation_deg: float = 0.0,
        confirm: bool = False,
    ) -> dict[str, Any]:
        """Hardware ops: action='filter_wheel' | 'polar_align' | 'plate_solve' | 'reboot' | 'shutdown' | 'play_sound' | 'calibrate_dual' | 'rtsp_zoom'."""
        a = action.strip().lower()
        if a == "polar_align":
            gated = ctx.guard.require_confirm("device_ops.polar_align", confirm)
            if gated:
                return gated
            res = await ctx.driver.call_method("start_polar_align")
            if res.get("ok"):
                ctx.arm_watchdog()
            return res if not res.get("ok") else ok(action=a, status="started", result=res)
        if a == "reboot":
            gated = ctx.guard.require_confirm("device_ops.reboot", confirm)
            if gated:
                return gated
            res = await ctx.driver.call_method("pi_reboot")
            return res if not res.get("ok") else ok(action=a, status="rebooting", result=res)
        if a == "shutdown":
            gated = ctx.guard.require_confirm("device_ops.shutdown", confirm)
            if gated:
                return gated
            res = await ctx.driver.call_method("pi_shutdown")
            return res if not res.get("ok") else ok(action=a, status="shutting_down", result=res)
        if a == "filter_wheel":
            key = (value or "lp").strip().lower()
            if key not in _FILTER_WHEEL_MAP:
                return err(ErrorCode.INVALID_INPUT, f"Unknown filter_wheel value {value!r}; use dark|ir|lp or 0|1|2.")
            pos = _FILTER_WHEEL_MAP[key]
            res = await ctx.driver.call_method("set_wheel_position", [pos])
            return res if not res.get("ok") else ok(action=a, filter=key, position=pos, result=res)
        if a == "plate_solve":
            res = await ctx.driver.call_method("start_solve")
            return res if not res.get("ok") else ok(action=a, status="solve_requested", result=res)
        if a == "play_sound":
            raw = (value or "beep").strip().lower()
            if raw in _SOUND_NAME_MAP:
                sound_id = _SOUND_NAME_MAP[raw]
            elif raw.isdigit() and 1 <= int(raw) <= 255:
                sound_id = int(raw)
            else:
                return err(
                    ErrorCode.INVALID_INPUT,
                    f"Invalid play_sound value {value!r}; use beep|chime|alarm or integer 1..255.",
                )
            res = await ctx.driver.call_action("play_sound", {"id": sound_id})
            return res if not res.get("ok") else ok(action=a, sound=raw, sound_id=sound_id, result=res)
        if a == "calibrate_dual":
            for lbl, val in (("dx", dx), ("dy", dy), ("rotation_deg", rotation_deg)):
                if isinstance(val, bool) or not math.isfinite(float(val)):
                    return err(ErrorCode.INVALID_INPUT, f"{lbl} must be a finite number.")
            cal = {"dx": float(dx), "dy": float(dy), "rotation_deg": float(rotation_deg), "calibrated": True}
            ctx.state.update({"dual_camera_offset": cal})
            return ok(action=a, dual_camera_offset=cal)
        if a == "rtsp_zoom":
            raw = (value or "0").strip()
            if not raw.isdigit() or not (0 <= int(raw) <= 3):
                return err(
                    ErrorCode.INVALID_INPUT,
                    f"Invalid rtsp_zoom value {value!r}; pass integer 0..3 (0=full frame).",
                )
            roi_idx = int(raw)
            res = await ctx.driver.call_method("set_setting", {"rtsp_roi_index": roi_idx})
            return res if not res.get("ok") else ok(action=a, rtsp_roi_index=roi_idx, result=res)
        return err(ErrorCode.INVALID_INPUT, f"Unknown device_ops action {action!r}.")
