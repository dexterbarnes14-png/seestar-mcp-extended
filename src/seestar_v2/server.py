"""Runnable seestar-mcp-v2 server with consolidated, high-signal MCP tools (mcp 1.x & 2.x compatible)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore[no-redef]

from seestar_v2.context import AppContext, build_context
from seestar_v2.core import create_bundle
from seestar_v2.driver.normalize import extract_focus
from seestar_v2.plugins import load_plugins
from seestar_v2.safety import ErrorCode, err, ok
from seestar_v2.safety.ephemeris import parse_dec_deg, parse_ra_hours
from seestar_v2.safety.preflight import run_preflight


def register_tools(mcp: Any, ctx: AppContext) -> None:
    """Register the clean consolidated v2 tool surface."""

    # --- Health, Safety & Environment ---
    @mcp.tool()
    async def preflight() -> dict[str, Any]:
        """Run a green/yellow/red go/no-go preflight check before starting a session."""
        return await run_preflight(ctx.settings, ctx.state, ctx.driver)

    @mcp.tool()
    async def scope_status() -> dict[str, Any]:
        """Get live telescope state (battery, focus, lens, coordinates, park, heater, RTT)."""
        return await ctx.driver.get_state()

    @mcp.tool()
    def set_environment(
        is_indoors: bool | None = None,
        location_label: str | None = None,
        lat: float | None = None,
        lon: float | None = None,
        elevation_m: float | None = None,
        timezone_name: str | None = None,
    ) -> dict[str, Any]:
        """Update indoor/outdoor flag, location label, and observer coordinates atomically (validated)."""
        bad = ctx.guard.check_observer(lat, lon, elevation_m)
        if bad:
            return bad
        if (lat is None) != (lon is None):
            return err(ErrorCode.INVALID_INPUT, "Provide lat and lon together.")
        patch: dict[str, Any] = {}
        if is_indoors is not None:
            patch["is_indoors"] = bool(is_indoors)
        if location_label is not None:
            patch["location_label"] = location_label.strip().lower() or "default"
            patch["manual_location_override"] = True
        obs_patch: dict[str, Any] = {}
        if lat is not None and lon is not None:
            obs_patch["lat"] = float(lat)
            obs_patch["lon"] = float(lon)
            obs_patch["configured"] = True
            patch["manual_location_override"] = True
        if elevation_m is not None:
            obs_patch["elevation_m"] = float(elevation_m)
        if timezone_name is not None:
            obs_patch["timezone"] = str(timezone_name).strip() or "UTC"
        if obs_patch:
            patch["observer"] = obs_patch
        updated = ctx.state.update(patch) if patch else ctx.state.load()
        return ok(state=updated)

    @mcp.tool()
    async def heater(enabled: bool) -> dict[str, Any]:
        """Toggle the built-in anti-dew heater (locked OFF automatically when indoors)."""
        blocked = ctx.guard.check_heater_allowed(enabled)
        if blocked:
            return blocked
        return await ctx.driver.set_heater(enabled)

    # --- Pointing, Movement & Auto-Park ---
    @mcp.tool()
    async def goto(
        target_name: str,
        ra: str | float,
        dec: str | float,
        confirm: bool = False,
        solar_filter_confirmed: bool = False,
    ) -> dict[str, Any]:
        """Slew to target RA/Dec with confirm gate and 15° solar keep-out safety check."""
        gated = ctx.guard.require_confirm("goto", confirm)
        if gated:
            return gated
        solar = ctx.guard.check_solar_keepout(ra, dec, solar_filter_confirmed=solar_filter_confirmed)
        if solar:
            return solar
        ra_h = parse_ra_hours(ra)
        dec_d = parse_dec_deg(dec)
        if ra_h is None or dec_d is None:
            return err(ErrorCode.INVALID_INPUT, f"Invalid RA/Dec: {ra!r}, {dec!r}")
        res = await ctx.driver.goto(target_name, ra_h, dec_d)
        if res.get("ok"):
            ctx.arm_watchdog()
            ctx.events.publish("goto_completed", {"target": target_name, "ra": ra_h, "dec": dec_d})
        return res

    @mcp.tool()
    async def park(reason: str = "manual", confirm: bool = False) -> dict[str, Any]:
        """Stop all motion and return the telescope safely to its closed home/park position."""
        gated = ctx.guard.require_confirm("park", confirm)
        if gated:
            return gated
        return await ctx.watchdog.safe_park(reason)

    @mcp.tool()
    async def stop() -> dict[str, Any]:
        """Immediately stop active slewing, live view, or stacking."""
        return await ctx.driver.stop()

    @mcp.tool()
    async def move(
        angle_deg: int,
        speed: int,
        duration_s: float = 0.35,
        confirm: bool = False,
    ) -> dict[str, Any]:
        """Slew continuously in angle_deg (0..359) at speed (1..1440) for duration_s (0.05..10.0 s)."""
        gated = ctx.guard.require_confirm("move", confirm)
        if gated:
            return gated
        bad = ctx.guard.check_move_speed(angle_deg, speed)
        if bad:
            return bad
        bad_dur = ctx.guard.check_finite("duration_s", duration_s, min_v=0.05, max_v=10.0)
        if bad_dur:
            return bad_dur
        res = await ctx.driver.speed_move(int(angle_deg), int(speed), float(duration_s))
        if res.get("ok"):
            ctx.arm_watchdog()
        return res

    @mcp.tool()
    async def view_mode(mode: str = "wide") -> dict[str, Any]:
        """Switch telescope camera mode ('wide' for 43.5° or 'scenery'/'star'/'sun'/'moon' for 3.0° tele)."""
        m = mode.strip().lower()
        if m not in ("wide", "scenery", "star", "solar", "sun", "lunar", "moon"):
            return err(ErrorCode.INVALID_INPUT, f"Unsupported mode {mode!r}.")
        res = await ctx.switch_view(m)
        if res.get("ok"):
            ctx.events.publish("camera_switched", {"mode": m})
        return res

    # --- Focus ---
    @mcp.tool()
    async def focus(
        action: str = "get",
        steps: int = 0,
        preset_name: str = "",
    ) -> dict[str, Any]:
        """Unified focus control: action='get' | 'adjust' | 'save_preset' | 'load_preset' | 'list_presets'."""
        act = action.strip().lower()
        if act == "get":
            return await ctx.driver.get_focus()
        if act == "adjust":
            bad = ctx.guard.check_focus_delta(steps)
            if bad:
                return bad
            return await ctx.driver.adjust_focus(steps)
        if act == "list_presets":
            return ok(presets=ctx.state.load().get("focus_presets", {}))
        if act == "save_preset":
            if not preset_name.strip():
                return err(ErrorCode.INVALID_INPUT, "preset_name is required for save_preset.")
            cur = await ctx.driver.get_focus()
            if not cur.get("ok"):
                return cur
            pos = extract_focus(cur)
            if pos is None:
                return err(ErrorCode.DEVICE_ERROR, "Could not read the current focuser position.", retryable=True)
            st = ctx.state.load()
            presets = dict(st.get("focus_presets", {}))
            presets[preset_name.strip().lower()] = pos
            ctx.state.update({"focus_presets": presets})
            return ok(preset_name=preset_name.strip().lower(), focus_pos=pos)
        if act == "load_preset":
            presets = ctx.state.load().get("focus_presets", {})
            key = preset_name.strip().lower()
            if key not in presets:
                return err(ErrorCode.NOT_FOUND, f"Focus preset {key!r} not found.")
            target_pos = int(presets[key])
            cur = await ctx.driver.get_focus()
            if not cur.get("ok"):
                return cur
            cur_pos = extract_focus(cur)
            if cur_pos is None:
                return err(
                    ErrorCode.DEVICE_ERROR,
                    "Could not read the current focuser position; refusing to move blindly.",
                    retryable=True,
                )
            delta = target_pos - cur_pos
            bad = ctx.guard.check_focus_delta(delta)
            if bad:
                return bad
            return await ctx.driver.adjust_focus(delta)
        return err(ErrorCode.INVALID_INPUT, f"Unknown focus action {action!r}.")

    # --- Imaging ---
    @mcp.tool()
    async def imaging(
        action: str = "stack",
        gain: int = 80,
        stack_ms: int = 10_000,
        continuous_ms: int = 100,
        restart: bool = True,
        confirm: bool = False,
    ) -> dict[str, Any]:
        """Unified imaging control: action='stack' | 'set_gain' | 'set_exposure' | 'snapshot'."""
        act = action.strip().lower()
        if act == "set_gain":
            bad = ctx.guard.check_gain(gain)
            if bad:
                return bad
            return await ctx.driver.set_gain(gain)
        if act == "set_exposure":
            bad = ctx.guard.check_exposure(stack_ms, continuous_ms)
            if bad:
                return bad
            return await ctx.driver.set_exposure(stack_ms, continuous_ms)
        if act == "stack":
            gated = ctx.guard.require_confirm("imaging.stack", confirm)
            if gated:
                return gated
            bad = ctx.guard.check_gain(gain)
            if bad:
                return bad
            res = await ctx.driver.start_stack(gain, restart=restart)
            if res.get("ok"):
                ctx.arm_watchdog()
            return res
        if act == "snapshot":
            pkt = await ctx.stream.pull_once()
            if pkt is None:
                return err(ErrorCode.DEVICE_OFFLINE, f"No frame available: {ctx.stream.last_error}", retryable=True)
            bundle = create_bundle(ctx.settings.unsorted_dir, "snapshot", {"seq": pkt.seq, "bytes": len(pkt.jpeg)})
            fp = bundle / "snapshot.jpg"
            fp.write_bytes(pkt.jpeg)
            ctx.events.publish("capture_saved", {"path": str(fp)})
            return ok(path=str(fp), bytes=len(pkt.jpeg), seq=pkt.seq)
        return err(ErrorCode.INVALID_INPUT, f"Unknown imaging action {action!r}.")

    # --- Sky Intelligence & Planning ---
    @mcp.tool()
    async def plan_night(force_refresh: bool = False) -> dict[str, Any]:
        """Run parallel weather/dew + NOAA aurora check and return safety-aware night summary."""
        return await ctx.sky.plan_tonight_parallel(force_refresh=force_refresh)

    # --- Events & Jobs ---
    @mcp.tool()
    def events(limit: int = 20) -> dict[str, Any]:
        """Return recent internal EventBus events (auto-park, captures, camera switches)."""
        bad = ctx.guard.check_finite("limit", limit, min_v=0, max_v=500, int_only=True)
        if bad:
            return bad
        return ok(events=ctx.events.recent(limit=int(limit)))

    @mcp.tool()
    async def jobs(action: str = "list", job_id: str = "") -> dict[str, Any]:
        """Inspect or cancel background jobs: action='list' | 'get' | 'cancel'."""
        act = action.strip().lower()
        if act == "get":
            rec = ctx.jobs.get(job_id)
            if rec is None:
                return err(ErrorCode.NOT_FOUND, f"Job {job_id!r} not found.")
            return ok(job=rec)
        if act == "cancel":
            cancelled = await ctx.jobs.cancel(job_id)
            if not cancelled:
                return err(ErrorCode.NOT_FOUND, f"Active job {job_id!r} not found or already finished.")
            return ok(cancelled=True, job_id=job_id)
        return ok(jobs=ctx.jobs.list_all())


def create_server(ctx: AppContext | None = None, *, plugins_dir: Path | None = None) -> tuple[Any, AppContext]:
    app_ctx = ctx or build_context()
    mcp = _MCPServer("seestar-v2")
    register_tools(mcp, app_ctx)
    builtin_dir = Path(__file__).parent / "plugins_builtin"
    load_plugins(builtin_dir, mcp, app_ctx)
    if plugins_dir is not None:
        load_plugins(plugins_dir, mcp, app_ctx)
    return mcp, app_ctx


def main() -> None:
    import asyncio

    mcp, app_ctx = create_server()
    try:
        mcp.run()
    finally:
        try:
            asyncio.run(app_ctx.close())
        except RuntimeError:
            pass
