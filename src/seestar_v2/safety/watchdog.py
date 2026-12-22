"""Dead-man's watchdog with automatic stop -> home/park recovery (single-shot idempotent latch)."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable
from typing import Any

from seestar_v2.config.settings import Settings
from seestar_v2.core.events import EventBus
from seestar_v2.driver.normalize import extract_battery, extract_parked
from seestar_v2.driver.protocol import ScopeDriver
from seestar_v2.safety.errors import ErrorCode


class ScopeWatchdog:
    """Monitors session health and safely returns the scope to its home/park position on any trigger."""

    def __init__(
        self,
        settings: Settings,
        driver: ScopeDriver,
        events: EventBus,
    ) -> None:
        self._settings = settings
        self._driver = driver
        self._events = events
        now = time.monotonic()
        self._last_heartbeat = now
        self._last_contact = now
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._parked_latch = False
        self._park_retry_after = 0.0
        self.last_park_reason: str | None = None
        self.last_loop_error: str | None = None
        self.rain_detected = False

    @property
    def running(self) -> bool:
        return self._running and self._task is not None and not self._task.done()

    def heartbeat(self) -> None:
        """Mark app-level session activity and re-arm latch without faking real telescope link contact."""
        self._last_heartbeat = time.monotonic()
        self._parked_latch = False

    def set_rain_alert(self, raining: bool) -> None:
        new_val = bool(raining)
        if new_val and not self.rain_detected:
            self._parked_latch = False
            self._park_retry_after = 0.0
        self.rain_detected = new_val

    async def safe_park(self, reason: str) -> dict[str, Any]:
        """Stop any active motion/stacking, fold to home/park position, and emit an event."""
        self.last_park_reason = reason
        stop_res = await self._driver.stop()
        # Avoid paying a second full request timeout when the scope is already unreachable
        park_res = stop_res if stop_res.get("code") == ErrorCode.DEVICE_OFFLINE else await self._driver.park()
        park_ok = bool(park_res.get("ok"))
        if park_ok:
            self._parked_latch = True
            self._park_retry_after = 0.0
        else:
            cooldown = 5.0 if reason in ("rain_spike", "low_battery") else max(60.0, float(self._settings.offline_cooldown_s))
            self._park_retry_after = time.monotonic() + cooldown
        evt = self._events.publish(
            "auto_parked",
            {"reason": reason, "park_ok": park_ok},
        )
        return {
            "ok": park_ok,
            "reason": reason,
            "stop": stop_res,
            "park": park_res,
            "event_ts": evt["ts"],
        }

    async def check_once(self) -> dict[str, Any] | None:
        """Run a single watchdog evaluation; returns auto-park result if triggered, else None.

        Healthy, responding scopes are never interrupted for idle MCP silence (so long live stacks,
        schedules, polar aligns, and aurora watches keep running). ``disconnect_timeout`` only fires
        when ``get_state()`` actually fails continuously for longer than ``disconnect_park_s``.
        """
        if self._parked_latch or time.monotonic() < self._park_retry_after:
            return None

        if self.rain_detected:
            return await self.safe_park("rain_spike")

        state = await self._driver.get_state()
        if not state.get("ok"):
            offline_s = time.monotonic() - self._last_contact
            if offline_s > self._settings.disconnect_park_s:
                return await self.safe_park("disconnect_timeout")
            return None

        self._last_contact = time.monotonic()
        self._park_retry_after = 0.0

        if extract_parked(state) is True:
            self._parked_latch = True
            return None

        batt = extract_battery(state)
        if batt is not None and batt <= self._settings.low_battery_park_pct:
            return await self.safe_park("low_battery")

        return None

    async def run_guarded(self, coro_fn: Callable[[], Any], *, park_when_done: bool = True) -> Any:
        """Run a session coroutine; auto-park on unhandled crash/fault or when finished."""
        self.heartbeat()
        try:
            result = await coro_fn()
            if park_when_done:
                await self.safe_park("session_complete")
            return result
        except Exception:
            await self.safe_park("fault_crash")
            raise

    def start(self, poll_interval_s: float = 5.0) -> None:
        if self.running:
            return
        self._running = True
        now = time.monotonic()
        self._last_heartbeat = now
        self._last_contact = now

        async def _loop() -> None:
            while self._running:
                try:
                    await self.check_once()
                    self.last_loop_error = None
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self.last_loop_error = f"{type(exc).__name__}: {exc}"
                await asyncio.sleep(max(0.1, poll_interval_s))

        self._task = asyncio.create_task(_loop())

    def ensure_started(self, poll_interval_s: float = 5.0) -> bool:
        """Idempotently start the background loop when an asyncio loop is active."""
        if self.running:
            return False
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return False
        self.start(poll_interval_s=poll_interval_s)
        return True

    async def stop(self) -> None:
        self._running = False
        if self._task is not None and not self._task.done():
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        self._task = None
