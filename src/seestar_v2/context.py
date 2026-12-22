"""Dependency container wiring all seestar-mcp-v2 subsystems cleanly."""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from seestar_v2.config import Settings, load_settings
from seestar_v2.core import EventBus, JobManager, StateStore, TTLCache
from seestar_v2.core.profile import apply_external_profile
from seestar_v2.driver import AlpacaDriver, MockSeestarDriver, ScopeDriver
from seestar_v2.safety import SafetyGuard
from seestar_v2.safety.watchdog import ScopeWatchdog
from seestar_v2.sky import SkyIntel
from seestar_v2.vision import FrameRingBuffer


@dataclass
class AppContext:
    settings: Settings
    state: StateStore
    cache: TTLCache
    events: EventBus
    jobs: JobManager
    guard: SafetyGuard
    driver: ScopeDriver
    watchdog: ScopeWatchdog
    stream: FrameRingBuffer
    sky: SkyIntel
    last_track: dict[str, Any] | None = field(default=None)

    @property
    def viewer_state_path(self) -> Path:
        return self.settings.data_dir / "viewer_state.json"

    def persist_viewer_state(self) -> None:
        """Atomically persist lightweight viewer snapshot so a standalone viewer process stays live."""
        try:
            payload = {
                "updated_ts": time.time(),
                "last_track": self.last_track,
                "events": self.events.recent(limit=12),
            }
            p = self.viewer_state_path
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(f"{p.stem}.{uuid.uuid4().hex[:8]}.tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            tmp.replace(p)
        except OSError:
            pass

    def arm_watchdog(self) -> None:
        """Reset the dead-man's timer and make sure the background watchdog loop is running."""
        self.watchdog.heartbeat()
        self.watchdog.ensure_started()

    def settle_s(self) -> float:
        """Seconds to wait after a lens switch before grabbing frames (0 for the offline mock)."""
        return 0.0 if getattr(self.driver, "name", "") == "mock" else float(self.settings.view_switch_settle_s)

    async def switch_view(self, mode: str) -> dict[str, Any]:
        """Switch lens/mode and wait for the stream to settle."""
        res = await self.driver.set_view_mode(mode)
        if res.get("ok") and self.settle_s() > 0:
            await asyncio.sleep(self.settle_s())
        return res

    def publish_track(self, bbox_norm: list[float] | None, **info: Any) -> None:
        """Expose the current tracking box to both in-process and standalone read-only viewers."""
        self.last_track = None if bbox_norm is None else {"bbox_norm": bbox_norm, "ts": time.time(), **info}
        self.persist_viewer_state()

    async def close(self) -> None:
        """Cleanly shut down background tasks and pooled HTTP clients."""
        await self.watchdog.stop()
        await self.stream.stop()
        await self.sky.close()
        close_drv = getattr(self.driver, "close", None)
        if callable(close_drv):
            await close_drv()


def build_context(settings: Settings | None = None, *, driver: ScopeDriver | None = None) -> AppContext:
    cfg = settings or load_settings()
    state = StateStore(cfg)
    # Auto-load optional personal profile (explicit env var or default when using default Settings)
    profile_env = os.environ.get("SEESTAR_V2_PROFILE", "").strip()
    if profile_env:
        apply_external_profile(Path(profile_env), state, settings=cfg)
    elif settings is None:
        default_prof = Path(__file__).resolve().parents[2] / "personal_profile.json"
        if default_prof.exists():
            apply_external_profile(default_prof, state, settings=cfg)
    cache = TTLCache(cfg.cache_dir)
    events = EventBus()
    jobs = JobManager()
    guard = SafetyGuard(cfg, state)
    drv: ScopeDriver = driver or (
        MockSeestarDriver() if cfg.driver_mode == "mock" else AlpacaDriver(cfg)
    )
    watchdog = ScopeWatchdog(cfg, drv, events)
    stream = FrameRingBuffer(drv)
    sky = SkyIntel(cfg, state, cache)
    ctx = AppContext(
        settings=cfg,
        state=state,
        cache=cache,
        events=events,
        jobs=jobs,
        guard=guard,
        driver=drv,
        watchdog=watchdog,
        stream=stream,
        sky=sky,
    )
    events.set_on_publish(lambda _evt: ctx.persist_viewer_state())
    return ctx
