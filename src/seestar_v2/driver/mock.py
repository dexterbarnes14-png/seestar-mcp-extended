"""Mock Seestar S30 Plus simulator for 100% offline testing & replay benchmarking."""

from __future__ import annotations

import math
from typing import Any

from seestar_v2.safety.errors import ok


class MockSeestarDriver:
    """In-memory S30 Plus simulator tracking battery, focus, lens, slew, park, and heater state."""

    name = "mock"

    def __init__(self, battery_pct: int = 85, focus_pos: int = 1500) -> None:
        self.last_rtt_ms = 2.0
        self.battery_pct = battery_pct
        self.focus_pos = focus_pos
        self.ra = 0.0
        self.dec = 0.0
        self.target_name = ""
        self.parked = True
        self.view_mode = "wide"
        self.gain = 80
        self.stack_ms = 10_000
        self.continuous_ms = 100
        self.stacking = False
        self.heater_on = False
        self.slewing = False
        self.last_move: dict[str, Any] | None = None
        self.call_log: list[str] = []
        self.rpc_log: list[tuple[str, Any]] = []
        self.last_frame_ms = 0.0
        self._frame_idx = 0

    async def get_state(self) -> dict[str, Any]:
        self.call_log.append("get_state")
        return ok(
            driver="mock",
            battery_pct=self.battery_pct,
            focus_pos=self.focus_pos,
            ra=self.ra,
            dec=self.dec,
            target_name=self.target_name,
            parked=self.parked,
            view_mode=self.view_mode,
            gain=self.gain,
            stacking=self.stacking,
            heater_on=self.heater_on,
            slewing=self.slewing,
            rtt_ms=self.last_rtt_ms,
        )

    async def goto(self, target_name: str, ra: float, dec: float) -> dict[str, Any]:
        self.call_log.append(f"goto:{target_name}")
        self.parked = False
        self.slewing = False
        self.target_name = target_name
        self.ra = float(ra)
        self.dec = float(dec)
        return ok(target_name=target_name, ra=self.ra, dec=self.dec, parked=False)

    async def park(self) -> dict[str, Any]:
        self.call_log.append("park")
        self.slewing = False
        self.stacking = False
        self.parked = True
        self.target_name = ""
        return ok(parked=True, home_position=True)

    async def stop(self) -> dict[str, Any]:
        self.call_log.append("stop")
        self.slewing = False
        self.stacking = False
        return ok(stopped=True)

    async def speed_move(self, angle_deg: int, speed: int, duration_s: float) -> dict[str, Any]:
        self.call_log.append(f"speed_move:{angle_deg}:{speed}")
        self.parked = False
        self.slewing = True
        self.last_move = {"angle_deg": angle_deg, "speed": speed, "duration_s": duration_s}
        rad = math.radians(angle_deg)
        self.ra = round((self.ra + math.cos(rad) * speed * duration_s * 0.0001) % 24.0, 5)
        self.dec = round(max(-90.0, min(90.0, self.dec + math.sin(rad) * speed * duration_s * 0.001)), 5)
        return ok(move=self.last_move)

    async def set_view_mode(self, mode: str) -> dict[str, Any]:
        self.call_log.append(f"set_view_mode:{mode}")
        self.view_mode = mode
        return ok(view_mode=mode)

    async def adjust_focus(self, steps: int) -> dict[str, Any]:
        self.call_log.append(f"adjust_focus:{steps}")
        self.focus_pos = max(0, min(3000, self.focus_pos + int(steps)))
        return ok(focus_pos=self.focus_pos)

    async def get_focus(self) -> dict[str, Any]:
        self.call_log.append("get_focus")
        return ok(focus_pos=self.focus_pos)

    async def set_gain(self, gain: int) -> dict[str, Any]:
        self.call_log.append(f"set_gain:{gain}")
        self.gain = int(gain)
        return ok(gain=self.gain)

    async def set_exposure(self, stack_ms: int, continuous_ms: int) -> dict[str, Any]:
        self.call_log.append(f"set_exposure:{stack_ms}:{continuous_ms}")
        self.stack_ms = int(stack_ms)
        self.continuous_ms = int(continuous_ms)
        return ok(stack_ms=self.stack_ms, continuous_ms=self.continuous_ms)

    async def start_stack(self, gain: int, restart: bool = True) -> dict[str, Any]:
        self.call_log.append(f"start_stack:{gain}")
        self.parked = False
        self.gain = int(gain)
        self.stacking = True
        return ok(stacking=True, gain=self.gain, restart=restart)

    async def set_heater(self, enabled: bool) -> dict[str, Any]:
        self.call_log.append(f"set_heater:{enabled}")
        self.heater_on = bool(enabled)
        return ok(heater_on=self.heater_on)

    async def call_method(self, method: str, params: Any = None, *, force: bool = False) -> dict[str, Any]:
        self.call_log.append(f"rpc:{method}")
        self.rpc_log.append((method, params))
        if method == "get_solve_result":
            return ok(value={"result": {"ra_dec": [self.ra, self.dec]}, "code": 0}, method=method)
        return ok(value={"result": 0, "code": 0}, method=method)

    async def call_action(self, action: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.call_log.append(f"action:{action}")
        self.rpc_log.append((action, params))
        return ok(value={"result": 0, "code": 0}, action=action)

    async def get_frame(self) -> tuple[bytes | None, str | None]:
        """Return a minimal synthetic JPEG frame with a moving bright dot (if cv2 available)."""
        self._frame_idx += 1
        try:
            import cv2
            import numpy as np

            frame = np.zeros((180, 320, 3), dtype=np.uint8)
            cx = 60 + (self._frame_idx * 8) % 200
            cy = 90 + int(20 * math.sin(self._frame_idx * 0.25))
            cv2.circle(frame, (cx, cy), 12, (255, 255, 255), -1)
            encoded_ok, buf = cv2.imencode(".jpg", frame)
            if encoded_ok:
                return buf.tobytes(), None
        except ImportError:
            pass
        # Tiny valid JPEG header fallback (only used when OpenCV is not installed)
        return b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9", None

    async def close(self) -> None:
        return None
