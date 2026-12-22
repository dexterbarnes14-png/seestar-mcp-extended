"""Centralized safety middleware enforcing confirm gates, solar cone, indoor dew lock, and strict bounds."""

from __future__ import annotations

import math
from typing import Any

from seestar_v2.config.settings import Settings
from seestar_v2.core.state import StateStore
from seestar_v2.safety.ephemeris import (
    angular_separation_deg,
    approx_sun_radec,
    parse_dec_deg,
    parse_ra_hours,
)
from seestar_v2.safety.errors import ErrorCode, err


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(float(v))


class SafetyGuard:
    """Single source of truth for all telescope safety checks."""

    def __init__(self, settings: Settings, state: StateStore) -> None:
        self._settings = settings
        self._state = state

    def require_confirm(self, action: str, confirm: bool, reason: str = "") -> dict[str, Any] | None:
        if confirm is True:
            return None
        return err(
            ErrorCode.NEEDS_CONFIRM,
            reason or f"{action} requires confirm=true.",
            retryable=False,
            hint=f"Re-call {action} with confirm=true only after explicit user approval.",
        )

    def check_solar_keepout(
        self,
        ra: str | float,
        dec: str | float,
        *,
        solar_filter_confirmed: bool = False,
    ) -> dict[str, Any] | None:
        ra_h = parse_ra_hours(ra)
        dec_d = parse_dec_deg(dec)
        if ra_h is None or dec_d is None:
            return err(
                ErrorCode.INVALID_INPUT,
                f"Could not parse RA/Dec ({ra!r}, {dec!r}); need RA in [0,24] h and Dec in [-90,90] deg.",
                hint="Pass decimal hours/deg or sexagesimal strings like '05h35m17s', '-05d23m28s'.",
            )
        if solar_filter_confirmed is True:
            return None
        sun_ra, sun_dec = approx_sun_radec()
        sep = angular_separation_deg(ra_h, dec_d, sun_ra, sun_dec)
        limit = float(self._state.load().get("solar_keepout_deg", self._settings.solar_keepout_deg))
        if sep < limit:
            return err(
                ErrorCode.SOLAR_BLOCKED,
                f"Target is {sep:.1f}° from the Sun (keep-out limit {limit:.1f}°).",
                retryable=False,
                hint="Attach a certified solar filter on the telephoto lens and pass solar_filter_confirmed=true only for intentional solar imaging.",
                solar_separation_deg=round(sep, 2),
            )
        return None

    def check_heater_allowed(self, enable: bool) -> dict[str, Any] | None:
        if not enable:
            return None
        if bool(self._state.load().get("is_indoors", False)):
            return err(
                ErrorCode.DEW_LOCKED_INDOORS,
                "Dew heater is locked OFF while scope is marked indoors.",
                retryable=False,
                hint="Call set_environment(is_indoors=false) when moving outdoors.",
            )
        return None

    def check_gain(self, gain: int) -> dict[str, Any] | None:
        if not _is_int(gain) or not (self._settings.min_gain <= gain <= self._settings.max_gain):
            return err(
                ErrorCode.INVALID_INPUT,
                f"gain must be an int in {self._settings.min_gain}..{self._settings.max_gain} (got {gain!r}).",
            )
        return None

    def check_exposure(self, stack_ms: int, continuous_ms: int) -> dict[str, Any] | None:
        s = self._settings
        if not _is_int(stack_ms) or not (s.min_stack_ms <= stack_ms <= s.max_stack_ms):
            return err(
                ErrorCode.INVALID_INPUT,
                f"stack_ms must be an int in {s.min_stack_ms}..{s.max_stack_ms} (got {stack_ms!r}).",
            )
        if not _is_int(continuous_ms) or not (s.min_cont_ms <= continuous_ms <= s.max_cont_ms):
            return err(
                ErrorCode.INVALID_INPUT,
                f"continuous_ms must be an int in {s.min_cont_ms}..{s.max_cont_ms} (got {continuous_ms!r}).",
            )
        return None

    def check_focus_delta(self, steps: int) -> dict[str, Any] | None:
        if not _is_int(steps) or abs(steps) > self._settings.max_focus_delta:
            return err(
                ErrorCode.INVALID_INPUT,
                f"steps must be an int in -{self._settings.max_focus_delta}..{self._settings.max_focus_delta} (got {steps!r}).",
            )
        return None

    def check_move_speed(self, angle_deg: int, speed: int) -> dict[str, Any] | None:
        if not _is_int(angle_deg) or not (0 <= angle_deg <= 359):
            return err(ErrorCode.INVALID_INPUT, f"angle_deg must be an int 0..359 (got {angle_deg!r}).")
        if not _is_int(speed) or not (1 <= speed <= 1440):
            return err(ErrorCode.INVALID_INPUT, f"speed must be an int 1..1440 (got {speed!r}).")
        return None

    def check_observer(
        self,
        lat: float | None,
        lon: float | None,
        elevation_m: float | None = None,
    ) -> dict[str, Any] | None:
        """Validate observer coordinates (finite, lat in [-90,90], lon in [-180,180])."""
        if lat is not None and (not _is_num(lat) or not (-90.0 <= float(lat) <= 90.0)):
            return err(ErrorCode.INVALID_INPUT, f"lat must be a finite number in [-90, 90] (got {lat!r}).")
        if lon is not None and (not _is_num(lon) or not (-180.0 <= float(lon) <= 180.0)):
            return err(ErrorCode.INVALID_INPUT, f"lon must be a finite number in [-180, 180] (got {lon!r}).")
        if elevation_m is not None and (not _is_num(elevation_m) or not (-500.0 <= float(elevation_m) <= 9000.0)):
            return err(ErrorCode.INVALID_INPUT, f"elevation_m must be a finite number in [-500, 9000] (got {elevation_m!r}).")
        return None

    def check_finite(
        self,
        name: str,
        value: Any,
        *,
        min_v: float | None = None,
        max_v: float | None = None,
        int_only: bool = False,
    ) -> dict[str, Any] | None:
        """Strict numeric validator rejecting bool, NaN, Inf, and out-of-range values."""
        valid = _is_int(value) if int_only else _is_num(value)
        if not valid:
            kind = "an integer" if int_only else "a finite number"
            return err(ErrorCode.INVALID_INPUT, f"{name} must be {kind} (got {value!r}).")
        v = float(value)
        if min_v is not None and v < min_v:
            return err(ErrorCode.INVALID_INPUT, f"{name} must be >= {min_v} (got {value!r}).")
        if max_v is not None and v > max_v:
            return err(ErrorCode.INVALID_INPUT, f"{name} must be <= {max_v} (got {value!r}).")
        return None
