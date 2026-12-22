"""Normalizers that turn real seestar_alp ``method_sync`` replies into flat, predictable fields.

The firmware answers ``method_sync`` calls with ``{"result": ..., "code": 0, ...}`` envelopes and nests the
useful values (e.g. ``pi_status.battery_capacity``, ``mount.close``). These helpers hide that so tools,
the watchdog, and preflight never silently read a missing top-level key.
"""

from __future__ import annotations

import math
from typing import Any

_BATTERY_KEYS = ("battery_pct", "battery_capacity")
_FOCUS_KEYS = ("focus_pos", "position")


def _is_num(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(float(v))


def _find_key(obj: Any, keys: tuple[str, ...], depth: int = 5) -> float | None:
    if depth < 0:
        return None
    if isinstance(obj, dict):
        for k in keys:
            if k in obj and _is_num(obj[k]):
                return float(obj[k])
        for v in obj.values():
            hit = _find_key(v, keys, depth - 1)
            if hit is not None:
                return hit
    elif isinstance(obj, list):
        for v in obj[:8]:
            hit = _find_key(v, keys, depth - 1)
            if hit is not None:
                return hit
    return None


def extract_battery(state: Any) -> float | None:
    """Battery percentage from a flat or nested device-state reply, or None if unavailable."""
    return _find_key(state, _BATTERY_KEYS)


def extract_parked(state: Any) -> bool | None:
    """Determine whether the mount is parked/closed from flat or nested device-state replies."""
    if not isinstance(state, dict):
        return None
    for k in ("parked", "at_park"):
        if isinstance(state.get(k), bool):
            return state[k]
    result = state.get("result", state)
    if isinstance(result, dict):
        for k in ("parked", "at_park"):
            if isinstance(result.get(k), bool):
                return result[k]
        mount = result.get("mount")
        if isinstance(mount, dict) and isinstance(mount.get("close"), bool):
            return mount["close"]
    raw = state.get("raw")
    if isinstance(raw, dict):
        return extract_parked(raw)
    return None


def extract_focus(res: Any) -> int | None:
    """Focuser step from any of the reply shapes we may see, or None if it cannot be determined."""
    hit = _find_key(res, _FOCUS_KEYS)
    if hit is not None:
        return int(hit)
    val = res.get("value") if isinstance(res, dict) else res
    if _is_num(val):
        return int(val)
    if isinstance(val, dict):
        inner = val.get("result", val.get("step"))
        if _is_num(inner):
            return int(inner)
        if isinstance(inner, dict):
            for k in ("step", "position"):
                if _is_num(inner.get(k)):
                    return int(inner[k])
    return None


def firmware_error(value: Any) -> str | None:
    """Return a firmware error string if a ``method_sync`` reply reports a non-zero code."""
    if isinstance(value, dict):
        code = value.get("code")
        if isinstance(code, int) and not isinstance(code, bool) and code != 0:
            return str(value.get("error") or value.get("result") or f"firmware code {code}")
    return None


def normalize_device_state(value: Any, *, rtt_ms: float = 0.0) -> dict[str, Any]:
    """Flatten a ``get_device_state`` reply into the fields the rest of v2 relies on."""
    result = value.get("result", value) if isinstance(value, dict) else {}
    parked = extract_parked(result)
    out: dict[str, Any] = {
        "battery_pct": extract_battery(result),
        "focus_pos": None,
        "parked": bool(parked) if parked is not None else False,
        "rtt_ms": rtt_ms,
        "raw": value,
    }
    if isinstance(result, dict):
        focuser = result.get("focuser")
        if isinstance(focuser, dict):
            for k in ("step", "position", "focus_pos"):
                if _is_num(focuser.get(k)):
                    out["focus_pos"] = int(focuser[k])
                    break
    return out
