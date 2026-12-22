"""Structured error codes and response envelopes for AI-friendly recovery."""

from __future__ import annotations

from enum import StrEnum
from typing import Any


class ErrorCode(StrEnum):
    NEEDS_CONFIRM = "NEEDS_CONFIRM"
    SOLAR_BLOCKED = "SOLAR_BLOCKED"
    DEW_LOCKED_INDOORS = "DEW_LOCKED_INDOORS"
    INVALID_INPUT = "INVALID_INPUT"
    DEVICE_OFFLINE = "DEVICE_OFFLINE"
    DEVICE_ERROR = "DEVICE_ERROR"
    HORIZON_BLOCKED = "HORIZON_BLOCKED"
    ZENITH_HOLE = "ZENITH_HOLE"
    NOT_FOUND = "NOT_FOUND"
    TIMEOUT = "TIMEOUT"
    DEPENDENCY_MISSING = "DEPENDENCY_MISSING"


def ok(data: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"ok": True}
    if data:
        out.update(data)
    out.update(kwargs)
    return out


def err(
    code: ErrorCode | str,
    message: str,
    *,
    retryable: bool = False,
    hint: str = "",
    **extra: Any,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": False,
        "code": str(code),
        "error": message,
        "retryable": retryable,
    }
    if hint:
        out["hint"] = hint
    if code == ErrorCode.NEEDS_CONFIRM:
        out["requires_confirmation"] = True
    out.update(extra)
    return out
