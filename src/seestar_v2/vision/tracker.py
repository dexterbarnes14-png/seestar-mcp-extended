"""Latency-compensated (RTT lead-prediction) ActiveTrack core with hysteresis wide <-> tele handoff."""

from __future__ import annotations

import math
from dataclasses import dataclass

SUBJECT_PROFILES: dict[str, dict[str, float]] = {
    "auto": {"gain": 1.0, "deadband": 0.05, "lookahead_s": 3.0, "max_speed": 900.0},
    "human": {"gain": 1.0, "deadband": 0.05, "lookahead_s": 3.5, "max_speed": 800.0},
    "dog": {"gain": 1.35, "deadband": 0.04, "lookahead_s": 2.5, "max_speed": 1200.0},
    "bird": {"gain": 1.45, "deadband": 0.035, "lookahead_s": 2.0, "max_speed": 1440.0},
    "plane": {"gain": 1.15, "deadband": 0.03, "lookahead_s": 4.0, "max_speed": 1100.0},
}


@dataclass
class LensSwitchDecision:
    active_camera: str
    switch_to: str | None


def choose_lens_handoff(
    active_camera: str,
    zoom_level: float,
    *,
    switch_threshold: float = 2.0,
    hysteresis: float = 0.2,
    started_in_wide: bool = True,
) -> LensSwitchDecision:
    """Switch wide -> tele past threshold, and back tele -> wide with hysteresis."""
    if switch_threshold <= 0.0:
        return LensSwitchDecision(active_camera=active_camera, switch_to=None)
    if active_camera == "wide" and zoom_level > switch_threshold:
        return LensSwitchDecision(active_camera="tele", switch_to="tele")
    down = max(1.0, switch_threshold - hysteresis)
    if active_camera == "tele" and started_in_wide and zoom_level <= down:
        return LensSwitchDecision(active_camera="wide", switch_to="wide")
    return LensSwitchDecision(active_camera=active_camera, switch_to=None)


def compute_lead_pan_command(
    cx_norm: float,
    cy_norm: float,
    vx_norm_s: float,
    vy_norm_s: float,
    *,
    rtt_ms: float = 0.0,
    subject_type: str = "auto",
) -> tuple[int, int]:
    """Predict target position at ``t + RTT`` and return ``(speed_1_1440, angle_0_359)``."""
    if not all(
        isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(float(v))
        for v in (cx_norm, cy_norm, vx_norm_s, vy_norm_s, rtt_ms)
    ):
        return 0, 0
    prof = SUBJECT_PROFILES.get(subject_type.lower(), SUBJECT_PROFILES["auto"])
    lead_s = max(0.0, min(0.5, float(rtt_ms) / 1000.0))
    pred_x = float(cx_norm) + float(vx_norm_s) * lead_s
    pred_y = float(cy_norm) + float(vy_norm_s) * lead_s
    dx = pred_x - 0.5
    dy = pred_y - 0.5
    dist = math.hypot(dx, dy)
    if not math.isfinite(dist) or dist < prof["deadband"]:
        return 0, 0
    speed = int(round(min(prof["max_speed"], max(1.0, dist * prof["max_speed"] * 2.2 * prof["gain"]))))
    angle = int(round(math.degrees(math.atan2(-dy, dx)))) % 360
    return speed, angle
