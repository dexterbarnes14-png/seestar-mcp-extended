"""DJI-grade ActiveTrack engine: 2D Kalman filter, RTT lead prediction, occlusion coasting & smooth ramping."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from seestar_v2.vision.tracker import SUBJECT_PROFILES, choose_lens_handoff


@dataclass
class Kalman2D:
    """Lightweight constant-velocity 2D Kalman filter (x, y, vx, vy) in normalized frame coords."""

    x: float = 0.5
    y: float = 0.5
    vx: float = 0.0
    vy: float = 0.0
    alpha: float = 0.65  # position measurement gain
    beta: float = 0.12   # velocity measurement gain (damped vs sensor noise)
    initialized: bool = False

    def reset(self, x: float = 0.5, y: float = 0.5) -> None:
        self.x, self.y, self.vx, self.vy = x, y, 0.0, 0.0
        self.initialized = True

    def predict(self, dt: float) -> tuple[float, float]:
        dt = max(0.001, min(1.0, dt))
        self.x = max(-0.5, min(1.5, self.x + self.vx * dt))
        self.y = max(-0.5, min(1.5, self.y + self.vy * dt))
        return self.x, self.y

    def update(self, meas_x: float, meas_y: float, dt: float) -> tuple[float, float, float, float]:
        dt = max(0.01, min(1.0, dt))
        if not self.initialized:
            self.reset(meas_x, meas_y)
            return self.x, self.y, self.vx, self.vy
        self.predict(dt)
        rx = meas_x - self.x
        ry = meas_y - self.y
        self.x += self.alpha * rx
        self.y += self.alpha * ry
        self.vx += (self.beta / dt) * rx
        self.vy += (self.beta / dt) * ry
        # Gentle velocity clamp to suppress single-frame glitches
        self.vx = max(-3.0, min(3.0, self.vx))
        self.vy = max(-3.0, min(3.0, self.vy))
        return self.x, self.y, self.vx, self.vy


@dataclass
class TrackDecision:
    state: str                 # locked | coasting | holding
    active_camera: str
    switch_to: str | None
    speed: int
    angle_deg: int
    pred_center_norm: list[float]
    velocity_norm_s: list[float]
    lost_elapsed_s: float


@dataclass
class DJIActiveTracker:
    """Smooth, resilient ActiveTrack controller inspired by DJI drones."""

    subject_type: str = "auto"
    active_camera: str = "wide"
    started_in_wide: bool = True
    switch_threshold: float = 2.0
    max_accel_per_step: int = 280
    kf: Kalman2D = field(default_factory=Kalman2D)
    last_speed: int = 0
    last_angle: int = 0
    lost_elapsed_s: float = 0.0
    state: str = "holding"
    frames_locked: int = 0
    frames_coasted: int = 0
    camera_switches: int = 0

    def _ramp_speed(self, target_speed: int) -> int:
        """Limit sudden speed spikes so slews feel cinematic instead of jerky."""
        if target_speed == 0:
            self.last_speed = 0
            return 0
        delta = target_speed - self.last_speed
        if abs(delta) > self.max_accel_per_step:
            target_speed = self.last_speed + (self.max_accel_per_step if delta > 0 else -self.max_accel_per_step)
        self.last_speed = max(0, min(1440, int(target_speed)))
        return self.last_speed

    def step(
        self,
        *,
        detected: bool,
        meas_cx: float = 0.5,
        meas_cy: float = 0.5,
        dt: float = 0.066,
        rtt_ms: float = 80.0,
        zoom_level: float = 1.0,
    ) -> TrackDecision:
        """Advance tracker by one frame and return smooth, RTT-compensated pan + lens decision."""
        if not (math.isfinite(dt) and dt > 0):
            dt = 0.066
        if not math.isfinite(rtt_ms):
            rtt_ms = 0.0
        if not math.isfinite(zoom_level) or zoom_level < 1.0:
            zoom_level = 1.0
        if not (math.isfinite(meas_cx) and math.isfinite(meas_cy)):
            detected = False
            meas_cx, meas_cy = self.kf.x, self.kf.y

        prof = SUBJECT_PROFILES.get(self.subject_type.lower(), SUBJECT_PROFILES["auto"])
        handoff = choose_lens_handoff(
            self.active_camera,
            zoom_level,
            switch_threshold=self.switch_threshold,
            started_in_wide=self.started_in_wide,
        )
        if handoff.switch_to is not None:
            self.active_camera = handoff.active_camera
            self.camera_switches += 1
            # Re-center Kalman state cleanly on new lens FOV
            self.kf.reset(0.5, 0.5)
            self.last_speed = 0

        lead_s = max(0.0, min(0.5, rtt_ms / 1000.0))

        if detected:
            self.lost_elapsed_s = 0.0
            self.frames_locked += 1
            self.state = "locked"
            fx, fy, vx, vy = self.kf.update(meas_cx, meas_cy, dt)
        else:
            self.lost_elapsed_s += max(0.01, dt)
            if self.lost_elapsed_s <= prof["lookahead_s"] and self.kf.initialized:
                self.state = "coasting"
                self.frames_coasted += 1
                self.kf.vx *= 0.94
                self.kf.vy *= 0.94
                fx, fy = self.kf.predict(dt)
                vx, vy = self.kf.vx, self.kf.vy
            else:
                # Hold exact position where the subject disappeared behind an obstacle
                self.state = "holding"
                self.last_speed = 0
                return TrackDecision(
                    state="holding",
                    active_camera=self.active_camera,
                    switch_to=handoff.switch_to,
                    speed=0,
                    angle_deg=self.last_angle,
                    pred_center_norm=[round(self.kf.x, 3), round(self.kf.y, 3)],
                    velocity_norm_s=[0.0, 0.0],
                    lost_elapsed_s=round(self.lost_elapsed_s, 2),
                )

        # Predict ahead by RTT so the mount aims where the subject IS when the command arrives
        pred_x = fx + vx * lead_s
        pred_y = fy + vy * lead_s
        dx = pred_x - 0.5
        dy = pred_y - 0.5
        dist = math.hypot(dx, dy)

        if dist < prof["deadband"]:
            speed = self._ramp_speed(0)
            angle = self.last_angle
        else:
            raw_speed = int(round(min(prof["max_speed"], max(1.0, dist * prof["max_speed"] * 2.4 * prof["gain"]))))
            if self.state == "coasting":
                raw_speed = min(raw_speed, 650)
            speed = self._ramp_speed(raw_speed)
            angle = int(round(math.degrees(math.atan2(-dy, dx)))) % 360
            self.last_angle = angle

        return TrackDecision(
            state=self.state,
            active_camera=self.active_camera,
            switch_to=handoff.switch_to,
            speed=speed,
            angle_deg=angle,
            pred_center_norm=[round(pred_x, 3), round(pred_y, 3)],
            velocity_norm_s=[round(vx, 3), round(vy, 3)],
            lost_elapsed_s=round(self.lost_elapsed_s, 2),
        )
