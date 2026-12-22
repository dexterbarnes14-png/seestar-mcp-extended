"""Centralized configuration for seestar-mcp-v2 (zero hardcoded personal data)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class ObserverConfig:
    lat: float = 0.0
    lon: float = 0.0
    elevation_m: float = 0.0
    timezone: str = "UTC"
    location_label: str = "default"
    configured: bool = False


@dataclass
class Settings:
    # Endpoints
    alpaca_host: str = "localhost"
    alpaca_port: int = 5555
    imaging_port: int = 7556
    base_url_override: str = ""
    imaging_url_override: str = ""
    telescope_id: int = 1
    driver_mode: str = "alpaca"  # "alpaca" | "mock"

    # Storage paths
    data_dir: Path = field(default_factory=lambda: Path.home() / ".seestar_mcp_v2")
    media_dir: Path = field(default_factory=lambda: Path.home() / "SeestarMedia")

    # Safety & watchdog defaults
    solar_keepout_deg: float = 15.0
    min_alt_deg: float = 20.0
    zenith_limit_deg: float = 80.0
    low_battery_park_pct: int = 15
    disconnect_park_s: float = 90.0
    offline_cooldown_s: float = 15.0
    request_timeout_s: float = 12.0

    # Live imaging & hardware calibration
    frame_source: str = "auto"  # "auto" (MJPEG /vid then snapshot.jpg) | "vid" | "snapshot"
    rtsp_url: str = ""  # optional direct low-latency UDP RTSP (e.g. rtsp://<ip>:4554/stream)
    frame_timeout_s: float = 2.5
    view_switch_settle_s: float = 2.0
    angle_offset_deg: float = 0.0
    heater_power_pct: int = 90

    # Bounds
    min_gain: int = 0
    max_gain: int = 400
    min_stack_ms: int = 100
    max_stack_ms: int = 60_000
    min_cont_ms: int = 1
    max_cont_ms: int = 60_000
    max_focus_delta: int = 2000

    observer: ObserverConfig = field(default_factory=ObserverConfig)

    @property
    def base_url(self) -> str:
        if self.base_url_override:
            return self.base_url_override.rstrip("/")
        return f"http://{self.alpaca_host}:{self.alpaca_port}"

    @property
    def imaging_url(self) -> str:
        if self.imaging_url_override:
            return self.imaging_url_override.rstrip("/")
        return f"http://{self.alpaca_host}:{self.imaging_port}"

    @property
    def state_path(self) -> Path:
        return self.data_dir / "state.json"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def horizon_mask_path(self) -> Path:
        return self.data_dir / "horizon_mask.json"

    @property
    def unsorted_dir(self) -> Path:
        return self.media_dir / "unsorted"


def load_settings() -> Settings:
    """Build Settings from environment variables (with safe generic defaults)."""
    data_dir = Path(os.environ.get("SEESTAR_V2_DATA_DIR", str(Path.home() / ".seestar_mcp_v2")))
    media_dir = Path(os.environ.get("SEESTAR_V2_MEDIA_DIR", str(Path.home() / "SeestarMedia")))
    lat_raw = os.environ.get("SEESTAR_LAT", "")
    lon_raw = os.environ.get("SEESTAR_LON", "")

    return Settings(
        alpaca_host=os.environ.get("SSALP_HOST", "localhost"),
        alpaca_port=_env_int("SSALP_PORT", 5555),
        imaging_port=_env_int("SSALP_IMAGING_PORT", 7556),
        base_url_override=os.environ.get("SEESTAR_BASE_URL", ""),
        imaging_url_override=os.environ.get("SEESTAR_IMAGING_URL", ""),
        telescope_id=_env_int("SEESTAR_DEVICE_ID", 1),
        driver_mode=os.environ.get("SEESTAR_DRIVER", "alpaca").strip().lower(),
        data_dir=data_dir,
        media_dir=media_dir,
        solar_keepout_deg=_env_float("SEESTAR_SOLAR_KEEPOUT_DEG", 15.0),
        min_alt_deg=_env_float("SEESTAR_MIN_ALT_DEG", 20.0),
        zenith_limit_deg=_env_float("SEESTAR_ZENITH_LIMIT_DEG", 80.0),
        low_battery_park_pct=_env_int("SEESTAR_LOW_BATTERY_PCT", 15),
        disconnect_park_s=_env_float("SEESTAR_DISCONNECT_PARK_S", 90.0),
        request_timeout_s=_env_float("SEESTAR_REQUEST_TIMEOUT_S", 12.0),
        frame_source=os.environ.get("SEESTAR_FRAME_SOURCE", "auto").strip().lower() or "auto",
        rtsp_url=os.environ.get("SEESTAR_RTSP_URL", "").strip(),
        frame_timeout_s=_env_float("SEESTAR_FRAME_TIMEOUT_S", 2.5),
        view_switch_settle_s=_env_float("SEESTAR_VIEW_SETTLE_S", 2.0),
        angle_offset_deg=_env_float("SEESTAR_ANGLE_OFFSET_DEG", 0.0),
        heater_power_pct=max(0, min(100, _env_int("SEESTAR_HEATER_PCT", 90))),
        observer=ObserverConfig(
            lat=_env_float("SEESTAR_LAT", 0.0),
            lon=_env_float("SEESTAR_LON", 0.0),
            elevation_m=_env_float("SEESTAR_ELEV_M", 0.0),
            timezone=os.environ.get("SEESTAR_TZ", "UTC"),
            location_label=os.environ.get("SEESTAR_LOCATION_LABEL", "default"),
            configured=bool(lat_raw and lon_raw) or _env_bool("SEESTAR_OBSERVER_CONFIGURED", False),
        ),
    )
