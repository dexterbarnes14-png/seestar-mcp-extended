"""Thread-safe atomic JSON state store (safe indoor default; callers can never mutate cached dicts)."""

from __future__ import annotations

import copy
import json
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from seestar_v2.config.settings import Settings


class StateStore:
    """Persists observer config, focus presets, calibration, and environment flags atomically."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._path: Path = settings.state_path
        self._lock = threading.RLock()
        self._cached_mtime_ns: int | None = None
        self._cached_data: dict[str, Any] | None = None

    def _default(self) -> dict[str, Any]:
        obs = self._settings.observer
        return {
            "observer": {
                "lat": obs.lat,
                "lon": obs.lon,
                "elevation_m": obs.elevation_m,
                "timezone": obs.timezone,
                "configured": obs.configured,
            },
            "location_label": obs.location_label,
            "is_indoors": True,  # safe-by-default: dew heater stays locked OFF until explicitly set outdoors
            "focus_presets": {},
            "dual_camera_offset": {"dx": 0.0, "dy": 0.0, "rotation_deg": 0.0, "calibrated": False},
            "solar_keepout_deg": self._settings.solar_keepout_deg,
            "min_alt_deg": self._settings.min_alt_deg,
            "updated_utc": datetime.now(UTC).isoformat(),
        }

    def load(self) -> dict[str, Any]:
        with self._lock:
            if not self._path.exists():
                self._cached_mtime_ns = None
                self._cached_data = None
                return self._default()
            try:
                mtime_ns = self._path.stat().st_mtime_ns
                if self._cached_data is not None and self._cached_mtime_ns == mtime_ns:
                    return copy.deepcopy(self._cached_data)
                base = self._default()
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    return base
                for k, v in base.items():
                    if k not in raw:
                        raw[k] = v
                    elif isinstance(v, dict) and isinstance(raw[k], dict):
                        for sk, sv in v.items():
                            raw[k].setdefault(sk, sv)
                self._cached_mtime_ns = mtime_ns
                self._cached_data = copy.deepcopy(raw)
                return raw
            except (OSError, json.JSONDecodeError):
                return self._default()

    def save(self, data: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            data = copy.deepcopy(data)
            data["updated_utc"] = datetime.now(UTC).isoformat()
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_name(f"{self._path.stem}.{uuid.uuid4().hex[:8]}.tmp")
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            tmp.replace(self._path)
            try:
                self._cached_mtime_ns = self._path.stat().st_mtime_ns
            except OSError:
                self._cached_mtime_ns = None
            self._cached_data = copy.deepcopy(data)
            return data

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            cur = self.load()
            for k, v in patch.items():
                if isinstance(v, dict) and isinstance(cur.get(k), dict):
                    merged = dict(cur[k])
                    merged.update(v)
                    cur[k] = merged
                else:
                    cur[k] = v
            return self.save(cur)
