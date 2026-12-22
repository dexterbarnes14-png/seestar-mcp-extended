"""Optional external (gitignored) personal profile loader with automatic date-based location switching."""

from __future__ import annotations

import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from seestar_v2.config.settings import Settings
from seestar_v2.core.state import StateStore


def apply_external_profile(
    profile_path: Path,
    state: StateStore,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Load an optional external JSON profile (never hardcoded in core) and apply date-based location switches.

    Honors ``media_dir`` when ``SEESTAR_V2_MEDIA_DIR`` was not explicitly set, and avoids clobbering
    manual ``set_environment`` location overrides on restart unless an ``auto_switch`` date transition fires.
    """
    if not profile_path.exists():
        return {"applied": False, "reason": "profile_not_found"}
    try:
        prof = json.loads(profile_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"applied": False, "reason": str(exc)}
    if not isinstance(prof, dict):
        return {"applied": False, "reason": "profile_must_be_object"}

    if settings is not None and prof.get("media_dir") and not os.environ.get("SEESTAR_V2_MEDIA_DIR"):
        settings.media_dir = Path(str(prof["media_dir"]))

    cur = state.load()
    patch: dict[str, Any] = {}
    if "pet_name" in prof:
        patch["pet_name"] = str(prof["pet_name"])

    switch = prof.get("auto_switch")
    locations = prof.get("locations", {})
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    chosen_key = str(prof.get("default_location", ""))
    switch_date = ""
    switch_triggered = False
    if isinstance(switch, dict):
        switch_date = str(switch.get("date", "9999-99-99"))
        if today >= switch_date:
            chosen_key = str(switch.get("target_location", chosen_key))
            switch_triggered = cur.get("last_profile_switch_date") != switch_date

    # Apply location on first-time config, or when an auto_switch date transition fires
    obs_configured = bool(cur.get("observer", {}).get("configured", False))
    manual_override = bool(cur.get("manual_location_override", False))
    should_apply_loc = (not obs_configured) or switch_triggered or (not manual_override)

    if should_apply_loc and chosen_key and isinstance(locations, dict) and chosen_key in locations:
        loc = locations[chosen_key]
        if not isinstance(loc, dict):
            return {"applied": False, "reason": "invalid_location_entry"}
        try:
            lat = float(loc["lat"])
            lon = float(loc["lon"])
            elev = float(loc.get("elevation_m", 0.0))
        except (KeyError, TypeError, ValueError):
            return {"applied": False, "reason": "invalid_location_data"}
        if not (math.isfinite(lat) and math.isfinite(lon) and math.isfinite(elev)) or not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
            return {"applied": False, "reason": "location_out_of_range"}
        patch["location_label"] = chosen_key
        patch["observer"] = {
            "lat": lat,
            "lon": lon,
            "elevation_m": elev,
            "timezone": str(loc.get("timezone", "UTC")),
            "configured": True,
        }
        if switch_triggered:
            patch["last_profile_switch_date"] = switch_date
            patch["manual_location_override"] = False

    if patch:
        state.update(patch)
    return {
        "applied": bool(patch),
        "location_label": patch.get("location_label", cur.get("location_label", chosen_key)),
        "media_dir": str(settings.media_dir) if settings is not None else None,
        "date_utc": today,
    }
