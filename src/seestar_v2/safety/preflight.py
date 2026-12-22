"""Single go/no-go preflight() health check before starting a session."""

from __future__ import annotations

from typing import Any

from seestar_v2.config.settings import Settings
from seestar_v2.core.state import StateStore
from seestar_v2.driver.normalize import extract_battery
from seestar_v2.driver.protocol import ScopeDriver
from seestar_v2.safety.ephemeris import approx_sun_radec
from seestar_v2.safety.errors import ok


def _check(name: str, status: str, detail: str) -> dict[str, str]:
    return {"name": name, "status": status, "detail": detail}


async def run_preflight(
    settings: Settings,
    state: StateStore,
    driver: ScopeDriver,
) -> dict[str, Any]:
    """Return a clean green/yellow/red checklist before observing."""
    checks: list[dict[str, str]] = []
    st = state.load()
    obs = st.get("observer", {})

    # 1. Observer config
    if obs.get("configured"):
        checks.append(_check("observer_location", "green", f"{obs.get('lat')}, {obs.get('lon')} ({st.get('location_label')})"))
    else:
        checks.append(_check("observer_location", "yellow", "Using default (0.0, 0.0) — set observer coordinates first."))

    # 2. Indoor flag
    is_indoors = bool(st.get("is_indoors", False))
    checks.append(
        _check(
            "environment",
            "yellow" if is_indoors else "green",
            "Marked INDOORS (dew heater locked OFF)." if is_indoors else "Marked OUTDOORS (dew heater allowed).",
        )
    )

    # 3. Horizon mask
    if settings.horizon_mask_path.exists():
        checks.append(_check("horizon_mask", "green", f"Found {settings.horizon_mask_path.name}"))
    else:
        checks.append(_check("horizon_mask", "yellow", "No horizon_mask.json yet — run daytime horizon map."))

    # 4. Focus presets
    presets = st.get("focus_presets", {})
    if presets:
        checks.append(_check("focus_presets", "green", f"{len(presets)} saved preset(s): {', '.join(sorted(presets))}"))
    else:
        checks.append(_check("focus_presets", "yellow", "No focus presets saved yet."))

    # 5. Live device state & battery
    dev = await driver.get_state()
    if dev.get("ok"):
        rtt = float(dev.get("rtt_ms", driver.last_rtt_ms) or driver.last_rtt_ms)
        checks.append(_check("device_link", "green" if rtt < 250 else "yellow", f"{driver.name} online (RTT {rtt:.1f} ms)"))
        batt = extract_battery(dev)
        if batt is None:
            checks.append(_check("battery", "yellow", "Battery level not reported by device state."))
        elif batt <= settings.low_battery_park_pct:
            checks.append(_check("battery", "red", f"Low battery: {batt:.0f}% (auto-park threshold {settings.low_battery_park_pct}%)"))
        elif batt <= 30:
            checks.append(_check("battery", "yellow", f"Battery moderate: {batt:.0f}%"))
        else:
            checks.append(_check("battery", "green", f"Battery healthy: {batt:.0f}%"))
    else:
        checks.append(_check("device_link", "red", f"Device unreachable: {dev.get('error')}"))

    # 6. Solar position reference
    sun_ra, sun_dec = approx_sun_radec()
    checks.append(_check("solar_ephemeris", "green", f"Sun approx RA {sun_ra:.2f}h, Dec {sun_dec:.2f}° (keep-out {settings.solar_keepout_deg:.0f}°)"))

    statuses = {c["status"] for c in checks}
    overall = "red" if "red" in statuses else ("yellow" if "yellow" in statuses else "green")
    return ok(overall=overall, ready=overall != "red", checks=checks)
