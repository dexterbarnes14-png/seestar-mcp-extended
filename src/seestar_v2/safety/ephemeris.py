"""Solar/coordinate math for safety keep-out checks and alt/az <-> RA/Dec conversion."""

from __future__ import annotations

import math
from datetime import UTC, datetime


def _is_real(v: object) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(float(v))


def _norm_ra(hours: float) -> float | None:
    """Accept RA in [0, 24]; 24.0 wraps to 0.0. Anything else (negative, >24, NaN) is invalid."""
    if not math.isfinite(hours) or hours < 0.0 or hours > 24.0:
        return None
    return hours % 24.0


def parse_ra_hours(ra: str | float) -> float | None:
    """Parse RA given as decimal hours or sexagesimal ('05h35m17s', '5:35:17'); None if invalid."""
    if isinstance(ra, bool):
        return None
    if isinstance(ra, int | float):
        return _norm_ra(float(ra))
    s = str(ra).strip().lower().replace("h", ":").replace("m", ":").replace("s", "")
    parts = [p for p in s.split(":") if p.strip()]
    if not parts or len(parts) > 3:
        return None
    try:
        vals = [float(p) for p in parts]
    except ValueError:
        return None
    if any(not math.isfinite(v) or v < 0.0 for v in vals):
        return None
    if len(vals) >= 2 and vals[1] >= 60.0:
        return None
    if len(vals) == 3 and vals[2] >= 60.0:
        return None
    if len(vals) == 1:
        hours = vals[0]
    elif len(vals) == 2:
        hours = vals[0] + vals[1] / 60.0
    else:
        hours = vals[0] + vals[1] / 60.0 + vals[2] / 3600.0
    return _norm_ra(hours)


def parse_dec_deg(dec: str | float) -> float | None:
    """Parse Dec given as decimal degrees or sexagesimal ('-05d23m28s'); None if invalid or |Dec| > 90."""
    if isinstance(dec, bool):
        return None
    if isinstance(dec, int | float):
        v = float(dec)
        return v if math.isfinite(v) and abs(v) <= 90.0 else None
    s = (
        str(dec)
        .strip()
        .lower()
        .replace("d", ":")
        .replace("°", ":")
        .replace("m", ":")
        .replace("'", ":")
        .replace("s", "")
        .replace('"', "")
    )
    sign = -1.0 if s.startswith("-") else 1.0
    s = s.lstrip("+-")
    parts = [p for p in s.split(":") if p.strip()]
    if not parts or len(parts) > 3:
        return None
    try:
        vals = [float(p) for p in parts]
    except ValueError:
        return None
    if any(not math.isfinite(v) or v < 0.0 for v in vals):
        return None
    if len(vals) >= 2 and vals[1] >= 60.0:
        return None
    if len(vals) == 3 and vals[2] >= 60.0:
        return None
    if len(vals) == 1:
        deg = vals[0]
    elif len(vals) == 2:
        deg = vals[0] + vals[1] / 60.0
    else:
        deg = vals[0] + vals[1] / 60.0 + vals[2] / 3600.0
    v = sign * deg
    return v if math.isfinite(v) and abs(v) <= 90.0 else None


def approx_sun_radec(dt_utc: datetime | None = None) -> tuple[float, float]:
    """Low-precision solar RA (hours) and Dec (deg) sufficient for keep-out checks."""
    dt = dt_utc or datetime.now(UTC)
    n = (dt - datetime(2000, 1, 1, 12, 0, tzinfo=UTC)).total_seconds() / 86_400.0
    mean_lon = (280.460 + 0.9856474 * n) % 360.0
    g = math.radians((357.528 + 0.9856003 * n) % 360.0)
    lam = math.radians(mean_lon + 1.915 * math.sin(g) + 0.020 * math.sin(2.0 * g))
    eps = math.radians(23.439 - 0.0000004 * n)
    ra_rad = math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam))
    dec_rad = math.asin(math.sin(eps) * math.sin(lam))
    return (math.degrees(ra_rad) % 360.0) / 15.0, math.degrees(dec_rad)


def angular_separation_deg(ra1_h: float, dec1_d: float, ra2_h: float, dec2_d: float) -> float:
    a1, d1 = math.radians(ra1_h * 15.0), math.radians(dec1_d)
    a2, d2 = math.radians(ra2_h * 15.0), math.radians(dec2_d)
    cos_sep = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(a1 - a2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_sep))))


def gmst_deg(dt_utc: datetime | None = None) -> float:
    """Greenwich Mean Sidereal Time in degrees."""
    dt = dt_utc or datetime.now(UTC)
    d = (dt - datetime(2000, 1, 1, 12, 0, tzinfo=UTC)).total_seconds() / 86_400.0
    return (280.46061837 + 360.98564736629 * d) % 360.0


def radec_to_altaz(
    ra_hours: float,
    dec_deg: float,
    lat_deg: float,
    lon_deg: float,
    dt_utc: datetime | None = None,
) -> tuple[float, float]:
    """Return (altitude_deg, azimuth_deg) with azimuth measured from North through East."""
    lst = (gmst_deg(dt_utc) + lon_deg) % 360.0
    ha = math.radians(lst - ra_hours * 15.0)
    dec, lat = math.radians(dec_deg), math.radians(lat_deg)
    sin_alt = math.sin(dec) * math.sin(lat) + math.cos(dec) * math.cos(lat) * math.cos(ha)
    alt = math.asin(max(-1.0, min(1.0, sin_alt)))
    y = -math.cos(dec) * math.sin(ha)
    x = math.sin(dec) * math.cos(lat) - math.cos(dec) * math.cos(ha) * math.sin(lat)
    az = math.atan2(y, x) % (2.0 * math.pi)
    return math.degrees(alt), math.degrees(az)


def altaz_to_radec(
    alt_deg: float,
    az_deg: float,
    lat_deg: float,
    lon_deg: float,
    dt_utc: datetime | None = None,
) -> tuple[float, float]:
    """Inverse of ``radec_to_altaz``: return (ra_hours, dec_deg) for a local alt/az (az N=0, E=90)."""
    alt, az, lat = math.radians(alt_deg), math.radians(az_deg), math.radians(lat_deg)
    sin_dec = math.sin(alt) * math.sin(lat) + math.cos(alt) * math.cos(lat) * math.cos(az)
    dec = math.asin(max(-1.0, min(1.0, sin_dec)))
    ha = math.atan2(
        -math.sin(az) * math.cos(alt) * math.cos(lat),
        math.sin(alt) - math.sin(lat) * math.sin(dec),
    )
    lst = (gmst_deg(dt_utc) + lon_deg) % 360.0
    ra_deg = (lst - math.degrees(ha)) % 360.0
    return ra_deg / 15.0, math.degrees(dec)


def bearing_elevation_distance(
    obs_lat: float,
    obs_lon: float,
    obs_alt_m: float,
    tgt_lat: float,
    tgt_lon: float,
    tgt_alt_m: float,
) -> tuple[float, float, float]:
    """Return (azimuth_deg, elevation_deg, slant_distance_km) from observer to a terrestrial/airborne target."""
    earth_r_m = 6_371_000.0
    lat1, lon1 = math.radians(obs_lat), math.radians(obs_lon)
    lat2, lon2 = math.radians(tgt_lat), math.radians(tgt_lon)
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    horiz_m = earth_r_m * c
    y = math.sin(dlon) * math.cos(lat2)
    x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    az_deg = (math.degrees(math.atan2(y, x)) + 360.0) % 360.0
    drop_m = (horiz_m**2) / (2.0 * earth_r_m)
    d_alt = (tgt_alt_m - obs_alt_m) - drop_m
    el_deg = math.degrees(math.atan2(d_alt, max(1.0, horiz_m)))
    slant_km = math.hypot(horiz_m, d_alt) / 1000.0
    return az_deg, el_deg, slant_km
