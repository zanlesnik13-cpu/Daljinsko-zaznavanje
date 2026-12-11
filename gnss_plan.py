"""Geodetic GNSS Mission Planning Engine (Orbits + Copernicus DEM 30 m + Sentinel-2 10 m Obstacles).

Computes 24-hour multi-constellation GNSS satellite visibility (GPS, Galileo, GLONASS)
and strict topocentric ENU Dilution of Precision (HDOP, VDOP, PDOP, GDOP) combining:
1. Live CelesTrak TLE ephemerides via ``skyfield`` (cached 6 hours) with an automatic
   built-in Walker nominal constellation propagator fallback when offline.
2. 360° (72 × 5° azimuth sectors) terrain horizon obstruction mask derived from
   Copernicus DEM 30 m (``cop-dem-glo-30`` on Planetary Computer STAC) in ``EPSG:3794``.
3. Local vegetation canopy & building obstruction mask derived from the latest clear
   10 m Sentinel-2 L2A scene (NDVI ≥ 0.50 forest; NDBI > 0.05 & NDVI < 0.20 built-up)
   within 150 m of the GNSS station in ``EPSG:3794``.
"""

from __future__ import annotations

import gc
import json
import math
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import odc.stac
import pandas as pd
import planetary_computer
import pystac_client
import requests
import rioxarray  # noqa: F401
import xarray as xr

from analize import apply_cloud_mask, compute_index
from geodezija_crs import (
    CRS_D96TM,
    EPSG_D96TM,
    EPSG_WGS84,
    bbox_from_point_wgs84,
    get_best_metric_crs,
    is_in_slovenia,
    transform_coords,
)
from stac_loader import (
    SENSOR_LANDSAT,
    SENSOR_S2,
    STAC_API_URL,
    load_scene,
    search_scenes,
    stretch_natural_rgb_uint8,
)

# ---------------------------------------------------------------------------
# Constants: 4 GNSS Constellations, CelesTrak Endpoints & Colors
# ---------------------------------------------------------------------------
CONSTELLATIONS: tuple[str, ...] = ("GPS", "GLONASS", "Galileo", "BeiDou")

CELESTRAK_BASE_URL: str = "https://celestrak.org/NORAD/elements/gp.php"
CELESTRAK_TLE_URLS: dict[str, str] = {
    "GPS": f"{CELESTRAK_BASE_URL}?GROUP=gps-ops&FORMAT=tle",
    "GLONASS": f"{CELESTRAK_BASE_URL}?GROUP=glo-ops&FORMAT=tle",
    "Galileo": f"{CELESTRAK_BASE_URL}?GROUP=galileo&FORMAT=tle",
    "BeiDou": f"{CELESTRAK_BASE_URL}?GROUP=beidou&FORMAT=tle",
}

CONSTELLATION_COLORS: dict[str, str] = {
    "GPS": "#2563EB",      # Blue
    "GLONASS": "#DC2626",  # Red
    "Galileo": "#D97706",  # Amber / Gold
    "BeiDou": "#059669",   # Emerald Green
}

CONSTELLATION_PREFIX: dict[str, str] = {
    "GPS": "G",
    "GLONASS": "R",
    "Galileo": "E",
    "BeiDou": "C",
}

TLE_CACHE_TTL_SEC: int = 43_200  # 12 hours
TLE_CACHE_FILE: Path = Path(__file__).resolve().parent / "data" / "gnss_tle_cache.json"

N_AZ_SECTORS: int = 72
SECTOR_WIDTH_DEG: float = 5.0
AZ_SECTOR_CENTERS_DEG: np.ndarray = (np.arange(N_AZ_SECTORS, dtype=np.float64) + 0.5) * SECTOR_WIDTH_DEG

# WGS84 ellipsoid parameters for exact ECEF / ENU transforms
_WGS84_A: float = 6_378_137.0
_WGS84_F: float = 1.0 / 298.257223563
_WGS84_E2: float = _WGS84_F * (2.0 - _WGS84_F)


# ---------------------------------------------------------------------------
# 1. CelesTrak TLE Fetcher (12 h Memory + Local File Cache) + SGP4 Propagator
# ---------------------------------------------------------------------------
def _parse_tle_epoch_utc(line1: str) -> datetime | None:
    """Parse exact UTC epoch timestamp from TLE line 1 columns 19–32 (``YYDDD.DDDDDDDD``)."""
    try:
        tok = str(line1 or "")[18:32].strip()
        if len(tok) < 5:
            return None
        yy = int(tok[:2])
        year = 2000 + yy if yy < 57 else 1900 + yy
        day_of_year = float(tok[2:])
        return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=day_of_year - 1.0)
    except Exception:
        return None


def _parse_tle_text(text: str, constellation: str) -> list[dict[str, str]]:
    """Parse 3-line TLE text into ``[{'prn', 'sat_name', 'line1', 'line2', 'epoch_utc'}, ...]``."""
    lines = [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]
    entries: list[dict[str, str]] = []
    prefix = CONSTELLATION_PREFIX.get(constellation, "S")
    idx = 0
    sat_num = 1
    while idx + 2 < len(lines):
        name_ln = lines[idx]
        l1 = lines[idx + 1]
        l2 = lines[idx + 2]
        if l1.startswith("1 ") and l2.startswith("2 "):
            short = f"{prefix}{sat_num:02d}"
            upper_name = name_ln.upper()
            prn_pos = upper_name.find("PRN ")
            if prn_pos >= 0:
                digits = "".join(ch for ch in upper_name[prn_pos + 4 : prn_pos + 7] if ch.isdigit())
                if digits:
                    short = f"{prefix}{int(digits):02d}"
            ep_dt = _parse_tle_epoch_utc(l1)
            entries.append(
                {
                    "prn": short,
                    "sat_name": name_ln[:40],
                    "line1": l1,
                    "line2": l2,
                    "epoch_utc": ep_dt.strftime("%Y-%m-%d %H:%M UTC") if ep_dt else "",
                }
            )
            sat_num += 1
            idx += 3
        else:
            idx += 1
    return entries


def _compute_catalog_epoch(tles: dict[str, list[dict[str, str]]]) -> str:
    """Compute the median/latest TLE epoch timestamp formatted as ``YYYY-MM-DD HH:MM UTC``."""
    epoch_ts: list[float] = []
    for sat_list in tles.values():
        for entry in sat_list:
            dt_e = _parse_tle_epoch_utc(entry.get("line1", ""))
            if dt_e is not None:
                epoch_ts.append(dt_e.timestamp())
    if not epoch_ts:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    med_dt = datetime.fromtimestamp(float(np.median(epoch_ts)), tz=timezone.utc)
    return med_dt.strftime("%Y-%m-%d %H:%M UTC")


def _load_local_tle_cache(*, allow_stale: bool = False) -> dict[str, Any] | None:
    """Read cached CelesTrak TLE catalog from ``data/gnss_tle_cache.json``."""
    try:
        if not TLE_CACHE_FILE.exists():
            return None
        payload = json.loads(TLE_CACHE_FILE.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("tles"), dict):
            return None
        fetched_ts = float(payload.get("fetched_epoch_s") or 0.0)
        age_s = datetime.now(timezone.utc).timestamp() - fetched_ts
        if not allow_stale and age_s > TLE_CACHE_TTL_SEC:
            return None
        return payload
    except Exception:
        return None


def _save_local_tle_cache(payload: dict[str, Any]) -> None:
    """Persist fetched CelesTrak TLE catalog to ``data/gnss_tle_cache.json``."""
    try:
        TLE_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        TLE_CACHE_FILE.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def _fetch_gnss_tle_catalog_uncached(
    constellations: tuple[str, ...],
    *,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Fetch live CelesTrak TLEs for all requested constellations with local-file cache fallback."""
    if not force_refresh:
        cached = _load_local_tle_cache(allow_stale=False)
        if cached and all(len(cached.get("tles", {}).get(c) or []) >= 6 for c in constellations):
            tles_sub = {c: list(cached["tles"].get(c) or []) for c in constellations}
            counts = {c: len(tles_sub.get(c) or []) for c in CONSTELLATIONS}
            for c in CONSTELLATIONS:
                if c not in tles_sub:
                    counts[c] = len(cached["tles"].get(c) or [])
            return {
                "tles": tles_sub,
                "source_name": "CelesTrak / NORAD GP TLE (SGP4 · predpomnilnik)",
                "source_name_en": "CelesTrak / NORAD GP TLE (SGP4 · cached)",
                "source_url": CELESTRAK_BASE_URL,
                "source_kind": "celestrak_cache",
                "ephemeris_epoch_utc": str(cached.get("ephemeris_epoch_utc") or _compute_catalog_epoch(tles_sub)),
                "satellite_counts": counts,
                "fetched_at_utc": str(cached.get("fetched_at_utc") or ""),
            }

    fetched: dict[str, list[dict[str, str]]] = {}
    headers = {"User-Agent": "DaljinskoZaznavanje-GNSS-Planner/2.0"}
    for const in CONSTELLATIONS:
        url = CELESTRAK_TLE_URLS.get(const)
        if not url:
            continue
        try:
            resp = requests.get(url, headers=headers, timeout=8)
            resp.raise_for_status()
            parsed = _parse_tle_text(resp.text, const)
            if len(parsed) >= 6:
                fetched[const] = parsed
        except Exception:
            continue

    if fetched:
        now_utc = datetime.now(timezone.utc)
        ep_str = _compute_catalog_epoch(fetched)
        counts = {
            c: (
                len(fetched.get(c) or [])
                if fetched.get(c)
                else int(_WALKER_SPECS[c]["n_planes"] * _WALKER_SPECS[c]["sats_per_plane"])
            )
            for c in CONSTELLATIONS
        }
        cache_obj = {
            "tles": fetched,
            "ephemeris_epoch_utc": ep_str,
            "fetched_at_utc": now_utc.strftime("%Y-%m-%d %H:%M UTC"),
            "fetched_epoch_s": now_utc.timestamp(),
            "satellite_counts": counts,
        }
        _save_local_tle_cache(cache_obj)
        tles_sub = {c: list(fetched.get(c) or []) for c in constellations if fetched.get(c)}
        if tles_sub:
            return {
                "tles": tles_sub,
                "source_name": "CelesTrak / NORAD GP TLE (SGP4)",
                "source_name_en": "CelesTrak / NORAD GP TLE (SGP4)",
                "source_url": CELESTRAK_BASE_URL,
                "source_kind": "celestrak_live",
                "ephemeris_epoch_utc": ep_str,
                "satellite_counts": counts,
                "fetched_at_utc": cache_obj["fetched_at_utc"],
            }

    # Try stale local cache before falling back to nominal Walker
    stale = _load_local_tle_cache(allow_stale=True)
    if stale and stale.get("tles"):
        tles_sub = {c: list(stale["tles"].get(c) or []) for c in constellations if stale["tles"].get(c)}
        if tles_sub:
            counts = {c: len(stale["tles"].get(c) or []) for c in CONSTELLATIONS}
            return {
                "tles": tles_sub,
                "source_name": "CelesTrak / NORAD GP TLE (SGP4 · lokalni arhiv)",
                "source_name_en": "CelesTrak / NORAD GP TLE (SGP4 · local cache)",
                "source_url": CELESTRAK_BASE_URL,
                "source_kind": "celestrak_cache",
                "ephemeris_epoch_utc": str(stale.get("ephemeris_epoch_utc") or _compute_catalog_epoch(tles_sub)),
                "satellite_counts": counts,
                "fetched_at_utc": str(stale.get("fetched_at_utc") or ""),
            }

    # Offline nominal Walker constellation fallback
    nom_counts = {
        c: int(_WALKER_SPECS[c]["n_planes"] * _WALKER_SPECS[c]["sats_per_plane"])
        for c in CONSTELLATIONS
    }
    return {
        "tles": {},
        "source_name": "Nominalna Walker konstelacija (offline rezerva)",
        "source_name_en": "Nominal Walker constellation (offline fallback)",
        "source_url": CELESTRAK_BASE_URL,
        "source_kind": "nominal_walker",
        "ephemeris_epoch_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "satellite_counts": nom_counts,
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }


try:
    import streamlit as _st

    @_st.cache_data(ttl=TLE_CACHE_TTL_SEC, show_spinner=False)
    def _fetch_gnss_tle_catalog_cached(constellations: tuple[str, ...]) -> dict[str, Any]:
        return _fetch_gnss_tle_catalog_uncached(constellations, force_refresh=False)

    def fetch_gnss_tle_catalog(
        constellations: Sequence[str] = CONSTELLATIONS,
        *,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Fetch live CelesTrak GP TLEs (12 h memory + file cache) with provenance metadata."""
        ct = tuple(c for c in constellations if c in CONSTELLATIONS) or CONSTELLATIONS
        if force_refresh:
            _fetch_gnss_tle_catalog_cached.clear()
            return _fetch_gnss_tle_catalog_uncached(ct, force_refresh=True)
        return _fetch_gnss_tle_catalog_cached(ct)

except Exception:

    def fetch_gnss_tle_catalog(
        constellations: Sequence[str] = CONSTELLATIONS,
        *,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Fetch live CelesTrak GP TLEs (file cache) with provenance metadata."""
        ct = tuple(c for c in constellations if c in CONSTELLATIONS) or CONSTELLATIONS
        return _fetch_gnss_tle_catalog_uncached(ct, force_refresh=force_refresh)


def fetch_celestrak_tles(constellations: tuple[str, ...] = CONSTELLATIONS) -> dict[str, list[tuple[str, str, str]]]:
    """Backwards-compatible wrapper returning ``{constellation: [(prn, line1, line2), ...]}``."""
    cat = fetch_gnss_tle_catalog(constellations)
    out: dict[str, list[tuple[str, str, str]]] = {}
    for const, items in (cat.get("tles") or {}).items():
        out[const] = [(it["prn"], it["line1"], it["line2"]) for it in items]
    return out


def _geodetic_to_ecef(lat_deg: float, lon_deg: float, h_m: float) -> np.ndarray:
    """Convert WGS84 geodetic ``(lat, lon, h)`` to ECEF ``[X, Y, Z]`` in meters."""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    n_val = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
    x = (n_val + h_m) * cos_lat * math.cos(lon)
    y = (n_val + h_m) * cos_lat * math.sin(lon)
    z = (n_val * (1.0 - _WGS84_E2) + h_m) * sin_lat
    return np.array([x, y, z], dtype=np.float64)


def _ecef_to_enu_matrix(lat_deg: float, lon_deg: float) -> np.ndarray:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    s_lat, c_lat = math.sin(lat), math.cos(lat)
    s_lon, c_lon = math.sin(lon), math.cos(lon)
    return np.array(
        [
            [-s_lon, c_lon, 0.0],
            [-s_lat * c_lon, -s_lat * s_lon, c_lat],
            [c_lat * c_lon, c_lat * s_lon, s_lat],
        ],
        dtype=np.float64,
    )


def _gmst_rad(dt_utc: datetime) -> float:
    """Compute Greenwich Mean Sidereal Time [radians] from a UTC datetime."""
    j2000 = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    d_days = (dt_utc - j2000).total_seconds() / 86400.0
    gmst_deg = (280.46061837 + 360.98564736629 * d_days) % 360.0
    return math.radians(gmst_deg)


# Nominal Walker constellation orbital parameters (fallback when CelesTrak is unreachable)
_WALKER_SPECS: dict[str, dict[str, Any]] = {
    "GPS": {
        "n_planes": 6,
        "sats_per_plane": 4,
        "a_m": 26_560_000.0,
        "inc_deg": 55.0,
        "period_s": 43_082.0,
        "raan0_deg": 15.0,
        "phase_f": 2,
    },
    "GLONASS": {
        "n_planes": 3,
        "sats_per_plane": 8,
        "a_m": 25_510_000.0,
        "inc_deg": 64.8,
        "period_s": 40_544.0,
        "raan0_deg": 135.0,
        "phase_f": 1,
    },
    "Galileo": {
        "n_planes": 3,
        "sats_per_plane": 8,
        "a_m": 29_600_000.0,
        "inc_deg": 56.0,
        "period_s": 50_681.0,
        "raan0_deg": 77.0,
        "phase_f": 1,
    },
    "BeiDou": {
        "n_planes": 3,
        "sats_per_plane": 8,
        "a_m": 27_906_000.0,
        "inc_deg": 55.0,
        "period_s": 46_399.0,
        "raan0_deg": 45.0,
        "phase_f": 1,
    },
}


def _propagate_nominal_walker(
    constellations: Sequence[str],
    lat_deg: float,
    lon_deg: float,
    h_m: float,
    epochs_utc: Sequence[datetime],
) -> list[list[dict[str, Any]]]:
    """Propagate nominal 24-satellite Walker constellations to exact topocentric (Az, El, Range)."""
    sta_ecef = _geodetic_to_ecef(lat_deg, lon_deg, h_m)
    rot_enu = _ecef_to_enu_matrix(lat_deg, lon_deg)
    j2000 = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

    sats: list[tuple[str, str, float, float, float, float, float]] = []
    for const in constellations:
        spec = _WALKER_SPECS.get(const)
        if not spec:
            continue
        prefix = CONSTELLATION_PREFIX[const]
        n_planes = int(spec["n_planes"])
        n_per = int(spec["sats_per_plane"])
        total_sats = n_planes * n_per
        a_m = float(spec["a_m"])
        inc = math.radians(float(spec["inc_deg"]))
        n_rad_s = 2.0 * math.pi / float(spec["period_s"])
        raan0 = float(spec["raan0_deg"])
        phase_f = int(spec["phase_f"])

        prn_idx = 1
        for p in range(n_planes):
            raan = math.radians((raan0 + p * (360.0 / n_planes)) % 360.0)
            for s in range(n_per):
                u0 = math.radians((s * (360.0 / n_per) + p * phase_f * (360.0 / total_sats)) % 360.0)
                sats.append((f"{prefix}{prn_idx:02d}", const, a_m, inc, raan, u0, n_rad_s))
                prn_idx += 1

    epochs_sats: list[list[dict[str, Any]]] = []
    for dt_utc in epochs_utc:
        t_sec = (dt_utc - j2000).total_seconds()
        gmst = _gmst_rad(dt_utc)
        c_g, s_g = math.cos(gmst), math.sin(gmst)
        epoch_list: list[dict[str, Any]] = []

        for prn, const, a_m, inc, raan, u0, n_rad_s in sats:
            u = u0 + n_rad_s * t_sec
            c_u, s_u = math.cos(u), math.sin(u)
            c_o, s_o = math.cos(raan), math.sin(raan)
            c_i, s_i = math.cos(inc), math.sin(inc)

            x_eci = a_m * (c_o * c_u - s_o * s_u * c_i)
            y_eci = a_m * (s_o * c_u + c_o * s_u * c_i)
            z_eci = a_m * (s_u * s_i)

            x_ecef = c_g * x_eci + s_g * y_eci
            y_ecef = -s_g * x_eci + c_g * y_eci
            z_ecef = z_eci

            dx = np.array([x_ecef, y_ecef, z_ecef], dtype=np.float64) - sta_ecef
            e_val, n_val, u_val = rot_enu @ dx
            horiz = math.hypot(e_val, n_val)
            el_deg = math.degrees(math.atan2(u_val, horiz))
            if el_deg > 0.0:
                az_deg = (math.degrees(math.atan2(e_val, n_val)) + 360.0) % 360.0
                slant_km = float(np.linalg.norm(dx)) / 1000.0
                epoch_list.append(
                    {
                        "prn": prn,
                        "sat_name": f"{const} {prn}",
                        "constellation": const,
                        "az_deg": round(az_deg, 2),
                        "el_deg": round(el_deg, 2),
                        "azimuth_deg": round(az_deg, 2),
                        "elevation_deg": round(el_deg, 2),
                        "slant_range_km": round(slant_km, 1),
                    }
                )
        epochs_sats.append(epoch_list)
    return epochs_sats


def _propagate_sgp4_catalog(
    tle_catalog: dict[str, list[dict[str, str]]],
    constellations: Sequence[str],
    lat_deg: float,
    lon_deg: float,
    h_m: float,
    epochs_utc: Sequence[datetime],
) -> tuple[list[list[dict[str, Any]]], bool]:
    """Propagate CelesTrak TLEs via ``sgp4.api.Satrec`` -> GMST ECEF -> topocentric ENU."""
    from sgp4.api import Satrec, jday

    sta_ecef = _geodetic_to_ecef(lat_deg, lon_deg, h_m)
    rot_enu = _ecef_to_enu_matrix(lat_deg, lon_deg)

    n_ep = len(epochs_utc)
    jd_arr = np.empty(n_ep, dtype=np.float64)
    fr_arr = np.empty(n_ep, dtype=np.float64)
    cg_arr = np.empty(n_ep, dtype=np.float64)
    sg_arr = np.empty(n_ep, dtype=np.float64)
    for i, dt_u in enumerate(epochs_utc):
        jd, fr = jday(dt_u.year, dt_u.month, dt_u.day, dt_u.hour, dt_u.minute, dt_u.second + dt_u.microsecond * 1e-6)
        jd_arr[i] = jd
        fr_arr[i] = fr
        gmst = _gmst_rad(dt_u)
        cg_arr[i] = math.cos(gmst)
        sg_arr[i] = math.sin(gmst)

    epochs_sats: list[list[dict[str, Any]]] = [[] for _ in range(n_ep)]
    used_any = False

    for const in constellations:
        sat_entries = tle_catalog.get(const) or []
        if not sat_entries:
            nom_part = _propagate_nominal_walker([const], lat_deg, lon_deg, h_m, epochs_utc)
            for idx, part in enumerate(nom_part):
                epochs_sats[idx].extend(part)
            continue

        const_propagated = 0
        for entry in sat_entries:
            try:
                sat = Satrec.twoline2rv(entry["line1"], entry["line2"])
                errs, r_teme_km, _v_teme = sat.sgp4_array(jd_arr, fr_arr)
                r_m = np.asarray(r_teme_km, dtype=np.float64) * 1000.0
                prn = str(entry.get("prn") or "")
                sat_name = str(entry.get("sat_name") or prn)
                for idx in range(n_ep):
                    if int(errs[idx]) != 0:
                        continue
                    x_eci, y_eci, z_eci = float(r_m[idx, 0]), float(r_m[idx, 1]), float(r_m[idx, 2])
                    if not (math.isfinite(x_eci) and math.isfinite(y_eci) and math.isfinite(z_eci)):
                        continue
                    c_g, s_g = float(cg_arr[idx]), float(sg_arr[idx])
                    x_ecef = c_g * x_eci + s_g * y_eci
                    y_ecef = -s_g * x_eci + c_g * y_eci
                    z_ecef = z_eci

                    dx = np.array([x_ecef, y_ecef, z_ecef], dtype=np.float64) - sta_ecef
                    e_val, n_val, u_val = rot_enu @ dx
                    horiz = math.hypot(e_val, n_val)
                    el_v = math.degrees(math.atan2(u_val, horiz))
                    if math.isfinite(el_v) and el_v > 0.0:
                        az_v = (math.degrees(math.atan2(e_val, n_val)) + 360.0) % 360.0
                        slant_km = float(np.linalg.norm(dx)) / 1000.0
                        epochs_sats[idx].append(
                            {
                                "prn": prn,
                                "sat_name": sat_name,
                                "constellation": const,
                                "az_deg": round(az_v, 2),
                                "el_deg": round(el_v, 2),
                                "azimuth_deg": round(az_v, 2),
                                "elevation_deg": round(el_v, 2),
                                "slant_range_km": round(slant_km, 1),
                            }
                        )
                        const_propagated += 1
                        used_any = True
            except Exception:
                continue

        if const_propagated == 0:
            nom_part = _propagate_nominal_walker([const], lat_deg, lon_deg, h_m, epochs_utc)
            for idx, part in enumerate(nom_part):
                epochs_sats[idx].extend(part)

    return epochs_sats, used_any


def propagate_gnss_constellations(
    constellations: Sequence[str],
    lat_deg: float,
    lon_deg: float,
    h_m: float,
    epochs_utc: Sequence[datetime],
    *,
    use_live_tle: bool = True,
    force_refresh_tle: bool = False,
    tle_catalog: dict[str, Any] | None = None,
) -> tuple[list[list[dict[str, Any]]], str]:
    """Propagate GNSS orbits across ``epochs_utc`` using live CelesTrak TLEs (SGP4) or Walker fallback.

    Returns ``(epochs_sats, orbit_source)`` where ``orbit_source`` is ``"celestrak_tle"``
    or ``"nominal_walker"``.
    """
    const_tuple = tuple(c for c in constellations if c in CONSTELLATIONS)
    if not const_tuple:
        const_tuple = CONSTELLATIONS

    if use_live_tle:
        try:
            cat = tle_catalog if isinstance(tle_catalog, dict) else fetch_gnss_tle_catalog(const_tuple, force_refresh=force_refresh_tle)
            tle_dict = cat.get("tles") or {}
            if tle_dict:
                epochs_sats, used_any = _propagate_sgp4_catalog(
                    tle_dict, const_tuple, lat_deg, lon_deg, h_m, epochs_utc
                )
                if used_any and any(len(ep) > 0 for ep in epochs_sats):
                    return epochs_sats, "celestrak_tle"
        except Exception:
            pass

    return _propagate_nominal_walker(const_tuple, lat_deg, lon_deg, h_m, epochs_utc), "nominal_walker"


# ---------------------------------------------------------------------------
# 2. 360° Geodetic Horizon Obstruction Mask (Copernicus DEM 30 m + Sentinel-2 10 m)
# ---------------------------------------------------------------------------
def compute_horizon_mask_from_dem_array(
    dem_arr: np.ndarray,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    station_e: float,
    station_n: float,
    *,
    ant_height_m: float = 2.0,
    station_elev_m: float | None = None,
    min_dist_m: float = 30.0,
    max_dist_m: float = 2500.0,
) -> tuple[np.ndarray, float]:
    """Compute a 72-sector (5° azimuth) terrain obstruction mask from a metric DEM grid."""
    mask_deg = np.zeros(N_AZ_SECTORS, dtype=np.float64)
    vals = np.asarray(dem_arr, dtype=np.float64)
    xv = np.asarray(x_coords, dtype=np.float64)
    yv = np.asarray(y_coords, dtype=np.float64)

    if vals.size == 0 or xv.size == 0 or yv.size == 0:
        return mask_deg, float(station_elev_m or 300.0)

    # Station ground elevation from nearest finite pixel
    if station_elev_m is None:
        ix = int(np.argmin(np.abs(xv - station_e)))
        iy = int(np.argmin(np.abs(yv - station_n)))
        h0 = float(vals[iy, ix])
        if not math.isfinite(h0):
            finite_vals = vals[np.isfinite(vals)]
            h0 = float(np.median(finite_vals)) if finite_vals.size else 300.0
    else:
        h0 = float(station_elev_m)

    xx, yy = np.meshgrid(xv, yv)
    de = xx - float(station_e)
    dn = yy - float(station_n)
    dist = np.hypot(de, dn)

    valid = np.isfinite(vals) & (dist >= float(min_dist_m)) & (dist <= float(max_dist_m))
    if not np.any(valid):
        return mask_deg, h0

    dh = vals[valid] - (h0 + float(ant_height_m))
    el_deg = np.degrees(np.arctan2(dh, dist[valid]))
    az_deg = (np.degrees(np.arctan2(de[valid], dn[valid])) + 360.0) % 360.0
    sectors = (az_deg // SECTOR_WIDTH_DEG).astype(np.int32) % N_AZ_SECTORS

    pos = el_deg > 0.0
    if np.any(pos):
        np.maximum.at(mask_deg, sectors[pos], el_deg[pos])
    return np.clip(mask_deg, 0.0, 89.0), h0


OSM_LC_SOURCE_LABEL: str = "OSM stavbe (5 m) + ESA WorldCover 10 m (gozd) + Copernicus DEM"

_OSM_OVERPASS_ENDPOINTS: tuple[str, ...] = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.openstreetmap.fr/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)

_OSM_TYPE_HEIGHT_MAP: dict[str, float] = {
    # Small low outbuildings
    "garage": 3.5,
    "garages": 3.5,
    "shed": 3.5,
    "hut": 3.5,
    "carport": 3.5,
    "roof": 3.5,
    "cabin": 3.5,
    "kiosk": 3.5,
    "greenhouse": 3.5,
    "allotment_house": 3.5,
    # Low-rise residential houses
    "house": 8.5,
    "detached": 8.5,
    "semidetached_house": 8.5,
    "terrace": 8.5,
    "residential": 8.5,
    "bungalow": 8.5,
    "farm": 8.5,
    "static_caravan": 8.5,
    # Mid/larger multi-story, commercial, public buildings
    "apartments": 12.5,
    "commercial": 12.5,
    "industrial": 12.5,
    "school": 12.5,
    "university": 12.5,
    "college": 12.5,
    "hospital": 12.5,
    "office": 12.5,
    "retail": 12.5,
    "warehouse": 12.5,
    "public": 12.5,
    "civic": 12.5,
    "hotel": 12.5,
    "dormitory": 12.5,
    "train_station": 12.5,
    "supermarket": 12.5,
    "manufacture": 12.5,
    # Sports / stadium stands
    "grandstand": 10.0,
    "stadium": 10.0,
    "sports_hall": 10.0,
    "sports_centre": 10.0,
    "pavilion": 10.0,
}


def _parse_osm_building_height(tags: dict[str, Any] | None) -> float:
    """Estimate realistic building height (m) from OSM `height`, `building:levels`, or `building` type tags."""
    if not isinstance(tags, dict):
        return 9.0

    raw_h = tags.get("height")
    if raw_h is not None:
        m_h = re.search(r"[-+]?\d+(?:\.\d+)?", str(raw_h).replace(",", "."))
        if m_h:
            try:
                val_h = float(m_h.group(0))
                if math.isfinite(val_h) and val_h > 0.0:
                    return round(max(3.0, min(60.0, val_h)), 2)
            except (TypeError, ValueError):
                pass

    raw_lvl = tags.get("building:levels")
    if raw_lvl is not None:
        m_lvl = re.search(r"\d+(?:\.\d+)?", str(raw_lvl).replace(",", "."))
        if m_lvl:
            try:
                val_lvl = float(m_lvl.group(0))
                if math.isfinite(val_lvl) and val_lvl > 0.0:
                    return round(max(3.5, min(50.0, val_lvl * 3.2 + 1.5)), 2)
            except (TypeError, ValueError):
                pass

    btype = str(tags.get("building") or "").strip().lower()
    return float(_OSM_TYPE_HEIGHT_MAP.get(btype, 9.0))


def _stitch_osm_segments(segments: list[list[tuple[float, float]]]) -> list[list[tuple[float, float]]]:
    """Assemble closed WGS84 rings from one or more OpenStreetMap way polylines."""
    if not segments:
        return []

    rings: list[list[tuple[float, float]]] = []
    open_paths: list[list[tuple[float, float]]] = []

    def _pt_key(pt: tuple[float, float]) -> tuple[int, int]:
        return (int(round(pt[0] * 1e7)), int(round(pt[1] * 1e7)))

    for seg in segments:
        if len(seg) < 2:
            continue
        if len(seg) >= 3 and _pt_key(seg[0]) == _pt_key(seg[-1]):
            rings.append(seg)
        else:
            open_paths.append(list(seg))

    while open_paths:
        cur = open_paths.pop(0)
        changed = True
        while changed and open_paths:
            changed = False
            start_k = _pt_key(cur[0])
            end_k = _pt_key(cur[-1])
            if len(cur) >= 4 and start_k == end_k:
                break
            for i, cand in enumerate(open_paths):
                cs_k = _pt_key(cand[0])
                ce_k = _pt_key(cand[-1])
                if end_k == cs_k:
                    cur.extend(cand[1:])
                    open_paths.pop(i)
                    changed = True
                    break
                if end_k == ce_k:
                    cur.extend(list(reversed(cand[:-1])))
                    open_paths.pop(i)
                    changed = True
                    break
                if start_k == ce_k:
                    cur = cand[:-1] + cur
                    open_paths.pop(i)
                    changed = True
                    break
                if start_k == cs_k:
                    cur = list(reversed(cand[1:])) + cur
                    open_paths.pop(i)
                    changed = True
                    break
        if len(cur) >= 3:
            if _pt_key(cur[0]) != _pt_key(cur[-1]):
                cur.append(cur[0])
            rings.append(cur)

    return rings


def _parse_osm_tree_height(tags: dict[str, Any] | None, default_m: float = 9.5) -> float:
    """Estimate realistic tree height (m) from OSM ``height`` tag or sensible default."""
    if not isinstance(tags, dict):
        return float(default_m)
    raw_h = tags.get("height") or tags.get("est_height")
    if raw_h is not None:
        m = re.search(r"(\d+(?:[.,]\d+)?)", str(raw_h))
        if m:
            try:
                val = float(m.group(1).replace(",", "."))
                if 2.0 <= val <= 45.0:
                    return val
            except ValueError:
                pass
    return float(default_m)


def _parse_overpass_obstacles(elements: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Extract building footprints, individual trees, and tree rows from Overpass ``out geom`` JSON."""
    buildings: list[dict[str, Any]] = []
    trees: list[dict[str, Any]] = []
    tree_rows: list[dict[str, Any]] = []
    seen_ids: set[tuple[str, int]] = set()

    for el in elements:
        if not isinstance(el, dict):
            continue
        el_type = str(el.get("type") or "")
        el_id = int(el.get("id") or 0)
        tags = el.get("tags") or {}
        if not isinstance(tags, dict):
            continue
        if (el_type, el_id) in seen_ids and el_id != 0:
            continue

        nat = str(tags.get("natural") or "").strip().lower()

        if el_type == "node" and nat == "tree" and "lon" in el and "lat" in el:
            seen_ids.add((el_type, el_id))
            trees.append(
                {
                    "lon": float(el["lon"]),
                    "lat": float(el["lat"]),
                    "height_m": _parse_osm_tree_height(tags, default_m=9.5),
                }
            )
            continue

        if el_type == "way" and nat == "tree_row":
            seen_ids.add((el_type, el_id))
            geom = el.get("geometry") or []
            pts = [
                (float(pt["lon"]), float(pt["lat"]))
                for pt in geom
                if isinstance(pt, dict) and "lon" in pt and "lat" in pt
            ]
            if len(pts) >= 2:
                tree_rows.append(
                    {
                        "coords_4326": pts,
                        "height_m": _parse_osm_tree_height(tags, default_m=11.0),
                    }
                )
            continue

        if "building" not in tags:
            continue
        seen_ids.add((el_type, el_id))

        h_m = _parse_osm_building_height(tags)
        btype = str(tags.get("building") or "yes").strip().lower()

        if el_type == "way":
            geom = el.get("geometry") or []
            pts = [
                (float(pt["lon"]), float(pt["lat"]))
                for pt in geom
                if isinstance(pt, dict) and "lon" in pt and "lat" in pt
            ]
            if len(pts) >= 3:
                if pts[0] != pts[-1]:
                    pts.append(pts[0])
                buildings.append(
                    {
                        "coords_4326": pts,
                        "inner_rings_4326": [],
                        "height_m": h_m,
                        "building_type": btype,
                    }
                )
        elif el_type == "relation":
            outer_segs: list[list[tuple[float, float]]] = []
            inner_segs: list[list[tuple[float, float]]] = []
            for mem in el.get("members") or []:
                if not isinstance(mem, dict) or mem.get("type") != "way":
                    continue
                geom = mem.get("geometry") or []
                pts = [
                    (float(pt["lon"]), float(pt["lat"]))
                    for pt in geom
                    if isinstance(pt, dict) and "lon" in pt and "lat" in pt
                ]
                if len(pts) < 2:
                    continue
                role = str(mem.get("role") or "outer").strip().lower()
                if role == "inner":
                    inner_segs.append(pts)
                else:
                    outer_segs.append(pts)
            outer_rings = _stitch_osm_segments(outer_segs)
            inner_rings = _stitch_osm_segments(inner_segs)
            for idx_r, o_ring in enumerate(outer_rings):
                if len(o_ring) >= 3:
                    buildings.append(
                        {
                            "coords_4326": o_ring,
                            "inner_rings_4326": inner_rings if idx_r == 0 else [],
                            "height_m": h_m,
                            "building_type": btype,
                        }
                    )

    return {"buildings": buildings, "trees": trees, "tree_rows": tree_rows}


def _parse_overpass_buildings(elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Backward-compatible wrapper returning building footprints from Overpass JSON."""
    return _parse_overpass_obstacles(elements)["buildings"]


def _parse_osm_v06_obstacles(elements: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Extract building footprints, individual trees, and tree rows from OSM v0.6 ``map.json``."""
    nodes_by_id: dict[int, tuple[float, float]] = {}
    ways_by_id: dict[int, list[int]] = {}
    way_elems: list[dict[str, Any]] = []
    rel_elems: list[dict[str, Any]] = []
    tree_row_elems: list[dict[str, Any]] = []
    trees: list[dict[str, Any]] = []

    for el in elements:
        if not isinstance(el, dict):
            continue
        et = el.get("type")
        if et == "node" and "id" in el and "lon" in el and "lat" in el:
            lon_v, lat_v = float(el["lon"]), float(el["lat"])
            nodes_by_id[int(el["id"])] = (lon_v, lat_v)
            tags = el.get("tags") or {}
            if isinstance(tags, dict) and str(tags.get("natural") or "").strip().lower() == "tree":
                trees.append(
                    {
                        "lon": lon_v,
                        "lat": lat_v,
                        "height_m": _parse_osm_tree_height(tags, default_m=9.5),
                    }
                )
        elif et == "way" and "id" in el:
            ways_by_id[int(el["id"])] = [int(nid) for nid in (el.get("nodes") or [])]
            tags = el.get("tags") or {}
            if isinstance(tags, dict):
                if "building" in tags:
                    way_elems.append(el)
                elif str(tags.get("natural") or "").strip().lower() == "tree_row":
                    tree_row_elems.append(el)
        elif et == "relation":
            tags = el.get("tags") or {}
            if isinstance(tags, dict) and "building" in tags:
                rel_elems.append(el)

    buildings: list[dict[str, Any]] = []
    for w_el in way_elems:
        tags = w_el.get("tags") or {}
        pts = [nodes_by_id[nid] for nid in ways_by_id.get(int(w_el["id"]), []) if nid in nodes_by_id]
        if len(pts) >= 3:
            if pts[0] != pts[-1]:
                pts.append(pts[0])
            buildings.append(
                {
                    "coords_4326": pts,
                    "inner_rings_4326": [],
                    "height_m": _parse_osm_building_height(tags),
                    "building_type": str(tags.get("building") or "yes").strip().lower(),
                }
            )

    tree_rows: list[dict[str, Any]] = []
    for tr_el in tree_row_elems:
        tags = tr_el.get("tags") or {}
        pts = [nodes_by_id[nid] for nid in ways_by_id.get(int(tr_el["id"]), []) if nid in nodes_by_id]
        if len(pts) >= 2:
            tree_rows.append(
                {
                    "coords_4326": pts,
                    "height_m": _parse_osm_tree_height(tags, default_m=11.0),
                }
            )

    for r_el in rel_elems:
        tags = r_el.get("tags") or {}
        outer_segs: list[list[tuple[float, float]]] = []
        inner_segs: list[list[tuple[float, float]]] = []
        for mem in r_el.get("members") or []:
            if not isinstance(mem, dict) or mem.get("type") != "way":
                continue
            ref_id = int(mem.get("ref") or 0)
            pts = [nodes_by_id[nid] for nid in ways_by_id.get(ref_id, []) if nid in nodes_by_id]
            if len(pts) < 2:
                continue
            role = str(mem.get("role") or "outer").strip().lower()
            if role == "inner":
                inner_segs.append(pts)
            else:
                outer_segs.append(pts)
        outer_rings = _stitch_osm_segments(outer_segs)
        inner_rings = _stitch_osm_segments(inner_segs)
        h_m = _parse_osm_building_height(tags)
        btype = str(tags.get("building") or "yes").strip().lower()
        for idx_r, o_ring in enumerate(outer_rings):
            if len(o_ring) >= 3:
                buildings.append(
                    {
                        "coords_4326": o_ring,
                        "inner_rings_4326": inner_rings if idx_r == 0 else [],
                        "height_m": h_m,
                        "building_type": btype,
                    }
                )

    return {"buildings": buildings, "trees": trees, "tree_rows": tree_rows}


def _parse_osm_v06_buildings(elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Backward-compatible wrapper returning building footprints from OSM v0.6 JSON."""
    return _parse_osm_v06_obstacles(elements)["buildings"]


def _fetch_osm_obstacles_uncached(
    lat: float,
    lon: float,
    radius_m: float = 380.0,
) -> dict[str, Any]:
    """Fetch OSM buildings, individual trees (``natural=tree``), and tree rows (``natural=tree_row``) in one query."""
    lat_f = float(lat)
    lon_f = float(lon)
    r_m = max(100.0, float(radius_m))
    dlat = r_m / 111320.0
    dlon = r_m / max(1000.0, 111320.0 * math.cos(math.radians(lat_f)))
    south = lat_f - dlat
    north = lat_f + dlat
    west = lon_f - dlon
    east = lon_f + dlon

    query = (
        "[out:json][timeout:6];\n"
        "(\n"
        f'  way["building"]({south:.6f},{west:.6f},{north:.6f},{east:.6f});\n'
        f'  relation["building"]({south:.6f},{west:.6f},{north:.6f},{east:.6f});\n'
        f'  node["natural"="tree"]({south:.6f},{west:.6f},{north:.6f},{east:.6f});\n'
        f'  way["natural"="tree_row"]({south:.6f},{west:.6f},{north:.6f},{east:.6f});\n'
        ");\n"
        "out geom;"
    )
    headers = {"User-Agent": "GeoSat-Plan-GNSS/1.0"}

    for ep_url in _OSM_OVERPASS_ENDPOINTS:
        try:
            resp = requests.post(
                ep_url,
                data={"data": query},
                headers=headers,
                timeout=(2.5, 6.0),
            )
            if resp.status_code != 200:
                continue
            data = resp.json()
            if not isinstance(data, dict) or not isinstance(data.get("elements"), list):
                continue
            remark = str(data.get("remark") or "").lower()
            if "runtime error" in remark or "timed out" in remark or "out of memory" in remark:
                continue
            parsed = _parse_overpass_obstacles(data["elements"])
            return {
                "ok": True,
                "buildings": parsed["buildings"],
                "trees": parsed["trees"],
                "tree_rows": parsed["tree_rows"],
                "source": ep_url,
            }
        except Exception:
            continue

    # Secondary fallback: official OSM v0.6 map.json endpoint
    try:
        osm_url = (
            f"https://api.openstreetmap.org/api/0.6/map.json"
            f"?bbox={west:.6f},{south:.6f},{east:.6f},{north:.6f}"
        )
        resp = requests.get(osm_url, headers=headers, timeout=(3.0, 6.0))
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, dict) and isinstance(data.get("elements"), list):
                parsed = _parse_osm_v06_obstacles(data["elements"])
                return {
                    "ok": True,
                    "buildings": parsed["buildings"],
                    "trees": parsed["trees"],
                    "tree_rows": parsed["tree_rows"],
                    "source": "openstreetmap.org/api/0.6",
                }
    except Exception:
        pass

    return {"ok": False, "buildings": [], "trees": [], "tree_rows": [], "source": "unavailable"}


def _fetch_osm_buildings_uncached(lat: float, lon: float, radius_m: float = 380.0) -> dict[str, Any]:
    """Backward-compatible wrapper around ``_fetch_osm_obstacles_uncached``."""
    return _fetch_osm_obstacles_uncached(lat, lon, radius_m=radius_m)


try:
    import streamlit as _st  # type: ignore
except Exception:
    _st = None  # type: ignore

if _st is not None and hasattr(_st, "cache_data"):

    @_st.cache_data(ttl=86400, show_spinner=False)
    def _fetch_osm_obstacles_cached(lat_r: float, lon_r: float, radius_int: int) -> dict[str, Any]:
        return _fetch_osm_obstacles_uncached(lat_r, lon_r, float(radius_int))

else:

    def _fetch_osm_obstacles_cached(lat_r: float, lon_r: float, radius_int: int) -> dict[str, Any]:
        return _fetch_osm_obstacles_uncached(lat_r, lon_r, float(radius_int))


def _fetch_osm_obstacles(lat: float, lon: float, radius_m: float = 380.0) -> dict[str, Any]:
    """Cached wrapper around OSM Overpass buildings + trees + tree_rows fetcher (24 h TTL)."""
    lat_r = round(float(lat), 4)
    lon_r = round(float(lon), 4)
    r_i = int(round(max(100.0, float(radius_m))))
    try:
        return _fetch_osm_obstacles_cached(lat_r, lon_r, r_i)
    except Exception:
        return _fetch_osm_obstacles_uncached(float(lat), float(lon), float(radius_m))


def _fetch_osm_buildings(lat: float, lon: float, radius_m: float = 380.0) -> dict[str, Any]:
    """Backward-compatible wrapper returning OSM buildings + trees + tree_rows."""
    return _fetch_osm_obstacles(lat, lon, radius_m=radius_m)


def _rasterize_osm_buildings_5m(
    buildings: list[dict[str, Any]],
    sta_e: float,
    sta_n: float,
    target_epsg: str,
    *,
    radius_m: float = 350.0,
    res_m: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[Any, float]]]:
    """Transform OSM building footprints into ``target_epsg`` and rasterize heights onto a ``5 m`` local grid."""
    from pyproj import Transformer
    from shapely.geometry import MultiPolygon, Polygon

    r_f = float(radius_m)
    res_f = max(1.0, float(res_m))
    x_5m = np.arange(float(sta_e) - r_f, float(sta_e) + r_f + 1e-6, res_f, dtype=np.float64)
    y_5m = np.arange(float(sta_n) + r_f, float(sta_n) - r_f - 1e-6, -res_f, dtype=np.float64)
    bldg_h_5m = np.zeros((y_5m.size, x_5m.size), dtype=np.float32)
    polys_metric: list[tuple[Any, float]] = []

    if not buildings or x_5m.size == 0 or y_5m.size == 0:
        return x_5m, y_5m, bldg_h_5m, polys_metric

    tr = Transformer.from_crs(EPSG_WGS84, target_epsg, always_xy=True)

    def _ring_to_metric(ring: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
        if len(ring) < 3:
            return []
        lons = [pt[0] for pt in ring]
        lats = [pt[1] for pt in ring]
        xs, ys = tr.transform(lons, lats)
        return [(float(x), float(y)) for x, y in zip(xs, ys)]

    for b in buildings:
        coords_4326 = b.get("coords_4326") or []
        outer_m = _ring_to_metric(coords_4326)
        if len(outer_m) < 3:
            continue
        holes_m = [
            hr
            for hr in (_ring_to_metric(ir) for ir in (b.get("inner_rings_4326") or []))
            if len(hr) >= 3
        ]
        try:
            poly = Polygon(outer_m, holes_m)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty:
                continue
            h_val = float(b.get("height_m") or 9.0)
            if isinstance(poly, MultiPolygon):
                for sub_p in poly.geoms:
                    if not sub_p.is_empty and float(sub_p.area) >= 4.0:
                        polys_metric.append((sub_p, h_val))
            elif float(poly.area) >= 4.0:
                polys_metric.append((poly, h_val))
        except Exception:
            continue

    if not polys_metric:
        return x_5m, y_5m, bldg_h_5m, polys_metric

    polys_sorted = sorted(polys_metric, key=lambda item: float(item[1]))
    shapes_main = [(poly, float(h_v)) for poly, h_v in polys_sorted if float(poly.area) >= 40.0]
    shapes_small = [(poly, float(h_v)) for poly, h_v in polys_sorted if float(poly.area) < 40.0]

    try:
        from rasterio.enums import MergeAlg
        from rasterio.features import rasterize
        from rasterio.transform import from_origin

        transform = from_origin(
            float(x_5m[0]) - 0.5 * res_f,
            float(y_5m[0]) + 0.5 * res_f,
            res_f,
            res_f,
        )
        out_shape = (int(y_5m.size), int(x_5m.size))
        if shapes_main:
            bldg_h_5m = rasterize(
                shapes_main,
                out_shape=out_shape,
                transform=transform,
                fill=0.0,
                all_touched=False,
                dtype=np.float32,
                merge_alg=MergeAlg.replace,
            )
        if shapes_small:
            small_h = rasterize(
                shapes_small,
                out_shape=out_shape,
                transform=transform,
                fill=0.0,
                all_touched=True,
                dtype=np.float32,
                merge_alg=MergeAlg.replace,
            )
            bldg_h_5m = np.maximum(bldg_h_5m, small_h)
    except Exception:
        from matplotlib.path import Path as MplPath

        xx, yy = np.meshgrid(x_5m, y_5m)
        for poly, h_v in polys_sorted:
            minx, miny, maxx, maxy = poly.bounds
            col_m = (x_5m >= minx - res_f) & (x_5m <= maxx + res_f)
            row_m = (y_5m >= miny - res_f) & (y_5m <= maxy + res_f)
            if not np.any(col_m) or not np.any(row_m):
                continue
            r_idx = np.flatnonzero(row_m)
            c_idx = np.flatnonzero(col_m)
            sub_x = xx[np.ix_(r_idx, c_idx)]
            sub_y = yy[np.ix_(r_idx, c_idx)]
            pts = np.column_stack([sub_x.ravel(), sub_y.ravel()])
            inside = MplPath(np.asarray(poly.exterior.coords)[:, :2]).contains_points(pts)
            for hole in poly.interiors:
                inside &= ~MplPath(np.asarray(hole.coords)[:, :2]).contains_points(pts)
            inside_2d = inside.reshape(sub_x.shape)
            sub_view = bldg_h_5m[np.ix_(r_idx, c_idx)]
            sub_view[inside_2d] = np.float32(h_v)

    return x_5m, y_5m, bldg_h_5m, polys_metric


def _rasterize_osm_trees_5m(
    trees: list[dict[str, Any]] | None,
    tree_rows: list[dict[str, Any]] | None,
    x_5m: np.ndarray,
    y_5m: np.ndarray,
    target_epsg: str,
    *,
    tree_radius_m: float = 3.5,
    tree_row_buffer_m: float = 4.0,
) -> np.ndarray:
    """Rasterize OSM ``natural=tree`` nodes (~3.5 m radius) and ``natural=tree_row`` ways (~4 m strip) onto ``5 m`` grid."""
    tree_h_5m = np.zeros((int(y_5m.size), int(x_5m.size)), dtype=np.float32)
    if (not trees and not tree_rows) or x_5m.size == 0 or y_5m.size == 0:
        return tree_h_5m

    from pyproj import Transformer
    from shapely.geometry import LineString, Point

    tr = Transformer.from_crs(EPSG_WGS84, target_epsg, always_xy=True)
    shapes_list: list[tuple[Any, float]] = []

    if trees:
        lons = [float(t["lon"]) for t in trees if "lon" in t and "lat" in t]
        lats = [float(t["lat"]) for t in trees if "lon" in t and "lat" in t]
        hs = [float(t.get("height_m") or 9.5) for t in trees if "lon" in t and "lat" in t]
        if lons:
            xs, ys = tr.transform(lons, lats)
            for x_v, y_v, h_v in zip(xs, ys, hs):
                try:
                    shapes_list.append((Point(float(x_v), float(y_v)).buffer(float(tree_radius_m), resolution=6), float(h_v)))
                except Exception:
                    continue

    if tree_rows:
        for row in tree_rows:
            coords = row.get("coords_4326") or []
            if len(coords) < 2:
                continue
            try:
                lons = [float(pt[0]) for pt in coords]
                lats = [float(pt[1]) for pt in coords]
                xs, ys = tr.transform(lons, lats)
                line = LineString(list(zip(xs, ys)))
                if not line.is_empty:
                    buf = line.buffer(float(tree_row_buffer_m), cap_style=1, join_style=1)
                    if not buf.is_empty:
                        shapes_list.append((buf, float(row.get("height_m") or 11.0)))
            except Exception:
                continue

    if not shapes_list:
        return tree_h_5m

    shapes_sorted = sorted(shapes_list, key=lambda item: float(item[1]))
    res_x = abs(float(x_5m[1] - x_5m[0])) if x_5m.size > 1 else 5.0
    res_y = abs(float(y_5m[1] - y_5m[0])) if y_5m.size > 1 else 5.0
    try:
        from rasterio.enums import MergeAlg
        from rasterio.features import rasterize
        from rasterio.transform import from_origin

        transform = from_origin(
            float(x_5m[0]) - 0.5 * res_x,
            float(y_5m[0]) + 0.5 * res_y,
            res_x,
            res_y,
        )
        tree_h_5m = rasterize(
            shapes_sorted,
            out_shape=(int(y_5m.size), int(x_5m.size)),
            transform=transform,
            fill=0.0,
            all_touched=True,
            dtype=np.float32,
            merge_alg=MergeAlg.replace,
        )
    except Exception:
        xx, yy = np.meshgrid(x_5m, y_5m)
        for geom, h_v in shapes_sorted:
            minx, miny, maxx, maxy = geom.bounds
            col_m = (x_5m >= minx - res_x) & (x_5m <= maxx + res_x)
            row_m = (y_5m >= miny - res_y) & (y_5m <= maxy + res_y)
            if not np.any(col_m) or not np.any(row_m):
                continue
            r_idx = np.flatnonzero(row_m)
            c_idx = np.flatnonzero(col_m)
            sub_x = xx[np.ix_(r_idx, c_idx)]
            sub_y = yy[np.ix_(r_idx, c_idx)]
            cx, cy = geom.centroid.x, geom.centroid.y
            rad = max(float(tree_radius_m), float(tree_row_buffer_m), 0.5 * math.hypot(maxx - minx, maxy - miny))
            inside = np.hypot(sub_x - cx, sub_y - cy) <= rad
            sub_view = tree_h_5m[np.ix_(r_idx, c_idx)]
            sub_view[inside] = np.maximum(sub_view[inside], np.float32(h_v))

    return tree_h_5m


def compute_dynamic_change_detection(
    ndvi_arr: np.ndarray,
    ndbi_arr: np.ndarray,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    station_e: float,
    station_n: float,
    *,
    osm_bldg_h_arr: np.ndarray | None = None,
    osm_tree_h_arr: np.ndarray | None = None,
    meta_canopy_h_arr: np.ndarray | None = None,
    worldcover_arr: np.ndarray | None = None,
    scene_date: str | None = None,
    osm_available: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Cross-check static canopy/OSM layers against latest Sentinel-2 NDVI & NDBI on the local grid.

    Returns ``(cleared_canopy_mask, new_building_mask, summary_dict)``:
    - ``cleared_canopy_mask``: static canopy (Meta/WRI >= 3 m or WorldCover 10) that is NOT an OSM building
      and now shows bare ground/asphalt in Sentinel-2 (`NDVI < 0.22` in Apr–Oct growing season, or
      `NDVI < 0.12` year-round).
    - ``new_building_mask``: strong impervious/built-up signal (`NDBI > 0.12` & `NDVI < 0.18`) outside
      existing OSM buildings where Meta canopy < 2.0 m.
    """
    ndvi = np.asarray(ndvi_arr, dtype=np.float32)
    ndbi = np.asarray(ndbi_arr, dtype=np.float32)
    shape = ndvi.shape

    osm_bldg = (
        np.asarray(osm_bldg_h_arr, dtype=np.float32)
        if (osm_bldg_h_arr is not None and np.asarray(osm_bldg_h_arr).shape == shape)
        else np.zeros(shape, dtype=np.float32)
    )
    meta_h = (
        np.asarray(meta_canopy_h_arr, dtype=np.float32)
        if (meta_canopy_h_arr is not None and np.asarray(meta_canopy_h_arr).shape == shape)
        else np.zeros(shape, dtype=np.float32)
    )
    has_meta = bool(meta_canopy_h_arr is not None and np.asarray(meta_canopy_h_arr).shape == shape)
    has_osm_trees = bool(
        osm_tree_h_arr is not None
        and np.asarray(osm_tree_h_arr).shape == shape
        and np.any(np.asarray(osm_tree_h_arr) > 0.0)
    )
    wc = (
        np.asarray(worldcover_arr)
        if (worldcover_arr is not None and np.asarray(worldcover_arr).shape == shape)
        else None
    )

    is_growing_season = False
    if scene_date:
        try:
            m_month = int(str(scene_date).strip().split("-")[1])
            is_growing_season = 4 <= m_month <= 10
        except Exception:
            is_growing_season = False

    ndvi_thresh = 0.22 if is_growing_season else 0.12
    is_osm_bldg = np.isfinite(osm_bldg) & (osm_bldg > 0.0)

    static_canopy = np.isfinite(meta_h) & (meta_h >= 3.0)
    if wc is not None:
        static_canopy = static_canopy | (wc == 10)

    cleared_canopy_mask = (
        static_canopy
        & (~is_osm_bldg)
        & np.isfinite(ndvi)
        & (ndvi < np.float32(ndvi_thresh))
    )

    new_building_mask = (
        np.isfinite(ndbi)
        & np.isfinite(ndvi)
        & (ndbi > np.float32(0.12))
        & (ndvi < np.float32(0.18))
        & (~is_osm_bldg)
        & (~(np.isfinite(meta_h) & (meta_h >= 2.0)))
    )

    xv = np.asarray(x_coords, dtype=np.float64)
    yv = np.asarray(y_coords, dtype=np.float64)
    dx_m = abs(float(np.median(np.diff(xv)))) if xv.size > 1 else 5.0
    dy_m = abs(float(np.median(np.diff(yv)))) if yv.size > 1 else 5.0
    cell_area_m2 = max(1.0, dx_m * dy_m)

    if xv.size == shape[1] and yv.size == shape[0]:
        xx, yy = np.meshgrid(xv, yv)
        near_mask = np.hypot(xx - float(station_e), yy - float(station_n)) <= 100.0
    else:
        near_mask = np.ones(shape, dtype=bool)

    cleared_total_m2 = round(float(np.sum(cleared_canopy_mask)) * cell_area_m2, 1)
    cleared_near_m2 = round(float(np.sum(cleared_canopy_mask & near_mask)) * cell_area_m2, 1)
    new_bldg_total_m2 = round(float(np.sum(new_building_mask)) * cell_area_m2, 1)
    new_bldg_near_m2 = round(float(np.sum(new_building_mask & near_mask)) * cell_area_m2, 1)

    canopy_source = "Meta/WRI 1m + OSM + WorldCover" if has_meta else "OSM + WorldCover"
    has_notable_change = (cleared_near_m2 >= 150.0) or (new_bldg_near_m2 >= 150.0)

    warn_parts_sl: list[str] = []
    warn_parts_en: list[str] = []
    if cleared_near_m2 >= 150.0:
        warn_parts_sl.append(
            f"zaznan verjeten posek/čiščenje dreves (~{cleared_near_m2:.0f} m² znotraj ±100 m; višina krošenj dinamično znižana na 0 m)"
        )
        warn_parts_en.append(
            f"probable recent tree clearing (~{cleared_near_m2:.0f} m² within ±100 m; canopy height dynamically discounted to 0 m)"
        )
    if new_bldg_near_m2 >= 150.0:
        warn_parts_sl.append(
            f"zaznana možna novogradnja/utrjena površina izven OSM (~{new_bldg_near_m2:.0f} m² znotraj ±100 m)"
        )
        warn_parts_en.append(
            f"probable new built-up/impervious surface outside OSM (~{new_bldg_near_m2:.0f} m² within ±100 m)"
        )

    date_sfx = f" (Sentinel-2: {scene_date})" if scene_date else ""
    warning_sl = (
        f"Dinamična detekcija sprememb{date_sfx}: " + "; ".join(warn_parts_sl) + "."
        if warn_parts_sl
        else ""
    )
    warning_en = (
        f"Dynamic change detection{date_sfx}: " + "; ".join(warn_parts_en) + "."
        if warn_parts_en
        else ""
    )

    src_sl_parts: list[str] = []
    src_en_parts: list[str] = []
    if osm_available:
        src_sl_parts.append("OSM stavbe & drevesa (5 m)" if has_osm_trees else "OSM stavbe (5 m)")
        src_en_parts.append("OSM buildings & trees (5 m)" if has_osm_trees else "OSM buildings (5 m)")
    if has_meta:
        src_sl_parts.append("Meta/WRI Canopy 1 m")
        src_en_parts.append("Meta/WRI Canopy 1 m")
    if wc is not None:
        src_sl_parts.append("ESA WorldCover 10 m")
        src_en_parts.append("ESA WorldCover 10 m")
    src_sl_parts.append("Sentinel-2 dinamični filter")
    src_en_parts.append("Sentinel-2 dynamic filter")
    src_sl_parts.append("Copernicus DEM")
    src_en_parts.append("Copernicus DEM")

    summary: dict[str, Any] = {
        "canopy_source": canopy_source,
        "meta_canopy_available": has_meta,
        "osm_trees_present": has_osm_trees,
        "cleared_canopy_m2": cleared_total_m2,
        "cleared_canopy_near_m2": cleared_near_m2,
        "new_builtup_candidate_m2": new_bldg_total_m2,
        "new_builtup_near_m2": new_bldg_near_m2,
        "s2_ref_date": scene_date,
        "growing_season": is_growing_season,
        "has_notable_change": has_notable_change,
        "warning_sl": warning_sl,
        "warning_en": warning_en,
        "model_caption_sl": "Model ovir: " + " + ".join(src_sl_parts),
        "model_caption_en": "Obstacle model: " + " + ".join(src_en_parts),
    }
    return cleared_canopy_mask, new_building_mask, summary


def compute_lidar_dynamic_fusion(
    lidar_data: dict[str, Any],
    *,
    osm_bldg_h_2m: np.ndarray | None = None,
    osm_tree_h_2m: np.ndarray | None = None,
    osm_polys_metric: list[tuple[Any, float]] | None = None,
    ndvi_2m: np.ndarray | None = None,
    ndbi_2m: np.ndarray | None = None,
    station_e: float = 0.0,
    station_n: float = 0.0,
    scene_date: str | None = None,
    dynamic_update: bool = True,
) -> dict[str, Any]:
    """Fuse GURS 2 m LiDAR (nDSM, Class 6 buildings, Class 3–5 veg) with live OSM + Sentinel-2 change detection.

    Detects:
    - ``new_building_mask``: live OSM building polygons inside ``valid_mask`` whose interior 85th-percentile
      ``lidar_nDSM < 2.2 m`` (eliminates 1–2 m edge misalignment & out-of-tile false positives; injects live OSM height).
    - ``cleared_canopy_mask``: LiDAR vegetation ``>= 3.0 m`` (not OSM building) where latest Sentinel-2
      shows bare ground (``NDVI < 0.22`` in Apr–Oct or ``< 0.12`` year-round) -> discounted to ``0.0 m``.
    - ``demolished_building_mask``: LiDAR Class 6 building ``>= 3.0 m`` with no OSM building and
      strong vegetation regrowth (``NDVI > 0.45``) -> discounted to ``0.0 m``.
    """
    from lidar_gurs import build_change_overlay_png

    ndsm = np.asarray(lidar_data["ndsm_grid"], dtype=np.float32)
    bldg_l = np.asarray(lidar_data.get("lidar_building_grid", np.zeros_like(ndsm)), dtype=np.float32)
    veg_l = np.asarray(lidar_data.get("lidar_veg_grid", np.zeros_like(ndsm)), dtype=np.float32)
    xv = np.asarray(lidar_data["x_coords"], dtype=np.float64)
    yv = np.asarray(lidar_data["y_coords"], dtype=np.float64)
    shape = ndsm.shape

    raw_valid = lidar_data.get("valid_mask")
    lidar_valid = (
        np.asarray(raw_valid, dtype=bool)
        if (raw_valid is not None and np.asarray(raw_valid).shape == shape)
        else np.ones(shape, dtype=bool)
    )

    osm_bldg = (
        np.asarray(osm_bldg_h_2m, dtype=np.float32)
        if (osm_bldg_h_2m is not None and np.asarray(osm_bldg_h_2m).shape == shape)
        else np.zeros(shape, dtype=np.float32)
    )
    osm_tree = (
        np.asarray(osm_tree_h_2m, dtype=np.float32)
        if (osm_tree_h_2m is not None and np.asarray(osm_tree_h_2m).shape == shape)
        else np.zeros(shape, dtype=np.float32)
    )
    ndvi = (
        np.asarray(ndvi_2m, dtype=np.float32)
        if (ndvi_2m is not None and np.asarray(ndvi_2m).shape == shape)
        else None
    )

    dx_m = abs(float(np.median(np.diff(xv)))) if xv.size > 1 else 2.0
    dy_m = abs(float(np.median(np.diff(yv)))) if yv.size > 1 else 2.0

    fused_h = np.where(lidar_valid & np.isfinite(ndsm), np.clip(ndsm, 0.0, 80.0), 0.0).astype(np.float32)
    obs_cls = np.zeros(shape, dtype=np.uint8)
    obs_cls[fused_h >= 1.5] = 1
    obs_cls[bldg_l >= 1.8] = 2
    # Also mark high-nDSM non-vegetated structures (e.g. Class 1 buildings not in OSM) as solid buildings
    if ndvi is not None:
        unmapped_struct = lidar_valid & (fused_h >= np.float32(3.0)) & np.isfinite(ndvi) & (ndvi < np.float32(0.25))
        obs_cls[unmapped_struct] = 2

    is_osm_bldg = np.isfinite(osm_bldg) & (osm_bldg > 0.0)
    new_building_mask = np.zeros(shape, dtype=bool)
    cleared_canopy_mask = np.zeros(shape, dtype=bool)
    demolished_building_mask = np.zeros(shape, dtype=bool)

    is_growing_season = False
    if scene_date:
        try:
            m_month = int(str(scene_date).strip().split("-")[1])
            is_growing_season = 4 <= m_month <= 10
        except Exception:
            is_growing_season = False
    ndvi_thresh = 0.22 if is_growing_season else 0.12

    if dynamic_update:
        # 1. Polygon-level New OSM Building detection strictly inside lidar_valid (eliminates 1-2 m edge misalignment!)
        try:
            from scipy.ndimage import binary_erosion
        except Exception:
            binary_erosion = None  # type: ignore

        evaluated_via_polys = False
        if osm_polys_metric:
            try:
                from rasterio.features import rasterize
                from rasterio.transform import from_origin

                tr_2m = from_origin(float(xv[0]) - 0.5 * dx_m, float(yv[0]) + 0.5 * dy_m, dx_m, dy_m)
                poly_shapes = [(poly, idx + 1) for idx, (poly, _hv) in enumerate(osm_polys_metric)]
                poly_id_grid = rasterize(
                    poly_shapes,
                    out_shape=shape,
                    transform=tr_2m,
                    fill=0,
                    all_touched=False,
                    dtype=np.int32,
                )
                evaluated_via_polys = True
                for pid in np.unique(poly_id_grid):
                    if pid <= 0:
                        continue
                    p_mask = poly_id_grid == pid
                    p_total = int(np.sum(p_mask))
                    if p_total == 0:
                        continue
                    p_valid = p_mask & lidar_valid
                    # Never flag buildings outside LiDAR tile coverage
                    if int(np.sum(p_valid)) < max(1, int(math.ceil(0.5 * p_total))):
                        continue
                    eval_m = p_valid
                    if binary_erosion is not None and p_total >= 9:
                        eroded = binary_erosion(p_mask) & lidar_valid
                        if np.any(eroded):
                            eval_m = eroded
                    p85_ndsm = float(np.percentile(fused_h[eval_m], 85.0))
                    if p85_ndsm < 2.2:
                        h_val = float(osm_polys_metric[int(pid) - 1][1] or 9.0)
                        inj_h = np.float32(h_val if h_val >= 2.5 else 9.0)
                        new_building_mask[p_valid] = True
                        fused_h[p_valid] = np.maximum(fused_h[p_valid], inj_h)
                        obs_cls[p_valid] = 2
            except Exception:
                evaluated_via_polys = False

        if not evaluated_via_polys and np.any(is_osm_bldg & lidar_valid):
            # Fallback object-level connected-component evaluation on osm_bldg array
            try:
                from scipy.ndimage import label as nd_label

                lbl_grid, n_comp = nd_label(is_osm_bldg)
            except Exception:
                lbl_grid = is_osm_bldg.astype(np.int32)
                n_comp = 1
            for cid in range(1, int(n_comp) + 1):
                c_mask = lbl_grid == cid
                c_total = int(np.sum(c_mask))
                if c_total == 0:
                    continue
                c_valid = c_mask & lidar_valid
                if int(np.sum(c_valid)) < max(1, int(math.ceil(0.5 * c_total))):
                    continue
                eval_m = c_valid
                if binary_erosion is not None and c_total >= 9:
                    eroded = binary_erosion(c_mask) & lidar_valid
                    if np.any(eroded):
                        eval_m = eroded
                p85_ndsm = float(np.percentile(fused_h[eval_m], 85.0))
                if p85_ndsm < 2.2:
                    inj_h = np.where(osm_bldg[c_valid] >= 2.5, osm_bldg[c_valid], np.float32(9.0))
                    new_building_mask[c_valid] = True
                    fused_h[c_valid] = np.maximum(fused_h[c_valid], inj_h)
                    obs_cls[c_valid] = 2

        # For out-of-tile areas (lidar_valid == False), gently fill OSM buildings as obstacle heights WITHOUT flagging orange!
        out_of_tile_bldg = is_osm_bldg & (~lidar_valid)
        if np.any(out_of_tile_bldg):
            fused_h[out_of_tile_bldg] = np.maximum(fused_h[out_of_tile_bldg], osm_bldg[out_of_tile_bldg])
            obs_cls[out_of_tile_bldg] = 2

        # 2. Freshly cleared trees (LiDAR veg >= 3 m + latest S2 bare ground NDVI, strictly inside lidar_valid)
        if ndvi is not None:
            cleared_canopy_mask = (
                lidar_valid
                & (veg_l >= np.float32(3.0))
                & (~is_osm_bldg)
                & np.isfinite(ndvi)
                & (ndvi < np.float32(ndvi_thresh))
            )
            if np.any(cleared_canopy_mask):
                fused_h[cleared_canopy_mask] = np.float32(0.0)
                obs_cls[cleared_canopy_mask] = 0

            # 3. Probable demolished buildings (LiDAR Class 6 >= 3 m + strong vegetation regrowth + no OSM building)
            demolished_building_mask = (
                lidar_valid
                & (bldg_l >= np.float32(3.0))
                & (~is_osm_bldg)
                & np.isfinite(ndvi)
                & (ndvi > np.float32(0.45))
            )
            if np.any(demolished_building_mask):
                fused_h[demolished_building_mask] = np.float32(0.0)
                obs_cls[demolished_building_mask] = 0

        # Also preserve newly mapped OSM trees where LiDAR ground was low and S2 shows vegetation
        if np.any(osm_tree > 0.0):
            new_osm_tree = (osm_tree >= np.float32(2.5)) & (fused_h < np.float32(2.0)) & (~is_osm_bldg)
            if ndvi is not None:
                new_osm_tree &= ~(np.isfinite(ndvi) & (ndvi < np.float32(ndvi_thresh)))
            if np.any(new_osm_tree):
                fused_h[new_osm_tree] = np.maximum(fused_h[new_osm_tree], osm_tree[new_osm_tree])
                obs_cls[new_osm_tree] = 1

    cell_area_m2 = max(0.25, dx_m * dy_m)

    if xv.size == shape[1] and yv.size == shape[0]:
        xx, yy = np.meshgrid(xv, yv)
        near_mask = np.hypot(xx - float(station_e), yy - float(station_n)) <= 100.0
    else:
        near_mask = np.ones(shape, dtype=bool)

    new_bldg_m2 = round(float(np.sum(new_building_mask)) * cell_area_m2, 1)
    new_bldg_near_m2 = round(float(np.sum(new_building_mask & near_mask)) * cell_area_m2, 1)
    cleared_m2 = round(float(np.sum(cleared_canopy_mask)) * cell_area_m2, 1)
    cleared_near_m2 = round(float(np.sum(cleared_canopy_mask & near_mask)) * cell_area_m2, 1)
    demolished_m2 = round(float(np.sum(demolished_building_mask)) * cell_area_m2, 1)
    demolished_near_m2 = round(float(np.sum(demolished_building_mask & near_mask)) * cell_area_m2, 1)

    has_any_change = (new_bldg_m2 > 0.0) or (cleared_m2 > 0.0) or (demolished_m2 > 0.0)
    has_notable_change = (new_bldg_near_m2 >= 40.0) or (cleared_near_m2 >= 80.0) or (demolished_near_m2 >= 40.0) or (new_bldg_m2 >= 150.0) or (cleared_m2 >= 150.0)

    warn_sl: list[str] = []
    warn_en: list[str] = []
    if new_bldg_m2 > 0.0:
        warn_sl.append(f"novogradnje v OSM izven starejšega LiDAR-ja (~{new_bldg_m2:.0f} m², vstavljene v 3D model)")
        warn_en.append(f"new OSM buildings over older LiDAR ground (~{new_bldg_m2:.0f} m², injected into 3D model)")
    if cleared_m2 > 0.0:
        warn_sl.append(f"posek/čiščenje dreves (~{cleared_m2:.0f} m², znižano na 0 m)")
        warn_en.append(f"cleared trees (~{cleared_m2:.0f} m², discounted to 0 m)")
    if demolished_m2 > 0.0:
        warn_sl.append(f"verjetno porušeni objekti (~{demolished_m2:.0f} m²)")
        warn_en.append(f"probable demolished structures (~{demolished_m2:.0f} m²)")

    date_sfx = f" (Sentinel-2: {scene_date})" if scene_date else ""
    warning_sl = f"LiDAR + dinamične spremembe{date_sfx}: " + "; ".join(warn_sl) + "." if warn_sl else ""
    warning_en = f"LiDAR + dynamic changes{date_sfx}: " + "; ".join(warn_en) + "." if warn_en else ""

    tile_codes_list = [str(c).strip() for c in (lidar_data.get("tile_codes") or []) if str(c).strip()]
    tile_c = str(lidar_data.get("tile_code") or "").strip()
    if len(tile_codes_list) > 1:
        tile_sfx_sl = f", listi {', '.join(tile_codes_list)}"
        tile_sfx_en = f", tiles {', '.join(tile_codes_list)}"
    elif tile_codes_list:
        tile_sfx_sl = f", list {tile_codes_list[0]}"
        tile_sfx_en = f", tile {tile_codes_list[0]}"
    elif tile_c:
        tile_sfx_sl = f", list {tile_c}"
        tile_sfx_en = f", tile {tile_c}"
    else:
        tile_sfx_sl = ""
        tile_sfx_en = ""

    src_prefix = "GURS/ARSO LiDAR" if lidar_data.get("arso_auto") else "GURS LiDAR"
    cap_sl = (
        f"Model ovir: {src_prefix} (2 m nDSM{tile_sfx_sl}) + dinamične spremembe (OSM + Sentinel-2) + Copernicus DEM"
        if dynamic_update
        else f"Model ovir: {src_prefix} (2 m nDSM{tile_sfx_sl}) + Copernicus DEM"
    )
    cap_en = (
        f"Obstacle model: {src_prefix} (2 m nDSM{tile_sfx_en}) + dynamic changes (OSM + Sentinel-2) + Copernicus DEM"
        if dynamic_update
        else f"Obstacle model: {src_prefix} (2 m nDSM{tile_sfx_en}) + Copernicus DEM"
    )

    overlay_uri = (
        build_change_overlay_png(new_building_mask, cleared_canopy_mask, demolished_building_mask, y_coords=yv)
        if has_any_change
        else None
    )

    summary = {
        "lidar_active": True,
        "lidar_arso_auto": bool(lidar_data.get("arso_auto", False)),
        "lidar_tile_code": tile_c or (tile_codes_list[0] if tile_codes_list else None),
        "lidar_tile_codes": tile_codes_list or ([tile_c] if tile_c else []),
        "lidar_blok": lidar_data.get("blok"),
        "lidar_res_m": float(lidar_data.get("res_m", 2.0)),
        "lidar_files": list(lidar_data.get("file_names") or []),
        "lidar_point_count": int(lidar_data.get("point_count", 0)),
        "lidar_coverage_pct": float(lidar_data.get("coverage_pct", 0.0)),
        "canopy_source": f"{src_prefix} (2 m nDSM{tile_sfx_sl}) + OSM/S2" if dynamic_update else f"{src_prefix} (2 m nDSM{tile_sfx_sl})",
        "cleared_canopy_m2": cleared_m2,
        "cleared_canopy_near_m2": cleared_near_m2,
        "new_builtup_candidate_m2": new_bldg_m2,
        "new_builtup_near_m2": new_bldg_near_m2,
        "demolished_buildings_m2": demolished_m2,
        "demolished_buildings_near_m2": demolished_near_m2,
        "s2_ref_date": scene_date,
        "growing_season": is_growing_season,
        "has_any_change": has_any_change,
        "has_notable_change": has_notable_change,
        "warning_sl": warning_sl,
        "warning_en": warning_en,
        "model_caption_sl": cap_sl,
        "model_caption_en": cap_en,
    }
    return {
        "obs_h": fused_h,
        "obs_cls": obs_cls,
        "new_building_mask": new_building_mask,
        "cleared_canopy_mask": cleared_canopy_mask,
        "demolished_building_mask": demolished_building_mask,
        "change_overlay_uri": overlay_uri,
        "summary": summary,
    }


def _compute_osm_nearfield_and_dist(
    polys_metric: list[tuple[Any, float]] | None,
    sta_e: float,
    sta_n: float,
    *,
    ant_height_m: float = 2.0,
    near_radius_m: float = 35.0,
) -> tuple[float, np.ndarray]:
    """Compute exact Euclidean distance to nearest OSM building polygon edge and near-field 72-sector wall mask."""
    near_mask_deg = np.zeros(N_AZ_SECTORS, dtype=np.float64)
    if not polys_metric:
        return 999.0, near_mask_deg

    from shapely.geometry import Point

    sta_pt = Point(float(sta_e), float(sta_n))
    min_dist = 999.0
    ant_h = float(ant_height_m)
    r_lim = max(10.0, float(near_radius_m))

    for poly, h_val in polys_metric:
        try:
            d_poly = float(poly.distance(sta_pt))
        except Exception:
            continue
        if d_poly < min_dist:
            min_dist = d_poly
        if d_poly > r_lim:
            continue

        h_eff = max(0.0, float(h_val) - ant_h)
        if h_eff <= 0.0:
            continue

        if d_poly <= 0.1:
            el_in = min(70.0, max(50.0, math.degrees(math.atan2(max(2.0, h_eff), 4.0))))
            near_mask_deg = np.maximum(near_mask_deg, el_in)
            continue

        rings = [list(poly.exterior.coords)] + [list(hole.coords) for hole in getattr(poly, "interiors", [])]
        for ring in rings:
            if len(ring) < 2:
                continue
            for i in range(len(ring) - 1):
                x0, y0 = float(ring[i][0]), float(ring[i][1])
                x1, y1 = float(ring[i + 1][0]), float(ring[i + 1][1])
                seg_len = math.hypot(x1 - x0, y1 - y0)
                n_sub = max(2, min(60, int(math.ceil(seg_len / 1.5)) + 1))
                for k in range(n_sub):
                    t_frac = float(k) / float(n_sub - 1) if n_sub > 1 else 0.0
                    vx = x0 + t_frac * (x1 - x0)
                    vy = y0 + t_frac * (y1 - y0)
                    de = vx - float(sta_e)
                    dn = vy - float(sta_n)
                    d_v = math.hypot(de, dn)
                    if d_v <= r_lim + 5.0:
                        el_v = min(85.0, math.degrees(math.atan2(h_eff, max(1.5, d_v))))
                        az_v = (math.degrees(math.atan2(de, dn)) + 360.0) % 360.0
                        sec = int(az_v // SECTOR_WIDTH_DEG) % N_AZ_SECTORS
                        if el_v > near_mask_deg[sec]:
                            near_mask_deg[sec] = el_v

    return round(float(min_dist), 1), np.clip(near_mask_deg, 0.0, 89.0)


def classify_surface_obstruction_heights(
    ndvi_arr: np.ndarray,
    ndbi_arr: np.ndarray,
    *,
    worldcover_arr: np.ndarray | None = None,
    green_refl: np.ndarray | None = None,
    swir1_refl: np.ndarray | None = None,
    canopy_h_m: float = 20.0,
    building_h_m: float = 14.0,
    osm_bldg_h_arr: np.ndarray | None = None,
    osm_available: bool = False,
    station_idx: tuple[int, int] | None = None,
    osm_tree_h_arr: np.ndarray | None = None,
    meta_canopy_h_arr: np.ndarray | None = None,
    cleared_canopy_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Compute unified obstacle heights (m) and class codes from OSM buildings/trees + Meta/WRI 1 m Canopy + WorldCover.

    Class codes:
    - ``0`` = Open ground / Meadow / Roads / Tracks / Plazas / Water (height ``0.0 m``)
    - ``1`` = Forest / Trees (fused Meta/WRI 1 m Canopy + OSM trees/tree_rows + WorldCover 10, minus cleared canopy)
    - ``2`` = Real Buildings (OSM 5 m footprint + height; offline fallback: WorldCover ``50`` w/o dilation & ``NDVI <= 0.25``)
    - ``3`` = Shrubland / Low vegetation (WorldCover class ``20`` -> ``4.0 m``)
    """
    ndvi = np.asarray(ndvi_arr, dtype=np.float32)
    ndbi = np.asarray(ndbi_arr, dtype=np.float32)
    obs_h = np.zeros(ndvi.shape, dtype=np.float32)
    obs_cls = np.zeros(ndvi.shape, dtype=np.uint8)

    meta_grid = (
        np.where(np.isfinite(meta_canopy_h_arr), np.asarray(meta_canopy_h_arr, dtype=np.float32), 0.0).astype(np.float32)
        if (meta_canopy_h_arr is not None and np.asarray(meta_canopy_h_arr).shape == ndvi.shape)
        else np.zeros(ndvi.shape, dtype=np.float32)
    )
    osm_tree_grid = (
        np.where(np.isfinite(osm_tree_h_arr), np.asarray(osm_tree_h_arr, dtype=np.float32), 0.0).astype(np.float32)
        if (osm_tree_h_arr is not None and np.asarray(osm_tree_h_arr).shape == ndvi.shape)
        else np.zeros(ndvi.shape, dtype=np.float32)
    )
    has_meta = bool(meta_canopy_h_arr is not None and np.asarray(meta_canopy_h_arr).shape == ndvi.shape)
    cleared_m = (
        np.asarray(cleared_canopy_mask, dtype=bool)
        if (cleared_canopy_mask is not None and np.asarray(cleared_canopy_mask).shape == ndvi.shape)
        else None
    )

    # Path A: Primary 5 m Model — Real OSM Buildings & Trees + Meta/WRI 1 m Canopy + ESA WorldCover 10 m
    if osm_available and osm_bldg_h_arr is not None and np.asarray(osm_bldg_h_arr).shape == ndvi.shape:
        osm_h = np.asarray(osm_bldg_h_arr, dtype=np.float32)
        wc_tree_grid = np.zeros(ndvi.shape, dtype=np.float32)
        is_shrub = np.zeros(ndvi.shape, dtype=bool)

        if worldcover_arr is not None:
            wc = np.asarray(worldcover_arr)
            if wc.shape == ndvi.shape and np.any(wc > 0):
                is_tree_wc = wc == 10
                is_shrub = wc == 20
                if np.any(is_tree_wc):
                    ndvi_clean = np.where(np.isfinite(ndvi), np.clip(ndvi, 0.25, 0.95), 0.70)
                    base_tree_h = 13.5 if abs(float(canopy_h_m) - 20.0) < 0.05 else float(canopy_h_m)
                    density_scale = np.clip(0.89 + 0.35 * (ndvi_clean - 0.35), 0.89, 1.11).astype(np.float32)
                    wc_tree_grid[is_tree_wc] = base_tree_h * density_scale[is_tree_wc]
        elif green_refl is not None and swir1_refl is not None:
            def _norm_r_osm(arr: np.ndarray) -> np.ndarray:
                a = np.asarray(arr, dtype=np.float32)
                fin = a[np.isfinite(a) & (a > 0.0)]
                return (a / 10000.0) if (fin.size and float(np.median(fin)) > 1.5) else a

            g_r = _norm_r_osm(green_refl)
            sw_r = _norm_r_osm(swir1_refl)
            if g_r.shape == ndvi.shape and sw_r.shape == ndvi.shape:
                is_tree_sp = (
                    np.isfinite(ndvi)
                    & np.isfinite(g_r)
                    & np.isfinite(sw_r)
                    & (ndvi > 0.62)
                    & (g_r < 0.065)
                    & (sw_r < 0.16)
                )
                if np.any(is_tree_sp):
                    base_tree_h = 13.5 if abs(float(canopy_h_m) - 20.0) < 0.05 else float(canopy_h_m)
                    wc_tree_grid[is_tree_sp] = base_tree_h

        # Combine canopy sources cleanly: Meta/WRI 1 m + OSM trees/tree_rows + WorldCover Class 10
        tree_height_grid = np.maximum.reduce([meta_grid, osm_tree_grid, wc_tree_grid]).astype(np.float32)
        if cleared_m is not None and np.any(cleared_m):
            tree_height_grid[cleared_m] = np.float32(0.0)

        if np.any(is_shrub):
            obs_h[is_shrub] = 4.0
            obs_cls[is_shrub] = 3
        is_any_tree = tree_height_grid > 0.0
        if np.any(is_any_tree):
            obs_h[is_any_tree] = tree_height_grid[is_any_tree]
            obs_cls[is_any_tree] = 1

        is_osm_bldg = np.isfinite(osm_h) & (osm_h > 0.0)
        if np.any(is_osm_bldg):
            obs_h[is_osm_bldg] = np.maximum(obs_h[is_osm_bldg], osm_h[is_osm_bldg])
            obs_cls[is_osm_bldg] = 2

        lc_lbl = (
            "OSM stavbe & drevesa (5 m) + Meta/WRI Canopy 1 m + WorldCover"
            if has_meta
            else "OSM stavbe & drevesa (5 m) + ESA WorldCover 10 m"
        )
        return obs_h, obs_cls, lc_lbl

    # Path B: Graceful Offline Fallback (ONLY if OSM/Overpass is unavailable) — ESA WorldCover 10 m (+ Meta Canopy)
    if worldcover_arr is not None:
        wc = np.asarray(worldcover_arr)
        if wc.shape == ndvi.shape and np.any(wc > 0):
            is_tree = wc == 10
            is_shrub = wc == 20
            is_built = (wc == 50) & (~(np.isfinite(ndvi) & (ndvi > 0.25)))

            if station_idx is not None:
                iy0, ix0 = int(station_idx[0]), int(station_idx[1])
                ny, nx = wc.shape
                if 0 <= iy0 < ny and 0 <= ix0 < nx and bool(is_built[iy0, ix0]):
                    r0, r1 = max(0, iy0 - 1), min(ny, iy0 + 2)
                    c0, c1 = max(0, ix0 - 1), min(nx, ix0 + 2)
                    nbr_ndbi = ndbi[r0:r1, c0:c1]
                    fin_ndbi = nbr_ndbi[np.isfinite(nbr_ndbi)]
                    sta_ndvi = float(ndvi[iy0, ix0]) if np.isfinite(ndvi[iy0, ix0]) else 0.0
                    med_ndbi = float(np.median(fin_ndbi)) if fin_ndbi.size else 0.0
                    if sta_ndvi > 0.20 or med_ndbi <= 0.05:
                        is_built[iy0, ix0] = False

            wc_tree_grid = np.zeros(ndvi.shape, dtype=np.float32)
            if np.any(is_tree):
                ndvi_clean = np.where(np.isfinite(ndvi), np.clip(ndvi, 0.25, 0.95), 0.70)
                density_scale = np.clip(0.85 + 0.40 * (ndvi_clean - 0.35), 0.85, 1.15).astype(np.float32)
                wc_tree_grid[is_tree] = float(canopy_h_m) * density_scale[is_tree]

            tree_height_grid = np.maximum.reduce([meta_grid, osm_tree_grid, wc_tree_grid]).astype(np.float32)
            if cleared_m is not None and np.any(cleared_m):
                tree_height_grid[cleared_m] = np.float32(0.0)

            if np.any(is_shrub):
                obs_h[is_shrub] = 4.0
                obs_cls[is_shrub] = 3
            if np.any(tree_height_grid > 0.0):
                obs_h[tree_height_grid > 0.0] = tree_height_grid[tree_height_grid > 0.0]
                obs_cls[tree_height_grid > 0.0] = 1
            if np.any(is_built):
                obs_h[is_built] = float(building_h_m)
                obs_cls[is_built] = 2

            return obs_h, obs_cls, ("Meta/WRI Canopy 1 m + ESA WorldCover 10 m" if has_meta else "ESA WorldCover 10 m")

    # Path C: Spectral Fallback (ONLY if both OSM and ESA WorldCover are unavailable)
    valid_px = np.isfinite(ndvi) & np.isfinite(ndbi)

    def _norm_refl(arr: np.ndarray | None) -> np.ndarray | None:
        if arr is None:
            return None
        a = np.asarray(arr, dtype=np.float32)
        if a.shape != ndvi.shape:
            return None
        fin = a[np.isfinite(a) & (a > 0.0)]
        if fin.size and float(np.median(fin)) > 1.5:
            a = a / 10000.0
        return a

    g_r = _norm_refl(green_refl)
    sw_r = _norm_refl(swir1_refl)

    if g_r is not None and sw_r is not None:
        is_dark_canopy = np.isfinite(g_r) & np.isfinite(sw_r) & (g_r < 0.065) & (sw_r < 0.16)
        is_deciduous = np.isfinite(g_r) & np.isfinite(sw_r) & (ndvi > 0.65) & (g_r < 0.085) & (sw_r < 0.20)
        is_dense_forest = valid_px & (((ndvi > 0.58) & is_dark_canopy) | is_deciduous)
    elif g_r is not None:
        is_dense_forest = valid_px & (ndvi > 0.62) & np.isfinite(g_r) & (g_r < 0.075)
    elif sw_r is not None:
        is_dense_forest = valid_px & (ndvi > 0.62) & np.isfinite(sw_r) & (sw_r < 0.18)
    else:
        is_dense_forest = valid_px & (ndvi > 0.66)

    is_building = valid_px & (ndbi > 0.05) & (ndvi < 0.35)
    sp_tree_grid = np.where(is_dense_forest, np.float32(canopy_h_m), np.float32(0.0))
    tree_height_grid = np.maximum.reduce([meta_grid, osm_tree_grid, sp_tree_grid]).astype(np.float32)
    if cleared_m is not None and np.any(cleared_m):
        tree_height_grid[cleared_m] = np.float32(0.0)
    obs_h[tree_height_grid > 0.0] = tree_height_grid[tree_height_grid > 0.0]
    obs_cls[tree_height_grid > 0.0] = 1
    obs_h[is_building] = float(building_h_m)
    obs_cls[is_building] = 2
    return obs_h, obs_cls, "Sentinel-2 spektralni model (rezerva)"


def compute_obstacle_mask_from_s2_indices(
    ndvi_arr: np.ndarray,
    ndbi_arr: np.ndarray,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    station_e: float,
    station_n: float,
    *,
    worldcover_arr: np.ndarray | None = None,
    green_refl: np.ndarray | None = None,
    swir1_refl: np.ndarray | None = None,
    ant_height_m: float = 2.0,
    canopy_h_m: float = 20.0,
    building_h_m: float = 14.0,
    min_dist_m: float = 10.0,
    max_dist_m: float = 350.0,
    osm_bldg_h_arr: np.ndarray | None = None,
    osm_available: bool = False,
    osm_polys_metric: list[tuple[Any, float]] | None = None,
    osm_tree_h_arr: np.ndarray | None = None,
    meta_canopy_h_arr: np.ndarray | None = None,
    cleared_canopy_mask: np.ndarray | None = None,
    prebuilt_obs_h: np.ndarray | None = None,
    prebuilt_obs_cls: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify local 2 m / 5 m / 10 m obstacles (GURS LiDAR or OSM + Meta/WRI + WorldCover) and compute 72-sector mask."""
    mask_deg = np.zeros(N_AZ_SECTORS, dtype=np.float64)
    xv = np.asarray(x_coords, dtype=np.float64)
    yv = np.asarray(y_coords, dtype=np.float64)

    ix0 = int(np.argmin(np.abs(xv - float(station_e)))) if xv.size else 0
    iy0 = int(np.argmin(np.abs(yv - float(station_n)))) if yv.size else 0

    if prebuilt_obs_h is not None and prebuilt_obs_cls is not None:
        obs_h = np.asarray(prebuilt_obs_h, dtype=np.float32)
        obs_cls = np.asarray(prebuilt_obs_cls, dtype=np.uint8)
    else:
        obs_h, obs_cls, _ = classify_surface_obstruction_heights(
            ndvi_arr,
            ndbi_arr,
            worldcover_arr=worldcover_arr,
            green_refl=green_refl,
            swir1_refl=swir1_refl,
            canopy_h_m=canopy_h_m,
            building_h_m=building_h_m,
            osm_bldg_h_arr=osm_bldg_h_arr,
            osm_available=osm_available,
            station_idx=(iy0, ix0),
            osm_tree_h_arr=osm_tree_h_arr,
            meta_canopy_h_arr=meta_canopy_h_arr,
            cleared_canopy_mask=cleared_canopy_mask,
        )
    if obs_h.size == 0 or xv.size == 0 or yv.size == 0:
        return mask_deg, obs_cls

    dx_step = float(xv[1] - xv[0]) if xv.size > 1 else 10.0
    dy_step = float(yv[1] - yv[0]) if yv.size > 1 else -10.0
    grid_step = min(abs(dx_step), abs(dy_step))
    ny, nx = obs_h.shape

    # 1. Exact 72-sector ray-marching (2 m steps on 2 m LiDAR, 2.5 m on 5 m OSM, 5 m on 10 m fallback)
    if grid_step <= 3.0:
        r_start = max(2.0, min(3.0, float(min_dist_m)))
        r_near = np.arange(r_start, 62.0, 2.0, dtype=np.float64)
        r_far = np.arange(64.0, min(float(max_dist_m), 300.0) + 1.0, 4.0, dtype=np.float64)
        min_direct_dist = 2.0
        eff_dist_floor = 2.5
    elif grid_step <= 6.0:
        r_start = max(3.0, min(5.0, float(min_dist_m)))
        r_near = np.arange(r_start, 62.5, 2.5, dtype=np.float64)
        r_far = np.arange(65.0, min(float(max_dist_m), 250.0) + 1.0, 5.0, dtype=np.float64)
        min_direct_dist = 3.0
        eff_dist_floor = 4.0
    else:
        r_near = np.arange(max(5.0, float(min_dist_m)), 65.0, 5.0, dtype=np.float64)
        r_far = np.arange(70.0, min(float(max_dist_m), 250.0) + 1.0, 10.0, dtype=np.float64)
        min_direct_dist = 6.0
        eff_dist_floor = 8.0

    ray_dists = np.concatenate([r_near, r_far])
    az_rad = np.radians(AZ_SECTOR_CENTERS_DEG)  # (72,)

    for r_m in ray_dists:
        sample_e = float(station_e) + r_m * np.sin(az_rad)
        sample_n = float(station_n) + r_m * np.cos(az_rad)
        ix = np.rint((sample_e - float(xv[0])) / dx_step).astype(np.int32)
        iy = np.rint((sample_n - float(yv[0])) / dy_step).astype(np.int32)
        in_b = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        if not np.any(in_b):
            continue
        h_s = obs_h[iy[in_b], ix[in_b]].astype(np.float64)
        dh_s = np.maximum(0.0, h_s - float(ant_height_m))
        el_s = np.degrees(np.arctan2(dh_s, float(r_m)))
        mask_deg[in_b] = np.maximum(mask_deg[in_b], el_s)

    # 2. Direct pixel-center evaluation
    xx, yy = np.meshgrid(xv, yv)
    de = xx - float(station_e)
    dn = yy - float(station_n)
    dist = np.hypot(de, dn)

    active = (obs_h > float(ant_height_m)) & (dist >= min_direct_dist) & (dist <= float(max_dist_m))
    if np.any(active):
        dh = obs_h[active].astype(np.float64) - float(ant_height_m)
        eff_dist = np.maximum(dist[active], eff_dist_floor)
        el_deg = np.degrees(np.arctan2(dh, eff_dist))
        az_deg = (np.degrees(np.arctan2(de[active], dn[active])) + 360.0) % 360.0
        sectors = (az_deg // SECTOR_WIDTH_DEG).astype(np.int32) % N_AZ_SECTORS
        pos = el_deg > 0.0
        if np.any(pos):
            np.maximum.at(mask_deg, sectors[pos], el_deg[pos])

    # 3. Exact near-field polygon-wall check for nearby real OSM buildings (<= 35 m)
    if osm_available and osm_polys_metric:
        _, near_mask_deg = _compute_osm_nearfield_and_dist(
            osm_polys_metric,
            station_e,
            station_n,
            ant_height_m=ant_height_m,
            near_radius_m=35.0,
        )
        mask_deg = np.maximum(mask_deg, near_mask_deg)

    # 4. If the station cell itself lands inside an obstruction (forest or real building), reflect neighbor edge
    sta_cls = int(obs_cls[iy0, ix0])
    if sta_cls in (1, 2):
        h_self = float(obs_h[iy0, ix0])
        edge_d = 4.5 if grid_step <= 6.0 else 9.0
        el_edge = min(65.0, max(45.0, math.degrees(math.atan2(max(1.0, h_self - float(ant_height_m)), edge_d))))
        for dy_n in (-1, 0, 1):
            for dx_n in (-1, 0, 1):
                if dx_n == 0 and dy_n == 0:
                    continue
                ny_i, nx_i = iy0 + dy_n, ix0 + dx_n
                if 0 <= ny_i < ny and 0 <= nx_i < nx and int(obs_cls[ny_i, nx_i]) in (1, 2):
                    az_n = (math.degrees(math.atan2(float(xv[nx_i] - xv[ix0]), float(yv[ny_i] - yv[iy0]))) + 360.0) % 360.0
                    diff_az = np.abs(((AZ_SECTOR_CENTERS_DEG - az_n + 180.0) % 360.0) - 180.0)
                    oct_m = diff_az <= 25.0
                    mask_deg[oct_m] = np.maximum(mask_deg[oct_m], el_edge)

    return np.clip(mask_deg, 0.0, 89.0), obs_cls


def fetch_esa_worldcover_grid(
    bbox_4326: Sequence[float],
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    *,
    target_epsg: str = CRS_D96TM,
    timeout_s: float = 10.0,
) -> np.ndarray | None:
    """Fetch 10 m ESA WorldCover (`esa-worldcover` v200/2021) via signed COG windowed read + nearest reproject."""
    try:
        import rasterio
        from rasterio.transform import Affine
        from rasterio.warp import Resampling, reproject
        from rasterio.windows import from_bounds as win_from_bounds
        from pystac_client.stac_api_io import StacApiIO

        xv = np.asarray(x_coords, dtype=np.float64)
        yv = np.asarray(y_coords, dtype=np.float64)
        if xv.size < 2 or yv.size < 2:
            return None

        stac_io = StacApiIO(timeout=timeout_s)
        catalog = pystac_client.Client.open(
            STAC_API_URL,
            modifier=planetary_computer.sign_inplace,
            stac_io=stac_io,
        )
        search = catalog.search(
            collections=["esa-worldcover"],
            bbox=list(bbox_4326),
            max_items=8,
        )
        all_items = list(search.items())
        if not all_items:
            return None

        # Prefer v200 (2021) items; fall back to v100 (2020) if v200 is absent
        v200_items = [
            it for it in all_items
            if str(it.properties.get("esa_worldcover:product_version", "")) == "2.0.0"
            or "v200" in str(it.id).lower()
        ]
        use_items = v200_items or all_items

        dx = float(xv[1] - xv[0])
        dy = float(yv[1] - yv[0])
        dst_transform = Affine(dx, 0.0, float(xv[0]) - dx * 0.5, 0.0, dy, float(yv[0]) - dy * 0.5)
        dst_arr = np.zeros((yv.size, xv.size), dtype=np.uint8)

        # Pad WGS84 read bbox slightly (~0.002 deg ≈ 200 m) to prevent edge nodata after metric warp
        w_lon, s_lat, e_lon, n_lat = [float(v) for v in bbox_4326]
        pad_deg = 0.002
        read_bbox = (w_lon - pad_deg, s_lat - pad_deg, e_lon + pad_deg, n_lat + pad_deg)

        for item in use_items:
            asset = item.assets.get("map")
            if asset is None or not asset.href:
                continue
            signed_item = planetary_computer.sign(item)
            href = signed_item.assets["map"].href
            try:
                with rasterio.open(href) as src:
                    # Intersect padded bbox with source tile bounds
                    ib_w = max(read_bbox[0], float(src.bounds.left))
                    ib_s = max(read_bbox[1], float(src.bounds.bottom))
                    ib_e = min(read_bbox[2], float(src.bounds.right))
                    ib_n = min(read_bbox[3], float(src.bounds.top))
                    if ib_e <= ib_w or ib_n <= ib_s:
                        continue
                    win = win_from_bounds(ib_w, ib_s, ib_e, ib_n, transform=src.transform)
                    win = win.round_offsets().round_lengths()
                    if win.width < 1 or win.height < 1:
                        continue
                    src_data = src.read(1, window=win)
                    src_transform = src.window_transform(win)
                    tmp_dst = np.zeros_like(dst_arr)
                    reproject(
                        source=src_data,
                        destination=tmp_dst,
                        src_transform=src_transform,
                        src_crs=src.crs,
                        dst_transform=dst_transform,
                        dst_crs=target_epsg,
                        resampling=Resampling.nearest,
                        src_nodata=0,
                        dst_nodata=0,
                    )
                    fill_mask = (dst_arr == 0) & (tmp_dst > 0)
                    dst_arr[fill_mask] = tmp_dst[fill_mask]
            except Exception:
                continue

        return dst_arr if np.any(dst_arr > 0) else None
    except Exception:
        return None


def _downsample_grid_max(arr: np.ndarray, max_dim: int = 260) -> np.ndarray:
    """Stride-downsample a 2D/3D raster cleanly so PNG overlays stay compact (< 80 KB)."""
    h, w = arr.shape[:2]
    step = max(1, int(math.ceil(max(h, w) / float(max_dim))))
    return arr[::step, ::step] if step > 1 else arr


def _build_dem_relief_overlay_png(
    dem_arr: np.ndarray,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    station_e: float,
    station_n: float,
    target_epsg: str,
    *,
    crop_radius_m: float = 1400.0,
) -> tuple[str | None, list[list[float]] | None, float | None, float | None]:
    """Build a crisp 400 px bicubic hypsometric terrain + hillshade PNG data URI."""
    try:
        from PIL import Image
        from matplotlib import colormaps as _mpl_cmaps

        vals = np.asarray(dem_arr, dtype=np.float32)
        xv = np.asarray(x_coords, dtype=np.float64)
        yv = np.asarray(y_coords, dtype=np.float64)
        if vals.ndim != 2 or vals.size < 4 or xv.size < 2 or yv.size < 2:
            return None, None, None, None

        x_mask = (xv >= float(station_e) - crop_radius_m) & (xv <= float(station_e) + crop_radius_m)
        y_mask = (yv >= float(station_n) - crop_radius_m) & (yv <= float(station_n) + crop_radius_m)
        if np.count_nonzero(x_mask) >= 4 and np.count_nonzero(y_mask) >= 4:
            vals = vals[np.ix_(y_mask, x_mask)]
            xv = xv[x_mask]
            yv = yv[y_mask]

        # Ensure north-up orientation before hillshade & encoding
        if yv.size > 1 and yv[0] < yv[-1]:
            vals = vals[::-1, :]
            yv = yv[::-1]

        valid_orig = np.isfinite(vals)
        if not np.any(valid_orig):
            return None, None, None, None

        fin = vals[valid_orig]
        dem_min = float(np.nanmin(fin))
        dem_max = float(np.nanmax(fin))
        p2 = float(np.nanpercentile(fin, 2))
        p98 = float(np.nanpercentile(fin, 98))
        span = max(p98 - p2, 10.0)
        med_elev = float(np.nanmedian(fin))
        filled_orig = np.where(valid_orig, vals, med_elev).astype(np.float32)

        h_o, w_o = filled_orig.shape
        target_dim = 400
        scale = float(target_dim) / float(max(h_o, w_o))
        out_w = max(4, int(round(w_o * scale)))
        out_h = max(4, int(round(h_o * scale)))
        if (out_h, out_w) != (h_o, w_o):
            vals_hr = np.asarray(
                Image.fromarray(filled_orig, mode="F").resize((out_w, out_h), resample=Image.Resampling.BICUBIC),
                dtype=np.float32,
            )
            valid = (
                np.asarray(
                    Image.fromarray(valid_orig.astype(np.uint8) * 255, mode="L").resize(
                        (out_w, out_h),
                        resample=Image.Resampling.NEAREST,
                    ),
                    dtype=np.uint8,
                )
                > 127
            )
        else:
            vals_hr = filled_orig
            valid = valid_orig

        norm = np.clip((vals_hr - p2) / span, 0.0, 1.0)
        norm_clean = np.where(valid, norm, 0.0)

        # Hypsometric terrain ramp blended with NW (315 deg, 45 deg alt) hillshade
        cmap = _mpl_cmaps.get_cmap("terrain")
        rgb = (cmap(norm_clean)[..., :3]).astype(np.float32)

        dx = abs(float(xv[-1] - xv[0])) / max(1, out_w - 1)
        dy = abs(float(yv[-1] - yv[0])) / max(1, out_h - 1)
        filled_hr = np.where(valid, vals_hr, med_elev)
        gz_y, gz_x = np.gradient(filled_hr, max(dy, 1.0), max(dx, 1.0))
        slope = np.arctan(np.hypot(gz_x, gz_y) * 1.4)
        aspect = np.arctan2(-gz_x, gz_y)
        az_rad = math.radians(315.0)
        alt_rad = math.radians(45.0)
        hs = (
            math.sin(alt_rad) * np.cos(slope)
            + math.cos(alt_rad) * np.sin(slope) * np.cos(az_rad - aspect)
        )
        hs = np.clip(hs, 0.0, 1.0)
        shade_factor = (0.58 + 0.55 * hs)[..., None]
        rgb_shaded = np.clip(rgb * shade_factor, 0.0, 1.0)

        rgba = np.zeros((*vals_hr.shape, 4), dtype=np.uint8)
        rgba[..., :3] = (rgb_shaded * 255.0).astype(np.uint8)
        rgba[..., 3] = np.where(valid, 235, 0).astype(np.uint8)

        sw_lon, sw_lat = transform_coords(float(np.min(xv)), float(np.min(yv)), target_epsg, EPSG_WGS84)
        ne_lon, ne_lat = transform_coords(float(np.max(xv)), float(np.max(yv)), target_epsg, EPSG_WGS84)
        bounds_4326 = [[float(sw_lat), float(sw_lon)], [float(ne_lat), float(ne_lon)]]
        return _rgba_to_png_data_uri(rgba), bounds_4326, round(dem_min, 1), round(dem_max, 1)
    except Exception:
        return None, None, None, None


def _build_worldcover_overlay_png(
    worldcover_arr: np.ndarray | None,
    y_coords: np.ndarray | None = None,
) -> str | None:
    """Build a crisp official ESA WorldCover 10 m RGBA PNG data URI preserving discrete class edges."""
    if worldcover_arr is None:
        return None
    try:
        from PIL import Image

        wc = np.asarray(worldcover_arr)
        if wc.ndim != 2 or wc.size < 4 or not np.any(wc > 0):
            return None
        if y_coords is not None:
            yv = np.asarray(y_coords, dtype=np.float64)
            if yv.size > 1 and yv[0] < yv[-1]:
                wc = wc[::-1, :]
        rgba = np.zeros((*wc.shape, 4), dtype=np.uint8)
        # Official ESA WorldCover 10 m color palette
        wc_palette = {
            10: (0, 100, 0, 225),       # Tree cover (#006400)
            20: (255, 187, 34, 220),    # Shrubland (#FFBB22)
            30: (255, 255, 76, 210),    # Grassland (#FFFF4C)
            40: (240, 150, 255, 210),   # Cropland (#F096FF)
            50: (250, 0, 0, 230),       # Built-up (#FA0000)
            60: (180, 180, 180, 210),   # Bare / sparse (#B4B4B4)
            70: (240, 240, 240, 220),   # Snow & ice (#F0F0F0)
            80: (0, 100, 200, 225),     # Water (#0064C8)
            90: (0, 150, 160, 220),     # Herbaceous wetland (#0096A0)
            95: (0, 207, 117, 220),     # Mangroves (#00CF75)
            100: (250, 230, 160, 210),  # Moss & lichen (#FAE6A0)
        }
        for code, color in wc_palette.items():
            rgba[wc == code] = color
        if not np.any(rgba[..., 3] > 0):
            return None
        rgba_out = _resize_rgba_to_bounds(
            rgba,
            min_dim=280,
            max_dim=560,
            resample=Image.Resampling.NEAREST,
        )
        return _rgba_to_png_data_uri(rgba_out)
    except Exception:
        return None


def _build_ndvi_overlay_png(
    ndvi_arr: np.ndarray | None,
    y_coords: np.ndarray | None = None,
) -> str | None:
    """Build a crisp Sentinel-2 NDVI (RdYlGn, -0.2 .. 0.9) RGBA PNG data URI at 280–360 px."""
    if ndvi_arr is None:
        return None
    try:
        from PIL import Image
        from matplotlib import colormaps as _mpl_cmaps

        ndvi = np.asarray(ndvi_arr, dtype=np.float32)
        if ndvi.ndim != 2 or ndvi.size < 4:
            return None
        if y_coords is not None:
            yv = np.asarray(y_coords, dtype=np.float64)
            if yv.size > 1 and yv[0] < yv[-1]:
                ndvi = ndvi[::-1, :]
        valid_orig = np.isfinite(ndvi)
        if not np.any(valid_orig):
            return None

        h_n, w_n = ndvi.shape
        max_side = max(h_n, w_n)
        if max_side < 280 or max_side > 360:
            target_side = 320 if max_side < 280 else 360
            scale = float(target_side) / float(max_side)
            out_w = max(4, int(round(w_n * scale)))
            out_h = max(4, int(round(h_n * scale)))
            med_ndvi = float(np.nanmedian(ndvi[valid_orig]))
            ndvi_filled = np.where(valid_orig, ndvi, med_ndvi).astype(np.float32)
            res_mode = Image.Resampling.BICUBIC if max_side < 280 else Image.Resampling.BILINEAR
            ndvi_hr = np.asarray(
                Image.fromarray(ndvi_filled, mode="F").resize((out_w, out_h), resample=res_mode),
                dtype=np.float32,
            )
            valid = (
                np.asarray(
                    Image.fromarray(valid_orig.astype(np.uint8) * 255, mode="L").resize(
                        (out_w, out_h),
                        resample=Image.Resampling.NEAREST,
                    ),
                    dtype=np.uint8,
                )
                > 127
            )
        else:
            ndvi_hr = ndvi
            valid = valid_orig

        norm = np.clip((ndvi_hr - (-0.2)) / (0.9 - (-0.2)), 0.0, 1.0)
        norm_clean = np.where(valid, norm, 0.0)
        cmap = _mpl_cmaps.get_cmap("RdYlGn")
        rgb = (cmap(norm_clean)[..., :3] * 255.0).astype(np.uint8)
        rgba = np.zeros((*ndvi_hr.shape, 4), dtype=np.uint8)
        rgba[..., :3] = rgb
        rgba[..., 3] = np.where(valid, 225, 0).astype(np.uint8)
        return _rgba_to_png_data_uri(rgba)
    except Exception:
        return None


def fetch_copernicus_dem_mask_and_overlay(
    lat_deg: float,
    lon_deg: float,
    *,
    ant_height_m: float = 2.0,
    radius_m: float = 5000.0,
    overlay_radius_m: float = 1400.0,
    target_epsg: str = CRS_D96TM,
) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
    """Stream Copernicus DEM 30 m once and return ``(mask_deg, h_sta, ok, dem_overlay_info)``."""
    zeros = np.zeros(N_AZ_SECTORS, dtype=np.float64)
    empty_ov: dict[str, Any] = {
        "dem_relief_overlay_uri": None,
        "dem_bounds_4326": None,
        "dem_min_m": None,
        "dem_max_m": None,
    }
    try:
        bbox_4326, _ = bbox_from_point_wgs84(lat_deg, lon_deg, radius_m)
        sta_e, sta_n = transform_coords(lon_deg, lat_deg, EPSG_WGS84, target_epsg)

        catalog = pystac_client.Client.open(
            STAC_API_URL,
            modifier=planetary_computer.sign_inplace,
        )
        search = catalog.search(
            collections=["cop-dem-glo-30"],
            bbox=bbox_4326,
            max_items=8,
        )
        items = list(search.items())
        if not items:
            return zeros, 300.0, False, empty_ov

        ds = odc.stac.load(
            items,
            bands=["data"],
            bbox=bbox_4326,
            crs=target_epsg,
            resolution=30,
            groupby="solar_day",
        )
        da = ds["data"].isel(time=0).compute().astype(np.float32)
        da = da.where(da > -500.0)
        dem_vals = da.values
        x_vals = da.coords["x"].values
        y_vals = da.coords["y"].values
        mask_deg, h_sta = compute_horizon_mask_from_dem_array(
            dem_vals,
            x_vals,
            y_vals,
            sta_e,
            sta_n,
            ant_height_m=ant_height_m,
            min_dist_m=30.0,
            max_dist_m=radius_m,
        )
        dem_uri, dem_bnds, dem_min, dem_max = _build_dem_relief_overlay_png(
            dem_vals,
            x_vals,
            y_vals,
            sta_e,
            sta_n,
            target_epsg,
            crop_radius_m=float(overlay_radius_m),
        )
        ov_info = {
            "dem_relief_overlay_uri": dem_uri,
            "dem_bounds_4326": dem_bnds,
            "dem_min_m": dem_min,
            "dem_max_m": dem_max,
        }
        del ds, da
        gc.collect()
        return mask_deg, h_sta, True, ov_info
    except Exception:
        return zeros, 300.0, False, empty_ov


def fetch_copernicus_dem_mask(
    lat_deg: float,
    lon_deg: float,
    *,
    ant_height_m: float = 2.0,
    radius_m: float = 5000.0,
    target_epsg: str = CRS_D96TM,
) -> tuple[np.ndarray, float, bool]:
    """Stream Copernicus DEM 30 m (`cop-dem-glo-30`) around station and compute 360° terrain mask."""
    mask_deg, h_sta, ok, _ov = fetch_copernicus_dem_mask_and_overlay(
        lat_deg,
        lon_deg,
        ant_height_m=ant_height_m,
        radius_m=radius_m,
        target_epsg=target_epsg,
    )
    return mask_deg, h_sta, ok


def fetch_sentinel2_obstacle_mask(
    lat_deg: float,
    lon_deg: float,
    *,
    ant_height_m: float = 2.0,
    canopy_h_m: float = 18.0,
    building_h_m: float = 10.0,
    radius_m: float = 350.0,
    rgb_context_radius_m: float = 1400.0,
    target_epsg: str = CRS_D96TM,
    lidar_data: dict[str, Any] | None = None,
    lidar_dynamic_update: bool = True,
) -> dict[str, Any]:
    """Stream the clearest 10 m Sentinel-2 L2A scene + ESA WorldCover 10 m + optional 2 m GURS LiDAR.

    Computes the detailed Open-Sky obstruction model over ``±radius_m`` (default ``350 m``)
    and renders a wider ``±rgb_context_radius_m`` (default ``1400 m``) contrast-stretched
    Sentinel-2 / Landsat RGB Leaflet overlay so the full surrounding valley is visible.
    """
    import logging

    logger = logging.getLogger(__name__)
    zeros = np.zeros(N_AZ_SECTORS, dtype=np.float64)
    sta_e, sta_n = transform_coords(lon_deg, lat_deg, EPSG_WGS84, target_epsg)
    fallback: dict[str, Any] = {
        "obstacle_mask_deg": zeros,
        "ok": False,
        "scene_date": None,
        "sensor_used": None,
        "landcover_source": None,
        "rgb_u8": None,
        "s2_rgb_overlay_uri": None,
        "s2_rgb_bounds_4326": None,
        "worldcover_overlay_uri": None,
        "worldcover_bounds_4326": None,
        "ndvi_overlay_uri": None,
        "ndvi_bounds_4326": None,
        "context_bounds_4326": None,
        "open_sky_bounds_4326": None,
        "overlay_bounds_4326": None,
        "obs_cls": None,
        "prebuilt_obs_h": None,
        "lidar_active": False,
        "change_overlay_uri": None,
        "change_overlay_bounds_4326": None,
        "worldcover_arr": None,
        "green_refl": None,
        "swir1_refl": None,
        "ndvi_arr": None,
        "ndbi_arr": None,
        "x_coords": None,
        "y_coords": None,
        "osm_bldg_h_arr": None,
        "osm_tree_h_arr": None,
        "meta_canopy_h_arr": None,
        "meta_canopy_available": False,
        "cleared_canopy_mask": None,
        "new_building_mask": None,
        "change_detection": None,
        "osm_available": False,
        "osm_buildings_count": 0,
        "osm_trees_count": 0,
        "osm_tree_rows_count": 0,
        "osm_source": None,
        "dist_to_building_m_exact": None,
        "station_e": sta_e,
        "station_n": sta_n,
        "target_epsg": target_epsg,
        "error": None,
    }
    try:
        osm_res = _fetch_osm_obstacles(
            lat_deg,
            lon_deg,
            radius_m=max(380.0, float(radius_m) + 30.0),
        )
        bbox_4326, _ = bbox_from_point_wgs84(lat_deg, lon_deg, float(radius_m))
        wide_r = max(float(rgb_context_radius_m), float(radius_m) * 4.0)
        wide_bbox_4326, _ = bbox_from_point_wgs84(lat_deg, lon_deg, wide_r)
        today = date.today()

        # Cascading search: (1) S2 180d <25%, (2) S2 180d <60%, (3) S2 365d <60%, (4) Landsat 8/9 365d <60%
        search_tiers: list[tuple[str, int, float]] = [
            (SENSOR_S2, 180, 25.0),
            (SENSOR_S2, 180, 60.0),
            (SENSOR_S2, 365, 60.0),
            (SENSOR_LANDSAT, 365, 60.0),
        ]
        items: list[Any] = []
        df = pd.DataFrame()
        chosen_sensor = SENSOR_S2
        for cand_sensor, lookback_d, max_cc in search_tiers:
            try:
                it_c, df_c = search_scenes(
                    sensor=cand_sensor,
                    bbox_4326=bbox_4326,
                    start_date=today - timedelta(days=lookback_d),
                    end_date=today,
                    max_cloud_cover=max_cc,
                    min_coverage_pct=0.0,
                )
                if it_c and not df_c.empty:
                    items, df, chosen_sensor = it_c, df_c, cand_sensor
                    break
            except Exception as tier_exc:
                logger.warning("GNSS optical tier (%s, %dd, <%d%%) failed: %s", cand_sensor, lookback_d, int(max_cc), tier_exc)

        if not items or df.empty:
            fallback["error"] = "No cloud-free Sentinel-2 or Landsat 8/9 scenes found in the last 12 months."
            logger.warning("GNSS optical obstacle search returned no scenes for (%.5f, %.5f)", lat_deg, lon_deg)
            return fallback

        cc_vals = df["cloud_cover"].fillna(50.0).to_numpy(dtype=np.float64)
        cand_order = np.argsort(cc_vals)[:3]

        is_landsat = chosen_sensor == SENSOR_LANDSAT
        req_bands = (
            ["red", "green", "blue", "nir08", "swir16", "qa_pixel"]
            if is_landsat
            else ["B04", "B03", "B02", "B08", "B11", "SCL"]
        )
        rgb_band_names = ("red", "green", "blue") if is_landsat else ("B04", "B03", "B02")
        nir_band_name = "nir08" if is_landsat else "B08"
        green_band_name = "green" if is_landsat else "B03"
        swir1_band_name = "swir16" if is_landsat else "B11"
        load_res = 30 if is_landsat else 10

        def _render_rgb_uri(
            ds_rgb: Any,
            x_r: np.ndarray,
            y_r: np.ndarray,
            *,
            target_dim: int = 560,
        ) -> tuple[np.ndarray, str, list[list[float]]]:
            from PIL import Image

            r_arr = np.asarray(ds_rgb[rgb_band_names[0]].values, dtype=np.float32)
            g_arr = np.asarray(ds_rgb[rgb_band_names[1]].values, dtype=np.float32)
            b_arr = np.asarray(ds_rgb[rgb_band_names[2]].values, dtype=np.float32)
            valid_rgb = (
                np.isfinite(r_arr)
                & np.isfinite(g_arr)
                & np.isfinite(b_arr)
                & ~((r_arr <= 0.0) & (g_arr <= 0.0) & (b_arr <= 0.0))
            )
            rgb_u8_out = stretch_natural_rgb_uint8(
                r_arr,
                g_arr,
                b_arr,
                valid_mask=valid_rgb,
                gamma=1.18,
                bg_rgb=(226, 232, 240),
            )
            rgba_rgb = np.dstack([rgb_u8_out, np.where(valid_rgb, 255, 0).astype(np.uint8)])
            rgba_north = rgba_rgb[::-1, :, :] if (y_r.size > 1 and y_r[0] < y_r[-1]) else rgba_rgb
            rgba_sharp = _resize_rgba_to_bounds(
                rgba_north,
                min_dim=int(target_dim),
                max_dim=max(int(target_dim), 600),
                resample=Image.Resampling.LANCZOS,
            )
            uri_out = _rgba_to_jpeg_or_png_data_uri(rgba_sharp, jpeg_quality=88)
            min_x, max_x = float(np.min(x_r)), float(np.max(x_r))
            min_y, max_y = float(np.min(y_r)), float(np.max(y_r))
            sw_lon, sw_lat = transform_coords(min_x, min_y, target_epsg, EPSG_WGS84)
            ne_lon, ne_lat = transform_coords(max_x, max_y, target_epsg, EPSG_WGS84)
            return rgb_u8_out, uri_out, [[float(sw_lat), float(sw_lon)], [float(ne_lat), float(ne_lon)]]

        last_err: str | None = None
        for idx in cand_order:
            best_group = items[int(idx)]
            scene_date = str(df.iloc[int(idx)]["date_str"])
            try:
                ds = load_scene(
                    sensor=chosen_sensor,
                    item=best_group,
                    bbox_4326=bbox_4326,
                    bands=req_bands,
                    target_epsg=target_epsg,
                    resolution=load_res,
                )
                ds_m, clear_pct = apply_cloud_mask(ds, mask_clouds=True, sensor=chosen_sensor)
                if clear_pct < 15.0 and len(cand_order) > 1 and int(idx) != int(cand_order[-1]):
                    del ds, ds_m
                    continue

                ndvi_da = compute_index(ds_m, "NDVI")
                ndbi_da = compute_index(ds_m, "NDBI")

                x_vals = np.asarray(ndvi_da.coords["x"].values, dtype=np.float64)
                y_vals = np.asarray(ndvi_da.coords["y"].values, dtype=np.float64)
                ndvi_np = np.asarray(ndvi_da.values, dtype=np.float32)
                ndbi_np = np.asarray(ndbi_da.values, dtype=np.float32)
                green_np = np.asarray(ds_m[green_band_name].values, dtype=np.float32) if green_band_name in ds_m else None
                swir1_np = np.asarray(ds_m[swir1_band_name].values, dtype=np.float32) if swir1_band_name in ds_m else None

                # Inner ±350 m bounds + preview RGB
                rgb_u8, rgb_overlay_uri, inner_bounds_4326 = _render_rgb_uri(
                    ds,
                    x_vals,
                    y_vals,
                    target_dim=360,
                )
                s2_rgb_bounds_4326 = inner_bounds_4326
                wide_wc_uri: str | None = None
                wide_wc_bounds_4326: list[list[float]] | None = None
                wide_ndvi_uri: str | None = None
                wide_ndvi_bounds_4326: list[list[float]] | None = None
                wc_np: np.ndarray | None = None

                # Unified ±1400 m context layers: Sentinel-2 RGB + NDVI + ESA WorldCover 10 m
                try:
                    ds_wide = load_scene(
                        sensor=chosen_sensor,
                        item=best_group,
                        bbox_4326=wide_bbox_4326,
                        bands=list(rgb_band_names) + [nir_band_name],
                        target_epsg=target_epsg,
                        resolution=load_res,
                    )
                    wx = np.asarray(ds_wide[rgb_band_names[0]].coords["x"].values, dtype=np.float64)
                    wy = np.asarray(ds_wide[rgb_band_names[0]].coords["y"].values, dtype=np.float64)
                    _, wide_uri, wide_bnds = _render_rgb_uri(
                        ds_wide,
                        wx,
                        wy,
                        target_dim=560,
                    )
                    if wide_uri and wide_bnds:
                        rgb_overlay_uri = wide_uri
                        s2_rgb_bounds_4326 = wide_bnds

                    # Wide ±1400 m NDVI directly from B04/red & B08/nir08 of the same scene
                    try:
                        red_w = np.asarray(ds_wide[rgb_band_names[0]].values, dtype=np.float32)
                        nir_w = np.asarray(ds_wide[nir_band_name].values, dtype=np.float32)
                        denom_w = nir_w + red_w
                        valid_w = np.isfinite(red_w) & np.isfinite(nir_w) & (np.abs(denom_w) > 1e-6)
                        ndvi_w = np.where(valid_w, (nir_w - red_w) / np.where(valid_w, denom_w, 1.0), np.nan).astype(np.float32)
                        wide_ndvi_uri = _build_ndvi_overlay_png(ndvi_w, y_coords=wy)
                        if wide_ndvi_uri and wide_bnds:
                            wide_ndvi_bounds_4326 = wide_bnds
                    except Exception as ndvi_w_exc:
                        logger.warning("Wider ±1400 m NDVI overlay build failed: %s", ndvi_w_exc)

                    # Single ±1400 m ESA WorldCover 10 m read -> wide overlay + inner ±350 m sub-window
                    try:
                        wc_wide = fetch_esa_worldcover_grid(
                            wide_bbox_4326, wx, wy, target_epsg=target_epsg, timeout_s=10.0
                        )
                        if wc_wide is not None:
                            wide_wc_uri = _build_worldcover_overlay_png(wc_wide, y_coords=wy)
                            if wide_wc_uri and wide_bnds:
                                wide_wc_bounds_4326 = wide_bnds
                            ix_idx = np.argmin(np.abs(wx[:, None] - x_vals[None, :]), axis=0)
                            iy_idx = np.argmin(np.abs(wy[:, None] - y_vals[None, :]), axis=0)
                            wc_np = wc_wide[np.ix_(iy_idx, ix_idx)].copy()
                    except Exception as wc_w_exc:
                        logger.warning("Wider ±1400 m WorldCover read failed: %s", wc_w_exc)

                    del ds_wide
                except Exception as wide_exc:
                    logger.warning("Wider ±1400 m context load fell back to inner bbox: %s", wide_exc)

                # Fallback to inner ±350 m WorldCover read only if wide read did not yield wc_np
                if wc_np is None:
                    wc_np = fetch_esa_worldcover_grid(
                        bbox_4326, x_vals, y_vals, target_epsg=target_epsg, timeout_s=15.0
                    )
                    if wc_np is None:
                        wc_np = fetch_esa_worldcover_grid(
                            bbox_4326, x_vals, y_vals, target_epsg=target_epsg, timeout_s=15.0
                        )
                    if wc_np is not None and wide_wc_uri is None:
                        wide_wc_uri = _build_worldcover_overlay_png(wc_np, y_coords=y_vals)
                        wide_wc_bounds_4326 = inner_bounds_4326

                if wide_ndvi_uri is None:
                    wide_ndvi_uri = _build_ndvi_overlay_png(ndvi_np, y_coords=y_vals)
                    wide_ndvi_bounds_4326 = inner_bounds_4326

                osm_ok = bool(isinstance(osm_res, dict) and osm_res.get("ok"))
                osm_trees_list = (osm_res.get("trees") or []) if osm_ok else []
                osm_tree_rows_list = (osm_res.get("tree_rows") or []) if osm_ok else []
                lidar_ok = bool(isinstance(lidar_data, dict) and lidar_data.get("ok") and lidar_data.get("ndsm_grid") is not None)

                prebuilt_obs_h: np.ndarray | None = None
                prebuilt_obs_cls: np.ndarray | None = None
                change_overlay_uri: str | None = None
                change_overlay_bounds: list[list[float]] | None = None
                meta_canopy_eff: np.ndarray | None = None

                if lidar_ok and lidar_data is not None:
                    # High-Precision 2 m GURS LiDAR + Live OSM + Sentinel-2 Dynamic Change Detection
                    x_eff = np.asarray(lidar_data["x_coords"], dtype=np.float64)
                    y_eff = np.asarray(lidar_data["y_coords"], dtype=np.float64)
                    lidar_res = float(lidar_data.get("res_m") or 2.0)
                    ix_l = np.argmin(np.abs(x_vals[:, None] - x_eff[None, :]), axis=0)
                    iy_l = np.argmin(np.abs(y_vals[:, None] - y_eff[None, :]), axis=0)
                    ndvi_eff = ndvi_np[np.ix_(iy_l, ix_l)].copy()
                    ndbi_eff = ndbi_np[np.ix_(iy_l, ix_l)].copy()
                    wc_eff = wc_np[np.ix_(iy_l, ix_l)].copy() if wc_np is not None else None
                    green_eff = green_np[np.ix_(iy_l, ix_l)].copy() if green_np is not None else None
                    swir1_eff = swir1_np[np.ix_(iy_l, ix_l)].copy() if swir1_np is not None else None

                    if osm_ok:
                        _, _, osm_bldg_h_eff, osm_polys_metric = _rasterize_osm_buildings_5m(
                            osm_res.get("buildings") or [],
                            sta_e,
                            sta_n,
                            target_epsg,
                            radius_m=float(radius_m),
                            res_m=lidar_res,
                        )
                        if osm_bldg_h_eff.shape != (y_eff.size, x_eff.size):
                            from PIL import Image

                            osm_bldg_h_eff = np.asarray(
                                Image.fromarray(osm_bldg_h_eff.astype(np.float32), mode="F").resize(
                                    (int(x_eff.size), int(y_eff.size)), resample=Image.Resampling.NEAREST
                                ),
                                dtype=np.float32,
                            )
                        osm_tree_h_eff = _rasterize_osm_trees_5m(
                            osm_trees_list,
                            osm_tree_rows_list,
                            x_eff,
                            y_eff,
                            target_epsg,
                        )
                        exact_bldg_dist, _ = _compute_osm_nearfield_and_dist(
                            osm_polys_metric,
                            sta_e,
                            sta_n,
                            ant_height_m=ant_height_m,
                            near_radius_m=35.0,
                        )
                    else:
                        osm_bldg_h_eff = None
                        osm_tree_h_eff = None
                        osm_polys_metric = None
                        exact_bldg_dist = None

                    lf = compute_lidar_dynamic_fusion(
                        lidar_data,
                        osm_bldg_h_2m=osm_bldg_h_eff,
                        osm_tree_h_2m=osm_tree_h_eff,
                        osm_polys_metric=osm_polys_metric,
                        ndvi_2m=ndvi_eff,
                        ndbi_2m=ndbi_eff,
                        station_e=sta_e,
                        station_n=sta_n,
                        scene_date=scene_date,
                        dynamic_update=bool(lidar_dynamic_update),
                    )
                    prebuilt_obs_h = lf["obs_h"]
                    prebuilt_obs_cls = lf["obs_cls"]
                    cleared_canopy_mask = lf["cleared_canopy_mask"]
                    new_building_mask = lf["new_building_mask"]
                    change_det = lf["summary"]
                    change_overlay_uri = lf["change_overlay_uri"]
                    lc_source = change_det["canopy_source"]
                    min_dist_eff = 2.0
                    sw_lon2, sw_lat2 = transform_coords(float(np.min(x_eff)), float(np.min(y_eff)), target_epsg, EPSG_WGS84)
                    ne_lon2, ne_lat2 = transform_coords(float(np.max(x_eff)), float(np.max(y_eff)), target_epsg, EPSG_WGS84)
                    open_sky_bounds_eff = [[float(sw_lat2), float(sw_lon2)], [float(ne_lat2), float(ne_lon2)]]
                    change_overlay_bounds = open_sky_bounds_eff if change_overlay_uri else None
                    osm_bldg_h_5m = osm_bldg_h_eff
                    osm_tree_h_5m = osm_tree_h_eff

                    obs_mask, obs_cls = compute_obstacle_mask_from_s2_indices(
                        ndvi_eff,
                        ndbi_eff,
                        x_eff,
                        y_eff,
                        sta_e,
                        sta_n,
                        ant_height_m=ant_height_m,
                        min_dist_m=min_dist_eff,
                        max_dist_m=float(radius_m),
                        osm_available=osm_ok,
                        osm_polys_metric=osm_polys_metric,
                        prebuilt_obs_h=prebuilt_obs_h,
                        prebuilt_obs_cls=prebuilt_obs_cls,
                    )
                else:
                    if osm_ok:
                        x_5m, y_5m, osm_bldg_h_5m, osm_polys_metric = _rasterize_osm_buildings_5m(
                            osm_res.get("buildings") or [],
                            sta_e,
                            sta_n,
                            target_epsg,
                            radius_m=float(radius_m),
                            res_m=5.0,
                        )
                        osm_tree_h_5m = _rasterize_osm_trees_5m(
                            osm_trees_list,
                            osm_tree_rows_list,
                            x_5m,
                            y_5m,
                            target_epsg,
                        )
                        ix_5 = np.argmin(np.abs(x_vals[:, None] - x_5m[None, :]), axis=0)
                        iy_5 = np.argmin(np.abs(y_vals[:, None] - y_5m[None, :]), axis=0)
                        ndvi_eff = ndvi_np[np.ix_(iy_5, ix_5)].copy()
                        ndbi_eff = ndbi_np[np.ix_(iy_5, ix_5)].copy()
                        wc_eff = wc_np[np.ix_(iy_5, ix_5)].copy() if wc_np is not None else None
                        green_eff = green_np[np.ix_(iy_5, ix_5)].copy() if green_np is not None else None
                        swir1_eff = swir1_np[np.ix_(iy_5, ix_5)].copy() if swir1_np is not None else None
                        x_eff, y_eff = x_5m, y_5m
                        exact_bldg_dist, _ = _compute_osm_nearfield_and_dist(
                            osm_polys_metric,
                            sta_e,
                            sta_n,
                            ant_height_m=ant_height_m,
                            near_radius_m=35.0,
                        )
                        min_dist_eff = 3.0
                        sw_lon5, sw_lat5 = transform_coords(float(np.min(x_eff)), float(np.min(y_eff)), target_epsg, EPSG_WGS84)
                        ne_lon5, ne_lat5 = transform_coords(float(np.max(x_eff)), float(np.max(y_eff)), target_epsg, EPSG_WGS84)
                        open_sky_bounds_eff = [[float(sw_lat5), float(sw_lon5)], [float(ne_lat5), float(ne_lon5)]]
                    else:
                        osm_bldg_h_5m = None
                        osm_tree_h_5m = None
                        osm_polys_metric = None
                        ndvi_eff, ndbi_eff = ndvi_np, ndbi_np
                        wc_eff, green_eff, swir1_eff = wc_np, green_np, swir1_np
                        x_eff, y_eff = x_vals, y_vals
                        exact_bldg_dist = None
                        min_dist_eff = 10.0
                        open_sky_bounds_eff = inner_bounds_4326

                    # Optional Meta / WRI Global Canopy Height (1 m -> max-reduced onto 5 m local grid via GEE, 12 s timeout)
                    meta_canopy_status = "GEE nedostopen"
                    meta_canopy_overlay_uri: str | None = None
                    meta_canopy_overlay_bounds: list[list[float]] | None = None
                    try:
                        from gee_engine import fetch_meta_canopy_height_grid

                        meta_canopy_eff, meta_canopy_status = fetch_meta_canopy_height_grid(
                            lat_deg,
                            lon_deg,
                            radius_m=float(radius_m),
                            grid_res_m=5.0 if osm_ok else float(load_res),
                            target_epsg=target_epsg,
                            x_coords=x_eff,
                            y_coords=y_eff,
                            timeout_s=12.0,
                        )
                    except Exception as meta_exc:
                        logger.debug("Meta/WRI 1m Canopy Height unavailable: %s", meta_exc)
                        meta_canopy_eff = None
                        meta_canopy_status = f"GEE nedostopen ({str(meta_exc)[:80]})"

                    if meta_canopy_eff is not None and np.any(meta_canopy_eff >= 2.0):
                        try:
                            mh = np.asarray(meta_canopy_eff, dtype=np.float32)
                            if y_eff.size >= 2 and float(y_eff[0]) < float(y_eff[-1]):
                                mh = mh[::-1, :]
                            rgba_m = np.zeros((mh.shape[0], mh.shape[1], 4), dtype=np.uint8)
                            m_tree = np.isfinite(mh) & (mh >= 2.0)
                            if np.any(m_tree):
                                t_norm = np.clip((mh[m_tree] - 2.0) / 23.0, 0.0, 1.0)
                                # Crisp emerald (#86EFAC) -> vibrant green (#22C55E) -> deep forest (#14532D)
                                r_ch = np.where(t_norm < 0.4, 134.0 + (34.0 - 134.0) * (t_norm / 0.4), 34.0 + (20.0 - 34.0) * ((t_norm - 0.4) / 0.6))
                                g_ch = np.where(t_norm < 0.4, 239.0 + (197.0 - 239.0) * (t_norm / 0.4), 197.0 + (83.0 - 197.0) * ((t_norm - 0.4) / 0.6))
                                b_ch = np.where(t_norm < 0.4, 172.0 + (94.0 - 172.0) * (t_norm / 0.4), 94.0 + (45.0 - 94.0) * ((t_norm - 0.4) / 0.6))
                                a_ch = 155.0 + 65.0 * t_norm
                                rgba_m[m_tree, 0] = np.clip(r_ch, 0, 255).astype(np.uint8)
                                rgba_m[m_tree, 1] = np.clip(g_ch, 0, 255).astype(np.uint8)
                                rgba_m[m_tree, 2] = np.clip(b_ch, 0, 255).astype(np.uint8)
                                rgba_m[m_tree, 3] = np.clip(a_ch, 0, 255).astype(np.uint8)
                                meta_canopy_overlay_uri = _rgba_to_png_data_uri(rgba_m)
                                meta_canopy_overlay_bounds = open_sky_bounds_eff
                        except Exception:
                            meta_canopy_overlay_uri = None
                            meta_canopy_overlay_bounds = None

                    # Dynamic Change Cross-Check against latest Sentinel-2 NDVI & NDBI
                    cleared_canopy_mask, new_building_mask, change_det = compute_dynamic_change_detection(
                        ndvi_eff,
                        ndbi_eff,
                        x_eff,
                        y_eff,
                        sta_e,
                        sta_n,
                        osm_bldg_h_arr=osm_bldg_h_5m,
                        osm_tree_h_arr=osm_tree_h_5m,
                        meta_canopy_h_arr=meta_canopy_eff,
                        worldcover_arr=wc_eff,
                        scene_date=scene_date,
                        osm_available=osm_ok,
                    )
                    if change_det.get("has_notable_change"):
                        try:
                            from lidar_gurs import build_change_overlay_png

                            change_overlay_uri = build_change_overlay_png(
                                new_building_mask, cleared_canopy_mask, y_coords=y_eff
                            )
                            change_overlay_bounds = open_sky_bounds_eff if change_overlay_uri else None
                        except Exception:
                            change_overlay_uri = None

                    ix0_eff = int(np.argmin(np.abs(x_eff - float(sta_e)))) if x_eff.size else 0
                    iy0_eff = int(np.argmin(np.abs(y_eff - float(sta_n)))) if y_eff.size else 0

                    _, _, lc_source = classify_surface_obstruction_heights(
                        ndvi_eff,
                        ndbi_eff,
                        worldcover_arr=wc_eff,
                        green_refl=green_eff,
                        swir1_refl=swir1_eff,
                        canopy_h_m=canopy_h_m,
                        building_h_m=building_h_m,
                        osm_bldg_h_arr=osm_bldg_h_5m,
                        osm_available=osm_ok,
                        station_idx=(iy0_eff, ix0_eff),
                        osm_tree_h_arr=osm_tree_h_5m,
                        meta_canopy_h_arr=meta_canopy_eff,
                        cleared_canopy_mask=cleared_canopy_mask,
                    )
                    if meta_canopy_eff is None and "Meta/WRI" not in str(lc_source):
                        lc_source = f"{lc_source} (Meta/WRI GEE nedostopen)"
                    obs_mask, obs_cls = compute_obstacle_mask_from_s2_indices(
                        ndvi_eff,
                        ndbi_eff,
                        x_eff,
                        y_eff,
                        sta_e,
                        sta_n,
                        worldcover_arr=wc_eff,
                        green_refl=green_eff,
                        swir1_refl=swir1_eff,
                        ant_height_m=ant_height_m,
                        canopy_h_m=canopy_h_m,
                        building_h_m=building_h_m,
                        min_dist_m=min_dist_eff,
                        max_dist_m=float(radius_m),
                        osm_bldg_h_arr=osm_bldg_h_5m,
                        osm_available=osm_ok,
                        osm_polys_metric=osm_polys_metric,
                        osm_tree_h_arr=osm_tree_h_5m,
                        meta_canopy_h_arr=meta_canopy_eff,
                        cleared_canopy_mask=cleared_canopy_mask,
                    )

                del ds, ds_m, ndvi_da, ndbi_da
                gc.collect()

                return {
                    "obstacle_mask_deg": obs_mask,
                    "ok": True,
                    "scene_date": scene_date,
                    "sensor_used": "Landsat 8/9" if is_landsat else "Sentinel-2",
                    "landcover_source": lc_source,
                    "rgb_u8": rgb_u8,
                    "s2_rgb_overlay_uri": rgb_overlay_uri,
                    "s2_rgb_bounds_4326": s2_rgb_bounds_4326,
                    "worldcover_overlay_uri": wide_wc_uri,
                    "worldcover_bounds_4326": wide_wc_bounds_4326,
                    "ndvi_overlay_uri": wide_ndvi_uri,
                    "ndvi_bounds_4326": wide_ndvi_bounds_4326,
                    "context_bounds_4326": s2_rgb_bounds_4326,
                    "open_sky_bounds_4326": open_sky_bounds_eff,
                    "overlay_bounds_4326": open_sky_bounds_eff,
                    "obs_cls": obs_cls,
                    "prebuilt_obs_h": prebuilt_obs_h,
                    "lidar_active": lidar_ok,
                    "change_overlay_uri": change_overlay_uri,
                    "change_overlay_bounds_4326": change_overlay_bounds,
                    "worldcover_arr": wc_eff,
                    "green_refl": green_eff,
                    "swir1_refl": swir1_eff,
                    "ndvi_arr": ndvi_eff,
                    "ndbi_arr": ndbi_eff,
                    "x_coords": x_eff,
                    "y_coords": y_eff,
                    "osm_bldg_h_arr": osm_bldg_h_5m,
                    "osm_tree_h_arr": osm_tree_h_5m,
                    "meta_canopy_h_arr": meta_canopy_eff,
                    "meta_canopy_available": meta_canopy_eff is not None,
                    "meta_canopy_status": meta_canopy_status,
                    "meta_canopy_overlay_uri": meta_canopy_overlay_uri,
                    "meta_canopy_bounds_4326": meta_canopy_overlay_bounds,
                    "cleared_canopy_mask": cleared_canopy_mask,
                    "new_building_mask": new_building_mask,
                    "change_detection": change_det,
                    "osm_available": osm_ok,
                    "osm_buildings_count": len(osm_polys_metric) if osm_polys_metric else 0,
                    "osm_trees_count": len(osm_trees_list),
                    "osm_tree_rows_count": len(osm_tree_rows_list),
                    "osm_source": osm_res.get("source") if osm_ok else None,
                    "dist_to_building_m_exact": exact_bldg_dist,
                    "station_e": sta_e,
                    "station_n": sta_n,
                    "target_epsg": target_epsg,
                    "error": None,
                }
            except Exception as inner_exc:
                last_err = str(inner_exc)
                logger.warning("GNSS optical load failed for %s (%s): %s", chosen_sensor, scene_date, inner_exc)
                continue

        fallback["error"] = last_err or "Failed to load Sentinel-2 / Landsat optical clip."
        return fallback
    except Exception as exc:
        logger.exception("GNSS optical obstacle loader failed: %s", exc)
        fallback["error"] = str(exc)
        return fallback


# ---------------------------------------------------------------------------
# 3. Strict Geodetic ENU DOP Computation & Optimal Measurement Windows
# ---------------------------------------------------------------------------
def compute_dop_from_az_el(
    az_deg_list: Sequence[float],
    el_deg_list: Sequence[float],
) -> tuple[float, float, float, float]:
    """Compute exact ``(HDOP, VDOP, PDOP, GDOP)`` from topocentric ENU design matrix ``H``."""
    n = len(az_deg_list)
    if n < 4:
        return (float("nan"), float("nan"), float("nan"), float("nan"))

    az = np.radians(np.asarray(az_deg_list, dtype=np.float64))
    el = np.radians(np.asarray(el_deg_list, dtype=np.float64))
    cos_el = np.cos(el)

    h_mat = np.column_stack(
        [
            cos_el * np.sin(az),  # East
            cos_el * np.cos(az),  # North
            np.sin(el),           # Up
            np.ones(n, dtype=np.float64),  # Receiver clock bias
        ]
    )
    normal = h_mat.T @ h_mat
    try:
        if np.linalg.cond(normal) > 1e10:
            return (float("nan"), float("nan"), float("nan"), float("nan"))
        q_mat = np.linalg.inv(normal)
    except np.linalg.LinAlgError:
        return (float("nan"), float("nan"), float("nan"), float("nan"))

    q_ee, q_nn, q_uu, q_tt = float(q_mat[0, 0]), float(q_mat[1, 1]), float(q_mat[2, 2]), float(q_mat[3, 3])
    if q_ee < 0.0 or q_nn < 0.0 or q_uu < 0.0 or q_tt < 0.0:
        return (float("nan"), float("nan"), float("nan"), float("nan"))

    hdop = math.sqrt(q_ee + q_nn)
    vdop = math.sqrt(q_uu)
    pdop = math.sqrt(q_ee + q_nn + q_uu)
    gdop = math.sqrt(q_ee + q_nn + q_uu + q_tt)

    if pdop > 1000.0:
        return (float("nan"), float("nan"), float("nan"), float("nan"))
    return (round(hdop, 2), round(vdop, 2), round(pdop, 2), round(gdop, 2))


def compute_dop_full(
    az_deg_list: Sequence[float],
    el_deg_list: Sequence[float],
) -> dict[str, float]:
    """Compute exact ``GDOP``, ``PDOP``, ``HDOP``, ``VDOP``, and ``TDOP`` via ``Q = (H^T H)^-1``."""
    nan_d = {"GDOP": float("nan"), "PDOP": float("nan"), "HDOP": float("nan"), "VDOP": float("nan"), "TDOP": float("nan")}
    n = len(az_deg_list)
    if n < 4:
        return nan_d

    az = np.radians(np.asarray(az_deg_list, dtype=np.float64))
    el = np.radians(np.asarray(el_deg_list, dtype=np.float64))
    cos_el = np.cos(el)
    h_mat = np.column_stack(
        [
            cos_el * np.sin(az),
            cos_el * np.cos(az),
            np.sin(el),
            np.ones(n, dtype=np.float64),
        ]
    )
    normal = h_mat.T @ h_mat
    try:
        if np.linalg.cond(normal) > 1e10:
            return nan_d
        q_mat = np.linalg.inv(normal)
    except np.linalg.LinAlgError:
        return nan_d

    q_ee, q_nn, q_uu, q_tt = float(q_mat[0, 0]), float(q_mat[1, 1]), float(q_mat[2, 2]), float(q_mat[3, 3])
    if q_ee < 0.0 or q_nn < 0.0 or q_uu < 0.0 or q_tt < 0.0:
        return nan_d

    pdop = math.sqrt(q_ee + q_nn + q_uu)
    if pdop > 1000.0:
        return nan_d
    return {
        "GDOP": round(math.sqrt(q_ee + q_nn + q_uu + q_tt), 2),
        "PDOP": round(pdop, 2),
        "HDOP": round(math.sqrt(q_ee + q_nn), 2),
        "VDOP": round(math.sqrt(q_uu), 2),
        "TDOP": round(math.sqrt(q_tt), 2),
    }


def compute_gnss_ephemeris_window(
    lat_deg: float,
    lon_deg: float,
    h_m: float,
    plan_date: date,
    *,
    constellations: Sequence[str] = CONSTELLATIONS,
    cutoff_deg: float = 15.0,
    start_hour: int = 0,
    end_hour: int = 24,
    step_minutes: int = 15,
    session_step_minutes: int = 10,
    tz_name: str = "Europe/Ljubljana",
    horizon_mask_deg: np.ndarray | None = None,
    use_live_tle: bool = True,
    force_refresh_tle: bool = False,
) -> dict[str, Any]:
    """Compute time-stepped SGP4 GNSS visibility & full DOP (24 h @ 15 min + session @ 10 min)."""
    sel_const = tuple(c for c in constellations if c in CONSTELLATIONS) or CONSTELLATIONS
    try:
        tz = timezone.utc if tz_name == "UTC" else ZoneInfo(tz_name)
    except Exception:
        tz = timezone.utc

    tle_cat = fetch_gnss_tle_catalog(sel_const, force_refresh=force_refresh_tle) if use_live_tle else {
        "tles": {},
        "source_name": "Nominalna Walker konstelacija (offline rezerva)",
        "source_name_en": "Nominal Walker constellation (offline fallback)",
        "source_url": CELESTRAK_BASE_URL,
        "source_kind": "nominal_walker",
        "ephemeris_epoch_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "satellite_counts": {c: int(_WALKER_SPECS[c]["n_planes"] * _WALKER_SPECS[c]["sats_per_plane"]) for c in CONSTELLATIONS},
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }

    mask_arr = (
        np.maximum(float(cutoff_deg), np.asarray(horizon_mask_deg, dtype=np.float64))
        if horizon_mask_deg is not None and len(horizon_mask_deg) == N_AZ_SECTORS
        else np.full(N_AZ_SECTORS, float(cutoff_deg), dtype=np.float64)
    )

    def _eval_grid(epochs_local: list[datetime]) -> tuple[pd.DataFrame, list[list[dict[str, Any]]], str]:
        ep_utc = [dt.astimezone(timezone.utc) for dt in epochs_local]
        ep_sats, orb_src = propagate_gnss_constellations(
            sel_const,
            lat_deg=lat_deg,
            lon_deg=lon_deg,
            h_m=h_m,
            epochs_utc=ep_utc,
            use_live_tle=use_live_tle,
            tle_catalog=tle_cat,
        )
        rows_g: list[dict[str, Any]] = []
        states_g: list[list[dict[str, Any]]] = []
        for idx, sat_list in enumerate(ep_sats):
            vis_az: list[float] = []
            vis_el: list[float] = []
            st_list: list[dict[str, Any]] = []
            for sat in sat_list:
                az_v = float(sat["az_deg"])
                el_v = float(sat["el_deg"])
                sec = int(az_v // SECTOR_WIDTH_DEG) % N_AZ_SECTORS
                is_vis = el_v >= float(mask_arr[sec])
                if is_vis:
                    vis_az.append(az_v)
                    vis_el.append(el_v)
                st_list.append(
                    {
                        **sat,
                        "visible_real": is_vis,
                        "blocked_by_obstacle": (el_v >= float(cutoff_deg)) and (not is_vis),
                    }
                )
            dops = compute_dop_full(vis_az, vis_el)
            rows_g.append(
                {
                    "time_str": epochs_local[idx].strftime("%H:%M"),
                    "utc_str": ep_utc[idx].strftime("%H:%M"),
                    "visible_real": len(vis_az),
                    "GDOP": dops["GDOP"],
                    "PDOP": dops["PDOP"],
                    "HDOP": dops["HDOP"],
                    "VDOP": dops["VDOP"],
                    "TDOP": dops["TDOP"],
                }
            )
            states_g.append(st_list)
        return pd.DataFrame(rows_g), states_g, orb_src

    day_start = datetime(plan_date.year, plan_date.month, plan_date.day, 0, 0, tzinfo=tz)
    n_24 = max(24, int(1440 // max(int(step_minutes), 5)))
    ep_24 = [day_start + timedelta(minutes=i * int(step_minutes)) for i in range(n_24)]
    df_24, states_24, orb_src = _eval_grid(ep_24)

    sh = max(0, min(23, int(start_hour)))
    eh = max(sh + 1, min(24, int(end_hour)))
    sess_mins = (eh - sh) * 60
    s_step = max(5, int(session_step_minutes))
    n_sess = max(2, int(sess_mins // s_step) + 1)
    sess_start = day_start + timedelta(hours=sh)
    ep_sess = [sess_start + timedelta(minutes=i * s_step) for i in range(n_sess)]
    df_sess, states_sess, _ = _eval_grid(ep_sess)

    ephemeris_meta = {
        "source_name": tle_cat.get("source_name", ""),
        "source_name_en": tle_cat.get("source_name_en", tle_cat.get("source_name", "")),
        "source_url": tle_cat.get("source_url", CELESTRAK_BASE_URL),
        "source_kind": tle_cat.get("source_kind", orb_src),
        "ephemeris_epoch_utc": tle_cat.get("ephemeris_epoch_utc", ""),
        "satellite_counts": dict(tle_cat.get("satellite_counts") or {}),
        "fetched_at_utc": tle_cat.get("fetched_at_utc", ""),
    }
    return {
        "orbit_source": orb_src,
        "ephemeris_meta": ephemeris_meta,
        "timeline_df": df_24,
        "epoch_sat_states": states_24,
        "session_timeline_df": df_sess,
        "session_sat_states": states_sess,
    }


def find_optimal_windows(
    timeline_df: pd.DataFrame,
    *,
    max_pdop: float = 2.5,
    min_sats: int = 6,
    step_minutes: int = 15,
) -> list[str]:
    """Identify contiguous optimal GNSS measurement time windows (PDOP <= 2.5 & visible >= 6)."""
    if timeline_df.empty:
        return []

    ok_mask = (
        timeline_df["pdop_real"].notna()
        & (timeline_df["pdop_real"] <= float(max_pdop))
        & (timeline_df["visible_real"] >= int(min_sats))
    ).to_numpy()

    times = timeline_df["time_str"].tolist()
    windows: list[str] = []
    start_i: int | None = None

    def _end_time_str(idx: int) -> str:
        t_parts = times[idx].split(":")
        mins = int(t_parts[0]) * 60 + int(t_parts[1]) + int(step_minutes)
        if mins >= 1440:
            return "24:00"
        return f"{mins // 60:02d}:{mins % 60:02d}"

    for i, flag in enumerate(ok_mask):
        if flag and start_i is None:
            start_i = i
        elif not flag and start_i is not None:
            windows.append(f"{times[start_i]}–{_end_time_str(i - 1)}")
            start_i = None
    if start_i is not None:
        windows.append(f"{times[start_i]}–{_end_time_str(len(ok_mask) - 1)}")

    return windows


# ---------------------------------------------------------------------------
# 4. Complete 24-Hour GNSS Mission Planning Pipeline
# ---------------------------------------------------------------------------
def run_gnss_mission_plan(
    *,
    lat_deg: float,
    lon_deg: float,
    plan_date: date,
    constellations: Sequence[str] = CONSTELLATIONS,
    cutoff_deg: float = 15.0,
    ant_height_m: float = 2.0,
    station_height_override_m: float | None = None,
    canopy_h_m: float = 20.0,
    building_h_m: float = 14.0,
    use_dem: bool = True,
    use_s2_obstacles: bool = True,
    use_live_tle: bool = True,
    force_refresh_tle: bool = False,
    tz_name: str = "Europe/Ljubljana",
    step_minutes: int = 15,
    session_start_hour: int = 6,
    session_end_hour: int = 18,
    target_epsg: str = CRS_D96TM,
    photo_obstruction: dict[str, Any] | None = None,
    lidar_data: dict[str, Any] | None = None,
    lidar_dynamic_update: bool = True,
    auto_fetch_lidar: bool = False,
    method_hint: str = "auto",
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Run complete 24-hour geodetic GNSS mission planning with SGP4 + DEM + Sentinel-2 + optional GURS LiDAR & Field Photo."""

    def _prog(frac: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(frac, msg)

    if not target_epsg or str(target_epsg).strip().lower() == "auto":
        target_epsg, _ = get_best_metric_crs(lat_deg, lon_deg, mode="auto")

    sel_const = [c for c in constellations if c in CONSTELLATIONS] or list(CONSTELLATIONS)
    sta_e, sta_n = transform_coords(lon_deg, lat_deg, EPSG_WGS84, target_epsg)

    # Optional automatic on-demand ARSO/GURS LiDAR fetch for Slovenia when no manual LiDAR was uploaded
    lidar_fallback_note_sl: str | None = None
    lidar_fallback_note_en: str | None = None
    lidar_status: str = "manual" if (isinstance(lidar_data, dict) and lidar_data.get("ok")) else "disabled"
    lidar_diagnostic: str = ""
    lidar_diagnostic_en: str = ""
    lidar_tiles_loaded: list[str] = (
        list(lidar_data.get("tile_codes") or ([lidar_data["tile_code"]] if lidar_data.get("tile_code") else []))
        if isinstance(lidar_data, dict) and lidar_data.get("ok")
        else []
    )
    if lidar_data is None and auto_fetch_lidar:
        try:
            from lidar_gurs import fetch_arso_lidar_tiles

            auto_res = fetch_arso_lidar_tiles(
                lat_deg,
                lon_deg,
                radius_m=350.0,
                res_m=2.0,
                timeout_s=45.0,
                progress_cb=lambda m: _prog(0.32, m),
            )
            if isinstance(auto_res, dict) and auto_res.get("ok"):
                lidar_data = auto_res
                lidar_status = str(auto_res.get("lidar_status") or "ok")
                lidar_diagnostic = str(auto_res.get("lidar_diagnostic") or "")
                lidar_diagnostic_en = str(auto_res.get("lidar_diagnostic_en") or "")
                lidar_tiles_loaded = list(
                    auto_res.get("tile_codes")
                    or ([auto_res["tile_code"]] if auto_res.get("tile_code") else [])
                )
            elif isinstance(auto_res, dict):
                lidar_status = str(auto_res.get("lidar_status") or "failed")
                lidar_diagnostic = str(auto_res.get("lidar_diagnostic") or auto_res.get("status_note_sl") or "")
                lidar_diagnostic_en = str(auto_res.get("lidar_diagnostic_en") or auto_res.get("status_note_en") or "")
                if lidar_status == "failed":
                    lidar_fallback_note_sl = lidar_diagnostic
                    lidar_fallback_note_en = lidar_diagnostic_en
            else:
                lidar_status = "outside_slovenia"
        except Exception as exc:
            lidar_status = "failed"
            lidar_diagnostic = f"Samodejni prenos ARSO LiDAR ni uspel: {exc}"
            lidar_diagnostic_en = f"Automatic ARSO LiDAR fetch failed: {exc}"
            lidar_fallback_note_sl = lidar_diagnostic
            lidar_fallback_note_en = lidar_diagnostic_en

    # 1. Horizon Obstruction Mask (Terrain DEM + Local Sentinel-2 / GURS LiDAR Obstacles)
    terrain_mask = np.zeros(N_AZ_SECTORS, dtype=np.float64)
    h_station_m = float(station_height_override_m) if station_height_override_m is not None else 300.0
    dem_ok = False
    dem_ov_info: dict[str, Any] = {
        "dem_relief_overlay_uri": None,
        "dem_bounds_4326": None,
        "dem_min_m": None,
        "dem_max_m": None,
    }
    if use_dem:
        _prog(0.18, "Prenašam Copernicus DEM 30 m (5 km okolica) za terenske ovire...")
        terrain_mask, dem_h_m, dem_ok, dem_ov_info = fetch_copernicus_dem_mask_and_overlay(
            lat_deg,
            lon_deg,
            ant_height_m=ant_height_m,
            radius_m=5000.0,
            overlay_radius_m=1400.0,
            target_epsg=target_epsg,
        )
        if station_height_override_m is None and dem_ok:
            h_station_m = float(dem_h_m)

    if (
        station_height_override_m is None
        and isinstance(lidar_data, dict)
        and lidar_data.get("ok")
        and lidar_data.get("station_dmr_m") is not None
    ):
        h_station_m = float(lidar_data["station_dmr_m"])

    s2_info: dict[str, Any] = {
        "obstacle_mask_deg": np.zeros(N_AZ_SECTORS, dtype=np.float64),
        "ok": False,
        "scene_date": None,
        "rgb_u8": None,
        "obs_cls": None,
        "prebuilt_obs_h": None,
        "lidar_active": False,
        "change_overlay_uri": None,
        "change_overlay_bounds_4326": None,
        "ndvi_arr": None,
        "ndbi_arr": None,
        "x_coords": None,
        "y_coords": None,
        "station_e": sta_e,
        "station_n": sta_n,
        "target_epsg": target_epsg,
    }
    has_valid_lidar = bool(isinstance(lidar_data, dict) and lidar_data.get("ok") and lidar_data.get("ndsm_grid") is not None)
    if use_s2_obstacles or has_valid_lidar:
        _prog(
            0.42,
            "Združujem GURS LiDAR (2 m nDSM) z ažurnim OSM in Sentinel-2..."
            if has_valid_lidar
            else "Analiziram zadnji Sentinel-2 (10 m) za gozd in stavbe (350 m okolica)...",
        )
        s2_info = fetch_sentinel2_obstacle_mask(
            lat_deg,
            lon_deg,
            ant_height_m=ant_height_m,
            canopy_h_m=canopy_h_m,
            building_h_m=building_h_m,
            radius_m=350.0,
            target_epsg=target_epsg,
            lidar_data=lidar_data if has_valid_lidar else None,
            lidar_dynamic_update=bool(lidar_dynamic_update),
        )
        # If Sentinel-2 STAC failed but GURS LiDAR is available, run LiDAR + OSM fusion directly!
        if not s2_info.get("ok") and has_valid_lidar and lidar_data is not None:
            osm_fb = _fetch_osm_obstacles(lat_deg, lon_deg, radius_m=380.0)
            osm_ok_fb = bool(isinstance(osm_fb, dict) and osm_fb.get("ok"))
            x_l = np.asarray(lidar_data["x_coords"], dtype=np.float64)
            y_l = np.asarray(lidar_data["y_coords"], dtype=np.float64)
            osm_b_fb = None
            osm_t_fb = None
            osm_p_fb = None
            if osm_ok_fb:
                _, _, osm_b_fb, osm_p_fb = _rasterize_osm_buildings_5m(
                    osm_fb.get("buildings") or [],
                    sta_e,
                    sta_n,
                    target_epsg,
                    radius_m=350.0,
                    res_m=float(lidar_data.get("res_m") or 2.0),
                )
                osm_t_fb = _rasterize_osm_trees_5m(
                    osm_fb.get("trees") or [],
                    osm_fb.get("tree_rows") or [],
                    x_l,
                    y_l,
                    target_epsg,
                )
            lf_fb = compute_lidar_dynamic_fusion(
                lidar_data,
                osm_bldg_h_2m=osm_b_fb,
                osm_tree_h_2m=osm_t_fb,
                osm_polys_metric=osm_p_fb,
                station_e=sta_e,
                station_n=sta_n,
                dynamic_update=bool(lidar_dynamic_update),
            )
            zeros_nd = np.zeros(lf_fb["obs_h"].shape, dtype=np.float32)
            om_fb, oc_fb = compute_obstacle_mask_from_s2_indices(
                zeros_nd,
                zeros_nd,
                x_l,
                y_l,
                sta_e,
                sta_n,
                ant_height_m=ant_height_m,
                min_dist_m=2.0,
                max_dist_m=350.0,
                osm_available=osm_ok_fb,
                osm_polys_metric=osm_p_fb,
                prebuilt_obs_h=lf_fb["obs_h"],
                prebuilt_obs_cls=lf_fb["obs_cls"],
            )
            sw_lon2, sw_lat2 = transform_coords(float(np.min(x_l)), float(np.min(y_l)), target_epsg, EPSG_WGS84)
            ne_lon2, ne_lat2 = transform_coords(float(np.max(x_l)), float(np.max(y_l)), target_epsg, EPSG_WGS84)
            bnds2 = [[float(sw_lat2), float(sw_lon2)], [float(ne_lat2), float(ne_lon2)]]
            s2_info.update(
                {
                    "obstacle_mask_deg": om_fb,
                    "ok": True,
                    "landcover_source": lf_fb["summary"]["canopy_source"],
                    "obs_cls": oc_fb,
                    "prebuilt_obs_h": lf_fb["obs_h"],
                    "lidar_active": True,
                    "change_overlay_uri": lf_fb["change_overlay_uri"],
                    "change_overlay_bounds_4326": bnds2 if lf_fb["change_overlay_uri"] else None,
                    "open_sky_bounds_4326": bnds2,
                    "overlay_bounds_4326": bnds2,
                    "ndvi_arr": zeros_nd,
                    "ndbi_arr": zeros_nd,
                    "x_coords": x_l,
                    "y_coords": y_l,
                    "change_detection": lf_fb["summary"],
                    "osm_available": osm_ok_fb,
                }
            )

    obstacle_mask = np.asarray(s2_info["obstacle_mask_deg"], dtype=np.float64)

    # Optional Field-Photo Vision Obstruction Fusion
    photo_mask = np.zeros(N_AZ_SECTORS, dtype=np.float64)
    photo_conservative_el: float = 0.0
    if isinstance(photo_obstruction, dict) and photo_obstruction.get("available"):
        try:
            est_el = float(photo_obstruction.get("estimated_local_mask_deg") or 0.0)
        except (TypeError, ValueError):
            est_el = 0.0
        est_el = max(0.0, min(75.0, est_el))
        c_dir = str(photo_obstruction.get("compass_dir") or "unknown").strip().upper()
        if est_el > 0.0:
            az_c_deg = (np.arange(N_AZ_SECTORS, dtype=np.float64) + 0.5) * SECTOR_WIDTH_DEG
            if c_dir == "N":
                sec_m = (az_c_deg >= 315.0) | (az_c_deg <= 45.0)
                photo_mask[sec_m] = est_el
            elif c_dir == "E":
                sec_m = (az_c_deg >= 45.0) & (az_c_deg <= 135.0)
                photo_mask[sec_m] = est_el
            elif c_dir == "S":
                sec_m = (az_c_deg >= 135.0) & (az_c_deg <= 225.0)
                photo_mask[sec_m] = est_el
            elif c_dir == "W":
                sec_m = (az_c_deg >= 225.0) & (az_c_deg <= 315.0)
                photo_mask[sec_m] = est_el
            else:
                # 360° / upward or unknown direction -> keep satellite/DEM baseline + conservative scenario
                photo_conservative_el = est_el

    cutoff_arr = np.full(N_AZ_SECTORS, float(cutoff_deg), dtype=np.float64)
    combined_phys_mask = np.maximum(np.maximum(terrain_mask, obstacle_mask), photo_mask)
    total_mask = np.maximum(cutoff_arr, combined_phys_mask)

    # Canonical Sky View Factor (SVF %) & Obstruction % (strictly complementary: SVF + Obstruction == 100.0%)
    svf_pct, obstruction_pct = compute_svf_and_obstruction(combined_phys_mask)
    sky_blocked_pct = obstruction_pct
    obst_only_pct = obstruction_pct

    open_sky_info: dict[str, Any] | None = None
    if s2_info.get("ok") and s2_info.get("ndvi_arr") is not None and s2_info.get("ndbi_arr") is not None:
        try:
            open_sky_info = compute_open_sky_suitability_grid(
                ndvi_arr=s2_info["ndvi_arr"],
                ndbi_arr=s2_info["ndbi_arr"],
                x_coords=s2_info["x_coords"],
                y_coords=s2_info["y_coords"],
                station_e=float(s2_info["station_e"]),
                station_n=float(s2_info["station_n"]),
                worldcover_arr=s2_info.get("worldcover_arr"),
                green_refl=s2_info.get("green_refl"),
                swir1_refl=s2_info.get("swir1_refl"),
                terrain_mask_deg=terrain_mask,
                cutoff_deg=float(cutoff_deg),
                ant_height_m=float(ant_height_m),
                canopy_h_m=float(canopy_h_m),
                building_h_m=float(building_h_m),
                target_epsg=str(s2_info.get("target_epsg") or target_epsg),
                rgb_u8=s2_info.get("rgb_u8"),
                s2_rgb_overlay_uri=s2_info.get("s2_rgb_overlay_uri"),
                s2_rgb_bounds_4326=s2_info.get("s2_rgb_bounds_4326"),
                worldcover_overlay_uri=s2_info.get("worldcover_overlay_uri"),
                worldcover_bounds_4326=s2_info.get("worldcover_bounds_4326"),
                ndvi_overlay_uri=s2_info.get("ndvi_overlay_uri"),
                ndvi_bounds_4326=s2_info.get("ndvi_bounds_4326"),
                station_svf_override=svf_pct,
                osm_bldg_h_arr=s2_info.get("osm_bldg_h_arr"),
                osm_available=bool(s2_info.get("osm_available", False)),
                osm_tree_h_arr=s2_info.get("osm_tree_h_arr"),
                meta_canopy_h_arr=s2_info.get("meta_canopy_h_arr"),
                cleared_canopy_mask=s2_info.get("cleared_canopy_mask"),
                prebuilt_obs_h=s2_info.get("prebuilt_obs_h"),
                prebuilt_obs_cls=s2_info.get("obs_cls") if s2_info.get("prebuilt_obs_h") is not None else None,
                prebuilt_lc_source=s2_info.get("landcover_source") if s2_info.get("prebuilt_obs_h") is not None else None,
            )
        except Exception:
            open_sky_info = None
    if open_sky_info is None:
        open_sky_info = _build_fallback_open_sky_info(
            station_e=float(sta_e),
            station_n=float(sta_n),
            target_epsg=target_epsg,
            svf_pct=svf_pct,
            dem_ok=dem_ok,
            radius_m=350.0,
        )
    if isinstance(open_sky_info, dict):
        open_sky_info.update(dem_ov_info)

    # 2. Fetch CelesTrak GP TLEs (with provenance) & propagate 24h SGP4 orbits
    _prog(0.65, "Računam 24-urne SGP4 orbite GNSS satelitov (GPS, GLONASS, Galileo, BeiDou)...")
    try:
        tz = timezone.utc if tz_name == "UTC" else ZoneInfo(tz_name)
    except Exception:
        tz = timezone.utc

    tle_cat = fetch_gnss_tle_catalog(sel_const, force_refresh=force_refresh_tle) if use_live_tle else {
        "tles": {},
        "source_name": "Nominalna Walker konstelacija (offline rezerva)",
        "source_name_en": "Nominal Walker constellation (offline fallback)",
        "source_url": CELESTRAK_BASE_URL,
        "source_kind": "nominal_walker",
        "ephemeris_epoch_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "satellite_counts": {c: int(_WALKER_SPECS[c]["n_planes"] * _WALKER_SPECS[c]["sats_per_plane"]) for c in CONSTELLATIONS},
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }

    n_steps = max(24, int(1440 // max(int(step_minutes), 5)))
    start_local = datetime(plan_date.year, plan_date.month, plan_date.day, 0, 0, tzinfo=tz)
    epochs_local = [start_local + timedelta(minutes=i * int(step_minutes)) for i in range(n_steps)]
    epochs_utc = [dt.astimezone(timezone.utc) for dt in epochs_local]
    time_labels = [dt.strftime("%H:%M") for dt in epochs_local]

    epochs_sats, orbit_source = propagate_gnss_constellations(
        sel_const,
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        h_m=h_station_m + float(ant_height_m),
        epochs_utc=epochs_utc,
        use_live_tle=use_live_tle,
        tle_catalog=tle_cat,
    )

    # 3. Evaluate Real Obstructed Sky vs. Open Sky & Exact ENU DOP for every epoch
    _prog(0.86, "Računam matriko zasnove ENU in vrednosti GDOP / PDOP / HDOP / VDOP / TDOP...")
    rows: list[dict[str, Any]] = []
    epoch_sat_states: list[list[dict[str, Any]]] = []

    for idx, sat_list in enumerate(epochs_sats):
        open_az: list[float] = []
        open_el: list[float] = []
        real_az: list[float] = []
        real_el: list[float] = []
        per_c = {c: 0 for c in CONSTELLATIONS}
        sat_states: list[dict[str, Any]] = []

        for sat in sat_list:
            az_v = float(sat["az_deg"])
            el_v = float(sat["el_deg"])
            sec = int(az_v // SECTOR_WIDTH_DEG) % N_AZ_SECTORS
            mask_el = float(total_mask[sec])

            is_above_cutoff = el_v >= float(cutoff_deg)
            is_visible_real = el_v >= mask_el

            if is_above_cutoff:
                open_az.append(az_v)
                open_el.append(el_v)
            if is_visible_real:
                real_az.append(az_v)
                real_el.append(el_v)
                c_name = str(sat["constellation"])
                if c_name in per_c:
                    per_c[c_name] += 1

            sat_states.append(
                {
                    "prn": sat["prn"],
                    "sat_name": sat.get("sat_name", sat["prn"]),
                    "constellation": sat["constellation"],
                    "az_deg": az_v,
                    "el_deg": el_v,
                    "slant_range_km": sat.get("slant_range_km"),
                    "visible_real": is_visible_real,
                    "blocked_by_obstacle": is_above_cutoff and (not is_visible_real),
                }
            )

        dop_o = compute_dop_full(open_az, open_el)
        dop_r = compute_dop_full(real_az, real_el)

        rows.append(
            {
                "time_str": time_labels[idx],
                "utc_str": epochs_utc[idx].strftime("%H:%M"),
                "visible_open": len(open_az),
                "visible_real": len(real_az),
                "blocked_count": max(0, len(open_az) - len(real_az)),
                "vis_GPS": per_c["GPS"],
                "vis_GLONASS": per_c["GLONASS"],
                "vis_Galileo": per_c["Galileo"],
                "vis_BeiDou": per_c["BeiDou"],
                "hdop_open": dop_o["HDOP"],
                "vdop_open": dop_o["VDOP"],
                "pdop_open": dop_o["PDOP"],
                "gdop_open": dop_o["GDOP"],
                "tdop_open": dop_o["TDOP"],
                "hdop_real": dop_r["HDOP"],
                "vdop_real": dop_r["VDOP"],
                "pdop_real": dop_r["PDOP"],
                "gdop_real": dop_r["GDOP"],
                "tdop_real": dop_r["TDOP"],
            }
        )
        epoch_sat_states.append(sat_states)

    timeline_df = pd.DataFrame(rows)
    optimal_windows = find_optimal_windows(
        timeline_df, max_pdop=2.5, min_sats=6, step_minutes=step_minutes
    )
    top_windows = find_optimal_gnss_windows(
        timeline_df,
        window_minutes=90,
        step_minutes=step_minutes,
        top_n=3,
        start_hour=int(session_start_hour),
        end_hour=int(session_end_hour),
    )

    valid_pdop = timeline_df["pdop_real"].dropna()
    mean_pdop_val = round(float(valid_pdop.mean()), 2) if not valid_pdop.empty else float("nan")
    min_pdop_val = round(float(valid_pdop.min()), 2) if not valid_pdop.empty else float("nan")
    avg_vis_real_val = round(float(timeline_df["visible_real"].mean()), 1)

    # Conservative photo-adjusted scenario when compass direction is unknown or 360°
    photo_conservative_summary: dict[str, Any] | None = None
    if photo_conservative_el > 0.0:
        cons_mask = np.maximum(total_mask, float(photo_conservative_el))
        c_vis_list: list[int] = []
        c_pdop_list: list[float] = []
        for sat_list in epochs_sats:
            c_az: list[float] = []
            c_el: list[float] = []
            for sat in sat_list:
                az_v = float(sat["az_deg"])
                el_v = float(sat["el_deg"])
                sec = int(az_v // SECTOR_WIDTH_DEG) % N_AZ_SECTORS
                if el_v >= float(cons_mask[sec]):
                    c_az.append(az_v)
                    c_el.append(el_v)
            c_vis_list.append(len(c_az))
            d_c = compute_dop_full(c_az, c_el)
            if math.isfinite(d_c["PDOP"]):
                c_pdop_list.append(d_c["PDOP"])
        photo_conservative_summary = {
            "applied_mask_deg": round(float(photo_conservative_el), 1),
            "avg_vis_real": round(float(np.mean(c_vis_list)), 1) if c_vis_list else 0.0,
            "mean_pdop_real": round(float(np.mean(c_pdop_list)), 2) if c_pdop_list else float("nan"),
            "min_pdop_real": round(float(np.min(c_pdop_list)), 2) if c_pdop_list else float("nan"),
            "svf_pct": round(100.0 * float(np.mean(np.cos(np.radians(np.maximum(combined_phys_mask, float(photo_conservative_el)))) ** 2)), 1),
        }

    # Near-field obstacle proximity metrics (exact polygon edge for OSM buildings, 5 m / 10 m grid for forest)
    dist_to_building_m: float | None = None
    dist_to_forest_m: float | None = None
    obs_cls_arr = s2_info.get("obs_cls")
    if (
        obs_cls_arr is not None
        and s2_info.get("x_coords") is not None
        and s2_info.get("y_coords") is not None
    ):
        try:
            oc_np = np.asarray(obs_cls_arr)
            xv_p = np.asarray(s2_info["x_coords"], dtype=np.float64)
            yv_p = np.asarray(s2_info["y_coords"], dtype=np.float64)
            xx_p, yy_p = np.meshgrid(xv_p, yv_p)
            dist_p = np.hypot(xx_p - float(s2_info["station_e"]), yy_p - float(s2_info["station_n"]))
            bldg_m = oc_np == 2
            for_m = oc_np == 1
            if s2_info.get("osm_available") and s2_info.get("dist_to_building_m_exact") is not None:
                dist_to_building_m = round(float(s2_info["dist_to_building_m_exact"]), 1)
            else:
                dist_to_building_m = round(float(np.min(dist_p[bldg_m])), 1) if np.any(bldg_m) else 999.0
            dist_to_forest_m = round(float(np.min(dist_p[for_m])), 1) if np.any(for_m) else 999.0
        except Exception:
            dist_to_building_m = None
            dist_to_forest_m = None

    max_horizon_deg = round(float(np.max(combined_phys_mask)), 1) if combined_phys_mask.size else 0.0
    pct_az_above_30 = round(100.0 * float(np.mean(combined_phys_mask >= 30.0)), 1) if combined_phys_mask.size else 0.0

    # Fetch NOAA Kp & compute smart geodetic method/session strategy
    kp_info = fetch_noaa_kp_index()
    eff_svf_for_strat = (
        float(photo_conservative_summary["svf_pct"])
        if isinstance(photo_conservative_summary, dict)
        else (
            float(open_sky_info["station_svf_pct"])
            if isinstance(open_sky_info, dict) and open_sky_info.get("station_svf_pct") is not None
            else float(svf_pct)
        )
    )
    eff_pdop_for_strat = (
        float(photo_conservative_summary["mean_pdop_real"])
        if isinstance(photo_conservative_summary, dict) and math.isfinite(float(photo_conservative_summary.get("mean_pdop_real", float("nan"))))
        else (float(mean_pdop_val) if math.isfinite(mean_pdop_val) else 6.0)
    )
    mp_risk_in = "auto"
    if isinstance(photo_obstruction, dict) and photo_obstruction.get("available") and photo_obstruction.get("multipath_risk"):
        mp_risk_in = str(photo_obstruction["multipath_risk"])

    strategy = recommend_gnss_survey_strategy(
        svf_pct=eff_svf_for_strat,
        mean_pdop=eff_pdop_for_strat,
        kp_index=float(kp_info.get("kp", 2.0)),
        multipath_risk=mp_risk_in,
        in_slovenia=is_in_slovenia(lat_deg, lon_deg),
        method_hint=method_hint,
        avg_vis_sats=avg_vis_real_val,
        dist_to_building_m=dist_to_building_m,
        dist_to_forest_m=dist_to_forest_m,
        max_horizon_deg=max_horizon_deg,
        pct_azimuth_above_30deg=pct_az_above_30,
    )

    summary = {
        "avg_vis_real": avg_vis_real_val,
        "avg_vis_open": round(float(timeline_df["visible_open"].mean()), 1),
        "min_pdop_real": min_pdop_val,
        "mean_pdop_real": mean_pdop_val,
        "sky_blocked_pct": round(sky_blocked_pct, 1),
        "obstacle_blocked_pct": round(obst_only_pct, 1),
        "svf_pct": svf_pct,
        "dist_to_building_m": dist_to_building_m,
        "dist_to_forest_m": dist_to_forest_m,
        "max_horizon_deg": max_horizon_deg,
        "pct_azimuth_above_30deg": pct_az_above_30,
        "optimal_windows": optimal_windows,
        "top_windows": top_windows,
        "station_elev_m": round(float(h_station_m), 1),
        "photo_conservative_summary": photo_conservative_summary,
        "strategy": strategy,
    }

    ephemeris_meta = {
        "source_name": tle_cat.get("source_name", ""),
        "source_name_en": tle_cat.get("source_name_en", tle_cat.get("source_name", "")),
        "source_url": tle_cat.get("source_url", CELESTRAK_BASE_URL),
        "source_kind": tle_cat.get("source_kind", orbit_source),
        "ephemeris_epoch_utc": tle_cat.get("ephemeris_epoch_utc", ""),
        "satellite_counts": dict(tle_cat.get("satellite_counts") or {}),
        "fetched_at_utc": tle_cat.get("fetched_at_utc", ""),
    }

    csv_bytes = timeline_df.to_csv(index=False).encode("utf-8")
    _prog(1.0, "GNSS načrt izmere pripravljen.")

    return {
        "lat": float(lat_deg),
        "lon": float(lon_deg),
        "e_3794": round(float(sta_e), 1),
        "n_3794": round(float(sta_n), 1),
        "plan_date": plan_date.isoformat(),
        "tz_name": tz_name,
        "session_start_hour": int(session_start_hour),
        "session_end_hour": int(session_end_hour),
        "constellations": sel_const,
        "cutoff_deg": float(cutoff_deg),
        "ant_height_m": float(ant_height_m),
        "orbit_source": orbit_source,
        "ephemeris_meta": ephemeris_meta,
        "dem_ok": dem_ok,
        "dem_relief_overlay_uri": dem_ov_info.get("dem_relief_overlay_uri"),
        "dem_bounds_4326": dem_ov_info.get("dem_bounds_4326"),
        "dem_min_m": dem_ov_info.get("dem_min_m"),
        "dem_max_m": dem_ov_info.get("dem_max_m"),
        "s2_rgb_overlay_uri": open_sky_info.get("s2_rgb_overlay_uri") if isinstance(open_sky_info, dict) else s2_info.get("s2_rgb_overlay_uri"),
        "s2_rgb_bounds_4326": open_sky_info.get("s2_rgb_bounds_4326") if isinstance(open_sky_info, dict) else s2_info.get("s2_rgb_bounds_4326"),
        "worldcover_overlay_uri": open_sky_info.get("worldcover_overlay_uri") if isinstance(open_sky_info, dict) else s2_info.get("worldcover_overlay_uri"),
        "worldcover_bounds_4326": open_sky_info.get("worldcover_bounds_4326") if isinstance(open_sky_info, dict) else s2_info.get("worldcover_bounds_4326"),
        "ndvi_overlay_uri": open_sky_info.get("ndvi_overlay_uri") if isinstance(open_sky_info, dict) else s2_info.get("ndvi_overlay_uri"),
        "ndvi_bounds_4326": open_sky_info.get("ndvi_bounds_4326") if isinstance(open_sky_info, dict) else s2_info.get("ndvi_bounds_4326"),
        "context_bounds_4326": (
            (open_sky_info.get("context_bounds_4326") if isinstance(open_sky_info, dict) else None)
            or s2_info.get("context_bounds_4326")
            or s2_info.get("s2_rgb_bounds_4326")
            or dem_ov_info.get("dem_bounds_4326")
        ),
        "open_sky_bounds_4326": open_sky_info.get("open_sky_bounds_4326") if isinstance(open_sky_info, dict) else s2_info.get("open_sky_bounds_4326"),
        "suggested_open_point": open_sky_info.get("nearest_open_point") if isinstance(open_sky_info, dict) else None,
        "lidar_active": bool(s2_info.get("lidar_active", False)),
        "lidar_status": lidar_status,
        "lidar_diagnostic": lidar_diagnostic,
        "lidar_diagnostic_en": lidar_diagnostic_en,
        "lidar_tiles_loaded": lidar_tiles_loaded,
        "lidar_fallback_note_sl": lidar_fallback_note_sl,
        "lidar_fallback_note_en": lidar_fallback_note_en,
        "change_overlay_uri": s2_info.get("change_overlay_uri"),
        "change_overlay_bounds_4326": s2_info.get("change_overlay_bounds_4326"),
        "meta_canopy_status": s2_info.get("meta_canopy_status"),
        "meta_canopy_overlay_uri": s2_info.get("meta_canopy_overlay_uri"),
        "meta_canopy_bounds_4326": s2_info.get("meta_canopy_bounds_4326"),
        "change_detection": s2_info.get("change_detection"),
        "s2_info": s2_info,
        "open_sky_info": open_sky_info,
        "az_centers_deg": AZ_SECTOR_CENTERS_DEG,
        "terrain_mask_deg": terrain_mask,
        "obstacle_mask_deg": obstacle_mask,
        "photo_mask_deg": photo_mask,
        "total_mask_deg": total_mask,
        "photo_obstruction": photo_obstruction if isinstance(photo_obstruction, dict) else None,
        "kp_info": kp_info,
        "strategy": strategy,
        "timeline_df": timeline_df,
        "epoch_sat_states": epoch_sat_states,
        "summary": summary,
        "csv_bytes": csv_bytes,
        "csv_filename": f"GNSS_Plan_{plan_date.isoformat()}_E{int(round(sta_e))}_N{int(round(sta_n))}.csv",
    }


# ---------------------------------------------------------------------------
# 5. Open-Sky Suitability Fusion, Animated Skyplot, Top Windows, NOAA Kp & Report
# ---------------------------------------------------------------------------
def _rgba_to_png_data_uri(rgba_u8: np.ndarray) -> str:
    """Encode an HxWx4 RGBA (or HxWx3 RGB) uint8 array into a base64 PNG data URI."""
    import base64
    import io
    from PIL import Image

    mode = "RGBA" if rgba_u8.ndim == 3 and rgba_u8.shape[2] == 4 else "RGB"
    img = Image.fromarray(np.asarray(rgba_u8, dtype=np.uint8), mode=mode)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _rgba_to_jpeg_or_png_data_uri(rgba_u8: np.ndarray, *, jpeg_quality: int = 88) -> str:
    """Encode an opaque array as high-quality JPEG (or transparent PNG when alpha < 255 exists)."""
    import base64
    import io
    from PIL import Image

    arr = np.asarray(rgba_u8, dtype=np.uint8)
    is_opaque_rgb = arr.ndim == 3 and (
        arr.shape[2] == 3 or (arr.shape[2] == 4 and bool(np.all(arr[..., 3] == 255)))
    )
    if is_opaque_rgb:
        rgb = arr[..., :3]
        img = Image.fromarray(rgb, mode="RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(jpeg_quality), subsampling=0, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return _rgba_to_png_data_uri(arr)


def _resize_rgba_to_bounds(
    rgba_u8: np.ndarray,
    *,
    min_dim: int,
    max_dim: int,
    resample: Any,
) -> np.ndarray:
    """Resize an RGB/RGBA uint8 image preserving aspect ratio so max(H, W) stays inside [min_dim, max_dim]."""
    from PIL import Image

    arr = np.asarray(rgba_u8, dtype=np.uint8)
    if arr.ndim < 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        return arr
    h, w = arr.shape[:2]
    cur_max = max(h, w)
    if cur_max < int(min_dim):
        target_side = int(min_dim)
    elif cur_max > int(max_dim):
        target_side = int(max_dim)
    else:
        return arr
    scale = float(target_side) / float(cur_max)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    mode = "RGBA" if (arr.ndim == 3 and arr.shape[2] == 4) else "RGB"
    img = Image.fromarray(arr, mode=mode).resize((new_w, new_h), resample=resample)
    return np.asarray(img, dtype=np.uint8)


def _dilate_binary_1px(mask: np.ndarray) -> np.ndarray:
    """Compute a pure-NumPy 8-connected 1-pixel binary dilation of a 2D boolean mask."""
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2 or m.size == 0 or not np.any(m):
        return m.copy()
    padded = np.pad(m, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    h, w = m.shape
    out = np.zeros_like(m, dtype=bool)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            out |= padded[dy : dy + h, dx : dx + w]
    return out


def compute_svf_and_obstruction(horizon_mask_deg: np.ndarray | Sequence[float]) -> tuple[float, float]:
    """Compute canonical Lambertian Sky View Factor (SVF %) and complementary Obstruction % (sum == 100.0%)."""
    arr = np.clip(np.asarray(horizon_mask_deg, dtype=np.float64), 0.0, 90.0)
    if arr.size == 0:
        return 100.0, 0.0
    svf_pct = round(100.0 * float(np.mean(np.cos(np.radians(arr)) ** 2)), 1)
    svf_pct = max(0.0, min(100.0, svf_pct))
    obstruction_pct = round(100.0 - svf_pct, 1)
    return svf_pct, obstruction_pct


def compute_open_sky_suitability_grid(
    ndvi_arr: np.ndarray,
    ndbi_arr: np.ndarray,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    station_e: float,
    station_n: float,
    *,
    worldcover_arr: np.ndarray | None = None,
    green_refl: np.ndarray | None = None,
    swir1_refl: np.ndarray | None = None,
    terrain_mask_deg: np.ndarray | None = None,
    cutoff_deg: float = 15.0,
    ant_height_m: float = 2.0,
    canopy_h_m: float = 20.0,
    building_h_m: float = 14.0,
    target_epsg: str = CRS_D96TM,
    rgb_u8: np.ndarray | None = None,
    s2_rgb_overlay_uri: str | None = None,
    s2_rgb_bounds_4326: list[list[float]] | None = None,
    worldcover_overlay_uri: str | None = None,
    worldcover_bounds_4326: list[list[float]] | None = None,
    ndvi_overlay_uri: str | None = None,
    ndvi_bounds_4326: list[list[float]] | None = None,
    station_svf_override: float | None = None,
    osm_bldg_h_arr: np.ndarray | None = None,
    osm_available: bool = False,
    osm_tree_h_arr: np.ndarray | None = None,
    meta_canopy_h_arr: np.ndarray | None = None,
    cleared_canopy_mask: np.ndarray | None = None,
    prebuilt_obs_h: np.ndarray | None = None,
    prebuilt_obs_cls: np.ndarray | None = None,
    prebuilt_lc_source: str | None = None,
) -> dict[str, Any]:
    """Fuse terrain horizon + 2 m GURS LiDAR or 5 m OSM buildings/trees + Meta/WRI 1 m Canopy + ESA WorldCover into Open-Sky grid.

    Uses a fast vectorized 16-direction local horizon SVF out to 60 m so open ground 10–40 m from
    real buildings or forest edges naturally forms a realistic Yellow (45–75%) transition belt,
    while stadiums, athletic tracks, roads, and plazas remain unobstructed Cyan (SVF >= 75%).

    Suitability classes (``suitability_cls``) — High-contrast colorblind-friendly palette:
    - ``1`` = Cyan ``#00D4FF`` Open Sky (``SVF >= 75%``)
    - ``2`` = Yellow ``#FACC15`` Marginal / Multipath risk (``45% <= SVF < 75%``)
    - ``3`` = Crimson ``#E11D48`` Obstructed (``SVF < 45%``)
    """
    ndvi = np.asarray(ndvi_arr, dtype=np.float32)
    ndbi = np.asarray(ndbi_arr, dtype=np.float32)
    xv = np.asarray(x_coords, dtype=np.float64)
    yv = np.asarray(y_coords, dtype=np.float64)

    ix0 = int(np.argmin(np.abs(xv - float(station_e)))) if xv.size else 0
    iy0 = int(np.argmin(np.abs(yv - float(station_n)))) if yv.size else 0

    if prebuilt_obs_h is not None and prebuilt_obs_cls is not None:
        obs_h = np.asarray(prebuilt_obs_h, dtype=np.float32)
        obs_cls = np.asarray(prebuilt_obs_cls, dtype=np.uint8)
        landcover_source = str(prebuilt_lc_source or "GURS LiDAR 2 m nDSM + OSM/S2")
        valid = np.ones(obs_h.shape, dtype=bool)
    else:
        obs_h, obs_cls, landcover_source = classify_surface_obstruction_heights(
            ndvi,
            ndbi,
            worldcover_arr=worldcover_arr,
            green_refl=green_refl,
            swir1_refl=swir1_refl,
            canopy_h_m=canopy_h_m,
            building_h_m=building_h_m,
            osm_bldg_h_arr=osm_bldg_h_arr,
            osm_available=osm_available,
            station_idx=(iy0, ix0),
            osm_tree_h_arr=osm_tree_h_arr,
            meta_canopy_h_arr=meta_canopy_h_arr,
            cleared_canopy_mask=cleared_canopy_mask,
        )
        if osm_available and osm_bldg_h_arr is not None and np.asarray(osm_bldg_h_arr).shape == ndvi.shape:
            valid = np.ones(obs_h.shape, dtype=bool)
        elif worldcover_arr is not None and np.asarray(worldcover_arr).shape == ndvi.shape:
            valid = (np.isfinite(ndvi) & np.isfinite(ndbi)) | (np.asarray(worldcover_arr) > 0)
        else:
            valid = np.isfinite(ndvi) & np.isfinite(ndbi)

    # Vectorized 16-direction local horizon SVF out to 60 m
    ny, nx = obs_h.shape
    dx_m = abs(float(np.median(np.diff(xv)))) if xv.size > 1 else 10.0
    dy_m = abs(float(np.median(np.diff(yv)))) if yv.size > 1 else 10.0
    dx_m = max(1.0, dx_m)
    dy_m = max(1.0, dy_m)
    y_sign = -1.0 if (yv.size > 1 and yv[1] < yv[0]) else 1.0  # -1 for north-up grids

    n_dirs = 16
    az_dirs_deg = np.arange(n_dirs, dtype=np.float64) * (360.0 / n_dirs)
    if min(dx_m, dy_m) <= 3.0:
        radii_m: tuple[float, ...] = (4.0, 8.0, 12.0, 16.0, 20.0, 30.0, 40.0, 50.0, 60.0)
        eff_r_floor = 3.0
    elif min(dx_m, dy_m) <= 6.0:
        radii_m = (5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0)
        eff_r_floor = 5.0
    else:
        radii_m = (10.0, 20.0, 30.0, 40.0, 50.0, 60.0)
        eff_r_floor = 8.0
    max_pad = max(1, int(math.ceil(max(radii_m) / min(dx_m, dy_m))) + 1)
    h_pad = np.pad(obs_h.astype(np.float32), ((max_pad, max_pad), (max_pad, max_pad)), mode="edge")

    # Coarse terrain horizon sampled at the 16 azimuth directions
    if terrain_mask_deg is not None and len(terrain_mask_deg) > 0:
        t_arr = np.asarray(terrain_mask_deg, dtype=np.float64)
        t_idx = np.floor(az_dirs_deg / (360.0 / len(t_arr))).astype(np.int32) % len(t_arr)
        terr_dir_rad = np.radians(np.clip(t_arr[t_idx], 0.0, 89.0))
    else:
        terr_dir_rad = np.zeros(n_dirs, dtype=np.float64)

    cos2_sum = np.zeros((ny, nx), dtype=np.float32)
    ant_h = float(ant_height_m)
    for d_i, az_d in enumerate(az_dirs_deg):
        az_r = math.radians(float(az_d))
        sin_a = math.sin(az_r)
        cos_a = math.cos(az_r)
        theta_max = np.full((ny, nx), float(terr_dir_rad[d_i]), dtype=np.float32)
        for r_m in radii_m:
            # Shift in array indices toward (East = +sin_a, North = +cos_a)
            col_off = int(round((r_m * sin_a) / dx_m))
            row_off = int(round((r_m * cos_a * y_sign) / dy_m))
            if col_off == 0 and row_off == 0:
                continue
            r0 = max_pad + row_off
            c0 = max_pad + col_off
            h_nbr = h_pad[r0 : r0 + ny, c0 : c0 + nx]
            dh = np.maximum(np.float32(0.0), h_nbr - np.float32(ant_h))
            eff_r = math.hypot(col_off * dx_m, row_off * dy_m)
            th = np.arctan2(dh, np.float32(max(eff_r_floor, eff_r)))
            np.maximum(theta_max, th, out=theta_max)
        cos2_sum += np.cos(theta_max) ** 2

    svf_grid = np.clip((100.0 / float(n_dirs)) * cos2_sum, 0.0, 100.0).astype(np.float32)

    # Cap ONLY dense forest interiors (class 1) and real building footprints (class 2) at <= 34% (Crimson).
    # Open pitches, athletic tracks, roads, and plazas keep their true physical 16-direction horizon SVF!
    if osm_available:
        inside_obs = (obs_cls == 1) | (obs_cls == 2)
    else:
        is_bldg_footprint = (obs_cls == 2) & (np.isfinite(ndbi) & (ndbi > 0.0))
        inside_obs = (obs_cls == 1) | is_bldg_footprint
    if np.any(inside_obs):
        svf_grid[inside_obs] = np.minimum(svf_grid[inside_obs], np.float32(34.0))

    # Station pixel suitability — 100% consistent with canonical station SVF when provided
    grid_sta_svf = round(float(svf_grid[iy0, ix0]), 1) if svf_grid.size else 100.0
    sta_svf = round(float(station_svf_override), 1) if station_svf_override is not None else grid_sta_svf
    if svf_grid.size and station_svf_override is not None:
        svf_grid[iy0, ix0] = np.float32(sta_svf)
    sta_obs = round(100.0 - sta_svf, 1)
    sta_cls = 1 if sta_svf >= 75.0 else (2 if sta_svf >= 45.0 else 3)

    suit_cls = np.zeros(ndvi.shape, dtype=np.uint8)
    suit_cls[valid & (svf_grid >= 75.0)] = 1
    suit_cls[valid & (svf_grid >= 45.0) & (svf_grid < 75.0)] = 2
    suit_cls[valid & (svf_grid < 45.0)] = 3

    nearest_open: dict[str, Any] | None = None
    min_target_svf = max(75.0, sta_svf + 5.0)
    if np.any(svf_grid >= min_target_svf):
        xx, yy = np.meshgrid(xv, yv)
        de = xx - float(station_e)
        dn = yy - float(station_n)
        dist = np.hypot(de, dn)
        open_mask = valid & (svf_grid >= min_target_svf) & (dist >= 15.0) & (dist <= 350.0)
        if np.any(open_mask):
            masked_dist = np.where(open_mask, dist, np.inf)
            flat_best = int(np.argmin(masked_dist))
            by, bx = np.unravel_index(flat_best, masked_dist.shape)
            cand_svf = round(float(svf_grid[by, bx]), 1)
            if cand_svf >= sta_svf + 5.0:
                best_e, best_n = float(xv[bx]), float(yv[by])
                best_dist = float(dist[by, bx])
                best_az = (math.degrees(math.atan2(best_e - float(station_e), best_n - float(station_n))) + 360.0) % 360.0
                best_lon, best_lat = transform_coords(best_e, best_n, target_epsg, EPSG_WGS84)
                nearest_open = {
                    "e": round(best_e, 1),
                    "n": round(best_n, 1),
                    "lat": round(float(best_lat), 6),
                    "lon": round(float(best_lon), 6),
                    "dist_m": round(best_dist, 1),
                    "az_deg": round(best_az, 0),
                    "svf_pct": cand_svf,
                    "svf_gain_pct": round(cand_svf - sta_svf, 1),
                }

    # Build crisp high-contrast RGBA suitability PNG (Cyan / Yellow / Crimson) for Leaflet
    rgba = np.zeros((*suit_cls.shape, 4), dtype=np.uint8)
    rgba[suit_cls == 1] = [0, 212, 255, 220]     # Cyan #00D4FF — Open Sky (SVF >= 75%)
    rgba[suit_cls == 2] = [250, 204, 21, 220]    # Yellow #FACC15 — Marginal (45% <= SVF < 75%)
    rgba[suit_cls == 3] = [225, 29, 72, 225]     # Crimson #E11D48 — Obstructed (SVF < 45%)
    # Ensure north-up orientation for Leaflet ImageOverlay
    if yv.size > 1 and yv[0] < yv[-1]:
        rgba_out = rgba[::-1, :, :]
        rgb_out = rgb_u8[::-1, :, :] if rgb_u8 is not None else None
    else:
        rgba_out = rgba
        rgb_out = rgb_u8

    from PIL import Image

    rgba_sharp = _resize_rgba_to_bounds(
        rgba_out,
        min_dim=284,
        max_dim=350,
        resample=Image.Resampling.NEAREST,
    )
    open_sky_uri = _rgba_to_png_data_uri(rgba_sharp)
    final_s2_rgb_uri = s2_rgb_overlay_uri or (
        _rgba_to_jpeg_or_png_data_uri(
            _resize_rgba_to_bounds(rgb_out, min_dim=284, max_dim=360, resample=Image.Resampling.LANCZOS),
            jpeg_quality=88,
        )
        if rgb_out is not None
        else None
    )
    final_worldcover_uri = worldcover_overlay_uri or _build_worldcover_overlay_png(worldcover_arr, y_coords=yv)
    final_ndvi_uri = ndvi_overlay_uri or _build_ndvi_overlay_png(ndvi, y_coords=yv)

    min_x, max_x = float(np.min(xv)), float(np.max(xv))
    min_y, max_y = float(np.min(yv)), float(np.max(yv))
    sw_lon, sw_lat = transform_coords(min_x, min_y, target_epsg, EPSG_WGS84)
    ne_lon, ne_lat = transform_coords(max_x, max_y, target_epsg, EPSG_WGS84)
    open_sky_bounds_4326 = [[float(sw_lat), float(sw_lon)], [float(ne_lat), float(ne_lon)]]
    final_s2_rgb_bounds = s2_rgb_bounds_4326 or open_sky_bounds_4326
    final_wc_bounds = worldcover_bounds_4326 or (final_s2_rgb_bounds if worldcover_overlay_uri else open_sky_bounds_4326)
    final_ndvi_bounds = ndvi_bounds_4326 or (final_s2_rgb_bounds if ndvi_overlay_uri else open_sky_bounds_4326)

    n_valid = max(1, int(np.count_nonzero(suit_cls > 0)))
    return {
        "svf_pct_grid": svf_grid,
        "suitability_cls": suit_cls,
        "station_svf_pct": sta_svf,
        "station_obstruction_pct": sta_obs,
        "station_cls": sta_cls,
        "landcover_source": landcover_source,
        "open_pct": round(100.0 * float(np.count_nonzero(suit_cls == 1)) / n_valid, 1),
        "marginal_pct": round(100.0 * float(np.count_nonzero(suit_cls == 2)) / n_valid, 1),
        "obstructed_pct": round(100.0 * float(np.count_nonzero(suit_cls == 3)) / n_valid, 1),
        "nearest_open_point": nearest_open,
        "open_sky_overlay_uri": open_sky_uri,
        "s2_rgb_overlay_uri": final_s2_rgb_uri,
        "worldcover_overlay_uri": final_worldcover_uri,
        "ndvi_overlay_uri": final_ndvi_uri,
        "open_sky_bounds_4326": open_sky_bounds_4326,
        "s2_rgb_bounds_4326": final_s2_rgb_bounds,
        "worldcover_bounds_4326": final_wc_bounds,
        "ndvi_bounds_4326": final_ndvi_bounds,
        "context_bounds_4326": final_s2_rgb_bounds,
        "overlay_bounds_4326": open_sky_bounds_4326,
    }


def _build_fallback_open_sky_info(
    *,
    station_e: float,
    station_n: float,
    target_epsg: str = CRS_D96TM,
    svf_pct: float = 100.0,
    dem_ok: bool = False,
    radius_m: float = 350.0,
) -> dict[str, Any]:
    """Build a valid high-contrast Cyan/Yellow/Crimson Open-Sky overlay when Sentinel-2 STAC is unavailable."""
    r_m = max(50.0, float(radius_m))
    n_px = 35
    svf_v = max(0.0, min(100.0, round(float(svf_pct), 1)))
    obs_v = round(100.0 - svf_v, 1)
    sta_cls = 1 if svf_v >= 75.0 else (2 if svf_v >= 45.0 else 3)

    svf_grid = np.full((n_px, n_px), np.float32(svf_v), dtype=np.float32)
    suit_cls = np.full((n_px, n_px), np.uint8(sta_cls), dtype=np.uint8)
    rgba = np.zeros((n_px, n_px, 4), dtype=np.uint8)
    if sta_cls == 1:
        rgba[:, :] = [0, 212, 255, 200]      # Cyan #00D4FF — Open Sky
    elif sta_cls == 2:
        rgba[:, :] = [250, 204, 21, 200]     # Yellow #FACC15 — Marginal
    else:
        rgba[:, :] = [225, 29, 72, 210]      # Crimson #E11D48 — Obstructed

    from PIL import Image

    open_sky_uri = _rgba_to_png_data_uri(
        _resize_rgba_to_bounds(rgba, min_dim=280, max_dim=280, resample=Image.Resampling.NEAREST)
    )
    sw_lon, sw_lat = transform_coords(station_e - r_m, station_n - r_m, target_epsg, EPSG_WGS84)
    ne_lon, ne_lat = transform_coords(station_e + r_m, station_n + r_m, target_epsg, EPSG_WGS84)
    open_sky_bounds_4326 = [[float(sw_lat), float(sw_lon)], [float(ne_lat), float(ne_lon)]]

    lc_src = (
        "Copernicus DEM 30 m (terenski model)"
        if dem_ok
        else "Osnovni model odprtega neba (offline rezerva)"
    )
    return {
        "svf_pct_grid": svf_grid,
        "suitability_cls": suit_cls,
        "station_svf_pct": svf_v,
        "station_obstruction_pct": obs_v,
        "station_cls": sta_cls,
        "landcover_source": lc_src,
        "open_pct": 100.0 if sta_cls == 1 else 0.0,
        "marginal_pct": 100.0 if sta_cls == 2 else 0.0,
        "obstructed_pct": 100.0 if sta_cls == 3 else 0.0,
        "nearest_open_point": None,
        "open_sky_overlay_uri": open_sky_uri,
        "s2_rgb_overlay_uri": None,
        "open_sky_bounds_4326": open_sky_bounds_4326,
        "s2_rgb_bounds_4326": open_sky_bounds_4326,
        "overlay_bounds_4326": open_sky_bounds_4326,
    }


def find_optimal_gnss_windows(
    timeline_df: pd.DataFrame,
    *,
    window_minutes: int = 90,
    step_minutes: int = 15,
    top_n: int = 3,
    start_hour: int = 0,
    end_hour: int = 24,
) -> list[dict[str, Any]]:
    """Scan sliding survey windows and return the Top N windows with lowest mean/peak PDOP & highest satellites."""
    if timeline_df is None or timeline_df.empty or "time_str" not in timeline_df.columns:
        return []

    pdop_col = "pdop_real" if "pdop_real" in timeline_df.columns else "PDOP"
    vis_col = "visible_real" if "visible_real" in timeline_df.columns else "visible_open"

    # Filter to requested hour range
    hrs = timeline_df["time_str"].astype(str).str.slice(0, 2).astype(int)
    sub = timeline_df[(hrs >= int(start_hour)) & (hrs < int(end_hour))].reset_index(drop=True)
    if len(sub) < 2:
        sub = timeline_df.reset_index(drop=True)

    win_steps = max(2, int(round(float(window_minutes) / max(int(step_minutes), 5))))
    if len(sub) < win_steps:
        win_steps = len(sub)

    candidates: list[dict[str, Any]] = []
    for i in range(0, len(sub) - win_steps + 1):
        sl = sub.iloc[i : i + win_steps]
        pdops = pd.to_numeric(sl[pdop_col], errors="coerce").dropna()
        sats = pd.to_numeric(sl[vis_col], errors="coerce").dropna()
        if len(pdops) < max(1, win_steps // 2) or sats.empty:
            continue
        mean_p = float(pdops.mean())
        max_p = float(pdops.max())
        min_s = int(sats.min())
        mean_s = float(sats.mean())
        score = mean_p + 0.35 * max_p - 0.04 * mean_s
        t0 = str(sl["time_str"].iloc[0])
        # Compute window end time
        t_last = str(sl["time_str"].iloc[-1])
        hh, mm = [int(p) for p in t_last.split(":")[:2]]
        end_m = hh * 60 + mm + int(step_minutes)
        t1 = "24:00" if end_m >= 1440 else f"{end_m // 60:02d}:{end_m % 60:02d}"
        candidates.append(
            {
                "start_idx": i,
                "end_idx": i + win_steps - 1,
                "start_time": t0,
                "end_time": t1,
                "mean_pdop": round(mean_p, 2),
                "max_pdop": round(max_p, 2),
                "min_sats": min_s,
                "mean_sats": round(mean_s, 1),
                "score": score,
            }
        )

    candidates.sort(key=lambda d: d["score"])
    selected: list[dict[str, Any]] = []
    for cand in candidates:
        # Avoid heavily overlapping windows
        if any(not (cand["end_idx"] < s["start_idx"] or cand["start_idx"] > s["end_idx"]) for s in selected):
            continue
        mp = cand["mean_pdop"]
        if mp < 2.0:
            q_sl, q_en = "Odlično (RTK / statika)", "Excellent (RTK / static)"
        elif mp < 4.0:
            q_sl, q_en = "Dobro", "Good"
        elif mp < 6.0:
            q_sl, q_en = "Zmerno", "Moderate"
        else:
            q_sl, q_en = "Slabo", "Poor"
        selected.append(
            {
                "rank": len(selected) + 1,
                "start_idx": cand["start_idx"],
                "end_idx": cand["end_idx"],
                "start_time": cand["start_time"],
                "end_time": cand["end_time"],
                "mean_pdop": cand["mean_pdop"],
                "max_pdop": cand["max_pdop"],
                "min_sats": cand["min_sats"],
                "mean_sats": cand["mean_sats"],
                "quality_sl": q_sl,
                "quality_en": q_en,
            }
        )
        if len(selected) >= int(top_n):
            break
    return selected


NOAA_KP_URL: str = "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json"
NOAA_KP_FALLBACK_URL: str = "https://services.swpc.noaa.gov/json/planetary_k_index_1m.json"


def _classify_kp(kp_val: float, obs_utc: str, *, live: bool) -> dict[str, Any]:
    kp_f = round(float(kp_val), 2)
    if kp_f < 4.0:
        return {
            "kp": kp_f,
            "observed_utc": obs_utc,
            "level": "quiet",
            "emoji": "🟢",
            "label_sl": "Mirna ionosfera",
            "label_en": "Quiet ionosphere",
            "desc_sl": "Ugodni pogoji za RTK in statično GNSS izmero.",
            "desc_en": "Favorable conditions for RTK and static GNSS surveying.",
            "live": live,
        }
    if kp_f < 5.0:
        return {
            "kp": kp_f,
            "observed_utc": obs_utc,
            "level": "unsettled",
            "emoji": "🟡",
            "label_sl": "Rahlo vznemirjena ionosfera",
            "label_en": "Unsettled ionosphere",
            "desc_sl": "Možna daljša inicializacija RTK; priporočena večkonstelacijska fiksacija.",
            "desc_en": "Slightly longer RTK initialization possible; multi-constellation fix recommended.",
            "live": live,
        }
    return {
        "kp": kp_f,
        "observed_utc": obs_utc,
        "level": "storm",
        "emoji": "🔴",
        "label_sl": "Geomagnetna nevihta (G1+)",
        "label_en": "Geomagnetic storm (G1+)",
        "desc_sl": "Povečane ionosferske napake in tveganje za izgubo fiksne rešitve (RTK Float / daljše statične seje)!",
        "desc_en": "Elevated ionospheric errors and risk of RTK Float loss — use longer static sessions!",
        "live": live,
    }


def _fetch_noaa_kp_uncached() -> dict[str, Any]:
    for url in (NOAA_KP_URL, NOAA_KP_FALLBACK_URL):
        try:
            resp = requests.get(url, timeout=2.5, headers={"User-Agent": "DaljinskoZaznavanje-GNSS/2.0"})
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list) and len(data) >= 1:
                for row in reversed(data):
                    # Current NOAA SWPC schema: {"time_tag": "...", "Kp": 1.0, ...} or {"kp_index": ...}
                    if isinstance(row, dict):
                        kp_raw = None
                        for k_name in ("Kp", "kp", "kp_index", "estimated_kp"):
                            if row.get(k_name) is not None:
                                kp_raw = row[k_name]
                                break
                        obs_raw = row.get("time_tag") or row.get("time") or ""
                        if kp_raw is not None:
                            try:
                                return _classify_kp(float(kp_raw), str(obs_raw).strip(), live=True)
                            except (TypeError, ValueError):
                                continue
                    # Legacy NOAA SWPC schema: [time_tag, Kp, a_running, station_count]
                    elif isinstance(row, list) and len(row) >= 2:
                        try:
                            kp_v = float(row[1])
                            obs = str(row[0]).strip()
                            return _classify_kp(kp_v, obs, live=True)
                        except (TypeError, ValueError):
                            continue
        except Exception:
            continue
    return {
        **_classify_kp(2.0, datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), live=False),
        "desc_sl": "NOAA SWPC trenutno nedosegljiv — prikazana ocenjena mirna ionosfera (Kp ≈ 2).",
        "desc_en": "NOAA SWPC currently unreachable — showing nominal quiet ionosphere estimate (Kp ≈ 2).",
    }


try:
    import streamlit as _st_kp

    @_st_kp.cache_data(ttl=1800, show_spinner=False)
    def fetch_noaa_kp_index() -> dict[str, Any]:
        """Fetch live planetary geomagnetic Kp-index from NOAA SWPC (cached 30 min, graceful offline fallback)."""
        return _fetch_noaa_kp_uncached()

except Exception:

    def fetch_noaa_kp_index() -> dict[str, Any]:
        """Fetch live planetary geomagnetic Kp-index from NOAA SWPC (graceful offline fallback)."""
        return _fetch_noaa_kp_uncached()


def recommend_gnss_survey_strategy(
    *,
    svf_pct: float,
    mean_pdop: float,
    kp_index: float = 2.0,
    multipath_risk: str = "auto",
    in_slovenia: bool = True,
    method_hint: str = "auto",
    avg_vis_sats: float = 18.0,
    dist_to_building_m: float | None = None,
    dist_to_forest_m: float | None = None,
    max_horizon_deg: float | None = None,
    pct_azimuth_above_30deg: float | None = None,
) -> dict[str, Any]:
    """Recommend geodetic GNSS measurement method (RTK/SIGNAL vs. Fast-Static vs. Static) & compute site score (0–100)."""
    svf = max(0.0, min(100.0, float(svf_pct)))
    pdop = float(mean_pdop) if math.isfinite(float(mean_pdop)) else 8.0
    kp = max(0.0, min(9.0, float(kp_index)))
    vis = max(0.0, float(avg_vis_sats))
    d_bldg = float(dist_to_building_m) if dist_to_building_m is not None else 999.0
    d_for = float(dist_to_forest_m) if dist_to_forest_m is not None else 999.0
    max_hor = float(max_horizon_deg) if max_horizon_deg is not None else 0.0
    pct_az30 = float(pct_azimuth_above_30deg) if pct_azimuth_above_30deg is not None else 0.0

    # 1. Realistic proximity + horizon + SVF Multipath Risk
    mp_rank = 0  # 0=Nizko, 1=Zmerno, 2=Visoko
    if d_bldg <= 15.0 or d_for <= 12.0 or svf < 55.0 or pct_az30 >= 35.0:
        mp_rank = 2
    elif d_bldg <= 30.0 or d_for <= 25.0 or svf < 80.0 or pct_az30 >= 15.0:
        mp_rank = 1

    mp_norm = str(multipath_risk or "auto").strip().lower()
    if mp_norm in ("visoko", "high", "severe"):
        mp_rank = max(mp_rank, 2)
    elif mp_norm in ("zmerno", "moderate", "medium", "marginal"):
        mp_rank = max(mp_rank, 1)

    if mp_rank >= 2:
        mp_sl, mp_en = "Visoko", "High"
    elif mp_rank == 1:
        mp_sl, mp_en = "Zmerno", "Moderate"
    else:
        mp_sl, mp_en = "Nizko", "Low"

    # 2. Calibrated Site Suitability Score (0–100)
    #    SVF base (25..60) + PDOP (0..20) + Sat/Ionosphere (0..20) - near-field multipath & peak-horizon penalties
    svf_pts = 25.0 + 0.35 * svf
    pdop_pts = 20.0 * max(0.0, min(1.0, 1.0 - max(0.0, pdop - 1.5) / 4.5))
    sat_pen = max(0.0, (10.0 - vis) * 2.5) if vis < 10.0 else 0.0
    kp_pen = min(15.0, (kp - 4.0) * 5.0) if kp >= 5.0 else (5.0 if kp >= 4.0 else 0.0)
    env_pts = max(0.0, 20.0 - sat_pen - kp_pen)

    bldg_pen = 12.0 if d_bldg <= 15.0 else (6.0 if d_bldg <= 30.0 else 0.0)
    for_pen = 10.0 if d_for <= 12.0 else (5.0 if d_for <= 25.0 else 0.0)
    hor_pen = 5.0 if max_hor >= 45.0 else (2.5 if max_hor >= 30.0 else 0.0)
    near_pen = max(bldg_pen, for_pen) + hor_pen

    score = svf_pts + pdop_pts + env_pts - near_pen
    if mp_sl == "Visoko":
        score = min(score, 72.0)
    elif mp_sl == "Zmerno":
        score = min(score, 86.0)
    site_score = int(round(max(5.0, min(100.0, score))))

    warnings_sl: list[str] = []
    warnings_en: list[str] = []
    if kp >= 5.0:
        warnings_sl.append(
            f"Geomagnetska nevihta (Kp = {kp:.1f}): povečane ionosferske motnje in tveganje za neuspešno RTK inicializacijo (FIX)."
        )
        warnings_en.append(
            f"Geomagnetic storm (Kp = {kp:.1f}): elevated ionospheric scintillation and risk of unstable RTK ambiguity fixing."
        )
    elif kp >= 4.0:
        warnings_sl.append(
            f"Nemirna ionosfera (Kp = {kp:.1f}): priporočamo daljše povprečenje na točki in kontrolno meritev."
        )
        warnings_en.append(
            f"Unsettled ionosphere (Kp = {kp:.1f}): extend point occupation and perform an independent check measurement."
        )
    if mp_sl == "Visoko":
        warnings_sl.append(
            "Visoko tveganje večpotnosti (multipath): izogibajte se odbojnim fasadam, kovinskim streham in gostim mokrim krošnjam."
        )
        warnings_en.append(
            "High multipath risk: avoid reflective facades, metal roofs, and dense wet foliage; raise antenna pole if possible."
        )
    if svf < 55.0:
        warnings_sl.append(
            f"Znatno zastiranje neba (SVF = {svf:.1f} %): razmislite o premiku stojišča na bližnjo odprto točko ali statični izmeri."
        )
        warnings_en.append(
            f"Significant sky obstruction (SVF = {svf:.1f}%): consider offsetting to a nearby open-sky point or using Static GNSS."
        )
    if pdop > 3.5:
        warnings_sl.append(
            f"Slabša satelitska geometrija (povp. PDOP = {pdop:.2f}): izberite eno izmed predlaganih optimalnih oken."
        )
        warnings_en.append(
            f"Degraded satellite geometry (mean PDOP = {pdop:.2f}): schedule measurements inside one of the Top 3 optimal windows."
        )

    net_sl = "VRS SIGNAL" if in_slovenia else "VRS / NTRIP"
    net_en = "VRS SIGNAL (Slovenia)" if in_slovenia else "VRS / NTRIP"
    hint_l = str(method_hint or "auto").strip().lower()

    if svf < 55.0 or pdop > 3.5 or kp >= 5.0 or mp_sl == "Visoko" or hint_l == "static":
        method_sl = "Statična GNSS izmera (Static)"
        method_en = "Static GNSS Survey"
        dur_min = "45–60 min" if (kp >= 5.0 or svf < 42.0) else "30–45 min"
        duration_sl = f"Statična izmera min. {dur_min} (s stativom, večkonstelacijsko, naknadna obdelava RINEX)"
        duration_en = f"Static occupation min. {dur_min} (tripod-mounted, multi-constellation RINEX post-processing)"
        color_hex = "#DC2626" if site_score < 50 else "#D97706"
        rating_sl = "Zahtevno stojišče — priporočena statična izmera" if site_score < 55 else "Omejeno stojišče — priporočena statična izmera"
        rating_en = "Challenging site — Static GNSS recommended" if site_score < 55 else "Constrained site — Static GNSS recommended"
    elif svf < 75.0 or pdop > 2.3 or mp_sl == "Zmerno" or kp >= 4.0:
        method_sl = f"Hitra statična (Fast-Static) ali kontrolirani RTK ({net_sl})"
        method_en = f"Fast-Static or Checked RTK ({net_en})"
        duration_sl = "Fast-Static 15–20 min ali RTK z 2-kratno neodvisno inicializacijo (60 s povprečenje, dvignjen drog 2,0–2,5 m)"
        duration_en = "Fast-Static 15–20 min or RTK with 2 independent initializations (60 s averaging, 2.0–2.5 m pole)"
        color_hex = "#D97706"
        rating_sl = "Zmerno primerno stojišče — potrebna kontrola"
        rating_en = "Moderately suitable site — independent checks required"
    else:
        method_sl = f"RTK ({net_sl})"
        method_en = f"RTK ({net_en})"
        duration_sl = "RTK z 2-kratno neodvisno inicializacijo (15–30 s / točko, maska 15°, vsi 4 sistemi)"
        duration_en = "RTK with 2 independent initializations (15–30 s / point, 15° cutoff, all 4 constellations)"
        color_hex = "#16A34A"
        rating_sl = "Odlično stojišče za RTK izmero"
        rating_en = "Excellent site for RTK surveying"

    return {
        "site_score": site_score,
        "multipath_risk": mp_sl,
        "multipath_risk_sl": mp_sl,
        "multipath_risk_en": mp_en,
        "recommended_method_sl": method_sl,
        "recommended_method_en": method_en,
        "recommended_duration_sl": duration_sl,
        "recommended_duration_en": duration_en,
        "rating_sl": rating_sl,
        "rating_en": rating_en,
        "warnings_sl": warnings_sl,
        "warnings_en": warnings_en,
        "color_hex": color_hex,
        "in_slovenia": bool(in_slovenia),
    }


PLOTLY_TOUCH_SAFE_CONFIG: dict[str, Any] = {
    "scrollZoom": False,
    "doubleClick": False,
    "displayModeBar": "hover",
    "displaylogo": False,
    "modeBarButtonsToRemove": [
        "zoom2d",
        "pan2d",
        "select2d",
        "lasso2d",
        "zoomIn2d",
        "zoomOut2d",
        "autoScale2d",
        "resetScale2d",
        "toggleSpikelines",
        "hoverClosestCartesian",
        "hoverCompareCartesian",
    ],
}


def make_plotly_touch_safe(
    fig: Any,
    *,
    allow_3d_orbit: bool = False,
    hovermode: str | None = None,
) -> Any:
    """Lock 2D/polar Plotly charts against accidental box-zoom, pan, or double-click zoom on tablets/desktop."""
    if fig is None:
        return fig
    has_3d = False
    try:
        for tr in getattr(fig, "data", ()) or ():
            if str(getattr(tr, "type", "")).lower() in ("surface", "scatter3d", "mesh3d"):
                has_3d = True
                break
    except Exception:
        has_3d = False

    if not (allow_3d_orbit and has_3d):
        fig.update_layout(dragmode=False)

    # Lock all 2D cartesian axes (safe no-op on pure polar figures)
    try:
        fig.update_xaxes(fixedrange=True)
        fig.update_yaxes(fixedrange=True)
    except Exception:
        pass

    if hovermode is not None:
        fig.update_layout(hovermode=hovermode)
    return fig


def build_animated_skyplot_figure(
    gnss_res: dict[str, Any],
    *,
    selected_ep_idx: int = 0,
    lang: str = "sl",
) -> Any:
    """Build an interactive Plotly Polar Skyplot with terrain/canopy/photo horizon, ground tracks & Play/Pause animation."""
    import plotly.graph_objects as go

    tl_df: pd.DataFrame = gnss_res["timeline_df"]
    t_labels = tl_df["time_str"].tolist()
    n_ep = len(t_labels)
    sel_idx = max(0, min(int(selected_ep_idx), max(0, n_ep - 1)))

    az_c = np.asarray(gnss_res["az_centers_deg"], dtype=np.float64)
    az_closed = np.append(az_c, az_c[0])
    terr_closed = np.append(gnss_res["terrain_mask_deg"], gnss_res["terrain_mask_deg"][0])
    obs_closed = np.append(gnss_res["obstacle_mask_deg"], gnss_res["obstacle_mask_deg"][0])
    photo_m = gnss_res.get("photo_mask_deg")
    photo_closed = (
        np.append(photo_m, photo_m[0])
        if photo_m is not None and len(photo_m) == len(az_c)
        else np.zeros_like(az_closed)
    )
    cut_closed = np.full_like(az_closed, float(gnss_res["cutoff_deg"]))
    ring_az = np.concatenate([az_closed, az_closed[::-1]])

    # Determine session epoch indices for dashed ground tracks & animation frames
    sh = int(gnss_res.get("session_start_hour", 0))
    eh = int(gnss_res.get("session_end_hour", 24))
    sess_indices = [
        i for i, ts in enumerate(t_labels)
        if sh <= int(str(ts).split(":")[0]) < eh
    ]
    if len(sess_indices) < 4:
        sess_indices = list(range(n_ep))

    # Static background traces (horizon masks + cutoff + dashed ground tracks)
    base_traces: list[Any] = []
    if float(np.max(terr_closed)) > 0.5:
        terr_r = np.concatenate([np.zeros_like(az_closed), terr_closed[::-1]])
        base_traces.append(
            go.Scatterpolar(
                r=terr_r,
                theta=ring_az,
                fill="toself",
                fillcolor="rgba(120, 113, 108, 0.34)",
                line=dict(color="#57534E", width=1.4),
                name="Terenski horizont (DEM)" if lang == "sl" else "Terrain Horizon (DEM)",
            )
        )
    if float(np.max(obs_closed)) > 0.5:
        obs_r = np.concatenate([np.zeros_like(az_closed), obs_closed[::-1]])
        base_traces.append(
            go.Scatterpolar(
                r=obs_r,
                theta=ring_az,
                fill="toself",
                fillcolor="rgba(217, 119, 6, 0.24)",
                line=dict(color="#D97706", width=1.4),
                name="Ovire krošenj / stavb" if lang == "sl" else "Canopy / Building Mask",
            )
        )
    if float(np.max(photo_closed)) > 0.5:
        photo_r = np.concatenate([np.zeros_like(az_closed), photo_closed[::-1]])
        base_traces.append(
            go.Scatterpolar(
                r=photo_r,
                theta=ring_az,
                fill="toself",
                fillcolor="rgba(147, 51, 234, 0.22)",
                line=dict(color="#9333EA", width=1.8, dash="dot"),
                name="Ovire iz terenske foto" if lang == "sl" else "Field Photo Obstruction",
            )
        )
    base_traces.append(
        go.Scatterpolar(
            r=cut_closed,
            theta=az_closed,
            mode="lines",
            line=dict(color="#DC2626", width=1.4, dash="dash"),
            name=f"Elevacijska maska ({int(gnss_res['cutoff_deg'])}°)"
            if lang == "sl"
            else f"Elevation Mask ({int(gnss_res['cutoff_deg'])}°)",
        )
    )

    # Dashed satellite ground tracks over the survey session (grouped per constellation for fast rendering)
    consts = list(gnss_res.get("constellations") or CONSTELLATIONS)
    for const in consts:
        track_by_prn: dict[str, tuple[list[float], list[float]]] = {}
        for ei in sess_indices:
            for s in gnss_res["epoch_sat_states"][ei]:
                if s["constellation"] == const and float(s["el_deg"]) >= 5.0:
                    prn = str(s["prn"])
                    if prn not in track_by_prn:
                        track_by_prn[prn] = ([], [])
                    track_by_prn[prn][0].append(float(s["el_deg"]))
                    track_by_prn[prn][1].append(float(s["az_deg"]))
        r_all: list[float | None] = []
        th_all: list[float | None] = []
        for r_pts, th_pts in track_by_prn.values():
            if len(r_pts) >= 2:
                r_all.extend(r_pts + [None])
                th_all.extend(th_pts + [None])
        if r_all:
            base_traces.append(
                go.Scatterpolar(
                    r=r_all,
                    theta=th_all,
                    mode="lines",
                    line=dict(color=CONSTELLATION_COLORS.get(const, "#64748B"), width=1.0, dash="dot"),
                    opacity=0.35,
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

    def _dynamic_traces_for_epoch(ep_idx: int) -> list[Any]:
        ep_sats = gnss_res["epoch_sat_states"][ep_idx]
        dyn: list[Any] = []
        for const in consts:
            vis_c = [s for s in ep_sats if s["constellation"] == const and s["visible_real"]]
            dyn.append(
                go.Scatterpolar(
                    r=[s["el_deg"] for s in vis_c],
                    theta=[s["az_deg"] for s in vis_c],
                    mode="markers+text",
                    text=[s["prn"] for s in vis_c],
                    textposition="top center",
                    textfont=dict(size=9.5, color="#0F172A"),
                    marker=dict(
                        size=10,
                        color=CONSTELLATION_COLORS.get(const, "#2563EB"),
                        line=dict(color="#FFFFFF", width=1.2),
                    ),
                    hovertemplate="%{text}<br>Az: %{theta:.1f}° · El: %{r:.1f}°<extra>" + const + "</extra>",
                    name=f"{const} ({len(vis_c)})",
                )
            )
        blocked_sats = [s for s in ep_sats if not s["visible_real"]]
        dyn.append(
            go.Scatterpolar(
                r=[s["el_deg"] for s in blocked_sats],
                theta=[s["az_deg"] for s in blocked_sats],
                mode="markers+text",
                text=[s["prn"] for s in blocked_sats],
                textposition="top center",
                textfont=dict(size=8.5, color="#64748B"),
                marker=dict(size=8.5, symbol="x", color="#94A3B8", line=dict(width=1.4)),
                hovertemplate="%{text} (oviran)<br>Az: %{theta:.1f}° · El: %{r:.1f}°<extra></extra>",
                name=("Oviran / pod masko" if lang == "sl" else "Blocked / masked") + f" ({len(blocked_sats)})",
            )
        )
        return dyn

    n_base = len(base_traces)
    init_dyn = _dynamic_traces_for_epoch(sel_idx)
    dyn_indices = list(range(n_base, n_base + len(init_dyn)))

    # Animation frames across session (capped at 36 frames for smooth browser playback)
    anim_step = max(1, len(sess_indices) // 36)
    anim_ep_indices = list(sess_indices[::anim_step])
    if sel_idx not in anim_ep_indices:
        anim_ep_indices.append(sel_idx)
        anim_ep_indices.sort()
    active_frame_pos = anim_ep_indices.index(sel_idx) if sel_idx in anim_ep_indices else 0

    frames: list[Any] = []
    slider_steps: list[dict[str, Any]] = []
    for ei in anim_ep_indices:
        lbl = t_labels[ei]
        frames.append(
            go.Frame(
                data=_dynamic_traces_for_epoch(ei),
                traces=dyn_indices,
                name=lbl,
            )
        )
        slider_steps.append(
            {
                "args": [[lbl], {"frame": {"duration": 350, "redraw": True}, "mode": "immediate"}],
                "label": lbl,
                "method": "animate",
            }
        )

    ep_row = tl_df.iloc[sel_idx]
    vis_ep = int(ep_row.get("visible_real", 0))
    pdop_raw = ep_row["pdop_real"]
    if pd.isna(pdop_raw):
        pdop_ep_str = (
            "N/A (< 4 sat.)"
            if vis_ep < 4
            else ("> 999 (Slabo)" if lang == "sl" else "> 999 (Poor)")
        )
    elif float(pdop_raw) > 999.0:
        pdop_ep_str = "> 999 (Slabo)" if lang == "sl" else "> 999 (Poor)"
    elif float(pdop_raw) >= 10.0:
        pdop_ep_str = f"{float(pdop_raw):.1f} ({'Slabo' if lang == 'sl' else 'Poor'})"
    else:
        pdop_ep_str = f"{float(pdop_raw):.2f}"
    fig = go.Figure(data=base_traces + init_dyn, frames=frames)
    fig.update_layout(
        title=dict(
            text=(
                f"Skyplot · {gnss_res['plan_date']} {t_labels[sel_idx]} · "
                f"{'Vidni' if lang == 'sl' else 'Visible'}: {vis_ep} · PDOP: {pdop_ep_str}"
            ),
            y=0.98,
            yanchor="top",
            font=dict(size=13, color="#0F172A"),
        ),
        polar=dict(
            bgcolor="#FFFFFF",
            domain=dict(x=[0.04, 0.96], y=[0.14, 0.90]),
            angularaxis=dict(
                direction="clockwise",
                rotation=90,
                tickmode="array",
                tickvals=[0, 45, 90, 135, 180, 225, 270, 315],
                ticktext=["N (0°)", "NE", "E (90°)", "SE", "S (180°)", "SW", "W (270°)", "NW"],
                gridcolor="#E2E8F0",
            ),
            radialaxis=dict(
                range=[90, 0],
                tickvals=[90, 60, 30, 0],
                ticktext=["90°", "60°", "30°", "0°"],
                gridcolor="#E2E8F0",
            ),
        ),
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "x": 0.0,
                "y": -0.06,
                "xanchor": "left",
                "yanchor": "top",
                "direction": "left",
                "pad": {"r": 10, "t": 22},
                "buttons": [
                    {
                        "label": "▶ Predvajaj" if lang == "sl" else "▶ Play",
                        "method": "animate",
                        "args": [None, {"frame": {"duration": 420, "redraw": True}, "fromcurrent": True}],
                    },
                    {
                        "label": "⏸ Pavza" if lang == "sl" else "⏸ Pause",
                        "method": "animate",
                        "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                    },
                ],
            }
        ],
        sliders=[
            {
                "active": active_frame_pos,
                "x": 0.22,
                "len": 0.78,
                "xanchor": "left",
                "y": -0.04,
                "yanchor": "top",
                "currentvalue": {"prefix": ("⏱️ Čas: " if lang == "sl" else "⏱️ Time: ")},
                "pad": {"t": 18, "b": 8},
                "steps": slider_steps,
            }
        ],
        height=680,
        margin=dict(t=110, b=120, l=45, r=45),
        paper_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
        ),
    )
    return make_plotly_touch_safe(fig, hovermode="closest")


def compute_dop_yaxis_upper(timeline_df: pd.DataFrame) -> float:
    """Compute a dynamic upper bound for the 24h DOP y-axis with generous headroom (up to 1600 on log scale)."""
    if timeline_df is None or timeline_df.empty:
        return 8.5
    max_dop = 0.0
    for col in ("gdop_real", "pdop_real", "vdop_real", "hdop_real"):
        if col in timeline_df.columns:
            arr = pd.to_numeric(timeline_df[col], errors="coerce").to_numpy(dtype=np.float64)
            fin = arr[np.isfinite(arr) & (arr > 0.0)]
            if fin.size:
                max_dop = max(max_dop, float(np.nanmax(fin)))
    if max_dop <= 0.0:
        return 8.5
    if max_dop <= 10.0:
        return round(max(8.5, max_dop * 1.18), 2)
    capped_peak = min(1000.0, max_dop)
    return round(min(1600.0, max(35.0, capped_peak * 1.65)), 2)


def build_gnss_dop_figure(
    gnss_res: dict[str, Any],
    *,
    lang: str = "sl",
    height: int = 560,
) -> Any:
    """Build stacked constellation visibility + auto-scaled (linear or log) 24h DOP Plotly figure with <4-sat shading."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    tl_df: pd.DataFrame = gnss_res["timeline_df"]
    t_labels = [str(v) for v in tl_df["time_str"].tolist()]

    # Determine max finite DOP across all DOP series (never drop >30 or clamp at 100!)
    def _resolve_dop_col(col_real: str, col_alt: str) -> str | None:
        if col_real in tl_df.columns:
            return col_real
        if col_alt in tl_df.columns:
            return col_alt
        return None

    dop_col_specs = (
        ("gdop_real", "GDOP", "GDOP", dict(color="#64748B", width=1.6, dash="dot")),
        ("pdop_real", "PDOP", "PDOP", dict(color="#DC2626", width=2.4)),
        ("hdop_real", "HDOP", "HDOP", dict(color="#2563EB", width=1.8)),
        ("vdop_real", "VDOP", "VDOP", dict(color="#D97706", width=1.8)),
    )
    max_dop = 0.0
    for col_real, col_alt, _, _ in dop_col_specs:
        c_use = _resolve_dop_col(col_real, col_alt)
        if c_use is not None:
            arr = pd.to_numeric(tl_df[c_use], errors="coerce").to_numpy(dtype=np.float64)
            fin = arr[np.isfinite(arr) & (arr > 0.0)]
            if fin.size:
                max_dop = max(max_dop, float(np.nanmax(fin)))

    use_log_scale = max_dop > 10.0

    dop_sub_title = (
        (
            "Geometrija DOP (log lestvica · GDOP / PDOP / HDOP / VDOP — meji PDOP = 2,0 odlično, 4,0 sprejemljivo)"
            if use_log_scale
            else "Geometrija DOP (GDOP / PDOP / HDOP / VDOP — meji PDOP = 2,0 odlično, 4,0 sprejemljivo)"
        )
        if lang == "sl"
        else (
            "DOP Geometry (log scale · GDOP / PDOP / HDOP / VDOP — thresholds PDOP = 2.0 excellent, 4.0 acceptable)"
            if use_log_scale
            else "DOP Geometry (GDOP / PDOP / HDOP / VDOP — thresholds PDOP = 2.0 excellent, 4.0 acceptable)"
        )
    )

    fig_dop = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.18,
        subplot_titles=(
            "Vidni sateliti po konstelacijah (GPS · GLONASS · Galileo · BeiDou)"
            if lang == "sl"
            else "Visible Satellites by Constellation (GPS · GLONASS · Galileo · BeiDou)",
            dop_sub_title,
        ),
    )
    for const in CONSTELLATIONS:
        col_c = f"vis_{const}"
        if col_c in tl_df.columns and const in (gnss_res.get("constellations") or CONSTELLATIONS):
            fig_dop.add_trace(
                go.Bar(
                    x=t_labels,
                    y=tl_df[col_c],
                    name=const,
                    marker_color=CONSTELLATION_COLORS.get(const, "#2563EB"),
                ),
                row=1,
                col=1,
            )

    all_plotted_dop_vals: list[float] = []

    def _prepare_dop_series(col_name: str | None) -> tuple[list[float | None], list[str]]:
        if col_name is None or col_name not in tl_df.columns:
            na_lbl = "N/A (< 4 sat.)" if lang == "sl" else "N/A (< 4 sats)"
            return [None] * len(tl_df), [na_lbl] * len(tl_df)
        raw = pd.to_numeric(tl_df[col_name], errors="coerce")
        y_vals: list[float | None] = []
        labels: list[str] = []
        for v in raw:
            if pd.isna(v) or not np.isfinite(float(v)) or float(v) <= 0.0:
                y_vals.append(None)
                labels.append("N/A (< 4 sat.)" if lang == "sl" else "N/A (< 4 sats)")
            else:
                fv = float(v)
                if fv > 1000.0:
                    y_vals.append(1000.0)
                    all_plotted_dop_vals.append(1000.0)
                    labels.append("> 1000")
                else:
                    pv = max(0.7, fv) if use_log_scale else fv
                    y_vals.append(pv)
                    all_plotted_dop_vals.append(pv)
                    labels.append(f"{fv:.1f}" if fv >= 100.0 else f"{fv:.2f}")
        return y_vals, labels

    for col_real, col_alt, lbl_name, line_cfg in dop_col_specs:
        y_plot, true_lbls = _prepare_dop_series(_resolve_dop_col(col_real, col_alt))
        fig_dop.add_trace(
            go.Scatter(
                x=t_labels,
                y=y_plot,
                customdata=true_lbls,
                mode="lines",
                name=lbl_name,
                line=line_cfg,
                hovertemplate=f"{lbl_name}: %{{customdata}}<extra></extra>",
            ),
            row=2,
            col=1,
        )

    # Shade intervals where visible satellites < 4 (no 3D GNSS fix possible)
    if "visible_real" in tl_df.columns:
        vis_counts = pd.to_numeric(tl_df["visible_real"], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
    else:
        vis_cols = [f"vis_{c}" for c in CONSTELLATIONS if f"vis_{c}" in tl_df.columns]
        if vis_cols:
            vis_counts = tl_df[vis_cols].fillna(0).sum(axis=1).to_numpy(dtype=np.int64)
        else:
            vis_counts = np.full(len(tl_df), 4, dtype=np.int64)

    low_sat_runs: list[tuple[int, int]] = []
    run_start: int | None = None
    for idx_e, n_vis in enumerate(vis_counts):
        if int(n_vis) < 4:
            if run_start is None:
                run_start = idx_e
        else:
            if run_start is not None:
                low_sat_runs.append((run_start, idx_e - 1))
                run_start = None
    if run_start is not None:
        low_sat_runs.append((run_start, len(vis_counts) - 1))

    if low_sat_runs:
        for s_i, e_i in low_sat_runs:
            fig_dop.add_vrect(
                x0=s_i - 0.5,
                x1=e_i + 0.5,
                fillcolor="rgba(148, 163, 184, 0.18)",
                line_width=0,
                layer="below",
                row=2,
                col=1,
            )
        fig_dop.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(
                    symbol="square",
                    size=11,
                    color="rgba(148, 163, 184, 0.35)",
                    line=dict(color="#94A3B8", width=1),
                ),
                name="< 4 sat. (ni rešitve)" if lang == "sl" else "< 4 sats (no fix)",
                hoverinfo="skip",
            ),
            row=2,
            col=1,
        )

    fig_dop.add_hline(y=2.0, line_dash="dash", line_color="#16A34A", line_width=1.2, row=2, col=1)
    fig_dop.add_hline(y=4.0, line_dash="dot", line_color="#D97706", line_width=1.2, row=2, col=1)
    fig_dop.update_yaxes(title_text="Sat.", row=1, col=1, gridcolor="#E2E8F0")
    if use_log_scale:
        max_plotted = float(np.nanmax(all_plotted_dop_vals)) if all_plotted_dop_vals else 35.0
        y_max_plot = min(1600.0, max(35.0, max_plotted * 1.65))
        log_ticks = [tv for tv in (1, 2, 4, 8, 15, 30, 60, 100, 200, 500, 1000) if tv <= y_max_plot]
        fig_dop.update_yaxes(
            title_text="DOP (log)",
            type="log",
            tickmode="array",
            tickvals=log_ticks,
            ticktext=[str(tv) for tv in log_ticks],
            range=[math.log10(0.7), math.log10(y_max_plot)],
            row=2,
            col=1,
            gridcolor="#E2E8F0",
        )
    else:
        y_upper = compute_dop_yaxis_upper(tl_df)
        fig_dop.update_yaxes(
            title_text="DOP",
            type="linear",
            range=[0, y_upper],
            row=2,
            col=1,
            gridcolor="#E2E8F0",
        )
    fig_dop.update_xaxes(nticks=12, gridcolor="#E2E8F0")
    fig_dop.update_layout(
        barmode="stack",
        height=int(height),
        margin=dict(t=45, b=65, l=55, r=25),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
    )
    return make_plotly_touch_safe(fig_dop, hovermode="x unified")


def build_gnss_field_report_txt(
    gnss_res: dict[str, Any],
    kp_info: dict[str, Any] | None = None,
    coords_all: dict[str, Any] | None = None,
    *,
    lang: str = "sl",
) -> bytes:
    """Build a clean, structured geodetic GNSS field mission plan report (UTF-8 .txt)."""
    g_sum = gnss_res.get("summary") or {}
    ep_meta = gnss_res.get("ephemeris_meta") or {}
    tl_df: pd.DataFrame = gnss_res["timeline_df"]
    top_w = g_sum.get("top_windows") or []

    lines: list[str] = []
    if lang == "sl":
        lines.append("===================================================================")
        lines.append("GEODETSKI TERENSKI NAČRT GNSS IZMERE (DALJINSKO ZAZNAVANJE)")
        lines.append("===================================================================")
        lines.append(f"Datum izmere: {gnss_res.get('plan_date')} ({gnss_res.get('tz_name')})")
        lines.append(f"WGS84: φ = {gnss_res['lat']:.6f}°, λ = {gnss_res['lon']:.6f}°")
        if coords_all:
            lines.append(f"WGS84 (DMS): {coords_all.get('lat_dms', '')}, {coords_all.get('lon_dms', '')}")
            if coords_all.get("d96_e") is not None:
                lines.append(f"D96/TM (EPSG:3794): E = {coords_all['d96_e']:,.2f} m, N = {coords_all['d96_n']:,.2f} m")
            if coords_all.get("d48_y") is not None:
                lines.append(f"D48/GK (EPSG:3912): Y = {coords_all['d48_y']:,.2f} m, X = {coords_all['d48_x']:,.2f} m")
            lines.append(f"UTM {coords_all.get('utm_zone')}{coords_all.get('utm_hemi')} (EPSG:{coords_all.get('utm_epsg')}): E = {coords_all.get('utm_e', 0):,.2f} m, N = {coords_all.get('utm_n', 0):,.2f} m")
        lines.append(f"Višina stojišča H: {g_sum.get('station_elev_m', 0):.1f} m | Antena: {gnss_res.get('ant_height_m', 2.0):.1f} m | Maska: {gnss_res.get('cutoff_deg', 15.0):.0f}°")
        lines.append(f"Konstelacije: {', '.join(gnss_res.get('constellations') or [])}")
        lines.append(f"Vir efemerid: {ep_meta.get('source_name', '')} | Epoha: {ep_meta.get('ephemeris_epoch_utc', '')}")
        lines.append(f"Sky View Factor (SVF): {g_sum.get('svf_pct', 0):.1f} % | Zastiranje neba: {g_sum.get('sky_blocked_pct', 0):.1f} %")
        if kp_info:
            lines.append(f"Ionosfera (NOAA Kp): Kp = {kp_info.get('kp')} ({kp_info.get('label_sl')}) — {kp_info.get('desc_sl')}")
        lines.append("")
        lines.append("--- TOP 3 OPTIMALNA ČASOVNA OKNA IZMERE ---")
        for w in top_w:
            lines.append(f"  #{w['rank']}: {w['start_time']}–{w['end_time']} | Povp. PDOP={w['mean_pdop']:.2f} (Max {w['max_pdop']:.2f}) | Min sat.={w['min_sats']} | {w['quality_sl']}")
        lines.append("")
        lines.append("--- URNI PREGLED VIDNOSTI IN DOP ---")
    else:
        lines.append("===================================================================")
        lines.append("GEODETIC GNSS FIELD MISSION PLAN")
        lines.append("===================================================================")
        lines.append(f"Survey Date: {gnss_res.get('plan_date')} ({gnss_res.get('tz_name')})")
        lines.append(f"WGS84: lat = {gnss_res['lat']:.6f}°, lon = {gnss_res['lon']:.6f}°")
        if coords_all:
            lines.append(f"WGS84 (DMS): {coords_all.get('lat_dms', '')}, {coords_all.get('lon_dms', '')}")
            if coords_all.get("d96_e") is not None:
                lines.append(f"D96/TM (EPSG:3794): E = {coords_all['d96_e']:,.2f} m, N = {coords_all['d96_n']:,.2f} m")
            if coords_all.get("d48_y") is not None:
                lines.append(f"D48/GK (EPSG:3912): Y = {coords_all['d48_y']:,.2f} m, X = {coords_all['d48_x']:,.2f} m")
            lines.append(f"UTM {coords_all.get('utm_zone')}{coords_all.get('utm_hemi')} (EPSG:{coords_all.get('utm_epsg')}): E = {coords_all.get('utm_e', 0):,.2f} m, N = {coords_all.get('utm_n', 0):,.2f} m")
        lines.append(f"Station Elev H: {g_sum.get('station_elev_m', 0):.1f} m | Antenna: {gnss_res.get('ant_height_m', 2.0):.1f} m | Cutoff: {gnss_res.get('cutoff_deg', 15.0):.0f}°")
        lines.append(f"Constellations: {', '.join(gnss_res.get('constellations') or [])}")
        lines.append(f"Ephemeris Source: {ep_meta.get('source_name_en', ep_meta.get('source_name', ''))} | Epoch: {ep_meta.get('ephemeris_epoch_utc', '')}")
        lines.append(f"Sky View Factor (SVF): {g_sum.get('svf_pct', 0):.1f}% | Sky Blocked: {g_sum.get('sky_blocked_pct', 0):.1f}%")
        if kp_info:
            lines.append(f"Ionosphere (NOAA Kp): Kp = {kp_info.get('kp')} ({kp_info.get('label_en')}) — {kp_info.get('desc_en')}")
        lines.append("")
        lines.append("--- TOP 3 OPTIMAL SURVEY WINDOWS ---")
        for w in top_w:
            lines.append(f"  #{w['rank']}: {w['start_time']}–{w['end_time']} | Mean PDOP={w['mean_pdop']:.2f} (Max {w['max_pdop']:.2f}) | Min Sats={w['min_sats']} | {w['quality_en']}")
        lines.append("")
        lines.append("--- HOURLY VISIBILITY & DOP SUMMARY ---")

    lines.append("Time  | UTC   | Vis | GPS | GLO | GAL | BDS |  PDOP |  HDOP |  VDOP |  GDOP")
    lines.append("------+-------+-----+-----+-----+-----+-----+-------+-------+-------+------")
    hourly = tl_df[tl_df["time_str"].astype(str).str.endswith(":00")]
    if hourly.empty:
        hourly = tl_df.iloc[::4]
    for _, r in hourly.iterrows():
        def _fd(v: Any) -> str:
            return f"{float(v):5.2f}" if pd.notna(v) else "  N/A"
        lines.append(
            f"{str(r['time_str']):5s} | {str(r.get('utc_str', '')):5s} | {int(r['visible_real']):3d} | "
            f"{int(r.get('vis_GPS', 0)):3d} | {int(r.get('vis_GLONASS', 0)):3d} | {int(r.get('vis_Galileo', 0)):3d} | "
            f"{int(r.get('vis_BeiDou', 0)):3d} | {_fd(r['pdop_real'])} | {_fd(r['hdop_real'])} | "
            f"{_fd(r['vdop_real'])} | {_fd(r['gdop_real'])}"
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


# ---------------------------------------------------------------------------
# 6. Phase 4: Multi-Point GNSS Planning & 3D Tachymetry Line-of-Sight (LoS)
# ---------------------------------------------------------------------------
_R_EARTH_EFF_M: float = 6_371_000.0 / (1.0 - 0.13)  # Effective Earth radius with standard optical refraction k = 0.13


def generate_candidate_points_in_polygon(
    polygon_geojson_4326: dict[str, Any],
    *,
    n_points: int = 6,
    h_inst_m: float = 1.60,
) -> list[dict[str, Any]]:
    """Generate ``n_points`` (4–9) evenly distributed candidate GNSS/tachymetry stations inside a WGS84 polygon."""
    from shapely.geometry import Point as _ShpPoint, shape as _shp_shape

    geom_raw = polygon_geojson_4326.get("geometry") if isinstance(polygon_geojson_4326, dict) and "geometry" in polygon_geojson_4326 else polygon_geojson_4326
    poly = _shp_shape(geom_raw)
    if poly.is_empty or poly.area <= 0:
        return []

    target_n = max(2, min(16, int(n_points)))
    minx, miny, maxx, maxy = poly.bounds
    c_lat = 0.5 * (miny + maxy)
    c_lon = 0.5 * (minx + maxx)
    epsg_m, _ = get_best_metric_crs(c_lat, c_lon, mode="auto")

    # Project polygon bounds to metric CRS and sample regular grid inside polygon
    sw_e, sw_n = transform_coords(minx, miny, EPSG_WGS84, epsg_m)
    ne_e, ne_n = transform_coords(maxx, maxy, EPSG_WGS84, epsg_m)
    span_e = max(10.0, ne_e - sw_e)
    span_n = max(10.0, ne_n - sw_n)

    # Oversample candidate grid, keep points strictly inside polygon, then pick well-spaced subset
    grid_n = max(4, int(math.ceil(math.sqrt(target_n * 3.5))))
    xs = np.linspace(sw_e + 0.08 * span_e, ne_e - 0.08 * span_e, grid_n)
    ys = np.linspace(sw_n + 0.08 * span_n, ne_n - 0.08 * span_n, grid_n)
    inside: list[tuple[float, float, float, float]] = []
    for ye in ys:
        for xe in xs:
            lon_p, lat_p = transform_coords(float(xe), float(ye), epsg_m, EPSG_WGS84)
            if poly.contains(_ShpPoint(lon_p, lat_p)):
                inside.append((float(xe), float(ye), float(lat_p), float(lon_p)))

    if not inside:
        rep = poly.representative_point()
        return [
            {
                "id": "T1",
                "lat": round(float(rep.y), 6),
                "lon": round(float(rep.x), 6),
                "h_inst_m": round(float(h_inst_m), 2),
            }
        ]

    # Farthest-point greedy selection starting from centroid-closest point for optimal spatial spread
    arr_xy = np.array([(p[0], p[1]) for p in inside], dtype=np.float64)
    cent = np.mean(arr_xy, axis=0)
    first_idx = int(np.argmin(np.sum((arr_xy - cent) ** 2, axis=1)))
    chosen_idx = [first_idx]
    while len(chosen_idx) < min(target_n, len(inside)):
        chosen_xy = arr_xy[chosen_idx]
        d2 = np.min(np.sum((arr_xy[:, None, :] - chosen_xy[None, :, :]) ** 2, axis=2), axis=1)
        d2[chosen_idx] = -1.0
        nxt = int(np.argmax(d2))
        if d2[nxt] <= 0:
            break
        chosen_idx.append(nxt)

    # Order north-to-south, west-to-east for intuitive T1..Tn numbering
    chosen_pts = [inside[i] for i in chosen_idx]
    chosen_pts.sort(key=lambda p: (-round(p[1] / 25.0), p[0]))

    return [
        {
            "id": f"T{i + 1}",
            "lat": round(p[2], 6),
            "lon": round(p[3], 6),
            "h_inst_m": round(float(h_inst_m), 2),
        }
        for i, p in enumerate(chosen_pts)
    ]


def compute_3d_tachymetry_los(
    e1: float,
    n1: float,
    h_inst1_m: float,
    e2: float,
    n2: float,
    h_inst2_m: float,
    ground_h_grid: np.ndarray,
    obs_h_grid: np.ndarray,
    obs_cls_grid: np.ndarray | None,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    *,
    step_m: float = 2.0,
    clearance_threshold_m: float = 0.35,
    id1: str = "T1",
    id2: str = "T2",
) -> dict[str, Any]:
    """Evaluate 3D optical Line-of-Sight (LoS) for tachymetry between two metric stations ``(e1, n1)`` and ``(e2, n2)``.

    Samples the 3D sightline every ``step_m`` (default ``2.0 m``) between
    ``Z_1 = H_ground(T1) + h_inst1`` and ``Z_2 = H_ground(T2) + h_inst2``,
    including Earth curvature & standard optical refraction correction
    ``-d*(D - d) / (2 * R_eff)``.
    """
    xv = np.asarray(x_coords, dtype=np.float64)
    yv = np.asarray(y_coords, dtype=np.float64)
    gh = np.asarray(ground_h_grid, dtype=np.float32)
    oh = np.asarray(obs_h_grid, dtype=np.float32)
    oc = np.asarray(obs_cls_grid, dtype=np.uint8) if obs_cls_grid is not None else np.zeros_like(oh, dtype=np.uint8)

    dx = float(e2) - float(e1)
    dy = float(n2) - float(n1)
    dist_m = float(math.hypot(dx, dy))

    def _sample_grid(grid: np.ndarray, ex: np.ndarray, ny_arr: np.ndarray) -> np.ndarray:
        # Fast vectorized nearest/bilinear-safe index lookup supporting both ascending and descending y_coords
        if xv.size >= 2:
            x0, x1 = float(xv[0]), float(xv[-1])
            fx = (ex - x0) / (x1 - x0) * (xv.size - 1) if x1 != x0 else np.zeros_like(ex)
            ix = np.clip(np.rint(fx).astype(np.int64), 0, xv.size - 1)
        else:
            ix = np.zeros(ex.shape, dtype=np.int64)
        if yv.size >= 2:
            y0, y1 = float(yv[0]), float(yv[-1])
            fy = (ny_arr - y0) / (y1 - y0) * (yv.size - 1) if y1 != y0 else np.zeros_like(ny_arr)
            iy = np.clip(np.rint(fy).astype(np.int64), 0, yv.size - 1)
        else:
            iy = np.zeros(ny_arr.shape, dtype=np.int64)
        return grid[iy, ix]

    h_g1 = float(_sample_grid(gh, np.array([e1]), np.array([n1]))[0])
    h_g2 = float(_sample_grid(gh, np.array([e2]), np.array([n2]))[0])
    if not math.isfinite(h_g1):
        h_g1 = 300.0
    if not math.isfinite(h_g2):
        h_g2 = h_g1

    z1 = h_g1 + float(h_inst1_m)
    z2 = h_g2 + float(h_inst2_m)

    if dist_m < 4.0:
        return {
            "from_id": str(id1),
            "to_id": str(id2),
            "pair_label": f"{id1} ↔ {id2}",
            "dist_m": round(dist_m, 1),
            "vidno": True,
            "min_clearance_m": round(min(float(h_inst1_m), float(h_inst2_m)), 2),
            "block_dist_m": None,
            "block_excess_m": 0.0,
            "block_type": None,
            "block_type_sl": "—",
            "block_type_en": "—",
            "z_start_m": round(z1, 2),
            "z_end_m": round(z2, 2),
        }

    # Skip immediate 2.5 m around each tripod/prism so station-edge pixels never self-occlude
    margin = min(2.5, 0.15 * dist_m)
    n_samples = max(3, int(math.ceil((dist_m - 2.0 * margin) / max(0.5, float(step_m)))) + 1)
    d_arr = np.linspace(margin, dist_m - margin, n_samples, dtype=np.float64)
    frac = d_arr / dist_m
    ex_s = float(e1) + dx * frac
    ny_s = float(n1) + dy * frac

    g_prof = _sample_grid(gh, ex_s, ny_s).astype(np.float64)
    g_prof = np.where(np.isfinite(g_prof), g_prof, h_g1 + (h_g2 - h_g1) * frac)
    o_prof = _sample_grid(oh, ex_s, ny_s).astype(np.float64)
    o_prof = np.where(np.isfinite(o_prof), np.maximum(o_prof, 0.0), 0.0)
    c_prof = _sample_grid(oc, ex_s, ny_s)

    # Earth curvature & optical refraction correction: bulge lowers effective sightline relative to terrain
    curv_corr = -(d_arr * (dist_m - d_arr)) / (2.0 * _R_EARTH_EFF_M)
    z_los = z1 + (z2 - z1) * frac + curv_corr
    z_surf = g_prof + o_prof
    clearance = z_los - z_surf

    idx_min = int(np.argmin(clearance))
    min_clear = float(clearance[idx_min])
    vidno = bool(min_clear > float(clearance_threshold_m))

    block_dist: float | None = None
    block_excess: float = 0.0
    block_type: str | None = None
    block_sl = "—"
    block_en = "—"

    if not vidno:
        block_dist = round(float(d_arr[idx_min]), 1)
        block_excess = round(max(0.0, float(-min_clear)), 2)
        obs_here = float(o_prof[idx_min])
        cls_here = int(c_prof[idx_min])
        if obs_here >= 0.5:
            if cls_here == 2:
                block_type, block_sl, block_en = "stavba", "stavba", "building"
            elif cls_here in (1, 3):
                block_type, block_sl, block_en = "vegetacija", "vegetacija", "vegetation"
            else:
                block_type, block_sl, block_en = "ovira", "ovira (DMP)", "obstacle (DSM)"
        else:
            block_type, block_sl, block_en = "relief", "relief", "terrain"

    return {
        "from_id": str(id1),
        "to_id": str(id2),
        "pair_label": f"{id1} ↔ {id2}",
        "dist_m": round(dist_m, 1),
        "vidno": vidno,
        "min_clearance_m": round(min_clear, 2),
        "block_dist_m": block_dist,
        "block_excess_m": block_excess,
        "block_type": block_type,
        "block_type_sl": block_sl,
        "block_type_en": block_en,
        "z_start_m": round(z1, 2),
        "z_end_m": round(z2, 2),
    }


def _compute_network_connectivity(
    stations_ranked: list[dict[str, Any]],
    los_pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute graph connectivity, isolated stations, and recommended GNSS eccentric tie-in pairs."""
    ids = [str(s["id"]) for s in stations_ranked]
    adj: dict[str, list[str]] = {sid: [] for sid in ids}
    for p in los_pairs:
        if p.get("vidno"):
            u, v = str(p["from_id"]), str(p["to_id"])
            if u in adj and v in adj:
                adj[u].append(v)
                adj[v].append(u)

    isolated = [sid for sid in ids if len(adj[sid]) == 0]
    is_connected = False
    if len(ids) >= 2:
        visited: set[str] = set()
        queue = [ids[0]]
        while queue:
            cur = queue.pop(0)
            if cur in visited:
                continue
            visited.add(cur)
            for nb in adj[cur]:
                if nb not in visited:
                    queue.append(nb)
        is_connected = len(visited) == len(ids)
    elif len(ids) == 1:
        is_connected = True

    score_by_id = {str(s["id"]): int(s.get("score", 0)) for s in stations_ranked}
    eccentric_recs: list[dict[str, Any]] = []
    for s in stations_ranked:
        sid = str(s["id"])
        sc = int(s.get("score", 0))
        if sc < 65 and adj.get(sid):
            best_nb = max(adj[sid], key=lambda nb: score_by_id.get(nb, 0))
            if score_by_id.get(best_nb, 0) >= 70:
                eccentric_recs.append(
                    {
                        "target_id": sid,
                        "target_score": sc,
                        "eccentric_id": best_nb,
                        "eccentric_score": score_by_id[best_nb],
                    }
                )

    clear_cnt = sum(1 for p in los_pairs if p.get("vidno"))
    return {
        "n_stations": len(ids),
        "n_pairs": len(los_pairs),
        "n_clear_pairs": clear_cnt,
        "n_blocked_pairs": len(los_pairs) - clear_cnt,
        "is_connected": is_connected,
        "isolated_stations": isolated,
        "all_have_backsight": (len(isolated) == 0 and len(ids) >= 2),
        "eccentric_recommendations": eccentric_recs,
    }


def analyze_multipoint_gnss_and_los(
    points: list[dict[str, Any]],
    dt_utc: datetime | None = None,
    elev_mask_deg: float = 15.0,
    constellations: Sequence[str] | None = None,
    auto_lidar: bool = True,
    *,
    target_epsg: str | None = None,
    lidar_data: dict[str, Any] | None = None,
    prebuilt_grid: dict[str, Any] | None = None,
    tz_name: str = "Europe/Ljubljana",
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Phase 4 Multi-Point GNSS Planning & 3D Tachymetry Line-of-Sight (LoS) engine.

    Builds ONE shared unified 3D terrain + obstacle grid covering all stations (plus ±300 m buffer,
    capped to 1500 × 1500 m), evaluates GNSS visibility/SVF/PDOP/score for every station ``T1..Tn``,
    and computes 3D optical tachymetry Line-of-Sight between every station pair ``(Ti, Tj)``.
    """
    def _prog(pct: float, msg: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(float(pct), str(msg))
            except Exception:
                pass

    if not points:
        raise ValueError("Vsaj ena točka je obvezna za večtočkovno GNSS analizo.")

    norm_pts: list[dict[str, Any]] = []
    for idx, pt in enumerate(points):
        pid = str(pt.get("id") or f"T{idx + 1}").strip() or f"T{idx + 1}"
        lat_p = float(pt["lat"])
        lon_p = float(pt["lon"])
        h_i = float(pt.get("h_inst_m") or pt.get("ant_height_m") or 1.60)
        norm_pts.append({"id": pid, "lat": lat_p, "lon": lon_p, "h_inst_m": max(0.2, min(15.0, h_i))})

    c_lat = float(np.mean([p["lat"] for p in norm_pts]))
    c_lon = float(np.mean([p["lon"] for p in norm_pts]))
    if not target_epsg:
        target_epsg, _ = get_best_metric_crs(c_lat, c_lon, mode="auto")

    for p in norm_pts:
        pe, pn = transform_coords(p["lon"], p["lat"], EPSG_WGS84, target_epsg)
        p["e_m"] = float(pe)
        p["n_m"] = float(pn)

    es = np.array([p["e_m"] for p in norm_pts], dtype=np.float64)
    ns = np.array([p["n_m"] for p in norm_pts], dtype=np.float64)
    cent_e = float(0.5 * (es.min() + es.max()))
    cent_n = float(0.5 * (ns.min() + ns.max()))
    half_span = float(max(es.max() - es.min(), ns.max() - ns.min()) * 0.5)
    # Shared bounding radius: stations half-span + 300 m buffer, capped at 750 m (1500 x 1500 m)
    grid_radius_m = float(max(350.0, min(750.0, half_span + 300.0)))

    sel_const = [c for c in (constellations or CONSTELLATIONS) if c in CONSTELLATIONS] or list(CONSTELLATIONS)
    eff_dt_utc = dt_utc if isinstance(dt_utc, datetime) else datetime.now(timezone.utc)
    if eff_dt_utc.tzinfo is None:
        eff_dt_utc = eff_dt_utc.replace(tzinfo=timezone.utc)

    # 1. Build ONE shared unified 3D terrain + obstacle grid
    lidar_status = "disabled"
    lidar_diagnostic = ""
    lidar_tiles_loaded: list[str] = []
    model_source_sl = "OSM stavbe & drevesa (5 m) + ESA WorldCover 10 m + Copernicus DEM"
    open_sky_overlay_uri: str | None = None
    open_sky_bounds_4326: list[list[float]] | None = None

    if isinstance(prebuilt_grid, dict):
        x_coords = np.asarray(prebuilt_grid["x_coords"], dtype=np.float64)
        y_coords = np.asarray(prebuilt_grid["y_coords"], dtype=np.float64)
        ground_h_grid = np.asarray(prebuilt_grid["ground_h_grid"], dtype=np.float32)
        obs_h_grid = np.asarray(prebuilt_grid["obs_h_grid"], dtype=np.float32)
        obs_cls_grid = np.asarray(
            prebuilt_grid.get("obs_cls_grid", np.zeros_like(obs_h_grid, dtype=np.uint8)),
            dtype=np.uint8,
        )
        terrain_mask_cent = np.zeros(N_AZ_SECTORS, dtype=np.float64)
        model_source_sl = str(prebuilt_grid.get("source_label") or "Sintetični 3D model (test)")
        use_live_tle_eff = bool(prebuilt_grid.get("use_live_tle", False))
    else:
        use_live_tle_eff = True
        _prog(0.15, "Gradim skupno 3D mrežo terena in ovir za vse točke...")

        # Optional GURS/ARSO LiDAR/WCS for Slovenia
        eff_lidar = lidar_data
        if eff_lidar is None and auto_lidar:
            try:
                from lidar_gurs import fetch_arso_lidar_tiles

                auto_l = fetch_arso_lidar_tiles(c_lat, c_lon, radius_m=min(500.0, grid_radius_m), res_m=2.0)
                if isinstance(auto_l, dict) and auto_l.get("ok"):
                    eff_lidar = auto_l
                    lidar_status = str(auto_l.get("lidar_status") or "ok")
                    lidar_tiles_loaded = list(auto_l.get("tile_codes") or [])
                elif isinstance(auto_l, dict):
                    lidar_status = str(auto_l.get("lidar_status") or "failed")
                    lidar_diagnostic = str(auto_l.get("lidar_diagnostic") or "")
            except Exception as exc:
                lidar_status = "failed"
                lidar_diagnostic = str(exc)

        # Copernicus DEM 30 m for distant terrain mask + ground elevation grid
        terrain_mask_cent, dem_h_c, dem_ok, _ = fetch_copernicus_dem_mask_and_overlay(
            c_lat, c_lon, ant_height_m=1.60, radius_m=5000.0, overlay_radius_m=1400.0
        )

        # Unified local obstacle grid via fetch_sentinel2_obstacle_mask (handles LiDAR + OSM + Meta/WRI + WorldCover)
        _prog(0.40, "Združujem 3D ovire (stavbe, drevesa, krošnje) v skupno mrežo...")
        s2_u = fetch_sentinel2_obstacle_mask(
            c_lat,
            c_lon,
            ant_height_m=1.60,
            radius_m=grid_radius_m,
            target_epsg=target_epsg,
            lidar_data=eff_lidar if (isinstance(eff_lidar, dict) and eff_lidar.get("ok")) else None,
            lidar_dynamic_update=True,
        )

        if isinstance(s2_u, dict) and s2_u.get("ok") and s2_u.get("x_coords") is not None:
            x_coords = np.asarray(s2_u["x_coords"], dtype=np.float64)
            y_coords = np.asarray(s2_u["y_coords"], dtype=np.float64)
            if s2_u.get("prebuilt_obs_h") is not None:
                obs_h_grid = np.asarray(s2_u["prebuilt_obs_h"], dtype=np.float32)
                obs_cls_grid = np.asarray(s2_u.get("obs_cls", np.zeros_like(obs_h_grid, dtype=np.uint8)), dtype=np.uint8)
            else:
                obs_h_grid, obs_cls_grid, _ = classify_surface_obstruction_heights(
                    np.asarray(s2_u["ndvi_arr"], dtype=np.float32),
                    np.asarray(s2_u["ndbi_arr"], dtype=np.float32),
                    worldcover_arr=s2_u.get("worldcover_arr"),
                    green_refl=s2_u.get("green_refl"),
                    swir1_refl=s2_u.get("swir1_refl"),
                    osm_bldg_h_arr=s2_u.get("osm_bldg_h_arr"),
                    osm_available=bool(s2_u.get("osm_available", False)),
                    osm_tree_h_arr=s2_u.get("osm_tree_h_arr"),
                    meta_canopy_h_arr=s2_u.get("meta_canopy_h_arr"),
                    cleared_canopy_mask=s2_u.get("cleared_canopy_mask"),
                )
            model_source_sl = f"{s2_u.get('landcover_source') or 'OSM + WorldCover 10 m'} + Copernicus DEM"
            open_sky_bounds_4326 = s2_u.get("open_sky_bounds_4326")
            if isinstance(eff_lidar, dict) and eff_lidar.get("ok") and eff_lidar.get("dmr_grid") is not None:
                ground_h_grid = np.asarray(eff_lidar["dmr_grid"], dtype=np.float32)
                if ground_h_grid.shape != obs_h_grid.shape:
                    from PIL import Image

                    im_g = Image.fromarray(ground_h_grid, mode="F").resize(
                        (obs_h_grid.shape[1], obs_h_grid.shape[0]), resample=Image.Resampling.BILINEAR
                    )
                    ground_h_grid = np.asarray(im_g, dtype=np.float32)
            else:
                # Sample Copernicus DEM onto the exact (y_coords, x_coords) grid (or flat dem_h_c fallback)
                ground_h_grid = np.full(obs_h_grid.shape, float(dem_h_c if dem_ok else 300.0), dtype=np.float32)
                try:
                    import planetary_computer as pc
                    import pystac_client
                    from odc.stac import load as odc_load

                    sw_lon_g, sw_lat_g = transform_coords(float(x_coords.min()), float(y_coords.min()), target_epsg, EPSG_WGS84)
                    ne_lon_g, ne_lat_g = transform_coords(float(x_coords.max()), float(y_coords.max()), target_epsg, EPSG_WGS84)
                    cat_d = pystac_client.Client.open(
                        "https://planetarycomputer.microsoft.com/api/stac/v1",
                        modifier=pc.sign_inplace,
                    )
                    items_d = list(cat_d.search(collections=["cop-dem-glo-30"], bbox=[sw_lon_g - 0.005, sw_lat_g - 0.005, ne_lon_g + 0.005, ne_lat_g + 0.005], max_items=4).items())
                    if items_d:
                        ds_d = odc_load(items_d, bands=["data"], bbox=[sw_lon_g - 0.002, sw_lat_g - 0.002, ne_lon_g + 0.002, ne_lat_g + 0.002], crs=target_epsg, resolution=30.0)
                        da_d = ds_d["data"].isel(time=0).compute()
                        da_i = da_d.interp(x=x_coords, y=y_coords, method="linear")
                        arr_g = np.asarray(da_i.values, dtype=np.float32)
                        if arr_g.shape == obs_h_grid.shape and np.any(np.isfinite(arr_g)):
                            med_g = float(np.nanmedian(arr_g))
                            ground_h_grid = np.where(np.isfinite(arr_g), arr_g, med_g).astype(np.float32)
                except Exception:
                    pass
        else:
            # Pure OSM + flat DEM fallback when Sentinel-2 STAC is unavailable
            res_fb = 5.0
            x_coords = np.arange(cent_e - grid_radius_m, cent_e + grid_radius_m + 1e-6, res_fb, dtype=np.float64)
            y_coords = np.arange(cent_n + grid_radius_m, cent_n - grid_radius_m - 1e-6, -res_fb, dtype=np.float64)
            obs_h_grid = np.zeros((y_coords.size, x_coords.size), dtype=np.float32)
            obs_cls_grid = np.zeros((y_coords.size, x_coords.size), dtype=np.uint8)
            ground_h_grid = np.full(obs_h_grid.shape, float(dem_h_c if dem_ok else 300.0), dtype=np.float32)
            osm_fb = _fetch_osm_obstacles(c_lat, c_lon, radius_m=min(600.0, grid_radius_m))
            if isinstance(osm_fb, dict) and osm_fb.get("ok"):
                _, _, b_h, _ = _rasterize_osm_buildings_5m(
                    osm_fb.get("buildings") or [], cent_e, cent_n, target_epsg, radius_m=grid_radius_m, res_m=res_fb
                )
                if b_h.shape == obs_h_grid.shape:
                    obs_h_grid = np.maximum(obs_h_grid, b_h)
                    obs_cls_grid[b_h > 0] = 2
            sw_lon_g, sw_lat_g = transform_coords(float(x_coords.min()), float(y_coords.min()), target_epsg, EPSG_WGS84)
            ne_lon_g, ne_lat_g = transform_coords(float(x_coords.max()), float(y_coords.max()), target_epsg, EPSG_WGS84)
            open_sky_bounds_4326 = [[float(sw_lat_g), float(sw_lon_g)], [float(ne_lat_g), float(ne_lon_g)]]

    # 2. Propagate 24h SGP4 orbits ONCE at network centroid (24 hourly epochs + current epoch)
    _prog(0.62, "Računam 24-urne SGP4 tirnice satelitov za vse postaje...")
    tle_cat = fetch_gnss_tle_catalog(sel_const) if use_live_tle_eff else {
        "tles": {},
        "source_name": "Nominalna Walker konstelacija (offline)",
        "source_kind": "nominal_walker",
    }
    day_start_utc = datetime(eff_dt_utc.year, eff_dt_utc.month, eff_dt_utc.day, 0, 0, tzinfo=timezone.utc)
    epochs_24h = [day_start_utc + timedelta(hours=h) for h in range(24)]
    epochs_all = [eff_dt_utc] + epochs_24h
    mean_g_h = float(np.nanmedian(ground_h_grid)) if ground_h_grid.size else 300.0
    sats_by_ep, orbit_src = propagate_gnss_constellations(
        sel_const,
        lat_deg=c_lat,
        lon_deg=c_lon,
        h_m=mean_g_h + 1.60,
        epochs_utc=epochs_all,
        use_live_tle=use_live_tle_eff,
        tle_catalog=tle_cat,
    )

    # 3. Per-station GNSS evaluation (SVF, PDOP/HDOP/VDOP, score 0-100, multipath, method)
    _prog(0.78, "Ocenjujem SVF, DOP in večpotnost za posamezne točke...")
    zeros_f = np.zeros(obs_h_grid.shape, dtype=np.float32)
    stations_out: list[dict[str, Any]] = []
    in_slo = is_in_slovenia(c_lat, c_lon)

    for p in norm_pts:
        pe, pn, h_inst = float(p["e_m"]), float(p["n_m"]), float(p["h_inst_m"])
        ix0 = int(np.argmin(np.abs(x_coords - pe))) if x_coords.size else 0
        iy0 = int(np.argmin(np.abs(y_coords - pn))) if y_coords.size else 0
        h_ground_p = float(ground_h_grid[iy0, ix0]) if np.isfinite(ground_h_grid[iy0, ix0]) else mean_g_h

        # Local 360° horizon obstruction mask at this station using the unified 3D obstacle grid
        obs_mask_p, _ = compute_obstacle_mask_from_s2_indices(
            zeros_f,
            zeros_f,
            x_coords,
            y_coords,
            pe,
            pn,
            ant_height_m=h_inst,
            min_dist_m=2.0,
            max_dist_m=min(350.0, grid_radius_m),
            prebuilt_obs_h=obs_h_grid,
            prebuilt_obs_cls=obs_cls_grid,
        )
        phys_mask_p = np.maximum(terrain_mask_cent, obs_mask_p)
        total_mask_p = np.maximum(float(elev_mask_deg), phys_mask_p)

        # Hemispherical Sky View Factor (SVF = mean(cos^2(theta_mask)))
        svf_p = round(100.0 * float(np.mean(np.cos(np.deg2rad(np.clip(phys_mask_p, 0.0, 90.0))) ** 2)), 1)

        # Current epoch & 24h DOP metrics
        ep_pdops: list[float] = []
        ep_hdops: list[float] = []
        ep_vdops: list[float] = []
        ep_nvis: list[int] = []
        cur_pdop, cur_hdop, cur_vdop, cur_nvis = float("nan"), float("nan"), float("nan"), 0

        for ep_idx, sat_list in enumerate(sats_by_ep):
            vis_az: list[float] = []
            vis_el: list[float] = []
            for sat in sat_list:
                el = float(sat["el_deg"])
                az = float(sat["az_deg"])
                sec = int((az % 360.0) // (360.0 / float(N_AZ_SECTORS))) % N_AZ_SECTORS
                if el >= float(total_mask_p[sec]):
                    vis_az.append(az)
                    vis_el.append(el)
            pdop_v, hdop_v, vdop_v, _gdop_v = compute_dop_from_az_el(vis_az, vis_el)
            if ep_idx == 0:
                cur_nvis = len(vis_az)
                cur_pdop = float(pdop_v)
                cur_hdop = float(hdop_v)
                cur_vdop = float(vdop_v)
            else:
                ep_nvis.append(len(vis_az))
                if math.isfinite(float(pdop_v)):
                    ep_pdops.append(float(pdop_v))
                if math.isfinite(float(hdop_v)):
                    ep_hdops.append(float(hdop_v))
                if math.isfinite(float(vdop_v)):
                    ep_vdops.append(float(vdop_v))

        mean_pdop_24 = round(float(np.mean(ep_pdops)), 2) if ep_pdops else (round(cur_pdop, 2) if math.isfinite(cur_pdop) else 9.99)
        mean_hdop_24 = round(float(np.mean(ep_hdops)), 2) if ep_hdops else (round(cur_hdop, 2) if math.isfinite(cur_hdop) else 9.99)
        mean_vdop_24 = round(float(np.mean(ep_vdops)), 2) if ep_vdops else (round(cur_vdop, 2) if math.isfinite(cur_vdop) else 9.99)
        mean_nvis_24 = round(float(np.mean(ep_nvis)), 1) if ep_nvis else float(cur_nvis)

        # Station GNSS score (0–100): SVF (55%) + PDOP quality (35%) + satellite redundancy (10%)
        svf_term = np.clip((svf_p - 20.0) / 75.0, 0.0, 1.0) * 55.0
        pdop_eff = cur_pdop if math.isfinite(cur_pdop) else mean_pdop_24
        pdop_term = np.clip((5.0 - pdop_eff) / 3.8, 0.0, 1.0) * 35.0
        sat_term = np.clip((mean_nvis_24 - 4.0) / 14.0, 0.0, 1.0) * 10.0
        score = int(round(float(np.clip(svf_term + pdop_term + sat_term, 0.0, 100.0))))

        if svf_p >= 75.0 and pdop_eff <= 2.2:
            mp_risk_sl, mp_risk_en = "Nizko", "Low"
            method_sl = "RTK (SIGNAL)" if in_slo else "RTK (NTRIP)"
            method_en = "RTK (SIGNAL)" if in_slo else "RTK (NTRIP)"
        elif svf_p >= 55.0 and pdop_eff <= 3.2:
            mp_risk_sl, mp_risk_en = "Srednje", "Moderate"
            method_sl = "Statična izmera (30–60 min) ali RTK + kontrola"
            method_en = "Static (30–60 min) or RTK with check"
        else:
            mp_risk_sl, mp_risk_en = "Visoko", "High"
            method_sl = "Ekscentrično GNSS + tahimeter (ali dolga statična)"
            method_en = "Eccentric GNSS + total station (or long static)"

        stations_out.append(
            {
                "id": p["id"],
                "lat": round(p["lat"], 6),
                "lon": round(p["lon"], 6),
                "e_m": round(pe, 2),
                "n_m": round(pn, 2),
                "h_ground_m": round(h_ground_p, 1),
                "h_inst_m": round(h_inst, 2),
                "svf_pct": svf_p,
                "pdop_now": round(cur_pdop, 2) if math.isfinite(cur_pdop) else None,
                "hdop_now": round(cur_hdop, 2) if math.isfinite(cur_hdop) else None,
                "vdop_now": round(cur_vdop, 2) if math.isfinite(cur_vdop) else None,
                "n_sats_now": int(cur_nvis),
                "mean_pdop_24h": mean_pdop_24,
                "mean_hdop_24h": mean_hdop_24,
                "mean_vdop_24h": mean_vdop_24,
                "mean_sats_24h": mean_nvis_24,
                "score": score,
                "multipath_sl": mp_risk_sl,
                "multipath_en": mp_risk_en,
                "method_sl": method_sl,
                "method_en": method_en,
            }
        )

    # Rank stations by GNSS score descending (tie-break by SVF)
    stations_ranked = sorted(stations_out, key=lambda s: (-int(s["score"]), -float(s["svf_pct"])))
    for rank_i, st_d in enumerate(stations_ranked, start=1):
        st_d["rank"] = rank_i

    # 4. 3D Tachymetry Optical Line-of-Sight between ALL pairs (Ti, Tj), i < j
    _prog(0.90, "Računam 3D tahimetrično optično vidnost (Line-of-Sight) med pari točk...")
    los_pairs: list[dict[str, Any]] = []
    los_matrix: dict[str, dict[str, bool]] = {p["id"]: {} for p in norm_pts}
    for i in range(len(norm_pts)):
        los_matrix[norm_pts[i]["id"]][norm_pts[i]["id"]] = True
        for j in range(i + 1, len(norm_pts)):
            pi, pj = norm_pts[i], norm_pts[j]
            los_d = compute_3d_tachymetry_los(
                pi["e_m"],
                pi["n_m"],
                pi["h_inst_m"],
                pj["e_m"],
                pj["n_m"],
                pj["h_inst_m"],
                ground_h_grid,
                obs_h_grid,
                obs_cls_grid,
                x_coords,
                y_coords,
                step_m=2.0,
                clearance_threshold_m=0.35,
                id1=pi["id"],
                id2=pj["id"],
            )
            los_d["from_lat"] = pi["lat"]
            los_d["from_lon"] = pi["lon"]
            los_d["to_lat"] = pj["lat"]
            los_d["to_lon"] = pj["lon"]
            los_pairs.append(los_d)
            los_matrix[pi["id"]][pj["id"]] = bool(los_d["vidno"])
            los_matrix[pj["id"]][pi["id"]] = bool(los_d["vidno"])

    connectivity = _compute_network_connectivity(stations_ranked, los_pairs)
    _prog(1.0, "Večtočkovna GNSS in tahimetrična analiza zaključena.")

    return {
        "ok": True,
        "center_lat": c_lat,
        "center_lon": c_lon,
        "target_epsg": target_epsg,
        "dt_utc": eff_dt_utc.isoformat(),
        "elev_mask_deg": float(elev_mask_deg),
        "constellations": sel_const,
        "orbit_source": orbit_src,
        "model_source_sl": model_source_sl,
        "lidar_status": lidar_status,
        "lidar_diagnostic": lidar_diagnostic,
        "lidar_tiles_loaded": lidar_tiles_loaded,
        "open_sky_overlay_uri": open_sky_overlay_uri,
        "open_sky_bounds_4326": open_sky_bounds_4326,
        "stations": stations_ranked,
        "los_pairs": los_pairs,
        "los_matrix": los_matrix,
        "connectivity": connectivity,
    }


def build_multipoint_ai_summary(mp_res: dict[str, Any], *, lang: str = "sl") -> str:
    """Build a concise structured text summary of multi-point GNSS + 3D LoS results for Workspace 5 AI Assistant."""
    sts = mp_res.get("stations") or []
    pairs = mp_res.get("los_pairs") or []
    conn = mp_res.get("connectivity") or {}
    lines: list[str] = []
    if lang == "sl":
        lines.append("Pripravi strokovni geodetski terenski načrt izmere za naslednjo večtočkovno GNSS + tahimetrično mrežo:")
        lines.append(f"Model ovir: {mp_res.get('model_source_sl', '3D model')} | CRS: {mp_res.get('target_epsg', 'EPSG:3794')}")
        lines.append("Stojišča (razvrščena po GNSS oceni):")
        for s in sts:
            lines.append(
                f"  - {s['id']}: WGS84 ({s['lat']:.6f}, {s['lon']:.6f}), H={s['h_ground_m']} m, "
                f"SVF={s['svf_pct']}%, PDOP={s['mean_pdop_24h']}, ocena={s['score']}/100, metoda={s['method_sl']}"
            )
        lines.append("Tahimetrična optična vidnost (3D Line-of-Sight):")
        for p in pairs:
            if p["vidno"]:
                lines.append(f"  - {p['pair_label']} ({p['dist_m']} m): VIDNO (min. odmik +{p['min_clearance_m']} m)")
            else:
                lines.append(
                    f"  - {p['pair_label']} ({p['dist_m']} m): ZAKRITO na {p['block_dist_m']} m "
                    f"({p['block_type_sl']}, presega vizuro za {p['block_excess_m']} m)"
                )
        lines.append(
            f"Povezanost mreže: {'povezana poligonska mreža' if conn.get('is_connected') else 'nepovezana mreža'}, "
            f"vidnih parov {conn.get('n_clear_pairs', 0)}/{conn.get('n_pairs', 0)}, "
            f"izolirane točke: {', '.join(conn.get('isolated_stations') or []) or 'brez'}."
        )
        lines.append("Predlagaj vrstni red meritev, katere točke izmeriti z RTK/statičnim GNSS kot osnovo in kako tahimetrično navezati zakrite točke.")
    else:
        lines.append("Prepare a professional geodetic field-survey plan for the following multi-point GNSS + tachymetry network:")
        lines.append(f"Obstacle model: {mp_res.get('model_source_sl', '3D model')} | CRS: {mp_res.get('target_epsg', 'EPSG:3794')}")
        lines.append("Stations (ranked by GNSS score):")
        for s in sts:
            lines.append(
                f"  - {s['id']}: WGS84 ({s['lat']:.6f}, {s['lon']:.6f}), H={s['h_ground_m']} m, "
                f"SVF={s['svf_pct']}%, PDOP={s['mean_pdop_24h']}, score={s['score']}/100, method={s['method_en']}"
            )
        lines.append("Tachymetry optical visibility (3D Line-of-Sight):")
        for p in pairs:
            if p["vidno"]:
                lines.append(f"  - {p['pair_label']} ({p['dist_m']} m): CLEAR (min clearance +{p['min_clearance_m']} m)")
            else:
                lines.append(
                    f"  - {p['pair_label']} ({p['dist_m']} m): BLOCKED at {p['block_dist_m']} m "
                    f"({p['block_type_en']}, exceeds sightline by {p['block_excess_m']} m)"
                )
        lines.append(
            f"Network connectivity: {'connected traverse' if conn.get('is_connected') else 'disconnected network'}, "
            f"clear pairs {conn.get('n_clear_pairs', 0)}/{conn.get('n_pairs', 0)}, "
            f"isolated stations: {', '.join(conn.get('isolated_stations') or []) or 'none'}."
        )
        lines.append("Recommend the survey sequence, which stations to establish with RTK/static GNSS, and how to tie in obstructed points via total station.")
    return "\n".join(lines)


