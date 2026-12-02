"""Geodetic Multi-Day GNSS Ephemeris Availability Checker & Batch Downloader.

Supports:
- Broadcast Multi-GNSS RINEX v3.xx navigation files (BRDC) from BKG and NASA CDDIS
- Precise SP3 orbits (Ultra-Rapid ULT, Rapid RAP, Final FIN) from CODE (AIUB), ESOC (ESA),
  IGS Combined, GFZ Potsdam, and NASA CDDIS
- Satellite antenna phase-center calibration ANTEX (igs20.atx)
- Exact GPS Week (WWWW), GPS Day of Week (D), Day of Year (DDD), and MJD conversions
- Publication latency & availability forecasting with expected release dates
- Parallel batch download, optional .gz decompression (ready for pGSat.exe / RTKLIB), and ZIP packaging
"""

from __future__ import annotations

import ftplib
import gzip
import io
import os
import re
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Sequence
from urllib.parse import urljoin, urlparse

import requests
from requests.adapters import HTTPAdapter

DEFAULT_HTTP_TIMEOUT: tuple[float, float] = (4.0, 12.0)
DEFAULT_FTP_TIMEOUT: float = 6.0

# ---------------------------------------------------------------------------
# Constants & Product Specifications
# ---------------------------------------------------------------------------
GPS_EPOCH = date(1980, 1, 6)
MJD_EPOCH = date(1858, 11, 17)
MAX_BATCH_DAYS = 31

EPHEMERIS_PRODUCTS: tuple[str, ...] = (
    "BRDC",
    "BRDC_V2",
    "ULT",
    "RAP",
    "FIN",
    "CLK",
    "ERP",
    "EOM",
    "BIA",
    "IONEX",
)
STATIC_GEODETIC_PRODUCTS: tuple[str, ...] = ("ANTEX", "SLO_VRP2016", "GPT3", "NGS_ANTCAL")
ANALYSIS_CENTERS: tuple[str, ...] = ("CODE", "ESOC", "IGS", "GFZ")

ANALYSIS_CENTER_LABELS: dict[str, str] = {
    "CODE": "CODE (AIUB Bern)",
    "ESOC": "ESOC (ESA Navigation Office)",
    "IGS": "IGS (Combined)",
    "GFZ": "GFZ (Potsdam)",
}

EPHEMERIS_PRODUCT_SPECS: dict[str, dict[str, Any]] = {
    "BRDC": {
        "code": "BRDC",
        "name_sl": "S satelita oddane (BRDC RINEX v3.xx)",
        "name_en": "Broadcast Multi-GNSS (BRDC RINEX v3.xx)",
        "ext": ".rnx",
        "latency_min_days": 0.15,
        "latency_nom_days": 0.20,
        "latency_max_days": 0.50,
        "latency_label_sl": "2–4 ure po koncu dneva (UTC)",
        "latency_label_en": "2–4 hours after end of day (UTC)",
        "accuracy_sl": "~1,0–1,5 m (tirnica) / ~5 ns (ura)",
        "accuracy_en": "~1.0–1.5 m (orbit) / ~5 ns (clock)",
        "needs_ac": False,
    },
    "BRDC_V2": {
        "code": "BRDC_V2",
        "name_sl": "S satelita oddane — RINEX v2.x (GPS .YYn + GLO .YYg)",
        "name_en": "Broadcast RINEX v2.x (GPS .YYn + GLO .YYg)",
        "ext": ".n/.g",
        "latency_min_days": 0.15,
        "latency_nom_days": 0.20,
        "latency_max_days": 0.50,
        "latency_label_sl": "2–4 ure po koncu dneva (UTC)",
        "latency_label_en": "2–4 hours after end of day (UTC)",
        "accuracy_sl": "~1,0–1,5 m (GPS + GLONASS nav)",
        "accuracy_en": "~1.0–1.5 m (GPS + GLONASS nav)",
        "needs_ac": False,
    },
    "ULT": {
        "code": "ULT",
        "name_sl": "Precizne Ultra-Rapid (ULT .sp3)",
        "name_en": "Precise Ultra-Rapid (ULT .sp3)",
        "ext": ".sp3",
        "latency_min_days": 0.15,
        "latency_nom_days": 0.25,
        "latency_max_days": 0.45,
        "latency_label_sl": "3–9 ur (6-urne posodobitve, 48 h lok)",
        "latency_label_en": "3–9 hours (6-hourly updates, 48 h arc)",
        "accuracy_sl": "~3–5 cm (opazovano) / ~5–10 cm (napoved)",
        "accuracy_en": "~3–5 cm (observed) / ~5–10 cm (predicted)",
        "needs_ac": True,
    },
    "RAP": {
        "code": "RAP",
        "name_sl": "Precizne Rapid (RAP .sp3)",
        "name_en": "Precise Rapid (RAP .sp3)",
        "ext": ".sp3",
        "latency_min_days": 0.75,
        "latency_nom_days": 1.75,
        "latency_max_days": 2.00,
        "latency_label_sl": "17–41 ur po koncu dneva (UTC)",
        "latency_label_en": "17–41 hours after end of day (UTC)",
        "accuracy_sl": "~2,5 cm (tirnica) / ~75 ps (ura)",
        "accuracy_en": "~2.5 cm (orbit) / ~75 ps (clock)",
        "needs_ac": True,
    },
    "FIN": {
        "code": "FIN",
        "name_sl": "Precizne Final (FIN .sp3)",
        "name_en": "Precise Final (FIN .sp3)",
        "ext": ".sp3",
        "latency_min_days": 12.0,
        "latency_nom_days": 14.0,
        "latency_max_days": 18.0,
        "latency_label_sl": "12–18 dni po izmeri",
        "latency_label_en": "12–18 days after observation",
        "accuracy_sl": "~1,5–2,0 cm (tirnica) / ~20–75 ps (ura)",
        "accuracy_en": "~1.5–2.0 cm (orbit) / ~20–75 ps (clock)",
        "needs_ac": True,
    },
    "CLK": {
        "code": "CLK",
        "name_sl": "Precizni popravki ur satelitov (CLK .clk)",
        "name_en": "Precise Satellite Clocks (CLK .clk)",
        "ext": ".clk",
        "latency_min_days": 0.75,
        "latency_nom_days": 1.75,
        "latency_max_days": 18.0,
        "latency_label_sl": "17–41 ur (RAP) / 12–18 dni (FIN)",
        "latency_label_en": "17–41 h (RAP) / 12–18 days (FIN)",
        "accuracy_sl": "~20–75 ps (30 s / 5 s vzorčenje, PPP)",
        "accuracy_en": "~20–75 ps (30 s / 5 s sampling, PPP)",
        "needs_ac": True,
    },
    "ERP": {
        "code": "ERP",
        "name_sl": "Parametri orientacije Zemlje (ERP .erp)",
        "name_en": "Earth Rotation Parameters (ERP .erp)",
        "ext": ".erp",
        "latency_min_days": 0.75,
        "latency_nom_days": 1.75,
        "latency_max_days": 18.0,
        "latency_label_sl": "17–41 ur (RAP) / 12–18 dni (FIN)",
        "latency_label_en": "17–41 h (RAP) / 12–18 days (FIN)",
        "accuracy_sl": "Položaj pola (x, y) + UT1-UTC / LOD",
        "accuracy_en": "Polar motion (x, y) + UT1-UTC / LOD",
        "needs_ac": True,
    },
    "EOM": {
        "code": "EOM",
        "name_sl": "Matrika orientacije Zemlje ITRF→ICRF (IERS EOM)",
        "name_en": "Earth Orientation Matrix ITRF→ICRF (IERS EOM)",
        "ext": ".txt",
        "latency_min_days": 0.0,
        "latency_nom_days": 0.0,
        "latency_max_days": 0.0,
        "latency_label_sl": "Takoj (IERS C04 / predikcija)",
        "latency_label_en": "Immediate (IERS C04 / prediction)",
        "accuracy_sl": "Matrika 3×3 (a11..a33) + kvaternion (q1..q4) ITRF→ICRF",
        "accuracy_en": "3×3 Matrix (a11..a33) + Quaternion (q1..q4) ITRF→ICRF",
        "needs_ac": False,
    },
    "BIA": {
        "code": "BIA",
        "name_sl": "Kodne in fazne pristranskosti DCB/OSB (BIA .bia)",
        "name_en": "Code & Phase Biases DCB/OSB (BIA .bia)",
        "ext": ".bia",
        "latency_min_days": 1.0,
        "latency_nom_days": 2.5,
        "latency_max_days": 14.0,
        "latency_label_sl": "2–5 dni (RAP/MGX) / 12–18 dni (FIN)",
        "latency_label_en": "2–5 days (RAP/MGX) / 12–18 days (FIN)",
        "accuracy_sl": "SINEX BIAS v1.00 (OSB/DCB za PPP/NAV)",
        "accuracy_en": "SINEX BIAS v1.00 (OSB/DCB for PPP/NAV)",
        "needs_ac": True,
    },
    "IONEX": {
        "code": "IONEX",
        "name_sl": "Globalni ionosferski modeli (IONEX .inx)",
        "name_en": "Global Ionosphere Maps (IONEX .inx)",
        "ext": ".inx",
        "latency_min_days": 0.75,
        "latency_nom_days": 2.0,
        "latency_max_days": 14.0,
        "latency_label_sl": "1–2 dni (RAP) / 12–18 dni (FIN)",
        "latency_label_en": "1–2 days (RAP) / 12–18 days (FIN)",
        "accuracy_sl": "2–8 TECU (1 h / 2 h globalna mreža VTEC)",
        "accuracy_en": "2–8 TECU (1 h / 2 h global VTEC grid)",
        "needs_ac": True,
    },
    "ANTEX": {
        "code": "ANTEX",
        "name_sl": "ANTEX kalibracija anten (igs20.atx)",
        "name_en": "ANTEX Antenna Calibration (igs20.atx)",
        "ext": ".atx",
        "latency_min_days": 0.0,
        "latency_nom_days": 0.0,
        "latency_max_days": 0.0,
        "latency_label_sl": "Vedno na voljo",
        "latency_label_en": "Always available",
        "accuracy_sl": "Fazni centri anten satelitov in sprejemnikov (IGS20)",
        "accuracy_en": "Satellite & receiver antenna phase centers (IGS20)",
        "needs_ac": False,
    },
    "SLO_VRP2016": {
        "code": "SLO_VRP2016",
        "name_sl": "Državni model kvazigeoida Slovenije (SLO_VRP2016/Koper)",
        "name_en": "Slovenian National Quasigeoid (SLO_VRP2016/Koper)",
        "ext": ".zip/.gem/.grd",
        "latency_min_days": 0.0,
        "latency_nom_days": 0.0,
        "latency_max_days": 0.0,
        "latency_label_sl": "Vedno na voljo (statični model)",
        "latency_label_en": "Always available (static model)",
        "accuracy_sl": "Pretvorba elipsoidnih višin v SVS2010 (Koper)",
        "accuracy_en": "Ellipsoidal to SVS2010 (Koper) height conversion",
        "needs_ac": False,
    },
    "GPT3": {
        "code": "GPT3",
        "name_sl": "Globalni troposferski model GPT3 (TU Wien)",
        "name_en": "Global Pressure & Temperature GPT3 (TU Wien)",
        "ext": ".grd",
        "latency_min_days": 0.0,
        "latency_nom_days": 0.0,
        "latency_max_days": 0.0,
        "latency_label_sl": "Vedno na voljo (statična mreža)",
        "latency_label_en": "Always available (static grid)",
        "accuracy_sl": "1°×1° / 5°×5° empirični troposferski model (PPP/NAV)",
        "accuracy_en": "1°×1° / 5°×5° empirical troposphere grid (PPP/NAV)",
        "needs_ac": False,
    },
    "NGS_ANTCAL": {
        "code": "NGS_ANTCAL",
        "name_sl": "NGS ANTCAL kalibracija anten (ngs20.atx)",
        "name_en": "NGS ANTCAL Antenna Calibration (ngs20.atx)",
        "ext": ".atx",
        "latency_min_days": 0.0,
        "latency_nom_days": 0.0,
        "latency_max_days": 0.0,
        "latency_label_sl": "Vedno na voljo (NOAA/NGS)",
        "latency_label_en": "Always available (NOAA/NGS)",
        "accuracy_sl": "Absolutne kalibracije sprejemniških anten (IGS20)",
        "accuracy_en": "Absolute receiver antenna calibrations (IGS20)",
        "needs_ac": False,
    },
}

_ANTEX_URLS: tuple[str, ...] = (
    "https://files.igs.org/pub/station/general/igs20.atx",
    "https://navigation-office.esa.int/products/gnss-products/igs20.atx",
)

_GPT3_URLS: tuple[tuple[str, str], ...] = (
    ("gpt3_1.grd", "https://vmf.geo.tuwien.ac.at/codes/gpt3_1.grd"),
    ("gpt3_5.grd", "https://vmf.geo.tuwien.ac.at/codes/gpt3_5.grd"),
)

_NGS_ANTCAL_ATX_URL = "https://geodesy.noaa.gov/ANTCAL/LoadFile?file=ngs20.atx"
_NGS_ANTCAL_PORTAL_URL = "https://geodesy.noaa.gov/ANTCAL/"

_EPROSTOR_QUASIGEOID_PAGE = (
    "https://www.e-prostor.gov.si/podrocja/drzavni-koordinatni-sistem/vertikalna-sestavina/"
)
_GEOSERVIS_QUASIGEOID_PAGE = "https://www.geoservis.si/podpora/uporabno-in-zanimivo"
_GEOSERVIS_FALLBACK_GEM_ZIP = "https://geoservis.si/wp-content/uploads/2026/02/D96-TM_SVRP2016-KP.zip"

_HTTP_HEADERS = {
    "User-Agent": "DaljinskoZaznavanje-GNSS/1.0 (+https://github.com/zanlesnik13-cpu/Daljinsko-zaznavanje)",
    "Accept": "*/*",
}


# ---------------------------------------------------------------------------
# 1. Geodetic Time & Calendar Conversions
# ---------------------------------------------------------------------------
def date_to_gnss_calendar(d: date) -> dict[str, Any]:
    """Convert a ``datetime.date`` into standard geodetic GNSS calendar identifiers.

    Returns ``year``, ``doy`` (1–366), ``doy_str`` (``001``–``366``), ``gps_week`` (WWWW),
    ``gps_dow`` (0=Sunday .. 6=Saturday), ``mjd`` (Modified Julian Date), and ``is_igs20_era``.
    """
    if isinstance(d, datetime):
        d = d.date()
    delta_gps = (d - GPS_EPOCH).days
    gps_week = delta_gps // 7
    gps_dow = delta_gps % 7
    doy = int(d.timetuple().tm_yday)
    mjd = int((d - MJD_EPOCH).days)
    return {
        "date": d.isoformat(),
        "year": int(d.year),
        "doy": doy,
        "doy_str": f"{doy:03d}",
        "gps_week": int(gps_week),
        "gps_week_str": f"{gps_week:04d}",
        "gps_dow": int(gps_dow),
        "mjd": mjd,
        "is_igs20_era": bool(d.year >= 2023 or gps_week >= 2238),
    }


def get_active_nasa_earthdata_token(session_token: str | None = None) -> tuple[str, str]:
    """Resolve optional NASA Earthdata Bearer token from session input, ``st.secrets``, or env."""
    tok = str(session_token or "").strip()
    if tok:
        return tok, "session"
    try:
        import streamlit as st

        sec_tok = str(st.secrets.get("NASA_EARTHDATA_TOKEN", "") or "").strip()
        if sec_tok:
            return sec_tok, "secrets"
    except Exception:
        pass
    env_tok = str(os.environ.get("NASA_EARTHDATA_TOKEN", "") or "").strip()
    if env_tok:
        return env_tok, "env"
    return "", "none"


# ---------------------------------------------------------------------------
# 2. Latency & Availability Checker
# ---------------------------------------------------------------------------
def check_ephemeris_availability(
    target_date: date,
    product_type: str,
    ref_now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Evaluate publication availability for ``(target_date, product_type)`` against geodetic latencies."""
    if isinstance(target_date, datetime):
        target_date = target_date.date()
    p_code = str(product_type or "FIN").strip().upper()
    if p_code in ("BRDC_V2_GPS", "BRDC_V2_GLO"):
        spec_key = "BRDC_V2"
    else:
        spec_key = p_code
    spec = EPHEMERIS_PRODUCT_SPECS.get(spec_key, EPHEMERIS_PRODUCT_SPECS["FIN"])

    now_utc = ref_now_utc or datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)

    # End of observation day (UTC): target_date 23:59:59 -> next day 00:00 UTC
    end_of_obs_utc = datetime(target_date.year, target_date.month, target_date.day, tzinfo=timezone.utc) + timedelta(days=1)
    days_since_obs = (now_utc - end_of_obs_utc).total_seconds() / 86400.0

    if spec_key in STATIC_GEODETIC_PRODUCTS:
        return {
            "product_type": spec_key,
            "target_date": target_date.isoformat(),
            "status": "available",
            "emoji": "🟢",
            "status_label_sl": "Na voljo",
            "status_label_en": "Available",
            "days_since_obs": round(days_since_obs, 2),
            "latency_label_sl": spec["latency_label_sl"],
            "latency_label_en": spec["latency_label_en"],
            "expected_release_date": now_utc.date().isoformat(),
            "days_remaining": 0,
            "message_sl": f"{spec['name_sl']} je vedno na voljo.",
            "message_en": f"{spec['name_en']} is always available.",
        }

    # Future observation dates (beyond Ultra-Rapid 24h predicted arc)
    if target_date > now_utc.date() + timedelta(days=1):
        rel_dt = target_date + timedelta(days=int(round(max(1.0, spec["latency_nom_days"]))))
        rem = max(1, (rel_dt - now_utc.date()).days)
        return {
            "product_type": p_code,
            "target_date": target_date.isoformat(),
            "status": "unavailable",
            "emoji": "🔴",
            "status_label_sl": "Še ni na voljo",
            "status_label_en": "Unavailable",
            "days_since_obs": round(days_since_obs, 2),
            "latency_label_sl": spec["latency_label_sl"],
            "latency_label_en": spec["latency_label_en"],
            "expected_release_date": rel_dt.isoformat(),
            "days_remaining": rem,
            "message_sl": f"Datum {target_date.isoformat()} je v prihodnosti — {p_code} bo predvidoma na voljo okoli {rel_dt.isoformat()}.",
            "message_en": f"Date {target_date.isoformat()} is in the future — {p_code} expected around {rel_dt.isoformat()}.",
        }

    # Ultra-Rapid covers today + ~24h predicted arc
    if p_code == "ULT" and target_date <= now_utc.date() + timedelta(days=1) and days_since_obs >= -1.0:
        return {
            "product_type": p_code,
            "target_date": target_date.isoformat(),
            "status": "available",
            "emoji": "🟢",
            "status_label_sl": "Na voljo",
            "status_label_en": "Available",
            "days_since_obs": round(days_since_obs, 2),
            "latency_label_sl": spec["latency_label_sl"],
            "latency_label_en": spec["latency_label_en"],
            "expected_release_date": target_date.isoformat(),
            "days_remaining": 0,
            "message_sl": f"Ultra-Rapid (ULT) za {target_date.isoformat()} je na voljo (48-urni lok: 24 h opazovano + 24 h napoved).",
            "message_en": f"Ultra-Rapid (ULT) for {target_date.isoformat()} is available (48h arc: 24h observed + 24h predicted).",
        }

    min_d = float(spec["latency_min_days"])
    nom_d = float(spec["latency_nom_days"])
    max_d = float(spec["latency_max_days"])

    if days_since_obs >= nom_d:
        return {
            "product_type": p_code,
            "target_date": target_date.isoformat(),
            "status": "available",
            "emoji": "🟢",
            "status_label_sl": "Na voljo",
            "status_label_en": "Available",
            "days_since_obs": round(days_since_obs, 2),
            "latency_label_sl": spec["latency_label_sl"],
            "latency_label_en": spec["latency_label_en"],
            "expected_release_date": (end_of_obs_utc + timedelta(days=nom_d)).date().isoformat(),
            "days_remaining": 0,
            "message_sl": f"{p_code} za {target_date.isoformat()} je objavljen in pripravljen za prenos.",
            "message_en": f"{p_code} for {target_date.isoformat()} is published and ready to download.",
        }

    # Expected release date based on nominal latency
    exp_dt = (end_of_obs_utc + timedelta(days=nom_d)).date()
    days_rem = max(1, int(round(max(0.0, nom_d - days_since_obs))))

    if days_since_obs >= min_d:
        alt_sl = " Rapid (RAP) in Ultra-Rapid (ULT) sta že na voljo." if p_code == "FIN" else ""
        alt_en = " Rapid (RAP) and Ultra-Rapid (ULT) are already available." if p_code == "FIN" else ""
        return {
            "product_type": p_code,
            "target_date": target_date.isoformat(),
            "status": "pending",
            "emoji": "🟡",
            "status_label_sl": "V objavi / mejni rok",
            "status_label_en": "Pending / borderline",
            "days_since_obs": round(days_since_obs, 2),
            "latency_label_sl": spec["latency_label_sl"],
            "latency_label_en": spec["latency_label_en"],
            "expected_release_date": exp_dt.isoformat(),
            "days_remaining": days_rem,
            "message_sl": f"{p_code} za {target_date.isoformat()} je v oknu objave ({spec['latency_label_sl']}); pričakovano do {exp_dt.isoformat()}.{alt_sl}",
            "message_en": f"{p_code} for {target_date.isoformat()} is within its release window ({spec['latency_label_en']}); expected by {exp_dt.isoformat()}.{alt_en}",
        }

    # Strictly unavailable
    alt_hint_sl = ""
    alt_hint_en = ""
    if p_code == "FIN":
        if days_since_obs >= 1.75:
            alt_hint_sl = " Za ta datum sta že na voljo Rapid (RAP) in BRDC."
            alt_hint_en = " Rapid (RAP) and BRDC are already available for this date."
        elif days_since_obs >= 0.15:
            alt_hint_sl = " Za ta datum sta že na voljo Ultra-Rapid (ULT) in BRDC."
            alt_hint_en = " Ultra-Rapid (ULT) and BRDC are already available for this date."
    elif p_code == "RAP" and days_since_obs >= 0.15:
        alt_hint_sl = " Ultra-Rapid (ULT) in BRDC sta že na voljo."
        alt_hint_en = " Ultra-Rapid (ULT) and BRDC are already available."

    return {
        "product_type": p_code,
        "target_date": target_date.isoformat(),
        "status": "unavailable",
        "emoji": "🔴",
        "status_label_sl": "Še ni na voljo",
        "status_label_en": "Not yet available",
        "days_since_obs": round(days_since_obs, 2),
        "latency_label_sl": spec["latency_label_sl"],
        "latency_label_en": spec["latency_label_en"],
        "expected_release_date": exp_dt.isoformat(),
        "days_remaining": days_rem,
        "message_sl": f"{p_code} za {target_date.isoformat()} še ni objavljen (predvidoma {exp_dt.isoformat()}, čez ~{days_rem} dni).{alt_hint_sl}",
        "message_en": f"{p_code} for {target_date.isoformat()} is not yet published (expected {exp_dt.isoformat()}, in ~{days_rem} days).{alt_hint_en}",
    }


def check_range_availability(
    start_date: date,
    end_date: date,
    product_types: Sequence[str],
    ref_now_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    """Summarize availability across a date range for each requested product type."""
    if end_date < start_date:
        start_date, end_date = end_date, start_date
    n_days = min(MAX_BATCH_DAYS, (end_date - start_date).days + 1)
    dates = [start_date + timedelta(days=i) for i in range(n_days)]
    out: list[dict[str, Any]] = []
    for pt in product_types:
        checks = [check_ephemeris_availability(d, pt, ref_now_utc=ref_now_utc) for d in dates]
        n_avail = sum(1 for c in checks if c["status"] == "available")
        n_pend = sum(1 for c in checks if c["status"] == "pending")
        n_unavail = sum(1 for c in checks if c["status"] == "unavailable")
        latest_rel = max((c["expected_release_date"] for c in checks), default="")
        out.append(
            {
                "product_type": pt,
                "n_days": n_days,
                "n_available": n_avail,
                "n_pending": n_pend,
                "n_unavailable": n_unavail,
                "latest_expected_release": latest_rel,
                "per_day": checks,
            }
        )
    return out


# ---------------------------------------------------------------------------
# 3. HTML Directory Scraper & Candidate URL Discovery
# ---------------------------------------------------------------------------
_HREF_RE = re.compile(r'href=["\']([^"\']+)["\']', re.IGNORECASE)


_EPOCH_RANK = {"0000": 0, "1800": 1, "1200": 2, "0600": 3, "0300": 4}
_EPOCH_EXTRACT_RE = re.compile(r"_\d{7}(\d{4})_")


def _rank_ephemeris_filename(fname: str) -> tuple[int, int, int, str]:
    """Rank candidate ephemeris filenames: OPS > MGX/MGN, 0000 > 1800/1200/0600, .gz > .Z."""
    up = fname.upper()
    if "0OPS" in up:
        stream_rank = 0
    elif any(k in up for k in ("0MGX", "0MGN", "0R03", "0DEM")):
        stream_rank = 1
    else:
        stream_rank = 2

    m_ep = _EPOCH_EXTRACT_RE.search(up)
    ep_rank = _EPOCH_RANK.get(m_ep.group(1), 5) if m_ep else 5

    if up.endswith(".GZ"):
        ext_rank = 0
    elif up.endswith(".Z"):
        ext_rank = 2
    else:
        ext_rank = 1

    return (stream_rank, ep_rank, ext_rank, up)


def extract_matching_links_from_html(
    html_text: str,
    regex_patterns: Sequence[str],
    base_url: str = "",
) -> list[str]:
    """Parse an Apache/Nginx/IGS HTML directory index and return ranked matching file URLs."""
    if not html_text:
        return []
    raw_hrefs = _HREF_RE.findall(html_text)
    if not raw_hrefs:
        return []

    matched: list[str] = []
    seen: set[str] = set()
    for pat in regex_patterns:
        rx = re.compile(pat, re.IGNORECASE)
        hits: list[tuple[tuple[int, int, int, str], str]] = []
        for href in raw_hrefs:
            fname = href.rstrip("/").split("/")[-1]
            if rx.search(fname):
                full_u = urljoin(base_url, href) if base_url else fname
                if full_u not in seen:
                    seen.add(full_u)
                    hits.append((_rank_ephemeris_filename(fname), full_u))
        hits.sort(key=lambda item: item[0])
        matched.extend(u for _, u in hits)
    return matched


def build_ephemeris_sources(
    target_date: date,
    product_type: str,
    analysis_center: str = "IGS",
    *,
    nasa_token: str = "",
) -> dict[str, Any]:
    """Build directory URLs, direct candidate URLs, and filename regex patterns for a given date/product/AC."""
    cal = date_to_gnss_calendar(target_date)
    yyyy = cal["year"]
    ddd = cal["doy_str"]
    wwww = cal["gps_week_str"]
    dow = cal["gps_dow"]
    p_code = str(product_type).strip().upper()
    ac = str(analysis_center or "IGS").strip().upper()
    ydoy = f"{yyyy}{ddd}"

    if p_code == "BRDC":
        dirs = [
            ("BKG IGS", f"https://igs.bkg.bund.de/root_ftp/IGS/BRDC/{yyyy}/{ddd}/", False),
        ]
        if nasa_token:
            dirs.append(("NASA CDDIS", f"https://cddis.nasa.gov/archive/gnss/data/daily/{yyyy}/brdc/", True))

        direct_names = [
            f"BRDC00IGS_R_{ydoy}0000_01D_MN.rnx.gz",
            f"BRDC00WRD_R_{ydoy}0000_01D_MN.rnx.gz",
            f"BRDM00DLR_S_{ydoy}0000_01D_MN.rnx.gz",
            f"BRD400DLR_S_{ydoy}0000_01D_MN.rnx.gz",
            f"brdm{ddd}0.{str(yyyy)[2:]}p.gz",
        ]
        patterns = [
            rf"^BRDC00IGS_R_{ydoy}\d{{4}}_01D_MN\.rnx(\.gz|\.Z)?$",
            rf"^BRDC00WRD_R_{ydoy}\d{{4}}_01D_MN\.rnx(\.gz|\.Z)?$",
            rf"^BRD[M4]00DLR_S_{ydoy}\d{{4}}_01D_MN\.rnx(\.gz|\.Z)?$",
            rf"^brdm{ddd}0\.{str(yyyy)[2:]}p(\.gz|\.Z)?$",
        ]
        return {"dirs": dirs, "direct_names": direct_names, "patterns": patterns, "calendar": cal}

    yy = str(yyyy)[2:]
    if p_code in ("BRDC_V2", "BRDC_V2_GPS", "BRDC_V2_GLO"):
        is_glo = p_code == "BRDC_V2_GLO"
        ext_ch = "g" if is_glo else "n"
        dirs = [
            ("BKG IGS (OBS)", f"https://igs.bkg.bund.de/root_ftp/IGS/obs/{yyyy}/{ddd}/", False),
            ("BKG IGS", f"https://igs.bkg.bund.de/root_ftp/IGS/BRDC/{yyyy}/{ddd}/", False),
        ]
        if not is_glo:
            dirs.append(("SOPAC NAV", f"https://garner.ucsd.edu/pub/nav/{yyyy}/{ddd}/", False))
        if nasa_token:
            dirs.append(
                (
                    "NASA CDDIS",
                    f"https://cddis.nasa.gov/archive/gnss/data/daily/{yyyy}/{ddd}/{yy}{ext_ch}/",
                    True,
                )
            )
        direct_names = [
            f"brdc{ddd}0.{yy}{ext_ch}.gz",
            f"brdc{ddd}0.{yy}{ext_ch}.Z",
            f"zim2{ddd}0.{yy}{ext_ch}.gz",
            f"roth{ddd}0.{yy}{ext_ch}.gz",
            f"wtzr{ddd}0.{yy}{ext_ch}.gz",
            f"pots{ddd}0.{yy}{ext_ch}.gz",
        ]
        patterns = [
            rf"^brdc{ddd}0\.{yy}{ext_ch}(\.gz|\.Z)?$",
            rf"^(zim2|wtzr|pots|graz|roth|auto)[a-z0-9]*{ddd}0\.{yy}{ext_ch}(\.gz|\.Z)?$",
            rf"^[a-z0-9]{{4}}{ddd}0\.{yy}{ext_ch}(\.gz|\.Z)?$",
        ]
        return {"dirs": dirs, "direct_names": direct_names, "patterns": patterns, "calendar": cal}

    if p_code in ("CLK", "ERP", "BIA", "IONEX"):
        ac3 = "COD" if ac == "CODE" else ("ESA" if ac == "ESOC" else ac[:3])
        if ac == "CODE":
            dirs = [
                ("SOPAC IGS", f"https://garner.ucsd.edu/pub/products/{wwww}/", False),
                ("CODE Switch S3", f"https://zhw-b.s3.cloud.switch.ch/aiub/CODE/{yyyy}/", False),
                ("BKG IGS", f"https://igs.bkg.bund.de/root_ftp/IGS/products/{wwww}/", False),
                ("IGN IGS (FTP)", f"ftp://igs.ign.fr/pub/igs/products/{wwww}/", False),
            ]
        elif ac == "ESOC":
            dirs = [
                ("ESOC ESA", f"https://navigation-office.esa.int/products/gnss-products/{wwww}/", False),
                ("SOPAC IGS", f"https://garner.ucsd.edu/pub/products/{wwww}/", False),
                ("BKG IGS", f"https://igs.bkg.bund.de/root_ftp/IGS/products/{wwww}/", False),
                ("IGN IGS (FTP)", f"ftp://igs.ign.fr/pub/igs/products/{wwww}/", False),
            ]
        else:
            dirs = [
                ("SOPAC IGS", f"https://garner.ucsd.edu/pub/products/{wwww}/", False),
                ("BKG IGS", f"https://igs.bkg.bund.de/root_ftp/IGS/products/{wwww}/", False),
                ("IGN IGS (FTP)", f"ftp://igs.ign.fr/pub/igs/products/{wwww}/", False),
            ]
        if nasa_token:
            dirs.append(("NASA CDDIS", f"https://cddis.nasa.gov/archive/gnss/products/{wwww}/", True))

        if p_code == "CLK":
            direct_names = [
                f"{ac3}0OPSFIN_{ydoy}0000_01D_30S_CLK.CLK.gz",
                f"{ac3}0OPSFIN_{ydoy}0000_01D_05S_CLK.CLK.gz",
                f"{ac3}0OPSFIN_{ydoy}0000_01D_05M_CLK.CLK.gz",
                f"{ac3}0OPSRAP_{ydoy}0000_01D_30S_CLK.CLK.gz",
                f"{ac3}0OPSRAP_{ydoy}0000_01D_05M_CLK.CLK.gz",
                f"{ac3}0MGXRAP_{ydoy}0000_01D_30S_CLK.CLK.gz",
                f"{ac3}0MGXFIN_{ydoy}0000_01D_30S_CLK.CLK.gz",
            ]
            patterns = [
                rf"^{ac3}0(OPS|MGX|MGN)(FIN|RAP)_{ydoy}\d{{4}}_01D_(30S|05S|05M)_CLK\.CLK(\.gz|\.Z)?$",
            ]
        elif p_code == "ERP":
            week_start = target_date - timedelta(days=dow)
            ws_cal = date_to_gnss_calendar(week_start)
            ws_ydoy = f"{ws_cal['year']}{ws_cal['doy_str']}"
            direct_names = [
                f"{ac3}0OPSFIN_{ydoy}0000_01D_01D_ERP.ERP.gz",
                f"{ac3}0OPSFIN_{ws_ydoy}0000_07D_01D_ERP.ERP.gz",
                f"{ac3}0OPSRAP_{ydoy}0000_01D_01D_ERP.ERP.gz",
                f"{ac3}0MGXRAP_{ydoy}0000_01D_01D_ERP.ERP.gz",
                f"{ac3}0OPSULT_{ydoy}0000_02D_01D_ERP.ERP.gz",
                f"{ac3.lower()}{wwww}7.erp.Z",
                f"{ac3.lower()}{wwww}7.erp.gz",
            ]
            patterns = [
                rf"^{ac3}0(OPS|MGX|MGN)(FIN|RAP|ULT)_{ydoy}\d{{4}}_(01D|02D)_01D_ERP\.ERP(\.gz|\.Z)?$",
                rf"^{ac3}0(OPS|MGX|MGN)FIN_{ws_ydoy}\d{{4}}_07D_01D_ERP\.ERP(\.gz|\.Z)?$",
                rf"^{ac3.lower()}{wwww}7\.erp(\.gz|\.Z)?$",
            ]
        elif p_code == "BIA":
            if ac == "CODE":
                direct_names = [
                    f"COD0OPSFIN_{ydoy}0000_01D_01D_OSB.BIA.gz",
                    f"COD0OPSRAP_{ydoy}0000_01D_01D_OSB.BIA.gz",
                    f"COD0MGXFIN_{ydoy}0000_01D_01D_OSB.BIA.gz",
                ]
                patterns = [
                    rf"^COD0(OPS|MGX)(FIN|RAP)_{ydoy}\d{{4}}_01D_01D_(OSB|DCB)\.(BIA|BSX)(\.gz|\.Z)?$",
                ]
            elif ac == "GFZ":
                direct_names = [
                    f"GFZ0MGXRAP_{ydoy}0000_01D_01D_DCB.BIA.gz",
                    f"GFZ0MGXRAP_{ydoy}0000_01D_01D_OSB.BIA.gz",
                    f"GFZ0OPSFIN_{ydoy}0000_01D_01D_OSB.BIA.gz",
                ]
                patterns = [
                    rf"^(GFZ|GBM)0(OPS|MGX)(FIN|RAP)_{ydoy}\d{{4}}_01D_01D_(OSB|DCB)\.(BIA|BSX)(\.gz|\.Z)?$",
                ]
            else:
                direct_names = [
                    f"{ac3}0OPSFIN_{ydoy}0000_01D_01D_OSB.BIA.gz",
                    f"{ac3}0OPSRAP_{ydoy}0000_01D_01D_OSB.BIA.gz",
                    f"CAS0MGXRAP_{ydoy}0000_01D_01D_DCB.BIA.gz",
                    f"COD0OPSRAP_{ydoy}0000_01D_01D_OSB.BIA.gz",
                    f"GFZ0MGXRAP_{ydoy}0000_01D_01D_DCB.BIA.gz",
                ]
                patterns = [
                    rf"^{ac3}0(OPS|MGX)(FIN|RAP)_{ydoy}\d{{4}}_01D_01D_(OSB|DCB)\.(BIA|BSX)(\.gz|\.Z)?$",
                    rf"^(CAS|COD|GFZ)0(OPS|MGX)(FIN|RAP)_{ydoy}\d{{4}}_01D_01D_(OSB|DCB)\.(BIA|BSX)(\.gz|\.Z)?$",
                ]
        else:
            # IONEX (Global Ionosphere Maps)
            if ac == "CODE":
                direct_names = [
                    f"COD0OPSFIN_{ydoy}0000_01D_01H_GIM.INX.gz",
                    f"COD0OPSRAP_{ydoy}0000_01D_01H_GIM.INX.gz",
                    f"codg{ddd}0.{yy}i.Z",
                ]
            elif ac == "ESOC":
                direct_names = [
                    f"ESA0OPSFIN_{ydoy}0000_01D_02H_GIM.INX.gz",
                    f"ESA0OPSRAP_{ydoy}0000_01D_01H_GIM.INX.gz",
                    f"ESA0OPSRAP_{ydoy}0000_01D_02H_GIM.INX.gz",
                ]
            else:
                direct_names = [
                    f"{ac3}0OPSFIN_{ydoy}0000_01D_02H_GIM.INX.gz",
                    f"{ac3}0OPSRAP_{ydoy}0000_01D_02H_GIM.INX.gz",
                    f"COD0OPSFIN_{ydoy}0000_01D_01H_GIM.INX.gz",
                    f"igsg{ddd}0.{yy}i.Z",
                ]
            patterns = [
                rf"^{ac3}0(OPS|MGX)(FIN|RAP)_{ydoy}\d{{4}}_01D_(01H|02H)_(GIM|ION)\.INX(\.gz|\.Z)?$",
                rf"^(COD|ESA|IGS)0OPS(FIN|RAP)_{ydoy}\d{{4}}_01D_(01H|02H)_(GIM|ION)\.INX(\.gz|\.Z)?$",
                rf"^(codg|igsg|esag){ddd}0\.{yy}i(\.gz|\.Z)?$",
            ]
        return {"dirs": dirs, "direct_names": direct_names, "patterns": patterns, "calendar": cal}

    # Precise SP3 orbits (ULT / RAP / FIN)
    tier = p_code if p_code in ("ULT", "RAP", "FIN") else "FIN"
    fallback_direct_names: list[str] = []
    fallback_patterns: list[str] = []
    if ac == "CODE":
        # SOPAC + IGN FTP archive COD0OPSFIN, COD0OPSRAP, and COD0OPSULT permanently;
        # Switch S3 holds permanent COD0OPSFIN; BKG / WHU / GSSC act as additional open mirrors.
        if tier == "FIN":
            dirs = [
                ("SOPAC IGS", f"https://garner.ucsd.edu/pub/products/{wwww}/", False),
                ("CODE Switch S3", f"https://zhw-b.s3.cloud.switch.ch/aiub/CODE/{yyyy}/", False),
                ("IGN IGS (FTP)", f"ftp://igs.ign.fr/pub/igs/products/{wwww}/", False),
                ("BKG IGS", f"https://igs.bkg.bund.de/root_ftp/IGS/products/{wwww}/", False),
                ("WHU IGS", f"http://igs.gnsswhu.cn/pub/gps/products/{wwww}/", False),
                ("GSSC ESA", f"https://gssc.esa.int/gnss/products/{wwww}/", False),
            ]
        else:
            dirs = [
                ("SOPAC IGS", f"https://garner.ucsd.edu/pub/products/{wwww}/", False),
                ("IGN IGS (FTP)", f"ftp://igs.ign.fr/pub/igs/products/{wwww}/", False),
                ("BKG IGS", f"https://igs.bkg.bund.de/root_ftp/IGS/products/{wwww}/", False),
                ("CODE Switch S3", f"https://zhw-b.s3.cloud.switch.ch/aiub/CODE/{yyyy}/", False),
                ("WHU IGS", f"http://igs.gnsswhu.cn/pub/gps/products/{wwww}/", False),
                ("GSSC ESA", f"https://gssc.esa.int/gnss/products/{wwww}/", False),
            ]
        if nasa_token:
            dirs.append(("NASA CDDIS", f"https://cddis.nasa.gov/archive/gnss/products/{wwww}/", True))

        if tier == "ULT":
            direct_names = [
                f"COD0OPSULT_{ydoy}0000_02D_05M_ORB.SP3.gz",
                f"COD0OPSULT_{ydoy}1800_02D_05M_ORB.SP3.gz",
                f"COD0OPSULT_{ydoy}1200_02D_05M_ORB.SP3.gz",
                f"COD0OPSULT_{ydoy}0600_02D_05M_ORB.SP3.gz",
                f"COD0OPSULT_{ydoy}0000_02D_15M_ORB.SP3.gz",
                f"COD0OPSULT_{ydoy}1800_02D_15M_ORB.SP3.gz",
            ]
        elif tier == "RAP":
            direct_names = [
                f"COD0OPSRAP_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"COD0MGXRAP_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"COD0OPSRAP_{ydoy}0000_01D_15M_ORB.SP3.gz",
                f"cod{wwww}{dow}.eph_r.Z",
                f"cod{wwww}{dow}.sp3.Z",
            ]
        else:
            direct_names = [
                f"COD0OPSFIN_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"COD0MGXFIN_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"COD0R03FIN_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"COD{wwww}{dow}.EPH.Z",
            ]
        patterns = [
            rf"^COD0(OPS|MGX|R03){tier}_{ydoy}\d{{4}}_(01D|02D)_(05M|15M|30S)_ORB\.SP3(\.gz|\.Z)?$",
            rf"^COD{wwww}{dow}\.(EPH|EPH_R|EPH_U|SP3)(\.gz|\.Z)?$",
        ]
    elif ac == "ESOC":
        dirs = [
            ("ESOC ESA", f"https://navigation-office.esa.int/products/gnss-products/{wwww}/", False),
            ("SOPAC IGS", f"https://garner.ucsd.edu/pub/products/{wwww}/", False),
            ("IGN IGS (FTP)", f"ftp://igs.ign.fr/pub/igs/products/{wwww}/", False),
            ("BKG IGS", f"https://igs.bkg.bund.de/root_ftp/IGS/products/{wwww}/", False),
        ]
        if nasa_token:
            dirs.append(("NASA CDDIS", f"https://cddis.nasa.gov/archive/gnss/products/{wwww}/", True))

        if tier == "ULT":
            direct_names = [
                f"ESA0OPSULT_{ydoy}0000_02D_05M_ORB.SP3.gz",
                f"ESA0OPSULT_{ydoy}0000_02D_15M_ORB.SP3.gz",
                f"ESA0OPSULT_{ydoy}1800_02D_05M_ORB.SP3.gz",
                f"ESA0OPSULT_{ydoy}1200_02D_05M_ORB.SP3.gz",
                f"ESA0OPSULT_{ydoy}0600_02D_05M_ORB.SP3.gz",
            ]
        elif tier == "RAP":
            direct_names = [
                f"ESA0OPSRAP_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"ESA0OPSRAP_{ydoy}0000_01D_15M_ORB.SP3.gz",
            ]
        else:
            direct_names = [
                f"ESA0OPSFIN_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"ESA0MGNFIN_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"ESA0MGXFIN_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"esa{wwww}{dow}.sp3.Z",
            ]
        patterns = [
            rf"^ESA0(OPS|MGN|MGX){tier}_{ydoy}\d{{4}}_(01D|02D)_(05M|15M|30S)_ORB\.SP3(\.gz|\.Z)?$",
            rf"^esa{wwww}{dow}\.sp3(\.gz|\.Z)?$",
        ]
    elif ac == "GFZ":
        if tier == "FIN":
            dirs = [
                ("GFZ Potsdam (FTP)", f"ftp://ftp.gfz-potsdam.de/GNSS/products/final/w{wwww}/", False),
                ("BKG IGS", f"https://igs.bkg.bund.de/root_ftp/IGS/products/{wwww}/", False),
                ("SOPAC IGS", f"https://garner.ucsd.edu/pub/products/{wwww}/", False),
                ("IGN IGS (FTP)", f"ftp://igs.ign.fr/pub/igs/products/{wwww}/", False),
                ("GSSC ESA", f"https://gssc.esa.int/gnss/products/{wwww}/", False),
                ("WHU IGS", f"http://igs.gnsswhu.cn/pub/gps/products/{wwww}/", False),
                ("IGN MGEX (FTP)", f"ftp://igs.ign.fr/pub/igs/products/mgex/{wwww}/", False),
                ("BKG MGEX", f"https://igs.bkg.bund.de/root_ftp/IGS/products/mgex/{wwww}/", False),
            ]
        else:
            dirs = [
                ("SOPAC IGS", f"https://garner.ucsd.edu/pub/products/{wwww}/", False),
                ("IGN IGS (FTP)", f"ftp://igs.ign.fr/pub/igs/products/{wwww}/", False),
                ("BKG IGS", f"https://igs.bkg.bund.de/root_ftp/IGS/products/{wwww}/", False),
                ("IGN MGEX (FTP)", f"ftp://igs.ign.fr/pub/igs/products/mgex/{wwww}/", False),
                ("BKG MGEX", f"https://igs.bkg.bund.de/root_ftp/IGS/products/mgex/{wwww}/", False),
                ("WHU IGS", f"http://igs.gnsswhu.cn/pub/gps/products/{wwww}/", False),
                ("WHU MGEX", f"http://igs.gnsswhu.cn/pub/gps/products/mgex/{wwww}/", False),
            ]
        if nasa_token:
            dirs.append(("NASA CDDIS", f"https://cddis.nasa.gov/archive/gnss/products/{wwww}/", True))

        if tier == "ULT":
            direct_names = [
                f"GFZ0OPSULT_{ydoy}0000_02D_05M_ORB.SP3.gz",
                f"GFZ0OPSULT_{ydoy}1800_02D_05M_ORB.SP3.gz",
                f"GFZ0OPSULT_{ydoy}1200_02D_05M_ORB.SP3.gz",
                f"GFZ0OPSULT_{ydoy}0600_02D_05M_ORB.SP3.gz",
            ]
            patterns = [
                rf"^(GFZ|GBM)0(OPS|MGX)ULT_{ydoy}\d{{4}}_(01D|02D)_(05M|15M|30S)_ORB\.SP3(\.gz|\.Z)?$",
            ]
        elif tier == "RAP":
            direct_names = [
                f"GFZ0OPSRAP_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"GFZ0MGXRAP_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"GBM0MGXRAP_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"GFZ0OPSRAP_{ydoy}0000_01D_15M_ORB.SP3.gz",
                f"GFZ0MGXRAP_{ydoy}0000_01D_15M_ORB.SP3.gz",
            ]
            patterns = [
                rf"^(GFZ|GBM)0(OPS|MGX)RAP_{ydoy}\d{{4}}_01D_(05M|15M|30S)_ORB\.SP3(\.gz|\.Z)?$",
            ]
        else:
            # Pass 1 (strict FIN only across ALL mirrors) -> Pass 2 (MGEX RAP fallback only if no FIN exists anywhere)
            direct_names = [
                f"GFZ0OPSFIN_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"GFZ0OPSFIN_{ydoy}0000_01D_15M_ORB.SP3.gz",
                f"GFZ0MGXFIN_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"GBM0MGXFIN_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"gfz{wwww}{dow}.sp3.Z",
            ]
            patterns = [
                rf"^(GFZ|GBM)0(OPS|MGX)FIN_{ydoy}\d{{4}}_01D_(05M|15M|30S)_ORB\.SP3(\.gz|\.Z)?$",
                rf"^gfz{wwww}{dow}\.sp3(\.gz|\.Z)?$",
            ]
            fallback_direct_names = [
                f"GFZ0MGXRAP_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"GBM0MGXRAP_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"GFZ0MGXRAP_{ydoy}0000_01D_15M_ORB.SP3.gz",
            ]
            fallback_patterns = [
                rf"^(GFZ|GBM)0MGXRAP_{ydoy}\d{{4}}_01D_(05M|15M)_ORB\.SP3(\.gz|\.Z)?$",
            ]
    else:
        # IGS Combined (and other 3-letter ACs) -> IGN FTP (verified live for IGS0OPSFIN!),
        # BKG IGS, SOPAC IGS, and optional NASA CDDIS
        ac3 = ac[:3]
        if tier == "FIN" and ac3 == "IGS":
            dirs = [
                ("BKG IGS", f"https://igs.bkg.bund.de/root_ftp/IGS/products/{wwww}/", False),
                ("SOPAC IGS", f"https://garner.ucsd.edu/pub/products/{wwww}/", False),
                ("IGN IGS (FTP)", f"ftp://igs.ign.fr/pub/igs/products/{wwww}/", False),
            ]
        else:
            dirs = [
                ("BKG IGS", f"https://igs.bkg.bund.de/root_ftp/IGS/products/{wwww}/", False),
                ("SOPAC IGS", f"https://garner.ucsd.edu/pub/products/{wwww}/", False),
                ("IGN IGS (FTP)", f"ftp://igs.ign.fr/pub/igs/products/{wwww}/", False),
            ]
        if nasa_token:
            dirs.append(("NASA CDDIS", f"https://cddis.nasa.gov/archive/gnss/products/{wwww}/", True))

        if tier == "ULT":
            direct_names = [
                f"{ac3}0OPSULT_{ydoy}0000_02D_15M_ORB.SP3.gz",
                f"{ac3}0OPSULT_{ydoy}1800_02D_15M_ORB.SP3.gz",
                f"{ac3}0OPSULT_{ydoy}1200_02D_15M_ORB.SP3.gz",
                f"{ac3}0OPSULT_{ydoy}0600_02D_15M_ORB.SP3.gz",
            ]
        elif tier == "RAP":
            direct_names = [
                f"{ac3}0OPSRAP_{ydoy}0000_01D_15M_ORB.SP3.gz",
                f"{ac3}0OPSRAP_{ydoy}0000_01D_05M_ORB.SP3.gz",
            ]
        else:
            direct_names = [
                f"{ac3}0OPSFIN_{ydoy}0000_01D_15M_ORB.SP3.gz",
                f"{ac3}0OPSFIN_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"{ac3}0MGXFIN_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"{ac3.lower()}{wwww}{dow}.sp3.Z",
            ]
        legacy_pfx = "igu" if tier == "ULT" else ("igr" if tier == "RAP" else ac3.lower())
        patterns = [
            rf"^{ac3}0(OPS|MGX){tier}_{ydoy}\d{{4}}_(01D|02D)_(05M|15M|30S)_ORB\.SP3(\.gz|\.Z)?$",
            rf"^{legacy_pfx}{wwww}{dow}(_\d{{2}})?\.sp3(\.gz|\.Z)?$",
        ]

    return {
        "dirs": dirs,
        "direct_names": direct_names,
        "patterns": patterns,
        "fallback_direct_names": fallback_direct_names,
        "fallback_patterns": fallback_patterns,
        "calendar": cal,
    }


# ---------------------------------------------------------------------------
# 4. Single-Item & Parallel Batch Downloader + ZIP Bundler
# ---------------------------------------------------------------------------
def _maybe_decompress_gz(filename: str, raw_bytes: bytes, decompress_gz: bool) -> tuple[str, bytes]:
    """Decompress ``.gz`` (or ``.Z`` if ``unlzw3`` is available) into plain ``.sp3`` / ``.rnx`` when requested."""
    if not decompress_gz:
        return filename, raw_bytes
    if filename.lower().endswith(".gz"):
        try:
            plain = gzip.decompress(raw_bytes)
            return filename[:-3], plain
        except Exception:
            return filename, raw_bytes
    if filename.endswith(".Z"):
        try:
            import unlzw3  # type: ignore[import-not-found]

            plain = unlzw3.unlzw(raw_bytes)
            return filename[:-2], plain
        except Exception:
            return filename, raw_bytes
    return filename, raw_bytes


def _make_pooled_session() -> requests.Session:
    """Create a thread-safe pooled ``requests.Session`` with connect retries for parallel ephemeris downloads."""
    from urllib3.util.retry import Retry

    sess = requests.Session()
    retry = Retry(
        total=2,
        connect=2,
        read=1,
        backoff_factor=0.35,
        status_forcelist=(429, 502, 503, 504),
        allowed_methods=frozenset(["GET", "HEAD"]),
    )
    adapter = HTTPAdapter(pool_connections=8, pool_maxsize=8, max_retries=retry)
    sess.mount("http://", adapter)
    sess.mount("https://", adapter)
    sess.headers.update(_HTTP_HEADERS)
    return sess


def fetch_directory_listing_cached(
    dir_url: str,
    *,
    dir_cache: dict[str, str],
    dir_lock: threading.Lock,
    session: requests.Session | None = None,
    headers: dict[str, str] | None = None,
    timeout: tuple[float, float] | float = DEFAULT_HTTP_TIMEOUT,
    get_fn: Callable[..., Any] | None = None,
) -> str:
    """Fetch an HTML directory listing at most once per ``dir_url`` across concurrent workers."""
    with dir_lock:
        if dir_url in dir_cache:
            return dir_cache[dir_url]
        html_text = ""
        try:
            requester = get_fn or (session.get if session is not None else requests.get)
            resp = requester(dir_url, headers=headers or {}, timeout=timeout, allow_redirects=True)
            if getattr(resp, "status_code", 0) == 200 and getattr(resp, "text", ""):
                html_text = str(resp.text)
        except Exception:
            html_text = ""
        dir_cache[dir_url] = html_text
        return html_text


_FTP_SEMAPHORE_LOCK = threading.Lock()
_FTP_HOST_SEMAPHORES: dict[str, threading.BoundedSemaphore] = {}
_SOPAC_HTTP_SEMAPHORE = threading.BoundedSemaphore(2)


def _get_ftp_host_semaphore(host: str) -> threading.BoundedSemaphore:
    with _FTP_SEMAPHORE_LOCK:
        sem = _FTP_HOST_SEMAPHORES.get(host)
        if sem is None:
            sem = threading.BoundedSemaphore(2)
            _FTP_HOST_SEMAPHORES[host] = sem
        return sem


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> None:
        return None


def _http_host_guard(url: str) -> Any:
    """Limit concurrent sockets to rate-limited SOPAC (garner.ucsd.edu) to maximize keep-alive reuse."""
    host = (urlparse(url).hostname or "").lower()
    if host == "garner.ucsd.edu":
        return _SOPAC_HTTP_SEMAPHORE
    return _NullContext()


def _download_from_ftp_mirror(
    dir_url: str,
    direct_names: Sequence[str],
    patterns: Sequence[str],
    *,
    dir_cache: dict[str, str],
    dir_lock: threading.Lock,
    timeout: float = DEFAULT_FTP_TIMEOUT,
) -> tuple[str, str, bytes] | None:
    """Download a matching ephemeris file from an anonymous FTP mirror (e.g. ``ftp://igs.ign.fr/...``)."""
    parsed = urlparse(dir_url)
    host = parsed.hostname or ""
    remote_dir = parsed.path.rstrip("/") or "/"
    if not host:
        return None

    sem = _get_ftp_host_semaphore(host)
    with sem:
        ftp: ftplib.FTP | None = None
        try:
            ftp = ftplib.FTP(host, timeout=timeout)
            ftp.login()
            ftp.cwd(remote_dir)

            cache_key = f"ftp_list::{dir_url}"
            with dir_lock:
                cached_listing = dir_cache.get(cache_key)

            # 1. Try fast direct RETR on exact IGS20 candidate filenames first
            #    (skip names known absent when directory listing is already cached)
            cached_set = (
                {ln.strip() for ln in cached_listing.splitlines() if ln.strip()}
                if cached_listing
                else None
            )
            for fname in direct_names:
                if cached_set is not None and fname not in cached_set:
                    continue
                buf = io.BytesIO()
                try:
                    ftp.retrbinary(f"RETR {fname}", buf.write)
                    raw = buf.getvalue()
                    if len(raw) > 64:
                        return fname, f"{dir_url.rstrip('/')}/{fname}", raw
                except ftplib.error_perm:
                    continue
                except Exception:
                    break

            # 2. Fallback: thread-safe cached FTP directory listing + ranked regex match
            if cached_listing is None:
                try:
                    names_raw = ftp.nlst()
                    cached_listing = "\n".join(n.split("/")[-1] for n in names_raw if n)
                except Exception:
                    cached_listing = ""
                with dir_lock:
                    dir_cache[cache_key] = cached_listing

            if cached_listing:
                files_list = [ln.strip() for ln in cached_listing.splitlines() if ln.strip()]
                ranked_hits: list[tuple[tuple[int, int, int, str], str]] = []
                seen_f: set[str] = set()
                for pat in patterns:
                    rx = re.compile(pat, re.IGNORECASE)
                    for fn in files_list:
                        if fn not in seen_f and rx.search(fn):
                            seen_f.add(fn)
                            ranked_hits.append((_rank_ephemeris_filename(fn), fn))
                ranked_hits.sort(key=lambda item: item[0])
                for _, fn_m in ranked_hits[:2]:
                    buf = io.BytesIO()
                    try:
                        ftp.retrbinary(f"RETR {fn_m}", buf.write)
                        raw = buf.getvalue()
                        if len(raw) > 64:
                            return fn_m, f"{dir_url.rstrip('/')}/{fn_m}", raw
                    except Exception:
                        continue
        except Exception:
            return None
        finally:
            if ftp is not None:
                try:
                    ftp.quit()
                except Exception:
                    try:
                        ftp.close()
                    except Exception:
                        pass
    return None


def _download_single_ephemeris_item(
    target_date: date,
    product_type: str,
    analysis_center: str,
    *,
    nasa_token: str = "",
    decompress_gz: bool = True,
    timeout: tuple[float, float] | float = DEFAULT_HTTP_TIMEOUT,
    session: requests.Session | None = None,
    dir_cache: dict[str, str] | None = None,
    dir_lock: threading.Lock | None = None,
) -> dict[str, Any]:
    """Fetch a single ephemeris file across candidate mirrors (HTTPS direct/cached index + anonymous FTP)."""
    cal = date_to_gnss_calendar(target_date)
    avail = check_ephemeris_availability(target_date, product_type)
    src_cfg = build_ephemeris_sources(target_date, product_type, analysis_center, nasa_token=nasa_token)

    base_rec: dict[str, Any] = {
        "date": target_date.isoformat(),
        "gps_week": cal["gps_week"],
        "doy": cal["doy"],
        "product_type": product_type,
        "analysis_center": "IGS/BKG" if product_type in ("BRDC", "BRDC_V2", "BRDC_V2_GPS", "BRDC_V2_GLO") else analysis_center,
        "filename": "",
        "source_mirror": "",
        "source_url": "",
        "status": "failed",
        "size_kb": 0.0,
        "note": "",
        "payload_bytes": None,
        "availability": avail,
    }

    if avail["status"] == "unavailable":
        base_rec["status"] = "unavailable"
        base_rec["note"] = avail["message_sl"]
        return base_rec

    owns_session = session is None
    active_session = session if session is not None else _make_pooled_session()
    active_cache = dir_cache if dir_cache is not None else {}
    active_lock = dir_lock if dir_lock is not None else threading.Lock()

    def _req_headers(needs_nasa: bool) -> dict[str, str]:
        if needs_nasa and nasa_token:
            return {"Authorization": f"Bearer {nasa_token}"}
        return {}

    search_passes: list[tuple[Sequence[str], Sequence[str], bool]] = [
        (src_cfg["direct_names"], src_cfg["patterns"], False),
    ]
    fb_direct = src_cfg.get("fallback_direct_names") or []
    fb_pats = src_cfg.get("fallback_patterns") or []
    if fb_direct or fb_pats:
        search_passes.append((fb_direct, fb_pats, True))

    try:
        for pass_direct, pass_patterns, is_fallback_pass in search_passes:
            for mirror_name, dir_url, needs_nasa in src_cfg["dirs"]:
                if dir_url.lower().startswith("ftp://"):
                    ftp_hit = _download_from_ftp_mirror(
                        dir_url,
                        pass_direct,
                        pass_patterns,
                        dir_cache=active_cache,
                        dir_lock=active_lock,
                        timeout=DEFAULT_FTP_TIMEOUT,
                    )
                    if ftp_hit is not None:
                        fname_f, full_ftp_url, raw_f = ftp_hit
                        out_name, out_bytes = _maybe_decompress_gz(fname_f, raw_f, decompress_gz)
                        dl_note_f = (
                            "Preneseno (rezerva GFZ MGEX RAP — GFZ FIN ni na odprtih zrcalih)"
                            if is_fallback_pass
                            and str(product_type).strip().upper() == "FIN"
                            and str(analysis_center).strip().upper() == "GFZ"
                            else "Preneseno (FTP)"
                        )
                        base_rec.update(
                            {
                                "filename": out_name,
                                "source_mirror": mirror_name,
                                "source_url": full_ftp_url,
                                "status": "ok",
                                "size_kb": round(len(out_bytes) / 1024.0, 1),
                                "note": dl_note_f,
                                "payload_bytes": out_bytes,
                            }
                        )
                        return base_rec
                    continue

                hdrs = _req_headers(needs_nasa)
                mirror_unreachable = False
                # 1. Try fast direct candidate filenames first (exact IGS20 02D/01D templates)
                with _http_host_guard(dir_url):
                    for fname in pass_direct:
                        cand_url = urljoin(dir_url, fname)
                        try:
                            resp = active_session.get(cand_url, headers=hdrs, timeout=timeout, allow_redirects=True)
                            if resp.status_code == 200 and len(resp.content) > 64:
                                # Reject HTML error pages masquerading as 200
                                head_snip = resp.content[:120].lstrip().lower()
                                if head_snip.startswith(b"<!doctype") or head_snip.startswith(b"<html"):
                                    continue
                                out_name, out_bytes = _maybe_decompress_gz(fname, resp.content, decompress_gz)
                                dl_note = (
                                    "Preneseno (rezerva GFZ MGEX RAP — GFZ FIN ni na odprtih zrcalih)"
                                    if is_fallback_pass
                                    and str(product_type).strip().upper() == "FIN"
                                    and str(analysis_center).strip().upper() == "GFZ"
                                    else "Preneseno"
                                )
                                base_rec.update(
                                    {
                                        "filename": out_name,
                                        "source_mirror": mirror_name,
                                        "source_url": cand_url,
                                        "status": "ok",
                                        "size_kb": round(len(out_bytes) / 1024.0, 1),
                                        "note": dl_note,
                                        "payload_bytes": out_bytes,
                                    }
                                )
                                return base_rec
                        except (requests.exceptions.ConnectTimeout, requests.exceptions.ConnectionError):
                            mirror_unreachable = True
                            break
                        except Exception:
                            continue

                if mirror_unreachable:
                    continue

                # 2. Fallback: cached HTML directory listing for exact IGS20 / legacy filename
                try:
                    html_text = fetch_directory_listing_cached(
                        dir_url,
                        dir_cache=active_cache,
                        dir_lock=active_lock,
                        session=active_session,
                        headers=hdrs,
                        timeout=timeout,
                    )
                    if html_text:
                        matches = extract_matching_links_from_html(
                            html_text, pass_patterns, base_url=dir_url
                        )
                        for match_url in matches[:2]:
                            fname_m = match_url.rstrip("/").split("/")[-1]
                            r_file = active_session.get(match_url, headers=hdrs, timeout=timeout, allow_redirects=True)
                            if r_file.status_code == 200 and len(r_file.content) > 64:
                                head_snip = r_file.content[:120].lstrip().lower()
                                if head_snip.startswith(b"<!doctype") or head_snip.startswith(b"<html"):
                                    continue
                                out_name, out_bytes = _maybe_decompress_gz(fname_m, r_file.content, decompress_gz)
                                dl_note = (
                                    "Preneseno (rezerva GFZ MGEX RAP — GFZ FIN ni na odprtih zrcalih)"
                                    if is_fallback_pass
                                    and str(product_type).strip().upper() == "FIN"
                                    and str(analysis_center).strip().upper() == "GFZ"
                                    else "Preneseno (indeks)"
                                )
                                base_rec.update(
                                    {
                                        "filename": out_name,
                                        "source_mirror": mirror_name,
                                        "source_url": match_url,
                                        "status": "ok",
                                        "size_kb": round(len(out_bytes) / 1024.0, 1),
                                        "note": dl_note,
                                        "payload_bytes": out_bytes,
                                    }
                                )
                                return base_rec
                except Exception:
                    continue
    finally:
        if owns_session:
            active_session.close()

    p_up = str(product_type).strip().upper()
    ac_up = str(analysis_center).strip().upper()
    age_days = (datetime.now(timezone.utc).date() - target_date).days
    if p_up == "ULT" and age_days > 90:
        base_rec["status"] = "pruned"
        base_rec["note"] = "ℹ️ Arhiv ULT očiščen (starejši datum) — uporabite FIN ali RAP."
    elif p_up == "ULT" and float(avail.get("days_since_obs", 0.0)) > 14.0:
        base_rec["note"] = "ℹ️ Ultra-Rapid (ULT) za starejši datum ni več v arhivu zrcala — uporabite RAP ali FIN."
    elif p_up == "FIN" and ac_up == "IGS":
        if age_days <= 28:
            base_rec["status"] = "pending"
            base_rec["note"] = (
                f"🟡 IGS Combined Final za GPS teden {cal['gps_week_str']} še ni objavljen na odprtih zrcalih "
                "(zamik IGS združitve je lahko 18–28 dni) — uporabite CODE/ESOC FIN ali IGS RAP."
            )
        else:
            base_rec["status"] = "failed"
            base_rec["note"] = (
                f"ℹ️ IGS Combined Final (IGS0OPSFIN) za GPS teden {cal['gps_week_str']} ni na voljo na odprtih zrcalih "
                "(BKG/SOPAC/IGN) — uporabite CODE FIN, ESOC FIN ali IGS RAP."
            )
    elif avail["status"] == "pending":
        base_rec["status"] = "pending"
        base_rec["note"] = (
            f"Datoteka še ni najdena na strežnikih (predvidena objava: {avail['expected_release_date']})."
        )
    else:
        base_rec["note"] = "Datoteka ni bila najdena na nobenem odprtem IGS/SOPAC/IGN/CODE/ESOC strežniku."
    return base_rec


def _download_antex_igs20(
    timeout: tuple[float, float] | float = DEFAULT_HTTP_TIMEOUT,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Download satellite antenna phase-center calibration file ``igs20.atx``."""
    rec: dict[str, Any] = {
        "date": "IGS20",
        "gps_week": 0,
        "doy": 0,
        "product_type": "ANTEX",
        "analysis_center": "IGS",
        "filename": "igs20.atx",
        "source_mirror": "",
        "source_url": "",
        "status": "failed",
        "size_kb": 0.0,
        "note": "Prenos igs20.atx ni uspel.",
        "payload_bytes": None,
    }
    requester = session.get if session is not None else requests.get
    for url in _ANTEX_URLS:
        try:
            r = requester(url, headers=_HTTP_HEADERS, timeout=timeout, allow_redirects=True)
            if r.status_code == 200 and len(r.content) > 5000 and b"ANTEX" in r.content[:512]:
                rec.update(
                    {
                        "source_mirror": "IGS / ESA",
                        "source_url": url,
                        "status": "ok",
                        "size_kb": round(len(r.content) / 1024.0, 1),
                        "note": "Preneseno",
                        "payload_bytes": r.content,
                    }
                )
                return rec
        except Exception:
            continue
    return rec


def _download_gpt3_grid(
    timeout: tuple[float, float] | float = (5.0, 30.0),
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Download TU Wien empirical troposphere grid ``gpt3_1.grd`` (fallback ``gpt3_5.grd``)."""
    rec: dict[str, Any] = {
        "date": "STATIC",
        "gps_week": 0,
        "doy": 0,
        "product_type": "GPT3",
        "analysis_center": "TU Wien",
        "filename": "gpt3_1.grd",
        "source_mirror": "TU Wien VMF",
        "source_url": _GPT3_URLS[0][1],
        "status": "failed",
        "size_kb": 0.0,
        "note": f"Prenos GPT3 ni uspel — ročni prenos: {_GPT3_URLS[0][1]}",
        "payload_bytes": None,
    }
    requester = session.get if session is not None else requests.get
    for fname, url in _GPT3_URLS:
        try:
            r = requester(url, headers=_HTTP_HEADERS, timeout=timeout, allow_redirects=True)
            if r.status_code == 200 and len(r.content) > 100_000:
                head_snip = r.content[:120].lstrip().lower()
                if head_snip.startswith(b"<!doctype") or head_snip.startswith(b"<html"):
                    continue
                rec.update(
                    {
                        "filename": fname,
                        "source_url": url,
                        "status": "ok",
                        "size_kb": round(len(r.content) / 1024.0, 1),
                        "note": "Preneseno (1°×1° mreža)" if "gpt3_1" in fname else "Preneseno (5°×5° mreža)",
                        "payload_bytes": r.content,
                    }
                )
                return rec
        except Exception:
            continue
    return rec


def _download_ngs_antcal(
    timeout: tuple[float, float] | float = (5.0, 20.0),
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Download NOAA/NGS official receiver antenna calibration file ``ngs20.atx``."""
    rec: dict[str, Any] = {
        "date": "IGS20",
        "gps_week": 0,
        "doy": 0,
        "product_type": "NGS_ANTCAL",
        "analysis_center": "NOAA/NGS",
        "filename": "ngs20.atx",
        "source_mirror": "NOAA NGS ANTCAL",
        "source_url": _NGS_ANTCAL_PORTAL_URL,
        "status": "failed",
        "size_kb": 0.0,
        "note": f"Prenos ngs20.atx ni uspel — iskalnik anten: {_NGS_ANTCAL_PORTAL_URL}",
        "payload_bytes": None,
    }
    requester = session.get if session is not None else requests.get
    try:
        r = requester(_NGS_ANTCAL_ATX_URL, headers=_HTTP_HEADERS, timeout=timeout, allow_redirects=True)
        if r.status_code == 200 and len(r.content) > 5000 and b"ANTEX" in r.content[:512]:
            rec.update(
                {
                    "source_url": _NGS_ANTCAL_ATX_URL,
                    "status": "ok",
                    "size_kb": round(len(r.content) / 1024.0, 1),
                    "note": f"Preneseno (iskalnik: {_NGS_ANTCAL_PORTAL_URL})",
                    "payload_bytes": r.content,
                }
            )
    except Exception:
        pass
    return rec


def _download_slo_quasigeoid(
    formats: Sequence[str] = ("GRD/GRI", "XYZ", "GEM"),
    timeout: tuple[float, float] | float = (5.0, 20.0),
    session: requests.Session | None = None,
) -> list[dict[str, Any]]:
    """Discover and download Slovenian national quasigeoid ``SLO_VRP2016/Koper`` archives (GEM, GRD/GRI, XYZ)."""
    sel_fmts = {str(f).strip().upper() for f in formats} or {"GRD/GRI", "XYZ", "GEM"}
    requester = session.get if session is not None else requests.get
    browser_hdrs = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    out_recs: list[dict[str, Any]] = []

    # 1. GEM format for Leica Infinity (Geoservis.si)
    if "GEM" in sel_fmts:
        gem_url = _GEOSERVIS_FALLBACK_GEM_ZIP
        try:
            r_page = requester(_GEOSERVIS_QUASIGEOID_PAGE, headers=browser_hdrs, timeout=timeout, allow_redirects=True)
            if r_page.status_code == 200 and r_page.text:
                for href in _HREF_RE.findall(r_page.text):
                    low = href.lower()
                    if ("vrp2016" in low or "svrp2016" in low) and low.endswith((".zip", ".gem")):
                        gem_url = urljoin(_GEOSERVIS_QUASIGEOID_PAGE, href)
                        break
        except Exception:
            pass

        gem_rec: dict[str, Any] = {
            "date": "SVS2010",
            "gps_week": 0,
            "doy": 0,
            "product_type": "SLO_VRP2016",
            "analysis_center": "GURS/Geoservis",
            "filename": gem_url.rstrip("/").split("/")[-1] or "D96-TM_SVRP2016-KP.zip",
            "source_mirror": "Geoservis.si (GEM)",
            "source_url": gem_url,
            "status": "failed",
            "size_kb": 0.0,
            "note": f"Ročni prenos GEM (Leica Infinity): {_GEOSERVIS_QUASIGEOID_PAGE}",
            "payload_bytes": None,
        }
        try:
            r_zip = requester(gem_url, headers=browser_hdrs, timeout=timeout, allow_redirects=True)
            if r_zip.status_code == 200 and len(r_zip.content) > 1000:
                head_snip = r_zip.content[:120].lstrip().lower()
                if not (head_snip.startswith(b"<!doctype") or head_snip.startswith(b"<html")):
                    gem_rec.update(
                        {
                            "status": "ok",
                            "size_kb": round(len(r_zip.content) / 1024.0, 1),
                            "note": "Preneseno (SLO_VRP2016/Koper GEM za Leica Infinity)",
                            "payload_bytes": r_zip.content,
                        }
                    )
        except Exception:
            pass
        out_recs.append(gem_rec)

    # 2. Official GRD/GRI & XYZ formats from GURS e-Prostor
    want_gurs = ("GRD/GRI" in sel_fmts) or ("XYZ" in sel_fmts)
    if want_gurs:
        gurs_found = False
        try:
            r_ep = requester(_EPROSTOR_QUASIGEOID_PAGE, headers=browser_hdrs, timeout=timeout, allow_redirects=True)
            if r_ep.status_code == 200 and r_ep.text:
                cand_links: list[str] = []
                for href in _HREF_RE.findall(r_ep.text):
                    low = href.lower()
                    if any(k in low for k in ("vrp2016", "koper", "kvazigeoid", "geoid")) and low.endswith(
                        (".zip", ".grd", ".gri", ".xyz", ".txt")
                    ):
                        full_u = urljoin(_EPROSTOR_QUASIGEOID_PAGE, href)
                        if full_u not in cand_links:
                            cand_links.append(full_u)
                for c_url in cand_links[:4]:
                    try:
                        r_f = requester(c_url, headers=browser_hdrs, timeout=timeout, allow_redirects=True)
                        if r_f.status_code == 200 and len(r_f.content) > 512:
                            head_snip = r_f.content[:120].lstrip().lower()
                            if head_snip.startswith(b"<!doctype") or head_snip.startswith(b"<html"):
                                continue
                            gurs_found = True
                            out_recs.append(
                                {
                                    "date": "SVS2010",
                                    "gps_week": 0,
                                    "doy": 0,
                                    "product_type": "SLO_VRP2016",
                                    "analysis_center": "GURS e-Prostor",
                                    "filename": c_url.rstrip("/").split("/")[-1],
                                    "source_mirror": "e-Prostor (GURS)",
                                    "source_url": c_url,
                                    "status": "ok",
                                    "size_kb": round(len(r_f.content) / 1024.0, 1),
                                    "note": "Preneseno (SLO_VRP2016/Koper GRD/GRI/XYZ)",
                                    "payload_bytes": r_f.content,
                                }
                            )
                    except Exception:
                        continue
        except Exception:
            pass

        # 2b. Fallback to official GURS SLO-VRP2016-Koper GeoTIFF on OSGeo PROJ CDN (CC-BY-4.0)
        #     and export exact Surfer ASCII .grd + .xyz directly into kvazigeoid_SLO_VRP2016/
        if not gurs_found:
            proj_tif_url = "https://cdn.proj.org/si_gurs_SLO-VRP2016-Koper.tif"
            try:
                r_tif = requester(proj_tif_url, headers=_HTTP_HEADERS, timeout=timeout, allow_redirects=True)
                if r_tif.status_code == 200 and len(r_tif.content) > 10_000:
                    tif_bytes = r_tif.content
                    gurs_found = True
                    out_recs.append(
                        {
                            "date": "SVS2010",
                            "gps_week": 0,
                            "doy": 0,
                            "product_type": "SLO_VRP2016",
                            "analysis_center": "GURS / PROJ CDN",
                            "filename": "si_gurs_SLO-VRP2016-Koper.tif",
                            "source_mirror": "OSGeo PROJ CDN (GURS)",
                            "source_url": proj_tif_url,
                            "status": "ok",
                            "size_kb": round(len(tif_bytes) / 1024.0, 1),
                            "note": "Preneseno (uradni GURS GeoTIFF za QGIS / PROJ)",
                            "payload_bytes": tif_bytes,
                        }
                    )
                    # Convert exact 241x321 GURS grid into Surfer ASCII .grd and/or .xyz
                    try:
                        import numpy as np
                        import rasterio

                        with rasterio.MemoryFile(tif_bytes) as mem:
                            with mem.open() as ds:
                                arr = ds.read(1).astype(np.float64)
                                nrows, ncols = arr.shape
                                tr = ds.transform
                                # Grid node centers (AREA_OR_POINT=Point)
                                lons = np.array([tr.c + (j + 0.5) * tr.a for j in range(ncols)], dtype=np.float64)
                                lats = np.array([tr.f + (i + 0.5) * tr.e for i in range(nrows)], dtype=np.float64)

                        # Ensure south-to-north row ordering for Surfer ASCII DSAA (.grd)
                        if lats[0] > lats[-1]:
                            lats_sn = lats[::-1]
                            arr_sn = arr[::-1, :]
                        else:
                            lats_sn = lats
                            arr_sn = arr

                        if "GRD/GRI" in sel_fmts:
                            zmin = float(np.nanmin(arr_sn))
                            zmax = float(np.nanmax(arr_sn))
                            grd_lines = [
                                "DSAA",
                                f"{ncols} {nrows}",
                                f"{lons[0]:.6f} {lons[-1]:.6f}",
                                f"{lats_sn[0]:.6f} {lats_sn[-1]:.6f}",
                                f"{zmin:.4f} {zmax:.4f}",
                            ]
                            for r_idx in range(nrows):
                                grd_lines.append(" ".join(f"{val:.4f}" for val in arr_sn[r_idx]))
                            grd_bytes = ("\n".join(grd_lines) + "\n").encode("ascii")
                            out_recs.append(
                                {
                                    "date": "SVS2010",
                                    "gps_week": 0,
                                    "doy": 0,
                                    "product_type": "SLO_VRP2016",
                                    "analysis_center": "GURS / PROJ CDN",
                                    "filename": "SLOVRP2016-Koper.grd",
                                    "source_mirror": "OSGeo PROJ CDN (GURS)",
                                    "source_url": proj_tif_url,
                                    "status": "ok",
                                    "size_kb": round(len(grd_bytes) / 1024.0, 1),
                                    "note": "Preneseno (Surfer ASCII DSAA mreža 321×241 iz uradnega GURS modela)",
                                    "payload_bytes": grd_bytes,
                                }
                            )

                        if "XYZ" in sel_fmts:
                            xyz_lines = ["# lon_deg lat_deg N_SVS2010_m (GURS SLO_VRP2016/Koper)"]
                            for r_idx in range(nrows):
                                lat_v = lats_sn[r_idx]
                                row_vals = arr_sn[r_idx]
                                for c_idx in range(ncols):
                                    xyz_lines.append(f"{lons[c_idx]:.6f} {lat_v:.6f} {row_vals[c_idx]:.4f}")
                            xyz_bytes = ("\n".join(xyz_lines) + "\n").encode("ascii")
                            out_recs.append(
                                {
                                    "date": "SVS2010",
                                    "gps_week": 0,
                                    "doy": 0,
                                    "product_type": "SLO_VRP2016",
                                    "analysis_center": "GURS / PROJ CDN",
                                    "filename": "SLOVRP2016-Koper.xyz",
                                    "source_mirror": "OSGeo PROJ CDN (GURS)",
                                    "source_url": proj_tif_url,
                                    "status": "ok",
                                    "size_kb": round(len(xyz_bytes) / 1024.0, 1),
                                    "note": "Preneseno (XYZ točke 77.361 celic iz uradnega GURS modela)",
                                    "payload_bytes": xyz_bytes,
                                }
                            )
                    except Exception:
                        pass
            except Exception:
                pass

        if not gurs_found:
            out_recs.append(
                {
                    "date": "SVS2010",
                    "gps_week": 0,
                    "doy": 0,
                    "product_type": "SLO_VRP2016",
                    "analysis_center": "GURS e-Prostor",
                    "filename": "SLO_VRP2016_Koper (GRD/GRI, XYZ)",
                    "source_mirror": "e-Prostor (GURS)",
                    "source_url": _EPROSTOR_QUASIGEOID_PAGE,
                    "status": "manual_link",
                    "size_kb": 0.0,
                    "note": (
                        f"ℹ️ Portal e-Prostor zahteva neposreden prenos v brskalniku za GRD/GRI in XYZ: "
                        f"{_EPROSTOR_QUASIGEOID_PAGE}"
                    ),
                    "payload_bytes": None,
                }
            )

    return out_recs


def download_geodetic_reference_products(
    *,
    include_antex: bool = False,
    include_quasigeoid_slo: bool = False,
    quasigeoid_formats: Sequence[str] = ("GRD/GRI", "XYZ", "GEM"),
    include_gpt3: bool = False,
    include_ngs_antcal: bool = False,
    session: requests.Session | None = None,
) -> list[dict[str, Any]]:
    """Download selected date-independent geodetic reference models (ANTEX, SLO_VRP2016, GPT3, NGS ANTCAL)."""
    owns_session = session is None
    active_session = session if session is not None else _make_pooled_session()
    recs: list[dict[str, Any]] = []
    try:
        if include_antex:
            recs.append(_download_antex_igs20(timeout=DEFAULT_HTTP_TIMEOUT, session=active_session))
        if include_quasigeoid_slo:
            recs.extend(_download_slo_quasigeoid(formats=quasigeoid_formats, session=active_session))
        if include_gpt3:
            recs.append(_download_gpt3_grid(session=active_session))
        if include_ngs_antcal:
            recs.append(_download_ngs_antcal(session=active_session))
    finally:
        if owns_session:
            active_session.close()
    return recs


_IERS_EOM_ROTATION_URL = "https://hpiers.obspm.fr/eop-pc/products/matrice/rotation.php"
_IERS_EOM_PORTAL_URL = "https://hpiers.obspm.fr/eop-pc/index.php?index=rotation&lang=en"


def fetch_iers_eom_itrf_to_icrf(
    start_date: date,
    end_date: date,
    *,
    step_seconds: int = 900,
    include_ocean_tides: bool = False,
    timeout: tuple[float, float] | float = (6.0, 20.0),
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Fetch IERS Earth Orientation Matrix & Quaternion (ITRF -> ICRF) table from Paris Observatory (hpiers.obspm.fr)."""
    if isinstance(start_date, datetime):
        start_date = start_date.date()
    if isinstance(end_date, datetime):
        end_date = end_date.date()
    if end_date < start_date:
        start_date, end_date = end_date, start_date

    step_s = max(60, min(86400, int(step_seconds)))
    cal_s = date_to_gnss_calendar(start_date)
    fname = f"IERS_EOM_ITRF_to_ICRF_{start_date.isoformat()}_{end_date.isoformat()}_{step_s}s.txt"

    rec: dict[str, Any] = {
        "date": start_date.isoformat(),
        "gps_week": cal_s["gps_week"],
        "doy": cal_s["doy"],
        "product_type": "EOM",
        "analysis_center": "IERS (OP)",
        "filename": fname,
        "source_mirror": "IERS Paris Obs.",
        "source_url": _IERS_EOM_PORTAL_URL,
        "status": "manual_link",
        "size_kb": 0.0,
        "note": f"ℹ️ IERS strežnik trenutno nedosegljiv — ročni prenos: {_IERS_EOM_PORTAL_URL}",
        "payload_bytes": None,
    }

    params: dict[str, Any] = {
        "step": step_s,
        "an1": start_date.year,
        "mois1": start_date.month,
        "jour1": start_date.day,
        "h1": 0,
        "m1": 0,
        "s1": 0,
        "an2": end_date.year,
        "mois2": end_date.month,
        "jour2": end_date.day,
        "h2": 23,
        "m2": 59,
        "s2": 59,
        "nut": 1,
        "ut1": 1,
        "pm": 1,
        "option": 1,
        "optq": 0,  # from ITRF to ICRF
        "SUBMIT": "Submit request",
    }
    if include_ocean_tides:
        params["tides"] = 1

    browser_hdrs = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0 Safari/537.36",
        "Accept": "text/html,text/plain,*/*;q=0.8",
    }
    requester = session.get if session is not None else requests.get
    try:
        r = requester(_IERS_EOM_ROTATION_URL, params=params, headers=browser_hdrs, timeout=timeout, allow_redirects=True)
        if r.status_code == 200 and r.text:
            raw_txt = r.text
            # Extract content inside <pre>...</pre> if HTML-wrapped
            m_pre = re.search(r"<pre[^>]*>(.*?)</pre>", raw_txt, re.IGNORECASE | re.DOTALL)
            body = m_pre.group(1) if m_pre else re.sub(r"<[^>]+>", "", raw_txt)
            lines = [ln.rstrip() for ln in body.splitlines() if ln.strip()]
            # Verify numeric MJD + matrix/quaternion rows (at least 19 whitespace-separated numeric tokens)
            data_rows = [
                ln for ln in lines
                if re.match(r"^\s*\d{5}\.\d+\s+\d{4}\s+\d{1,2}\s+\d{1,2}\s+", ln)
                and len(ln.split()) >= 19
            ]
            if data_rows:
                header_lines = [
                    "# IERS Earth Orientation Matrix & Quaternion (ITRF -> ICRF, ECEF -> ECI)",
                    f"# Source: IERS Earth Orientation Center, Observatoire de Paris ({_IERS_EOM_PORTAL_URL})",
                    f"# Period: {start_date.isoformat()} 00:00:00 UTC .. {end_date.isoformat()} 23:59:59 UTC | Step: {step_s} s | Rows: {len(data_rows)}",
                    f"# EOP C04 options: celestial_pole_offsets=ON, UT1-UTC=ON, polar_motion=ON, ocean_tides={'ON' if include_ocean_tides else 'OFF'}",
                    "# Columns: MJD  YYYY MM DD HH MM SS  a11 a12 a13  a21 a22 a23  a31 a32 a33  q1 q2 q3 q4",
                ]
                clean_text = "\n".join(header_lines + data_rows) + "\n"
                payload = clean_text.encode("utf-8")
                rec.update(
                    {
                        "source_url": str(r.url),
                        "status": "ok",
                        "size_kb": round(len(payload) / 1024.0, 1),
                        "note": f"Preneseno (ITRF→ICRF, korak {step_s} s, {len(data_rows)} epoh)",
                        "payload_bytes": payload,
                    }
                )
    except Exception:
        pass
    return rec


_ZIP_SUBFOLDER_MAP: dict[str, str] = {
    "ULT": "efemeride_SP3",
    "RAP": "efemeride_SP3",
    "FIN": "efemeride_SP3",
    "BRDC": "broadcast_RINEX",
    "BRDC_V2": "broadcast_RINEX",
    "BRDC_V2_GPS": "broadcast_RINEX",
    "BRDC_V2_GLO": "broadcast_RINEX",
    "CLK": "ure_CLK",
    "ERP": "orientacija_ERP",
    "EOM": "orientacija_EOM_ITRF_ICRF",
    "BIA": "pristranskosti_BIA",
    "IONEX": "ionosfera_IONEX",
    "ANTEX": "antene_ANTEX",
    "NGS_ANTCAL": "antene_ANTEX",
    "GPT3": "troposfera_GPT3",
    "SLO_VRP2016": "kvazigeoid_SLO_VRP2016",
}


def build_ephemerides_zip(
    records: Sequence[dict[str, Any]],
    *,
    start_date: date,
    end_date: date,
    lang: str = "sl",
) -> tuple[bytes, str]:
    """Bundle downloaded GNSS/geodetic products and ``MANIFEST_GNSS_PRODUKTI.txt`` into an organized ZIP archive."""
    buf = io.BytesIO()
    manifest_lines: list[str] = [
        "====================================================================",
        "GEODETSKI PAKET GNSS PRODUKTOV IN KVAZIGEOIDA (DALJINSKO ZAZNAVANJE)"
        if lang == "sl"
        else "GEODETIC GNSS PRODUCTS & QUASIGEOID PACKAGE",
        "====================================================================",
        f"Period: {start_date.isoformat()} .. {end_date.isoformat()}",
        f"Generated (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "Date       | WWWW | DOY | Prod        | Center         | Status      | Filename | Source",
        "-----------+------+-----+-------------+----------------+-------------+----------+-------",
    ]
    written_names: set[str] = set()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for r in records:
            st_str = str(r.get("status") or "")
            fname = str(r.get("filename") or "")
            p_type = str(r.get("product_type") or "OTHER").upper()
            payload = r.get("payload_bytes")
            manifest_lines.append(
                f"{str(r.get('date', '')):10s} | {int(r.get('gps_week', 0)):4d} | {int(r.get('doy', 0)):3d} | "
                f"{p_type:11s} | {str(r.get('analysis_center', '')):14s} | "
                f"{st_str:11s} | {fname or '—'} | {r.get('source_url') or r.get('note') or ''}"
            )
            if st_str == "ok" and isinstance(payload, (bytes, bytearray)) and fname:
                arc_dir = _ZIP_SUBFOLDER_MAP.get(p_type, p_type)
                arc_path = f"{arc_dir}/{fname}"
                if arc_path in written_names:
                    ac_slug = re.sub(r"[^A-Za-z0-9_-]", "_", str(r.get("analysis_center", "AC")))
                    arc_path = f"{arc_dir}/{ac_slug}_{fname}"
                written_names.add(arc_path)
                zf.writestr(arc_path, bytes(payload))

        zf.writestr("MANIFEST_GNSS_PRODUKTI.txt", ("\n".join(manifest_lines) + "\n").encode("utf-8"))

    zip_fname = (
        f"GNSS_Produkti_{start_date.isoformat()}_do_{end_date.isoformat()}.zip"
        if start_date != end_date
        else f"GNSS_Produkti_{start_date.isoformat()}.zip"
    )
    return buf.getvalue(), zip_fname


def download_gnss_ephemerides_batch(
    *,
    start_date: date,
    end_date: date,
    product_types: Sequence[str] = ("BRDC", "FIN"),
    analysis_centers: Sequence[str] = ("CODE", "IGS"),
    include_antex: bool = False,
    include_quasigeoid_slo: bool = False,
    quasigeoid_formats: Sequence[str] = ("GRD/GRI", "XYZ", "GEM"),
    include_gpt3: bool = False,
    include_ngs_antcal: bool = False,
    include_eom: bool = False,
    eom_step_seconds: int = 300,
    eom_include_ocean_tides: bool = False,
    decompress_gz: bool = True,
    nasa_token: str = "",
    lang: str = "sl",
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Download multi-day GNSS products and static geodetic models in parallel into an organized ZIP archive."""
    if end_date < start_date:
        start_date, end_date = end_date, start_date
    n_days = min(MAX_BATCH_DAYS, (end_date - start_date).days + 1)
    dates = [start_date + timedelta(days=i) for i in range(n_days)]
    eff_end_date = dates[-1]

    has_static = bool(include_antex or include_quasigeoid_slo or include_gpt3 or include_ngs_antcal)
    sel_prods = [p.upper() for p in product_types if p.upper() in EPHEMERIS_PRODUCTS]
    want_eom = bool(include_eom or ("EOM" in sel_prods))
    sel_daily_non_eom = [p for p in sel_prods if p != "EOM"]
    if not sel_daily_non_eom and not has_static and not want_eom:
        sel_daily_non_eom = ["BRDC"]
    sel_acs = [a.upper() for a in analysis_centers if a.upper() in ANALYSIS_CENTERS] or ["CODE"]

    tasks: list[tuple[date, str, str]] = []
    for d in dates:
        for p in sel_daily_non_eom:
            if p == "BRDC":
                tasks.append((d, "BRDC", "IGS"))
            elif p == "BRDC_V2":
                tasks.append((d, "BRDC_V2_GPS", "IGS"))
                tasks.append((d, "BRDC_V2_GLO", "IGS"))
            else:
                for ac in sel_acs:
                    tasks.append((d, p, ac))

    n_static_jobs = sum(
        [
            1 if include_antex else 0,
            1 if include_quasigeoid_slo else 0,
            1 if include_gpt3 else 0,
            1 if include_ngs_antcal else 0,
            1 if want_eom else 0,
        ]
    )
    total_jobs = max(1, len(tasks) + n_static_jobs)
    records: list[dict[str, Any]] = []
    done_cnt = 0

    def _prog(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(min(0.98, done_cnt / max(1, total_jobs)), msg)

    shared_session = _make_pooled_session()
    dir_cache: dict[str, str] = {}
    dir_lock = threading.Lock()

    try:
        if tasks:
            with ThreadPoolExecutor(max_workers=6) as pool:
                futs = {
                    pool.submit(
                        _download_single_ephemeris_item,
                        d,
                        p,
                        ac,
                        nasa_token=nasa_token,
                        decompress_gz=decompress_gz,
                        timeout=DEFAULT_HTTP_TIMEOUT,
                        session=shared_session,
                        dir_cache=dir_cache,
                        dir_lock=dir_lock,
                    ): (d, p, ac)
                    for (d, p, ac) in tasks
                }
                for fut in as_completed(futs):
                    done_cnt += 1
                    try:
                        rec = fut.result()
                    except Exception as exc:
                        d_f, p_f, ac_f = futs[fut]
                        cal_f = date_to_gnss_calendar(d_f)
                        rec = {
                            "date": d_f.isoformat(),
                            "gps_week": cal_f["gps_week"],
                            "doy": cal_f["doy"],
                            "product_type": p_f,
                            "analysis_center": ac_f,
                            "filename": "",
                            "source_mirror": "",
                            "source_url": "",
                            "status": "failed",
                            "size_kb": 0.0,
                            "note": str(exc),
                            "payload_bytes": None,
                        }
                    records.append(rec)
                    _prog(
                        f"Prenos {done_cnt}/{total_jobs}: {rec['date']} {rec['product_type']} ({rec['analysis_center']})"
                        if lang == "sl"
                        else f"Downloading {done_cnt}/{total_jobs}: {rec['date']} {rec['product_type']} ({rec['analysis_center']})"
                    )

        if want_eom:
            _prog(
                f"Prenašam IERS Earth Orientation Matrix ITRF→ICRF (korak {int(eom_step_seconds)} s)..."
                if lang == "sl"
                else f"Downloading IERS Earth Orientation Matrix ITRF→ICRF (step {int(eom_step_seconds)} s)..."
            )
            records.append(
                fetch_iers_eom_itrf_to_icrf(
                    start_date=start_date,
                    end_date=eff_end_date,
                    step_seconds=int(eom_step_seconds),
                    include_ocean_tides=bool(eom_include_ocean_tides),
                    session=shared_session,
                )
            )
            done_cnt += 1

        if has_static:
            _prog(
                "Prenašam referenčne geodetske modele (ANTEX / kvazigeoid / GPT3 / NGS)..."
                if lang == "sl"
                else "Downloading reference geodetic models (ANTEX / quasigeoid / GPT3 / NGS)..."
            )
            static_recs = download_geodetic_reference_products(
                include_antex=include_antex,
                include_quasigeoid_slo=include_quasigeoid_slo,
                quasigeoid_formats=quasigeoid_formats,
                include_gpt3=include_gpt3,
                include_ngs_antcal=include_ngs_antcal,
                session=shared_session,
            )
            records.extend(static_recs)
            done_cnt += n_static_jobs - (1 if want_eom else 0)
    finally:
        shared_session.close()

    records.sort(key=lambda r: (str(r.get("date", "")), str(r.get("product_type", "")), str(r.get("analysis_center", ""))))
    zip_bytes, zip_filename = build_ephemerides_zip(records, start_date=start_date, end_date=end_date, lang=lang)

    if progress_cb is not None:
        progress_cb(1.0, "Paket GNSS produktov pripravljen." if lang == "sl" else "GNSS products package ready.")

    n_ok = sum(1 for r in records if r["status"] == "ok")
    n_unavail = sum(1 for r in records if r["status"] == "unavailable")
    n_fail = sum(1 for r in records if r["status"] == "failed")
    n_manual = sum(1 for r in records if r["status"] == "manual_link")

    # Strip raw bytes from summary records returned for UI display (keep ZIP bytes cleanly)
    clean_summary_records = [{k: v for k, v in r.items() if k != "payload_bytes"} for r in records]
    return {
        "records": clean_summary_records,
        "zip_bytes": zip_bytes,
        "zip_filename": zip_filename,
        "n_ok": n_ok,
        "n_unavailable": n_unavail,
        "n_failed": n_fail,
        "n_manual": n_manual,
        "n_total": len(records),
    }
