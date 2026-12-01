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

import gzip
import io
import os
import re
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Sequence
from urllib.parse import urljoin

import requests
from requests.adapters import HTTPAdapter

DEFAULT_HTTP_TIMEOUT: tuple[float, float] = (4.0, 12.0)

# ---------------------------------------------------------------------------
# Constants & Product Specifications
# ---------------------------------------------------------------------------
GPS_EPOCH = date(1980, 1, 6)
MJD_EPOCH = date(1858, 11, 17)
MAX_BATCH_DAYS = 31

EPHEMERIS_PRODUCTS: tuple[str, ...] = ("BRDC", "ULT", "RAP", "FIN")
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
        "accuracy_sl": "Fazni centri anten (IGS20)",
        "accuracy_en": "Antenna phase centers (IGS20)",
        "needs_ac": False,
    },
}

_ANTEX_URLS: tuple[str, ...] = (
    "https://files.igs.org/pub/station/general/igs20.atx",
    "https://navigation-office.esa.int/products/gnss-products/igs20.atx",
    "http://ftp.aiub.unibe.ch/BSWUSER54/GEN/igs20.atx",
)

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
    spec = EPHEMERIS_PRODUCT_SPECS.get(p_code, EPHEMERIS_PRODUCT_SPECS["FIN"])

    now_utc = ref_now_utc or datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)

    # End of observation day (UTC): target_date 23:59:59 -> next day 00:00 UTC
    end_of_obs_utc = datetime(target_date.year, target_date.month, target_date.day, tzinfo=timezone.utc) + timedelta(days=1)
    days_since_obs = (now_utc - end_of_obs_utc).total_seconds() / 86400.0

    if p_code == "ANTEX":
        return {
            "product_type": "ANTEX",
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
            "message_sl": "Datoteka ANTEX (igs20.atx) je vedno na voljo.",
            "message_en": "ANTEX calibration file (igs20.atx) is always available.",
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

    # Precise SP3 orbits (ULT / RAP / FIN)
    tier = p_code if p_code in ("ULT", "RAP", "FIN") else "FIN"
    if ac == "CODE":
        # SOPAC archives COD0OPSFIN, COD0OPSRAP, and COD0OPSULT permanently over fast HTTPS;
        # Switch S3 holds permanent COD0OPSFIN; BKG IGS acts as secondary open mirror.
        dirs = [
            ("SOPAC IGS", f"https://garner.ucsd.edu/pub/products/{wwww}/", False),
            ("CODE Switch S3", f"https://zhw-b.s3.cloud.switch.ch/aiub/CODE/{yyyy}/", False),
            ("BKG IGS", f"https://igs.bkg.bund.de/root_ftp/IGS/products/{wwww}/", False),
        ]
        if nasa_token:
            dirs.append(("NASA CDDIS", f"https://cddis.nasa.gov/archive/gnss/products/{wwww}/", True))

        if tier == "ULT":
            direct_names = [
                f"COD0OPSULT_{ydoy}0000_02D_05M_ORB.SP3.gz",
                f"COD0OPSULT_{ydoy}1800_02D_05M_ORB.SP3.gz",
                f"COD0OPSULT_{ydoy}1200_02D_05M_ORB.SP3.gz",
                f"COD0OPSULT_{ydoy}0600_02D_05M_ORB.SP3.gz",
            ]
        elif tier == "RAP":
            direct_names = [
                f"COD0OPSRAP_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"COD0MGXRAP_{ydoy}0000_01D_05M_ORB.SP3.gz",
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
            rf"^COD{wwww}{dow}\.(EPH|SP3)(\.gz|\.Z)?$",
        ]
    elif ac == "ESOC":
        dirs = [
            ("ESOC ESA", f"https://navigation-office.esa.int/products/gnss-products/{wwww}/", False),
            ("SOPAC IGS", f"https://garner.ucsd.edu/pub/products/{wwww}/", False),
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
        # SOPAC permanently archives GFZ0OPSRAP, GFZ0MGXRAP, and GFZ0OPSULT over fast HTTPS.
        dirs = [
            ("SOPAC IGS", f"https://garner.ucsd.edu/pub/products/{wwww}/", False),
            ("BKG IGS", f"https://igs.bkg.bund.de/root_ftp/IGS/products/{wwww}/", False),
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
        elif tier == "RAP":
            direct_names = [
                f"GFZ0OPSRAP_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"GFZ0MGXRAP_{ydoy}0000_01D_05M_ORB.SP3.gz",
            ]
        else:
            # GFZ discontinued operational FIN in open IGS archives and publishes GFZ0MGXRAP
            # (Multi-GNSS Rapid, 5-min SP3) as its flagship orbit product.
            direct_names = [
                f"GFZ0OPSFIN_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"GFZ0MGXFIN_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"GBM0MGXFIN_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"GFZ0MGXRAP_{ydoy}0000_01D_05M_ORB.SP3.gz",
                f"gfz{wwww}{dow}.sp3.Z",
            ]
        patterns = [
            rf"^(GFZ|GBM)0(OPS|MGX){tier}_{ydoy}\d{{4}}_(01D|02D)_(05M|15M|30S)_ORB\.SP3(\.gz|\.Z)?$",
            rf"^GFZ0MGXRAP_{ydoy}\d{{4}}_01D_(05M|15M)_ORB\.SP3(\.gz|\.Z)?$" if tier == "FIN" else r"^$",
            rf"^gfz{wwww}{dow}\.sp3(\.gz|\.Z)?$",
        ]
        patterns = [p for p in patterns if p != r"^$"]
    else:
        # IGS Combined (and other 3-letter ACs) -> BKG IGS, SOPAC IGS, and optional NASA CDDIS
        ac3 = ac[:3]
        dirs = [
            ("BKG IGS", f"https://igs.bkg.bund.de/root_ftp/IGS/products/{wwww}/", False),
            ("SOPAC IGS", f"https://garner.ucsd.edu/pub/products/{wwww}/", False),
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

    return {"dirs": dirs, "direct_names": direct_names, "patterns": patterns, "calendar": cal}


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
    """Create a thread-safe pooled ``requests.Session`` for parallel ephemeris downloads."""
    sess = requests.Session()
    adapter = HTTPAdapter(pool_connections=8, pool_maxsize=12)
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
    """Fetch a single ephemeris file across candidate mirrors (direct URLs + cached HTML directory scraping)."""
    cal = date_to_gnss_calendar(target_date)
    avail = check_ephemeris_availability(target_date, product_type)
    src_cfg = build_ephemeris_sources(target_date, product_type, analysis_center, nasa_token=nasa_token)

    base_rec: dict[str, Any] = {
        "date": target_date.isoformat(),
        "gps_week": cal["gps_week"],
        "doy": cal["doy"],
        "product_type": product_type,
        "analysis_center": "IGS/BKG" if product_type == "BRDC" else analysis_center,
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

    try:
        for mirror_name, dir_url, needs_nasa in src_cfg["dirs"]:
            hdrs = _req_headers(needs_nasa)
            mirror_unreachable = False
            # 1. Try fast direct candidate filenames first (exact IGS20 02D/01D templates)
            for fname in src_cfg["direct_names"]:
                cand_url = urljoin(dir_url, fname)
                try:
                    resp = active_session.get(cand_url, headers=hdrs, timeout=timeout, allow_redirects=True)
                    if resp.status_code == 200 and len(resp.content) > 256:
                        # Reject HTML error pages masquerading as 200
                        head_snip = resp.content[:120].lstrip().lower()
                        if head_snip.startswith(b"<!doctype") or head_snip.startswith(b"<html"):
                            continue
                        out_name, out_bytes = _maybe_decompress_gz(fname, resp.content, decompress_gz)
                        dl_note = (
                            "Preneseno (GFZ MGEX Rapid)"
                            if str(product_type).strip().upper() == "FIN"
                            and str(analysis_center).strip().upper() == "GFZ"
                            and "MGXRAP" in out_name.upper()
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
                        html_text, src_cfg["patterns"], base_url=dir_url
                    )
                    for match_url in matches[:2]:
                        fname_m = match_url.rstrip("/").split("/")[-1]
                        r_file = active_session.get(match_url, headers=hdrs, timeout=timeout, allow_redirects=True)
                        if r_file.status_code == 200 and len(r_file.content) > 256:
                            head_snip = r_file.content[:120].lstrip().lower()
                            if head_snip.startswith(b"<!doctype") or head_snip.startswith(b"<html"):
                                continue
                            out_name, out_bytes = _maybe_decompress_gz(fname_m, r_file.content, decompress_gz)
                            dl_note = (
                                "Preneseno (GFZ MGEX Rapid)"
                                if str(product_type).strip().upper() == "FIN"
                                and str(analysis_center).strip().upper() == "GFZ"
                                and "MGXRAP" in out_name.upper()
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
    if p_up == "ULT" and float(avail.get("days_since_obs", 0.0)) > 14.0:
        base_rec["note"] = "ℹ️ Ultra-Rapid (ULT) za starejši datum ni več v arhivu zrcala — uporabite RAP ali FIN."
    elif p_up == "FIN" and ac_up == "IGS":
        base_rec["note"] = (
            "ℹ️ IGS Combined Final (IGS0OPSFIN) še ni objavljen na odprtih strežnikih (BKG/SOPAC) "
            "— uporabite CODE FIN, ESOC FIN ali IGS RAP."
        )
    elif avail["status"] == "pending":
        base_rec["note"] = (
            f"Datoteka še ni najdena na strežnikih (predvidena objava: {avail['expected_release_date']})."
        )
    else:
        base_rec["note"] = "Datoteka ni bila najdena na nobenem odprtem IGS/SOPAC/CODE/ESOC strežniku."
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


def build_ephemerides_zip(
    records: Sequence[dict[str, Any]],
    *,
    start_date: date,
    end_date: date,
    lang: str = "sl",
) -> tuple[bytes, str]:
    """Bundle downloaded ephemerides and a structured ``MANIFEST_EFEMERIDE.txt`` into a ZIP archive."""
    buf = io.BytesIO()
    manifest_lines: list[str] = [
        "====================================================================",
        "GEODETSKI PAKET GNSS EFEMERID (DALJINSKO ZAZNAVANJE)"
        if lang == "sl"
        else "GEODETIC GNSS EPHEMERIDES PACKAGE",
        "====================================================================",
        f"Period: {start_date.isoformat()} .. {end_date.isoformat()}",
        f"Generated (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "Date       | WWWW | DOY | Prod | Center  | Status      | Filename | Source",
        "-----------+------+-----+------+---------+-------------+----------+-------",
    ]
    written_names: set[str] = set()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for r in records:
            st_str = str(r.get("status") or "")
            fname = str(r.get("filename") or "")
            payload = r.get("payload_bytes")
            manifest_lines.append(
                f"{str(r.get('date', '')):10s} | {int(r.get('gps_week', 0)):4d} | {int(r.get('doy', 0)):3d} | "
                f"{str(r.get('product_type', '')):4s} | {str(r.get('analysis_center', '')):7s} | "
                f"{st_str:11s} | {fname or '—'} | {r.get('source_url') or r.get('note') or ''}"
            )
            if st_str == "ok" and isinstance(payload, (bytes, bytearray)) and fname:
                arc_dir = str(r.get("product_type") or "OTHER").upper()
                arc_path = f"{arc_dir}/{fname}"
                if arc_path in written_names:
                    arc_path = f"{arc_dir}/{r.get('analysis_center', 'AC')}_{fname}"
                written_names.add(arc_path)
                zf.writestr(arc_path, bytes(payload))

        zf.writestr("MANIFEST_EFEMERIDE.txt", ("\n".join(manifest_lines) + "\n").encode("utf-8"))

    zip_fname = (
        f"GNSS_Efemeride_{start_date.isoformat()}_do_{end_date.isoformat()}.zip"
        if start_date != end_date
        else f"GNSS_Efemeride_{start_date.isoformat()}.zip"
    )
    return buf.getvalue(), zip_fname


def download_gnss_ephemerides_batch(
    *,
    start_date: date,
    end_date: date,
    product_types: Sequence[str] = ("BRDC", "FIN"),
    analysis_centers: Sequence[str] = ("CODE", "IGS"),
    include_antex: bool = False,
    decompress_gz: bool = True,
    nasa_token: str = "",
    lang: str = "sl",
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Download multi-day GNSS ephemerides in parallel and bundle them into a ready-to-use ZIP archive."""
    if end_date < start_date:
        start_date, end_date = end_date, start_date
    n_days = min(MAX_BATCH_DAYS, (end_date - start_date).days + 1)
    dates = [start_date + timedelta(days=i) for i in range(n_days)]

    sel_prods = [p.upper() for p in product_types if p.upper() in EPHEMERIS_PRODUCTS] or ["BRDC"]
    sel_acs = [a.upper() for a in analysis_centers if a.upper() in ANALYSIS_CENTERS] or ["CODE"]

    tasks: list[tuple[date, str, str]] = []
    for d in dates:
        for p in sel_prods:
            if p == "BRDC":
                tasks.append((d, "BRDC", "IGS"))
            else:
                for ac in sel_acs:
                    tasks.append((d, p, ac))

    total_jobs = len(tasks) + (1 if include_antex else 0)
    records: list[dict[str, Any]] = []
    done_cnt = 0

    def _prog(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(min(0.98, done_cnt / max(1, total_jobs)), msg)

    shared_session = _make_pooled_session()
    dir_cache: dict[str, str] = {}
    dir_lock = threading.Lock()

    try:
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

        if include_antex:
            done_cnt += 1
            _prog("Prenašam ANTEX (igs20.atx)..." if lang == "sl" else "Downloading ANTEX (igs20.atx)...")
            records.append(_download_antex_igs20(timeout=DEFAULT_HTTP_TIMEOUT, session=shared_session))
    finally:
        shared_session.close()

    records.sort(key=lambda r: (str(r.get("date", "")), str(r.get("product_type", "")), str(r.get("analysis_center", ""))))
    zip_bytes, zip_filename = build_ephemerides_zip(records, start_date=start_date, end_date=end_date, lang=lang)

    if progress_cb is not None:
        progress_cb(1.0, "Paket efemerid pripravljen." if lang == "sl" else "Ephemeris package ready.")

    n_ok = sum(1 for r in records if r["status"] == "ok")
    n_unavail = sum(1 for r in records if r["status"] == "unavailable")
    n_fail = sum(1 for r in records if r["status"] == "failed")

    # Strip raw bytes from summary records returned for UI display (keep ZIP bytes cleanly)
    clean_summary_records = [{k: v for k, v in r.items() if k != "payload_bytes"} for r in records]
    return {
        "records": clean_summary_records,
        "zip_bytes": zip_bytes,
        "zip_filename": zip_filename,
        "n_ok": n_ok,
        "n_unavailable": n_unavail,
        "n_failed": n_fail,
        "n_total": len(records),
    }
