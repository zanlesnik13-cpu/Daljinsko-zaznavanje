"""Built-in AI Earth Observation Assistant (Gemini 2.5 Flash REST + Smart Local Fallback).

Converts natural-language Slovenian or English remote-sensing requests into a strict,
validated geodetic execution plan and runs the corresponding backend pipeline strictly
in projected metric coordinates (D96/TM ``EPSG:3794`` or UTM 33N ``EPSG:32633``):

- Primary parser: Google Gemini 2.5 Flash REST API (via ``requests``, zero heavy SDK).
- Built-in local fallback: deterministic Slovenian/English regex + keyword + declension
  parser that works 100% offline with zero API key required.
- Geodetic orchestrator: geocodes place -> builds metric AOI -> runs RGB scene, spectral
  index, multi-decade time series, or rapid natural disaster assessment -> produces exact
  metric statistics, GeoTIFF/CSV export bytes, technical report summary, and Cartography handoff.
"""

from __future__ import annotations

import calendar
import gc
import json
import logging
import math
import os
import re
import unicodedata
from datetime import date, datetime, timedelta
from typing import Any, Callable, Sequence

logger = logging.getLogger(__name__)

import numpy as np
import pandas as pd
import requests
import xarray as xr

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass

from analize import (
    SAR_METRICS,
    SPECTRAL_INDICES,
    SPECTRAL_INDICES_META,
    apply_cloud_mask,
    compute_index,
    compute_index_stats,
    compute_snow_glacier_stats,
    get_required_bands_for_sensor,
)
from casovne_vrste import (
    align_and_compute_delta,
    build_multidate_visual_frames,
    compile_timelapse_gif_fps,
    compute_change_summary,
    compute_cloud_free_composite,
    compute_dynamic_frame_delta,
    extract_time_series,
    render_multi_date_comparison,
)
from geodezija_crs import (
    CRS_D96TM,
    bbox_from_point_wgs84,
    export_to_geotiff_bytes,
    get_auto_utm_epsg,
    get_ram_limits,
    get_safe_processing_resolution,
    is_in_slovenia,
    is_low_ram_cloud,
    convert_from_wgs84_all,
    transform_coords,
)
from gnss_ephemerides import (
    ANALYSIS_CENTERS as EPHEM_ANALYSIS_CENTERS,
    EPHEMERIS_PRODUCT_SPECS,
    EPHEMERIS_PRODUCTS,
    MAX_BATCH_DAYS as EPHEM_MAX_BATCH_DAYS,
    check_ephemeris_availability,
    check_range_availability,
    date_to_gnss_calendar,
    download_gnss_ephemerides_batch,
    get_active_nasa_earthdata_token,
)
from gnss_plan import (
    CONSTELLATIONS as GNSS_CONSTELLATIONS,
    _build_worldcover_overlay_png,
    build_gnss_field_report_txt,
    fetch_esa_worldcover_grid,
    fetch_noaa_kp_index,
    recommend_gnss_survey_strategy,
    run_gnss_mission_plan,
)
from kartografija import DEFAULT_LAYOUT_CONFIG, LAYOUT_PRESETS, merge_layout_config
from map_overlay import raster_to_map_overlay_png
from nesrece import (
    DISASTER_FLOOD,
    DISASTER_FOREST,
    DISASTER_WILDFIRE,
    build_slippy_rgba_map,
    run_disaster_assessment,
)
from relief import (
    build_preset_transect_endpoints,
    compute_terrain_derivatives,
    extract_transect_profile,
    load_copernicus_dem,
)
from stac_loader import (
    DEFAULT_MIN_AOI_COVERAGE_PCT,
    HISTORICAL_MIN_DATE,
    INTERVAL_14D,
    INTERVAL_ALL,
    INTERVAL_MONTHLY,
    INTERVAL_SEASONAL,
    INTERVAL_YEARLY,
    MODIS_SENSORS,
    SEASON_GLACIER_ABLATION,
    SEASON_SUMMER,
    SENSOR_LANDSAT,
    SENSOR_MODIS_LST,
    SENSOR_MODIS_SR,
    SENSOR_S1,
    SENSOR_S2,
    assess_scene_analysis_reliability,
    get_default_reliable_t1_index,
    load_scene,
    search_scenes,
)

from gee_engine import (
    GEE_SUPPORTED_INDICES,
    gee_build_composite_and_tiles,
    gee_compute_spectral_index_map,
    gee_run_temporal_analysis,
    is_gee_iam_permission_error,
    is_gee_ready,
    is_transient_gee_timeout,
)

# ---------------------------------------------------------------------------
# Constants, Schema Allowed Values & Quick Example Prompts
# ---------------------------------------------------------------------------
DEFAULT_GEMINI_MODEL: str = "gemini-4-hydrogen"
FALLBACK_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
)
GEMINI_MODELS_LIST_URL: str = "https://generativelanguage.googleapis.com/v1beta/models"

GEMINI_MODEL_OPTIONS: tuple[dict[str, str], ...] = (
    {
        "id": "gemini-4-hydrogen",
        "label_sl": "4 Hydrogen (Privzeto)",
        "label_en": "4 Hydrogen (Default)",
    },
    {
        "id": "gemini-3.8-flash",
        "label_sl": "3.8 Flash",
        "label_en": "3.8 Flash",
    },
    {
        "id": "gemini-3.6-flash",
        "label_sl": "3.6 Flash",
        "label_en": "3.6 Flash",
    },
    {
        "id": "custom",
        "label_sl": "Po meri",
        "label_en": "Custom",
    },
)

# Per-API-key cached live model lists (keyed by sha256 prefix, ttl=3600s; never stores raw keys)
_LIVE_MODELS_CACHE: dict[str, tuple[float, list[str]]] = {}


def build_model_priority_chain(selected_model: str | None = None) -> list[str]:
    """Build ordered modern Gemini model fallback chain (never silently downgrades to 2.x)."""
    sel = resolve_gemini_model_id(selected_model)
    if sel == "gemini-4-hydrogen":
        return ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash"]
    if sel == "gemini-3.8-flash":
        return ["gemini-3.8-flash", "gemini-4-hydrogen", "gemini-3.6-flash"]
    if sel == "gemini-3.6-flash":
        return ["gemini-3.6-flash", "gemini-3.8-flash", "gemini-4-hydrogen"]
    chain = [sel]
    for fb in FALLBACK_GEMINI_MODELS:
        if fb not in chain:
            chain.append(fb)
    return chain


def resolve_gemini_model_id(choice: str | None, custom_id: str | None = None) -> str:
    """Resolve a preset selector value, live-discovered model ID, or custom model ID to a clean Gemini model name."""
    raw = str(choice or DEFAULT_GEMINI_MODEL).strip()
    if raw.lower() == "custom":
        raw = str(custom_id or "").strip()
    if raw.startswith("models/"):
        raw = raw[len("models/") :].strip()
    if not raw:
        return DEFAULT_GEMINI_MODEL
    return raw


def build_gemini_endpoint(model_id: str | None = None) -> str:
    """Build the Gemini REST API generateContent URL for any selected or custom model ID."""
    clean = resolve_gemini_model_id(model_id)
    return f"https://generativelanguage.googleapis.com/v1beta/models/{clean}:generateContent"


def list_available_gemini_models(api_key: str, timeout: int = 10) -> list[str]:
    """Query Google AI Studio REST API and return exact model IDs supporting ``generateContent``."""
    clean_key = str(api_key or "").strip()
    if not clean_key:
        raise ValueError("API key is empty.")

    resp = requests.get(
        GEMINI_MODELS_LIST_URL,
        params={"key": clean_key, "pageSize": 100},
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    raw_models = payload.get("models") or []

    out: list[str] = []
    seen: set[str] = set()
    for entry in raw_models:
        methods = entry.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            continue
        name = str(entry.get("name") or "").strip()
        if name.startswith("models/"):
            name = name[len("models/") :]
        if name and name not in seen:
            seen.add(name)
            out.append(name)
    return out


def resolve_available_model_id(api_key: str, preferred_id: str) -> str:
    """Match ``preferred_id`` against cached live Gemini model IDs (exact or prefix match, ttl=3600s).

    Wrapped safely in ``try/except`` so a failed ``list_models`` request never blocks execution.
    """
    clean_pref = resolve_gemini_model_id(preferred_id)
    clean_key = str(api_key or "").strip()
    if not clean_key:
        return clean_pref
    try:
        import hashlib
        import time

        key_hash = hashlib.sha256(clean_key.encode("utf-8")).hexdigest()[:16]
        now_ts = time.time()
        cached = _LIVE_MODELS_CACHE.get(key_hash)
        if cached and (now_ts - cached[0]) < 3600.0:
            live_models = cached[1]
        else:
            live_models = list_available_gemini_models(clean_key, timeout=6)
            _LIVE_MODELS_CACHE[key_hash] = (now_ts, live_models)
        if clean_pref in live_models:
            return clean_pref
        prefix_matches = [m for m in live_models if m.startswith(clean_pref + "-") or m.startswith(clean_pref)]
        if prefix_matches:
            # Prefer shortest exact-prefix match (e.g., gemini-4-hydrogen-preview)
            prefix_matches.sort(key=len)
            return prefix_matches[0]
    except Exception:
        pass
    return clean_pref


def verify_gemini_api_connection(
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
    timeout: int = 10,
) -> dict[str, Any]:
    """Verify whether ``api_key`` is valid and whether ``model`` is reachable on that key."""
    clean_model = resolve_gemini_model_id(model)
    live_models = list_available_gemini_models(api_key, timeout=timeout)
    resolved_live = resolve_available_model_id(api_key, clean_model)
    model_found = (clean_model in live_models) or (resolved_live in live_models)
    fallback = next((m for m in FALLBACK_GEMINI_MODELS if m in live_models), live_models[0] if live_models else DEFAULT_GEMINI_MODEL)
    return {
        "ok": True,
        "model": resolved_live if model_found else clean_model,
        "model_found": model_found,
        "total_models": len(live_models),
        "fallback": fallback,
    }


GEMINI_ENDPOINT: str = build_gemini_endpoint(DEFAULT_GEMINI_MODEL)

VALID_SENSORS: tuple[str, ...] = (
    SENSOR_S2,
    SENSOR_LANDSAT,
    SENSOR_S1,
    SENSOR_MODIS_SR,
    SENSOR_MODIS_LST,
)
VALID_TASKS: tuple[str, ...] = (
    "scene_rgb",
    "spectral_index",
    "cloud_free_composite",
    "time_series",
    "time_series_and_comparison",
    "change_comparison",
    "disaster_flood",
    "disaster_fire",
    "disaster_forest",
    "terrain_dem",
    "gnss_plan",
    "gnss_ephemeris_download",
)
VALID_INDICES: tuple[str, ...] = (
    "NDVI",
    "EVI",
    "SAVI",
    "NDMI",
    "NDRE",
    "NDWI",
    "MNDWI",
    "NDSI",
    "NDBI",
    "BSI",
    "NBR",
    "BAI",
    "LST",
    "VV",
)
VALID_RESOLUTIONS: tuple[int, ...] = (10, 20, 30, 60, 100, 250, 500, 1000, 2000)

FUSION_SINGLE: str = "single"
FUSION_TEMPORAL_LANDSAT_S2: str = "temporal_landsat_s2"
FUSION_SYNERGY_SAR_OPTICAL: str = "synergy_sar_optical"
FUSION_SYNERGY_OPTICAL_THERMAL: str = "synergy_optical_thermal"
FUSION_SYNERGY_OPTICAL_DEM: str = "synergy_optical_dem"
VALID_FUSION_MODES: tuple[str, ...] = (
    FUSION_SINGLE,
    FUSION_TEMPORAL_LANDSAT_S2,
    FUSION_SYNERGY_SAR_OPTICAL,
    FUSION_SYNERGY_OPTICAL_THERMAL,
    FUSION_SYNERGY_OPTICAL_DEM,
)
SENSOR_DEM: str = "cop-dem-glo-30"

# Continental / polar regions that automatically route to MODIS 500m-1km + Polar Stereographic / UTM
# tuple: (keywords, canonical_name, lat, lon, default_radius_m, default_res_m, default_index)
_CONTINENTAL_POLAR_REGIONS: tuple[tuple[tuple[str, ...], str, float, float, int, int, str], ...] = (
    (
        ("grenland", "greenland", "jakobshavn", "ilulissat", "sermeq"),
        "Greenland Ice Sheet",
        72.0,
        -41.0,
        750_000,
        1000,
        "NDSI",
    ),
    (
        ("antarktik", "antarctic", "thwaites", "pine island", "larsen"),
        "Antarctica (West Antarctic Ice Sheet)",
        -75.5,
        -90.0,
        900_000,
        1000,
        "NDSI",
    ),
    (
        ("ariquemes", "br-364", "br 364"),
        "Rondônia (Ariquemes / BR-364, Brazil)",
        -9.91,
        -63.04,
        50_000,
        150,
        "NDVI",
    ),
    (
        ("novo progresso",),
        "Novo Progresso (Pará, Brazil)",
        -7.14,
        -55.41,
        50_000,
        150,
        "NDVI",
    ),
    (
        ("sinop", "alta floresta"),
        "Sinop / Alta Floresta (Mato Grosso, Brazil)",
        -10.85,
        -55.75,
        50_000,
        150,
        "NDVI",
    ),
    (
        ("rondoni",),
        "Amazon Rainforest (Rondônia, Brazil)",
        -10.5,
        -62.5,
        250_000,
        300,
        "NDVI",
    ),
    (
        ("amazon", "amazonsk"),
        "Amazon Rainforest Basin",
        -6.5,
        -62.0,
        950_000,
        1000,
        "NDVI",
    ),
)


def _detect_continental_polar_region(
    query: str,
    place_name: str = "",
) -> tuple[str, float, float, int, int, str] | None:
    """Detect continental or polar AOI requests (Greenland, Antarctica, Amazon) for MODIS routing."""
    hay = _normalize_ascii(f"{query} {place_name}")
    for kws, cname, lat_v, lon_v, rad_m, res_m, idx_c in _CONTINENTAL_POLAR_REGIONS:
        if any(kw in hay for kw in kws):
            return cname, lat_v, lon_v, rad_m, res_m, idx_c
    return None


# Global landmarks & common typos -> (canonical_name, lat, lon)
# Prevents ambiguous place names (e.g. "Boca Chica" -> Dominican Republic instead of SpaceX Starbase Texas!)
_KNOWN_GLOBAL_LANDMARKS: tuple[tuple[tuple[str, ...], str, float, float], ...] = (
    (
        ("grenland", "greenland", "jakobshavn"),
        "Greenland Ice Sheet",
        72.0,
        -41.0,
    ),
    (
        ("antarktik", "antarctic", "thwaites"),
        "Antarctica (West Antarctic Ice Sheet)",
        -75.5,
        -90.0,
    ),
    (
        ("ariquemes", "br-364", "br 364"),
        "Rondônia (Ariquemes / BR-364, Brazil)",
        -9.91,
        -63.04,
    ),
    (
        ("novo progresso",),
        "Novo Progresso (Pará, Brazil)",
        -7.14,
        -55.41,
    ),
    (
        ("sinop", "alta floresta"),
        "Sinop / Alta Floresta (Mato Grosso, Brazil)",
        -10.85,
        -55.75,
    ),
    (
        ("rondoni",),
        "Amazon Rainforest (Rondônia, Brazil)",
        -10.5,
        -62.5,
    ),
    (
        ("amazon", "amazonsk"),
        "Amazon Rainforest Basin",
        -6.5,
        -62.0,
    ),
    (
        ("starbase", "boca chic", "spacex", "sapacex"),
        "SpaceX Starbase, Boca Chica, Texas, USA",
        25.9972,
        -97.1561,
    ),
    (
        ("pasterz",),
        "Pasterze Glacier, Austria",
        47.0860,
        12.7240,
    ),
    (
        ("giga berlin", "gigafactory berlin", "tesla berlin", "grunheide"),
        "Tesla Gigafactory Berlin-Brandenburg, Germany",
        52.3984,
        13.7945,
    ),
    (
        ("palm jumeirah",),
        "Palm Jumeirah, Dubai, UAE",
        25.1124,
        55.1390,
    ),
    (
        ("panama canal", "panamski prekop"),
        "Panama Canal, Panama",
        9.0800,
        -79.6800,
    ),
    (
        ("suez canal", "sueski prekop"),
        "Suez Canal, Egypt",
        30.5852,
        32.2654,
    ),
    (
        ("aral sea", "aralsko jezero"),
        "Aral Sea, Kazakhstan/Uzbekistan",
        45.0000,
        59.5000,
    ),
    (
        ("cape canaveral", "kennedy space"),
        "Kennedy Space Center, Florida, USA",
        28.5729,
        -80.6490,
    ),
)

_EXPANSION_COMPARISON_CUES: tuple[str, ...] = (
    "siril",
    "siri",
    "razsir",
    "zrasl",
    "rast ",
    "rasti",
    "gradnj",
    "gradil",
    "umik",
    "krci",
    "izsek",
    "sprememb",
    "skozi let",
    "skozi cas",
    "prej in potem",
    "prej/potem",
    "over the years",
    "over time",
    "through the years",
    "expansion",
    "expanded",
    "expand",
    "growth",
    "grew",
    "retreat",
    "shrink",
    "construction",
    "deforest",
    "before and after",
)


def resolve_ai_metric_crs(lat: float, lon: float) -> str:
    """Return exact local metric EPSG string: ``EPSG:3794`` in Slovenia, local auto-UTM globally."""
    if is_in_slovenia(float(lat), float(lon)):
        return CRS_D96TM
    epsg_int, _ = get_auto_utm_epsg(float(lat), float(lon))
    return f"EPSG:{int(epsg_int)}"


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return great-circle distance in kilometers between two WGS84 points."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(max(0.0, a))))

INTERVAL_LABEL_TO_KEY: dict[str, str] = {
    "Vsi posnetki": INTERVAL_ALL,
    "Vsakih 14 dni": INTERVAL_14D,
    "Mesečno": INTERVAL_MONTHLY,
    "Sezonsko (3 mes.)": INTERVAL_SEASONAL,
    "Letno": INTERVAL_YEARLY,
}
VALID_INTERVAL_LABELS: tuple[str, ...] = tuple(INTERVAL_LABEL_TO_KEY.keys())


def choose_adaptive_interval(
    start_date: date | datetime | str,
    end_date: date | datetime | str,
    user_requested_interval: str | None = None,
) -> str:
    """Choose an optimal temporal sampling interval based on date span unless explicitly requested.

    Rules:
    - If ``user_requested_interval`` is a valid interval label, return it directly.
    - ``span_days > 730`` (> 2 years, e.g. 2018–2026) -> ``"Letno"`` (1 clear scene/year, same season)
    - ``365 < span_days <= 730`` (1–2 years) -> ``"Sezonsko (3 mes.)"``
    - ``60 < span_days <= 365`` (2–12 months) -> ``"Mesečno"``
    - ``span_days <= 60`` (<= 2 months) -> ``"Vsakih 14 dni"``
    """
    if user_requested_interval:
        clean_req = str(user_requested_interval).strip()
        if clean_req in INTERVAL_LABEL_TO_KEY:
            return clean_req

    def _to_d(v: date | datetime | str) -> date:
        if isinstance(v, datetime):
            return v.date()
        if isinstance(v, date):
            return v
        return date.fromisoformat(str(v).strip()[:10])

    s_d = _to_d(start_date)
    e_d = _to_d(end_date)
    span_days = abs((e_d - s_d).days)
    if span_days > 730:
        return "Letno"
    if span_days > 365:
        return "Sezonsko (3 mes.)"
    if span_days > 60:
        return "Mesečno"
    return "Vsakih 14 dni"


def get_relevant_indices(primary_index: str, action: str = "time_series") -> list[str]:
    """Return ordered visual layers ``[RGB/SAR, primary, complementary...]`` for any EO topic.

    - Glacier / Snow (``NDSI``) -> ``["RGB", "NDSI", "NDWI"]``
    - Urban / Industrial (``NDBI``) -> ``["RGB", "NDBI", "NDVI"]``
    - Vegetation / Forest (``NDVI``) -> ``["RGB", "NDVI", "NDWI"]``
    - Water / Lakes (``NDWI`` / ``MNDWI``) -> ``["RGB", primary, "NDVI"]``
    - Wildfire (``NBR`` / ``dNBR`` / ``disaster_fire``) -> ``["RGB", "SWIR", "NBR"]``
    - Surface Temperature (``LST``) -> ``["RGB", "LST", "NDVI"]``
    - Flood / SAR (``VV`` / ``SAR`` / ``disaster_flood``) -> ``["SAR", "VV"]``
    """
    idx_u = str(primary_index or "NDVI").strip().upper()
    act_l = str(action or "").strip().lower()

    if act_l == "disaster_flood" or idx_u in ("VV", "VH", "SAR"):
        return ["SAR", "VV"]
    if act_l == "disaster_fire" or idx_u in ("NBR", "DNBR"):
        return ["RGB", "SWIR", "NBR"]
    if idx_u == "NDSI":
        return ["RGB", "NDSI", "NDWI"]
    if idx_u == "NDBI":
        return ["RGB", "NDBI", "NDVI"]
    if idx_u == "NDVI":
        return ["RGB", "NDVI", "NDWI"]
    if idx_u in ("NDWI", "MNDWI"):
        return ["RGB", idx_u, "NDVI"]
    if idx_u == "LST":
        return ["RGB", "LST", "NDVI"]
    return ["RGB", idx_u, "NDVI" if idx_u != "NDVI" else "NDWI"]

AI_EXAMPLE_PROMPTS: tuple[dict[str, str], ...] = (
    {
        "id": "celje_flood",
        "sl": "🌊 Pokaži poplave v Celju avgusta 2023",
        "en": "🌊 Show floods in Celje in August 2023",
    },
    {
        "id": "kras_fire",
        "sl": "🔥 Analiziraj požar na Krasu julija 2022",
        "en": "🔥 Analyze wildfire on Kras in July 2022",
    },
    {
        "id": "bled_ndvi",
        "sl": "🌿 Izračunaj NDVI za Bled poleti 2025",
        "en": "🌿 Compute NDVI for Bled in summer 2025",
    },
    {
        "id": "lj_ts_30y",
        "sl": "📈 30-letna časovna vrsta vegetacije za Ljubljano (1995–2025)",
        "en": "📈 30-year vegetation time series for Ljubljana (1995–2025)",
    },
)

# Built-in Slovenian places & declension stem matching (normalized ASCII stems -> canonical name + coords)
# Note: More specific town/valley stems MUST appear before broader regional stems (e.g. Črna na Koroškem before Koroška).
_SLOVENIAN_PLACE_STEMS: tuple[tuple[str, str, float, float], ...] = (
    ("ljubljansko barj", "Ljubljansko barje", 46.0050, 14.4600),
    ("ljubljanskem barj", "Ljubljansko barje", 46.0050, 14.4600),
    ("barj", "Ljubljansko barje", 46.0050, 14.4600),
    ("crna na korosk", "Črna na Koroškem", 46.4706, 14.8500),
    ("crni na korosk", "Črna na Koroškem", 46.4706, 14.8500),
    ("slovenj grad", "Slovenj Gradec", 46.5103, 15.0806),
    ("ravn", "Ravne na Koroškem", 46.5431, 14.9692),
    ("mezic", "Mežica", 46.5214, 14.8544),
    ("prevalj", "Prevalje", 46.5469, 14.9208),
    ("dravograd", "Dravograd", 46.5881, 15.0192),
    ("korosk", "Slovenj Gradec", 46.5103, 15.0806),
    ("logarsk", "Logarska dolina", 46.3947, 14.6292),
    ("solcav", "Solčava", 46.4200, 14.6917),
    ("mozir", "Mozirje", 46.3394, 14.9633),
    ("nazarj", "Nazarje", 46.3175, 14.9539),
    ("savinjsk", "Celje", 46.2397, 15.2677),
    ("kostanjevic", "Kras", 45.8480, 13.6350),
    ("cerj", "Kras", 45.8480, 13.6350),
    ("kras", "Kras", 45.8480, 13.6350),
    ("ljubljan", "Ljubljana", 46.0569, 14.5058),
    ("maribor", "Maribor", 46.5547, 15.6459),
    ("celj", "Celje", 46.2397, 15.2677),
    ("kranjsk", "Kranjska Gora", 46.4845, 13.7857),
    ("kranj", "Kranj", 46.2389, 14.3556),
    ("koper", "Koper", 45.5481, 13.7302),
    ("kopr", "Koper", 45.5481, 13.7302),
    ("novo mest", "Novo mesto", 45.8040, 15.1689),
    ("novem mest", "Novo mesto", 45.8040, 15.1689),
    ("nova goric", "Nova Gorica", 45.9560, 13.6484),
    ("novi goric", "Nova Gorica", 45.9560, 13.6484),
    ("velenj", "Velenje", 46.3592, 15.1103),
    ("mursk", "Murska Sobota", 46.6625, 16.1664),
    ("prekmur", "Murska Sobota", 46.6625, 16.1664),
    ("pomur", "Murska Sobota", 46.6625, 16.1664),
    ("ptuj", "Ptuj", 46.4200, 15.8702),
    ("bled", "Bled", 46.3683, 14.1146),
    ("bohinj", "Bohinj", 46.2784, 13.8606),
    ("triglav", "Triglav", 46.3789, 13.8367),
    ("cerknis", "Cerkniško jezero", 45.7745, 14.3755),
    ("cerknic", "Cerkniško jezero", 45.7745, 14.3755),
    ("postojn", "Postojna", 45.7744, 14.2153),
    ("kocev", "Kočevje", 45.6433, 14.8633),
    ("pohorj", "Pohorje", 46.5167, 15.4667),
    ("kamnik", "Kamnik", 46.2259, 14.6121),
    ("kamnisk", "Kamnik", 46.2259, 14.6121),
    ("medvod", "Medvode", 46.1422, 14.4111),
    ("menges", "Mengeš", 46.1669, 14.5750),
    ("komend", "Komenda", 46.2047, 14.5394),
    ("domzal", "Domžale", 46.1377, 14.5937),
    ("skofj", "Škofja Loka", 46.1655, 14.3063),
    ("jesenic", "Jesenice", 46.4306, 14.0669),
    ("trbovlj", "Trbovlje", 46.1550, 15.0533),
    ("krsk", "Krško", 45.9592, 15.4917),
    ("brezic", "Brežice", 45.9033, 15.5911),
    ("piran", "Piran", 45.5283, 13.5683),
    ("portoroz", "Portorož", 45.5143, 13.5921),
    ("izol", "Izola", 45.5369, 13.6619),
    ("sezan", "Sežana", 45.7092, 13.8733),
    ("ajdovscin", "Ajdovščina", 45.8860, 13.9095),
    ("idrij", "Idrija", 46.0028, 14.0306),
    ("tolmin", "Tolmin", 46.1830, 13.7332),
    ("bovec", "Bovec", 46.3380, 13.5524),
    ("bovc", "Bovec", 46.3380, 13.5524),
    ("lendav", "Lendava", 46.5649, 16.4509),
    ("ormoz", "Ormož", 46.4114, 16.1544),
    ("radovljic", "Radovljica", 46.3444, 14.1744),
    ("vipav", "Vipava", 45.8467, 13.9631),
    # Broad historical Slovenian regions (resolved to central regional hub for geocoding)
    ("gorenjsk", "Kranj", 46.2389, 14.3556),
    ("dolenjsk", "Novo mesto", 45.8040, 15.1689),
    ("stajersk", "Maribor", 46.5547, 15.6459),
    ("primorsk", "Nova Gorica", 45.9560, 13.6484),
    ("notranjsk", "Postojna", 45.7744, 14.2153),
    ("posav", "Krško", 45.9592, 15.4917),
    ("zasav", "Trbovlje", 46.1550, 15.0533),
)

_MONTH_PATTERNS: tuple[tuple[str, int], ...] = (
    ("januar", 1), ("january", 1), ("jan ", 1),
    ("februar", 2), ("february", 2), ("feb ", 2),
    ("marec", 3), ("marc", 3), ("march", 3),
    ("april", 4),
    ("maj", 5), ("may", 5),
    ("junij", 6), ("june", 6),
    ("julij", 7), ("july", 7),
    ("avgust", 8), ("august", 8),
    ("septemb", 9),
    ("oktob", 10), ("octob", 10),
    ("novemb", 11),
    ("decemb", 12),
)


def _normalize_ascii(text: str) -> str:
    """Lowercase and strip diacritics for robust Slovenian/English keyword matching."""
    decomposed = unicodedata.normalize("NFKD", str(text or ""))
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.lower().strip()


# ---------------------------------------------------------------------------
# API Key Discovery
# ---------------------------------------------------------------------------
def get_gemini_api_keys(
    free_key: str | None = None,
    paid_key: str | None = None,
) -> dict[str, Any]:
    """Resolve dual Gemini API keys: Primary Free Tier key + Fallback Paid Tier key.

    Resolution order:
    - Free key: explicit arg -> ``st.session_state['gemini_api_key_free']`` -> ``st.session_state['tab6_gemini_key']``
      -> ``st.secrets['GEMINI_API_KEY_FREE']`` -> ``st.secrets['GEMINI_API_KEY']``
      -> ``os.environ['GEMINI_API_KEY_FREE']`` -> ``os.environ['GEMINI_API_KEY']``.
    - Paid key: explicit arg -> ``st.session_state['gemini_api_key_paid']``
      -> ``st.secrets['GEMINI_API_KEY_PAID']`` -> ``os.environ['GEMINI_API_KEY_PAID']``.
    """
    st_mod = None
    try:
        import streamlit as _st

        st_mod = _st
    except Exception:
        st_mod = None

    def _from_session(k: str) -> str:
        if st_mod is None:
            return ""
        try:
            return str(st_mod.session_state.get(k) or "").strip()
        except Exception:
            return ""

    def _from_secrets(k: str) -> str:
        if st_mod is None:
            return ""
        try:
            if k in st_mod.secrets:
                return str(st_mod.secrets.get(k) or "").strip()
        except Exception:
            pass
        return ""

    # 1. Primary (Free) key
    resolved_free = ""
    free_src = "none"
    for val, src in (
        (str(free_key or "").strip(), "session"),
        (_from_session("gemini_api_key_free"), "session"),
        (_from_session("tab6_gemini_key"), "session"),
        (_from_secrets("GEMINI_API_KEY_FREE"), "secrets"),
        (_from_secrets("GEMINI_API_KEY"), "secrets"),
        (str(os.environ.get("GEMINI_API_KEY_FREE") or "").strip(), "env"),
        (str(os.environ.get("GEMINI_API_KEY") or "").strip(), "env"),
    ):
        if val:
            resolved_free = val
            free_src = src
            break

    # 2. Fallback (Paid) key
    resolved_paid = ""
    paid_src = "none"
    for val, src in (
        (str(paid_key or "").strip(), "session"),
        (_from_session("gemini_api_key_paid"), "session"),
        (_from_secrets("GEMINI_API_KEY_PAID"), "secrets"),
        (str(os.environ.get("GEMINI_API_KEY_PAID") or "").strip(), "env"),
    ):
        if val:
            resolved_paid = val
            paid_src = src
            break

    if resolved_paid and resolved_paid == resolved_free:
        resolved_paid = ""
        paid_src = "none"

    return {
        "free_key": resolved_free or None,
        "free_source": free_src,
        "paid_key": resolved_paid or None,
        "paid_source": paid_src,
        "has_free": bool(resolved_free),
        "has_paid": bool(resolved_paid),
    }


def get_active_gemini_api_key(user_key: str | None = None) -> tuple[str | None, str]:
    """Resolve primary active Gemini API key (Free key first, falling back to Paid key if only Paid is configured)."""
    keys = get_gemini_api_keys(free_key=user_key)
    if keys["free_key"]:
        return keys["free_key"], str(keys["free_source"])
    if keys["paid_key"]:
        return keys["paid_key"], str(keys["paid_source"])
    return None, "none"


# ---------------------------------------------------------------------------
# Strict Plan Validation & Geodetic Normalization
# ---------------------------------------------------------------------------
def _parse_iso_date(raw: Any, fallback: date) -> date:
    if isinstance(raw, date) and not isinstance(raw, datetime):
        d = raw
    elif isinstance(raw, datetime):
        d = raw.date()
    else:
        try:
            d = datetime.strptime(str(raw).strip()[:10], "%Y-%m-%d").date()
        except Exception:
            d = fallback
    today = date.today()
    if d < HISTORICAL_MIN_DATE:
        d = HISTORICAL_MIN_DATE
    if d > today:
        d = today
    return d


def _normalize_slovenian_place_name(raw_name: str) -> str:
    """Normalize declined Slovenian town/region strings (e.g. 'na koroškem', 'v Celju', 'na Gorenjskem') to nominative names."""
    cleaned = re.sub(
        r"^(?:na|v|pri|okoli|za|in|near|around|over)\s+",
        "",
        str(raw_name or "").strip(),
        flags=re.IGNORECASE,
    ).strip()
    if not cleaned:
        return "Ljubljana"
    norm = _normalize_ascii(cleaned)
    for stem, canonical, _lat, _lon in _SLOVENIAN_PLACE_STEMS:
        if stem in norm:
            return canonical
    return cleaned


def _match_known_global_landmark(text: str) -> tuple[str, float, float] | None:
    """Match famous global landmarks (and common typos) to unambiguous ``(name, lat, lon)``."""
    norm = _normalize_ascii(text)
    if not norm:
        return None
    for stems, canonical, lat, lon in _KNOWN_GLOBAL_LANDMARKS:
        if any(st in norm for st in stems):
            return (canonical, float(lat), float(lon))
    return None


def _coerce_valid_lat_lon(raw_lat: Any, raw_lon: Any) -> tuple[float | None, float | None]:
    """Return ``(lat, lon)`` as floats if both are valid finite WGS84 coordinates, else ``(None, None)``."""
    if raw_lat is None or raw_lon is None:
        return None, None
    try:
        la = float(raw_lat)
        lo = float(raw_lon)
        if np.isfinite(la) and np.isfinite(lo) and -90.0 <= la <= 90.0 and -180.0 <= lo <= 180.0:
            if not (abs(la) < 1e-6 and abs(lo) < 1e-6):
                return round(la, 6), round(lo, 6)
    except (TypeError, ValueError):
        pass
    return None, None


def detect_fusion_mode(
    *,
    task_type: str,
    sensor: str,
    index_name: str,
    start_d: date,
    end_d: date,
    query: str = "",
    requested_mode: str | None = None,
) -> tuple[str, list[str], str, str]:
    """Determine optimal multi-sensor satellite fusion mode, sensor list, and bilingual rationale.

    Returns ``(fusion_mode, sensors, rationale_sl, rationale_en)``.
    """
    norm_q = _normalize_ascii(query)
    req_m = str(requested_mode or "").strip().lower()
    y1, y2 = start_d.year, end_d.year

    # 0. Continental / Polar MODIS Mode (unified 2000–present 8-day composites; never force 30m/10m fusion over 500km!)
    if sensor in MODIS_SENSORS:
        r_sl = (
            "Za analizo območja kontinentalnega ali polarnega merila je bil izbran 8-dnevni mozaik **Terra MODIS (500 m–1 km)** "
            "v ustrezni polarni stereografski (**EPSG:3413 / EPSG:3031**) ali lokalni UTM projekciji, ki omogoča hiter, "
            "brezoblačen pregled celotnega ledenega pokrova ali porečja brez popačenj UTM na visokih širinah."
        )
        r_en = (
            "For continental or polar-scale analysis, **Terra MODIS 8-day composites (500 m–1 km)** were selected "
            "in Polar Stereographic (**EPSG:3413 / EPSG:3031**) or local UTM projection, enabling fast, cloud-minimized "
            "coverage of entire ice sheets or river basins without high-latitude UTM distortion."
        )
        return FUSION_SINGLE, [sensor], r_sl, r_en

    # 1. Multi-Decade Temporal Fusion: Landsat (1984–2016) + Sentinel-2 (2017–present)
    is_temporal_task = task_type in ("time_series", "time_series_and_comparison", "change_comparison")
    spans_s2_boundary = start_d < date(2017, 1, 1) and end_d >= date(2017, 1, 1)
    if (
        (is_temporal_task and spans_s2_boundary and index_name not in ("VV", "LST"))
        or req_m == FUSION_TEMPORAL_LANDSAT_S2
    ):
        r_sl = (
            f"Za obdobje {y1}–2016 je bil uporabljen **Landsat Collection 2 L2 (30 m)**, ker Sentinel-2 takrat še ni deloval; "
            f"od leta 2017 do {y2} pa **Sentinel-2 L2A (10–20 m)** zaradi bistveno višje prostorske ločljivosti in ostrejših podrobnosti."
        )
        r_en = (
            f"**Landsat Collection 2 L2 (30 m)** covers the historical {y1}–2016 period before Sentinel-2 existed, "
            f"seamlessly transitioning to **Sentinel-2 L2A (10–20 m)** from 2017 to {y2} for sharper spatial detail."
        )
        return FUSION_TEMPORAL_LANDSAT_S2, [SENSOR_LANDSAT, SENSOR_S2], r_sl, r_en

    # 2. All-Weather Radar + Optical Synergy: Sentinel-1 SAR + Sentinel-2 L2A
    has_radar_cue = any(k in norm_q for k in ("radar", "sar", "sentinel-1", "sentinel 1"))
    has_optical_cue = any(k in norm_q for k in ("optic", "rgb", "sentinel-2", "sentinel 2", "barvn", "ndvi", "ndwi"))
    has_metallic_cue = any(k in norm_q for k in ("starbase", "pristanisc", "luka", "port", "tovarn", "factory", "most", "bridge"))
    if (
        req_m == FUSION_SYNERGY_SAR_OPTICAL
        or task_type == "disaster_flood"
        or (has_radar_cue and has_optical_cue)
        or (has_radar_cue and has_metallic_cue)
    ):
        r_sl = (
            "**Sentinel-1 SAR RTC** (C-pasovni radar) prodira skozi nevihtne oblake in zanesljivo zaznava poplavno vodo "
            "ter kovinske strukture, najbližji jasen posnetek **Sentinel-2 L2A (10 m)** pa na isti karti dodaja barvni optični RGB "
            "in kontekst pokrovnosti tal (NDWI/NDVI)."
        )
        r_en = (
            "**Sentinel-1 SAR RTC** (C-band radar) penetrates storm clouds to reliably detect floodwater and metallic structures, "
            "while the nearest clear **Sentinel-2 L2A (10 m)** scene adds True Color RGB and optical land-cover context (NDWI/NDVI) on the same map."
        )
        return FUSION_SYNERGY_SAR_OPTICAL, [SENSOR_S1, SENSOR_S2], r_sl, r_en

    # 3. High-Res Optical + Thermal Synergy: Sentinel-2 L2A (10 m) + Landsat ST_B10 LST (30 m)
    has_thermal_cue = (
        index_name == "LST"
        or any(k in norm_q for k in ("toplotni otok", "heat island", "uhi", "temperat", "vrocin", "toplot", "thermal", "lst"))
    )
    has_uhi_or_cooling_cue = any(
        k in norm_q
        for k in ("toplotni otok", "heat island", "uhi", "park", "hlajenj", "cooling", "susa", "drought", "drobir", "debris", "gozd", "vegetacij", "mesto")
    )
    if (
        req_m == FUSION_SYNERGY_OPTICAL_THERMAL
        or (has_thermal_cue and has_uhi_or_cooling_cue and end_d >= date(2017, 1, 1))
        or (index_name == "LST" and task_type == "spectral_index" and end_d >= date(2017, 1, 1))
    ):
        r_sl = (
            "**Sentinel-2 L2A (10 m)** zagotavlja oster optični prikaz (RGB in NDVI/NDSI) parkov, gozdov in pozidave, "
            "**Landsat Collection 2 L2 (termalni kanal ST_B10, 30 m)** pa meri dejansko temperaturo površja (LST v °C), "
            "kar omogoča kvantitativno oceno toplotnega otoka in hladilnega učinka vegetacije."
        )
        r_en = (
            "**Sentinel-2 L2A (10 m)** provides sharp optical detail (RGB and NDVI/NDSI) of parks, forests, and built-up surfaces, "
            "while **Landsat Collection 2 L2 (thermal ST_B10, 30 m)** measures Land Surface Temperature (LST in °C) to quantify "
            "Urban Heat Island intensity and vegetation cooling."
        )
        return FUSION_SYNERGY_OPTICAL_THERMAL, [SENSOR_S2, SENSOR_LANDSAT], r_sl, r_en

    # 4. Optical + Relief Synergy: Sentinel-2/Landsat + Copernicus DEM 30 m
    has_dem_synergy_cue = any(
        k in norm_q
        for k in ("snezna meja", "snowline", "plaz", "landslide", "strm", "gorski gozd", "mountain", "visinsk")
    )
    if (
        req_m == FUSION_SYNERGY_OPTICAL_DEM
        or (task_type == "spectral_index" and (index_name == "NDSI" or has_dem_synergy_cue))
    ):
        opt_lbl = "Landsat (30 m)" if sensor == SENSOR_LANDSAT else "Sentinel-2 L2A (10–20 m)"
        r_sl = (
            f"Optični posnetek **{opt_lbl}** je združen s **Copernicus DEM 30 m** za izračun nadmorskih višin, "
            f"naklonov terena in snežne meje [m n.v.] na istem metričnem koordinatnem sistemu."
        )
        r_en = (
            f"Optical **{opt_lbl}** imagery is fused with **Copernicus DEM 30 m** to quantify elevation, "
            f"terrain slope, and snowline altitude [m a.s.l.] in the same metric projection."
        )
        return FUSION_SYNERGY_OPTICAL_DEM, [sensor, SENSOR_DEM], r_sl, r_en

    # 5. Standard single-sensor mode
    return FUSION_SINGLE, [sensor], "", ""


def _extract_explicit_resolution_m(query: str) -> int | None:
    """Extract an explicit spatial resolution (10, 20, 30, or 60 m) from a user prompt."""
    norm = _normalize_ascii(str(query or ""))
    if not norm:
        return None
    m_pref = re.search(
        r"(?:locljivost\w*|resolut\w*|piksl\w*|pixel\w*|meril\w*|scale)\s*(?:je\s*|na\s*|of\s*|at\s*|:\s*|=\s*)?(10|20|30|60)\s*m\b",
        norm,
    )
    if m_pref:
        return int(m_pref.group(1))
    m_suf = re.search(
        r"\b(10|20|30|60)\s*m\s*(?:locljivost\w*|resolut\w*|piksl\w*|pixel\w*)",
        norm,
    )
    if m_suf:
        return int(m_suf.group(1))
    exclude_toks = (
        "radij",
        "polmer",
        "radius",
        "visin",
        "nadmorsk",
        "ant",
        "mask",
        "cutoff",
        "dem",
        "glo-30",
        "svf",
        "km",
        "okoli",
        "globin",
        "depth",
    )
    for m_any in re.finditer(r"\b(10|20|30|60)\s*m\b", norm):
        ctx_before = norm[max(0, m_any.start() - 24) : m_any.start()]
        if any(tok in ctx_before for tok in exclude_toks):
            continue
        return int(m_any.group(1))
    return None


def validate_and_normalize_plan(
    raw_plan: dict[str, Any],
    engine: str = "local",
    query: str = "",
) -> dict[str, Any]:
    """Validate and enforce strict geodetic/sensor rules on any parsed JSON plan."""
    today = date.today()
    raw_place = str(raw_plan.get("place_name") or raw_plan.get("location") or "Ljubljana").strip()
    cont_hit = _detect_continental_polar_region(query, raw_place)
    lm_hit = _match_known_global_landmark(raw_place)
    if cont_hit is not None:
        place_name = cont_hit[0]
    elif lm_hit is not None:
        place_name = lm_hit[0]
    else:
        place_name = _normalize_slovenian_place_name(raw_place)

    lat_val, lon_val = _coerce_valid_lat_lon(raw_plan.get("lat"), raw_plan.get("lon"))
    if cont_hit is not None and lat_val is None:
        lat_val, lon_val = cont_hit[1], cont_hit[2]
    elif lat_val is None and lm_hit is not None:
        lat_val, lon_val = lm_hit[1], lm_hit[2]

    task_type = str(raw_plan.get("task_type") or "spectral_index").strip().lower()
    if task_type not in VALID_TASKS:
        task_type = "spectral_index"

    include_comparison = bool(raw_plan.get("include_comparison", False)) or (
        task_type == "time_series_and_comparison"
    )
    if task_type == "time_series" and include_comparison:
        task_type = "time_series_and_comparison"

    index_name = str(raw_plan.get("index_name") or (cont_hit[5] if cont_hit else "NDVI")).strip().upper()
    if index_name not in VALID_INDICES:
        index_name = "VV" if task_type == "disaster_flood" else (cont_hit[5] if cont_hit else "NDVI")

    default_start = today - timedelta(days=90)
    start_d = _parse_iso_date(raw_plan.get("start_date"), default_start)
    end_d = _parse_iso_date(raw_plan.get("end_date"), today)
    if end_d < start_d:
        start_d, end_d = end_d, start_d
    event_d = _parse_iso_date(raw_plan.get("event_date"), end_d)

    # Enforce physically valid sensor rules (including Continental / Polar MODIS!)
    sensor = str(raw_plan.get("sensor") or SENSOR_S2).strip().lower()
    if sensor not in VALID_SENSORS:
        sensor = SENSOR_S2

    gee_now = is_gee_ready()
    if cont_hit is not None or sensor in MODIS_SENSORS:
        sensor = SENSOR_MODIS_LST if index_name == "LST" else SENSOR_MODIS_SR
        # With GEE active, Landsat C2 L2 + S2/MODIS supports 1990+; without GEE, MODIS starts 2000-02-18
        if not gee_now and start_d < date(2000, 2, 18):
            start_d = date(2000, 2, 18)
        elif gee_now and start_d < date(1984, 1, 1):
            start_d = date(1990, 1, 1)
        if cont_hit is not None and not raw_plan.get("index_name"):
            index_name = cont_hit[5]
    elif task_type == "disaster_flood" or index_name == "VV":
        sensor = SENSOR_S1
        index_name = "VV"
    elif index_name == "LST":
        sensor = SENSOR_LANDSAT
    elif task_type in ("disaster_fire", "disaster_forest"):
        if event_d < date(2016, 1, 1):
            sensor = SENSOR_LANDSAT
        elif sensor == SENSOR_S1:
            sensor = SENSOR_S2
        index_name = "NBR" if task_type == "disaster_fire" else "NDVI"
    else:
        if start_d < date(2016, 1, 1):
            sensor = SENSOR_LANDSAT

    is_modis_plan = sensor in MODIS_SENSORS
    try:
        radius_m = int(round(float(raw_plan.get("radius_m", cont_hit[3] if cont_hit else 4000))))
    except Exception:
        radius_m = cont_hit[3] if cont_hit else 4000
    if is_modis_plan or cont_hit is not None:
        if cont_hit is not None and radius_m < 50_000:
            radius_m = cont_hit[3]
        max_cont_r = 1_500_000 if gee_now else 1_200_000
        radius_m = int(np.clip(radius_m, 25_000, max_cont_r))
    else:
        max_local_r = (
            80_000
            if (
                gee_now
                and sensor in (SENSOR_S2, SENSOR_LANDSAT, SENSOR_S1)
                and task_type in ("scene_rgb", "cloud_free_composite", "spectral_index", "time_series", "time_series_and_comparison")
            )
            else 12_000
        )
        radius_m = int(np.clip(radius_m, 500, max_local_r))

    # Normalize temporal interval label
    interval = str(raw_plan.get("interval") or "Mesečno").strip()
    if interval not in INTERVAL_LABEL_TO_KEY:
        span_days = (end_d - start_d).days
        if span_days >= 1825:
            interval = "Letno"
        elif span_days >= 730:
            interval = "Sezonsko (3 mes.)"
        elif span_days >= 150:
            interval = "Mesečno"
        else:
            interval = "Vsi posnetki"

    # Normalize spatial resolution
    default_res_for_sensor = (
        1000
        if sensor == SENSOR_MODIS_LST
        else (
            (cont_hit[4] if cont_hit else 500)
            if sensor == SENSOR_MODIS_SR
            else (30 if sensor == SENSOR_LANDSAT else 10)
        )
    )
    explicit_res = _extract_explicit_resolution_m(query or str(raw_plan.get("original_query") or ""))
    resolution_explicit = bool(raw_plan.get("resolution_explicit", False)) or (explicit_res is not None)
    try:
        res_m = int(explicit_res if (explicit_res is not None and not is_modis_plan) else raw_plan.get("resolution_m", default_res_for_sensor))
    except Exception:
        res_m = default_res_for_sensor
    if is_modis_plan:
        if res_m < 500:
            res_m = default_res_for_sensor
        if sensor == SENSOR_MODIS_LST and res_m < 1000:
            res_m = 1000
    if res_m not in VALID_RESOLUTIONS:
        res_m = min(VALID_RESOLUTIONS, key=lambda r: abs(r - res_m))
    if sensor == SENSOR_LANDSAT and res_m < 30:
        res_m = 30
    if task_type == "terrain_dem":
        res_m = 30

    expl_sl = str(raw_plan.get("explanation_sl") or "").strip()
    expl_en = str(raw_plan.get("explanation_en") or "").strip()
    if not expl_sl:
        expl_sl = (
            f"Načrt: {task_type} ({index_name}) za območje {place_name} (radij {radius_m} m) "
            f"s senzorjem {sensor} v obdobju {start_d.isoformat()} – {end_d.isoformat()}."
        )
    if not expl_en:
        expl_en = (
            f"Plan: {task_type} ({index_name}) for {place_name} (radius {radius_m} m) "
            f"using {sensor} over {start_d.isoformat()} – {end_d.isoformat()}."
        )

    target_crs_hint = resolve_ai_metric_crs(lat_val, lon_val) if (lat_val is not None and lon_val is not None) else None

    fusion_mode, sensors_list, rat_sl, rat_en = detect_fusion_mode(
        task_type=task_type,
        sensor=sensor,
        index_name=index_name,
        start_d=start_d,
        end_d=end_d,
        query=query or str(raw_plan.get("original_query") or ""),
        requested_mode=raw_plan.get("fusion_mode"),
    )
    if str(raw_plan.get("fusion_rationale_sl") or "").strip() and fusion_mode != FUSION_SINGLE:
        rat_sl = str(raw_plan["fusion_rationale_sl"]).strip()
    if str(raw_plan.get("fusion_rationale_en") or "").strip() and fusion_mode != FUSION_SINGLE:
        rat_en = str(raw_plan["fusion_rationale_en"]).strip()

    return {
        "place_name": place_name,
        "location": place_name,
        "lat": lat_val,
        "lon": lon_val,
        "target_epsg": target_crs_hint,
        "radius_m": radius_m,
        "sensor": sensor,
        "sensors": sensors_list,
        "fusion_mode": fusion_mode,
        "fusion_rationale": rat_sl,
        "fusion_rationale_sl": rat_sl,
        "fusion_rationale_en": rat_en,
        "task_type": task_type,
        "include_comparison": include_comparison,
        "index_name": index_name,
        "start_date": start_d.isoformat(),
        "end_date": end_d.isoformat(),
        "event_date": event_d.isoformat(),
        "interval": interval,
        "resolution_m": res_m,
        "resolution_explicit": resolution_explicit,
        "explanation_sl": expl_sl,
        "explanation_en": expl_en,
        "parser_engine": engine,
    }


def _extract_gemini_text(body: dict[str, Any]) -> str:
    """Safely join ALL non-thought text parts returned by Gemini 2.5 / 3.x / 4 REST API."""
    candidates = body.get("candidates") or []
    if not candidates:
        return ""
    content = candidates[0].get("content") or {}
    parts = content.get("parts") or []
    non_thought = [
        str(p.get("text", ""))
        for p in parts
        if isinstance(p, dict) and p.get("text") and not p.get("thought")
    ]
    joined = "".join(non_thought).strip()
    if joined:
        return joined
    fallback_all = [
        str(p.get("text", ""))
        for p in parts
        if isinstance(p, dict) and p.get("text")
    ]
    return "".join(fallback_all).strip()


# ---------------------------------------------------------------------------
# Engine 1: Gemini REST API Planner
# ---------------------------------------------------------------------------
_GEMINI_SYSTEM_PROMPT = """You are a global geodetic Earth Observation (remote sensing) planner for Slovenia, Europe, and worldwide locations.
Convert the user's Slovenian or English request into a STRICT JSON object with these exact keys:
{
  "place_name": string (unambiguous full place name including region/state and country, e.g. "SpaceX Starbase, Boca Chica, Texas, USA", "Črna na Koroškem, Slovenia", "Pasterze Glacier, Austria" — NEVER a bare ambiguous town name!),
  "lat": number | null (exact WGS84 latitude whenever you know the landmark/place, e.g. 25.9972 for SpaceX Starbase, 46.0569 for Ljubljana),
  "lon": number | null (exact WGS84 longitude whenever you know the landmark/place, e.g. -97.1561 for SpaceX Starbase, 14.5058 for Ljubljana),
  "radius_m": integer (1000 to 10000, default 4000, use 5000-6000 for floods/wildfires),
  "sensor": "sentinel-2-l2a" | "landsat-c2-l2" | "sentinel-1-rtc",
  "task_type": "scene_rgb" | "spectral_index" | "cloud_free_composite" | "time_series" | "time_series_and_comparison" | "change_comparison" | "disaster_flood" | "disaster_fire" | "disaster_forest" | "terrain_dem" | "gnss_plan",
  "include_comparison": boolean (true for multi-year spatial growth/expansion/retreat/deforestation/construction),
  "index_name": "NDVI" | "NDWI" | "MNDWI" | "NDBI" | "NBR" | "NDSI" | "LST" | "VV",
  "start_date": "YYYY-MM-DD",
  "end_date": "YYYY-MM-DD",
  "event_date": "YYYY-MM-DD",
  "interval": "Vsi posnetki" | "Vsakih 14 dni" | "Mesečno" | "Sezonsko (3 mes.)" | "Letno",
  "resolution_m": 10 | 20 | 30 | 60,
  "explanation_sl": string (concise 1-2 sentence technical explanation in Slovenian),
  "explanation_en": string (concise 1-2 sentence technical explanation in English)
}
STRICT SCIENTIFIC RULES:
1. For floods / inundation / radar / all-weather -> sensor="sentinel-1-rtc", task_type="disaster_flood", index_name="VV".
2. For wildfires / burn severity / Kras fire -> task_type="disaster_fire", index_name="NBR".
3. For windthrow / clearcut / forest loss / drought disturbance -> task_type="disaster_forest", index_name="NDVI".
4. For Copernicus DEM / elevation / slope / aspect / hillshade / terrain profile -> task_type="terrain_dem", resolution_m=30.
5. For GNSS mission planning / skyplot / PDOP / GPS Galileo visibility / obstacle mask -> task_type="gnss_plan".
6. For cloud-free median composite / brezoblačni mozaik -> task_type="cloud_free_composite".
7. For 2-date Before/After swipe comparison -> task_type="change_comparison".
8. For LST / surface temperature -> sensor="landsat-c2-l2", index_name="LST", resolution_m=30.
9. For NDSI / snow / glaciers -> index_name="NDSI".
10. Whenever start_date is before 2016-01-01 -> MUST use sensor="landsat-c2-l2" and resolution_m=30.
11. For multi-year spatial growth, factory/urban expansion, glacier retreat, deforestation, or "how it changed over the years" -> task_type="time_series_and_comparison", include_comparison=true, interval="Letno" (use index_name="NDBI" for factories/urban expansion, "NDSI" for glaciers, "NDVI" for vegetation).
12. Always provide accurate numeric "lat" and "lon" for specific landmarks/facilities (e.g. SpaceX Starbase Boca Chica Texas = 25.9972, -97.1561).
13. Known Slovenian events: Koroška/Savinja/Celje/Kamnik/Škofja Loka floods = 2023-08-04, Barje floods = 2023-08-05, Kras wildfire = 2022-07-22.
14. Always normalize declined Slovenian places/regions to nominative geocodable names: "na Koroškem"/"Koroška" -> "Slovenj Gradec" (or "Črna na Koroškem"), "v Celju"/"v Savinjski dolini" -> "Celje", "na Krasu" -> "Kras", "na Gorenjskem" -> "Kranj", "v Prekmurju" -> "Murska Sobota".
Return ONLY valid JSON without markdown code fences."""


def parse_eo_request_gemini(
    query: str,
    api_key: str,
    *,
    model: str = DEFAULT_GEMINI_MODEL,
    timeout: int = 20,
) -> dict[str, Any]:
    """Call Gemini REST API with JSON output mode for ``model`` and validate the resulting plan."""
    clean_model = resolve_gemini_model_id(model)
    endpoint_url = build_gemini_endpoint(clean_model)

    today_iso = date.today().isoformat()
    payload = {
        "systemInstruction": {"parts": [{"text": _GEMINI_SYSTEM_PROMPT}]},
        "contents": [
            {
                "role": "user",
                "parts": [{"text": f"Today is {today_iso}. User request: {query}"}],
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.1,
            "maxOutputTokens": 8192,
            "thinkingConfig": {"thinkingBudget": 1024},
        },
    }
    resp = requests.post(
        endpoint_url,
        params={"key": api_key},
        json=payload,
        timeout=timeout,
    )
    resp.raise_for_status()
    body = resp.json()
    text = _extract_gemini_text(body)
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    parsed = json.loads(cleaned)
    plan = validate_and_normalize_plan(parsed, engine="gemini", query=query)
    plan["gemini_model"] = clean_model
    return plan


# ---------------------------------------------------------------------------
# Engine 2: Built-in Smart Local Fallback Parser (100% Offline, Deterministic)
# ---------------------------------------------------------------------------
def _extract_place_local(query: str, norm_q: str) -> str:
    # 0. Check known global landmarks & common typos first (e.g. SpaceX Starbase Boca Chica Texas)
    lm_hit = _match_known_global_landmark(norm_q)
    if lm_hit is not None:
        return lm_hit[0]

    # 1. Check built-in Slovenian place stems (longest stem first)
    for stem, canonical, _lat, _lon in _SLOVENIAN_PLACE_STEMS:
        if stem in norm_q:
            return canonical

    # 2. Check preposition-based capitalized word extraction (e.g. "za Maribor", "v Celju", "in Vienna", "for Bled")
    prep_match = re.search(
        r"\b(?:za|v|na|okoli|pri|in|for|around|near|over)\s+([A-ZČŠŽ][a-zčšž]+(?:\s+[A-ZČŠŽ][a-zčšž]+)?)",
        query,
    )
    if prep_match:
        cand = prep_match.group(1).strip()
        if _normalize_ascii(cand) not in {"ndvi", "ndwi", "mndwi", "ndbi", "nbr", "rgb", "sar", "landsat", "sentinel"}:
            return cand

    return "Ljubljana"


def _extract_dates_local(norm_q: str) -> tuple[date, date, date, str]:
    """Extract (start_date, end_date, event_date, default_interval) from Slovenian/English text."""
    today = date.today()

    # Check explicit year range: e.g. 1995-2025, 1995–2025, 1995 to 2025, od 1995 do 2025
    yr_range = re.search(r"\b(19[89]\d|20[0-2]\d)\s*(?:[-–—]|do|to)\s*(19[89]\d|20[0-2]\d)\b", norm_q)
    if yr_range:
        y1, y2 = int(yr_range.group(1)), int(yr_range.group(2))
        if y2 < y1:
            y1, y2 = y2, y1
        s_d = date(y1, 1, 1)
        e_d = min(date(y2, 12, 31), today)
        ev_d = e_d
        span_y = y2 - y1
        interval = "Letno" if span_y >= 5 else ("Sezonsko (3 mes.)" if span_y >= 2 else "Mesečno")
        return s_d, e_d, ev_d, interval

    # Check "N-letna" / "N-year" duration (e.g. "30-letna")
    dur_match = re.search(r"\b(\d{1,2})\s*-?\s*(?:letn|let|year)", norm_q)
    years_found = [int(y) for y in re.findall(r"\b(19[89]\d|20[0-2]\d)\b", norm_q)]

    # Detect month
    month_num: int | None = None
    for pat, m_idx in _MONTH_PATTERNS:
        if pat in norm_q:
            month_num = m_idx
            break

    # Detect season
    season: str | None = None
    if any(k in norm_q for k in ("polet", "summer")):
        season = "summer"
    elif any(k in norm_q for k in ("pomlad", "spomlad", "spring")):
        season = "spring"
    elif any(k in norm_q for k in ("jesen", "autumn", "fall")):
        season = "autumn"
    elif any(k in norm_q for k in ("pozim", "zim", "winter")):
        season = "winter"

    if dur_match and not month_num and not season:
        n_years = max(1, min(int(dur_match.group(1)), 42))
        end_yr = max(years_found) if years_found else today.year
        s_d = max(HISTORICAL_MIN_DATE, date(end_yr - n_years, 1, 1))
        e_d = min(date(end_yr, 12, 31), today)
        interval = "Letno" if n_years >= 5 else "Sezonsko (3 mes.)"
        return s_d, e_d, e_d, interval

    target_year = years_found[0] if years_found else today.year
    if target_year > today.year:
        target_year = today.year

    if month_num is not None:
        last_day = calendar.monthrange(target_year, month_num)[1]
        s_d = date(target_year, month_num, 1)
        e_d = min(date(target_year, month_num, last_day), today)
        # Known Slovenian historical disaster peak dates
        if target_year == 2023 and month_num == 8 and any(k in norm_q for k in ("poplav", "flood")):
            ev_d = date(2023, 8, 5) if "barj" in norm_q else date(2023, 8, 4)
        elif target_year == 2022 and month_num == 7 and any(k in norm_q for k in ("pozar", "fire", "kras")):
            ev_d = date(2022, 7, 22)
        else:
            ev_d = min(date(target_year, month_num, min(15, last_day)), today)
        return s_d, e_d, ev_d, "Vsi posnetki"

    if season == "summer":
        s_d = date(target_year, 6, 1)
        e_d = min(date(target_year, 8, 31), today)
        if s_d > today:
            s_d = date(today.year - 1, 6, 1)
            e_d = date(today.year - 1, 8, 31)
        return s_d, e_d, e_d, "Mesečno"
    if season == "spring":
        s_d = date(target_year, 3, 1)
        e_d = min(date(target_year, 5, 31), today)
        return s_d, e_d, e_d, "Mesečno"
    if season == "autumn":
        s_d = date(target_year, 9, 1)
        e_d = min(date(target_year, 11, 30), today)
        return s_d, e_d, e_d, "Mesečno"
    if season == "winter":
        s_d = date(target_year, 1, 1)
        e_d = min(date(target_year, 2, 28), today)
        return s_d, e_d, e_d, "Mesečno"

    if years_found:
        if target_year == 2023 and any(k in norm_q for k in ("poplav", "flood")):
            ev_d = date(2023, 8, 5) if "barj" in norm_q else date(2023, 8, 4)
            return date(2023, 8, 1), date(2023, 8, 31), ev_d, "Vsi posnetki"
        if target_year == 2022 and any(k in norm_q for k in ("pozar", "fire", "kras")):
            return date(2022, 7, 1), date(2022, 7, 31), date(2022, 7, 22), "Vsi posnetki"
        s_d = date(target_year, 5, 1)
        e_d = min(date(target_year, 9, 30), today)
        if s_d > today:
            s_d = date(target_year, 1, 1)
            e_d = today
        return s_d, e_d, e_d, "Mesečno"

    # Default: last 90 days
    return today - timedelta(days=90), today, today, "Mesečno"


def parse_eo_request_local(query: str) -> dict[str, Any]:
    """Deterministic offline Slovenian/English remote-sensing query parser."""
    norm_q = _normalize_ascii(query)
    lm_hit = _match_known_global_landmark(norm_q)
    place_name = lm_hit[0] if lm_hit is not None else _extract_place_local(query, norm_q)
    lm_lat = lm_hit[1] if lm_hit is not None else None
    lm_lon = lm_hit[2] if lm_hit is not None else None
    start_d, end_d, event_d, interval = _extract_dates_local(norm_q)

    # 1. Detect task_type & index_name
    is_gnss = any(k in norm_q for k in ("gnss", "gps", "galileo", "glonass", "pdop", "hdop", "skyplot", "izmer", "maska ovir", "satelitov"))
    is_dem = any(k in norm_q for k in ("dem", "dmv", "relief", "naklon", "visinsk", "hillshade", "slope", "aspect", "elevation", "terrain", "nadmorsk", "profil terena"))
    is_composite = any(k in norm_q for k in ("kompozit", "mozaik", "brezoblac", "median", "cloud-free", "cloud free", "composite"))
    is_change = any(k in norm_q for k in ("primerjaj", "primerjav", "prej in potem", "prej/potem", "compare", "comparison", "before and after", "swipe", "zaves"))
    is_flood = any(k in norm_q for k in ("poplav", "flood", "inundat", "razlitj"))
    is_fire = any(k in norm_q for k in ("pozar", "wildfire", "fire", "burn", "dnbr", "opozar"))
    is_forest = any(k in norm_q for k in ("vetrolom", "posek", "zled", "susa", "windthrow", "clearcut", "deforest", "dndvi"))
    is_expansion_change = any(k in norm_q for k in _EXPANSION_COMPARISON_CUES)
    is_ts = any(
        k in norm_q
        for k in (
            "casovn",
            "time series",
            "timeseries",
            "trend",
            "skozi cas",
            "skozi let",
            "spreminj",
            "over time",
            "over the years",
            "through the years",
            "letna",
            "year",
            "zgodovin",
            "histor",
        )
    ) or is_expansion_change or ((end_d - start_d).days >= 400 and not (is_flood or is_fire or is_forest or is_change or is_dem or is_gnss))

    # If user asks about multi-year growth/expansion/retreat without explicit years, use a multi-year window
    _cont_local_hit = _detect_continental_polar_region(norm_q)
    if (is_expansion_change or _cont_local_hit is not None or "skozi let" in norm_q or "over the years" in norm_q) and (end_d - start_d).days < 365:
        today_d = date.today()
        if _cont_local_hit is not None:
            start_d = date(1990, 1, 1) if is_gee_ready() else date(2000, 2, 18)
            is_expansion_change = True
        elif any(k in norm_q for k in ("ledenik", "glacier", "pasterz", "aral")):
            start_d = date(1985, 1, 1)
        else:
            start_d = date(2018, 1, 1)
        end_d = today_d
        event_d = today_d
        interval = "Letno"

    # Index detection
    if "ndsi" in norm_q or any(
        k in norm_q
        for k in (
            "sneg",
            "snez",
            "ledenik",
            "leden",
            "ledu",
            "leda",
            "ledom",
            "snow",
            "glacier",
            "ice sheet",
            "ice cap",
            "sea ice",
            "grenland",
            "greenland",
            "antarktik",
            "antarctic",
        )
    ):
        index_name = "NDSI"
    elif "lst" in norm_q or any(k in norm_q for k in ("temperat", "vrocin", "toplot", "thermal", "heat island")):
        index_name = "LST"
    elif "mndwi" in norm_q:
        index_name = "MNDWI"
    elif "ndwi" in norm_q or any(k in norm_q for k in ("vodn", "jezer", "water", "lake", "river", "reka")):
        index_name = "NDWI"
    elif "ndbi" in norm_q or any(
        k in norm_q
        for k in ("pozidav", "urban", "mesto", "city", "built", "tovarn", "factory", "starbase", "gradnj", "gigafactory", "objekt")
    ):
        index_name = "NDBI"
    elif "nbr" in norm_q or is_fire:
        index_name = "NBR"
    elif "vv" in norm_q or "sar" in norm_q or "radar" in norm_q or is_flood:
        index_name = "VV"
    else:
        index_name = "NDVI"

    if is_gnss:
        task_type = "gnss_plan"
        sensor = SENSOR_S2
        radius_m = 2500
        resolution_m = 10
        expl_sl = (
            f"Zaznano načrtovanje GNSS izmere za stojišče {place_name} na datum {event_d.isoformat()} "
            f"(GPS + Galileo + GLONASS, PDOP/HDOP/VDOP in 360° maska ovir iz Copernicus DEM 30 m + Sentinel-2 10 m)."
        )
        expl_en = (
            f"Detected GNSS mission planning for station {place_name} on {event_d.isoformat()} "
            f"(GPS + Galileo + GLONASS, PDOP/HDOP/VDOP, and 360° obstruction mask from Copernicus DEM 30 m + Sentinel-2 10 m)."
        )
    elif is_dem:
        task_type = "terrain_dem"
        sensor = SENSOR_S2
        radius_m = 4000
        resolution_m = 30
        expl_sl = (
            f"Zaznana analiza reliefa Copernicus DEM 30 m za območje {place_name} "
            f"(nadmorska višina, naklon [°], ekspozicija [°], senčenje ter višinski profil)."
        )
        expl_en = (
            f"Detected Copernicus DEM 30 m terrain analysis for {place_name} "
            f"(elevation, slope [°], aspect [°], hillshade, and elevation profile)."
        )
    elif is_flood:
        task_type = "disaster_flood"
        sensor = SENSOR_S1
        radius_m = 6000 if place_name == "Celje" else 5000
        resolution_m = 20
        expl_sl = (
            f"Zaznana analiza poplav za območje {place_name} (datum dogodka {event_d.isoformat()}). "
            f"Izbran je radarski senzor Sentinel-1 SAR RTC (prodira skozi oblake) za ločitev stalnih voda od novo poplavljenih površin."
        )
        expl_en = (
            f"Detected flood assessment for {place_name} (event date {event_d.isoformat()}). "
            f"Selected all-weather Sentinel-1 SAR RTC radar to separate permanent water from newly flooded land."
        )
    elif is_fire:
        task_type = "disaster_fire"
        sensor = SENSOR_LANDSAT if event_d < date(2016, 1, 1) else SENSOR_S2
        radius_m = 6000 if place_name == "Kras" else 5000
        resolution_m = 30 if sensor == SENSOR_LANDSAT else 20
        expl_sl = (
            f"Zaznana analiza požarišča za območje {place_name} ({event_d.isoformat()}). "
            f"Izračun razlike dNBR (NBR_pred − NBR_po) in klasifikacija po USGS lestvici stopnje poškodovanosti."
        )
        expl_en = (
            f"Detected wildfire burn severity analysis for {place_name} ({event_d.isoformat()}). "
            f"Computing cloud-masked dNBR (NBR_pre − NBR_post) classified by official USGS Fire Severity levels."
        )
    elif is_forest:
        task_type = "disaster_forest"
        sensor = SENSOR_LANDSAT if event_d < date(2016, 1, 1) else SENSOR_S2
        radius_m = 5000
        resolution_m = 30 if sensor == SENSOR_LANDSAT else 20
        expl_sl = (
            f"Zaznana analiza izgube vegetacije / gozda za območje {place_name} ({event_d.isoformat()}). "
            f"Izračun ΔNDVI (NDVI_po − NDVI_pred) za kartiranje vetroloma, poseka ali suše."
        )
        expl_en = (
            f"Detected forest/vegetation disturbance analysis for {place_name} ({event_d.isoformat()}). "
            f"Computing cloud-masked ΔNDVI (NDVI_post − NDVI_pre) for windthrow, clearcut, or drought mapping."
        )
    elif is_composite:
        task_type = "cloud_free_composite"
        sensor = SENSOR_LANDSAT if start_d < date(2016, 1, 1) else SENSOR_S2
        radius_m = 4000
        resolution_m = 30 if sensor == SENSOR_LANDSAT else 10
        expl_sl = (
            f"Izdelava brezoblačnega medianega mozaika ({index_name} / RGB) za območje {place_name} "
            f"v obdobju {start_d.isoformat()} – {end_d.isoformat()}."
        )
        expl_en = (
            f"Building a cloud-free temporal median composite ({index_name} / RGB) for {place_name} "
            f"over {start_d.isoformat()} – {end_d.isoformat()}."
        )
    elif is_change:
        task_type = "change_comparison"
        sensor = SENSOR_LANDSAT if start_d < date(2016, 1, 1) else (SENSOR_S1 if index_name == "VV" else SENSOR_S2)
        radius_m = 3500
        resolution_m = 30 if sensor == SENSOR_LANDSAT else 10
        expl_sl = (
            f"Interaktivna primerjava Prej / Potem ({index_name}) z zoomabilno zaveso in Δ statistiko "
            f"za {place_name} ({start_d.isoformat()} – {end_d.isoformat()})."
        )
        expl_en = (
            f"Interactive Before / After comparison ({index_name}) with zoomable swipe map and Δ statistics "
            f"for {place_name} ({start_d.isoformat()} – {end_d.isoformat()})."
        )
    elif is_ts:
        task_type = "time_series_and_comparison" if is_expansion_change else "time_series"
        sensor = SENSOR_LANDSAT if start_d < date(2016, 1, 1) else (SENSOR_S1 if index_name == "VV" else SENSOR_S2)
        radius_m = 3500
        resolution_m = 30 if sensor == SENSOR_LANDSAT else 10
        expl_sl = (
            f"Zaznana večletna časovna vrsta ({index_name}) + interaktivna vizualna primerjava Prej / Potem (RGB in {index_name}) "
            f"za {place_name} ({start_d.isoformat()} – {end_d.isoformat()}). Senzor: {sensor}, vzorčenje: {interval}."
            if is_expansion_change
            else f"Zaznana večletna časovna vrsta indeksa {index_name} za {place_name} ({start_d.isoformat()} – {end_d.isoformat()}). "
            f"Senzor: {sensor}, vzorčenje: {interval} (z izločanjem delnih posnetkov < 90 % AOI)."
        )
        expl_en = (
            f"Detected multi-year {index_name} time series + interactive Before / After visual comparison (RGB & {index_name}) "
            f"for {place_name} ({start_d.isoformat()} – {end_d.isoformat()}). Sensor: {sensor}, sampling: {interval}."
            if is_expansion_change
            else f"Detected multi-temporal {index_name} time series for {place_name} ({start_d.isoformat()} – {end_d.isoformat()}). "
            f"Sensor: {sensor}, sampling: {interval} (excluding partial swaths < 90% AOI)."
        )
    elif any(k in norm_q for k in ("rgb", "naravn", "true color", "slik", "posnetek")) and not any(
        k in norm_q for k in ("ndvi", "ndwi", "mndwi", "ndbi", "nbr", "ndsi", "lst", "indeks", "vegetacij", "sneg", "temperat")
    ):
        task_type = "scene_rgb"
        sensor = SENSOR_LANDSAT if start_d < date(2016, 1, 1) else SENSOR_S2
        radius_m = 3500
        resolution_m = 30 if sensor == SENSOR_LANDSAT else 10
        expl_sl = (
            f"Prenos najčistejšega satelitskega posnetka v naravnih barvah (RGB) za {place_name} "
            f"({start_d.isoformat()} – {end_d.isoformat()}) s samodejnim mozaiciranjem ploščic."
        )
        expl_en = (
            f"Streaming the clearest True Color RGB satellite scene for {place_name} "
            f"({start_d.isoformat()} – {end_d.isoformat()}) with automatic same-day tile mosaicking."
        )
    else:
        task_type = "spectral_index"
        sensor = SENSOR_LANDSAT if (start_d < date(2016, 1, 1) or index_name == "LST") else (SENSOR_S1 if index_name == "VV" else SENSOR_S2)
        radius_m = 3500
        resolution_m = 30 if sensor == SENSOR_LANDSAT else 10
        expl_sl = (
            f"Izračun spektralnega indeksa {index_name} za območje {place_name} "
            f"({start_d.isoformat()} – {end_d.isoformat()}) z oblačnim maskiranjem in točno metrično statistiko."
        )
        expl_en = (
            f"Computing cloud-masked {index_name} spectral index for {place_name} "
            f"({start_d.isoformat()} – {end_d.isoformat()}) with exact metric area statistics."
        )

    # Explicit radius override if user wrote e.g. "5 km" or "3000 m"
    km_m = re.search(r"\b(\d+(?:[.,]\d+)?)\s*km\b", norm_q)
    m_m = re.search(r"\b(\d{3,5})\s*m\b", norm_q)
    if km_m:
        radius_m = int(round(float(km_m.group(1).replace(",", ".")) * 1000.0))
    elif m_m:
        radius_m = int(m_m.group(1))

    return validate_and_normalize_plan(
        {
            "place_name": place_name,
            "lat": lm_lat,
            "lon": lm_lon,
            "radius_m": radius_m,
            "sensor": sensor,
            "task_type": task_type,
            "include_comparison": bool(task_type == "time_series_and_comparison" or (task_type == "time_series" and is_expansion_change)),
            "index_name": index_name,
            "start_date": start_d.isoformat(),
            "end_date": end_d.isoformat(),
            "event_date": event_d.isoformat(),
            "interval": interval,
            "resolution_m": resolution_m,
            "explanation_sl": expl_sl,
            "explanation_en": expl_en,
        },
        engine="local",
        query=query,
    )


def parse_eo_request(
    query: str,
    *,
    api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
) -> dict[str, Any]:
    """Parse a natural-language EO query using the selected Gemini model or smart local fallback.

    If the selected model returns HTTP 404/400 or fails, gracefully cascades through
    ``gemini-3.5-flash`` -> ``gemini-2.5-flash`` -> built-in offline local parser,
    recording which model actually responded.
    """
    resolved_key, _source = get_active_gemini_api_key(api_key)
    req_model = str(model or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    if req_model.startswith("models/"):
        req_model = req_model[len("models/") :]
    if req_model == "custom" or not req_model:
        req_model = DEFAULT_GEMINI_MODEL

    if resolved_key:
        candidates: list[str] = [req_model]
        for fb in FALLBACK_GEMINI_MODELS:
            if fb not in candidates:
                candidates.append(fb)

        first_status: int | None = None
        for idx, cand_model in enumerate(candidates):
            try:
                plan = parse_eo_request_gemini(query, api_key=resolved_key, model=cand_model)
                if idx == 0:
                    plan["fallback_note_sl"] = ""
                    plan["fallback_note_en"] = ""
                else:
                    code_txt = f" (HTTP {first_status})" if first_status else ""
                    plan["fallback_note_sl"] = (
                        f"Model `{req_model}` ni bil dosegljiv{code_txt}; uspešen samodejni preklop na `{cand_model}`."
                    )
                    plan["fallback_note_en"] = (
                        f"Model `{req_model}` unavailable{code_txt}; automatically responded via `{cand_model}`."
                    )
                return plan
            except Exception as exc:
                if idx == 0:
                    first_status = getattr(getattr(exc, "response", None), "status_code", None)
                continue

        plan_loc = parse_eo_request_local(query)
        code_txt = f" (HTTP {first_status})" if first_status else ""
        plan_loc["fallback_note_sl"] = (
            f"Gemini API (`{req_model}` in rezervni modeli) trenutno ni dosegljiv{code_txt}; "
            f"uporabljen je bil vgrajeni lokalni pametni parser."
        )
        plan_loc["fallback_note_en"] = (
            f"Gemini API (`{req_model}` and fallback models) unavailable{code_txt}; "
            f"used built-in smart local parser."
        )
        return plan_loc

    plan_loc = parse_eo_request_local(query)
    plan_loc["fallback_note_sl"] = ""
    plan_loc["fallback_note_en"] = ""
    return plan_loc


# ---------------------------------------------------------------------------
# Geodetic Execution Engine & Technical Report Summary
# ---------------------------------------------------------------------------
def _default_geocode_place(place_name: str) -> tuple[float, float, str] | None:
    norm_q = _normalize_ascii(place_name)
    for stem, canonical, lat, lon in _SLOVENIAN_PLACE_STEMS:
        if stem in norm_q or _normalize_ascii(canonical) == norm_q:
            return lat, lon, f"{canonical}, Slovenija"
    return None


def reconcile_executed_metadata(
    plan: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    """Overwrite planned sensor/date/scale/area metadata with strict ground truth from executed frames.

    Prevents hallucinations such as reporting planned ``MODIS (500 m)`` for a ``1990–2025`` run
    that actually executed on ``Landsat-5/7 (GEE)`` + ``Landsat-8/9 (GEE)``.
    """
    frames = [f for f in (result.get("frames") or []) if isinstance(f, dict)]
    used_sensors: list[str] = list(result.get("actual_sensors") or [])
    if not used_sensors and frames:
        used_sensors = sorted(
            {
                str(f.get("platform") or f.get("sensor_family") or "").strip()
                for f in frames
                if (f.get("platform") or f.get("sensor_family"))
            }
        )
    if not used_sensors and isinstance(result.get("ts_df"), pd.DataFrame) and not result["ts_df"].empty:
        tdf = result["ts_df"]
        if "platform" in tdf.columns:
            used_sensors = sorted({str(v).strip() for v in tdf["platform"].dropna().tolist() if str(v).strip()})
        elif "sensor_family" in tdf.columns:
            used_sensors = sorted({str(v).strip() for v in tdf["sensor_family"].dropna().tolist() if str(v).strip()})

    used_start = str(result.get("actual_start_date") or "").strip()
    used_end = str(result.get("actual_end_date") or "").strip()
    if frames:
        if not used_start:
            used_start = str(frames[0].get("date") or "").strip()
        if not used_end:
            used_end = str(frames[-1].get("date") or "").strip()
    elif isinstance(result.get("ts_df"), pd.DataFrame) and not result["ts_df"].empty and "date_str" in result["ts_df"].columns:
        if not used_start:
            used_start = str(result["ts_df"]["date_str"].iloc[0]).strip()
        if not used_end:
            used_end = str(result["ts_df"]["date_str"].iloc[-1]).strip()

    used_scale_m = result.get("actual_resolution_m") or result.get("reduce_scale_m")
    if used_scale_m is None and frames:
        res_vals = [f.get("resolution_m") for f in frames if f.get("resolution_m")]
        if res_vals:
            used_scale_m = int(round(float(res_vals[-1])))
    if used_scale_m is None:
        used_scale_m = plan.get("resolution_m", 10)
    used_scale_m = int(round(float(used_scale_m)))

    used_aoi_km2 = result.get("actual_aoi_area_km2")
    if not used_aoi_km2:
        cs = result.get("change_summary") or {}
        if isinstance(cs, dict) and float(cs.get("total_valid_km2") or 0.0) > 0.0:
            used_aoi_km2 = round(float(cs["total_valid_km2"]), 1)
    if not used_aoi_km2:
        bb = result.get("bbox_4326")
        if isinstance(bb, (list, tuple)) and len(bb) == 4:
            min_lon, min_lat, max_lon, max_lat = [float(v) for v in bb]
            c_lat = 0.5 * (min_lat + max_lat)
            h_km = abs(max_lat - min_lat) * 111.32
            w_km = abs(max_lon - min_lon) * 111.32 * max(0.12, float(np.cos(np.radians(c_lat))))
            used_aoi_km2 = round(max(1.0, h_km * w_km), 1)
        else:
            rad_m = float(plan.get("radius_m") or 0.0)
            if rad_m > 0.0:
                used_aoi_km2 = round(((2.0 * rad_m) ** 2) / 1e6, 1)

    # Strictly overwrite planned fields with executed ground truth
    if used_sensors:
        result["actual_sensors"] = list(used_sensors)
        plan["sensors"] = list(used_sensors)
        plan["sensor_display"] = " + ".join(used_sensors)
        low_s = " ".join(used_sensors).lower()
        if "modis" not in low_s:
            if "sentinel-2" in low_s and "landsat" in low_s:
                plan["sensor"] = SENSOR_S2
            elif "landsat" in low_s:
                plan["sensor"] = SENSOR_LANDSAT
            elif "sentinel-2" in low_s:
                plan["sensor"] = SENSOR_S2
            elif "sentinel-1" in low_s:
                plan["sensor"] = SENSOR_S1
    if used_start:
        result["actual_start_date"] = used_start
        plan["start_date"] = used_start
    if used_end:
        result["actual_end_date"] = used_end
        plan["end_date"] = used_end
    result["actual_resolution_m"] = used_scale_m
    plan["resolution_m"] = used_scale_m
    if used_aoi_km2:
        result["actual_aoi_area_km2"] = float(used_aoi_km2)
        plan["actual_aoi_area_km2"] = float(used_aoi_km2)

    return {
        "used_sensors": used_sensors,
        "used_date_start": used_start,
        "used_date_end": used_end,
        "used_scale_m": used_scale_m,
        "actual_aoi_area_km2": float(used_aoi_km2) if used_aoi_km2 else None,
        "aoi_geometry_type": "rectangular",
    }


def build_technical_summary(
    plan: dict[str, Any],
    result: dict[str, Any],
    lang: str = "sl",
) -> str:
    """Build a crisp copy-ready geodetic technical summary for seminar/thesis reports."""
    gt = reconcile_executed_metadata(plan, result)
    crs = result.get("crs", CRS_D96TM)
    task = plan["task_type"]
    place = result.get("resolved_place", plan["place_name"])
    sensor = " + ".join(gt["used_sensors"]) if gt["used_sensors"] else plan["sensor"]
    res_m = gt["used_scale_m"] or plan["resolution_m"]
    aoi_km2 = gt.get("actual_aoi_area_km2")

    lines: list[str] = []
    if lang == "sl":
        lines.append("=== TEHNIČNI POVZETEK GEODETSKE ANALIZE (GeoSat Plan) ===")
        area_s = f", pravokotni AOI≈{aoi_km2:,.1f} km²" if aoi_km2 else f", polovična stranica={plan['radius_m']} m"
        lines.append(f"Območje (AOI): {place} (φ={result['lat']:.5f}°, λ={result['lon']:.5f}°{area_s})")
        lines.append(f"Koordinatni sistem (CRS): {crs} | Prostorska ločljivost: {res_m} m")
        lines.append(f"Senzor: {sensor} | Analiza: {task} ({plan['index_name']})")
    else:
        lines.append("=== GEODETIC TECHNICAL SUMMARY (GeoSat Plan) ===")
        area_s = f", rectangular AOI≈{aoi_km2:,.1f} km²" if aoi_km2 else f", half-width={plan['radius_m']} m"
        lines.append(f"Area of Interest (AOI): {place} (φ={result['lat']:.5f}°, λ={result['lon']:.5f}°{area_s})")
        lines.append(f"Coordinate Reference System: {crs} | Spatial Resolution: {res_m} m")
        lines.append(f"Sensor: {sensor} | Analysis: {task} ({plan['index_name']})")

    if task in ("disaster_flood", "disaster_fire", "disaster_forest"):
        dis = result["disaster_result"]
        d_sum = dis["summary"]
        if lang == "sl":
            lines.append(f"Datumi posnetkov: PRED {dis['date_pre']} -> MED/PO {dis['date_event']}")
            lines.append(f"Skupna prizadeta površina: {d_sum['affected_area_ha']:,.2f} ha ({d_sum['affected_area_km2']:.3f} km², {d_sum['affected_pct']:.2f} % AOI)")
            if task == "disaster_flood":
                lines.append(f"Stalna voda (pred poplavo): {d_sum.get('permanent_water_ha', 0.0):,.2f} ha")
        else:
            lines.append(f"Scene Dates: PRE {dis['date_pre']} -> EVENT/POST {dis['date_event']}")
            lines.append(f"Total Affected Area: {d_sum['affected_area_ha']:,.2f} ha ({d_sum['affected_area_km2']:.3f} km², {d_sum['affected_pct']:.2f}% of AOI)")
            if task == "disaster_flood":
                lines.append(f"Permanent Water (pre-flood): {d_sum.get('permanent_water_ha', 0.0):,.2f} ha")
    elif task in ("time_series", "time_series_and_comparison"):
        ts_df: pd.DataFrame = result["ts_df"]
        n_obs = len(ts_df)
        d1 = gt["used_date_start"] or (str(ts_df["date_str"].iloc[0]) if n_obs else plan["start_date"])
        d2 = gt["used_date_end"] or (str(ts_df["date_str"].iloc[-1]) if n_obs else plan["end_date"])
        mean_val = float(ts_df["mean"].mean()) if n_obs else float("nan")
        if lang == "sl":
            lines.append(f"Obdobje časovne vrste: {d1} – {d2} ({n_obs} veljavnih datumov, interval: {plan['interval']})")
            lines.append(f"Povprečna vrednost {plan['index_name']}: {mean_val:.3f}")
            if result.get("engine") == "gee":
                lines.append("Pogon obdelave: Google Earth Engine (strežniška obdelava)")
                cs = result.get("change_summary") or {}
                if cs.get("decrease_area_km2") is not None:
                    lines.append(
                        f"GEE prostorska sprememba ({cs.get('t1_date')} -> {cs.get('t2_date')}): "
                        f"upad {cs['decrease_area_km2']:,.2f} km² ({cs['decrease_area_ha']:,.0f} ha, {cs['decrease_pct']:.1f} % AOI), "
                        f"porast {cs['increase_area_km2']:,.2f} km² ({cs['increase_pct']:.1f} % AOI)"
                    )
            elif result.get("gee_fallback_note"):
                lines.append(str(result["gee_fallback_note"]))
        else:
            lines.append(f"Time Series Span: {d1} – {d2} ({n_obs} valid dates, interval: {plan['interval']})")
            lines.append(f"Mean {plan['index_name']} value: {mean_val:.3f}")
            if result.get("engine") == "gee":
                lines.append("Processing Engine: Google Earth Engine (server-side processing)")
                cs = result.get("change_summary") or {}
                if cs.get("decrease_area_km2") is not None:
                    lines.append(
                        f"GEE spatial change ({cs.get('t1_date')} -> {cs.get('t2_date')}): "
                        f"decrease {cs['decrease_area_km2']:,.2f} km² ({cs['decrease_area_ha']:,.0f} ha, {cs['decrease_pct']:.1f}% of AOI), "
                        f"increase {cs['increase_area_km2']:,.2f} km² ({cs['increase_pct']:.1f}% of AOI)"
                    )
            elif result.get("gee_fallback_note"):
                lines.append(str(result["gee_fallback_note"]))
    elif task == "spectral_index":
        st_d = result["stats"]
        latest_d = str(result.get("latest_scene_date") or result.get("date_str") or "")
        span_d = (
            f"{result.get('earliest_scene_date', '')} – {latest_d}"
            if result.get("earliest_scene_date") and result.get("earliest_scene_date") != latest_d
            else latest_d
        )
        tile_s = str(result.get("tile", "") or "").strip()
        mean_f = _sfloat(st_d.get("mean"), float("nan"))
        med_f = _sfloat(st_d.get("median"), float("nan"))
        min_f = _sfloat(st_d.get("min"), float("nan"))
        max_f = _sfloat(st_d.get("max"), float("nan"))
        ha_f = _sfloat(st_d.get("valid_area_ha"), 0.0)
        if lang == "sl":
            lines.append(f"Datum posnetka / zadnji posnetek: {span_d}" + (f" ({tile_s})" if tile_s else ""))
            lines.append(
                f"Statistika {plan['index_name']}: povprečje={mean_f:.3f}, mediana={med_f:.3f}, "
                f"min={min_f:.3f}, max={max_f:.3f}, veljavna površina={ha_f:,.2f} ha"
            )
            if isinstance(result.get("snow_stats"), dict):
                sn = result["snow_stats"]
                lines.append(
                    f"Sneg/ledeniki (NDSI): {sn.get('snow_area_ha', 0.0):,.2f} ha ({sn.get('snow_pct', 0.0):.1f} %), "
                    f"snežna meja={sn.get('snowline_min_m', '—')} m n. m."
                )
        else:
            lines.append(f"Scene Date / Latest Scene: {span_d}" + (f" ({tile_s})" if tile_s else ""))
            lines.append(
                f"{plan['index_name']} Statistics: mean={mean_f:.3f}, median={med_f:.3f}, "
                f"min={min_f:.3f}, max={max_f:.3f}, valid area={ha_f:,.2f} ha"
            )
            if isinstance(result.get("snow_stats"), dict):
                sn = result["snow_stats"]
                lines.append(
                    f"Snow/Glacier (NDSI): {sn.get('snow_area_ha', 0.0):,.2f} ha ({sn.get('snow_pct', 0.0):.1f}%), "
                    f"snowline={sn.get('snowline_min_m', '—')} m a.s.l."
                )
    elif task == "cloud_free_composite":
        cm = result.get("composite_meta") or {}
        latest_c = str(result.get("latest_scene_date") or cm.get("latest_scene_date") or cm.get("date_end") or "")
        if lang == "sl":
            lines.append(
                f"Brezoblačni mediani mozaik: {cm.get('date_start', '')} – {cm.get('date_end', '')} "
                f"({cm.get('scenes_used', 0)} posnetkov, zadnji posnetek: {latest_c})"
            )
            lines.append(f"Veljavna površina: {cm.get('valid_area_ha', 0.0):,.2f} ha ({cm.get('valid_pct', 0.0):.1f} %), med. opazovanj/px: {cm.get('median_obs_per_px', 0.0):.1f}")
        else:
            lines.append(
                f"Cloud-Free Median Composite: {cm.get('date_start', '')} – {cm.get('date_end', '')} "
                f"({cm.get('scenes_used', 0)} scenes, latest scene: {latest_c})"
            )
            lines.append(f"Valid Area: {cm.get('valid_area_ha', 0.0):,.2f} ha ({cm.get('valid_pct', 0.0):.1f}%), median obs/px: {cm.get('median_obs_per_px', 0.0):.1f}")
    elif task == "change_comparison":
        comp = result.get("comparison_result") or {}
        c_dates = comp.get("dates") or []
        csum = result.get("change_summary") or {}
        if lang == "sl":
            lines.append(f"Primerjana datuma: {c_dates[0] if c_dates else ''} -> {c_dates[-1] if c_dates else ''}")
            if csum:
                lines.append(f"Povprečna sprememba Δ{plan['index_name']}: {csum.get('mean', 0.0):+.3f} | Porast: {csum.get('pos_area_ha', 0.0):,.2f} ha | Upad: {csum.get('neg_area_ha', 0.0):,.2f} ha")
        else:
            lines.append(f"Compared Dates: {c_dates[0] if c_dates else ''} -> {c_dates[-1] if c_dates else ''}")
            if csum:
                lines.append(f"Mean Δ{plan['index_name']}: {csum.get('mean', 0.0):+.3f} | Increase: {csum.get('pos_area_ha', 0.0):,.2f} ha | Decrease: {csum.get('neg_area_ha', 0.0):,.2f} ha")
    elif task == "terrain_dem":
        ds = result.get("dem_stats") or {}
        if lang == "sl":
            lines.append(
                f"Copernicus DEM 30 m: višina min={ds.get('min_h', 0):.1f} m, povprečje={ds.get('mean_h', 0):.1f} m, max={ds.get('max_h', 0):.1f} m (razpon {ds.get('relief_diff_m', 0):.1f} m)"
            )
            lines.append(
                f"Naklon terena: povprečje={ds.get('mean_slope_deg', 0):.2f}°, max={ds.get('max_slope_deg', 0):.2f}° | Strmo >20°: {ds.get('steep_20_ha', 0):,.2f} ha ({ds.get('steep_20_pct', 0):.1f} %)"
            )
        else:
            lines.append(
                f"Copernicus DEM 30 m: elevation min={ds.get('min_h', 0):.1f} m, mean={ds.get('mean_h', 0):.1f} m, max={ds.get('max_h', 0):.1f} m (relief {ds.get('relief_diff_m', 0):.1f} m)"
            )
            lines.append(
                f"Terrain Slope: mean={ds.get('mean_slope_deg', 0):.2f}°, max={ds.get('max_slope_deg', 0):.2f}° | Steep >20°: {ds.get('steep_20_ha', 0):,.2f} ha ({ds.get('steep_20_pct', 0):.1f}%)"
            )
    elif task == "gnss_plan":
        g_res = result.get("gnss_result") or {}
        gs = g_res.get("summary") or {}
        ep_m = g_res.get("ephemeris_meta") or {}
        kp_i = g_res.get("kp_info") or {}
        strat = g_res.get("strategy") or gs.get("strategy") or {}
        photo_obs = g_res.get("photo_obstruction") or {}
        consts_s = " + ".join(g_res.get("constellations") or list(GNSS_CONSTELLATIONS))
        top_w = gs.get("top_windows") or []
        wins = (
            ", ".join(f"{w['start_time']}–{w['end_time']} (PDOP {w['mean_pdop']:.2f})" for w in top_w[:3])
            if top_w
            else (", ".join(gs.get("optimal_windows") or []) or "—")
        )
        if lang == "sl":
            lines.append(f"Datum načrtovanja GNSS: {g_res.get('plan_date', plan.get('event_date', ''))} ({consts_s})")
            lines.append(
                f"Vir efemerid: {ep_m.get('source_name', 'CelesTrak / NORAD TLE (SGP4)')} | Epoha: {ep_m.get('ephemeris_epoch_utc', '')}"
            )
            lines.append(
                f"Povprečno vidni sateliti (z ovirami / odprto): {gs.get('avg_vis_real', 0):.1f} / {gs.get('avg_vis_open', 0):.1f} | "
                f"Min/Povp. PDOP: {gs.get('min_pdop_real', 0):.2f} / {gs.get('mean_pdop_real', 0):.2f} | "
                f"Odprto nebo (SVF): {gs.get('svf_pct', 0):.1f} %"
            )
            if kp_i:
                lines.append(f"Ionosfera (NOAA Kp): Kp = {kp_i.get('kp', 2.0)} ({kp_i.get('label_sl', '')})")
            if strat:
                lines.append(
                    f"Ocena stojišča: {strat.get('site_score', 0)}/100 | Večpotnost (multipath): {strat.get('multipath_risk_sl', 'Nizko')} | "
                    f"Priporočena metoda: {strat.get('recommended_method_sl', '')} — {strat.get('recommended_duration_sl', '')}"
                )
            lines.append(f"Top 3 optimalna okna izmere: {wins}")
            if isinstance(photo_obs, dict) and photo_obs.get("available"):
                lines.append(
                    f"Analiza terenske fotografije: ocenjeno odprto nebo {photo_obs.get('estimated_sky_openness_pct')} %, "
                    f"lokalna maska ~{photo_obs.get('estimated_local_mask_deg')}°, "
                    f"večpotnost {photo_obs.get('multipath_risk')}. {photo_obs.get('affected_sector_note', '')}"
                )
        else:
            lines.append(f"GNSS Planning Date: {g_res.get('plan_date', plan.get('event_date', ''))} ({consts_s})")
            lines.append(
                f"Ephemeris Source: {ep_m.get('source_name_en', 'CelesTrak / NORAD TLE (SGP4)')} | Epoch: {ep_m.get('ephemeris_epoch_utc', '')}"
            )
            lines.append(
                f"Avg Visible Satellites (Real / Open Sky): {gs.get('avg_vis_real', 0):.1f} / {gs.get('avg_vis_open', 0):.1f} | "
                f"Min/Mean PDOP: {gs.get('min_pdop_real', 0):.2f} / {gs.get('mean_pdop_real', 0):.2f} | "
                f"Sky View Factor (SVF): {gs.get('svf_pct', 0):.1f}%"
            )
            if kp_i:
                lines.append(f"Ionosphere (NOAA Kp): Kp = {kp_i.get('kp', 2.0)} ({kp_i.get('label_en', '')})")
            if strat:
                lines.append(
                    f"Site Score: {strat.get('site_score', 0)}/100 | Multipath Risk: {strat.get('multipath_risk_en', 'Low')} | "
                    f"Recommended Method: {strat.get('recommended_method_en', '')} — {strat.get('recommended_duration_en', '')}"
                )
            lines.append(f"Top 3 Optimal Survey Windows: {wins}")
            if isinstance(photo_obs, dict) and photo_obs.get("available"):
                lines.append(
                    f"Field Photo Vision Analysis: estimated sky openness {photo_obs.get('estimated_sky_openness_pct')}%, "
                    f"local mask ~{photo_obs.get('estimated_local_mask_deg')}°, "
                    f"multipath {photo_obs.get('multipath_risk')}. {photo_obs.get('affected_sector_note', '')}"
                )
    elif task == "gnss_ephemeris_download":
        er = result.get("ephemeris_result") or {}
        s_d = er.get("start_date", "")
        e_d = er.get("end_date", "")
        prods_s = ", ".join(er.get("product_types") or [])
        acs_s = ", ".join(er.get("analysis_centers") or [])
        has_eom_l = bool(er.get("include_eom") or ("EOM" in (er.get("product_types") or [])))
        eom_step_val = int(er.get("eom_step_seconds") or 300)
        if lang == "sl":
            lines.append(f"Prenos / preverjanje GNSS efemerid: {s_d} .. {e_d} ({er.get('calendar_span', '')})")
            eom_part = f" | Korak EOM (ITRF→ICRF): {eom_step_val} s" if has_eom_l else ""
            lines.append(f"Zahtevani produkti: {prods_s} | Analizni centri: {acs_s} | ANTEX (igs20.atx): {'Da' if er.get('include_antex') else 'Ne'}{eom_part}")
            lines.append(
                f"Zakasnitve objave: BRDC 2–4 h | Ultra-Rapid (ULT) 3–9 h | Rapid (RAP) 17–41 h | Final (FIN) 12–18 dni"
            )
            lines.append(
                f"Preneseno v ZIP: {er.get('n_ok', 0)} / {er.get('n_total', 0)} | Še ni objavljeno: {er.get('n_unavailable', 0)}"
            )
            if er.get("unavailable_notes_sl"):
                lines.append("Nedostopni produkti: " + "; ".join(er["unavailable_notes_sl"][:4]))
            if er.get("available_alternatives"):
                lines.append("Že dostopne hitrejše alternative: " + ", ".join(er["available_alternatives"]))
            lines.append(
                "Geodetska opomba: BRDC efemeride se nanašajo na fazni center antene (APC), precizne .SP3 pa na težišče satelita (CoM) — za primerjavo je potrebna kalibracija ANTEX (igs20.atx)."
            )
        else:
            lines.append(f"GNSS Ephemerides Check / Download: {s_d} .. {e_d} ({er.get('calendar_span', '')})")
            eom_part_e = f" | EOM Step (ITRF→ICRF): {eom_step_val} s" if has_eom_l else ""
            lines.append(f"Products: {prods_s} | Analysis Centers: {acs_s} | ANTEX (igs20.atx): {'Yes' if er.get('include_antex') else 'No'}{eom_part_e}")
            lines.append(
                "Publication Latencies: BRDC 2–4 h | Ultra-Rapid (ULT) 3–9 h | Rapid (RAP) 17–41 h | Final (FIN) 12–18 days"
            )
            lines.append(
                f"Downloaded in ZIP: {er.get('n_ok', 0)} / {er.get('n_total', 0)} | Unavailable: {er.get('n_unavailable', 0)}"
            )
            if er.get("unavailable_notes_en"):
                lines.append("Unavailable items: " + "; ".join(er["unavailable_notes_en"][:4]))
            if er.get("available_alternatives"):
                lines.append("Already-available faster tiers: " + ", ".join(er["available_alternatives"]))
            lines.append(
                "Geodetic note: Broadcast (BRDC) orbits refer to the satellite Antenna Phase Center (APC), whereas precise (.SP3) orbits refer to the Center of Mass (CoM) — ANTEX (igs20.atx) is required when comparing them."
            )
    else:
        latest_r = str(result.get("latest_scene_date") or result.get("date_str") or "")
        span_r = (
            f"{result.get('earliest_scene_date', '')} – {latest_r}"
            if result.get("earliest_scene_date") and result.get("earliest_scene_date") != latest_r
            else latest_r
        )
        tile_r = str(result.get("tile", "") or "").strip()
        if lang == "sl":
            lines.append(f"Datum posnetka / zadnji posnetek: {span_r}" + (f" ({tile_r})" if tile_r else ""))
        else:
            lines.append(f"Scene Date / Latest Scene: {span_r}" + (f" ({tile_r})" if tile_r else ""))

    if result.get("engine") == "gee":
        lines.append(
            "Vir podatkov: USGS / Copernicus (Google Earth Engine)"
            if lang == "sl"
            else "Data Source: USGS / Copernicus (Google Earth Engine)"
        )
    else:
        lines.append(
            "Vir podatkov: Copernicus / USGS (Microsoft Planetary Computer STAC)"
            if lang == "sl"
            else "Data Source: Copernicus / USGS (Microsoft Planetary Computer STAC)"
        )
    return "\n".join(lines)


def _sfloat(val: Any, default: float = 0.0) -> float:
    """Safely convert any value (including ``None`` or ``NaN``) to a finite ``float``."""
    if val is None:
        return float(default)
    try:
        out = float(val)
        return out if np.isfinite(out) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _sint(val: Any, default: int = 0) -> int:
    """Safely convert any value (including ``None``) to an ``int``."""
    if val is None:
        return int(default)
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return int(default)


def build_analysis_context_dict(
    plan: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    """Extract a clean, JSON-serializable structured summary of any executed EO/geodetic analysis for chat memory."""
    gt = reconcile_executed_metadata(plan, result)
    kind = str(result.get("kind", ""))
    used_sensors = list(gt["used_sensors"] or [str(plan.get("sensor", SENSOR_S2))])
    ctx: dict[str, Any] = {
        "kind": kind,
        "engine": str(result.get("engine") or "stac"),
        "place_name": str(plan.get("place_name", "")),
        "resolved_place": str(result.get("resolved_place", plan.get("place_name", ""))),
        "lat": round(_sfloat(result.get("lat"), 0.0), 5),
        "lon": round(_sfloat(result.get("lon"), 0.0), 5),
        "radius_m": _sint(plan.get("radius_m"), 4000),
        "aoi_geometry_type": "rectangular",
        "actual_aoi_area_km2": gt.get("actual_aoi_area_km2"),
        "crs": str(result.get("crs", CRS_D96TM)),
        "sensor": " + ".join(used_sensors),
        "sensors": used_sensors,
        "used_sensors": used_sensors,
        "fusion_mode": str(plan.get("fusion_mode") or FUSION_SINGLE),
        "fusion_rationale_sl": str(plan.get("fusion_rationale_sl") or ""),
        "fusion_rationale_en": str(plan.get("fusion_rationale_en") or ""),
        "resolution_m": _sint(gt.get("used_scale_m"), _sint(plan.get("resolution_m"), 10)),
        "used_scale_m": _sint(gt.get("used_scale_m"), _sint(plan.get("resolution_m"), 10)),
        "task_type": str(plan.get("task_type", "")),
        "index_name": str(plan.get("index_name", "")),
        "verified_index_formula": (
            f"{str(plan.get('index_name', '')).strip().upper()} = "
            f"{SPECTRAL_INDICES_META[str(plan.get('index_name', '')).strip().upper()]['formula']}"
            if str(plan.get("index_name", "")).strip().upper() in SPECTRAL_INDICES_META
            else ""
        ),
        "start_date": str(gt.get("used_date_start") or plan.get("start_date", "")),
        "end_date": str(gt.get("used_date_end") or plan.get("end_date", "")),
        "used_date_start": str(gt.get("used_date_start") or plan.get("start_date", "")),
        "used_date_end": str(gt.get("used_date_end") or plan.get("end_date", "")),
        "event_date": str(plan.get("event_date", "")),
        "technical_summary": str(result.get("technical_summary", "")),
    }
    if isinstance(result.get("synergy_metrics"), dict) and result["synergy_metrics"]:
        clean_syn = {k: v for k, v in result["synergy_metrics"].items() if k != "gee_project_id"}
        ctx["synergy_metrics"] = clean_syn

    if kind == "disaster" and isinstance(result.get("disaster_result"), dict):
        dis = result["disaster_result"]
        d_sum = dis.get("summary") or {}
        bdf = dis.get("breakdown_df")
        breakdown_rows: list[dict[str, Any]] = []
        if isinstance(bdf, pd.DataFrame) and not bdf.empty:
            for _, row in bdf.iterrows():
                breakdown_rows.append(
                    {
                        "class_label": str(row.get("class_label", "")),
                        "area_ha": round(_sfloat(row.get("area_ha"), 0.0), 2),
                        "area_km2": round(_sfloat(row.get("area_km2"), 0.0), 3),
                        "pct": round(_sfloat(row.get("pct"), 0.0), 2),
                    }
                )
        ctx.update(
            {
                "disaster_type": str(dis.get("disaster_type", "")),
                "date_pre": str(dis.get("date_pre", "")),
                "date_event": str(dis.get("date_event", "")),
                "affected_area_ha": round(_sfloat(d_sum.get("affected_area_ha"), 0.0), 2),
                "affected_area_km2": round(_sfloat(d_sum.get("affected_area_km2"), 0.0), 3),
                "affected_pct": round(_sfloat(d_sum.get("affected_pct"), 0.0), 2),
                "permanent_water_ha": round(_sfloat(d_sum.get("permanent_water_ha"), 0.0), 2),
                "mean_dnbr": d_sum.get("mean_dnbr"),
                "mean_dndvi": d_sum.get("mean_dndvi"),
                "severity_breakdown": breakdown_rows,
            }
        )
    elif kind == "spectral_index" and isinstance(result.get("stats"), dict):
        st_d = result["stats"]
        ctx.update(
            {
                "date_str": str(result.get("latest_scene_date") or result.get("date_str") or ""),
                "latest_scene_date": str(result.get("latest_scene_date") or result.get("date_str") or ""),
                "earliest_scene_date": str(result.get("earliest_scene_date") or ""),
                "tile": str(result.get("tile", "")),
                "stats": {
                    "min": round(_sfloat(st_d.get("min"), 0.0), 4),
                    "max": round(_sfloat(st_d.get("max"), 0.0), 4),
                    "mean": round(_sfloat(st_d.get("mean"), 0.0), 4),
                    "median": round(_sfloat(st_d.get("median"), 0.0), 4),
                    "std": round(_sfloat(st_d.get("std"), 0.0), 4),
                    "valid_area_ha": round(_sfloat(st_d.get("valid_area_ha"), 0.0), 2),
                    "valid_pct": round(_sfloat(st_d.get("valid_pct"), 0.0), 2),
                },
            }
        )
        if isinstance(result.get("snow_stats"), dict):
            ctx["snow_stats"] = result["snow_stats"]
    elif kind == "scene_rgb":
        ctx.update(
            {
                "date_str": str(result.get("latest_scene_date") or result.get("date_str") or ""),
                "latest_scene_date": str(result.get("latest_scene_date") or result.get("date_str") or ""),
                "earliest_scene_date": str(result.get("earliest_scene_date") or ""),
                "tile": str(result.get("tile", "")),
            }
        )
    elif kind == "cloud_free_composite":
        cm_ctx = dict(result.get("composite_meta") or {})
        if result.get("latest_scene_date"):
            cm_ctx.setdefault("latest_scene_date", str(result["latest_scene_date"]))
        ctx["composite_meta"] = cm_ctx
        ctx["latest_scene_date"] = str(result.get("latest_scene_date") or cm_ctx.get("latest_scene_date") or "")
        ctx["earliest_scene_date"] = str(result.get("earliest_scene_date") or cm_ctx.get("date_start") or "")
    elif kind == "change_comparison":
        comp = result.get("comparison_result") or {}
        ctx.update(
            {
                "dates": list(comp.get("dates") or []),
                "layer_mode": str(comp.get("layer_mode", "")),
                "replacements": list(comp.get("replacements") or []),
                "change_summary": dict(result.get("change_summary") or {}),
            }
        )
    elif kind == "terrain_dem":
        ctx["dem_stats"] = dict(result.get("dem_stats") or {})
    elif kind == "gnss_plan":
        g_res = result.get("gnss_result") or {}
        g_sum = dict(g_res.get("summary") or {})
        for k, v in list(g_sum.items()):
            if isinstance(v, float) and not np.isfinite(v):
                g_sum[k] = None
        ep_m = dict(g_res.get("ephemeris_meta") or {})
        kp_i = dict(g_res.get("kp_info") or {})
        strat = dict(g_res.get("strategy") or g_sum.get("strategy") or {})
        g_lat = float(g_res.get("lat", result.get("lat", 46.0569)))
        g_lon = float(g_res.get("lon", result.get("lon", 14.5058)))
        coords_all = convert_from_wgs84_all(g_lat, g_lon)

        # Compute 8-compass-sector peak obstruction angles from 360-deg horizon profile
        horizon_sectors: list[dict[str, Any]] = []
        raw_hor = g_res.get("horizon_profile_deg")
        if raw_hor is not None:
            try:
                h_arr = np.asarray(raw_hor, dtype=float).ravel()
                if h_arr.size >= 8:
                    sector_defs = [
                        ("N (S)", 337.5, 22.5),
                        ("NE (SV)", 22.5, 67.5),
                        ("E (V)", 67.5, 112.5),
                        ("SE (JV)", 112.5, 157.5),
                        ("S (J)", 157.5, 202.5),
                        ("SW (JZ)", 202.5, 247.5),
                        ("W (Z)", 247.5, 292.5),
                        ("NW (SZ)", 292.5, 337.5),
                    ]
                    az_deg = np.linspace(0.0, 360.0, h_arr.size, endpoint=False)
                    for s_lbl, a0, a1 in sector_defs:
                        mask = (az_deg >= a0) | (az_deg < a1) if a0 > a1 else (az_deg >= a0) & (az_deg < a1)
                        vals = h_arr[mask]
                        vals = vals[np.isfinite(vals)]
                        if vals.size > 0:
                            horizon_sectors.append(
                                {
                                    "sector": s_lbl,
                                    "peak_deg": round(float(np.max(vals)), 1),
                                    "mean_deg": round(float(np.mean(vals)), 1),
                                }
                            )
                    horizon_sectors.sort(key=lambda x: x["peak_deg"], reverse=True)
            except Exception:
                horizon_sectors = []

        os_inf_ctx = g_res.get("open_sky_info") if isinstance(g_res.get("open_sky_info"), dict) else {}
        sug_pt = (
            os_inf_ctx.get("nearest_open_point")
            or g_res.get("suggested_open_point")
            or g_sum.get("suggested_open_point")
        )
        compact_sug: dict[str, Any] | None = None
        if isinstance(sug_pt, dict) and sug_pt.get("lat") is not None and sug_pt.get("lon") is not None:
            _s_lat = round(float(sug_pt["lat"]), 6)
            _s_lon = round(float(sug_pt["lon"]), 6)
            _s_all = convert_from_wgs84_all(_s_lat, _s_lon)
            _s_dist = round(float(sug_pt.get("dist_m", sug_pt.get("distance_m", 0.0))), 1)
            _s_az = round(float(sug_pt.get("az_deg", sug_pt.get("azimuth_deg", 0.0))), 0)
            _s_svf = round(float(sug_pt.get("svf_pct", sug_pt.get("target_svf_pct", 0.0))), 1)
            compact_sug = {
                "lat": _s_lat,
                "lon": _s_lon,
                "d96_e": round(float(_s_all["d96_e"]), 2) if _s_all.get("d96_e") is not None else None,
                "d96_n": round(float(_s_all["d96_n"]), 2) if _s_all.get("d96_n") is not None else None,
                "distance_m": _s_dist,
                "azimuth_deg": _s_az,
                "svf_pct": _s_svf,
                "target_svf_pct": _s_svf,
            }

        photo_obs = g_res.get("photo_obstruction")
        compact_photo = (
            {
                "available": bool(photo_obs.get("available")),
                "compass_dir": str(photo_obs.get("compass_dir") or "unknown"),
                "estimated_sky_openness_pct": photo_obs.get("estimated_sky_openness_pct"),
                "estimated_local_mask_deg": photo_obs.get("estimated_local_mask_deg"),
                "obstruction_types": list(photo_obs.get("obstruction_types") or []),
                "multipath_risk": str(photo_obs.get("multipath_risk") or ""),
                "affected_sector_note": str(photo_obs.get("affected_sector_note") or ""),
                "field_setup_tips": str(photo_obs.get("field_setup_tips") or ""),
            }
            if isinstance(photo_obs, dict) and photo_obs.get("available")
            else None
        )
        _g_os = g_res.get("open_sky_info") if isinstance(g_res.get("open_sky_info"), dict) else {}
        _g_s2 = g_res.get("s2_info") if isinstance(g_res.get("s2_info"), dict) else {}
        _g_cd = g_res.get("change_detection") or _g_s2.get("change_detection")
        _lc_model = str(
            (_g_cd.get("model_caption_sl" if lang == "sl" else "model_caption_en") if isinstance(_g_cd, dict) else None)
            or _g_os.get("landcover_source")
            or _g_s2.get("landcover_source")
            or "OSM stavbe & drevesa (5 m) + ESA WorldCover 10 m + Copernicus DEM"
        ).strip()
        if _lc_model and "copernicus dem" not in _lc_model.lower():
            _lc_model = f"{_lc_model} + Copernicus DEM 30 m"
        ctx.update(
            {
                "wgs84_lat": round(g_lat, 6),
                "wgs84_lon": round(g_lon, 6),
                "d96_e": round(float(coords_all["d96_e"]), 2) if coords_all.get("d96_e") is not None else None,
                "d96_n": round(float(coords_all["d96_n"]), 2) if coords_all.get("d96_n") is not None else None,
                "station_elev_m": g_sum.get("station_elev_m"),
                "ant_height_m": float(g_res.get("ant_height_m", 2.0)),
                "obstruction_model": _lc_model,
                "change_detection": _g_cd if isinstance(_g_cd, dict) else None,
                "orbit_source": str(g_res.get("orbit_source", "")),
                "ephemeris_source": str(ep_m.get("source_name") or "CelesTrak / NORAD TLE (SGP4)"),
                "ephemeris_epoch_utc": str(ep_m.get("ephemeris_epoch_utc") or ""),
                "constellations": list(g_res.get("constellations") or list(GNSS_CONSTELLATIONS)),
                "plan_date": str(g_res.get("plan_date") or ""),
                "cutoff_deg": float(g_res.get("cutoff_deg", 15.0)),
                "kp_info": kp_i,
                "strategy": strat,
                "horizon_sectors_top": horizon_sectors[:5],
                "dist_to_building_m": g_sum.get("dist_to_building_m"),
                "dist_to_forest_m": g_sum.get("dist_to_forest_m"),
                "max_horizon_deg": g_sum.get("max_horizon_deg"),
                "pct_azimuth_above_30deg": g_sum.get("pct_azimuth_above_30deg"),
                "suggested_open_point": compact_sug,
                "photo_obstruction": compact_photo,
                "gnss_summary": g_sum,
            }
        )
    elif kind == "gnss_ephemeris_download":
        er = result.get("ephemeris_result") or {}
        ctx.update(
            {
                "ephemeris_summary": {
                    "start_date": er.get("start_date", ""),
                    "end_date": er.get("end_date", ""),
                    "calendar_span": er.get("calendar_span", ""),
                    "product_types": list(er.get("product_types") or []),
                    "analysis_centers": list(er.get("analysis_centers") or []),
                    "include_antex": bool(er.get("include_antex", False)),
                    "include_eom": bool(er.get("include_eom", False)),
                    "eom_step_seconds": int(er.get("eom_step_seconds") or 300),
                    "check_only": bool(er.get("check_only", False)),
                    "n_ok": int(er.get("n_ok", 0)),
                    "n_total": int(er.get("n_total", 0)),
                    "n_unavailable": int(er.get("n_unavailable", 0)),
                    "unavailable_notes_sl": list(er.get("unavailable_notes_sl") or [])[:6],
                    "unavailable_notes_en": list(er.get("unavailable_notes_en") or [])[:6],
                    "available_alternatives": list(er.get("available_alternatives") or []),
                    "mirrors_used": list(er.get("mirrors_used") or []),
                    "apc_com_note_sl": "BRDC efemeride se nanašajo na fazni center antene (APC), precizne .SP3 pa na težišče satelita (CoM), zato je za njihovo primerjavo potrebna datoteka ANTEX (igs20.atx).",
                    "apc_com_note_en": "Broadcast (BRDC) orbits refer to the satellite Antenna Phase Center (APC), whereas precise (.SP3) orbits refer to the Center of Mass (CoM), so ANTEX (igs20.atx) is required for orbit comparison.",
                }
            }
        )
    elif kind in ("time_series", "time_series_and_comparison") and isinstance(result.get("ts_df"), pd.DataFrame):
        ts_df: pd.DataFrame = result["ts_df"]
        excluded_dates: list[str] = list(result.get("excluded_archive_dates") or [])
        if "analysis_reliable" in ts_df.columns:
            rel_mask = ts_df["analysis_reliable"].astype(bool)
            for d_ex in ts_df.loc[~rel_mask, "date_str"].astype(str).tolist():
                if d_ex not in excluded_dates:
                    excluded_dates.append(d_ex)
            rel_df = ts_df.loc[rel_mask].reset_index(drop=True)
            if len(rel_df) < 2:
                rel_df = ts_df
        else:
            rel_df = ts_df
        excluded_dates = sorted(set(excluded_dates))
        n_obs = len(rel_df)
        vals = rel_df["mean"].to_numpy(dtype=np.float64) if n_obs else np.array([], dtype=np.float64)
        fin_vals = vals[np.isfinite(vals)]
        slope = None
        if n_obs >= 3 and fin_vals.size >= 3:
            slope = round(float(np.polyfit(np.arange(fin_vals.size, dtype=np.float64), fin_vals, 1)[0]), 5)
        ts_start_val = round(float(fin_vals[0]), 4) if fin_vals.size else None
        ts_end_val = round(float(fin_vals[-1]), 4) if fin_vals.size else None
        ts_delta = (
            round(ts_end_val - ts_start_val, 4)
            if (ts_start_val is not None and ts_end_val is not None and fin_vals.size >= 2)
            else None
        )
        n_vis_frames = len([f for f in (result.get("frames") or []) if isinstance(f, dict)])
        ctx.update(
            {
                "n_dates": int(n_obs),
                "n_timeseries_points": int(n_obs),
                "n_visual_frames": int(n_vis_frames),
                "total_visual_dates": int(len(ts_df)),
                "excluded_archive_dates": excluded_dates,
                "date_start": str(rel_df["date_str"].iloc[0]) if n_obs else str(plan.get("start_date", "")),
                "date_end": str(rel_df["date_str"].iloc[-1]) if n_obs else str(plan.get("end_date", "")),
                "interval": str(plan.get("interval", "")),
                "mean": round(float(np.nanmean(fin_vals)), 4) if fin_vals.size else None,
                "min": round(float(np.nanmin(fin_vals)), 4) if fin_vals.size else None,
                "max": round(float(np.nanmax(fin_vals)), 4) if fin_vals.size else None,
                "first_val": ts_start_val,
                "last_val": ts_end_val,
                "ts_start_val": ts_start_val,
                "ts_end_val": ts_end_val,
                "ts_delta": ts_delta,
                "delta_mean": ts_delta,
                "trend_slope_per_obs": slope,
                "has_visual_comparison": bool(result.get("comparison_rgb") or result.get("comparison_index") or n_vis_frames >= 2),
            }
        )
        cs_ts = result.get("change_summary") or {}
        if cs_ts:
            d_m = cs_ts.get("delta_mean") if cs_ts.get("delta_mean") is not None else cs_ts.get("mean")
            spatial_dm = round(_sfloat(d_m, 0.0), 4)
            ctx["spatial_delta_mean"] = spatial_dm
            if ctx.get("delta_mean") is None:
                ctx["delta_mean"] = spatial_dm
            if cs_ts.get("metric_label_sl"):
                ctx["change_metric_label_sl"] = str(cs_ts["metric_label_sl"])
                ctx["change_metric_label_en"] = str(cs_ts.get("metric_label_en", ""))
            if cs_ts.get("threshold_used") is not None:
                ctx["change_threshold_used"] = float(cs_ts["threshold_used"])
            if cs_ts.get("decrease_area_km2") is not None:
                ctx["decrease_area_km2"] = round(_sfloat(cs_ts.get("decrease_area_km2"), 0.0), 2)
                ctx["decrease_area_ha"] = round(_sfloat(cs_ts.get("decrease_area_ha"), 0.0), 1)
                ctx["decrease_pct"] = round(_sfloat(cs_ts.get("decrease_pct"), 0.0), 2)
                ctx["increase_area_km2"] = round(_sfloat(cs_ts.get("increase_area_km2"), 0.0), 2)
                ctx["increase_pct"] = round(_sfloat(cs_ts.get("increase_pct"), 0.0), 2)
                ctx["total_valid_km2"] = round(_sfloat(cs_ts.get("total_valid_km2"), 0.0), 2)
            else:
                ctx["pos_area_ha"] = round(_sfloat(cs_ts.get("pos_area_ha"), 0.0), 2)
                ctx["neg_area_ha"] = round(_sfloat(cs_ts.get("neg_area_ha"), 0.0), 2)
        g_stats = result.get("glacier_change_stats")
        if isinstance(g_stats, dict) and g_stats:
            ctx["glacier_change_stats"] = dict(g_stats)
    return ctx


def _extract_explicit_coords_from_text(message: str) -> tuple[float, float] | None:
    """Extract explicit WGS84 (lat, lon) or Slovenian D96/TM (E, N) coordinates from user text with highest priority."""
    txt = str(message or "").strip()
    if not txt:
        return None

    # 1. Explicit labeled or parenthesized WGS84 decimal pair: e.g. "(46.159059, 15.055011)" or "WGS84 46.159059, 15.055011"
    m_wgs = re.search(
        r"(?:wgs\s*84\s*[:=]?\s*)?\(?\s*(-?\d{1,2}\.\d{3,8})\s*°?\s*[NSns]?\s*[,;\s]\s*(-?\d{1,3}\.\d{3,8})\s*°?\s*[EWew]?\s*\)?",
        txt,
        flags=re.IGNORECASE,
    )
    if m_wgs:
        try:
            la = float(m_wgs.group(1))
            lo = float(m_wgs.group(2))
            if -90.0 <= la <= 90.0 and -180.0 <= lo <= 180.0:
                return round(la, 6), round(lo, 6)
        except ValueError:
            pass

    # 2. Explicit lat=..., lon=... pair
    m_kv = re.search(
        r"(?:lat(?:itude)?|fi|φ)\s*[:=]\s*(-?\d{1,2}\.\d{3,8}).*?(?:lon(?:gitude)?|lambda|λ)\s*[:=]\s*(-?\d{1,3}\.\d{3,8})",
        txt,
        flags=re.IGNORECASE,
    )
    if m_kv:
        try:
            la = float(m_kv.group(1))
            lo = float(m_kv.group(2))
            if -90.0 <= la <= 90.0 and -180.0 <= lo <= 180.0:
                return round(la, 6), round(lo, 6)
        except ValueError:
            pass

    # 3. Explicit Slovenian D96/TM (EPSG:3794) E/N coordinates: e.g. "E=504250, N=113200"
    m_d96 = re.search(
        r"\bE\s*[:=]\s*(\d{6}(?:\.\d+)?)\s*m?\s*[,;\s]+\s*N\s*[:=]\s*(\d{5,6}(?:\.\d+)?)\b",
        txt,
        flags=re.IGNORECASE,
    )
    if m_d96:
        try:
            e_val, n_val = float(m_d96.group(1)), float(m_d96.group(2))
            if 350000.0 <= e_val <= 650000.0 and 20000.0 <= n_val <= 220000.0:
                from gnss_plan import convert_to_wgs84 as _conv_wgs84

                la, lo = _conv_wgs84("d96tm", e_val, n_val)
                return round(float(la), 6), round(float(lo), 6)
        except Exception:
            pass

    return None


def resolve_plan_coordinates(
    plan: dict[str, Any],
    *,
    geocode_fn: Callable[[str], tuple[float, float, str] | None] | None = None,
    lang: str = "sl",
) -> tuple[float, float, str]:
    """Resolve unambiguous ``(lat, lon, resolved_label)`` for an AI plan.

    If the plan carries locked exact coordinates (``coords_locked=True``) or is a
    GNSS station plan with explicit numeric ``(lat, lon)``, those exact coordinates
    are preserved to 6 decimal places and NEVER overwritten by forward geocoding.
    """
    place_name = str(plan.get("place_name") or plan.get("location") or "Ljubljana").strip()
    ai_lat, ai_lon = _coerce_valid_lat_lon(plan.get("lat"), plan.get("lon"))

    # Highest priority: explicit coordinates extracted from user query or locked by Workspace 4 GNSS
    is_gnss_task = str(plan.get("task_type") or "").strip().lower() in ("gnss_plan", "gnss_planning")
    if (ai_lat is None or is_gnss_task) and plan.get("user_query"):
        ex_pair = _extract_explicit_coords_from_text(str(plan.get("user_query") or ""))
        if ex_pair is not None:
            ai_lat, ai_lon = ex_pair
            plan["lat"] = ai_lat
            plan["lon"] = ai_lon
            plan["coords_locked"] = True

    if ai_lat is not None and ai_lon is not None and (bool(plan.get("coords_locked")) or is_gnss_task):
        lbl = place_name
        if not lbl or lbl.lower() in ("ljubljana", "wgs84", "gnss", "stojisce", "stojišče"):
            lbl = f"WGS84 ({ai_lat:.6f}°, {ai_lon:.6f}°)"
        return round(float(ai_lat), 6), round(float(ai_lon), 6), lbl

    # Also check known global landmarks if AI didn't supply lat/lon
    if ai_lat is None:
        lm_hit = _match_known_global_landmark(place_name)
        if lm_hit is not None:
            place_name, ai_lat, ai_lon = lm_hit[0], lm_hit[1], lm_hit[2]

    geo = None
    try:
        geo = geocode_fn(place_name) if geocode_fn is not None else _default_geocode_place(place_name)
    except Exception:
        geo = None
    if geo is None:
        try:
            geo = _default_geocode_place(place_name)
        except Exception:
            geo = None

    if ai_lat is not None and ai_lon is not None:
        if geo is not None:
            g_lat, g_lon, g_lbl = float(geo[0]), float(geo[1]), str(geo[2])
            if _haversine_km(ai_lat, ai_lon, g_lat, g_lon) <= 30.0:
                return g_lat, g_lon, g_lbl or place_name
        return float(ai_lat), float(ai_lon), place_name

    if geo is not None:
        return float(geo[0]), float(geo[1]), str(geo[2])

    raise RuntimeError(
        f"Lokacije '{place_name}' ni bilo mogoče najti. Poskusite z bolj znanim krajem ali koordinatami."
        if lang == "sl"
        else f"Could not geocode '{place_name}'. Try a nearby town name or coordinates."
    )


def _resolve_ai_target_season(plan: dict[str, Any]) -> str:
    """Select late-summer glacier ablation window (Jul 15 – Sep 15) for glacier/NDSI analyses, else Summer."""
    idx_u = str(plan.get("index_name") or "").strip().upper()
    blob = _normalize_ascii(
        " ".join(
            str(plan.get(k) or "")
            for k in ("place_name", "location", "explanation_sl", "explanation_en")
        )
    )
    if idx_u == "NDSI" or any(
        k in blob for k in ("ledenik", "glacier", "pasterz", "grossglockner", "grosglockner", "triglavski ledenik", "krcenj", "umikanj")
    ):
        return SEASON_GLACIER_ABLATION
    return SEASON_SUMMER


def _compute_ai_chat_resolution_m(
    area_km2: float,
    sensor: str,
    requested_res: int | float = 10,
    *,
    explicit: bool = False,
) -> int:
    """Auto-scale raster pixel resolution for fast, razor-sharp AI chat time-series downloads.

    - ``<= 50 km²``: 10–20 m (or 30 m Landsat)
    - ``50–250 km²``: 30 m
    - ``250–1500 km²`` (e.g. 655 km² Seoul): 60 m
    - ``> 1500 km²``: 100 m (or native MODIS 500–1000 m)
    """
    if sensor in MODIS_SENSORS:
        return max(int(requested_res or 500), 1000 if sensor == SENSOR_MODIS_LST else 500)
    base_min = 30 if sensor == SENSOR_LANDSAT else 10
    req_i = max(int(round(float(requested_res or base_min))), base_min)
    if area_km2 > 1500.0:
        auto_res = 100
    elif area_km2 > 250.0:
        auto_res = 60
    elif area_km2 > 50.0:
        auto_res = 30
    else:
        auto_res = max(base_min, 20 if (is_low_ram_cloud() and sensor != SENSOR_LANDSAT) else base_min)
    if explicit:
        # Respect explicit user resolution for small/medium AOIs, but still protect >250 km² from multi-minute STAC stalls
        return max(req_i, auto_res) if area_km2 > 250.0 else req_i
    return max(req_i, auto_res)


def _wants_eager_timelapse_gif(plan: dict[str, Any]) -> bool:
    """Return True only when the user explicitly requested a Timelapse or GIF animation."""
    raw_q = str(plan.get("original_query") or plan.get("explanation_sl") or plan.get("explanation_en") or "")
    norm_q = _normalize_ascii(raw_q)
    return any(tok in norm_q for tok in ("timelapse", "time-lapse", "time lapse", "gif", "animacij", "animation"))


def execute_temporal_fusion(
    plan: dict[str, Any],
    *,
    base_out: dict[str, Any],
    bbox_4326: Sequence[float],
    target_epsg: str,
    lang: str = "sl",
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Engine A — Unified Multi-Decade Temporal Fusion: Landsat C2 L2 (1984–2016) + Sentinel-2 L2A (2017–present).

    Harmonizes historical Landsat and modern Sentinel-2 into ONE chronological DataFrame,
    ONE fast visual frame stack (<= 10 epochs total with 4-thread parallel STAC streaming),
    ONE cross-resolution pixel-aligned Δ change map (``t2_S2 - t1_Landsat``), and on-demand Timelapse GIF.
    """
    def _prog(pct: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, msg)

    epsg_num = str(target_epsg).split(":")[-1]
    layer_m = str(plan.get("index_name") or "NDVI").upper()
    start_s = str(plan["start_date"])
    end_s = str(plan["end_date"])
    hist_end = "2016-12-31"
    mod_start = "2017-01-01"
    ai_target_season = _resolve_ai_target_season(plan)

    adaptive_interval = choose_adaptive_interval(
        start_s,
        end_s,
        user_requested_interval=(plan.get("interval") if plan.get("interval_explicit") else None),
    )
    interval_key = INTERVAL_LABEL_TO_KEY.get(adaptive_interval, INTERVAL_YEARLY)
    relevant_layers = get_relevant_indices(layer_m, str(plan.get("task_type") or "time_series"))
    extra_idx_list = [c for c in relevant_layers if c not in ("RGB", "SAR", layer_m)]

    low_ram = is_low_ram_cloud()
    area_est_km2 = ((2.0 * float(plan.get("radius_m", 4000))) ** 2) / 1e6
    max_ls_epochs = 6
    max_s2_epochs = 4
    max_ls_frames = 5
    max_s2_frames = 4
    ls_res_m = _compute_ai_chat_resolution_m(
        area_est_km2, SENSOR_LANDSAT, 30, explicit=bool(plan.get("resolution_explicit"))
    )
    vis_res_s2 = _compute_ai_chat_resolution_m(
        area_est_km2, SENSOR_S2, int(plan.get("resolution_m", 10)), explicit=bool(plan.get("resolution_explicit"))
    )
    wants_gif = _wants_eager_timelapse_gif(plan)

    # 1. Search historical Landsat (start_date .. 2016-12-31)
    _prog(
        0.14,
        f"Iščem zgodovinske Landsat posnetke ({start_s[:4]}–2016)..."
        if lang == "sl"
        else f"Searching historical Landsat archive ({start_s[:4]}–2016)...",
    )
    ls_items, ls_df_search = search_scenes(
        sensor=SENSOR_LANDSAT,
        bbox_4326=bbox_4326,
        start_date=start_s,
        end_date=hist_end,
        max_cloud_cover=25.0,
        exclude_l7_slc_off=True,
        min_coverage_pct=DEFAULT_MIN_AOI_COVERAGE_PCT,
        interval_mode=interval_key,
        target_season=ai_target_season,
    )
    if not ls_items or ls_df_search.empty:
        ls_items, ls_df_search = search_scenes(
            sensor=SENSOR_LANDSAT,
            bbox_4326=bbox_4326,
            start_date=start_s,
            end_date=hist_end,
            max_cloud_cover=45.0,
            exclude_l7_slc_off=True,
            min_coverage_pct=65.0,
            interval_mode=interval_key,
            target_season=ai_target_season,
        )
    if len(ls_items) > max_ls_epochs:
        p_idx = np.linspace(0, len(ls_items) - 1, max_ls_epochs, dtype=int)
        ls_items = [ls_items[i] for i in p_idx]
        ls_df_search = ls_df_search.iloc[p_idx].reset_index(drop=True)

    # 2. Search modern Sentinel-2 (2017-01-01 .. end_date)
    _prog(
        0.22,
        f"Iščem sodobne Sentinel-2 posnetke (2017–{end_s[:4]})..."
        if lang == "sl"
        else f"Searching modern Sentinel-2 archive (2017–{end_s[:4]})...",
    )
    s2_items, s2_df_search = search_scenes(
        sensor=SENSOR_S2,
        bbox_4326=bbox_4326,
        start_date=mod_start,
        end_date=end_s,
        max_cloud_cover=25.0,
        exclude_l7_slc_off=False,
        min_coverage_pct=DEFAULT_MIN_AOI_COVERAGE_PCT,
        interval_mode=interval_key,
        target_season=ai_target_season,
    )
    if not s2_items or s2_df_search.empty:
        s2_items, s2_df_search = search_scenes(
            sensor=SENSOR_S2,
            bbox_4326=bbox_4326,
            start_date=mod_start,
            end_date=end_s,
            max_cloud_cover=45.0,
            exclude_l7_slc_off=False,
            min_coverage_pct=65.0,
            interval_mode=interval_key,
            target_season=ai_target_season,
        )
    if len(s2_items) > max_s2_epochs:
        p_idx = np.linspace(0, len(s2_items) - 1, max_s2_epochs, dtype=int)
        s2_items = [s2_items[i] for i in p_idx]
        s2_df_search = s2_df_search.iloc[p_idx].reset_index(drop=True)

    # 3. Extract harmonized time series from both archives (4-thread parallel streaming)
    ts_parts: list[pd.DataFrame] = []
    if ls_items:
        _prog(0.30, f"Računam zgodovinsko časovno vrsto (Landsat {ls_res_m} m, {len(ls_items)} epoh)..." if lang == "sl" else f"Extracting historical Landsat ({ls_res_m} m, {len(ls_items)} epochs)...")
        ts_ls = extract_time_series(
            items=ls_items,
            bbox_4326=bbox_4326,
            index_name=layer_m,
            target_epsg=target_epsg,
            resolution=ls_res_m,
            mask_clouds=True,
            sensor=SENSOR_LANDSAT,
            candidates_by_date=ls_df_search.attrs.get("candidates_by_bucket"),
        )
        if not ts_ls.empty:
            ts_ls = ts_ls.copy()
            ts_ls["sensor_family"] = f"Landsat ({ls_res_m} m)"
            ts_ls["resolution_m"] = ls_res_m
            ts_parts.append(ts_ls)

    if s2_items:
        _prog(0.46, f"Računam sodobno časovno vrsto (Sentinel-2 {vis_res_s2} m, {len(s2_items)} epoh)..." if lang == "sl" else f"Extracting modern Sentinel-2 ({vis_res_s2} m, {len(s2_items)} epochs)...")
        ts_s2 = extract_time_series(
            items=s2_items,
            bbox_4326=bbox_4326,
            index_name=layer_m,
            target_epsg=target_epsg,
            resolution=vis_res_s2,
            mask_clouds=True,
            sensor=SENSOR_S2,
            candidates_by_date=s2_df_search.attrs.get("candidates_by_bucket"),
        )
        if not ts_s2.empty:
            ts_s2 = ts_s2.copy()
            ts_s2["sensor_family"] = f"Sentinel-2 ({vis_res_s2} m)"
            ts_s2["resolution_m"] = vis_res_s2
            ts_parts.append(ts_s2)

    if not ts_parts:
        raise RuntimeError(
            "Za izbrano obdobje ni bilo najdenih čistih posnetkov Landsat ali Sentinel-2."
            if lang == "sl"
            else "No cloud-free Landsat or Sentinel-2 scenes found for the requested period."
        )

    ts_df = pd.concat(ts_parts, ignore_index=True)
    ts_df = ts_df.sort_values("date_str", ascending=True).reset_index(drop=True)
    csv_bytes = ts_df.to_csv(index=False).encode("utf-8")
    csv_fname = f"AI_Fusion_Landsat_S2_{layer_m}_{plan['place_name']}_{start_s}_{end_s}.csv"

    # 4. Build unified chronological visual frames (Landsat + Sentinel-2, 4-thread parallel, lazy GIF)
    frames: list[dict[str, Any]] = []
    da_first = None
    da_last = None

    if ls_items:
        _prog(0.60, "Pripravljam zgodovinske satelitske posnetke (Landsat)..." if lang == "sl" else "Rendering historical Landsat frames...")
        ls_dates = [str(d) for d in ls_df_search["date_str"].tolist()]
        ls_bundle = build_multidate_visual_frames(
            item_groups=ls_items,
            date_labels=ls_dates,
            bbox_4326=bbox_4326,
            index_name=layer_m,
            target_epsg=target_epsg,
            resolution=ls_res_m,
            sensor=SENSOR_LANDSAT,
            extra_indices=extra_idx_list,
            max_frames=max_ls_frames,
            candidates_by_date=ls_df_search.attrs.get("candidates_by_bucket"),
            auto_cloud_fallback=True,
            min_clear_pct=70.0,
            max_thumb_width=560 if low_ram else 680,
            overlay_max_width=1000 if low_ram else 1300,
            default_fps=1.5,
            build_gifs=wants_gif,
            max_workers=4,
        )
        frames.extend(ls_bundle.get("frames") or [])
        if ls_bundle.get("da_first") is not None:
            da_first = ls_bundle["da_first"]
        if ls_bundle.get("da_last") is not None:
            da_last = ls_bundle["da_last"]
        gc.collect()

    if s2_items:
        _prog(0.76, "Pripravljam sodobne satelitske posnetke (Sentinel-2)..." if lang == "sl" else "Rendering modern Sentinel-2 frames...")
        s2_dates = [str(d) for d in s2_df_search["date_str"].tolist()]
        s2_bundle = build_multidate_visual_frames(
            item_groups=s2_items,
            date_labels=s2_dates,
            bbox_4326=bbox_4326,
            index_name=layer_m,
            target_epsg=target_epsg,
            resolution=vis_res_s2,
            sensor=SENSOR_S2,
            extra_indices=extra_idx_list,
            max_frames=max_s2_frames,
            candidates_by_date=s2_df_search.attrs.get("candidates_by_bucket"),
            auto_cloud_fallback=True,
            min_clear_pct=75.0,
            max_thumb_width=560 if low_ram else 680,
            overlay_max_width=1000 if low_ram else 1300,
            default_fps=1.5,
            build_gifs=wants_gif,
            max_workers=4,
        )
        frames.extend(s2_bundle.get("frames") or [])
        if da_first is None and s2_bundle.get("da_first") is not None:
            da_first = s2_bundle["da_first"]
        if s2_bundle.get("da_last") is not None:
            da_last = s2_bundle["da_last"]
        gc.collect()

    frames = sorted(frames, key=lambda fr: str(fr.get("date") or ""))
    default_t1_idx = get_default_reliable_t1_index(frames)
    if len(frames) >= 2 and default_t1_idx >= len(frames) - 1:
        default_t1_idx = 0

    excluded_archive_dates: list[str] = sorted(
        {
            str(f.get("date"))
            for f in frames
            if isinstance(f, dict) and f.get("analysis_reliable") is False and f.get("date")
        }
        | (
            set(ts_df.loc[~ts_df["analysis_reliable"].astype(bool), "date_str"].astype(str).tolist())
            if "analysis_reliable" in ts_df.columns
            else set()
        )
    )

    # 5. Cross-resolution pixel-aligned Δ change map (water-aware for NDSI -> detects terminus-to-lake retreat!)
    diff_da = None
    ch_summary: dict[str, Any] = {}
    delta_uri = None
    delta_bnds = None
    delta_vmin = -0.6
    delta_vmax = 0.6
    delta_cmap = "RdBu"
    glacier_class_uri = None
    glacier_class_bnds = None
    glacier_change_stats = None
    tif_bytes = None
    tif_fname = None

    if len(frames) >= 2:
        _prog(0.88, "Usklajujem rastrski mreži (Landsat 30 m ↔ Sentinel-2) za karto sprememb Δ..." if lang == "sl" else "Aligning Landsat 30 m & Sentinel-2 grids for Δ change map...")
        dyn_out = compute_dynamic_frame_delta(
            frames[default_t1_idx],
            frames[-1],
            target_epsg=target_epsg,
            index_name=layer_m,
            max_width=1000 if low_ram else 1300,
        )
        if isinstance(dyn_out, dict):
            diff_da = dyn_out["diff_da"]
            ch_summary = dyn_out["change_summary"]
            delta_uri = dyn_out["delta_overlay_uri"]
            delta_bnds = dyn_out["delta_overlay_bounds"]
            delta_vmin = dyn_out["delta_vmin"]
            delta_vmax = dyn_out["delta_vmax"]
            delta_cmap = dyn_out["delta_cmap"]
            glacier_class_uri = dyn_out.get("glacier_class_uri")
            glacier_class_bnds = dyn_out.get("glacier_class_bounds")
            glacier_change_stats = dyn_out.get("glacier_change_stats")
        elif da_first is not None and da_last is not None:
            delta_out = align_and_compute_delta(
                da_first,
                da_last,
                target_epsg=target_epsg,
                index_name=layer_m,
                threshold=0.12,
                max_width=1000 if low_ram else 1300,
            )
            diff_da = delta_out["diff_da"]
            ch_summary = delta_out["change_summary"]
            delta_uri = delta_out["delta_overlay_uri"]
            delta_bnds = delta_out["delta_overlay_bounds"]
            delta_vmin = delta_out["delta_vmin"]
            delta_vmax = delta_out["delta_vmax"]
            delta_cmap = delta_out["delta_cmap"]
        if diff_da is not None:
            tif_bytes = export_to_geotiff_bytes(diff_da, target_epsg=target_epsg)
            tif_fname = f"AI_Fusion_Delta_{layer_m}_{plan['place_name']}_{frames[default_t1_idx]['date']}_to_{frames[-1]['date']}_EPSG{epsg_num}.tif"

    # 6. Unified Multi-Decade Timelapse GIFs (lazy on-demand unless user explicitly asked for Timelapse/GIF)
    if wants_gif:
        rgb_pngs = [f["rgb_png_bytes"] for f in frames if f.get("rgb_png_bytes")]
        idx_pngs = [f["index_png_bytes"] for f in frames if f.get("index_png_bytes")]
        gif_rgb = compile_timelapse_gif_fps(rgb_pngs, fps=1.5) if len(rgb_pngs) >= 2 else None
        gif_idx = compile_timelapse_gif_fps(idx_pngs, fps=1.5) if len(idx_pngs) >= 2 else None
    else:
        gif_rgb = None
        gif_idx = None

    n_ls_obs = (
        int(ts_df["sensor_family"].astype(str).str.startswith("Landsat").sum())
        if "sensor_family" in ts_df.columns
        else 0
    )
    n_s2_obs = (
        int(ts_df["sensor_family"].astype(str).str.startswith("Sentinel-2").sum())
        if "sensor_family" in ts_df.columns
        else 0
    )
    synergy_metrics = {
        "fusion_type": FUSION_TEMPORAL_LANDSAT_S2,
        "landsat_obs": n_ls_obs,
        "sentinel2_obs": n_s2_obs,
        "transition_year": 2017,
        "total_frames": len(frames),
    }
    if isinstance(glacier_change_stats, dict):
        synergy_metrics.update(glacier_change_stats)

    gc.collect()
    base_out.update(
        {
            "kind": "time_series_and_comparison" if len(frames) >= 2 else "time_series",
            "adaptive_interval": adaptive_interval,
            "relevant_layers": relevant_layers,
            "extra_indices": extra_idx_list,
            "ts_df": ts_df,
            "csv_bytes": csv_bytes,
            "csv_filename": csv_fname,
            "frames": frames,
            "default_t1_index": default_t1_idx,
            "excluded_archive_dates": excluded_archive_dates,
            "timelapse_rgb_gif_bytes": gif_rgb,
            "timelapse_index_gif_bytes": gif_idx,
            "comparison_rgb": None,
            "comparison_index": None,
            "comparison_result": None,
            "change_summary": ch_summary,
            "delta_overlay_uri": delta_uri,
            "delta_overlay_bounds": delta_bnds,
            "delta_vmin": delta_vmin,
            "delta_vmax": delta_vmax,
            "delta_cmap": delta_cmap,
            "glacier_class_uri": glacier_class_uri,
            "glacier_class_bounds": glacier_class_bnds,
            "glacier_change_stats": glacier_change_stats,
            "da_last": da_last,
            "index_da": diff_da if diff_da is not None else da_last,
            "tif_bytes": tif_bytes,
            "tif_filename": tif_fname,
            "synergy_metrics": synergy_metrics,
        }
    )
    base_out["technical_summary"] = build_technical_summary(plan, base_out, lang=lang)
    base_out["analysis_context"] = build_analysis_context_dict(plan, base_out)
    _prog(1.0, "Zaključeno." if lang == "sl" else "Complete.")
    return base_out


def _attach_sar_optical_synergy(
    *,
    bbox_4326: Sequence[float],
    ref_date: date,
    target_epsg: str,
    lang: str = "sl",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Engine B1 — Fetch the nearest clear Sentinel-2 L2A optical scene (RGB + NDWI) to pair with Sentinel-1 SAR."""
    extra_layers: list[dict[str, Any]] = []
    syn_metrics: dict[str, Any] = {"fusion_type": FUSION_SYNERGY_SAR_OPTICAL}
    try:
        s_start = (ref_date - timedelta(days=45)).isoformat()
        s_end = (ref_date + timedelta(days=45)).isoformat()
        s2_items, s2_df = search_scenes(
            sensor=SENSOR_S2,
            bbox_4326=bbox_4326,
            start_date=s_start,
            end_date=s_end,
            max_cloud_cover=25.0,
            min_coverage_pct=70.0,
            interval_mode=INTERVAL_ALL,
        )
        if not s2_items or s2_df.empty:
            s2_items, s2_df = search_scenes(
                sensor=SENSOR_S2,
                bbox_4326=bbox_4326,
                start_date=s_start,
                end_date=s_end,
                max_cloud_cover=50.0,
                min_coverage_pct=60.0,
                interval_mode=INTERVAL_ALL,
            )
        if s2_items and not s2_df.empty:
            cc_vals = s2_df["cloud_cover"].fillna(50.0).to_numpy()
            best_i = int(np.argmin(cc_vals))
            s2_date = str(s2_df.iloc[best_i]["date_str"])
            s2_res = 20 if is_low_ram_cloud() else 10
            ds_s2 = load_scene(
                sensor=SENSOR_S2,
                item=s2_items[best_i],
                bbox_4326=bbox_4326,
                bands=["B04", "B03", "B02", "B08", "SCL"],
                target_epsg=target_epsg,
                resolution=s2_res,
            )
            if all(b in ds_s2.data_vars for b in ("B04", "B03", "B02")):
                rgb_u, rgb_b = raster_to_map_overlay_png(
                    ds_s2,
                    src_epsg=target_epsg,
                    is_rgb=True,
                    bands=["B04", "B03", "B02"],
                    use_percentile_stretch=True,
                    max_width=1400,
                )
                extra_layers.append(
                    {
                        "code": "S2_RGB",
                        "name": f"🛰️ Sentinel-2 RGB ({s2_date})",
                        "image": rgb_u,
                        "bounds": rgb_b,
                    }
                )
            ds_m, _ = apply_cloud_mask(ds_s2, sensor=SENSOR_S2)
            ndwi_da = compute_index(ds_m, "NDWI")
            ndwi_spec = SPECTRAL_INDICES["NDWI"]
            ndwi_u, ndwi_b = raster_to_map_overlay_png(
                ndwi_da,
                src_epsg=target_epsg,
                is_rgb=False,
                cmap_name=str(ndwi_spec["cmap"]),
                vmin=float(ndwi_spec["vmin"]),
                vmax=float(ndwi_spec["vmax"]),
                max_width=1400,
            )
            extra_layers.append(
                {
                    "code": "S2_NDWI",
                    "name": f"💧 Sentinel-2 NDWI ({s2_date})",
                    "image": ndwi_u,
                    "bounds": ndwi_b,
                }
            )
            ndwi_vals = np.asarray(ndwi_da.values, dtype=np.float32)
            fin_w = ndwi_vals[np.isfinite(ndwi_vals)]
            syn_metrics["s2_optical_date"] = s2_date
            syn_metrics["s2_resolution_m"] = s2_res
            if fin_w.size > 0:
                syn_metrics["s2_ndwi_mean"] = round(float(np.mean(fin_w)), 4)
            del ds_s2, ds_m, ndwi_da
            gc.collect()
    except Exception:
        pass
    return extra_layers, syn_metrics


def _execute_optical_thermal_synergy(
    plan: dict[str, Any],
    *,
    base_out: dict[str, Any],
    bbox_4326: Sequence[float],
    target_epsg: str,
    lang: str = "sl",
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Engine B2 — Fuse Sentinel-2 L2A (10 m RGB + NDVI) with Landsat C2 L2 Thermal (ST_B10 LST °C, 30 m).

    Computes quantitative Urban Heat Island cooling delta (LST_urban - LST_veg) and Pearson r(NDVI, LST).
    """
    def _prog(pct: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, msg)

    epsg_num = str(target_epsg).split(":")[-1]
    start_s = str(plan["start_date"])
    end_s = str(plan["end_date"])

    # 1. Load clearest Landsat C2 L2 thermal scene (ST_B10 -> LST °C)
    _prog(0.22, "Prenašam termalni posnetek Landsat (ST_B10 → LST °C)..." if lang == "sl" else "Streaming Landsat thermal scene (ST_B10 → LST °C)...")
    ls_items, ls_df = search_scenes(
        sensor=SENSOR_LANDSAT,
        bbox_4326=bbox_4326,
        start_date=start_s,
        end_date=end_s,
        max_cloud_cover=25.0,
        exclude_l7_slc_off=True,
        min_coverage_pct=70.0,
        interval_mode=INTERVAL_ALL,
    )
    if not ls_items or ls_df.empty:
        ls_items, ls_df = search_scenes(
            sensor=SENSOR_LANDSAT,
            bbox_4326=bbox_4326,
            start_date=start_s,
            end_date=end_s,
            max_cloud_cover=50.0,
            exclude_l7_slc_off=True,
            min_coverage_pct=60.0,
            interval_mode=INTERVAL_ALL,
        )
    if not ls_items or ls_df.empty:
        raise RuntimeError(
            f"Ni najdenega termalnega posnetka Landsat za {plan['place_name']} v obdobju {start_s} – {end_s}."
            if lang == "sl"
            else f"No Landsat thermal scene found for {plan['place_name']} between {start_s} and {end_s}."
        )

    best_ls_i = int(np.argmin(ls_df["cloud_cover"].fillna(50.0).to_numpy()))
    ls_date = str(ls_df.iloc[best_ls_i]["date_str"])
    ls_tile = str(ls_df.iloc[best_ls_i].get("mgrs_tile", ""))
    ls_bands = get_required_bands_for_sensor(SENSOR_LANDSAT, "LST", include_cloud_mask=True)
    ds_ls = load_scene(
        sensor=SENSOR_LANDSAT,
        item=ls_items[best_ls_i],
        bbox_4326=bbox_4326,
        bands=list(dict.fromkeys([*ls_bands, "B04", "B03", "B02"])),
        target_epsg=target_epsg,
        resolution=30,
    )
    ds_ls_m, _ = apply_cloud_mask(ds_ls, sensor=SENSOR_LANDSAT)
    lst_da = compute_index(ds_ls_m, "LST")
    lst_spec = SPECTRAL_INDICES["LST"]
    lst_uri, lst_bnds = raster_to_map_overlay_png(
        lst_da,
        src_epsg=target_epsg,
        is_rgb=False,
        cmap_name=str(lst_spec["cmap"]),
        vmin=float(lst_spec["vmin"]),
        vmax=float(lst_spec["vmax"]),
        max_width=1600,
    )
    lst_stats = compute_index_stats(lst_da, resolution_m=30.0)

    # 2. Load clearest Sentinel-2 L2A (10 m RGB + NDVI) for crisp optical & vegetation context
    _prog(0.55, "Prenašam visokoločljivi Sentinel-2 (10 m RGB + NDVI) za korelacijo z LST..." if lang == "sl" else "Streaming Sentinel-2 (10 m RGB + NDVI) for LST correlation...")
    sat_uri: str | None = None
    sat_bnds: list[list[float]] | None = None
    extra_layers: list[dict[str, Any]] = []
    syn_metrics: dict[str, Any] = {
        "fusion_type": FUSION_SYNERGY_OPTICAL_THERMAL,
        "landsat_thermal_date": ls_date,
        "lst_mean_c": round(float(lst_stats.get("mean", 0.0)), 2),
        "lst_min_c": round(float(lst_stats.get("min", 0.0)), 2),
        "lst_max_c": round(float(lst_stats.get("max", 0.0)), 2),
    }

    s2_items, s2_df = search_scenes(
        sensor=SENSOR_S2,
        bbox_4326=bbox_4326,
        start_date=start_s,
        end_date=end_s,
        max_cloud_cover=25.0,
        min_coverage_pct=70.0,
        interval_mode=INTERVAL_ALL,
    )
    if s2_items and not s2_df.empty:
        best_s2_i = int(np.argmin(s2_df["cloud_cover"].fillna(50.0).to_numpy()))
        s2_date = str(s2_df.iloc[best_s2_i]["date_str"])
        s2_res = 20 if is_low_ram_cloud() else 10
        ds_s2 = load_scene(
            sensor=SENSOR_S2,
            item=s2_items[best_s2_i],
            bbox_4326=bbox_4326,
            bands=["B04", "B03", "B02", "B08", "SCL"],
            target_epsg=target_epsg,
            resolution=s2_res,
        )
        if all(b in ds_s2.data_vars for b in ("B04", "B03", "B02")):
            sat_uri, sat_bnds = raster_to_map_overlay_png(
                ds_s2,
                src_epsg=target_epsg,
                is_rgb=True,
                bands=["B04", "B03", "B02"],
                use_percentile_stretch=True,
                max_width=1600,
            )
        ds_s2_m, _ = apply_cloud_mask(ds_s2, sensor=SENSOR_S2)
        ndvi_da = compute_index(ds_s2_m, "NDVI")
        ndvi_spec = SPECTRAL_INDICES["NDVI"]
        ndvi_u, ndvi_b = raster_to_map_overlay_png(
            ndvi_da,
            src_epsg=target_epsg,
            is_rgb=False,
            cmap_name=str(ndvi_spec["cmap"]),
            vmin=float(ndvi_spec["vmin"]),
            vmax=float(ndvi_spec["vmax"]),
            max_width=1400,
        )
        extra_layers.append(
            {
                "code": "S2_NDVI",
                "name": f"🌿 Sentinel-2 NDVI ({s2_res} m, {s2_date})",
                "image": ndvi_u,
                "bounds": ndvi_b,
            }
        )
        syn_metrics["s2_optical_date"] = s2_date
        syn_metrics["s2_resolution_m"] = s2_res

        # Cross-sensor quantitative UHI cooling correlation (align 10 m NDVI -> 30 m LST grid)
        try:
            ndvi_aligned = ndvi_da.rio.reproject_match(lst_da)
            n_arr = np.asarray(ndvi_aligned.values, dtype=np.float32)
            t_arr = np.asarray(lst_da.values, dtype=np.float32)
            valid = np.isfinite(n_arr) & np.isfinite(t_arr)
            if int(np.sum(valid)) >= 25:
                nv = n_arr[valid]
                tv = t_arr[valid]
                veg_mask = nv > 0.5
                urb_mask = nv < 0.2
                if int(np.sum(veg_mask)) >= 10:
                    syn_metrics["lst_veg_mean_c"] = round(float(np.mean(tv[veg_mask])), 2)
                if int(np.sum(urb_mask)) >= 10:
                    syn_metrics["lst_urban_mean_c"] = round(float(np.mean(tv[urb_mask])), 2)
                if "lst_veg_mean_c" in syn_metrics and "lst_urban_mean_c" in syn_metrics:
                    syn_metrics["uhi_cooling_delta_c"] = round(
                        float(syn_metrics["lst_urban_mean_c"] - syn_metrics["lst_veg_mean_c"]), 2
                    )
                if float(np.std(nv)) > 1e-5 and float(np.std(tv)) > 1e-5:
                    r_val = float(np.corrcoef(nv, tv)[0, 1])
                    if np.isfinite(r_val):
                        syn_metrics["pearson_r_ndvi_lst"] = round(r_val, 3)
            del ndvi_aligned
        except Exception:
            pass
        del ds_s2, ds_s2_m, ndvi_da
    elif all(b in ds_ls.data_vars for b in ("B04", "B03", "B02")):
        sat_uri, sat_bnds = raster_to_map_overlay_png(
            ds_ls,
            src_epsg=target_epsg,
            is_rgb=True,
            bands=["B04", "B03", "B02"],
            use_percentile_stretch=True,
            max_width=1600,
        )

    tif_bytes = export_to_geotiff_bytes(lst_da, target_epsg=target_epsg)
    tif_fname = f"AI_Fusion_LST_S2_{plan['place_name']}_{ls_date}_EPSG{epsg_num}.tif"
    del ds_ls, ds_ls_m
    gc.collect()

    base_out.update(
        {
            "kind": "spectral_index",
            "index_da": lst_da,
            "stats": lst_stats,
            "snow_stats": None,
            "date_str": ls_date,
            "sat_date_str": syn_metrics.get("s2_optical_date", ls_date),
            "tile": ls_tile,
            "sat_overlay_uri": sat_uri,
            "sat_overlay_bounds": sat_bnds,
            "analysis_overlay_uri": lst_uri,
            "analysis_overlay_bounds": lst_bnds,
            "extra_overlay_layers": extra_layers,
            "synergy_metrics": syn_metrics,
            "tif_bytes": tif_bytes,
            "tif_filename": tif_fname,
        }
    )
    base_out["technical_summary"] = build_technical_summary(plan, base_out, lang=lang)
    base_out["analysis_context"] = build_analysis_context_dict(plan, base_out)
    _prog(1.0, "Zaključeno." if lang == "sl" else "Complete.")
    return base_out


def _sanitize_latin_place_name(
    name: str | None,
    *,
    lat: float | None = None,
    lon: float | None = None,
    fallback: str = "",
) -> str:
    """Return a clean Latin place name (stripping CJK/Hangul/Arabic/Indic/Thai glyphs to prevent tofu boxes)."""
    raw = str(name or "").strip()

    def _has_non_latin(s: str) -> bool:
        for ch in s:
            cp = ord(ch)
            if (
                0x0590 <= cp <= 0x06FF
                or 0x0750 <= cp <= 0x08FF
                or 0x0900 <= cp <= 0x109F
                or 0x1100 <= cp <= 0x11FF
                or 0x1780 <= cp <= 0x17FF
                or 0x2E80 <= cp <= 0x33FF
                or 0x3400 <= cp <= 0x4DBF
                or 0x4E00 <= cp <= 0x9FFF
                or 0xAC00 <= cp <= 0xD7AF
                or 0xF900 <= cp <= 0xFAFF
                or 0xFB50 <= cp <= 0xFDFF
                or 0xFE70 <= cp <= 0xFEFF
                or 0xFF00 <= cp <= 0xFFEF
            ):
                return True
        return False

    if raw and not _has_non_latin(raw):
        return raw
    if raw:
        latin_parts = [p.strip() for p in raw.split(",") if p.strip() and not _has_non_latin(p)]
        if latin_parts:
            return ", ".join(latin_parts)
    fb = str(fallback or "").strip()
    if fb and not _has_non_latin(fb):
        return fb
    if lat is not None and lon is not None:
        return f"{float(lat):.4f}°, {float(lon):.4f}°"
    return "AOI"


def execute_ai_plan(
    plan: dict[str, Any],
    *,
    target_epsg: str | None = None,
    geocode_fn: Callable[[str], tuple[float, float, str] | None] | None = None,
    lang: str = "sl",
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Execute ANY validated AI EO/geodetic plan strictly in local metric projection (EPSG:3794 in SLO, auto-UTM globally).

    Supports all app capabilities:
    ``disaster_flood``, ``disaster_fire``, ``disaster_forest``, ``spectral_index`` (incl. NDSI+DEM
    snowline & LST °C), ``scene_rgb``, ``cloud_free_composite``, ``time_series``,
    ``time_series_and_comparison``, ``change_comparison``, ``terrain_dem``, and ``gnss_plan``.
    """

    def _prog(pct: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, msg)

    task = str(plan.get("task_type") or plan.get("action") or "spectral_index")
    if task == "gnss_ephemeris_download":
        lat, lon, resolved_label = 46.0569, 14.5058, "GNSS"
        target_epsg = CRS_D96TM
        bbox_4326, bbox_3794 = [14.5, 46.0, 14.51, 46.06], [460000.0, 100000.0, 461000.0, 101000.0]
        sensor = "GNSS"
        res_m = 10
        epsg_num = "3794"
    else:
        _prog(0.08, f"Geokodiram lokacijo: {plan['place_name']}..." if lang == "sl" else f"Geocoding location: {plan['place_name']}...")
        lat, lon, resolved_label = resolve_plan_coordinates(plan, geocode_fn=geocode_fn, lang=lang)
        resolved_label = _sanitize_latin_place_name(
            resolved_label, lat=lat, lon=lon, fallback=str(plan.get("place_name") or "")
        )
        # Always enforce exact local metric projection: EPSG:3794 in Slovenia, local auto-UTM globally!
        target_epsg = resolve_ai_metric_crs(lat, lon)
        bbox_4326, bbox_3794 = bbox_from_point_wgs84(lat, lon, float(plan["radius_m"]))
        sensor = plan["sensor"]
        res_m = int(plan["resolution_m"])
        epsg_num = str(target_epsg).split(":")[-1]

    aoi_area_km2 = (
        abs(float(bbox_3794[2]) - float(bbox_3794[0]))
        * abs(float(bbox_3794[3]) - float(bbox_3794[1]))
        / 1e6
    )
    _q_norm_all = _normalize_ascii(
        str(plan.get("user_query") or plan.get("user_prompt") or plan.get("explanation_sl") or "")
    ).lower()
    _user_asked_gee_any = any(
        k in _q_norm_all for k in ("google earth engine", "earth engine", " gee", "gee ")
    )
    _wants_gee_single = bool(
        is_gee_ready()
        and (sensor in (SENSOR_S2, SENSOR_LANDSAT, SENSOR_S1))
        and (
            aoi_area_km2 > 250.0
            or _user_asked_gee_any
            or str(plan.get("engine") or "").strip().lower() == "gee"
        )
    )

    def _resolve_gee_vis_mode() -> str:
        req_v = str(plan.get("vis_mode") or "").strip().upper()
        if sensor == SENSOR_S1:
            if req_v in ("VV", "VH", "SAR_RGB"):
                return req_v
            if re.search(r"\bvh\b", _q_norm_all):
                return "VH"
            if re.search(r"\bvv\b", _q_norm_all) and "sar_rgb" not in _q_norm_all:
                return "VV"
            return "SAR_RGB"
        if req_v in ("RGB", "NIR", "SWIR"):
            return req_v
        if "swir" in _q_norm_all:
            return "SWIR"
        if any(k in _q_norm_all for k in ("nir", "lazn", "false color", "false-color")):
            return "NIR"
        return "RGB"

    def _run_gee_composite_tile_path(eff_kind: str) -> dict[str, Any] | None:
        _vis_mode_eff = _resolve_gee_vis_mode()
        _prog(
            0.22,
            f"🌍 Povezujem se z Google Earth Engine ({SENSOR_META.get(sensor, {}).get('short_name', sensor)} · {_vis_mode_eff})..."
            if lang == "sl"
            else f"🌍 Connecting to Google Earth Engine ({SENSOR_META.get(sensor, {}).get('short_name', sensor)} · {_vis_mode_eff})...",
        )
        try:
            g_comp = gee_build_composite_and_tiles(
                bbox_4326,
                sensor=sensor,
                start_date=plan["start_date"],
                end_date=plan["end_date"],
                max_cloud_pct=float(plan.get("max_cloud", 25.0)),
                vis_mode=_vis_mode_eff,
                progress_cb=lambda msg: _prog(0.55, str(msg)),
            )
        except Exception as _g_exc:
            if is_gee_iam_permission_error(_g_exc) or aoi_area_km2 > 1500.0:
                raise
            base_out["gee_fallback_note"] = (
                "ℹ️ Google Earth Engine je bil preobremenjen; analiza je bila samodejno izvedena prek Planetary Computer (STAC)."
                if lang == "sl"
                else "ℹ️ Google Earth Engine was overloaded; the analysis fell back automatically to Planetary Computer (STAC)."
            )
            return None

        earliest_d = str(g_comp.get("earliest_scene_date") or g_comp.get("start_date") or plan["start_date"])
        latest_d = str(g_comp.get("latest_scene_date") or g_comp.get("end_date") or plan["end_date"])
        n_sc = int(g_comp.get("n_scenes") or 0)
        sc_m = int(g_comp.get("scale_m") or res_m)
        ar_km2 = float(g_comp.get("area_km2") or aoi_area_km2)
        s_short = str(SENSOR_META.get(sensor, {}).get("short_name", sensor))
        base_out.update(
            {
                "kind": eff_kind,
                "engine": "gee",
                "gee_tile_res": g_comp,
                "vis_mode": _vis_mode_eff,
                "date_str": latest_d,
                "sat_date_str": latest_d,
                "latest_scene_date": latest_d,
                "earliest_scene_date": earliest_d,
                "recent_scene_dates": list(g_comp.get("recent_scene_dates") or []),
                "tile": f"GEE ({n_sc} posnetkov)" if lang == "sl" else f"GEE ({n_sc} scenes)",
                "actual_sensors": [s_short],
                "actual_start_date": earliest_d,
                "actual_end_date": latest_d,
                "actual_resolution_m": sc_m,
                "actual_aoi_area_km2": ar_km2,
                "composite_meta": {
                    "scenes_used": n_sc,
                    "date_start": earliest_d,
                    "date_end": latest_d,
                    "latest_scene_date": latest_d,
                    "valid_area_ha": round(ar_km2 * 100.0, 2),
                    "valid_pct": 100.0,
                    "median_obs_per_px": float(n_sc),
                },
            }
        )
        reconcile_executed_metadata(base_out["plan"], base_out)
        base_out["technical_summary"] = build_technical_summary(base_out["plan"], base_out, lang=lang)
        base_out["analysis_context"] = build_analysis_context_dict(base_out["plan"], base_out)
        _prog(1.0, "Zaključeno." if lang == "sl" else "Complete.")
        return base_out

    base_out: dict[str, Any] = {
        "plan": {**plan, "lat": lat, "lon": lon, "target_epsg": target_epsg},
        "crs": target_epsg,
        "epsg_code": int(epsg_num),
        "lat": lat,
        "lon": lon,
        "resolved_place": resolved_label,
        "bbox_4326": bbox_4326,
        "bbox_3794": bbox_3794,
    }

    # --- A. Copernicus DEM 30 m Terrain Analysis ---
    if task == "terrain_dem":
        _prog(0.25, "Prenašam Copernicus DEM 30 m..." if lang == "sl" else "Streaming Copernicus DEM 30 m...")
        dem_da = load_copernicus_dem(bbox_4326=bbox_4326, target_epsg=target_epsg, resolution=30.0)
        _prog(0.55, "Računam naklon, ekspozicijo, senčenje in višinski profil..." if lang == "sl" else "Computing slope, aspect, hillshade, and elevation profile...")
        deriv = compute_terrain_derivatives(dem_da)
        dem_stats = deriv["stats"]
        elev_da = deriv["elevation"]
        slope_da = deriv["slope_deg"]
        hill_da = deriv["hillshade"]

        elev_uri, elev_bnds = raster_to_map_overlay_png(
            elev_da,
            src_epsg=target_epsg,
            is_rgb=False,
            cmap_name="terrain",
            vmin=float(dem_stats["min_h"]),
            vmax=max(float(dem_stats["max_h"]), float(dem_stats["min_h"]) + 10.0),
            max_width=1800,
        )
        slope_uri, slope_bnds = raster_to_map_overlay_png(
            slope_da,
            src_epsg=target_epsg,
            is_rgb=False,
            cmap_name="YlOrRd",
            vmin=0.0,
            vmax=45.0,
            max_width=1800,
        )
        hill_uri, hill_bnds = raster_to_map_overlay_png(
            hill_da,
            src_epsg=target_epsg,
            is_rgb=False,
            cmap_name="Greys_r",
            vmin=0.0,
            vmax=255.0,
            max_width=1800,
        )
        profile_df = None
        try:
            p_start, p_end = build_preset_transect_endpoints(elev_da, preset="w_e")
            profile_df, _profile_summary = extract_transect_profile(elev_da, p_start, p_end, n_samples=160)
        except Exception:
            profile_df = None

        tif_bytes = export_to_geotiff_bytes(elev_da, target_epsg=target_epsg)
        tif_fname = f"AI_DEM30m_{plan['place_name']}_EPSG{epsg_num}.tif"
        gc.collect()
        base_out.update(
            {
                "kind": "terrain_dem",
                "index_da": elev_da,
                "dem_stats": dem_stats,
                "dem_elev_uri": elev_uri,
                "dem_elev_bounds": elev_bnds,
                "dem_slope_uri": slope_uri,
                "dem_slope_bounds": slope_bnds,
                "dem_hill_uri": hill_uri,
                "dem_hill_bounds": hill_bnds,
                "profile_df": profile_df,
                "tif_bytes": tif_bytes,
                "tif_filename": tif_fname,
            }
        )
        base_out["technical_summary"] = build_technical_summary(plan, base_out, lang=lang)
        base_out["analysis_context"] = build_analysis_context_dict(plan, base_out)
        _prog(1.0, "Zaključeno." if lang == "sl" else "Complete.")
        return base_out

    # --- B. GNSS Mission Planning ---
    if task in ("gnss_plan", "gnss_planning"):
        raw_sdate = str(plan.get("survey_date") or plan.get("event_date") or "").strip()
        try:
            plan_dt = datetime.strptime(raw_sdate, "%Y-%m-%d").date()
        except Exception:
            plan_dt = date.today() + timedelta(days=1)

        gnss_consts = tuple(
            c for c in (plan.get("constellations") or list(GNSS_CONSTELLATIONS))
            if c in GNSS_CONSTELLATIONS
        ) or tuple(GNSS_CONSTELLATIONS)
        gnss_cutoff = float(_sfloat(plan.get("cutoff_deg"), 15.0))
        gnss_cutoff = max(5.0, min(35.0, gnss_cutoff))
        gnss_sh = max(0, min(23, int(_sint(plan.get("start_hour"), 7))))
        gnss_eh = max(gnss_sh + 1, min(24, int(_sint(plan.get("end_hour"), 18))))
        gnss_method_hint = str(plan.get("method_hint") or "auto").strip()
        gnss_ant_h = float(_sfloat(plan.get("ant_height_m"), 2.0))
        photo_obs = plan.get("photo_obstruction") if isinstance(plan.get("photo_obstruction"), dict) else None
        precomp = plan.get("_precomputed_gnss_result")
        can_reuse_precomp = (
            isinstance(precomp, dict)
            and precomp.get("timeline_df") is not None
            and photo_obs is None
            and abs(float(precomp.get("lat", 999.0)) - float(lat)) < 1e-4
            and abs(float(precomp.get("lon", 999.0)) - float(lon)) < 1e-4
        )
        if can_reuse_precomp:
            _prog(0.85, "Uporabljam aktivni GNSS izračun za točno točko..." if lang == "sl" else "Reusing active GNSS calculation for exact station...")
            gnss_out = precomp
        else:
            gnss_out = run_gnss_mission_plan(
                lat_deg=lat,
                lon_deg=lon,
                plan_date=plan_dt,
                constellations=gnss_consts,
                cutoff_deg=gnss_cutoff,
                ant_height_m=gnss_ant_h,
                use_dem=True,
                use_s2_obstacles=True,
                use_live_tle=True,
                tz_name="Europe/Ljubljana",
                step_minutes=15,
                session_start_hour=gnss_sh,
                session_end_hour=gnss_eh,
                target_epsg=target_epsg,
                photo_obstruction=photo_obs,
                method_hint=gnss_method_hint,
                progress_cb=lambda f, m: _prog(0.15 + 0.80 * f, m),
            )
        tl_df: pd.DataFrame = gnss_out["timeline_df"]
        csv_bytes = tl_df.to_csv(index=False).encode("utf-8")
        safe_place = re.sub(r"[^A-Za-z0-9_-]+", "_", str(plan.get("place_name") or "GNSS")).strip("_") or "GNSS"
        csv_fname = f"AI_GNSS_{safe_place}_{plan_dt.isoformat()}.csv"
        coords_all = convert_from_wgs84_all(lat, lon)
        txt_bytes = build_gnss_field_report_txt(
            gnss_out,
            kp_info=gnss_out.get("kp_info"),
            coords_all=coords_all,
            lang=lang,
        )
        txt_fname = f"GNSS_Terenski_Nacrt_{safe_place}_{plan_dt.isoformat()}.txt"
        gc.collect()
        base_out.update(
            {
                "kind": "gnss_plan",
                "gnss_result": gnss_out,
                "csv_bytes": csv_bytes,
                "csv_filename": csv_fname,
                "txt_bytes": txt_bytes,
                "txt_filename": txt_fname,
            }
        )
        base_out["technical_summary"] = build_technical_summary(plan, base_out, lang=lang)
        base_out["analysis_context"] = build_analysis_context_dict(plan, base_out)
        _prog(1.0, "Zaključeno." if lang == "sl" else "Complete.")
        return base_out

    # --- B2. Multi-Day GNSS Ephemerides Availability Checker & Batch Downloader ---
    if task == "gnss_ephemeris_download":
        raw_sd = str(plan.get("start_date") or "").strip()
        raw_ed = str(plan.get("end_date") or raw_sd).strip()
        try:
            sd_dt = datetime.strptime(raw_sd, "%Y-%m-%d").date()
        except Exception:
            sd_dt = date.today() - timedelta(days=1)
        try:
            ed_dt = datetime.strptime(raw_ed, "%Y-%m-%d").date()
        except Exception:
            ed_dt = sd_dt
        if ed_dt < sd_dt:
            sd_dt, ed_dt = ed_dt, sd_dt
        clamped_note = ""
        if (ed_dt - sd_dt).days + 1 > EPHEM_MAX_BATCH_DAYS:
            ed_dt = sd_dt + timedelta(days=EPHEM_MAX_BATCH_DAYS - 1)
            clamped_note = (
                f"Obdobje je bilo omejeno na prvih {EPHEM_MAX_BATCH_DAYS} dni ({sd_dt.isoformat()} .. {ed_dt.isoformat()})."
                if lang == "sl"
                else f"Date range was clamped to the first {EPHEM_MAX_BATCH_DAYS} days ({sd_dt.isoformat()} .. {ed_dt.isoformat()})."
            )

        inc_antex = bool(plan.get("include_antex", False))
        inc_quasigeoid_slo = bool(plan.get("include_quasigeoid_slo", False))
        inc_gpt3 = bool(plan.get("include_gpt3", False))
        inc_ngs_antcal = bool(plan.get("include_ngs_antcal", False))
        has_static = bool(inc_antex or inc_quasigeoid_slo or inc_gpt3 or inc_ngs_antcal)

        raw_pts = plan.get("product_types")
        if raw_pts is None:
            sel_prods = [] if has_static else ["BRDC", "RAP", "FIN"]
        else:
            sel_prods = [str(p).upper() for p in raw_pts if str(p).upper() in EPHEMERIS_PRODUCTS]
            if not sel_prods and not has_static:
                sel_prods = ["BRDC", "RAP", "FIN"]
        sel_acs = [str(a).upper() for a in (plan.get("analysis_centers") or ["CODE", "ESOC", "IGS"]) if str(a).upper() in EPHEM_ANALYSIS_CENTERS] or ["CODE", "ESOC", "IGS"]
        decomp_gz = bool(plan.get("decompress_gz", True))
        check_only = bool(plan.get("check_only", False))
        nasa_tok, _ = get_active_nasa_earthdata_token(plan.get("nasa_token"))

        _prog(0.15, "Preverjam GNSS koledar in roke objave produktov..." if lang == "sl" else "Checking GNSS calendar and product publication latencies...")
        n_days = (ed_dt - sd_dt).days + 1
        dates_list = [sd_dt + timedelta(days=i) for i in range(n_days)]
        cal_s = date_to_gnss_calendar(sd_dt)
        cal_e = date_to_gnss_calendar(ed_dt)
        cal_span = (
            f"GPS W{cal_s['gps_week_str']} / DOY {cal_s['doy_str']}"
            if sd_dt == ed_dt
            else f"GPS W{cal_s['gps_week_str']}–W{cal_e['gps_week_str']} / DOY {cal_s['doy_str']}–{cal_e['doy_str']}"
        )

        # Always check availability first for every (date, product_type)
        avail_rows: list[dict[str, Any]] = []
        available_prods_set: set[str] = set()
        unavailable_notes_sl: list[str] = []
        unavailable_notes_en: list[str] = []
        avail_dates_for_dl: list[date] = []

        for d_cur in dates_list:
            cal_c = date_to_gnss_calendar(d_cur)
            for pt in sel_prods:
                av = check_ephemeris_availability(d_cur, pt)
                sp = EPHEMERIS_PRODUCT_SPECS[pt]
                avail_rows.append(
                    {
                        "date": d_cur.isoformat(),
                        "gps_week": cal_c["gps_week"],
                        "doy": cal_c["doy"],
                        "product_type": pt,
                        "latency_sl": sp["latency_label_sl"],
                        "latency_en": sp["latency_label_en"],
                        "status": av["status"],
                        "emoji": av["emoji"],
                        "status_label_sl": av["status_label_sl"],
                        "status_label_en": av["status_label_en"],
                        "expected_release_date": av["expected_release_date"],
                        "days_remaining": av["days_remaining"],
                        "message_sl": av["message_sl"],
                        "message_en": av["message_en"],
                    }
                )
                if av["status"] in ("available", "pending"):
                    available_prods_set.add(pt)
                    if d_cur not in avail_dates_for_dl:
                        avail_dates_for_dl.append(d_cur)
                else:
                    unavailable_notes_sl.append(av["message_sl"])
                    unavailable_notes_en.append(av["message_en"])

        # Recommend already-available faster tiers if any requested product is unavailable
        available_alternatives: list[str] = []
        if unavailable_notes_sl:
            for alt_pt in ("BRDC", "ULT", "RAP"):
                if any(check_ephemeris_availability(d_c, alt_pt)["status"] == "available" for d_c in dates_list):
                    available_alternatives.append(alt_pt)

        dl_records: list[dict[str, Any]] = []
        zip_bytes: bytes | None = None
        zip_filename: str = ""
        n_ok = 0
        n_total = len(avail_rows)
        n_unavail = sum(1 for r in avail_rows if r["status"] == "unavailable")
        mirrors_used: list[str] = []

        inc_eom = bool(plan.get("include_eom", False) or ("EOM" in sel_prods))
        eom_step_s = int(plan.get("eom_step_seconds") or 300)
        if (not check_only) and (available_prods_set or has_static or inc_eom):
            dl_prods = [p for p in sel_prods if p in available_prods_set or p == "EOM"]
            if dl_prods or has_static or inc_eom:
                dl_sd = min(avail_dates_for_dl) if avail_dates_for_dl else sd_dt
                dl_ed = max(avail_dates_for_dl) if avail_dates_for_dl else ed_dt
                dl_out = download_gnss_ephemerides_batch(
                    start_date=dl_sd,
                    end_date=dl_ed,
                    product_types=dl_prods,
                    analysis_centers=sel_acs,
                    include_antex=inc_antex,
                    include_quasigeoid_slo=inc_quasigeoid_slo,
                    include_gpt3=inc_gpt3,
                    include_ngs_antcal=inc_ngs_antcal,
                    include_eom=inc_eom,
                    eom_step_seconds=eom_step_s,
                    decompress_gz=decomp_gz,
                    nasa_token=nasa_tok,
                    lang=lang,
                    progress_cb=lambda f, m: _prog(0.25 + 0.70 * f, m),
                )
                dl_records = list(dl_out.get("records") or [])
                zip_bytes = dl_out.get("zip_bytes")
                zip_filename = str(dl_out.get("zip_filename") or "")
                n_ok = int(dl_out.get("n_ok", 0))
                n_total = int(dl_out.get("n_total", len(dl_records)))
                mirrors_used = sorted({str(r.get("source_mirror")) for r in dl_records if r.get("source_mirror")})

        ephem_res = {
            "start_date": sd_dt.isoformat(),
            "end_date": ed_dt.isoformat(),
            "calendar_span": cal_span,
            "product_types": sel_prods,
            "analysis_centers": sel_acs,
            "include_antex": inc_antex,
            "include_quasigeoid_slo": inc_quasigeoid_slo,
            "include_gpt3": inc_gpt3,
            "include_ngs_antcal": inc_ngs_antcal,
            "include_eom": inc_eom,
            "eom_step_seconds": eom_step_s,
            "decompress_gz": decomp_gz,
            "check_only": check_only,
            "clamped_note": clamped_note,
            "availability_rows": avail_rows,
            "downloaded_rows": dl_records,
            "zip_bytes": zip_bytes,
            "zip_filename": zip_filename,
            "n_ok": n_ok,
            "n_total": n_total,
            "n_unavailable": n_unavail,
            "unavailable_notes_sl": unavailable_notes_sl,
            "unavailable_notes_en": unavailable_notes_en,
            "available_alternatives": available_alternatives,
            "mirrors_used": mirrors_used,
        }
        base_out.update(
            {
                "kind": "gnss_ephemeris_download",
                "ephemeris_result": ephem_res,
                "engine": "igs_ephem",
            }
        )
        base_out["technical_summary"] = build_technical_summary(plan, base_out, lang=lang)
        base_out["analysis_context"] = build_analysis_context_dict(plan, base_out)
        _prog(1.0, "Zaključeno." if lang == "sl" else "Complete.")
        return base_out

    # --- C. Disaster Assessment Tasks (Flood SAR / Wildfire dNBR / Forest dNDVI) ---
    if task in ("disaster_flood", "disaster_fire", "disaster_forest"):
        dis_map = {
            "disaster_flood": DISASTER_FLOOD,
            "disaster_fire": DISASTER_WILDFIRE,
            "disaster_forest": DISASTER_FOREST,
        }
        dt_k = dis_map[task]
        ev_date = datetime.strptime(plan["event_date"], "%Y-%m-%d").date()
        dis_out = run_disaster_assessment(
            disaster_type=dt_k,
            bbox_4326=bbox_4326,
            event_date=ev_date,
            target_crs=target_epsg,
            resolution=max(res_m, 30 if sensor == SENSOR_LANDSAT else 10),
            search_window_days=60,
            lang=lang,
            progress_cb=lambda f, m: _prog(0.15 + 0.78 * f, m),
        )
        analysis_uri, analysis_bnds = raster_to_map_overlay_png(
            dis_out["class_da"],
            src_epsg=target_epsg,
            is_rgb=False,
            discrete_rgba_map=build_slippy_rgba_map(dt_k),
            max_width=1800,
        )
        extra_syn_layers: list[dict[str, Any]] = []
        syn_metrics_dis: dict[str, Any] = {}
        if str(plan.get("fusion_mode") or "") == FUSION_SYNERGY_SAR_OPTICAL:
            _prog(0.92, "Dodajam najbližji jasen optični posnetek Sentinel-2 (RGB + NDWI)..." if lang == "sl" else "Attaching nearest clear Sentinel-2 optical scene (RGB + NDWI)...")
            extra_syn_layers, syn_metrics_dis = _attach_sar_optical_synergy(
                bbox_4326=bbox_4326,
                ref_date=ev_date,
                target_epsg=target_epsg,
                lang=lang,
            )
            syn_metrics_dis["sar_event_date"] = str(dis_out.get("date_event", ""))
            syn_metrics_dis["affected_area_ha"] = round(float((dis_out.get("summary") or {}).get("affected_area_ha", 0.0)), 2)

        base_out.update(
            {
                "kind": "disaster",
                "disaster_result": dis_out,
                "sat_overlay_uri": dis_out.get("overlay_uri_post"),
                "sat_overlay_bounds": dis_out.get("overlay_bounds_post"),
                "sat_overlay_uri_pre": dis_out.get("overlay_uri_pre"),
                "sat_overlay_bounds_pre": dis_out.get("overlay_bounds_pre"),
                "sat_date_str": str(dis_out.get("date_event", "")),
                "analysis_overlay_uri": analysis_uri,
                "analysis_overlay_bounds": analysis_bnds,
                "extra_overlay_layers": extra_syn_layers,
                "synergy_metrics": syn_metrics_dis,
                "tif_bytes": dis_out["tif_bytes"],
                "tif_filename": dis_out["tif_filename"],
            }
        )
        base_out["technical_summary"] = build_technical_summary(plan, base_out, lang=lang)
        base_out["analysis_context"] = build_analysis_context_dict(plan, base_out)
        _prog(1.0, "Zaključeno." if lang == "sl" else "Complete.")
        return base_out

    # --- D. Cloud-Free Temporal Median Composite ---
    if task == "cloud_free_composite":
        if _wants_gee_single:
            _gee_comp_out = _run_gee_composite_tile_path("cloud_free_composite")
            if _gee_comp_out is not None:
                return _gee_comp_out
        opt_sensor = SENSOR_LANDSAT if sensor == SENSOR_LANDSAT else SENSOR_S2
        _prog(0.20, "Iščem najčistejše posnetke za brezoblačni mozaik..." if lang == "sl" else "Searching clearest scenes for cloud-free composite...")
        items, df = search_scenes(
            sensor=opt_sensor,
            bbox_4326=bbox_4326,
            start_date=plan["start_date"],
            end_date=plan["end_date"],
            max_cloud_cover=35.0,
            exclude_l7_slc_off=(opt_sensor == SENSOR_LANDSAT),
            min_coverage_pct=85.0,
            interval_mode=INTERVAL_ALL,
        )
        if not items or df.empty:
            raise RuntimeError(
                f"Ni najdenih optičnih posnetkov za mozaik ({plan['start_date']} – {plan['end_date']})."
                if lang == "sl"
                else f"No optical scenes found for cloud-free composite ({plan['start_date']} – {plan['end_date']})."
            )
        comp_mode = "RGB_NIR"
        comp_obj, comp_meta = compute_cloud_free_composite(
            items=items,
            bbox_4326=bbox_4326,
            mode=comp_mode,
            target_epsg=target_epsg,
            resolution=max(res_m, 30 if opt_sensor == SENSOR_LANDSAT else 10),
            sensor=opt_sensor,
            max_scenes=6,
            progress_callback=lambda c, tot, d: _prog(0.28 + 0.62 * (c / max(tot, 1)), f"{d} ({c}/{tot})"),
        )
        if comp_obj is None:
            raise RuntimeError(
                "Brezoblačnega mozaika ni bilo mogoče sestaviti (preveč oblakov v izbranem obdobju)."
                if lang == "sl"
                else "Could not assemble cloud-free composite (too much cloud cover in period)."
            )
        sat_uri, sat_bnds = raster_to_map_overlay_png(
            comp_obj,
            src_epsg=target_epsg,
            is_rgb=True,
            bands=["B04", "B03", "B02"],
            use_percentile_stretch=True,
            gamma=1.0,
            max_width=1800,
        )
        tif_bytes = export_to_geotiff_bytes(comp_obj, target_epsg=target_epsg)
        tif_fname = f"AI_Composite_RGB_{plan['place_name']}_{comp_meta.get('date_start', '')}_{comp_meta.get('date_end', '')}_EPSG{epsg_num}.tif"
        gc.collect()
        base_out.update(
            {
                "kind": "cloud_free_composite",
                "scene_ds": comp_obj,
                "bands": ["B04", "B03", "B02"],
                "composite_meta": comp_meta,
                "sat_overlay_uri": sat_uri,
                "sat_overlay_bounds": sat_bnds,
                "tif_bytes": tif_bytes,
                "tif_filename": tif_fname,
            }
        )
        base_out["technical_summary"] = build_technical_summary(plan, base_out, lang=lang)
        base_out["analysis_context"] = build_analysis_context_dict(plan, base_out)
        _prog(1.0, "Zaključeno." if lang == "sl" else "Complete.")
        return base_out

    # --- E. 2-Date Before / After Change Comparison (Zoomable Swipe Map + Δ Stats) ---
    if task == "change_comparison":
        _prog(0.18, "Iščem par najčistejših posnetkov Prej / Potem..." if lang == "sl" else "Searching cleanest Before / After scene pair...")
        span_days = (
            datetime.strptime(plan["end_date"], "%Y-%m-%d").date()
            - datetime.strptime(plan["start_date"], "%Y-%m-%d").date()
        ).days
        int_mode = INTERVAL_YEARLY if span_days >= 360 else INTERVAL_ALL
        max_cc = 100.0 if sensor == SENSOR_S1 else 30.0
        items, df = search_scenes(
            sensor=sensor,
            bbox_4326=bbox_4326,
            start_date=plan["start_date"],
            end_date=plan["end_date"],
            max_cloud_cover=max_cc,
            exclude_l7_slc_off=(sensor == SENSOR_LANDSAT),
            min_coverage_pct=85.0,
            interval_mode=int_mode,
            target_season=SEASON_SUMMER,
        )
        if not items or len(items) < 2:
            items, df = search_scenes(
                sensor=sensor,
                bbox_4326=bbox_4326,
                start_date=plan["start_date"],
                end_date=plan["end_date"],
                max_cloud_cover=50.0 if sensor != SENSOR_S1 else 100.0,
                exclude_l7_slc_off=(sensor == SENSOR_LANDSAT),
                min_coverage_pct=70.0,
                interval_mode=INTERVAL_ALL,
            )
        if not items or len(items) < 2:
            raise RuntimeError(
                f"Za primerjavo sta potrebna vsaj 2 posnetka v obdobju {plan['start_date']} – {plan['end_date']}."
                if lang == "sl"
                else f"At least 2 scenes are required for comparison between {plan['start_date']} and {plan['end_date']}."
            )
        # Pick oldest and newest date in the matched list
        sorted_idx = sorted(range(len(df)), key=lambda i: str(df.iloc[i]["date_str"]))
        i_first, i_last = sorted_idx[0], sorted_idx[-1]
        chosen_groups = [items[i_first], items[i_last]]
        chosen_dates = [str(df.iloc[i_first]["date_str"]), str(df.iloc[i_last]["date_str"])]
        raw_by_date = df.attrs.get("raw_items_by_date") or {}
        all_cands = list(raw_by_date.values()) if isinstance(raw_by_date, dict) and raw_by_date else list(items)
        layer_m = str(plan["index_name"])
        _prog(0.50, f"Pripravljam primerjavo {chosen_dates[0]} ↔ {chosen_dates[-1]} ({layer_m})..." if lang == "sl" else f"Building {chosen_dates[0]} ↔ {chosen_dates[-1]} comparison ({layer_m})...")
        comp_res = render_multi_date_comparison(
            item_groups=chosen_groups,
            date_labels=chosen_dates,
            bbox_4326=bbox_4326,
            layer_mode=layer_m,
            target_epsg=target_epsg,
            resolution=float(max(res_m, 30 if sensor == SENSOR_LANDSAT else 10)),
            sensor=sensor,
            mask_clouds=(sensor != SENSOR_S1),
            all_candidates=all_cands,
            candidates_by_date=df.attrs.get("candidates_by_bucket"),
            auto_cloud_fallback=(sensor != SENSOR_S1),
            min_clear_pct=75.0,
        )
        diff_da = comp_res.get("diff_da")
        ch_summary = (
            compute_change_summary(
                diff_da,
                resolution_m=float(max(res_m, 30 if sensor == SENSOR_LANDSAT else 10)),
                threshold=2.0 if sensor == SENSOR_S1 else (2.0 if layer_m == "LST" else 0.15),
            )
            if diff_da is not None
            else {}
        )
        tif_bytes = export_to_geotiff_bytes(diff_da, target_epsg=target_epsg) if diff_da is not None else None
        r_dates = comp_res.get("dates") or chosen_dates
        tif_fname = f"AI_Delta_{layer_m}_{plan['place_name']}_{r_dates[0]}_to_{r_dates[-1]}_EPSG{epsg_num}.tif"
        gc.collect()
        base_out.update(
            {
                "kind": "change_comparison",
                "comparison_result": comp_res,
                "change_summary": ch_summary,
                "index_da": diff_da,
                "tif_bytes": tif_bytes,
                "tif_filename": tif_fname,
            }
        )
        base_out["technical_summary"] = build_technical_summary(plan, base_out, lang=lang)
        base_out["analysis_context"] = build_analysis_context_dict(plan, base_out)
        _prog(1.0, "Zaključeno." if lang == "sl" else "Complete.")
        return base_out

    # --- F. Multi-Temporal Time Series (+ Multi-Date Intermediate Frames, Swipe Map & Timelapse GIF) ---
    if task in ("time_series", "time_series_and_comparison") or (
        task == "change_comparison" and str(plan.get("fusion_mode") or "") == FUSION_TEMPORAL_LANDSAT_S2
    ):
        # Optional Google Earth Engine (GEE) server-side routing for large regional/continental or explicit GEE queries
        _q_norm_gee = _normalize_ascii(str(plan.get("user_query") or plan.get("explanation_sl") or "")).lower()
        _user_asked_gee = any(k in _q_norm_gee for k in ("google earth engine", "earth engine", " gee", "gee "))
        _is_large_for_gee = (
            _sfloat(plan.get("radius_m"), 0.0) >= 40_000.0
            or sensor in MODIS_SENSORS
            or _detect_continental_polar_region(_q_norm_gee, str(plan.get("place_name") or "")) is not None
        )
        _idx_for_gee = str(plan.get("index_name") or "NDVI").strip().upper()
        if is_gee_ready() and _idx_for_gee in GEE_SUPPORTED_INDICES and (_user_asked_gee or _is_large_for_gee):
            _prog(
                0.10,
                "🌍 Povezan z Google Earth Engine — zaganjam strežniško obdelavo..."
                if lang == "sl"
                else "🌍 Connected to Google Earth Engine — starting server-side analysis...",
            )
            _sy_gee = _parse_iso_date(plan.get("start_date"), date(2000, 1, 1)).year
            _ey_gee = _parse_iso_date(plan.get("end_date"), date.today()).year
            _gee_sensor_mode = "modis" if (_sfloat(plan.get("radius_m"), 0.0) >= 400_000.0 and _sy_gee >= 2000) else "auto_fusion"
            _gee_season = _resolve_ai_target_season(plan)
            gee_res: dict[str, Any] | None = None
            try:
                gee_res = gee_run_temporal_analysis(
                    bbox_4326=bbox_4326,
                    start_year=_sy_gee,
                    end_year=_ey_gee,
                    index_code=_idx_for_gee,
                    sensor_mode=_gee_sensor_mode,
                    target_season=_gee_season,
                    max_frames=7,
                    progress_cb=progress_cb,
                    lang=lang,
                    max_total_seconds=55.0,
                )
                if not isinstance(gee_res, dict) or len(gee_res.get("frames") or []) < 2:
                    raise TimeoutError("GEE returned fewer than 2 valid frames.")
            except Exception as _gee_exc:
                if is_gee_iam_permission_error(_gee_exc):
                    raise
                _est_area_km2 = ((2.0 * _sfloat(plan.get("radius_m"), 0.0)) ** 2) / 1e6
                _can_fallback_stac = bool(
                    _est_area_km2 <= 1_500.0
                    or sensor in MODIS_SENSORS
                    or _detect_continental_polar_region(_q_norm_gee, str(plan.get("place_name") or "")) is not None
                )
                if not _can_fallback_stac:
                    raise
                base_out["gee_fallback_note"] = (
                    "ℹ️ Google Earth Engine je bil preobremenjen; analiza je bila samodejno in hitro izvedena prek Planetary Computer (STAC)."
                    if lang == "sl"
                    else "ℹ️ Google Earth Engine was overloaded; the analysis was automatically and rapidly completed via Planetary Computer (STAC)."
                )
                gee_res = None

            if isinstance(gee_res, dict):
                _ts_gee = gee_res["ts_df"]
                _csv_gee = _ts_gee.to_csv(index=False).encode("utf-8-sig")
                _csv_fn_gee = f"GEE_{_idx_for_gee}_{plan['place_name']}_{_sy_gee}_{_ey_gee}.csv"
                _actual_s_list = list(gee_res.get("actual_sensors") or [])
                _actual_s_str = " + ".join(_actual_s_list) if _actual_s_list else "Landsat C2 L2 / Sentinel-2 SR"
                base_out["plan"]["fusion_rationale_sl"] = (
                    f"Za visokonatančno obdelavo območja je bila uporabljena strežniška platforma "
                    f"**Google Earth Engine (GEE)** ({_actual_s_str}), ki izračuna "
                    f"sezonske mediano-mozaike, Δ spremembe in površine v km² neposredno na Googlovih strežnikih."
                )
                base_out["plan"]["fusion_rationale_en"] = (
                    f"Server-side **Google Earth Engine (GEE)** processing ({_actual_s_str}) "
                    f"was used for high-accuracy large-scale computation of seasonal median composites, Δ change maps, "
                    f"and exact pixelArea() statistics in km² directly on Google's servers."
                )
                base_out.update(
                    {
                        "kind": "time_series_and_comparison" if len(gee_res["frames"]) >= 2 else "time_series",
                        "engine": "gee",
                        "gee_project_id": gee_res.get("gee_project_id", ""),
                        "adaptive_interval": "Letno",
                        "relevant_layers": ["RGB", _idx_for_gee] + list(gee_res.get("extra_indices") or []),
                        "extra_indices": list(gee_res.get("extra_indices") or []),
                        "ts_df": _ts_gee,
                        "csv_bytes": _csv_gee,
                        "csv_filename": _csv_fn_gee,
                        "frames": gee_res["frames"],
                        "default_t1_index": gee_res["default_t1_index"],
                        "excluded_archive_dates": gee_res["excluded_archive_dates"],
                        "timelapse_rgb_gif_bytes": gee_res["timelapse_rgb_gif_bytes"],
                        "timelapse_index_gif_bytes": gee_res["timelapse_index_gif_bytes"],
                        "comparison_rgb": None,
                        "comparison_index": None,
                        "comparison_result": None,
                        "change_summary": gee_res["change_summary"],
                        "delta_overlay_uri": gee_res["delta_overlay_uri"],
                        "delta_overlay_bounds": gee_res["delta_overlay_bounds"],
                        "delta_vmin": gee_res["delta_vmin"],
                        "delta_vmax": gee_res["delta_vmax"],
                        "delta_cmap": gee_res["delta_cmap"],
                        "reduce_scale_m": gee_res.get("reduce_scale_m", 60),
                        "actual_sensors": _actual_s_list,
                        "actual_start_date": gee_res.get("actual_start_date", ""),
                        "actual_end_date": gee_res.get("actual_end_date", ""),
                        "actual_resolution_m": gee_res.get("actual_resolution_m", gee_res.get("reduce_scale_m", 60)),
                        "actual_aoi_area_km2": gee_res.get("actual_aoi_area_km2"),
                        "synergy_metrics": {
                            "fusion_type": "gee_server_side",
                            "engine": "gee",
                            "used_sensors": _actual_s_list,
                            "reduce_scale_m": gee_res.get("reduce_scale_m", 60),
                            "total_frames": len(gee_res["frames"]),
                        },
                    }
                )
                reconcile_executed_metadata(base_out["plan"], base_out)
                base_out["technical_summary"] = build_technical_summary(base_out["plan"], base_out, lang=lang)
                base_out["analysis_context"] = build_analysis_context_dict(base_out["plan"], base_out)
                _prog(1.0, "Zaključeno." if lang == "sl" else "Complete.")
                return base_out
        if _user_asked_gee and not is_gee_ready():
            base_out["gee_fallback_note"] = (
                "Opomba: Google Earth Engine še ni nastavljen v stranski vrstici, zato je bila analiza samodejno izvedena prek Microsoft Planetary Computer (STAC/MODIS)."
                if lang == "sl"
                else "Note: Google Earth Engine is not configured in the sidebar yet, so the analysis ran automatically via Microsoft Planetary Computer (STAC/MODIS)."
            )

        if str(plan.get("fusion_mode") or "") == FUSION_TEMPORAL_LANDSAT_S2:
            return execute_temporal_fusion(
                plan,
                base_out=base_out,
                bbox_4326=bbox_4326,
                target_epsg=target_epsg,
                lang=lang,
                progress_cb=progress_cb,
            )
        adaptive_interval = choose_adaptive_interval(
            plan["start_date"],
            plan["end_date"],
            user_requested_interval=(plan.get("interval") if plan.get("interval_explicit") else None),
        )
        base_out["plan"]["interval"] = adaptive_interval
        _prog(
            0.14,
            f"Iščem satelitski arhiv ({adaptive_interval})..."
            if lang == "sl"
            else f"Searching satellite archive ({adaptive_interval})...",
        )
        interval_key = INTERVAL_LABEL_TO_KEY.get(adaptive_interval, INTERVAL_YEARLY)
        ai_target_season = _resolve_ai_target_season(plan)
        max_cc = 100.0 if sensor == SENSOR_S1 else 25.0
        items, df = search_scenes(
            sensor=sensor,
            bbox_4326=bbox_4326,
            start_date=plan["start_date"],
            end_date=plan["end_date"],
            max_cloud_cover=max_cc,
            exclude_l7_slc_off=(sensor == SENSOR_LANDSAT),
            min_coverage_pct=DEFAULT_MIN_AOI_COVERAGE_PCT,
            interval_mode=interval_key,
            target_season=ai_target_season,
        )
        if not items or df.empty:
            items, df = search_scenes(
                sensor=sensor,
                bbox_4326=bbox_4326,
                start_date=plan["start_date"],
                end_date=plan["end_date"],
                max_cloud_cover=45.0 if sensor != SENSOR_S1 else 100.0,
                exclude_l7_slc_off=(sensor == SENSOR_LANDSAT),
                min_coverage_pct=70.0,
                interval_mode=interval_key,
                target_season=ai_target_season,
            )
        if not items or df.empty:
            raise RuntimeError(
                "Za izbrano obdobje in lokacijo ni bilo najdenih posnetkov za časovno vrsto."
                if lang == "sl"
                else "No scenes found for the requested time series period and location."
            )
        # Smart AI-chat epoch cap (<= 10 evenly-spaced clearest epochs for ~25-45s end-to-end speed)
        max_ts_epochs = 10
        if len(items) > max_ts_epochs:
            pick_idx = np.linspace(0, len(items) - 1, max_ts_epochs, dtype=int)
            items = [items[i] for i in pick_idx]
            df = df.iloc[pick_idx].reset_index(drop=True)

        want_visuals = bool(
            task == "time_series_and_comparison"
            or plan.get("include_comparison")
            or len(items) >= 2
        )
        ts_prog_span = 0.36 if want_visuals else 0.72

        def _ts_cb(cur: int, total: int, d_str: str) -> None:
            _prog(0.18 + ts_prog_span * (cur / max(total, 1)), f"{d_str} ({cur}/{total})")

        area_est_km2 = ((2.0 * float(plan["radius_m"])) ** 2) / 1e6
        eff_ts_res = _compute_ai_chat_resolution_m(
            area_est_km2, sensor, res_m, explicit=bool(plan.get("resolution_explicit"))
        )
        ts_df = extract_time_series(
            items=items,
            bbox_4326=bbox_4326,
            index_name=plan["index_name"],
            target_epsg=target_epsg,
            resolution=eff_ts_res,
            mask_clouds=(sensor != SENSOR_S1),
            progress_callback=_ts_cb,
            sensor=sensor,
            candidates_by_date=df.attrs.get("candidates_by_bucket"),
        )
        if ts_df.empty:
            raise RuntimeError(
                "Noben posnetek v obdobju ni imel dovolj ne-oblačnih pikslov za časovno vrsto."
                if lang == "sl"
                else "No scenes had enough cloud-free pixels to build the time series."
            )

        csv_bytes = ts_df.to_csv(index=False).encode("utf-8")
        csv_fname = f"AI_TimeSeries_{plan['index_name']}_{plan['place_name']}_{plan['start_date']}_{plan['end_date']}.csv"

        # Step B: Build chronological multi-date frame stack (RGB + Index, 4-thread parallel, lazy GIF)
        frames: list[dict[str, Any]] = []
        gif_rgb_bytes: bytes | None = None
        gif_idx_bytes: bytes | None = None
        comp_rgb: dict[str, Any] | None = None
        comp_idx: dict[str, Any] | None = None
        ch_summary: dict[str, Any] = {}
        diff_da = None
        da_last = None
        tif_bytes: bytes | None = None
        tif_fname: str | None = None

        delta_uri: str | None = None
        delta_bnds: list[list[float]] | None = None
        delta_vmin: float = -0.5
        delta_vmax: float = 0.5
        delta_cmap: str = "RdBu"
        glacier_class_uri: str | None = None
        glacier_class_bounds: list[list[float]] | None = None
        glacier_change_stats: dict[str, float] | None = None
        layer_m = str(plan["index_name"])
        relevant_layers = get_relevant_indices(layer_m, task)
        extra_idx_list = [l for l in relevant_layers if l not in ("RGB", "SAR", layer_m)]
        wants_gif = _wants_eager_timelapse_gif(plan)

        if want_visuals and len(ts_df) >= 2:
            raw_by_date = df.attrs.get("raw_items_by_date") or {}
            date_to_group: dict[str, Any] = {}
            for i_row in range(min(len(items), len(df))):
                date_to_group[str(df.iloc[i_row]["date_str"])] = items[i_row]
            if isinstance(raw_by_date, dict):
                for dk, dv in raw_by_date.items():
                    date_to_group.setdefault(str(dk), dv)

            ts_dates_sorted = [str(d) for d in ts_df["date_str"].tolist()]
            matched_groups: list[Any] = []
            matched_dates: list[str] = []
            for d_str in ts_dates_sorted:
                grp = date_to_group.get(d_str)
                if grp is not None:
                    matched_groups.append(grp)
                    matched_dates.append(d_str)
            if len(matched_groups) < 2:
                matched_groups = list(items)
                matched_dates = [str(df.iloc[i]["date_str"]) for i in range(min(len(items), len(df)))]

            all_cands = list(raw_by_date.values()) if isinstance(raw_by_date, dict) and raw_by_date else list(items)
            low_ram = is_low_ram_cloud()
            max_vis_frames = 8 if low_ram else 10
            safe_res, _ = get_safe_processing_resolution(eff_ts_res, area_est_km2, sensor=sensor)
            vis_res_m = float(max(safe_res, eff_ts_res))

            def _vis_cb(cur: int, total: int, d_str: str) -> None:
                _prog(
                    0.56 + 0.36 * (cur / max(total, 1)),
                    f"Nalagam vmesni posnetek {d_str} ({cur}/{total})..."
                    if lang == "sl"
                    else f"Loading intermediate scene {d_str} ({cur}/{total})...",
                )

            mf_out = build_multidate_visual_frames(
                item_groups=matched_groups,
                date_labels=matched_dates,
                bbox_4326=bbox_4326,
                index_name=layer_m,
                target_epsg=target_epsg,
                resolution=vis_res_m,
                sensor=sensor,
                extra_indices=extra_idx_list,
                max_frames=max_vis_frames,
                all_candidates=all_cands,
                candidates_by_date=df.attrs.get("candidates_by_bucket"),
                auto_cloud_fallback=(sensor != SENSOR_S1),
                min_clear_pct=75.0,
                max_thumb_width=640 if low_ram else 760,
                overlay_max_width=1000 if low_ram else 1500,
                default_fps=1.5,
                build_gifs=wants_gif,
                max_workers=4,
                progress_callback=_vis_cb,
            )
            frames = list(mf_out.get("frames") or [])

            # HARD GUARANTEE: if strict cloud threshold yielded < 2 frames, retry earliest & latest pair cleanly
            if len(frames) < 2 and len(matched_groups) >= 2:
                mf_out = build_multidate_visual_frames(
                    item_groups=[matched_groups[0], matched_groups[-1]],
                    date_labels=[matched_dates[0], matched_dates[-1]],
                    bbox_4326=bbox_4326,
                    index_name=layer_m,
                    target_epsg=target_epsg,
                    resolution=vis_res_m,
                    sensor=sensor,
                    extra_indices=extra_idx_list,
                    max_frames=2,
                    all_candidates=all_cands,
                    auto_cloud_fallback=False,
                    min_clear_pct=10.0,
                    max_thumb_width=640 if low_ram else 760,
                    overlay_max_width=1000 if low_ram else 1500,
                    default_fps=1.5,
                    build_gifs=wants_gif,
                    max_workers=4,
                )
                frames = list(mf_out.get("frames") or [])

            gif_rgb_bytes = mf_out.get("timelapse_rgb_gif_bytes")
            gif_idx_bytes = mf_out.get("timelapse_index_gif_bytes")
            diff_da = mf_out.get("diff_da")
            da_last = mf_out.get("da_last")
            delta_uri = mf_out.get("delta_overlay_uri")
            delta_bnds = mf_out.get("delta_overlay_bounds")
            delta_vmin = float(mf_out.get("delta_vmin", -0.5))
            delta_vmax = float(mf_out.get("delta_vmax", 0.5))
            delta_cmap = str(mf_out.get("delta_cmap") or "RdBu")
            glacier_class_uri = mf_out.get("glacier_class_uri")
            glacier_class_bounds = mf_out.get("glacier_class_bounds")
            glacier_change_stats = mf_out.get("glacier_change_stats")
            mf_reps = list(mf_out.get("replacements") or [])

            default_t1_idx_ss = int(mf_out.get("default_t1_index", get_default_reliable_t1_index(frames)))
            if len(frames) >= 2 and default_t1_idx_ss >= len(frames) - 1:
                default_t1_idx_ss = 0
            if len(frames) >= 2:
                f0, f_last = frames[default_t1_idx_ss], frames[-1]
                if f0.get("rgb_overlay_uri") and f_last.get("rgb_overlay_uri"):
                    comp_rgb = {
                        "dates": [f0["date"], f_last["date"]],
                        "overlay_uris": [f0["rgb_overlay_uri"], f_last["rgb_overlay_uri"]],
                        "overlay_bounds": [f0["bounds_4326"], f_last["bounds_4326"]],
                        "replacements": mf_reps,
                    }
                if f0.get("index_overlay_uri") and f_last.get("index_overlay_uri"):
                    comp_idx = {
                        "dates": [f0["date"], f_last["date"]],
                        "overlay_uris": [f0["index_overlay_uri"], f_last["index_overlay_uri"]],
                        "overlay_bounds": [f0["bounds_4326"], f_last["bounds_4326"]],
                        "replacements": mf_reps,
                        "diff_da": diff_da,
                    }

            if diff_da is not None:
                ch_summary = compute_change_summary(
                    diff_da,
                    resolution_m=vis_res_m,
                    threshold=2.0 if sensor == SENSOR_S1 else (2.0 if layer_m == "LST" else 0.15),
                    index_name=layer_m,
                )
                tif_bytes = export_to_geotiff_bytes(diff_da, target_epsg=target_epsg)
                r_d0 = frames[default_t1_idx_ss]["date"] if frames else ts_dates_sorted[0]
                r_d1 = frames[-1]["date"] if frames else ts_dates_sorted[-1]
                tif_fname = f"AI_Delta_{layer_m}_{plan['place_name']}_{r_d0}_to_{r_d1}_EPSG{epsg_num}.tif"

        excluded_archive_dates_ss: list[str] = sorted(
            {
                str(f.get("date"))
                for f in frames
                if isinstance(f, dict) and f.get("analysis_reliable") is False and f.get("date")
            }
            | (
                set(ts_df.loc[~ts_df["analysis_reliable"].astype(bool), "date_str"].astype(str).tolist())
                if "analysis_reliable" in ts_df.columns
                else set()
            )
        )
        result_kind = (
            "time_series_and_comparison"
            if (len(frames) >= 2 or comp_rgb is not None or comp_idx is not None)
            else "time_series"
        )
        gc.collect()
        base_out.update(
            {
                "kind": result_kind,
                "adaptive_interval": adaptive_interval,
                "relevant_layers": relevant_layers,
                "extra_indices": extra_idx_list,
                "ts_df": ts_df,
                "csv_bytes": csv_bytes,
                "csv_filename": csv_fname,
                "frames": frames,
                "default_t1_index": get_default_reliable_t1_index(frames),
                "excluded_archive_dates": excluded_archive_dates_ss,
                "timelapse_rgb_gif_bytes": gif_rgb_bytes,
                "timelapse_index_gif_bytes": gif_idx_bytes,
                "comparison_rgb": comp_rgb,
                "comparison_index": comp_idx,
                "comparison_result": comp_idx or comp_rgb,
                "change_summary": ch_summary,
                "delta_overlay_uri": delta_uri,
                "delta_overlay_bounds": delta_bnds,
                "delta_vmin": delta_vmin,
                "delta_vmax": delta_vmax,
                "delta_cmap": delta_cmap,
                "glacier_class_uri": glacier_class_uri,
                "glacier_class_bounds": glacier_class_bounds,
                "glacier_change_stats": glacier_change_stats,
                "da_last": da_last,
                "index_da": diff_da if diff_da is not None else da_last,
                "tif_bytes": tif_bytes,
                "tif_filename": tif_fname,
            }
        )
        base_out["technical_summary"] = build_technical_summary(plan, base_out, lang=lang)
        base_out["analysis_context"] = build_analysis_context_dict(plan, base_out)
        _prog(1.0, "Zaključeno." if lang == "sl" else "Complete.")
        return base_out

    # --- G. Single-Date Spectral Index (incl. NDSI+DEM Snowline & LST °C) or RGB Scene ---
    if str(plan.get("fusion_mode") or "") == FUSION_SYNERGY_OPTICAL_THERMAL:
        return _execute_optical_thermal_synergy(
            plan,
            base_out=base_out,
            bbox_4326=bbox_4326,
            target_epsg=target_epsg,
            lang=lang,
            progress_cb=progress_cb,
        )

    if task == "scene_rgb" and _wants_gee_single:
        _gee_rgb_out = _run_gee_composite_tile_path("scene_rgb")
        if _gee_rgb_out is not None:
            return _gee_rgb_out

    if (
        task == "spectral_index"
        and _wants_gee_single
        and sensor != SENSOR_S1
        and str(plan.get("index_name") or "").strip().upper() in GEE_SUPPORTED_INDICES
    ):
        _idx_u = str(plan["index_name"]).strip().upper()
        _prog(
            0.22,
            f"🌍 Povezujem se z Google Earth Engine ({SENSOR_META.get(sensor, {}).get('short_name', sensor)} · {_idx_u})..."
            if lang == "sl"
            else f"🌍 Connecting to Google Earth Engine ({SENSOR_META.get(sensor, {}).get('short_name', sensor)} · {_idx_u})...",
        )
        _gee_idx_res: dict[str, Any] | None = None
        try:
            _gee_idx_res = gee_compute_spectral_index_map(
                bbox_4326,
                sensor=sensor,
                index_name=_idx_u,
                start_date=plan["start_date"],
                end_date=plan["end_date"],
                max_cloud_pct=float(plan.get("max_cloud", 25.0)),
                progress_cb=lambda msg: _prog(0.55, str(msg)),
            )
        except Exception as _g_exc:
            if is_gee_iam_permission_error(_g_exc) or aoi_area_km2 > 1500.0:
                raise
            base_out["gee_fallback_note"] = (
                "ℹ️ Google Earth Engine je bil preobremenjen; analiza je bila samodejno izvedena prek Planetary Computer (STAC)."
                if lang == "sl"
                else "ℹ️ Google Earth Engine was overloaded; the analysis fell back automatically to Planetary Computer (STAC)."
            )
            _gee_idx_res = None

        if isinstance(_gee_idx_res, dict) and _gee_idx_res.get("tile_url"):
            _earliest_i = str(_gee_idx_res.get("earliest_scene_date") or _gee_idx_res.get("start_date") or plan["start_date"])
            _latest_i = str(_gee_idx_res.get("latest_scene_date") or _gee_idx_res.get("end_date") or plan["end_date"])
            _n_sc_i = int(_gee_idx_res.get("n_scenes") or 0)
            _sc_m_i = int(_gee_idx_res.get("scale_m") or res_m)
            _ar_km2_i = float(_gee_idx_res.get("area_km2") or aoi_area_km2)
            _s_short_i = str(SENSOR_META.get(sensor, {}).get("short_name", sensor))
            _st_raw = dict(_gee_idx_res.get("stats") or {})
            _st_raw.setdefault("valid_area_ha", round(_ar_km2_i * 100.0, 2))
            _st_raw.setdefault("valid_pct", 100.0)
            base_out.update(
                {
                    "kind": "spectral_index",
                    "engine": "gee",
                    "gee_tile_res": _gee_idx_res,
                    "stats": _st_raw,
                    "class_breakdown": list(_gee_idx_res.get("class_breakdown") or []),
                    "snow_stats": None,
                    "date_str": _latest_i,
                    "sat_date_str": _latest_i,
                    "latest_scene_date": _latest_i,
                    "earliest_scene_date": _earliest_i,
                    "recent_scene_dates": list(_gee_idx_res.get("recent_scene_dates") or []),
                    "tile": f"GEE ({_n_sc_i} posnetkov)" if lang == "sl" else f"GEE ({_n_sc_i} scenes)",
                    "actual_sensors": [_s_short_i],
                    "actual_start_date": _earliest_i,
                    "actual_end_date": _latest_i,
                    "actual_resolution_m": _sc_m_i,
                    "actual_aoi_area_km2": _ar_km2_i,
                }
            )
            reconcile_executed_metadata(base_out["plan"], base_out)
            base_out["technical_summary"] = build_technical_summary(base_out["plan"], base_out, lang=lang)
            base_out["analysis_context"] = build_analysis_context_dict(base_out["plan"], base_out)
            _prog(1.0, "Zaključeno." if lang == "sl" else "Complete.")
            return base_out

    _prog(0.22, "Iščem najčistejši satelitski posnetek..." if lang == "sl" else "Searching for the clearest satellite scene...")
    max_cc = 100.0 if sensor == SENSOR_S1 else 20.0
    items, df = search_scenes(
        sensor=sensor,
        bbox_4326=bbox_4326,
        start_date=plan["start_date"],
        end_date=plan["end_date"],
        max_cloud_cover=max_cc,
        exclude_l7_slc_off=(sensor == SENSOR_LANDSAT),
        min_coverage_pct=DEFAULT_MIN_AOI_COVERAGE_PCT,
        interval_mode=INTERVAL_ALL,
    )
    if not items or df.empty:
        items, df = search_scenes(
            sensor=sensor,
            bbox_4326=bbox_4326,
            start_date=plan["start_date"],
            end_date=plan["end_date"],
            max_cloud_cover=45.0 if sensor != SENSOR_S1 else 100.0,
            exclude_l7_slc_off=(sensor == SENSOR_LANDSAT),
            min_coverage_pct=70.0,
            interval_mode=INTERVAL_ALL,
        )
    if not items or df.empty:
        raise RuntimeError(
            f"Ni najdenega posnetka za {plan['place_name']} v obdobju {plan['start_date']} – {plan['end_date']}."
            if lang == "sl"
            else f"No scene found for {plan['place_name']} between {plan['start_date']} and {plan['end_date']}."
        )

    # Pick clearest scene (lowest cloud cover, then highest AOI coverage)
    best_i = 0
    if sensor != SENSOR_S1:
        cc_vals = df["cloud_cover"].fillna(50.0).to_numpy()
        best_i = int(np.argmin(cc_vals))
    best_group = items[best_i]
    best_row = df.iloc[best_i]
    date_str = str(best_row["date_str"])
    tile_str = str(best_row.get("mgrs_tile", ""))

    if task == "spectral_index":
        _prog(0.55, f"Prenašam pasove in računam {plan['index_name']} ({date_str})..." if lang == "sl" else f"Streaming bands and computing {plan['index_name']} ({date_str})...")
        sat_uri: str | None = None
        sat_bnds: list[list[float]] | None = None
        snow_stats: dict[str, Any] | None = None
        if sensor == SENSOR_S1:
            ds = load_scene(
                sensor=sensor,
                item=best_group,
                bbox_4326=bbox_4326,
                bands=["vv"],
                target_epsg=target_epsg,
                resolution=res_m,
            )
            idx_da = ds["VV"]
            try:
                sat_uri, sat_bnds = raster_to_map_overlay_png(
                    ds["VV"],
                    src_epsg=target_epsg,
                    is_rgb=False,
                    cmap_name="Greys_r",
                    vmin=-22.0,
                    vmax=-2.0,
                    max_width=1800,
                )
            except Exception:
                sat_uri, sat_bnds = None, None
        else:
            req_bands = get_required_bands_for_sensor(
                sensor=sensor,
                metric_name=plan["index_name"],
                include_cloud_mask=True,
            )
            rel_layers = get_relevant_indices(plan["index_name"], task)
            comp_codes = [c for c in rel_layers if c not in ("RGB", "SAR", plan["index_name"])]
            # Fetch True Color RGB + primary + complementary index bands in ONE single STAC request
            extra_b = ["B04", "B03", "B02"]
            if plan["index_name"] == "NDSI":
                extra_b.append("B08")
            for cc in comp_codes:
                if cc == "SWIR":
                    extra_b.extend(["B12", "B08", "B04"])
                elif cc in SPECTRAL_INDICES:
                    extra_b.extend(get_required_bands_for_sensor(sensor, cc, include_cloud_mask=False))
            fetch_bands = list(dict.fromkeys([*req_bands, *extra_b]))
            ds = load_scene(
                sensor=sensor,
                item=best_group,
                bbox_4326=bbox_4326,
                bands=fetch_bands,
                target_epsg=target_epsg,
                resolution=res_m,
            )
            try:
                if all(b in ds.data_vars for b in ("B04", "B03", "B02")):
                    sat_uri, sat_bnds = raster_to_map_overlay_png(
                        ds,
                        src_epsg=target_epsg,
                        is_rgb=True,
                        bands=["B04", "B03", "B02"],
                        use_percentile_stretch=True,
                        gamma=1.0,
                        max_width=1800,
                    )
            except Exception:
                sat_uri, sat_bnds = None, None
            ds_masked, _ = apply_cloud_mask(ds, sensor=sensor)
            idx_da = compute_index(ds_masked, plan["index_name"])
            extra_overlay_layers: list[dict[str, Any]] = []
            for cc in comp_codes:
                try:
                    if cc == "SWIR" and all(b in ds.data_vars for b in ("B12", "B08", "B04")):
                        sw_u, sw_b = raster_to_map_overlay_png(
                            ds, src_epsg=target_epsg, is_rgb=True, bands=["B12", "B08", "B04"], max_width=1400
                        )
                        extra_overlay_layers.append({"code": "SWIR", "name": f"🔥 SWIR ({date_str})", "image": sw_u, "bounds": sw_b})
                    elif cc in SPECTRAL_INDICES:
                        c_da = compute_index(ds_masked, cc)
                        c_sp = SPECTRAL_INDICES[cc]
                        c_u, c_b = raster_to_map_overlay_png(
                            c_da,
                            src_epsg=target_epsg,
                            is_rgb=False,
                            cmap_name=str(c_sp["cmap"]),
                            vmin=float(c_sp["vmin"]),
                            vmax=float(c_sp["vmax"]),
                            max_width=1400,
                        )
                        extra_overlay_layers.append({"code": cc, "name": f"📊 {cc} ({date_str})", "image": c_u, "bounds": c_b})
                        del c_da
                except Exception:
                    pass
            synergy_metrics_sp: dict[str, Any] = {}
            if plan["index_name"] == "NDSI" or str(plan.get("fusion_mode") or "") == FUSION_SYNERGY_OPTICAL_DEM:
                try:
                    dem_sn = load_copernicus_dem(bbox_4326=bbox_4326, target_epsg=target_epsg, resolution=30.0)
                    dem_deriv = compute_terrain_derivatives(dem_sn)
                    d_st = dem_deriv["stats"]
                    synergy_metrics_sp = {
                        "fusion_type": FUSION_SYNERGY_OPTICAL_DEM,
                        "dem_min_m": round(float(d_st.get("min_h", 0.0)), 1),
                        "dem_mean_m": round(float(d_st.get("mean_h", 0.0)), 1),
                        "dem_max_m": round(float(d_st.get("max_h", 0.0)), 1),
                        "dem_mean_slope_deg": round(float(d_st.get("mean_slope", 0.0)), 1),
                    }
                    hs_u, hs_b = raster_to_map_overlay_png(
                        dem_deriv["hillshade"],
                        src_epsg=target_epsg,
                        is_rgb=False,
                        cmap_name="Greys_r",
                        vmin=0.0,
                        vmax=255.0,
                        max_width=1400,
                    )
                    extra_overlay_layers.append(
                        {"code": "DEM_HS", "name": "🏔️ Copernicus DEM Hillshade (30 m)", "image": hs_u, "bounds": hs_b}
                    )
                    if plan["index_name"] == "NDSI":
                        _, sn_dict = compute_snow_glacier_stats(ds_masked, dem_da=dem_sn, resolution_m=float(res_m))
                        snow_stats = {
                            k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                            for k, v in sn_dict.items()
                        }
                        if snow_stats.get("snowline_m") is not None:
                            synergy_metrics_sp["snowline_m"] = snow_stats["snowline_m"]
                except Exception:
                    snow_stats = None
        if sensor == SENSOR_S1:
            extra_overlay_layers = []
            synergy_metrics_sp = {}
            if str(plan.get("fusion_mode") or "") == FUSION_SYNERGY_SAR_OPTICAL:
                try:
                    ref_d = datetime.strptime(date_str[:10], "%Y-%m-%d").date()
                except Exception:
                    ref_d = date.today()
                extra_overlay_layers, synergy_metrics_sp = _attach_sar_optical_synergy(
                    bbox_4326=bbox_4326,
                    ref_date=ref_d,
                    target_epsg=target_epsg,
                    lang=lang,
                )

        idx_key = str(plan["index_name"])
        spec_ai = (
            SAR_METRICS.get(idx_key, SAR_METRICS["VV"])
            if sensor == SENSOR_S1
            else SPECTRAL_INDICES.get(idx_key, SPECTRAL_INDICES["NDVI"])
        )
        analysis_uri, analysis_bnds = raster_to_map_overlay_png(
            idx_da,
            src_epsg=target_epsg,
            is_rgb=False,
            cmap_name=str(spec_ai["cmap"]),
            vmin=float(spec_ai["vmin"]),
            vmax=float(spec_ai["vmax"]),
            max_width=1800,
        )
        stats = compute_index_stats(idx_da, resolution_m=float(res_m))
        tif_bytes = export_to_geotiff_bytes(idx_da, target_epsg=target_epsg)
        tif_fname = f"AI_{plan['index_name']}_{plan['place_name']}_{date_str}_EPSG{epsg_num}_{res_m}m.tif"
        gc.collect()
        base_out.update(
            {
                "kind": "spectral_index",
                "index_da": idx_da,
                "stats": stats,
                "snow_stats": snow_stats,
                "date_str": date_str,
                "sat_date_str": date_str,
                "latest_scene_date": date_str,
                "tile": tile_str,
                "sat_overlay_uri": sat_uri,
                "sat_overlay_bounds": sat_bnds,
                "analysis_overlay_uri": analysis_uri,
                "analysis_overlay_bounds": analysis_bnds,
                "extra_overlay_layers": extra_overlay_layers,
                "synergy_metrics": synergy_metrics_sp,
                "tif_bytes": tif_bytes,
                "tif_filename": tif_fname,
            }
        )
        base_out["technical_summary"] = build_technical_summary(plan, base_out, lang=lang)
        base_out["analysis_context"] = build_analysis_context_dict(plan, base_out)
        _prog(1.0, "Zaključeno." if lang == "sl" else "Complete.")
        return base_out

    # Scene RGB
    _prog(0.55, f"Prenašam RGB posnetek ({date_str})..." if lang == "sl" else f"Streaming RGB scene ({date_str})...")
    rgb_bands = ["vv", "vh"] if sensor == SENSOR_S1 else ["B04", "B03", "B02"]
    rgb_vars = ["VV", "VH"] if sensor == SENSOR_S1 else ["B04", "B03", "B02"]
    ds_rgb = load_scene(
        sensor=sensor,
        item=best_group,
        bbox_4326=bbox_4326,
        bands=rgb_bands,
        target_epsg=target_epsg,
        resolution=res_m,
    )
    sat_uri, sat_bnds = raster_to_map_overlay_png(
        ds_rgb,
        src_epsg=target_epsg,
        is_rgb=True,
        bands=rgb_vars,
        use_percentile_stretch=True,
        gamma=1.0,
        max_width=1800,
    )
    tif_bytes = export_to_geotiff_bytes(ds_rgb[rgb_vars], target_epsg=target_epsg)
    tif_fname = f"AI_RGB_{plan['place_name']}_{date_str}_EPSG{epsg_num}_{res_m}m.tif"
    gc.collect()
    base_out.update(
        {
            "kind": "scene_rgb",
            "scene_ds": ds_rgb,
            "bands": rgb_vars,
            "date_str": date_str,
            "sat_date_str": date_str,
            "latest_scene_date": date_str,
            "tile": tile_str,
            "sat_overlay_uri": sat_uri,
            "sat_overlay_bounds": sat_bnds,
            "tif_bytes": tif_bytes,
            "tif_filename": tif_fname,
        }
    )
    base_out["technical_summary"] = build_technical_summary(plan, base_out, lang=lang)
    base_out["analysis_context"] = build_analysis_context_dict(plan, base_out)
    _prog(1.0, "Zaključeno." if lang == "sl" else "Complete.")
    return base_out


# ---------------------------------------------------------------------------
# Multi-Turn Conversational EO Agent (Router + Rich Response Generator)
# ---------------------------------------------------------------------------
def build_gemini_failover_candidates(
    selected_model: str | None = None,
    *,
    free_api_key: str | None = None,
    paid_api_key: str | None = None,
) -> list[tuple[str, str, str]]:
    """Build ordered ``(tier_name, api_key, model_id)`` failover candidates.

    For ``gemini-4-hydrogen`` (default), the exact priority order is:
    1. ``(free,  gemini-4-hydrogen)``
    2. ``(paid,  gemini-4-hydrogen)``
    3. ``(paid,  gemini-3.8-flash)``
    4. ``(free,  gemini-3.8-flash)``
    5. ``(paid,  gemini-3.6-flash)``
    (plus ``(free, gemini-3.6-flash)`` if only a Free key is configured).
    """
    keys = get_gemini_api_keys(free_key=free_api_key, paid_key=paid_api_key)
    free_k = str(keys.get("free_key") or "").strip()
    paid_k = str(keys.get("paid_key") or "").strip()

    req_model = resolve_gemini_model_id(selected_model)
    model_chain = build_model_priority_chain(req_model)

    raw_candidates: list[tuple[str, str, str]] = []
    # Primary model: Free first, then Paid immediately BEFORE downgrading models
    if free_k:
        raw_candidates.append(("free", free_k, model_chain[0]))
    if paid_k:
        raw_candidates.append(("paid", paid_k, model_chain[0]))

    # Fallback models: Paid first (higher reliability/quota), then Free
    for fb_idx, fb_model in enumerate(model_chain[1:]):
        if paid_k:
            raw_candidates.append(("paid", paid_k, fb_model))
        if free_k and (fb_idx == 0 or not paid_k):
            raw_candidates.append(("free", free_k, fb_model))

    # Deduplicate identical (api_key, model_id) pairs while preserving order
    out: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for tier_name, k_val, m_id in raw_candidates:
        sig = (k_val, m_id)
        if sig not in seen:
            seen.add(sig)
            out.append((tier_name, k_val, m_id))
    return out


def _call_gemini_with_failover(
    payload: dict[str, Any],
    *,
    free_api_key: str | None = None,
    paid_api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
    timeout: int = 30,
    request_fn: Callable[..., Any] | None = None,
    resolve_live_ids: bool = True,
) -> dict[str, Any]:
    """Centralized Gemini REST caller with Free-to-Paid API key failover and modern model priority chain.

    Execution order (for default ``gemini-4-hydrogen``):
    1. ``(free,  gemini-4-hydrogen)``
    2. ``(paid,  gemini-4-hydrogen)``  — tries Paid key on the SAME flagship model BEFORE downgrading!
    3. ``(paid,  gemini-3.8-flash)``
    4. ``(free,  gemini-3.8-flash)``
    5. ``(paid,  gemini-3.6-flash)``

    Never exposes raw API keys in notes or error messages.
    Returns ``{"text", "used_model", "api_tier", "failover_note_sl", "failover_note_en"}``.
    """
    candidates = build_gemini_failover_candidates(
        model,
        free_api_key=free_api_key,
        paid_api_key=paid_api_key,
    )
    if not candidates:
        raise RuntimeError("No Gemini API key configured (Free or Paid).")

    req_model = resolve_gemini_model_id(model)
    post_fn = request_fn or requests.post

    last_err_summary = "unknown error"
    switched_to_paid_from_free = False
    has_paid = any(t_name == "paid" for t_name, _, _ in candidates)

    def _strip_thinking_cfg(raw_p: dict[str, Any]) -> dict[str, Any]:
        p_copy = dict(raw_p)
        gc_raw = p_copy.get("generationConfig")
        if isinstance(gc_raw, dict) and "thinkingConfig" in gc_raw:
            gc_new = {k: v for k, v in gc_raw.items() if k != "thinkingConfig"}
            p_copy["generationConfig"] = gc_new
        return p_copy

    for tier_name, cur_key, cand_model in candidates:
        actual_model = (
            resolve_available_model_id(cur_key, cand_model)
            if (resolve_live_ids and request_fn is None)
            else cand_model
        )
        cur_payload = payload
        for _attempt in range(2):
            try:
                resp = post_fn(
                    build_gemini_endpoint(actual_model),
                    params={"key": cur_key},
                    json=cur_payload,
                    timeout=timeout,
                )
                resp.raise_for_status()
                body = resp.json()
                text = _extract_gemini_text(body)
                if not text:
                    raise ValueError("Empty text response from Gemini candidate.")
                finish_reason = ""
                cands = body.get("candidates") if isinstance(body, dict) else None
                if isinstance(cands, list) and cands and isinstance(cands[0], dict):
                    finish_reason = str(cands[0].get("finishReason") or "").strip().upper()

                notes_sl: list[str] = []
                notes_en: list[str] = []
                if tier_name == "paid" and switched_to_paid_from_free:
                    notes_sl.append("Free API zaseden/kvota → uporabljen Paid API")
                    notes_en.append("Free API busy/quota → switched to Paid API")
                if cand_model != req_model:
                    notes_sl.append(f"Model `{req_model}` ni bil dosegljiv → preklop na `{actual_model}`")
                    notes_en.append(f"Model `{req_model}` unavailable → switched to `{actual_model}`")

                return {
                    "text": text,
                    "used_model": actual_model,
                    "api_tier": tier_name,
                    "finish_reason": finish_reason,
                    "failover_note_sl": " · ".join(notes_sl),
                    "failover_note_en": " · ".join(notes_en),
                }
            except Exception as exc:
                status_c = getattr(getattr(exc, "response", None), "status_code", None)
                # If model rejects thinkingConfig with HTTP 400, immediately retry once without thinkingConfig
                if (
                    _attempt == 0
                    and status_c == 400
                    and isinstance(cur_payload.get("generationConfig"), dict)
                    and "thinkingConfig" in cur_payload["generationConfig"]
                ):
                    cur_payload = _strip_thinking_cfg(cur_payload)
                    continue
                last_err_summary = f"HTTP {status_c}" if status_c else type(exc).__name__
                if tier_name == "free" and has_paid:
                    switched_to_paid_from_free = True
                break

    raise RuntimeError(f"All Gemini models/keys failed for {req_model} ({last_err_summary}).")


def _call_gemini_rest_with_fallback(
    payload: dict[str, Any],
    *,
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
    timeout: int = 30,
) -> tuple[str, str, str, str]:
    """Backward-compatible wrapper around ``_call_gemini_with_failover`` returning ``(text, used_model, note_sl, note_en)``."""
    res = _call_gemini_with_failover(
        payload,
        free_api_key=api_key,
        model=model,
        timeout=timeout,
    )
    return (
        str(res["text"]),
        str(res["used_model"]),
        str(res.get("failover_note_sl") or ""),
        str(res.get("failover_note_en") or ""),
    )


_GEMINI_ROUTER_SYSTEM_PROMPT = """You are the intent router, geodetic Earth Observation planner, and QGIS-style Cartographic Composer controller for a Slovenian/English Remote Sensing Assistant.
Analyze the user's latest message together with recent chat history, last executed analysis context, and current map layout config, and choose ONE of 4 actions:
1. "run_analysis": User wants to fetch/compute a satellite, DEM terrain, or GNSS mission analysis (with enough details or after answering a clarification).
2. "generate_map": User wants to create, export, style, or iteratively modify a printable 300 DPI geodetic map / layout / PDF / PNG / poster from the active analysis or workspace layer (e.g. "Naredi karto iz teh rezultatov", "Izdelaj pokončno A4 karto s temno temo, severnico zgoraj levo, pregledno karto Slovenije in križci na 1 km", "Premakni legendo spodaj", "Dodaj naslov ...", "Skrij nogo in vklopi pregledno karto").
3. "ask_clarification": User wants to run an analysis, BUT critical details are missing or genuinely ambiguous (e.g., "Naredi analizo" with no location/topic, or "Primerjaj dve leti za Maribor" without specifying years or index). Do NOT guess blindly — ask a concise, friendly clarifying question with 2–3 concrete suggestions!
4. "chat_qa": User is asking a follow-up question about results, requesting an explanation/methodology/comparison of sensors, asking to draft a report paragraph, or having a general conversation.

Return STRICT JSON ONLY (no markdown fences) with this exact schema:
{
  "action": "run_analysis" | "generate_map" | "ask_clarification" | "chat_qa",
  "clarification_question": null OR string,
  "target_layer": "latest_ai" | "satellite_rgb" | "analysis_mask" | "workspace_layer",
  "reset_layout": false,
  "layout_overrides": null OR {
    // INCLUDE ONLY KEYS EXPLICITLY REQUESTED OR CHANGED BY THE USER (omit unchanged keys so previous tweaks are preserved!):
    "paper_format": "A4_LANDSCAPE" | "A4_PORTRAIT" | "A3_LANDSCAPE" | "SQUARE_1_1",
    "theme": "classic_light" | "minimal_white" | "dark_technical",
    "show_title": true | false,
    "title": string,
    "subtitle": string,
    "author": string,
    "title_position": "top_left" | "top_center" | "inside_top_left" | "inside_top_center" | "none",
    "show_footer": true | false,
    "custom_note_text": string,
    "custom_note_position": "bottom_left" | "bottom_right" | "below_legend" | "none",
    "show_grid": true | false,
    "grid_spacing": "auto" | 250 | 500 | 1000 | 2000 | 5000,
    "grid_style": "lines" | "crosses" | "ticks_only",
    "grid_color": "light" | "dark" | "teal",
    "grid_alpha": number (0.1 to 1.0),
    "show_aoi_outline": true | false,
    "aoi_outline_color": "#0F766E" | "#DC2626" | "#FFFFFF" | "#000000",
    "show_north_arrow": true | false,
    "north_position": "top_right" | "top_left" | "bottom_right" | "bottom_left",
    "north_style": "classic_compass" | "minimal_arrow" | "geodetic_star",
    "north_size": "small" | "medium" | "large",
    "show_scale_bar": true | false,
    "scale_position": "bottom_left" | "bottom_right" | "top_left" | "top_right",
    "scale_style": "alternating_bar" | "simple_line",
    "show_numeric_scale": true | false,
    "show_legend": true | false,
    "legend_position": "right_panel" | "bottom_panel" | "inside_bottom_right" | "inside_top_right" | "inside_bottom_left",
    "legend_title": string,
    "show_metadata_in_legend": true | false,
    "show_inset_map": true | false,
    "inset_position": "bottom_right" | "top_right" | "bottom_left" | "top_left" | "right_panel_bottom"
  },
  "plan": null OR {
    "place_name": string (unambiguous full place name including region/state and country, e.g. "SpaceX Starbase, Boca Chica, Texas, USA", "Črna na Koroškem, Slovenia", "Pasterze Glacier, Austria" — NEVER a bare ambiguous town name!),
    "location": string (same unambiguous full place name),
    "lat": number | null (exact WGS84 latitude whenever you know the landmark/place, e.g. 25.9972 for SpaceX Starbase, 46.0569 for Ljubljana),
    "lon": number | null (exact WGS84 longitude whenever you know the landmark/place, e.g. -97.1561 for SpaceX Starbase, 14.5058 for Ljubljana),
    "radius_m": integer (1000 to 12000 for local sites, OR 200000 to 1200000 for regional/continental analyses such as Amazon, Greenland, Antarctica),
    "sensor": "sentinel-2-l2a" | "landsat-c2-l2" | "sentinel-1-rtc" | "modis-09A1-061" | "modis-11A2-061",
    "sensors": ["sentinel-2-l2a" | "landsat-c2-l2" | "sentinel-1-rtc" | "modis-09A1-061" | "cop-dem-glo-30"],
    "fusion_mode": "single" | "temporal_landsat_s2" | "synergy_sar_optical" | "synergy_optical_thermal" | "synergy_optical_dem",
    "fusion_rationale_sl": string (why these satellite systems were combined, empty if single),
    "fusion_rationale_en": string (why these satellite systems were combined, empty if single),
    "task_type": "scene_rgb" | "spectral_index" | "cloud_free_composite" | "time_series" | "time_series_and_comparison" | "change_comparison" | "disaster_flood" | "disaster_fire" | "disaster_forest" | "terrain_dem" | "gnss_plan",
    "include_comparison": boolean (true whenever user asks about spatial growth, expansion, shrinking, construction, deforestation, glacier retreat, or change over the years),
    "index_name": "NDVI" | "NDWI" | "MNDWI" | "NDBI" | "NBR" | "NDSI" | "LST" | "VV",
    "start_date": "YYYY-MM-DD",
    "end_date": "YYYY-MM-DD",
    "event_date": "YYYY-MM-DD",
    "interval": "Vsi posnetki" | "Vsakih 14 dni" | "Mesečno" | "Sezonsko (3 mes.)" | "Letno",
    "resolution_m": 10 | 20 | 30 | 60 | 500 | 1000,
    "engine": "gee" | "stac",
    "explanation_sl": string (concise 1-2 sentence Slovenian plan note),
    "explanation_en": string (concise 1-2 sentence English plan note)
  }
}

CRITICAL CONTINENTAL & GOOGLE EARTH ENGINE (GEE) RULE:
- NEVER return "ask_clarification" or refuse because a region is too large (Amazon rainforest, Greenland, Antarctica, Alps, Sahara, Slovenia)!
- When GEE_ACTIVE=true: Execute continental/regional analyses DIRECTLY with action="run_analysis", task_type="time_series_and_comparison", engine="gee", large radius (Amazon Basin: lat=-6.5, lon=-62.0, radius_m=950000; Greenland: lat=72.0, lon=-41.0, radius_m=750000; Antarctica: lat=-75.5, lon=-90.0, radius_m=900000), and when the user says "skozi leta" / "over the years" without exact dates, automatically use start_date="1990-01-01" to today!
- When GEE_ACTIVE=false: STILL execute continental queries directly (NEVER refuse!) using sensor="modis-09A1-061", engine="stac", start_date="2000-02-18" to today!

ALL 11 SUPPORTED TASK TYPES FOR "run_analysis":
- "disaster_flood": Floods/inundation/radar -> sensor="sentinel-1-rtc", index_name="VV".
- "disaster_fire": Wildfire/burn severity -> index_name="NBR".
- "disaster_forest": Windthrow/clearcut/forest loss -> index_name="NDVI".
- "spectral_index": Single-date index ("NDVI", "NDWI", "MNDWI", "NDBI", "NBR", "NDSI" snow/glaciers + DEM snowline, "LST" surface temp °C from Landsat ST_B10, "VV").
- "scene_rgb": Single-date True Color RGB or SAR composite.
- "cloud_free_composite": Cloud-free temporal median composite over a period.
- "time_series": Multi-year or seasonal time series chart + trend (Sentinel-2 2017+ or Landsat 1984+).
- "time_series_and_comparison": Multi-year time series chart + trend PAIRED with an interactive zoomable Before/After swipe map (earliest t1 ↔ latest t2 in RGB & index) + Δ stats. ALWAYS use this for spatial growth, factory/urban expansion ("širila", "zrasla"), glacier retreat ("umikala"), deforestation, or "changes over the years"!
- "change_comparison": 2-date Before/After comparison with zoomable swipe map + Δ stats.
- "terrain_dem": Copernicus DEM 30 m elevation, slope [°], aspect [°], hillshade, elevation profile (resolution_m=30).
- "gnss_plan": GNSS Mission Planning (GPS/Galileo/GLONASS visibility, PDOP/HDOP/VDOP, DEM+S2 obstacle mask, optimal windows).

CARTOGRAPHY RULES FOR "generate_map":
- Use "generate_map" whenever the user asks to create a printable map/poster/PDF/PNG from existing results OR tweak map elements (paper format, theme, title, subtitle, author, note, footer, north arrow, scale bar, legend, grid lines/crosses/spacing, AOI outline, inset locator map).
- Put ONLY the requested/changed keys inside "layout_overrides" so iterative edits merge cleanly on top of previous settings!
- Set "target_layer": "satellite_rgb" if user explicitly asks for the RGB/satellite image map, "analysis_mask" if they ask for the flood/fire/index mask, "workspace_layer" if they refer to a layer loaded in Workspaces 1–3, else "latest_ai".
- Set "reset_layout": true ONLY if the user explicitly asks to reset layout to defaults.

SCIENTIFIC & GLOBAL GEOCODING RULES:
- ALWAYS provide accurate numeric "lat" and "lon" AND an unambiguous full "place_name"/"location" with region/country for specific landmarks/facilities (e.g. SpaceX Starbase Boca Chica Texas = 25.9972, -97.1561, NOT Boca Chica Dominican Republic!).
- LST -> sensor="landsat-c2-l2", resolution_m=30.
- start_date < 2016-01-01 -> sensor="landsat-c2-l2", resolution_m=30.
- Multi-year spatial growth/expansion/retreat -> task_type="time_series_and_comparison", include_comparison=true, interval="Letno" (NDBI for factories/urban expansion, NDSI for glaciers, NDVI for vegetation).
- Known Slovenian events: Koroška/Savinja/Celje/Kamnik/Škofja Loka floods = 2023-08-04, Barje floods = 2023-08-05, Kras wildfire = 2022-07-22.
- Normalize declined Slovenian places/regions to nominative geocodable names: "na Koroškem"/"Koroška" -> "Slovenj Gradec" (or "Črna na Koroškem"), "v Celju"/"v Savinjski dolini" -> "Celje", "na Krasu" -> "Kras", "na Gorenjskem" -> "Kranj", "v Prekmurju" -> "Murska Sobota".
- If user replies after a previous clarifying question, combine the previous user request + new answer into a complete "run_analysis" plan!"""


_VALID_TARGET_LAYERS: tuple[str, ...] = (
    "latest_ai",
    "satellite_rgb",
    "analysis_mask",
    "workspace_layer",
)


def sanitize_layout_overrides(raw_overrides: dict[str, Any] | None) -> dict[str, Any]:
    """Filter and normalize ONLY explicitly provided ``MapLayoutConfig`` override keys."""
    if not isinstance(raw_overrides, dict):
        return {}
    clean: dict[str, Any] = {}
    valid_keys = set(DEFAULT_LAYOUT_CONFIG.keys())
    # Allow preset shorthand if passed
    preset_name = str(raw_overrides.get("preset") or "").strip().lower()
    if preset_name in LAYOUT_PRESETS:
        clean.update(LAYOUT_PRESETS[preset_name])

    for k, v in raw_overrides.items():
        if k not in valid_keys or v is None:
            continue
        if isinstance(v, str) and not v.strip() and k in (
            "paper_format",
            "theme",
            "frame_style",
            "font_family",
            "title_position",
            "custom_note_position",
            "grid_style",
            "grid_color",
            "aoi_outline_color",
            "north_position",
            "north_style",
            "north_size",
            "scale_position",
            "scale_style",
            "legend_position",
            "inset_position",
            "custom_symbol_mode",
        ):
            continue
        clean[k] = v

    if not clean:
        return {}

    # Validate each supplied key through merge_layout_config without injecting untouched defaults
    validated_full = merge_layout_config(clean)
    return {k: validated_full[k] for k in clean if k in validated_full}


def apply_incremental_layout_overrides(
    base_layout: dict[str, Any] | None,
    overrides: dict[str, Any] | None,
    *,
    reset_layout: bool = False,
) -> dict[str, Any]:
    """Incrementally merge ``overrides`` onto ``base_layout`` preserving all untouched settings."""
    base = merge_layout_config() if (reset_layout or not isinstance(base_layout, dict)) else merge_layout_config(base_layout)
    clean_ov = sanitize_layout_overrides(overrides)
    if clean_ov:
        base.update(clean_ov)
    return merge_layout_config(base)


_MAP_GEN_PATTERNS: tuple[str, ...] = (
    "naredi kart",
    "izdelaj kart",
    "ustvari kart",
    "pripravi kart",
    "generiraj kart",
    "natisni kart",
    "izvozi kart",
    "karto za tisk",
    "karto iz ",
    "karto tega",
    "karto teh",
    "tiskaln",
    "pdf kart",
    "png kart",
    "pokoncno a4",
    "pokoncna a4",
    "lezeco a4",
    "lezeca a4",
    "a3 kart",
    "kvadratn",
    "poster",
    "premakni severnic",
    "premakni legend",
    "premakni meril",
    "premakni pregledn",
    "premakni naslov",
    "vklopi pregledn",
    "izklopi pregledn",
    "dodaj pregledn",
    "pregledno karto",
    "pregledna karta",
    "inset map",
    "overview map",
    "temno temo",
    "temna tema",
    "svetlo temo",
    "svetla tema",
    "minimalisticn",
    "dark theme",
    "minimal theme",
    "classic theme",
    "krizc",
    "samo oznak",
    "brez noge",
    "skrij nogo",
    "brez severnic",
    "skrij severnic",
    "brez legend",
    "skrij legend",
    "brez meril",
    "skrij meril",
    "brez mrez",
    "skrij mrez",
    "severnico ",
    "severnica ",
    "legendo ",
    "legenda ",
    "graficno meril",
    "make a map",
    "create a map",
    "generate a map",
    "generate map",
    "export map",
    "print map",
    "print layout",
    "move north",
    "move legend",
    "move scale",
    "portrait a4",
    "landscape a4",
    "a3 landscape",
)


def _detect_corner_in_span(span: str) -> str | None:
    """Detect a map corner ('top_left', 'top_right', 'bottom_left', 'bottom_right') in normalized text."""
    has_top = any(w in span for w in ("zgoraj", "zgornj", "top", "upper"))
    has_bot = any(w in span for w in ("spodaj", "spodnj", "bottom", "lower"))
    has_left = any(w in span for w in ("levo", "levi", "left"))
    has_right = any(w in span for w in ("desno", "desni", "right"))
    if has_top and has_left:
        return "top_left"
    if has_top and has_right:
        return "top_right"
    if has_bot and has_left:
        return "bottom_left"
    if has_bot and has_right:
        return "bottom_right"
    return None


def parse_map_layout_overrides_local(message: str) -> tuple[dict[str, Any], str, bool]:
    """Deterministic Slovenian/English parser mapping natural-language map instructions to ``MapLayoutConfig``."""
    raw = str(message or "").strip()
    norm = _normalize_ascii(raw)
    ov: dict[str, Any] = {}

    reset_layout = any(k in norm for k in ("ponastavi", "privzet", "reset layout", "na novo", "fresh layout"))

    # Target layer preference
    target_layer = "latest_ai"
    if any(k in norm for k in ("rgb", "satelitskega posnetka", "satelitski posnetek", "true color", "prave barve")):
        target_layer = "satellite_rgb"
    elif any(k in norm for k in ("mask", "poplavnega obseg", "poplavn", "pozar", "indeks", "ndvi", "ndwi", "ndsi", "lst", "dem")):
        target_layer = "analysis_mask"
    elif any(k in norm for k in ("delovnega prostora", "workspace", "tega sloja", "active layer")):
        target_layer = "workspace_layer"

    # Quick presets
    if any(k in norm for k in ("krizna karta", "krizno karto", "crisis preset", "crisis map")):
        ov.update(LAYOUT_PRESETS["crisis"])
    elif any(k in norm for k in ("cisti poster", "poster preset", "clean poster")):
        ov.update(LAYOUT_PRESETS["poster"])
    elif any(k in norm for k in ("magistrsk", "elaborat", "thesis preset")):
        ov.update(LAYOUT_PRESETS["thesis"])

    # Quick DTK preset cue
    if any(k in norm for k in ("dtk", "drzavn", "topografsk", "topographic")):
        ov["frame_style"] = "double_geodetic"
        ov["north_style"] = "topographic_dtk"
        ov["scale_style"] = "double_subdivided"
        ov["font_family"] = "DejaVu Serif"

    # 1. Paper format
    if any(k in norm for k in ("pokonc", "portrait")):
        ov["paper_format"] = "A4_PORTRAIT"
    elif "a3" in norm:
        ov["paper_format"] = "A3_LANDSCAPE"
    elif any(k in norm for k in ("kvadrat", "1:1", "square")):
        ov["paper_format"] = "SQUARE_1_1"
    elif any(k in norm for k in ("lezec", "landscape")):
        ov["paper_format"] = "A4_LANDSCAPE"

    # 2. Theme, Frame Style & Font Family
    if any(k in norm for k in ("temn", "dark theme", "dark_technical", "temno temo", "temna tema")):
        ov["theme"] = "dark_technical"
    elif any(k in norm for k in ("minimal", "brez okvirj", "frameless")):
        ov["theme"] = "minimal_white"
    elif any(k in norm for k in ("svetl", "klasic", "classic_light", "light theme")):
        ov["theme"] = "classic_light"

    if any(k in norm for k in ("dvojni okvir", "dvojnim okvir", "double frame", "double_geodetic", "geodetski okvir")):
        ov["frame_style"] = "double_geodetic"
    elif any(k in norm for k in ("brez okvir", "no frame", "frameless")):
        ov["frame_style"] = "none"
    elif any(k in norm for k in ("enojni okvir", "simple frame", "simple_thin")):
        ov["frame_style"] = "simple_thin"

    if any(k in norm for k in ("serif", "times", "georgia", "klasicen tiskan")):
        ov["font_family"] = "DejaVu Serif"
    elif any(k in norm for k in ("dejavu sans", "sans serif", "geometrijsk")):
        ov["font_family"] = "DejaVu Sans"
    elif "plex" in norm:
        ov["font_family"] = "IBM Plex Sans"

    if any(k in norm for k in ("prosta postavitev", "prosto postavit", "free position", "use_free_positions")):
        ov["use_free_positions"] = True

    # 3. Title, subtitle, author, note, footer
    if any(k in norm for k in ("brez naslov", "skrij naslov", "no title", "hide title")):
        ov["show_title"] = False
        ov["title_position"] = "none"
    else:
        m_title = re.search(
            r"(?:z\s+naslovom|naslov\s*:|title\s*:?|naslovom)\s*[\"«'„]([^\"»'“]+)[\"»'“]",
            raw,
            flags=re.IGNORECASE,
        )
        if not m_title:
            m_title = re.search(
                r"(?:z\s+naslovom|naslov\s*:|title\s*:)\s*([^,;\n]+)",
                raw,
                flags=re.IGNORECASE,
            )
        if m_title:
            ov["show_title"] = True
            ov["title"] = m_title.group(1).strip().strip("\"'«»")
        if "naslov" in norm or "title" in norm:
            if any(k in norm for k in ("znotraj", "inside")):
                ov["title_position"] = "inside_top_center" if any(c in norm for c in ("sredin", "center")) else "inside_top_left"
            elif any(c in norm for c in ("sredin", "center")):
                ov["title_position"] = "top_center"

    m_sub = re.search(r"(?:podnaslov\s*:?|subtitle\s*:?)\s*[\"«'„]([^\"»'“]+)[\"»'“]", raw, flags=re.IGNORECASE)
    if m_sub:
        ov["subtitle"] = m_sub.group(1).strip()

    m_auth = re.search(r"(?:avtor\s*:?|author\s*:?)\s*[\"«'„]([^\"»'“]+)[\"»'“]", raw, flags=re.IGNORECASE)
    if m_auth:
        ov["author"] = m_auth.group(1).strip()

    m_note = re.search(r"(?:opomb[ao]?\s*:?|podpis\s*:?|note\s*:?|caption\s*:?)\s*[\"«'„]([^\"»'“]+)[\"»'“]", raw, flags=re.IGNORECASE)
    if m_note:
        ov["custom_note_text"] = m_note.group(1).strip()
        if "pod legend" in norm or "below legend" in norm:
            ov["custom_note_position"] = "below_legend"
        elif "spodaj levo" in norm or "bottom left" in norm:
            ov["custom_note_position"] = "bottom_left"
        else:
            ov["custom_note_position"] = "bottom_right"

    if any(k in norm for k in ("brez noge", "skrij nogo", "no footer", "hide footer")):
        ov["show_footer"] = False
    elif any(k in norm for k in ("vklopi nogo", "prikazi nogo", "show footer")):
        ov["show_footer"] = True

    # 4. North arrow (all 6 vector styles)
    if any(k in norm for k in ("brez severnic", "skrij severnic", "no north", "hide north")):
        ov["show_north_arrow"] = False
    else:
        m_n = re.search(r"(?:severnic\w*|north\s*arrow|north)(.{0,45})", norm)
        if m_n:
            ov["show_north_arrow"] = True
            span_n = m_n.group(0)
            c_n = _detect_corner_in_span(span_n)
            if c_n:
                ov["north_position"] = c_n
            if any(w in span_n for w in ("dtk", "topograf")):
                ov["north_style"] = "topographic_dtk"
            elif any(w in span_n for w in ("roz", "rose")):
                ov["north_style"] = "compass_rose"
            elif any(w in span_n for w in ("krog", "circle")):
                ov["north_style"] = "circle_arrow"
            elif any(w in span_n for w in ("zvezd", "star", "kompas")):
                ov["north_style"] = "geodetic_star"
            elif "minimal" in span_n:
                ov["north_style"] = "minimal_arrow"
            elif "klasic" in span_n or "classic" in span_n:
                ov["north_style"] = "classic_compass"
            if any(w in span_n for w in ("velik", "large")):
                ov["north_size"] = "large"
            elif any(w in span_n for w in ("majhn", "small")):
                ov["north_size"] = "small"

    # 5. Scale bar (all 4 vector styles)
    if any(k in norm for k in ("brez meril", "skrij meril", "no scale", "hide scale")):
        ov["show_scale_bar"] = False
    else:
        m_s = re.search(r"(?:meril\w*|scale\s*bar|scale)(.{0,45})", norm)
        if m_s:
            ov["show_scale_bar"] = True
            span_s = m_s.group(0)
            c_s = _detect_corner_in_span(span_s)
            if c_s:
                ov["scale_position"] = c_s
            if any(w in span_s for w in ("dvojn", "double", "razdeljen", "subdivid")):
                ov["scale_style"] = "double_subdivided"
            elif any(w in span_s for w in ("topo", "odprt", "dtk")):
                ov["scale_style"] = "topo_open"
            elif any(w in span_s for w in ("crt", "line")):
                ov["scale_style"] = "simple_line"
            elif any(w in span_s for w in ("izmenic", "alternat")):
                ov["scale_style"] = "alternating_bar"
    if any(k in norm for k in ("brez numericnega", "no numeric scale")):
        ov["show_numeric_scale"] = False

    # 6. Legend
    if any(k in norm for k in ("brez legend", "skrij legend", "no legend", "hide legend")):
        ov["show_legend"] = False
    else:
        m_l = re.search(r"(?:legend\w*)(.{0,48})", norm)
        if m_l:
            ov["show_legend"] = True
            span_l = m_l.group(0)
            if any(w in span_l for w in ("znotraj", "inside")):
                c_l = _detect_corner_in_span(span_l)
                if c_l == "top_right":
                    ov["legend_position"] = "inside_top_right"
                elif c_l == "bottom_left":
                    ov["legend_position"] = "inside_bottom_left"
                else:
                    ov["legend_position"] = "inside_bottom_right"
            elif any(w in span_l for w in ("spodaj", "spodnj", "bottom")):
                ov["legend_position"] = "bottom_panel"
            elif any(w in span_l for w in ("desn", "right")):
                ov["legend_position"] = "right_panel"

    # 7. Inset / Overview locator map
    if any(k in norm for k in ("brez pregledn", "skrij pregledn", "izklopi pregledn", "no inset", "hide inset")):
        ov["show_inset_map"] = False
    else:
        m_in = re.search(r"(?:pregledn\w*(?:\s+kart\w*)?(?:\s+slovenij\w*)?|inset\s*map|inset|overview\s*map|lokacijsk\w*\s+kart\w*)(.{0,40})", norm)
        if m_in:
            ov["show_inset_map"] = True
            span_in = m_in.group(0)
            if any(w in span_in for w in ("desni panel", "right panel")):
                ov["inset_position"] = "right_panel_bottom"
            else:
                c_in = _detect_corner_in_span(span_in)
                if c_in:
                    ov["inset_position"] = c_in

    # 8. Coordinate grid & AOI outline
    if any(k in norm for k in ("brez mrez", "skrij mrez", "izklopi mrez", "no grid", "hide grid")):
        ov["show_grid"] = False
    else:
        if any(k in norm for k in ("krizc", "cross")):
            ov["show_grid"] = True
            ov["grid_style"] = "crosses"
        elif any(k in norm for k in ("samo oznak", "ticks only", "ticks_only")):
            ov["show_grid"] = True
            ov["grid_style"] = "ticks_only"
        elif re.search(r"(?:mrez\w*|grid).{0,24}(?:crt|line)", norm):
            ov["show_grid"] = True
            ov["grid_style"] = "lines"

        # Grid spacing (250 m, 500 m, 1 km / 1000 m, 2 km / 2000 m, 5 km / 5000 m)
        m_gsp = re.search(r"(?:na\s+|razmak\s+|mrez\w*[^0-9]{0,16}|krizc\w*[^0-9]{0,16}|grid[^0-9]{0,16})(250|500|1000|2000|5000|1|2|5)\s*(km|m)\b", norm)
        if m_gsp:
            num_v = int(m_gsp.group(1))
            unit_v = m_gsp.group(2)
            meters = num_v * 1000 if unit_v == "km" else num_v
            if meters in (250, 500, 1000, 2000, 5000):
                ov["show_grid"] = True
                ov["grid_spacing"] = meters

        m_gcol = re.search(r"(?:mrez\w*|grid|krizc\w*)(.{0,30})", norm)
        if m_gcol:
            sg = m_gcol.group(0)
            if "teal" in sg or "zelen" in sg:
                ov["grid_color"] = "teal"
            elif "temn" in sg or "dark" in sg or "crn" in sg:
                ov["grid_color"] = "dark"
            elif "svetl" in sg or "bel" in sg or "light" in sg:
                ov["grid_color"] = "light"

    if any(k in norm for k in ("brez aoi", "skrij aoi", "brez obrob", "hide aoi", "no aoi")):
        ov["show_aoi_outline"] = False
    elif any(k in norm for k in ("rdeca obrob", "rdeco obrob", "red outline")):
        ov["show_aoi_outline"] = True
        ov["aoi_outline_color"] = "#DC2626"
    elif any(k in norm for k in ("bela obrob", "belo obrob", "white outline")):
        ov["show_aoi_outline"] = True
        ov["aoi_outline_color"] = "#FFFFFF"
    elif any(k in norm for k in ("crna obrob", "crno obrob", "black outline")):
        ov["show_aoi_outline"] = True
        ov["aoi_outline_color"] = "#000000"

    return sanitize_layout_overrides(ov), target_layer, reset_layout


_QA_PATTERNS: tuple[str, ...] = (
    "kaj pomeni",
    "kaj je ",
    "kaj so ",
    "zakaj",
    "kako deluje",
    "kako se izracun",
    "kako deluj",
    "razlozi",
    "pojasni",
    "ali je bolje",
    "bi bilo bolje",
    "kaksna je razlika",
    "razlika med",
    "napisi odstavek",
    "napisi povzetek",
    "napisi besedilo",
    "za porocilo",
    "za seminarsko",
    "za diplomo",
    "interpretiraj",
    "komentiraj",
    "ta rezultat",
    "te stevilke",
    "tega rezultata",
    "what does",
    "what is ",
    "why ",
    "how does",
    "how is ",
    "explain",
    "interpret",
    "summarize",
    "write a paragraph",
    "for my report",
    "would it be better",
    "difference between",
    "zivijo",
    "pozdravljen",
    "dober dan",
    "hvala",
    "hello",
    "hi ",
    "thanks",
    "thank you",
)

_RUN_ACTION_PATTERNS: tuple[str, ...] = (
    "pokazi",
    "prikazi",
    "analiziraj",
    "izracunaj",
    "naredi",
    "prenesi",
    "poisci",
    "oceni",
    "izdelaj",
    "narisi",
    "zazeni",
    "nacrtuj",
    "primerjaj",
    "show ",
    "analyze",
    "analyse",
    "compute",
    "calculate",
    "run ",
    "fetch",
    "plot ",
    "load ",
    "map ",
    "plan ",
    "compare",
)

_EO_SUBJECT_PATTERNS: tuple[str, ...] = (
    "poplav",
    "flood",
    "pozar",
    "wildfire",
    "fire",
    "vetrolom",
    "posek",
    "windthrow",
    "clearcut",
    "ndvi",
    "ndwi",
    "mndwi",
    "ndbi",
    "nbr",
    "dnbr",
    "dndvi",
    "ndsi",
    "lst",
    "sneg",
    "ledenik",
    "snow",
    "glacier",
    "temperat",
    "vrocin",
    "toplot",
    "casovn",
    "time series",
    "rgb",
    "posnetek",
    "vegetacij",
    "kompozit",
    "mozaik",
    "brezoblac",
    "composite",
    "dem",
    "dmv",
    "relief",
    "naklon",
    "visinsk",
    "hillshade",
    "slope",
    "terrain",
    "elevation",
    "gnss",
    "gps",
    "galileo",
    "glonass",
    "pdop",
    "skyplot",
    "izmer",
)


def _route_user_message_local(
    message: str,
    chat_history: Sequence[dict[str, Any]] | None = None,
    last_context: dict[str, Any] | None = None,
    lang: str = "sl",
    has_photo: bool = False,
) -> dict[str, Any]:
    """Deterministic offline intent router separating 'gnss_ephemeris_download', 'gnss_planning', 'generate_map', 'run_analysis', 'ask_clarification', and 'chat_qa'."""
    raw_msg = str(message or "").strip()
    if _is_gnss_ephemeris_query(raw_msg):
        ep_plan = extract_gnss_ephemeris_params(raw_msg)
        ep_plan["user_query"] = raw_msg
        return {
            "action": "gnss_ephemeris_download",
            "intent": "gnss_ephemeris_download",
            "plan": ep_plan,
            "fusion_mode": FUSION_SINGLE,
            "sensors": list(ep_plan["product_types"]),
            "fusion_rationale": "",
            "layout_overrides": None,
            "target_layer": "latest_ai",
            "reset_layout": False,
            "clarification_question": None,
            "engine": "local",
            "gemini_model": None,
            "fallback_note_sl": "",
            "fallback_note_en": "",
        }

    raw_norm = _normalize_ascii(raw_msg)
    raw_is_pure_qa = (
        (any(p in raw_norm for p in _QA_PATTERNS) or raw_norm.endswith("?"))
        and not any(p in raw_norm for p in _RUN_ACTION_PATTERNS)
        and not any(p in raw_norm for p in _MAP_GEN_PATTERNS)
    )
    effective_msg = raw_msg

    # If the previous assistant turn asked a clarifying question (and the user isn't asking a pure QA question),
    # combine the user's answer with the prior user turn
    hist = list(chat_history or [])
    if (
        not raw_is_pure_qa
        and len(hist) >= 2
        and hist[-1].get("role") == "assistant"
        and hist[-1].get("action") == "ask_clarification"
    ):
        prev_user = next((str(m.get("content", "")) for m in reversed(hist[:-1]) if m.get("role") == "user"), "")
        if prev_user:
            effective_msg = f"{prev_user} {effective_msg}".strip()

    norm_q = _normalize_ascii(effective_msg)
    has_qa_cue = any(p in norm_q for p in _QA_PATTERNS) or norm_q.endswith("?")
    has_run_verb = any(p in norm_q for p in _RUN_ACTION_PATTERNS)
    has_eo_subject = any(p in norm_q for p in _EO_SUBJECT_PATTERNS) or any(
        c in norm_q for c in _EXPANSION_COMPARISON_CUES
    )
    years_in_q = re.findall(r"\b(19[89]\d|20[0-2]\d)\b", norm_q)
    has_year_or_month = bool(years_in_q) or any(
        pat in norm_q for pat, _ in _MONTH_PATTERNS
    ) or any(s in norm_q for s in ("polet", "pomlad", "jesen", "zim", "summer", "winter", "spring", "autumn"))
    has_known_place = (
        any(stem in norm_q for stem, _, _, _ in _SLOVENIAN_PLACE_STEMS)
        or (_match_known_global_landmark(norm_q) is not None)
    )
    has_prep_place = bool(
        re.search(
            r"\b(?:za|v|na|okoli|pri|in|for|around|near|over)\s+([A-ZČŠŽ][a-zčšž]+)",
            effective_msg,
        )
    )
    has_place = has_known_place or has_prep_place
    refers_same_area = any(
        p in norm_q for p in ("isto obmocj", "isti lokacij", "tam", "same area", "same location")
    )

    # 0. Printable Cartographic Map Creation / Iterative Layout Editing -> generate_map
    map_overrides, map_target_layer, map_reset = parse_map_layout_overrides_local(raw_msg)
    has_map_cue = any(p in raw_norm for p in _MAP_GEN_PATTERNS) or (
        bool(map_overrides) and not (has_eo_subject and (has_year_or_month or has_known_place))
    )
    if has_map_cue and not raw_is_pure_qa:
        return {
            "action": "generate_map",
            "intent": "generate_map",
            "plan": None,
            "layout_overrides": map_overrides,
            "target_layer": map_target_layer,
            "reset_layout": map_reset,
            "clarification_question": None,
            "engine": "local",
            "gemini_model": None,
            "fallback_note_sl": "",
            "fallback_note_en": "",
        }

    # 1. Pure explanation / follow-up question / writing request -> chat_qa
    if has_qa_cue and not (has_run_verb and has_eo_subject):
        return {
            "action": "chat_qa",
            "intent": "chat_qa",
            "plan": None,
            "layout_overrides": None,
            "target_layer": "latest_ai",
            "reset_layout": False,
            "clarification_question": None,
            "engine": "local",
            "gemini_model": None,
            "fallback_note_sl": "",
            "fallback_note_en": "",
        }

    # 2. Ambiguous / underspecified analysis requests -> ask_clarification (DO NOT guess blindly!)
    is_vague_generic = (
        has_run_verb
        and not has_eo_subject
        and not has_place
        and not refers_same_area
    ) or (
        any(k in norm_q for k in ("naredi analiz", "izvedi analiz", "run analysis", "do an analysis"))
        and not has_eo_subject
        and not has_place
    )
    is_vague_compare = (
        any(k in norm_q for k in ("primerjaj", "compare"))
        and len(years_in_q) < 2
        and not any(k in norm_q for k in ("poplav", "pozar", "flood", "fire"))
        and not any(k in norm_q for k in ("ndvi", "ndwi", "ndsi", "lst", "rgb", "nbr", "mndwi", "ndbi", "vv"))
    )
    if is_vague_generic:
        q_clar = (
            "Z veseljem pripravim analizo! Prosim, povejte mi še **lokacijo** in **vrsto analize**, npr.:\n"
            "- 🌊 *»Pokaži poplave na Koroškem leta 2023«* (Sentinel-1 SAR)\n"
            "- 🌿 *»Izračunaj NDVI za Bled poleti 2025«* (Sentinel-2 10 m)\n"
            "- ⛰️ *»Analiza reliefa (DEM) za Triglav«* ali 📡 *»Načrtuj GNSS izmero za Ljubljano«*"
            if lang == "sl"
            else (
                "I'd be happy to run an analysis! Could you specify the **location** and **analysis type**? For example:\n"
                "- 🌊 *\"Show floods in Celje in August 2023\"* (Sentinel-1 SAR)\n"
                "- 🌿 *\"Compute NDVI for Bled in summer 2025\"* (Sentinel-2 10 m)\n"
                "- ⛰️ *\"Terrain DEM analysis for Triglav\"* or 📡 *\"Plan GNSS survey for Ljubljana\"*"
            )
        )
        return {
            "action": "ask_clarification",
            "intent": "ask_clarification",
            "plan": None,
            "layout_overrides": None,
            "target_layer": "latest_ai",
            "reset_layout": False,
            "clarification_question": q_clar,
            "engine": "local",
            "gemini_model": None,
            "fallback_note_sl": "",
            "fallback_note_en": "",
        }
    if is_vague_compare:
        loc_hint = _extract_place_local(effective_msg, norm_q) if has_place else ("izbrano območje" if lang == "sl" else "your location")
        q_clar = (
            f"Za primerjavo območja **{loc_hint}** mi prosim sporočite **kateri dve leti (ali obdobji)** in **kateri sloj** naj primerjam:\n"
            f"- 🌿 *»Primerjaj NDVI za {loc_hint} med 2019 in 2025«*\n"
            f"- 🛰️ *»Primerjaj RGB za {loc_hint} med 2020 in 2024«*\n"
            f"- 🌡️ *»Primerjaj temperaturo LST za {loc_hint} med 2015 in 2024«*"
            if lang == "sl"
            else (
                f"To compare **{loc_hint}**, could you specify **which two years/dates** and **which layer** you'd like?\n"
                f"- 🌿 *\"Compare NDVI for {loc_hint} between 2019 and 2025\"*\n"
                f"- 🛰️ *\"Compare RGB for {loc_hint} between 2020 and 2024\"*"
            )
        )
        return {
            "action": "ask_clarification",
            "intent": "ask_clarification",
            "plan": None,
            "layout_overrides": None,
            "target_layer": "latest_ai",
            "reset_layout": False,
            "clarification_question": q_clar,
            "engine": "local",
            "gemini_model": None,
            "fallback_note_sl": "",
            "fallback_note_en": "",
        }

    # 3. Explicit spatial/temporal/DEM/GNSS execution request -> run_analysis / gnss_planning
    is_gnss_req = _is_gnss_planning_query(effective_msg, has_photo=bool(has_photo))
    if is_gnss_req:
        plan = parse_eo_request_local(effective_msg)
        gnss_p = extract_gnss_plan_params(effective_msg)
        plan["task_type"] = "gnss_plan"
        plan["event_date"] = gnss_p["survey_date"]
        plan["survey_date"] = gnss_p["survey_date"]
        plan["start_hour"] = gnss_p["start_hour"]
        plan["end_hour"] = gnss_p["end_hour"]
        plan["cutoff_deg"] = gnss_p["cutoff_deg"]
        plan["constellations"] = gnss_p["constellations"]
        plan["method_hint"] = gnss_p["method_hint"]
        plan["user_query"] = effective_msg
        ex_coords = _extract_explicit_coords_from_text(effective_msg)
        if ex_coords is not None:
            plan["lat"] = ex_coords[0]
            plan["lon"] = ex_coords[1]
            plan["coords_locked"] = True
            if not plan.get("place_name") or str(plan.get("place_name")).strip().lower() in ("ljubljana", "wgs84", "gnss"):
                plan["place_name"] = f"WGS84 ({ex_coords[0]:.6f}°, {ex_coords[1]:.6f}°)"
        if (
            ex_coords is None
            and refers_same_area
            and not has_place
            and isinstance(last_context, dict)
            and last_context.get("place_name")
        ):
            plan["place_name"] = str(last_context["place_name"])
        return {
            "action": "gnss_planning",
            "intent": "gnss_planning",
            "plan": plan,
            "fusion_mode": FUSION_SINGLE,
            "sensors": list(gnss_p["constellations"]),
            "fusion_rationale": "",
            "layout_overrides": None,
            "target_layer": "latest_ai",
            "reset_layout": False,
            "clarification_question": None,
            "engine": "local",
            "gemini_model": None,
            "fallback_note_sl": "",
            "fallback_note_en": "",
        }

    should_run = (
        (has_run_verb and (has_eo_subject or has_place or refers_same_area))
        or (has_eo_subject and (has_place or has_year_or_month or refers_same_area))
    )
    if should_run:
        plan = parse_eo_request_local(effective_msg)
        if (
            refers_same_area
            and not has_place
            and isinstance(last_context, dict)
            and last_context.get("place_name")
        ):
            plan["place_name"] = str(last_context["place_name"])
            if last_context.get("radius_m"):
                plan["radius_m"] = int(last_context["radius_m"])
        return {
            "action": "run_analysis",
            "intent": "run_analysis",
            "plan": plan,
            "fusion_mode": plan.get("fusion_mode", FUSION_SINGLE),
            "sensors": list(plan.get("sensors") or [plan.get("sensor", SENSOR_S2)]),
            "fusion_rationale": plan.get("fusion_rationale_en" if lang == "en" else "fusion_rationale_sl", ""),
            "layout_overrides": None,
            "target_layer": "latest_ai",
            "reset_layout": False,
            "clarification_question": None,
            "engine": "local",
            "gemini_model": None,
            "fallback_note_sl": "",
            "fallback_note_en": "",
        }

    return {
        "action": "chat_qa",
        "intent": "chat_qa",
        "plan": None,
        "layout_overrides": None,
        "target_layer": "latest_ai",
        "reset_layout": False,
        "clarification_question": None,
        "engine": "local",
        "gemini_model": None,
        "fallback_note_sl": "",
        "fallback_note_en": "",
    }


_GNSS_EPHEM_STRONG_CUES: tuple[str, ...] = (
    "efemerid",
    "ephemeri",
    "sp3",
    "rinex",
    "brdc",
    "broadcast",
    "ultra-rapid",
    "ultrarapid",
    "finalne",
    "finaln",
    "precizn",
    "cddis",
    "esoc",
    "antex",
    "igs20",
    ".atx",
    "pgsat",
    "clk",
    "ure satelit",
    "erp",
    "eom",
    "earth orientation matrix",
    "iers matrik",
    "itrf",
    "icrf",
    "nebesni koordinatni",
    "orientacij",
    "dcb",
    "osb",
    "bia",
    "kodni zamik",
    "pristranskost",
    "ionex",
    "ionosfer",
    "gpt3",
    "troposfer",
    "antcal",
    "ngs20",
    "kvazigeoid",
    "quasigeoid",
    "slo_vrp2016",
    "vrp2016",
    "svs2010",
    "ppp produkt",
    "vse za ppp",
    "vse za staticn",
    "vse za navigacij",
)

_SL_MONTH_MAP: dict[str, int] = {
    "januar": 1, "jan": 1, "februar": 2, "feb": 2, "marec": 3, "marc": 3, "mar": 3,
    "april": 4, "apr": 4, "maj": 5, "may": 5, "junij": 6, "jun": 6,
    "julij": 7, "jul": 7, "avgust": 8, "avg": 8, "aug": 8,
    "september": 9, "septembr": 9, "sep": 9, "oktober": 10, "oktobr": 10, "okt": 10, "oct": 10,
    "november": 11, "novembr": 11, "nov": 11, "december": 12, "decembr": 12, "dec": 12,
}


def _is_gnss_ephemeris_query(message: str) -> bool:
    """Detect Slovenian/English GNSS products/ephemerides/quasigeoid download or latency queries."""
    norm = _normalize_ascii(message)
    has_ephem_cue = any(c in norm for c in _GNSS_EPHEM_STRONG_CUES)
    if not has_ephem_cue:
        return False
    # Exclude pure skyplot/DOP/RTK survey mission planning unless user explicitly asks to download/check products
    is_dl_or_avail = any(
        k in norm
        for k in (
            "prenesi", "prenos", "pridobi", "download", "fetch", "get ",
            "na voljo", "objav", "zakasnit", "latency", "available", "razpolozljiv",
            "preveri", "check ", "sp3", "rinex", "brdc", "antex", "cddis", "esoc", "code",
            "finaln", "rapid", "ultra", "clk", "erp", "eom", "itrf", "icrf", "iers", "dcb", "osb", "bia", "ionex",
            "gpt3", "antcal", "kvazigeoid", "quasigeoid", "vrp2016", "svs2010", "ppp",
        )
    )
    if is_dl_or_avail:
        return True
    return False


def extract_gnss_ephemeris_params(message: str) -> dict[str, Any]:
    """Parse dates, daily GNSS products (BRDC/v2/SP3/CLK/ERP/BIA/IONEX), analysis centers, and static models."""
    norm = _normalize_ascii(message)
    today = date.today()
    start_d: date | None = None
    end_d: date | None = None

    # 1. Explicit ISO dates: YYYY-MM-DD
    iso_hits = re.findall(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b", message)
    parsed_dates: list[date] = []
    for y_s, m_s, d_s in iso_hits:
        try:
            parsed_dates.append(date(int(y_s), int(m_s), int(d_s)))
        except ValueError:
            pass

    # 2. Explicit EU dotted dates: DD. MM. YYYY or DD.MM.YYYY
    if not parsed_dates:
        eu_hits = re.findall(r"\b(\d{1,2})\.\s*(\d{1,2})\.\s*(20\d{2})\b", message)
        for d_s, m_s, y_s in eu_hits:
            try:
                parsed_dates.append(date(int(y_s), int(m_s), int(d_s)))
            except ValueError:
                pass

    # 3. Slovenian / English month-name range: "od 23. do 26. februar 2026" / "23. do 26. februarja 2026"
    if not parsed_dates:
        m_rng = re.search(
            r"(?:od|from)?\s*(\d{1,2})\.?\s*(?:do|to|-|–)\s*(\d{1,2})\.?\s+([a-z]+)\s+(20\d{2})",
            norm,
        )
        if m_rng:
            mon = next((v for k, v in _SL_MONTH_MAP.items() if m_rng.group(3).startswith(k)), None)
            if mon:
                try:
                    parsed_dates.append(date(int(m_rng.group(4)), mon, int(m_rng.group(1))))
                    parsed_dates.append(date(int(m_rng.group(4)), mon, int(m_rng.group(2))))
                except ValueError:
                    pass
    if not parsed_dates:
        m_sgl = re.search(r"\b(\d{1,2})\.?\s+([a-z]+)\s+(20\d{2})\b", norm)
        if m_sgl:
            mon = next((v for k, v in _SL_MONTH_MAP.items() if m_sgl.group(2).startswith(k)), None)
            if mon:
                try:
                    parsed_dates.append(date(int(m_sgl.group(3)), mon, int(m_sgl.group(1))))
                except ValueError:
                    pass

    if len(parsed_dates) >= 2:
        start_d, end_d = min(parsed_dates), max(parsed_dates)
    elif len(parsed_dates) == 1:
        start_d = end_d = parsed_dates[0]
    else:
        # 4. Relative dates: včeraj, pred N dnevi, zadnjih N dni, pred enim mesecem
        m_last = re.search(r"(?:zadnjih|last)\s+(\d{1,2})\s+(?:dni|days)", norm)
        m_ago = re.search(r"(?:pred|ago)\s+(\d{1,2})\s+(?:dnevi|dni|days)", norm)
        if m_last:
            n_d = max(1, min(31, int(m_last.group(1))))
            end_d = today - timedelta(days=1)
            start_d = end_d - timedelta(days=n_d - 1)
        elif m_ago:
            n_d = max(1, min(365, int(m_ago.group(1))))
            start_d = end_d = today - timedelta(days=n_d)
        elif "vceraj" in norm or "yesterday" in norm:
            start_d = end_d = today - timedelta(days=1)
        elif "pred enim mesecem" in norm or "pred mesecem" in norm or "month ago" in norm:
            start_d = end_d = today - timedelta(days=30)
        elif "danes" in norm or "today" in norm:
            start_d = end_d = today
        else:
            start_d = end_d = today - timedelta(days=2)

    if (end_d - start_d).days + 1 > EPHEM_MAX_BATCH_DAYS:
        end_d = start_d + timedelta(days=EPHEM_MAX_BATCH_DAYS - 1)

    # Product types & workflow presets
    prods: list[str] = []

    def _add_p(code: str) -> None:
        if code not in prods:
            prods.append(code)

    # Geodetic workflow preset cues
    is_ppp_preset = any(k in norm for k in ("vse za ppp", "ppp produkt", "ppp obdelav", "vaja 2"))
    is_static_preset = any(k in norm for k in ("vse za staticn", "staticna izmera", "vaja 1"))
    is_nav_preset = any(k in norm for k in ("vse za navigacij", "navigacijsk", "vaja 4"))

    if is_ppp_preset:
        for c in ("FIN", "CLK", "ERP"):
            _add_p(c)
    if is_static_preset:
        _add_p("FIN")
    if is_nav_preset:
        for c in ("BRDC_V2", "FIN", "CLK", "BIA"):
            _add_p(c)

    if "vse vrste precizn" in norm or "all precise" in norm:
        for c in ("ULT", "RAP", "FIN"):
            _add_p(c)
    elif any(k in norm for k in ("vse vrste", "vse efemerid", "all ephemer", "all types")):
        for c in ("BRDC", "ULT", "RAP", "FIN"):
            _add_p(c)

    # RINEX v2 broadcast (.YYn / .YYg)
    include_brdc_v2 = bool(
        is_nav_preset
        or any(k in norm for k in ("rinex v2", "rinex 2", "brdc v2", "brdc_v2", ".26n", ".26g", ".yyn", ".yyg"))
        or re.search(r"\.\d{2}[ng]\b", norm)
    )
    if include_brdc_v2:
        _add_p("BRDC_V2")

    # RINEX v3 broadcast
    if any(k in norm for k in ("brdc", "broadcast", "rinex", "s satelita", "oddane")) and not (
        include_brdc_v2 and "v3" not in norm and "rinex 3" not in norm
    ):
        _add_p("BRDC")

    if any(k in norm for k in ("ultra-rapid", "ultrarapid", "ultra rapid")) or re.search(r"\bult\b", norm):
        _add_p("ULT")
    if (any(k in norm for k in ("rapid",)) or re.search(r"\brap\b", norm)) and not (
        "ultra-rapid" in norm and " rapid" not in norm.replace("ultra-rapid", "")
    ):
        _add_p("RAP")
    if any(k in norm for k in ("finaln", "final")) or re.search(r"\bfin\b", norm) or (
        "sp3" in norm and not any(x in prods for x in ("ULT", "RAP", "FIN"))
    ):
        _add_p("FIN")

    include_clk = bool(is_ppp_preset or is_nav_preset or re.search(r"\bclk\b", norm) or "ure satelit" in norm or "clock" in norm)
    if include_clk:
        _add_p("CLK")

    include_erp = bool(is_ppp_preset or re.search(r"\berp\b", norm) or "orientacij" in norm or "earth rotation" in norm)
    if include_erp:
        _add_p("ERP")

    include_bia = bool(
        is_nav_preset
        or re.search(r"\b(bia|dcb|osb)\b", norm)
        or "kodni zamik" in norm
        or "pristranskost" in norm
    )
    if include_bia:
        _add_p("BIA")

    include_ionex = bool(re.search(r"\b(ionex|inx)\b", norm) or "ionosfer" in norm or "ionospher" in norm)
    if include_ionex:
        _add_p("IONEX")

    include_eom = bool(
        re.search(r"\beom\b", norm)
        or re.search(r"\bvaj[aeiou]\s*5\b", norm)
        or any(
            k in norm
            for k in (
                "earth orientation matrix",
                "matrika orientacije",
                "iers matrik",
                "itrf v icrf",
                "itrf to icrf",
                "itrf->icrf",
                "nebesni koordinatni sistem",
            )
        )
    )
    if include_eom:
        _add_p("EOM")

    eom_step_seconds = 300
    m_step = re.search(r"\b(150|300|900|3600)\s*(?:s|sec|sek|sekund|sekunde|sekundah)\b", norm)
    if not m_step:
        m_step = re.search(r"(?:eom\s+na|korak(?:om)?|step)\s*(150|300|900|3600)\b", norm)
    if m_step:
        eom_step_seconds = int(m_step.group(1))
    elif any(k in norm for k in ("2.5 min", "2,5 min", "2.5-min", "2,5-min")):
        eom_step_seconds = 150
    elif "15 min" in norm or "15-min" in norm:
        eom_step_seconds = 900
    elif "1 h" in norm or "1h" in norm or "urni korak" in norm:
        eom_step_seconds = 3600

    # Static / Auxiliary Geodetic Reference Products
    include_antex = bool(
        is_ppp_preset
        or is_static_preset
        or any(k in norm for k in ("antex", "igs20.atx", ".atx", "kalibracij", "vaja 5"))
    )
    include_quasigeoid_slo = bool(
        is_static_preset
        or any(k in norm for k in ("kvazigeoid", "quasigeoid", "slo_vrp2016", "vrp2016", "svs2010"))
    )
    include_gpt3 = bool(
        is_ppp_preset
        or is_nav_preset
        or any(k in norm for k in ("gpt3", "troposfer", "tropospher", "tu wien"))
    )
    include_ngs_antcal = bool(any(k in norm for k in ("antcal", "ngs20", "ngs ant")))

    has_any_static = bool(include_antex or include_quasigeoid_slo or include_gpt3 or include_ngs_antcal)
    if not prods and not has_any_static:
        prods = ["BRDC", "RAP", "FIN"]
    # Keep canonical order
    prods = [p for p in EPHEMERIS_PRODUCTS if p in prods]

    # Analysis Centers
    acs: list[str] = []
    if "code" in norm or "aiub" in norm:
        acs.append("CODE")
    if "esoc" in norm or "esa" in norm:
        acs.append("ESOC")
    if "igs" in norm or "cddis" in norm:
        acs.append("IGS")
    if "gfz" in norm:
        acs.append("GFZ")
    if not acs or any(k in norm for k in ("tri centr", "3 centr", "3 igs", "three center")):
        for d_ac in ("CODE", "ESOC", "IGS"):
            if d_ac not in acs:
                acs.append(d_ac)

    has_dl_verb = any(k in norm for k in ("prenesi", "prenos", "pridobi", "download", "fetch", "pripravi zip", "paket"))
    has_check_cue = any(k in norm for k in ("ali so", "ze na voljo", "po koliko dneh", "kdaj bodo", "objavijo", "available yet", "latency", "preveri"))
    check_only = bool(has_check_cue and not has_dl_verb)

    return {
        "task_type": "gnss_ephemeris_download",
        "action": "gnss_ephemeris_download",
        "place_name": "GNSS",
        "sensor": "GNSS (IGS / CODE / ESOC / SOPAC)",
        "resolution_m": 10,
        "radius_m": 1000,
        "index_name": "GNSS",
        "start_date": start_d.isoformat(),
        "end_date": end_d.isoformat(),
        "event_date": start_d.isoformat(),
        "product_types": prods,
        "analysis_centers": acs,
        "include_clk": include_clk,
        "include_erp": include_erp,
        "include_eom": include_eom,
        "eom_step_seconds": eom_step_seconds,
        "include_bia": include_bia,
        "include_ionex": include_ionex,
        "include_brdc_v2": include_brdc_v2,
        "include_antex": include_antex,
        "include_quasigeoid_slo": include_quasigeoid_slo,
        "include_gpt3": include_gpt3,
        "include_ngs_antcal": include_ngs_antcal,
        "decompress_gz": True,
        "check_only": check_only,
    }


_GNSS_PLANNING_CUES: tuple[str, ...] = (
    "gnss",
    "rtk",
    "pdop",
    "hdop",
    "vdop",
    "gdop",
    "skyplot",
    "vidljivost satelit",
    "vidnost satelit",
    "satellite visibility",
    "gnss nacrt",
    "gnss plan",
    "nacrt izmer",
    "planiranj",
    "staticn",
    "fast-static",
    "efemerid",
    "galileo",
    "glonass",
    "beidou",
    "odprto nebo",
    "open sky",
    "signal vrs",
    "vrs signal",
    "maska ovir",
    "obstruction mask",
)


def _is_gnss_planning_query(message: str, *, has_photo: bool = False) -> bool:
    """Detect Slovenian/English GNSS mission-planning queries (including photo-attached site checks)."""
    norm = _normalize_ascii(message)
    if any(cue in norm for cue in _GNSS_PLANNING_CUES):
        # Avoid hijacking pure conceptual Q&A like "Kaj je PDOP?"
        is_pure_qa = bool(re.match(r"^(kaj je|what is|razlozi|explain|definiraj|define)\b", norm))
        if not is_pure_qa:
            return True
    if any(c in norm for c in ("ground truth", "ground-truth", "groundtruthing", "validiraj", "validacij", "validate photo", "in-situ", "raba tal", "worldcover")):
        return False
    if has_photo and any(k in norm for k in ("satelit", "gps", "ovire", "nebo", "izmer", "meritv", "survey", "horizon", "sky")):
        return True
    return False


def extract_gnss_plan_params(message: str) -> dict[str, Any]:
    """Extract GNSS survey date, start/end hours, cutoff angle, constellations, and method hint from natural language."""
    norm = _normalize_ascii(message)
    today = date.today()
    survey_dt = today + timedelta(days=1)  # Default: tomorrow

    if "pojutrisnjem" in norm or "day after tomorrow" in norm:
        survey_dt = today + timedelta(days=2)
    elif "jutri" in norm or "tomorrow" in norm:
        survey_dt = today + timedelta(days=1)
    elif "danes" in norm or "today" in norm:
        survey_dt = today
    else:
        m_iso = re.search(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b", message)
        m_eu = re.search(r"\b(\d{1,2})\.(\d{1,2})\.(20\d{2})\b", message)
        if m_iso:
            try:
                survey_dt = date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
            except ValueError:
                pass
        elif m_eu:
            try:
                survey_dt = date(int(m_eu.group(3)), int(m_eu.group(2)), int(m_eu.group(1)))
            except ValueError:
                pass

    # Hour range: e.g. "med 8:00 in 12:00", "od 8 do 12", "between 8 and 14", "8:00-12:00"
    start_h, end_h = 7, 18
    m_hr = re.search(
        r"(?:med|od|between|from)\s+(\d{1,2})(?::\d{2})?\s*(?:h|ur[aie]?)?\s*(?:in|do|and|to|-|–)\s*(\d{1,2})(?::\d{2})?",
        norm,
    )
    if not m_hr:
        m_hr = re.search(r"\b(\d{1,2}):00\s*[-–]\s*(\d{1,2}):00\b", message)
    if m_hr:
        try:
            h1, h2 = int(m_hr.group(1)), int(m_hr.group(2))
            if 0 <= h1 <= 23 and 1 <= h2 <= 24 and h2 > h1:
                start_h, end_h = h1, h2
        except ValueError:
            pass

    # Elevation cutoff mask
    cutoff_deg = 15.0
    m_cut = re.search(r"(?:mask[aeu]?|cutoff|elevacij\w*)\s*(?:kot\w*)?\s*(\d{1,2})\s*°?", norm)
    if m_cut:
        try:
            c_v = float(m_cut.group(1))
            if 5.0 <= c_v <= 35.0:
                cutoff_deg = c_v
        except ValueError:
            pass

    # Constellations (default: all 4; narrow only if user explicitly specifies "samo GPS" / "only GPS")
    consts = list(GNSS_CONSTELLATIONS)
    if any(k in norm for k in ("samo ", "only ")):
        picked = [
            c for c in GNSS_CONSTELLATIONS
            if c.lower() in norm
        ]
        if picked:
            consts = picked

    # Method hint
    method_hint = "auto"
    if "static" in norm or "staticn" in norm:
        method_hint = "Static"
    elif "rtk" in norm or "signal" in norm:
        method_hint = "RTK"

    return {
        "survey_date": survey_dt.isoformat(),
        "start_hour": start_h,
        "end_hour": end_h,
        "cutoff_deg": cutoff_deg,
        "constellations": consts,
        "method_hint": method_hint,
    }


def analyze_field_photo_for_gnss(
    image_bytes: bytes | None,
    *,
    compass_dir: str = "unknown",
    user_prompt: str = "",
    api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
    lang: str = "sl",
) -> dict[str, Any]:
    """Analyze a field site photo with Gemini Vision to estimate local GNSS sky obstructions & multipath risk.

    Resizes the photo to max 1024 px JPEG before sending, never returns raw image bytes,
    and degrades gracefully if no photo is provided or Gemini Vision is unavailable.
    """
    c_dir = str(compass_dir or "unknown").strip()
    if not image_bytes or not isinstance(image_bytes, (bytes, bytearray)):
        return {
            "available": False,
            "compass_dir": c_dir,
            "note_sl": "Terenska fotografija ni bila priložena.",
            "note_en": "No field photo was attached.",
        }

    resolved_key, _ = get_active_gemini_api_key(api_key)
    if not resolved_key:
        return {
            "available": False,
            "compass_dir": c_dir,
            "note_sl": "Gemini Vision API ključ ni nastavljen — analiza ovir iz terenske fotografije je bila preskočena; uporabljen je popolni CelesTrak SGP4 + DEM + Sentinel-2 model.",
            "note_en": "Gemini Vision API key is not configured — field-photo analysis was skipped; using full CelesTrak SGP4 + DEM + Sentinel-2 model.",
        }

    # Resize to max 1024 px JPEG (fast, low RAM)
    try:
        import base64

        jpeg_bytes = convert_heif_to_jpeg_bytes(
            image_bytes,
            force_jpeg=True,
            max_dim=1024,
            quality=82,
        )
        if not jpeg_bytes:
            raise ValueError("Empty JPEG conversion output")
        jpeg_b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    except Exception:
        return {
            "available": False,
            "compass_dir": c_dir,
            "note_sl": "Priložene fotografije ni bilo mogoče prebrati — uporabljen je satelitski DEM + Sentinel-2 model ovir.",
            "note_en": "Could not decode the attached photo — using satellite DEM + Sentinel-2 obstruction model.",
        }

    lang_lbl = "Slovenian" if lang == "sl" else "English"
    vision_prompt = (
        "You are a licensed geodetic surveyor assessing a field site photograph for GNSS (RTK / Static) satellite visibility and multipath risk.\n"
        f"Compass orientation provided by the surveyor: {c_dir}.\n"
        f"Surveyor note: {user_prompt[:300]}\n"
        f"Respond in STRICT JSON ONLY (no markdown fences) in {lang_lbl} with these exact keys:\n"
        "{\n"
        '  "estimated_sky_openness_pct": integer 0..100,\n'
        '  "estimated_local_mask_deg": number 0..75 (effective local elevation obstruction angle in degrees caused by visible trees/buildings/walls),\n'
        '  "obstruction_types": list of 1-4 concise obstruction strings visible in the photo (e.g. ["goste drevesne krošnje", "bližnja fasada objekta"]),\n'
        '  "multipath_risk": "Nizko" | "Zmerno" | "Visoko",\n'
        '  "affected_sector_note": concise 1-2 sentence description of which part of the sky is obstructed based on the photo and compass direction,\n'
        '  "field_setup_tips": concrete 1-2 sentence geodetic field advice (pole height, offset distance from facade/trees, RTK vs Static)\n'
        "}\n"
        "Assess strictly from what is visible in the photo. Do not fabricate objects."
    )
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": vision_prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": jpeg_b64}},
                ],
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.15,
            "maxOutputTokens": 8192,
        },
    }
    try:
        raw_txt, used_m, _, _ = _call_gemini_rest_with_fallback(
            payload, api_key=resolved_key, model=model, timeout=25
        )
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_txt.strip(), flags=re.DOTALL).strip()
        parsed = json.loads(cleaned)
        open_pct = max(0, min(100, int(round(float(parsed.get("estimated_sky_openness_pct", 65))))))
        mask_deg = max(0.0, min(75.0, round(float(parsed.get("estimated_local_mask_deg", 20.0)), 1)))
        raw_mp = str(parsed.get("multipath_risk") or "Zmerno").strip().lower()
        if raw_mp in ("visoko", "high"):
            mp_clean = "Visoko"
        elif raw_mp in ("nizko", "low"):
            mp_clean = "Nizko"
        else:
            mp_clean = "Zmerno"
        obs_types = [str(x).strip()[:80] for x in (parsed.get("obstruction_types") or []) if str(x).strip()][:5]
        return {
            "available": True,
            "compass_dir": c_dir,
            "estimated_sky_openness_pct": open_pct,
            "estimated_local_mask_deg": mask_deg,
            "obstruction_types": obs_types,
            "multipath_risk": mp_clean,
            "affected_sector_note": str(parsed.get("affected_sector_note") or "").strip()[:320],
            "field_setup_tips": str(parsed.get("field_setup_tips") or "").strip()[:360],
            "vision_model": used_m,
        }
    except Exception:
        return {
            "available": False,
            "compass_dir": c_dir,
            "note_sl": "Gemini Vision analiza fotografije trenutno ni bila uspešna — uporabljen je popolni CelesTrak SGP4 + DEM + Sentinel-2 model.",
            "note_en": "Gemini Vision photo analysis was unavailable — using full CelesTrak SGP4 + DEM + Sentinel-2 model.",
        }


ESA_WORLDCOVER_CLASSES_SL: dict[int, str] = {
    10: "Gozd / Drevesna pokrovnost (10)",
    20: "Grmičevje (20)",
    30: "Travnik / Pašnik (30)",
    40: "Njiva / Kmetijska površina (40)",
    50: "Pozidano območje (50)",
    60: "Gola tla / Redka vegetacija (60)",
    70: "Sneg in led (70)",
    80: "Voda (80)",
    90: "Močvirje / Mokrišče (90)",
    95: "Mangrove (95)",
    100: "Mah in lišaji (100)",
}

ESA_WORLDCOVER_CLASSES_EN: dict[int, str] = {
    10: "Tree cover / Forest (10)",
    20: "Shrubland (20)",
    30: "Grassland (30)",
    40: "Cropland (40)",
    50: "Built-up (50)",
    60: "Bare / sparse vegetation (60)",
    70: "Snow and ice (70)",
    80: "Permanent water bodies (80)",
    90: "Herbaceous wetland (90)",
    95: "Mangroves (95)",
    100: "Moss and lichen (100)",
}


def format_worldcover_class(code: int | None, lang: str = "sl") -> str:
    """Return human-readable ESA WorldCover 10 m class name with numeric code."""
    if code is None or int(code) <= 0:
        return "Ni podatka" if lang == "sl" else "No data"
    c = int(code)
    table = ESA_WORLDCOVER_CLASSES_EN if lang == "en" else ESA_WORLDCOVER_CLASSES_SL
    return table.get(c, f"Razred {c}" if lang == "sl" else f"Class {c}")


def _exif_rational_to_float(val: Any) -> float | None:
    """Safely convert Pillow IFDRational, (num, den) tuple, rational string ('14523/100'), or scalar to finite float."""
    if val is None:
        return None
    try:
        if isinstance(val, (bytes, bytearray, memoryview)):
            val = bytes(val).decode("utf-8", errors="ignore").replace("\x00", "").strip()
        if isinstance(val, str):
            s = val.strip().rstrip("°").strip()
            if not s:
                return None
            if "/" in s:
                parts = s.split("/")
                if len(parts) == 2:
                    num = float(parts[0].strip())
                    den = float(parts[1].strip())
                    if den == 0.0:
                        return None
                    out = num / den
                    return out if math.isfinite(out) else None
                return None
            out = float(s)
            return out if math.isfinite(out) else None
        if isinstance(val, (tuple, list)):
            if len(val) >= 2:
                num, den = float(val[0]), float(val[1])
                if den == 0.0:
                    return None
                out = num / den
                return out if math.isfinite(out) else None
            if len(val) == 1:
                return _exif_rational_to_float(val[0])
            return None
        num_attr = getattr(val, "numerator", None)
        den_attr = getattr(val, "denominator", None)
        if num_attr is not None and den_attr is not None:
            den_f = float(den_attr)
            if den_f == 0.0:
                return None
            out = float(num_attr) / den_f
            return out if math.isfinite(out) else None
        out = float(val)
        return out if math.isfinite(out) else None
    except Exception:
        return None


def _exif_decode_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (bytes, bytearray)):
        try:
            txt = bytes(val).decode("utf-8", errors="ignore")
        except Exception:
            txt = bytes(val).decode("latin1", errors="ignore")
    else:
        txt = str(val)
    return txt.replace("\x00", "").strip()


def _exif_dms_to_decimal(dms: Any, ref: Any) -> float | None:
    """Convert EXIF DMS rational triplet + hemisphere ref ('N'/'S'/'E'/'W') to signed decimal degrees."""
    if dms is None:
        return None
    if isinstance(dms, (int, float)):
        deg_val = float(dms)
    elif hasattr(dms, "numerator") and hasattr(dms, "denominator"):
        deg_val = _exif_rational_to_float(dms)
        if deg_val is None:
            return None
    elif isinstance(dms, (tuple, list)):
        if len(dms) >= 3:
            d = _exif_rational_to_float(dms[0])
            m = _exif_rational_to_float(dms[1])
            s = _exif_rational_to_float(dms[2])
            if d is None or m is None or s is None:
                return None
            deg_val = abs(d) + abs(m) / 60.0 + abs(s) / 3600.0
        elif len(dms) == 2 and all(not isinstance(x, (tuple, list)) for x in dms):
            # Handle malformed numeric pair (deg, min) or rational
            maybe_rat = _exif_rational_to_float(dms)
            if maybe_rat is not None:
                deg_val = maybe_rat
            else:
                return None
        elif len(dms) == 1:
            d = _exif_rational_to_float(dms[0])
            if d is None:
                return None
            deg_val = d
        else:
            return None
    else:
        return None

    if not math.isfinite(deg_val):
        return None
    ref_s = _exif_decode_str(ref).upper()
    if ref_s.startswith(("S", "W")):
        deg_val = -abs(deg_val)
    elif ref_s.startswith(("N", "E")):
        deg_val = abs(deg_val)
    return deg_val


_HEIF_FTYP_BRANDS: tuple[bytes, ...] = (
    b"heic",
    b"heix",
    b"hevc",
    b"hevx",
    b"mif1",
    b"msf1",
    b"heim",
    b"heis",
    b"hevm",
    b"hevs",
)


def is_heif_image(image_bytes: bytes | None, filename: str = "") -> bool:
    """Detect whether an uploaded image is HEIC/HEIF by extension or ISO-BMFF ftyp box."""
    fname = str(filename or "").strip().lower()
    if fname.endswith((".heic", ".heif")):
        return True
    if not image_bytes or not isinstance(image_bytes, (bytes, bytearray, memoryview)):
        return False
    head = bytes(image_bytes[:64])
    if len(head) >= 12 and head[4:8] == b"ftyp":
        return any(brand in head[8:] for brand in _HEIF_FTYP_BRANDS)
    return False


def convert_heif_to_jpeg_bytes(
    image_bytes: bytes | None,
    filename: str = "",
    *,
    force_jpeg: bool = False,
    max_dim: int | None = None,
    quality: int = 88,
) -> bytes | None:
    """Convert HEIC/HEIF (or any image when force_jpeg=True) to EXIF-oriented RGB JPEG bytes.

    When ``force_jpeg=False`` and the payload is not HEIC/HEIF, returns the original bytes
    unchanged (preserving PNG alpha transparency and avoiding extra re-encoding).
    """
    if not image_bytes or not isinstance(image_bytes, (bytes, bytearray, memoryview)):
        return None
    raw = bytes(image_bytes)
    if not raw:
        return None
    if not force_jpeg and not is_heif_image(raw, filename):
        return raw

    import io
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(raw)) as im:
        im_oriented = ImageOps.exif_transpose(im)
        im_rgb = im_oriented.convert("RGB")
        if max_dim is not None and int(max_dim) > 0:
            im_rgb.thumbnail((int(max_dim), int(max_dim)))
        buf = io.BytesIO()
        im_rgb.save(buf, format="JPEG", quality=int(quality), optimize=True)
        return buf.getvalue()


def _deg_to_cardinal_code(deg: float) -> str:
    """Map compass azimuth degrees [0..360) to standard cardinal code ('N', 'E', 'S', 'W')."""
    d = float(deg) % 360.0
    if d >= 315.0 or d < 45.0:
        return "N"
    if d < 135.0:
        return "E"
    if d < 225.0:
        return "S"
    return "W"


def _deg_to_cardinal_sl(deg: float) -> str:
    """Map compass azimuth degrees [0..360) to bilingual Slovenian label ('S (N)', 'V (E)', 'J (S)', 'Z (W)')."""
    code = _deg_to_cardinal_code(deg)
    return {
        "N": "S (N)",
        "E": "V (E)",
        "S": "J (S)",
        "W": "Z (W)",
    }[code]


def _load_exif_from_bytes(raw_exif: bytes | bytearray | memoryview | None) -> Any | None:
    """Safely parse raw EXIF/TIFF bytes (including ISO-BMFF 4-byte offset boxes) into PIL.Image.Exif."""
    if not raw_exif or not isinstance(raw_exif, (bytes, bytearray, memoryview)):
        return None
    raw = bytes(raw_exif)
    if len(raw) < 8:
        return None
    try:
        from PIL import Image

        candidates: list[bytes] = [raw]
        for marker in (b"Exif\x00\x00", b"MM\x00*", b"II*\x00"):
            idx = raw.find(marker, 0, min(len(raw), 32))
            if idx > 0:
                candidates.append(raw[idx:])
        for cand in candidates:
            try:
                ex = Image.Exif()
                ex.load(cand)
                if len(ex) > 0:
                    return ex
            except Exception:
                continue
    except Exception:
        return None
    return None


def _extract_xmp_heading(xmp_blobs: Sequence[bytes | str]) -> tuple[float | None, str | None]:
    """Extract compass azimuth (deg) and reference ('T'/'M') from XMP XML blocks."""
    if not xmp_blobs:
        return None, None
    tag_priority = (
        "exif:GPSImgDirection",
        "GPSImgDirection",
        "exif:GPSDestBearing",
        "GPSDestBearing",
        "GPano:PoseHeadingDegrees",
        "PoseHeadingDegrees",
        "GCamera:Direction",
        "Camera:Direction",
    )
    ref_priority = (
        "exif:GPSImgDirectionRef",
        "GPSImgDirectionRef",
        "exif:GPSDestBearingRef",
        "GPSDestBearingRef",
    )

    decoded_texts: list[str] = []
    for blob in xmp_blobs:
        if not blob:
            continue
        if isinstance(blob, (bytes, bytearray, memoryview)):
            txt = bytes(blob).decode("utf-8", errors="ignore")
        else:
            txt = str(blob)
        if txt.strip():
            decoded_texts.append(txt)

    heading_deg: float | None = None
    heading_ref: str | None = None

    for txt in decoded_texts:
        if heading_deg is None:
            for tag in tag_priority:
                esc = re.escape(tag)
                attr_m = re.search(rf"(?<![A-Za-z0-9_:]){esc}\s*=\s*[\"']([^\"']+)[\"']", txt, flags=re.IGNORECASE)
                elem_m = re.search(rf"<{esc}(?:\s+[^>]*)?>\s*([^<\s][^<]*?)\s*</{esc}>", txt, flags=re.IGNORECASE)
                raw_val = attr_m.group(1) if attr_m else (elem_m.group(1) if elem_m else None)
                if raw_val is not None:
                    val_f = _exif_rational_to_float(raw_val)
                    if val_f is not None:
                        heading_deg = round(float(val_f) % 360.0, 1)
                        break

        if heading_ref is None:
            for rtag in ref_priority:
                resc = re.escape(rtag)
                rattr = re.search(rf"(?<![A-Za-z0-9_:]){resc}\s*=\s*[\"']\s*([TM])\s*[\"']", txt, flags=re.IGNORECASE)
                relem = re.search(rf"<{resc}(?:\s+[^>]*)?>\s*([TM])\s*</{resc}>", txt, flags=re.IGNORECASE)
                rval = rattr.group(1) if rattr else (relem.group(1) if relem else None)
                if rval:
                    heading_ref = rval.upper()
                    break

        if heading_deg is not None and heading_ref is not None:
            break

    return heading_deg, heading_ref


def extract_photo_exif(image_bytes: bytes | None) -> dict[str, Any]:
    """Safely extract EXIF/XMP GPS, D96/TM, altitude, compass azimuth, timestamp, and camera model.

    Explicitly inspects Pillow GPS sub-IFD (``0x8825``), Exif sub-IFD (``0x8769``), raw ``pillow_heif``
    metadata blocks, ``GPSImgDirection`` (tag 17), ``GPSDestBearing`` (tag 24), and XMP direction tags.
    Never raises on stripped, WhatsApp-recompressed, PNG, WEBP, HEIC/HEIF, or invalid image bytes.
    """
    empty: dict[str, Any] = {
        "lat": None,
        "lon": None,
        "altitude_m": None,
        "heading_deg": None,
        "heading_ref": None,
        "captured_at": None,
        "camera_model": None,
        "has_gps": False,
        "has_heading": False,
        "d96_e": None,
        "d96_n": None,
    }
    if not image_bytes or not isinstance(image_bytes, (bytes, bytearray, memoryview)):
        return empty

    raw_bytes = bytes(image_bytes)
    try:
        import io
        from PIL import Image

        with Image.open(io.BytesIO(raw_bytes)) as im:
            exif_obj = im.getexif()
            info_dict = dict(getattr(im, "info", {}) or {})
            info_exif_obj = _load_exif_from_bytes(info_dict.get("exif"))
            if (not exif_obj or len(exif_obj) == 0) and info_exif_obj is not None:
                exif_obj = info_exif_obj

            legacy_exif: dict[Any, Any] = {}
            try:
                raw_legacy = im._getexif()  # type: ignore[attr-defined]
                if isinstance(raw_legacy, dict):
                    legacy_exif = raw_legacy
            except Exception:
                legacy_exif = {}

            gps_ifd: dict[Any, Any] = {}
            exif_sub: dict[Any, Any] = {}

            def _absorb_exif_container(cand_exif: Any) -> None:
                nonlocal gps_ifd, exif_sub
                if not cand_exif:
                    return
                if not gps_ifd:
                    try:
                        gps_cand = cand_exif.get_ifd(0x8825)
                        if isinstance(gps_cand, dict) and gps_cand:
                            gps_ifd = dict(gps_cand)
                    except Exception:
                        pass
                if not exif_sub:
                    try:
                        sub_cand = cand_exif.get_ifd(0x8769)
                        if isinstance(sub_cand, dict) and sub_cand:
                            exif_sub = dict(sub_cand)
                    except Exception:
                        pass

            _absorb_exif_container(exif_obj)
            _absorb_exif_container(info_exif_obj)

            xmp_blobs: list[bytes | str] = []
            for xk in ("xmp", "XML:com.adobe.xmp"):
                xv = info_dict.get(xk)
                if xv:
                    xmp_blobs.append(xv)

            heif_extra_exif = None
            if is_heif_image(raw_bytes) and (not gps_ifd or not exif_sub or not xmp_blobs):
                try:
                    import pillow_heif

                    heif_img = pillow_heif.open_heif(io.BytesIO(raw_bytes))
                    h_info = dict(getattr(heif_img, "info", {}) or {})
                    if h_info.get("exif"):
                        heif_extra_exif = _load_exif_from_bytes(h_info.get("exif"))
                        _absorb_exif_container(heif_extra_exif)
                    if h_info.get("xmp"):
                        xmp_blobs.append(h_info["xmp"])
                    for meta_item in (h_info.get("metadata") or []):
                        if not isinstance(meta_item, dict):
                            continue
                        m_type = str(meta_item.get("type") or "").lower()
                        m_data = meta_item.get("data")
                        if not m_data:
                            continue
                        if "exif" in m_type and (not gps_ifd or not exif_sub):
                            m_exif = _load_exif_from_bytes(m_data)
                            if heif_extra_exif is None and m_exif is not None:
                                heif_extra_exif = m_exif
                            _absorb_exif_container(m_exif)
                        elif "xmp" in m_type or (isinstance(m_data, (bytes, bytearray)) and (b"xmpmeta" in m_data or b"<rdf:RDF" in m_data)):
                            xmp_blobs.append(m_data)
                except Exception:
                    pass

            if not gps_ifd and exif_obj and isinstance(exif_obj.get(34853), dict):
                gps_ifd = dict(exif_obj[34853])
            if not gps_ifd and isinstance(legacy_exif.get(34853), dict):
                gps_ifd = dict(legacy_exif[34853])

            if not xmp_blobs:
                for start_tag, end_tag in ((b"<x:xmpmeta", b"</x:xmpmeta>"), (b"<rdf:RDF", b"</rdf:RDF>")):
                    s_idx = raw_bytes.find(start_tag)
                    if s_idx != -1:
                        e_idx = raw_bytes.find(end_tag, s_idx)
                        if e_idx != -1:
                            xmp_blobs.append(raw_bytes[s_idx : e_idx + len(end_tag)])
                        else:
                            xmp_blobs.append(raw_bytes[s_idx : s_idx + 16384])
                        break

            def _get_tag(tag_id: int) -> Any:
                if exif_sub and tag_id in exif_sub:
                    return exif_sub[tag_id]
                if exif_obj and tag_id in exif_obj:
                    return exif_obj[tag_id]
                if info_exif_obj and tag_id in info_exif_obj:
                    return info_exif_obj[tag_id]
                if heif_extra_exif and tag_id in heif_extra_exif:
                    return heif_extra_exif[tag_id]
                return legacy_exif.get(tag_id)

            lat_raw = _exif_dms_to_decimal(gps_ifd.get(2), gps_ifd.get(1))
            lon_raw = _exif_dms_to_decimal(gps_ifd.get(4), gps_ifd.get(3))
            has_gps = (
                lat_raw is not None
                and lon_raw is not None
                and -90.0 <= lat_raw <= 90.0
                and -180.0 <= lon_raw <= 180.0
                and not (abs(lat_raw) < 1e-6 and abs(lon_raw) < 1e-6)
            )

            lat_out = round(float(lat_raw), 6) if has_gps and lat_raw is not None else None
            lon_out = round(float(lon_raw), 6) if has_gps and lon_raw is not None else None

            d96_e_out: float | None = None
            d96_n_out: float | None = None
            if has_gps and lat_out is not None and lon_out is not None:
                try:
                    e_v, n_v = transform_coords(lon_out, lat_out, 4326, 3794)
                    if math.isfinite(e_v) and math.isfinite(n_v):
                        d96_e_out = round(float(e_v), 1)
                        d96_n_out = round(float(n_v), 1)
                except Exception:
                    d96_e_out = None
                    d96_n_out = None

            alt_out: float | None = None
            alt_val = _exif_rational_to_float(gps_ifd.get(6))
            if alt_val is not None:
                alt_ref = gps_ifd.get(5)
                is_below = (
                    alt_ref == 1
                    or alt_ref == b"\x01"
                    or _exif_decode_str(alt_ref) == "1"
                )
                alt_out = round(-abs(alt_val) if is_below else float(alt_val), 1)

            heading_out: float | None = None
            heading_ref_out: str | None = None
            hd_val = _exif_rational_to_float(gps_ifd.get(17))
            if hd_val is not None:
                heading_out = round(float(hd_val) % 360.0, 1)
                href_s = _exif_decode_str(gps_ifd.get(16)).upper()
                heading_ref_out = href_s if href_s in ("T", "M") else None
            else:
                bearing_val = _exif_rational_to_float(gps_ifd.get(24))
                if bearing_val is not None:
                    heading_out = round(float(bearing_val) % 360.0, 1)
                    bref_s = _exif_decode_str(gps_ifd.get(23)).upper()
                    heading_ref_out = bref_s if bref_s in ("T", "M") else None
                else:
                    xmp_hd, xmp_ref = _extract_xmp_heading(xmp_blobs)
                    if xmp_hd is not None:
                        heading_out = xmp_hd
                        heading_ref_out = xmp_ref

            captured_out: str | None = None
            for dt_tag in (36867, 36868, 306):
                raw_dt = _exif_decode_str(_get_tag(dt_tag))
                if raw_dt:
                    m_dt = re.match(r"(\d{4})[:\-](\d{2})[:\-](\d{2})\s+(\d{2}):(\d{2})", raw_dt)
                    if m_dt:
                        captured_out = f"{m_dt.group(1)}-{m_dt.group(2)}-{m_dt.group(3)} {m_dt.group(4)}:{m_dt.group(5)}"
                        break
                    captured_out = raw_dt[:16]
                    break

            make_s = _exif_decode_str(_get_tag(271))
            model_s = _exif_decode_str(_get_tag(272))
            cam_parts: list[str] = []
            if make_s and model_s:
                if model_s.lower().startswith(make_s.lower()):
                    cam_parts = [model_s]
                else:
                    cam_parts = [make_s, model_s]
            elif model_s:
                cam_parts = [model_s]
            elif make_s:
                cam_parts = [make_s]
            cam_out = re.sub(r"\s+", " ", " ".join(cam_parts)).strip() or None

            return {
                "lat": lat_out,
                "lon": lon_out,
                "altitude_m": alt_out,
                "heading_deg": heading_out,
                "heading_ref": heading_ref_out,
                "captured_at": captured_out,
                "camera_model": cam_out,
                "has_gps": bool(has_gps),
                "has_heading": bool(heading_out is not None),
                "d96_e": d96_e_out,
                "d96_n": d96_n_out,
            }
    except Exception:
        return empty


def extract_explicit_prompt_coords(text: str) -> tuple[float, float] | None:
    """Extract explicit WGS84 or D96/TM coordinates typed directly inside a user prompt."""
    clean = str(text or "").strip()
    if not clean:
        return None
    hit = _extract_coords_from_text(clean)
    if hit is not None:
        return hit

    # D96/TM explicit pair: E 461500, N 101500
    m_d96 = re.search(
        r"(?:\bE(?:asting)?\s*[=:]?\s*)(\d{6}(?:[.,]\d+)?)\s*[,;\s]+\s*(?:N(?:orthing)?\s*[=:]?\s*)(\d{5,6}(?:[.,]\d+)?)",
        clean,
        re.IGNORECASE,
    )
    if m_d96:
        try:
            e_v = float(m_d96.group(1).replace(",", "."))
            n_v = float(m_d96.group(2).replace(",", "."))
            if 350_000.0 <= e_v <= 650_000.0 and 15_000.0 <= n_v <= 210_000.0:
                lon_v, lat_v = transform_coords(e_v, n_v, 3794, 4326)
                if -90.0 <= lat_v <= 90.0 and -180.0 <= lon_v <= 180.0:
                    return round(float(lat_v), 6), round(float(lon_v), 6)
        except Exception:
            pass

    # Bare high-precision WGS84 decimal pair: 46.15901, 15.05498
    m_dec = re.search(
        r"(?<![\d.])([+-]?\d{1,2}\.\d{3,})\s*[,;\s]+\s*([+-]?\d{1,3}\.\d{3,})(?!\d)",
        clean,
    )
    if m_dec:
        try:
            lat_v = float(m_dec.group(1))
            lon_v = float(m_dec.group(2))
            if -90.0 <= lat_v <= 90.0 and -180.0 <= lon_v <= 180.0:
                return round(lat_v, 6), round(lon_v, 6)
        except Exception:
            pass
    return None


def _sample_point_and_3x3(
    arr_2d: np.ndarray,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    pt_x: float,
    pt_y: float,
) -> tuple[float | None, float | None]:
    """Sample nearest pixel value and 3x3 finite mean around (pt_x, pt_y)."""
    arr = np.asarray(arr_2d, dtype=np.float64)
    xv = np.asarray(x_vals, dtype=np.float64)
    yv = np.asarray(y_vals, dtype=np.float64)
    if arr.ndim != 2 or xv.size == 0 or yv.size == 0:
        return None, None
    ix = int(np.argmin(np.abs(xv - float(pt_x))))
    iy = int(np.argmin(np.abs(yv - float(pt_y))))
    pt_raw = float(arr[iy, ix])
    pt_val = round(pt_raw, 4) if math.isfinite(pt_raw) else None
    win = arr[max(0, iy - 1) : min(arr.shape[0], iy + 2), max(0, ix - 1) : min(arr.shape[1], ix + 2)]
    fin = win[np.isfinite(win)]
    mean_3x3 = round(float(np.mean(fin)), 4) if fin.size > 0 else None
    return pt_val, mean_3x3


def _upsample_overlay_data_uri(data_uri: str, *, min_dim: int = 420) -> str:
    """Upsample a small base64 PNG overlay data URI to at least ``min_dim × min_dim`` using LANCZOS."""
    if not data_uri or not isinstance(data_uri, str) or "," not in data_uri:
        return data_uri
    try:
        import base64
        import io
        from PIL import Image

        header, b64_part = data_uri.split(",", 1)
        raw = base64.b64decode(b64_part)
        with Image.open(io.BytesIO(raw)) as im:
            w, h = im.size
            if w <= 0 or h <= 0 or (w >= min_dim and h >= min_dim):
                return data_uri
            scale = max(float(min_dim) / float(w), float(min_dim) / float(h))
            new_w = max(int(min_dim), int(round(w * scale)))
            new_h = max(int(min_dim), int(round(h * scale)))
            up = im.convert("RGBA").resize((new_w, new_h), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            up.save(buf, format="PNG", optimize=True)
            return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"
    except Exception:
        return data_uri


def fetch_ground_truth_satellite_context(
    lat: float,
    lon: float,
    *,
    lang: str = "sl",
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Fetch ±500 m Sentinel-2 RGB/NDVI/NDWI/NDBI, ESA WorldCover 10 m, and Copernicus DEM 30 m context."""
    def _prog(frac: float, msg: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(frac, msg)
            except Exception:
                pass

    lat_f = float(lat)
    lon_f = float(lon)
    in_slo = is_in_slovenia(lat_f, lon_f)
    target_epsg = CRS_D96TM if in_slo else get_auto_utm_epsg(lat_f, lon_f)
    bbox_4326, bbox_metric = bbox_from_point_wgs84(lat_f, lon_f, 500.0)
    pt_x, pt_y = transform_coords(lon_f, lat_f, 4326, target_epsg)

    d96_e_val: float | None = None
    d96_n_val: float | None = None
    try:
        e_tmp, n_tmp = transform_coords(lon_f, lat_f, 4326, 3794)
        if math.isfinite(e_tmp) and math.isfinite(n_tmp):
            d96_e_val = round(float(e_tmp), 1)
            d96_n_val = round(float(n_tmp), 1)
    except Exception:
        pass

    metrics: dict[str, Any] = {
        "s2_date": None,
        "s2_cloud_pct": None,
        "ndvi_pt": None,
        "ndvi_3x3": None,
        "ndwi_pt": None,
        "ndwi_3x3": None,
        "ndbi_pt": None,
        "ndbi_3x3": None,
        "worldcover_code": None,
        "worldcover_code_3x3": None,
        "worldcover_label": format_worldcover_class(None, lang=lang),
        "worldcover_label_3x3": format_worldcover_class(None, lang=lang),
        "dem_elevation_m": None,
        "dem_slope_deg": None,
        "dem_aspect_deg": None,
    }

    s2_rgb_uri: str | None = None
    s2_rgb_bounds: list[list[float]] | None = None
    grid_x: np.ndarray | None = None
    grid_y: np.ndarray | None = None

    # 1. Sentinel-2 L2A (latest clear within 90d -> 240d -> full recent archive)
    _prog(0.20, "Pridobivam zadnji jasni posnetek Sentinel-2 L2A (±500 m)..." if lang == "sl" else "Fetching latest clear Sentinel-2 L2A scene (±500 m)...")
    try:
        today_dt = date.today()
        chosen_item = None
        chosen_row = None
        for d_start, max_cc, min_cov in (
            ((today_dt - timedelta(days=90)).isoformat(), 25, 50.0),
            ((today_dt - timedelta(days=240)).isoformat(), 50, 30.0),
            ("2024-06-01", 35, 30.0),
        ):
            items_s2, df_s2 = search_scenes(
                sensor=SENSOR_S2,
                bbox_4326=bbox_4326,
                start_date=d_start,
                end_date=today_dt.isoformat(),
                max_cloud_cover=max_cc,
                limit=12,
                min_coverage_pct=min_cov,
            )
            if items_s2 and isinstance(df_s2, pd.DataFrame) and not df_s2.empty:
                for row_i in range(len(items_s2)):
                    # Verify item loads cleanly and has usable coverage
                    chosen_item = items_s2[row_i]
                    chosen_row = df_s2.iloc[row_i]
                    break
                if chosen_item is not None:
                    break

        if chosen_item is not None and chosen_row is not None:
            ds_s2 = load_scene(
                sensor=SENSOR_S2,
                item=chosen_item,
                bbox_4326=bbox_4326,
                bands=["B04", "B03", "B02", "B08", "B11"],
                target_epsg=target_epsg,
                resolution=10.0,
            )
            if "x" in ds_s2.coords and "y" in ds_s2.coords:
                grid_x = np.asarray(ds_s2.coords["x"].values, dtype=np.float64)
                grid_y = np.asarray(ds_s2.coords["y"].values, dtype=np.float64)
                metrics["s2_date"] = str(chosen_row.get("date_str") or "")
                cc_raw = chosen_row.get("cloud_cover")
                if cc_raw is not None and pd.notna(cc_raw):
                    metrics["s2_cloud_pct"] = round(float(cc_raw), 1)
                for idx_k, pt_k, m_k in (
                    ("NDVI", "ndvi_pt", "ndvi_3x3"),
                    ("NDWI", "ndwi_pt", "ndwi_3x3"),
                    ("NDBI", "ndbi_pt", "ndbi_3x3"),
                ):
                    try:
                        da_i = compute_index(ds_s2, idx_k)
                        p_v, m_v = _sample_point_and_3x3(da_i.values, grid_x, grid_y, pt_x, pt_y)
                        metrics[pt_k] = p_v
                        metrics[m_k] = m_v
                    except Exception:
                        pass
                try:
                    s2_rgb_uri, s2_rgb_bounds = raster_to_map_overlay_png(
                        ds_s2[["B04", "B03", "B02"]],
                        src_epsg=target_epsg,
                        is_rgb=True,
                        bands=["B04", "B03", "B02"],
                        max_width=900,
                    )
                    if s2_rgb_uri:
                        s2_rgb_uri = _upsample_overlay_data_uri(s2_rgb_uri, min_dim=420)
                except Exception:
                    s2_rgb_uri, s2_rgb_bounds = None, None
    except Exception:
        pass

    # Fallback 10 m metric grid if Sentinel-2 returned no scenes
    if grid_x is None or grid_y is None or grid_x.size < 2 or grid_y.size < 2:
        grid_x = np.arange(float(bbox_metric[0]), float(bbox_metric[2]) + 1.0, 10.0, dtype=np.float64)
        grid_y = np.arange(float(bbox_metric[3]), float(bbox_metric[1]) - 1.0, -10.0, dtype=np.float64)

    # 2. ESA WorldCover 10 m
    _prog(0.42, "Pridobivam ESA WorldCover 10 m rabo tal..." if lang == "sl" else "Fetching ESA WorldCover 10 m land cover...")
    wc_overlay_uri: str | None = None
    wc_bounds: list[list[float]] | None = None
    try:
        wc_arr = fetch_esa_worldcover_grid(
            bbox_4326=bbox_4326,
            x_coords=grid_x,
            y_coords=grid_y,
            target_epsg=target_epsg,
            timeout_s=10.0,
        )
        if wc_arr is not None and wc_arr.ndim == 2 and wc_arr.size > 0:
            ix = int(np.argmin(np.abs(grid_x - float(pt_x))))
            iy = int(np.argmin(np.abs(grid_y - float(pt_y))))
            wc_pt = int(wc_arr[iy, ix])
            win_wc = wc_arr[max(0, iy - 1) : min(wc_arr.shape[0], iy + 2), max(0, ix - 1) : min(wc_arr.shape[1], ix + 2)]
            nz_wc = win_wc[win_wc > 0]
            if nz_wc.size > 0:
                vals_u, counts_u = np.unique(nz_wc, return_counts=True)
                wc_dom = int(vals_u[int(np.argmax(counts_u))])
            else:
                wc_dom = wc_pt
            eff_wc = wc_pt if wc_pt > 0 else wc_dom
            metrics["worldcover_code"] = eff_wc if eff_wc > 0 else None
            metrics["worldcover_code_3x3"] = wc_dom if wc_dom > 0 else None
            metrics["worldcover_label"] = format_worldcover_class(metrics["worldcover_code"], lang=lang)
            metrics["worldcover_label_3x3"] = format_worldcover_class(metrics["worldcover_code_3x3"], lang=lang)

            wc_overlay_uri = _build_worldcover_overlay_png(wc_arr, y_coords=grid_y)
            if wc_overlay_uri:
                if s2_rgb_bounds is not None:
                    wc_bounds = s2_rgb_bounds
                else:
                    dx_h = 0.5 * abs(float(grid_x[1] - grid_x[0]))
                    dy_h = 0.5 * abs(float(grid_y[1] - grid_y[0]))
                    corners_m = [
                        (float(np.min(grid_x)) - dx_h, float(np.min(grid_y)) - dy_h),
                        (float(np.max(grid_x)) + dx_h, float(np.min(grid_y)) - dy_h),
                        (float(np.max(grid_x)) + dx_h, float(np.max(grid_y)) + dy_h),
                        (float(np.min(grid_x)) - dx_h, float(np.max(grid_y)) + dy_h),
                    ]
                    wgs_pts = [transform_coords(cx, cy, target_epsg, 4326) for cx, cy in corners_m]
                    wc_bounds = [
                        [min(p[1] for p in wgs_pts), min(p[0] for p in wgs_pts)],
                        [max(p[1] for p in wgs_pts), max(p[0] for p in wgs_pts)],
                    ]
    except Exception:
        pass

    # 3. Copernicus DEM 30 m
    _prog(0.60, "Pridobivam Copernicus DEM 30 m (višina in naklon)..." if lang == "sl" else "Fetching Copernicus DEM 30 m (elevation & slope)...")
    try:
        dem_da = load_copernicus_dem(bbox_4326=bbox_4326, target_epsg=target_epsg, resolution=30.0)
        deriv = compute_terrain_derivatives(dem_da)
        dx_d = np.asarray(deriv["elevation"].coords["x"].values, dtype=np.float64)
        dy_d = np.asarray(deriv["elevation"].coords["y"].values, dtype=np.float64)
        h_pt, _ = _sample_point_and_3x3(deriv["elevation"].values, dx_d, dy_d, pt_x, pt_y)
        sl_pt, _ = _sample_point_and_3x3(deriv["slope_deg"].values, dx_d, dy_d, pt_x, pt_y)
        as_pt, _ = _sample_point_and_3x3(deriv["aspect"].values, dx_d, dy_d, pt_x, pt_y)
        metrics["dem_elevation_m"] = round(float(h_pt), 1) if h_pt is not None else None
        metrics["dem_slope_deg"] = round(float(sl_pt), 1) if sl_pt is not None else None
        metrics["dem_aspect_deg"] = round(float(as_pt), 1) if (as_pt is not None and float(as_pt) >= 0.0) else None
    except Exception:
        pass

    return {
        "lat": round(lat_f, 6),
        "lon": round(lon_f, 6),
        "crs": str(target_epsg),
        "d96_e": d96_e_val,
        "d96_n": d96_n_val,
        "bbox_4326": list(bbox_4326),
        "metrics": metrics,
        "s2_rgb_overlay_uri": s2_rgb_uri,
        "s2_rgb_bounds": s2_rgb_bounds,
        "wc_overlay_uri": wc_overlay_uri,
        "wc_bounds": wc_bounds,
    }


def _build_offline_ground_truthing_report(
    *,
    lat: float,
    lon: float,
    d96_e: float | None,
    d96_n: float | None,
    heading_deg: float | None,
    exif: dict[str, Any],
    coord_source: str,
    metrics: dict[str, Any],
    lang: str = "sl",
) -> str:
    """Deterministic fallback Ground-Truthing report when Gemini Vision key is missing or unavailable."""
    ndvi_pt = metrics.get("ndvi_pt")
    ndvi_3 = metrics.get("ndvi_3x3")
    ndwi_pt = metrics.get("ndwi_pt")
    ndbi_pt = metrics.get("ndbi_pt")
    wc_lbl = str(metrics.get("worldcover_label") or "—")
    h_dem = metrics.get("dem_elevation_m")
    sl_dem = metrics.get("dem_slope_deg")
    s2_dt = str(metrics.get("s2_date") or "—")
    cap_dt = str(exif.get("captured_at") or "—")
    cam_m = str(exif.get("camera_model") or "—")
    az_txt = f"{heading_deg:.1f}°" if heading_deg is not None else "—"
    d96_txt = f"E {d96_e:,.1f} m, N {d96_n:,.1f} m" if (d96_e is not None and d96_n is not None) else "—"
    ndvi_txt = f"{ndvi_pt:+.3f}" if ndvi_pt is not None else "—"
    ndvi3_txt = f"{ndvi_3:+.3f}" if ndvi_3 is not None else "—"
    ndwi_txt = f"{ndwi_pt:+.3f}" if ndwi_pt is not None else "—"
    ndbi_txt = f"{ndbi_pt:+.3f}" if ndbi_pt is not None else "—"
    dem_txt = f"{h_dem:.1f} m" if h_dem is not None else "—"
    sl_txt = f"{sl_dem:.1f}°" if sl_dem is not None else "—"

    wc_code = metrics.get("worldcover_code")
    if wc_code == 10 and ndvi_pt is not None:
        match_note_sl = (
            "**Ujemanje** — ESA WorldCover označuje gozd/drevesno pokrovnost (10), kar potrjuje tudi visok Sentinel-2 NDVI."
            if ndvi_pt >= 0.40
            else "**Delno ujemanje** — ESA WorldCover navaja gozd (10), vendar je aktualni NDVI nižji (možna sezonska fenologija brez listja, mešani piksel na robu ali sečnja)."
        )
        match_note_en = (
            "**Match** — ESA WorldCover classifies Tree cover (10), supported by strong Sentinel-2 NDVI."
            if ndvi_pt >= 0.40
            else "**Partial match** — ESA WorldCover shows Tree cover (10), while current NDVI is lower (possible dormant/leaf-off season, forest-edge mixed pixel, or clearing)."
        )
    elif wc_code in (30, 40) and ndvi_pt is not None:
        match_note_sl = f"**Ujemanje / Sezonski odraz** — ESA WorldCover razvršča piko kot `{wc_lbl}`; izmerjeni NDVI ({ndvi_txt}) odraža aktualno vegetacijsko stanje."
        match_note_en = f"**Match / Seasonal signal** — ESA WorldCover classifies the point as `{wc_lbl}`, and measured NDVI ({ndvi_txt}) reflects current crop/grass vigor."
    elif wc_code == 50:
        match_note_sl = f"**Pozidana / antropogena površina** — ESA WorldCover označuje pozidano območje (50), s spektralnim odzivom NDVI={ndvi_txt}, NDBI={ndbi_txt}."
        match_note_en = f"**Built-up surface** — ESA WorldCover classifies Built-up (50), with Sentinel-2 NDVI={ndvi_txt}, NDBI={ndbi_txt}."
    elif wc_code == 80:
        match_note_sl = f"**Vodna površina** — ESA WorldCover označuje vodo (80), Sentinel-2 NDWI={ndwi_txt}."
        match_note_en = f"**Water surface** — ESA WorldCover classifies Water (80), Sentinel-2 NDWI={ndwi_txt}."
    else:
        match_note_sl = f"Satelitski sloji za točko poročajo: ESA WorldCover `{wc_lbl}`, Sentinel-2 NDVI `{ndvi_txt}` (3×3 povp. `{ndvi3_txt}`)."
        match_note_en = f"Satellite layers at this point report: ESA WorldCover `{wc_lbl}`, Sentinel-2 NDVI `{ndvi_txt}` (3×3 mean `{ndvi3_txt}`)."

    exif_alt = exif.get("altitude_m")
    alt_note_sl = ""
    alt_note_en = ""
    if exif_alt is not None and h_dem is not None:
        dh = float(exif_alt) - float(h_dem)
        alt_note_sl = (
            f"\n\n*Geodetska opomba (višina): EXIF GPS višina ({float(exif_alt):.1f} m) in Copernicus DEM 30 m ({float(h_dem):.1f} m) "
            f"se razlikujeta za {dh:+.1f} m — odstopanje je običajno posledica razlike med elipsoidno (WGS84) in ortometrično/geoidno višino (EGM2008) ter glajenja naklona v 30 m rastru.*"
        )
        alt_note_en = (
            f"\n\n*Geodetic altitude note: EXIF GPS altitude ({float(exif_alt):.1f} m) and Copernicus DEM 30 m ({float(h_dem):.1f} m) "
            f"differ by {dh:+.1f} m — typically reflecting WGS84 ellipsoid vs. EGM2008 geoid offset plus 30 m DEM slope smoothing.*"
        )
    exif_alt_txt = f"{float(exif_alt):.1f} m" if exif_alt is not None else "—"

    _aspect_raw = metrics.get("dem_aspect_deg")
    _flat_lbl = "ravnina" if lang == "sl" else "flat"
    _aspect_txt = (
        f"({_flat_lbl})"
        if (_aspect_raw is None or (sl_dem is not None and float(sl_dem) < 1.0))
        else f"({float(_aspect_raw):.0f}°)"
    )

    if lang == "en":
        return (
            "### 1. Photo and Satellite Metadata\n"
            "| Parameter | Field Photo (EXIF) | Satellite Context (Point ±500 m) |\n"
            "| :--- | :--- | :--- |\n"
            f"| Coordinates (WGS84 / D96TM) | {lat:.5f}°, {lon:.5f}° ({coord_source}) · {d96_txt} | Same point (±500 m context) |\n"
            f"| Timestamp / Scene date | {cap_dt} | Sentinel-2 L2A: {s2_dt} |\n"
            f"| Camera / Azimuth | {cam_m} · Az {az_txt} | ESA WorldCover 10 m: {wc_lbl} |\n"
            f"| Altitude / DEM & Indices | {exif_alt_txt} | NDVI: {ndvi_txt} (3×3: {ndvi3_txt}) · NDWI: {ndwi_txt} · NDBI: {ndbi_txt} · H={dem_txt}, Slope={sl_txt} {_aspect_txt} |{alt_note_en}\n\n"
            "### 2. Land-Cover and Field Condition Validation (In-Situ vs. Satellite)\n"
            f"**Verdict:** {match_note_en}\n\n"
            f"Compare what is visible along camera azimuth ({az_txt}) on the photo against the 10 m WorldCover pixel and 3×3 neighborhood mean, accounting for mixed 10 m pixels and seasonal vegetation changes.\n\n"
            "### 3. Local Obstructions & Remote Sensing / GNSS Usability\n"
            f"- **Obstructions and sky visibility:** Copernicus DEM terrain elevation is {dem_txt} with a local slope of {sl_txt} {_aspect_txt}; check the field photo for nearby tree canopies, rooftops, or walls blocking the sky.\n"
            "- **Multipath risk and GNSS recommendation:** Keep the GNSS antenna clear of reflective facades and dense canopy; use RTK in open sky or Static / offset positioning near buildings.\n"
            f"- **Satellite validation usability:** Reference coordinates come from `{coord_source}` (camera azimuth {az_txt}) paired with the latest clear Sentinel-2 L2A scene ({s2_dt})."
        )

    return (
        "### 1. Metapodatki fotografije in satelita\n"
        "| Parameter | Terenska fotografija (EXIF) | Satelitski podatki (točka ±500 m) |\n"
        "| :--- | :--- | :--- |\n"
        f"| Koordinate (WGS84 / D96TM) | {lat:.5f}°, {lon:.5f}° ({coord_source}) · {d96_txt} | Ista referenčna točka (±500 m) |\n"
        f"| Čas zajema / Posnetek | {cap_dt} | Sentinel-2 L2A: {s2_dt} |\n"
        f"| Kamera / Smer pogleda | {cam_m} · Az {az_txt} | ESA WorldCover 10 m: {wc_lbl} |\n"
        f"| Višina / Copernicus DEM in indeksi | {exif_alt_txt} | NDVI: {ndvi_txt} (3×3: {ndvi3_txt}) · NDWI: {ndwi_txt} · NDBI: {ndbi_txt} · H={dem_txt}, naklon={sl_txt} {_aspect_txt} |{alt_note_sl}\n\n"
        "### 2. Validacija rabe tal in stanja na terenu (In-Situ vs. Satelit)\n"
        f"**Verdict:** {match_note_sl}\n\n"
        f"Pri primerjavi s fotografijo upoštevajte 10 m ločljivost piksla (mešani piksli na mejah objektov/krošenj), sezonsko fenologijo ter smer pogleda kamere ({az_txt}).\n\n"
        "### 3. Ocena lokalnih ovir in uporabnosti za daljinsko zaznavanje / GNSS\n"
        f"- **Ovire in vidnost neba:** Nadmorska višina po Copernicus DEM znaša {dem_txt}, lokalni naklon pa {sl_txt} {_aspect_txt}; na fotografiji preverite bližnje krošnje, strehe in zidove.\n"
        "- **Tveganje večpotnosti (multipath) in priporočilo za GNSS:** Izogibajte se odbojnim fasadam in gostim krošnjam; na odprtem uporabite RTK, ob ovirah pa statično izmero ali premik na odprto točko.\n"
        f"- **Uporabnost za validacijo satelita:** Referenčne koordinate izvirajo iz `{coord_source}` (azimut kamere {az_txt}) v primerjavi z zadnjim jasnim posnetkom Sentinel-2 L2A ({s2_dt})."
    )


def _sanitize_ground_truthing_markdown(text: str, *, lang: str = "sl") -> str:
    """Clean raw HTML <br> tags and stray None aspect values from Ground-Truthing Markdown."""
    if not text:
        return ""
    out = str(text).strip()
    # Replace raw <br> tags with clean Markdown separator
    out = re.sub(r"\s*<br\s*/?>\s*", " · ", out, flags=re.IGNORECASE)
    flat_lbl = "ravnina" if lang == "sl" else "flat"
    out = re.sub(
        r"\(\s*(?:ekspozicija|aspect)\s*:\s*None(?:\s*(?:°|deg))?\s*\)",
        f"({flat_lbl})",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"(?:ekspozicija|aspect)\s*[:=]\s*None(?:\s*(?:°|deg))?",
        f"({flat_lbl})",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(r"\bNone\s*(?:°|deg)\b", flat_lbl, out, flags=re.IGNORECASE)
    return out


def _is_response_truncated(
    response: Any,
    text: str,
    require_section_3: bool = False,
) -> bool:
    """Return True if a Gemini response hit MAX_TOKENS, ended mid-sentence, or omitted Section 3."""
    finish_reason = ""
    if isinstance(response, dict):
        finish_reason = str(response.get("finish_reason") or response.get("finishReason") or "")
        if not finish_reason:
            cands = response.get("candidates")
            if isinstance(cands, list) and cands and isinstance(cands[0], dict):
                finish_reason = str(cands[0].get("finishReason") or cands[0].get("finish_reason") or "")
    elif response is not None:
        cands = getattr(response, "candidates", None)
        if isinstance(cands, (list, tuple)) and cands:
            finish_reason = str(getattr(cands[0], "finish_reason", "") or getattr(cands[0], "finishReason", "") or "")
        else:
            finish_reason = str(getattr(response, "finish_reason", "") or "")
    if "MAX_TOKENS" in finish_reason.upper():
        return True

    clean = str(text or "").strip()
    if not clean or len(clean) < 250:
        return True
    if clean.endswith(("**", "*", "_", ":", ",", "(", "[", "-", "/", "·")):
        return True
    if clean.count("**") % 2 != 0:
        return True
    if clean[-1] not in {".", "!", "?", ")", "*", "`", '"', "'", "»", "”"}:
        return True
    if require_section_3 and "3." not in clean:
        return True
    return False


def _is_ground_truthing_report_complete(text: str) -> bool:
    """Verify Ground-Truthing reply is not truncated mid-word and includes Section 3."""
    return not _is_response_truncated(None, text, require_section_3=True)


def run_photo_ground_truthing(
    image_bytes: bytes | None,
    *,
    exif: dict[str, Any] | None = None,
    fallback_lat: float = 46.0569,
    fallback_lon: float = 14.5058,
    fallback_place: str = "",
    user_prompt: str = "",
    compass_override: str = "unknown",
    api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
    lang: str = "sl",
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Run In-Situ Satellite Ground-Truthing for a field photo (EXIF + Sentinel-2 + WorldCover + DEM + single Gemini call)."""
    def _prog(frac: float, msg: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(frac, msg)
            except Exception:
                pass

    _prog(0.08, "Berem EXIF GPS in kompas metapodatke fotografije..." if lang == "sl" else "Extracting photo EXIF GPS & compass metadata...")
    exif_data = dict(exif) if isinstance(exif, dict) else extract_photo_exif(image_bytes)

    # Coordinate priority: explicit coords in prompt > EXIF GPS > active map fallback
    prompt_coords = extract_explicit_prompt_coords(user_prompt)
    no_exif_note = ""
    if prompt_coords is not None:
        eff_lat, eff_lon = prompt_coords
        coord_source = "prompt"
    elif exif_data.get("has_gps") and exif_data.get("lat") is not None and exif_data.get("lon") is not None:
        eff_lat = float(exif_data["lat"])
        eff_lon = float(exif_data["lon"])
        coord_source = "exif"
    else:
        eff_lat = float(fallback_lat)
        eff_lon = float(fallback_lon)
        coord_source = "fallback"
        no_exif_note = (
            "Fotografija ne vsebuje EXIF GPS lokacije — uporabljene so aktivne koordinate z zemljevida; za samodejno geolokacijo naložite izvirno fotografijo iz galerije telefona."
            if lang == "sl"
            else "Photo does not contain EXIF GPS coordinates — using active map coordinates; upload the original photo from your phone gallery for automatic geolocation."
        )

    compass_deg_map = {"N": 0.0, "E": 90.0, "S": 180.0, "W": 270.0}
    raw_exif_heading = exif_data.get("heading_deg")
    heading_deg: float | None = float(raw_exif_heading) if raw_exif_heading is not None else None
    cov_s = str(compass_override or "unknown").strip()
    if heading_deg is not None:
        exif_card = _deg_to_cardinal_code(heading_deg)
        if cov_s in compass_deg_map and cov_s != exif_card:
            heading_deg = float(compass_deg_map[cov_s])
        elif cov_s == "360":
            heading_deg = None
    elif cov_s in compass_deg_map:
        heading_deg = float(compass_deg_map[cov_s])

    sat_ctx = fetch_ground_truth_satellite_context(
        eff_lat,
        eff_lon,
        lang=lang,
        progress_cb=progress_cb,
    )
    metrics = sat_ctx["metrics"]
    target_crs = str(sat_ctx["crs"])
    d96_e = sat_ctx.get("d96_e")
    d96_n = sat_ctx.get("d96_n")

    place_lbl = (
        fallback_place.strip()
        if (coord_source == "fallback" and fallback_place and fallback_place.strip())
        else (
            f"EXIF ({eff_lat:.5f}°, {eff_lon:.5f}°)"
            if coord_source == "exif"
            else f"{eff_lat:.5f}°, {eff_lon:.5f}°"
        )
    )

    _prog(0.78, "Pripravljam kombinirano vizualno in satelitsko validacijo..." if lang == "sl" else "Running combined visual & satellite Ground-Truthing validation...")

    resolved_key, _ = get_active_gemini_api_key(api_key)
    jpeg_b64: str | None = None
    if image_bytes and isinstance(image_bytes, (bytes, bytearray, memoryview)):
        try:
            import base64

            jpeg_bytes = convert_heif_to_jpeg_bytes(
                image_bytes,
                force_jpeg=True,
                max_dim=1024,
                quality=82,
            )
            if jpeg_bytes:
                jpeg_b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        except Exception:
            jpeg_b64 = None

    used_model = "offline_ground_truth"
    api_tier = "local"
    fb_sl = ""
    fb_en = ""
    report_text = ""

    if resolved_key and jpeg_b64:
        lang_lbl = "Slovenian" if lang == "sl" else "English"
        h_heading = (
            f"{heading_deg:.1f}° (from EXIF)"
            if exif_data.get("heading_deg") is not None and heading_deg is not None
            else (f"{heading_deg:.0f}° (manual selector)" if heading_deg is not None else "unknown")
        )
        d96_str = f"E={d96_e:.1f} m, N={d96_n:.1f} m" if (d96_e is not None and d96_n is not None) else "outside Slovenia / unavailable"
        s2_str = (
            f"date={metrics.get('s2_date') or 'N/A'}, cloud={metrics.get('s2_cloud_pct') if metrics.get('s2_cloud_pct') is not None else 'N/A'}%, "
            f"NDVI(pt={metrics.get('ndvi_pt')}, 3x3={metrics.get('ndvi_3x3')}), "
            f"NDWI(pt={metrics.get('ndwi_pt')}, 3x3={metrics.get('ndwi_3x3')}), "
            f"NDBI(pt={metrics.get('ndbi_pt')}, 3x3={metrics.get('ndbi_3x3')})"
        )
        _slope_v = metrics.get("dem_slope_deg")
        _aspect_v = metrics.get("dem_aspect_deg")
        _flat_lbl = "ravnina" if lang == "sl" else "flat"
        _aspect_clean = (
            _flat_lbl
            if (_aspect_v is None or (_slope_v is not None and float(_slope_v) < 1.0))
            else f"{float(_aspect_v):.0f}°"
        )
        dem_str = (
            f"elevation={metrics.get('dem_elevation_m')} m, "
            f"slope={f'{float(_slope_v):.1f}°' if _slope_v is not None else 'N/A'}, "
            f"aspect={_aspect_clean}"
        )
        h_h1 = "Metapodatki fotografije in satelita" if lang == "sl" else "Photo and Satellite Metadata"
        h_h2 = "Validacija rabe tal in stanja na terenu (In-Situ vs. Satelit)" if lang == "sl" else "Land-Cover and Field Condition Validation (In-Situ vs. Satellite)"
        h_h3 = "Ocena lokalnih ovir in uporabnosti za daljinsko zaznavanje / GNSS" if lang == "sl" else "Local Obstructions & Remote Sensing / GNSS Usability"

        if lang == "sl":
            sec2_instr = (
                "Začni z jasno krepko vrstico **Verdict: Ujemanje** ali **Verdict: Delno ujemanje** ali **Verdict: Odstopanje**, "
                "nato napiši 1 jedrnat analitični odstavek, ki neposredno primerja videno na fotografiji v smeri pogleda kamere z razredom "
                "ESA WorldCover 10 m in spektralnimi indeksi Sentinel-2 (NDVI, NDWI, NDBI), pri čemer izrecno pojasni vpliv mešanih 10 m pikslov ter sezonskih/fenoloških razlik."
            )
            sec3_instr = (
                "VEDNO vključi natanko te 3 konkretne alineje:\n"
                "- **Ovire in vidnost neba:** jedrnata ocena zgradb, dreves in odprtosti neba na fotografiji.\n"
                "- **Tveganje večpotnosti (multipath) in priporočilo za GNSS:** konkretno praktično priporočilo (RTK vs. statična izmera / premik na odprto točko).\n"
                "- **Uporabnost za validacijo satelita:** ocena natančnosti geolokacije, poravnave azimuta kamere in časovnega ujemanja s posnetkom Sentinel-2."
            )
        else:
            sec2_instr = (
                "Start with a clear bold line **Verdict: Match** or **Verdict: Partial match** or **Verdict: Discrepancy**, "
                "followed by 1 concise analytical paragraph comparing what is visible in the photo along camera azimuth against ESA WorldCover 10 m "
                "and Sentinel-2 indices (NDVI, NDWI, NDBI), explicitly noting 10 m mixed-pixel effects and seasonal/phenological differences."
            )
            sec3_instr = (
                "ALWAYS include all 3 concrete bullet points:\n"
                "- **Obstructions and sky visibility:** concise assessment of buildings, trees, and sky openness visible in the photo.\n"
                "- **Multipath risk and GNSS recommendation:** concrete practical recommendation (RTK vs. Static survey / offset to open sky).\n"
                "- **Satellite validation usability:** note on geolocation accuracy, camera azimuth alignment, and temporal match with the Sentinel-2 acquisition."
            )

        gt_prompt = (
            "You are a senior Remote Sensing & Geodesy engineer performing In-Situ Ground-Truthing by comparing an attached field photograph against exact multi-source satellite measurements.\n"
            f"Respond in {lang_lbl}.\n\n"
            "EXACT TELEMETRY:\n"
            f"- Coordinate source: {coord_source}\n"
            f"- Photo coordinates: WGS84 lat={eff_lat:.5f}°, lon={eff_lon:.5f}° | D96/TM {d96_str} | Alt={exif_data.get('altitude_m')} m\n"
            f"- EXIF timestamp: {exif_data.get('captured_at') or 'missing'} | Camera: {exif_data.get('camera_model') or 'unknown'} | Camera Azimuth: {h_heading}\n"
            f"- Sentinel-2 L2A (10 m): {s2_str}\n"
            f"- ESA WorldCover 10 m: pixel={metrics.get('worldcover_label')} · 3x3 dominant={metrics.get('worldcover_label_3x3')}\n"
            f"- Copernicus DEM 30 m: {dem_str}\n"
            f"- User note: {str(user_prompt or '')[:350]}\n\n"
            "FORMATTING RULES:\n"
            "- NEVER use raw HTML tags such as <br> inside Markdown tables — separate values inside a table cell using ' · '.\n"
            f"- NEVER print 'None' anywhere in the report (for flat terrain or missing aspect write '({_flat_lbl})').\n"
            "- Output the COMPLETE report through the end of Section 3 without truncating.\n\n"
            "STRICT OUTPUT STRUCTURE (use these exact 3 numbered Markdown section headings):\n"
            f"### 1. {h_h1}\n"
            "Compact Markdown comparison table of EXIF (WGS84, D96/TM, timestamp, azimuth Az, altitude) vs. Satellite (Sentinel-2 date, NDVI/NDWI/NDBI, ESA WorldCover class, Copernicus DEM elevation/slope). Whenever BOTH EXIF GPS altitude and Copernicus DEM 30 m elevation are present, add a concise 1–2 sentence geodetic note directly under the table comparing the two heights (explaining typical WGS84 ellipsoid vs. EGM2008/geoid undulation offset and 30 m DEM slope smoothing).\n\n"
            f"### 2. {h_h2}\n"
            f"{sec2_instr}\n\n"
            f"### 3. {h_h3}\n"
            f"{sec3_instr}\n"
            "Do NOT invent coordinates or numbers that contradict the telemetry above."
        )
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": gt_prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": jpeg_b64}},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 8192,
                "thinkingConfig": {"thinkingBudget": 1024},
            },
        }
        try:
            res_call = _call_gemini_with_failover(
                payload,
                free_api_key=resolved_key,
                model=model,
                timeout=45,
            )
            report_text = _sanitize_ground_truthing_markdown(str(res_call["text"]).strip(), lang=lang)
            used_model = str(res_call["used_model"])
            api_tier = str(res_call.get("api_tier") or "free")
            fb_sl = str(res_call.get("failover_note_sl") or "")
            fb_en = str(res_call.get("failover_note_en") or "")

            # Strict truncation guard: if MAX_TOKENS, mid-sentence cutoff, or missing Section 3,
            # immediately retry ONCE on gemini-3.8-flash (zero thinking overhead, 8192 output tokens)!
            if _is_response_truncated(res_call, report_text, require_section_3=True):
                logger.warning(
                    "Ground-Truthing reply truncated on model=%s (len=%d, finish_reason=%s); retrying on gemini-3.8-flash.",
                    used_model,
                    len(report_text),
                    res_call.get("finish_reason"),
                )
                retry_prompt = (
                    gt_prompt
                    + "\n\nCRITICAL: Write the ENTIRE complete report (Sections 1, 2, and all 3 bullet points of Section 3) "
                    "cleanly from start to finish without truncating."
                )
                retry_payload = {
                    "contents": [
                        {
                            "role": "user",
                            "parts": [
                                {"text": retry_prompt},
                                {"inline_data": {"mime_type": "image/jpeg", "data": jpeg_b64}},
                            ],
                        }
                    ],
                    "generationConfig": {
                        "temperature": 0.2,
                        "maxOutputTokens": 8192,
                    },
                }
                try:
                    res_retry = _call_gemini_with_failover(
                        retry_payload,
                        free_api_key=resolved_key,
                        model="gemini-3.8-flash",
                        timeout=45,
                    )
                    retry_txt = _sanitize_ground_truthing_markdown(str(res_retry["text"]).strip(), lang=lang)
                    if not _is_response_truncated(res_retry, retry_txt, require_section_3=True) or len(retry_txt) > len(report_text):
                        report_text = retry_txt
                        used_model = str(res_retry["used_model"])
                        api_tier = str(res_retry.get("api_tier") or api_tier)
                        fb_sl = str(res_retry.get("failover_note_sl") or f"Preklop na `{used_model}` za celotno poročilo")
                        fb_en = str(res_retry.get("failover_note_en") or f"Switched to `{used_model}` for complete report")
                except Exception:
                    pass

            if _is_response_truncated(None, report_text, require_section_3=True):
                report_text = ""
        except Exception as exc_gt:
            err_tag = f"Gemini Ground-Truthing fallback ({type(exc_gt).__name__})"
            fb_sl = f"{err_tag} — prikazano deterministično poročilo."
            fb_en = f"{err_tag} — showing deterministic report."
            report_text = ""

    if not report_text:
        report_text = _sanitize_ground_truthing_markdown(
            _build_offline_ground_truthing_report(
                lat=eff_lat,
                lon=eff_lon,
                d96_e=d96_e,
                d96_n=d96_n,
                heading_deg=heading_deg,
                exif=exif_data,
                coord_source=coord_source,
                metrics=metrics,
                lang=lang,
            ),
            lang=lang,
        )

    plan_gt = {
        "task_type": "ground_truthing",
        "action": "ground_truthing",
        "place_name": place_lbl,
        "location": place_lbl,
        "lat": round(eff_lat, 6),
        "lon": round(eff_lon, 6),
        "radius_m": 500,
        "heading_deg": heading_deg,
        "coord_source": coord_source,
        "sensor": SENSOR_S2,
        "sensors": [SENSOR_S2, "esa-worldcover", "cop-dem-glo-30"],
        "resolution_m": 10,
        "start_date": "",
        "end_date": "",
        "event_date": str(metrics.get("s2_date") or exif_data.get("captured_at") or date.today().isoformat())[:10],
        "engine": "stac",
        "parser_engine": "gemini" if api_tier != "local" else "local",
        "gemini_model": used_model,
        "fallback_note_sl": fb_sl,
        "fallback_note_en": fb_en,
        "user_query": str(user_prompt or ""),
    }

    _prog(1.0, "Validacija fotografije s satelitom zaključena." if lang == "sl" else "Satellite ground-truthing completed.")
    return {
        "kind": "ground_truthing",
        "plan": plan_gt,
        "lat": sat_ctx["lat"],
        "lon": sat_ctx["lon"],
        "resolved_place": place_lbl,
        "crs": target_crs,
        "bbox_4326": sat_ctx["bbox_4326"],
        "exif": exif_data,
        "coord_source": coord_source,
        "no_exif_note": no_exif_note,
        "heading_deg": heading_deg,
        "satellite_metrics": metrics,
        "s2_rgb_overlay_uri": sat_ctx.get("s2_rgb_overlay_uri"),
        "s2_rgb_bounds": sat_ctx.get("s2_rgb_bounds"),
        "wc_overlay_uri": sat_ctx.get("wc_overlay_uri"),
        "wc_bounds": sat_ctx.get("wc_bounds"),
        "report_text": report_text,
        "used_model": used_model,
        "api_tier": api_tier,
        "fallback_note_sl": fb_sl,
        "fallback_note_en": fb_en,
        "analysis_context": {
            "kind": "ground_truthing",
            "lat": sat_ctx["lat"],
            "lon": sat_ctx["lon"],
            "crs": target_crs,
            "coord_source": coord_source,
            "heading_deg": heading_deg,
            "satellite_metrics": metrics,
        },
    }


def _build_continental_gee_override_route(
    message: str,
    *,
    lang: str = "sl",
    used_model: str | None = None,
    fb_sl: str = "",
    fb_en: str = "",
) -> dict[str, Any]:
    """Deterministic continental route override so Amazon/Greenland/Antarctica NEVER get refused with clarify."""
    raw_local = parse_eo_request_local(message)
    raw_local["task_type"] = "time_series_and_comparison"
    raw_local["include_comparison"] = True
    plan = validate_and_normalize_plan(raw_local, engine="local", query=message)
    plan["engine"] = "gee" if is_gee_ready() else "stac"
    plan["user_query"] = message
    plan["gemini_model"] = used_model
    plan["fallback_note_sl"] = fb_sl
    plan["fallback_note_en"] = fb_en
    return {
        "action": "run_analysis",
        "intent": "run_analysis",
        "plan": plan,
        "fusion_mode": plan.get("fusion_mode", FUSION_SINGLE),
        "sensors": list(plan.get("sensors") or [plan.get("sensor", SENSOR_MODIS_SR)]),
        "fusion_rationale": plan.get("fusion_rationale_en" if lang == "en" else "fusion_rationale_sl", ""),
        "layout_overrides": None,
        "target_layer": "latest_ai",
        "reset_layout": False,
        "clarification_question": None,
        "engine": "gee" if is_gee_ready() else "local",
        "gemini_model": used_model,
        "fallback_note_sl": fb_sl,
        "fallback_note_en": fb_en,
    }


def route_user_message(
    message: str,
    chat_history: Sequence[dict[str, Any]] | None = None,
    last_context: dict[str, Any] | None = None,
    *,
    last_map_layout: dict[str, Any] | None = None,
    api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
    lang: str = "sl",
    has_photo: bool = False,
) -> dict[str, Any]:
    """Route a user chat message into ``'gnss_ephemeris_download'``, ``'gnss_planning'``, ``'run_analysis'``, ``'generate_map'``, ``'ask_clarification'``, or ``'chat_qa'``."""
    if _is_gnss_ephemeris_query(message):
        return _route_user_message_local(
            message,
            chat_history=chat_history,
            last_context=last_context,
            lang=lang,
            has_photo=has_photo,
        )
    gee_active = is_gee_ready()
    cont_msg_hit = _detect_continental_polar_region(message)
    is_gnss_direct = _is_gnss_planning_query(message, has_photo=has_photo)
    resolved_key, _ = get_active_gemini_api_key(api_key)
    if resolved_key:
        history_lines: list[str] = []
        for turn in list(chat_history or [])[-6:]:
            role_lbl = "User" if turn.get("role") == "user" else "Assistant"
            txt = str(turn.get("content", "")).strip()
            if txt:
                history_lines.append(f"{role_lbl}: {txt[:500]}")
        ctx_snippet = (
            json.dumps(
                {k: v for k, v in (last_context or {}).items() if k != "technical_summary"},
                ensure_ascii=False,
            )
            if last_context
            else "null"
        )
        map_snippet = json.dumps(last_map_layout, ensure_ascii=False) if isinstance(last_map_layout, dict) else "null"
        lang_hint = "Slovenian" if lang == "sl" else "English"
        user_blob = (
            f"Today is {date.today().isoformat()}. Preferred language: {lang_hint}.\n"
            f"GEE_ACTIVE={str(gee_active).lower()} (Google Earth Engine server-side backend for continental regions).\n"
            f"FIELD_PHOTO_ATTACHED={str(bool(has_photo)).lower()}.\n"
            f"Last executed analysis context: {ctx_snippet}\n"
            f"Current active MapLayoutConfig: {map_snippet}\n"
            f"Recent chat history:\n" + ("\n".join(history_lines) if history_lines else "(empty)") + "\n\n"
            f"Latest user message: {message}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": _GEMINI_ROUTER_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_blob}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.1,
                "maxOutputTokens": 8192,
                "thinkingConfig": {"thinkingBudget": 1024},
            },
        }
        try:
            raw_text, used_model, fb_sl, fb_en = _call_gemini_rest_with_fallback(
                payload, api_key=resolved_key, model=model, timeout=22
            )
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.DOTALL).strip()
            parsed = json.loads(cleaned)
            action = str(parsed.get("action") or parsed.get("intent") or "chat_qa").strip().lower()
            if action == "generate_map":
                raw_ov = parsed.get("layout_overrides") if isinstance(parsed.get("layout_overrides"), dict) else {}
                clean_ov = sanitize_layout_overrides(raw_ov)
                t_layer = str(parsed.get("target_layer") or "latest_ai").strip().lower()
                if t_layer not in _VALID_TARGET_LAYERS:
                    t_layer = "latest_ai"
                return {
                    "action": "generate_map",
                    "intent": "generate_map",
                    "plan": None,
                    "layout_overrides": clean_ov,
                    "target_layer": t_layer,
                    "reset_layout": bool(parsed.get("reset_layout", False)),
                    "clarification_question": None,
                    "engine": "gemini",
                    "gemini_model": used_model,
                    "fallback_note_sl": fb_sl,
                    "fallback_note_en": fb_en,
                }
            if action == "gnss_ephemeris_download":
                ep_route = _route_user_message_local(
                    message,
                    chat_history=chat_history,
                    last_context=last_context,
                    lang=lang,
                    has_photo=has_photo,
                )
                ep_route["gemini_model"] = used_model
                ep_route["fallback_note_sl"] = fb_sl
                ep_route["fallback_note_en"] = fb_en
                return ep_route
            if action in ("gnss_planning", "gnss_plan") or (
                action in ("run_analysis", "time_series_and_comparison")
                and isinstance(parsed.get("plan"), dict)
                and (str(parsed["plan"].get("task_type") or "").strip().lower() in ("gnss_plan", "gnss_planning") or is_gnss_direct)
            ):
                raw_pl = dict(parsed.get("plan") or {})
                raw_pl["task_type"] = "gnss_plan"
                plan = validate_and_normalize_plan(raw_pl, engine="gemini", query=message)
                gnss_p = extract_gnss_plan_params(message)
                plan["task_type"] = "gnss_plan"
                plan["survey_date"] = str(raw_pl.get("survey_date") or raw_pl.get("event_date") or gnss_p["survey_date"])
                plan["event_date"] = plan["survey_date"]
                plan["start_hour"] = int(_sint(raw_pl.get("start_hour"), gnss_p["start_hour"]))
                plan["end_hour"] = int(_sint(raw_pl.get("end_hour"), gnss_p["end_hour"]))
                plan["cutoff_deg"] = float(_sfloat(raw_pl.get("cutoff_deg"), gnss_p["cutoff_deg"]))
                plan["constellations"] = list(raw_pl.get("constellations") or gnss_p["constellations"])
                plan["method_hint"] = str(raw_pl.get("method_hint") or gnss_p["method_hint"])
                plan["user_query"] = message
                ex_coords_g = _extract_explicit_coords_from_text(message)
                if ex_coords_g is not None:
                    plan["lat"] = ex_coords_g[0]
                    plan["lon"] = ex_coords_g[1]
                    plan["coords_locked"] = True
                    if not plan.get("place_name") or str(plan.get("place_name")).strip().lower() in ("ljubljana", "wgs84", "gnss"):
                        plan["place_name"] = f"WGS84 ({ex_coords_g[0]:.6f}°, {ex_coords_g[1]:.6f}°)"
                plan["gemini_model"] = used_model
                plan["fallback_note_sl"] = fb_sl
                plan["fallback_note_en"] = fb_en
                return {
                    "action": "gnss_planning",
                    "intent": "gnss_planning",
                    "plan": plan,
                    "fusion_mode": FUSION_SINGLE,
                    "sensors": list(plan["constellations"]),
                    "fusion_rationale": "",
                    "layout_overrides": None,
                    "target_layer": "latest_ai",
                    "reset_layout": False,
                    "clarification_question": None,
                    "engine": "gemini",
                    "gemini_model": used_model,
                    "fallback_note_sl": fb_sl,
                    "fallback_note_en": fb_en,
                }
            if action in ("run_analysis", "time_series_and_comparison") and isinstance(parsed.get("plan"), dict):
                raw_pl = dict(parsed["plan"])
                norm_m = _normalize_ascii(message)
                if action == "time_series_and_comparison" or (
                    str(raw_pl.get("task_type") or "").strip().lower() == "time_series"
                    and any(c in norm_m for c in _EXPANSION_COMPARISON_CUES)
                ):
                    raw_pl["task_type"] = "time_series_and_comparison"
                    raw_pl["include_comparison"] = True
                plan = validate_and_normalize_plan(raw_pl, engine="gemini", query=message)
                if gee_active and (cont_msg_hit is not None or _sfloat(plan.get("radius_m"), 0.0) >= 40_000.0):
                    plan["engine"] = "gee"
                else:
                    plan["engine"] = str(raw_pl.get("engine") or "stac")
                plan["user_query"] = message
                plan["gemini_model"] = used_model
                plan["fallback_note_sl"] = fb_sl
                plan["fallback_note_en"] = fb_en
                return {
                    "action": "run_analysis",
                    "intent": "run_analysis",
                    "plan": plan,
                    "fusion_mode": plan.get("fusion_mode", FUSION_SINGLE),
                    "sensors": list(plan.get("sensors") or [plan.get("sensor", SENSOR_S2)]),
                    "fusion_rationale": plan.get("fusion_rationale_en" if lang == "en" else "fusion_rationale_sl", ""),
                    "layout_overrides": None,
                    "target_layer": "latest_ai",
                    "reset_layout": False,
                    "clarification_question": None,
                    "engine": "gee" if plan.get("engine") == "gee" else "gemini",
                    "gemini_model": used_model,
                    "fallback_note_sl": fb_sl,
                    "fallback_note_en": fb_en,
                }
            if action == "ask_clarification":
                if cont_msg_hit is not None:
                    return _build_continental_gee_override_route(
                        message, lang=lang, used_model=used_model, fb_sl=fb_sl, fb_en=fb_en
                    )
                if is_gnss_direct:
                    return _route_user_message_local(
                        message,
                        chat_history=chat_history,
                        last_context=last_context,
                        lang=lang,
                        has_photo=has_photo,
                    )
                clar_q = str(parsed.get("clarification_question") or "").strip()
                if clar_q:
                    return {
                        "action": "ask_clarification",
                        "intent": "ask_clarification",
                        "plan": None,
                        "layout_overrides": None,
                        "target_layer": "latest_ai",
                        "reset_layout": False,
                        "clarification_question": clar_q,
                        "engine": "gemini",
                        "gemini_model": used_model,
                        "fallback_note_sl": fb_sl,
                        "fallback_note_en": fb_en,
                    }
            return {
                "action": "chat_qa",
                "intent": "chat_qa",
                "plan": None,
                "layout_overrides": None,
                "target_layer": "latest_ai",
                "reset_layout": False,
                "clarification_question": None,
                "engine": "gemini",
                "gemini_model": used_model,
                "fallback_note_sl": fb_sl,
                "fallback_note_en": fb_en,
            }
        except Exception:
            pass

    if cont_msg_hit is not None:
        return _build_continental_gee_override_route(message, lang=lang)

    return _route_user_message_local(
        message,
        chat_history=chat_history,
        last_context=last_context,
        lang=lang,
        has_photo=has_photo,
    )


def _generate_local_conversational_reply(
    user_message: str,
    analysis_context: dict[str, Any] | None,
    lang: str = "sl",
    is_post_analysis: bool = False,
) -> str:
    """Generate a comprehensive, domain-aware Slovenian/English geodetic report without an external API."""
    if is_post_analysis and isinstance(analysis_context, dict):
        kind = str(analysis_context.get("kind", ""))
        place = str(analysis_context.get("resolved_place") or analysis_context.get("place_name") or "")
        crs = str(analysis_context.get("crs", CRS_D96TM))
        sensor = str(analysis_context.get("sensor", ""))
        res_m = analysis_context.get("resolution_m", 10)
        idx = str(analysis_context.get("index_name", ""))

        if kind == "disaster":
            d_type = str(analysis_context.get("disaster_type", ""))
            d_pre = str(analysis_context.get("date_pre", ""))
            d_ev = str(analysis_context.get("date_event", ""))
            ha = float(analysis_context.get("affected_area_ha", 0.0))
            km2 = float(analysis_context.get("affected_area_km2", 0.0))
            pct = float(analysis_context.get("affected_pct", 0.0))
            if lang == "sl":
                if d_type == DISASTER_FLOOD:
                    bg = (
                        "Za zaznavo poplav je bil uporabljen radarski senzor **Sentinel-1 SAR RTC (C-pas)**, "
                        "ki prodira skozi nevihtne oblake in padavine ter z nizkim povratnim sipanjem na mirni vodni gladini "
                        "zanesljivo loči novo poplavljene površine od stalnih vodotokov."
                    )
                    caveat = (
                        "**Opozorilo glede interpretacije:** V strmih alpskih in predalpskih dolinah (npr. Koroška / Mežiška dolina) "
                        "lahko radarska geometrija (senčenje in skrajšanje pobočij — *layover/shadow*) ter gosta urbana pozidava "
                        "delno podcenita dejanski obseg poplave v ozkih soteskah."
                    )
                    extra = f" Stalna voda pred dogodkom je znašala **{analysis_context.get('permanent_water_ha', 0.0):,.2f} ha**."
                    sugg = (
                        "- *»Kaj pomeni razlika med stalno vodo in novo poplavljeno površino na tej karti?«*\n"
                        "- *»Pripravi analizo reliefa (Copernicus DEM) za isto območje, da ocenimo strmino pobočij.«*\n"
                        "- *»Napiši kratek strokovni odstavek o tem rezultatu za moje poročilo.«*"
                    )
                elif d_type == DISASTER_WILDFIRE:
                    bg = (
                        "Analiza požarišča temelji na razliki spektralnega indeksa **dNBR (NBR_pred − NBR_po)**, "
                        "ki izkorišča močan padec odbojnosti v bližnjem infrardečem pasu (NIR) in dvig v kratkovalovnem infrardečem pasu (SWIR) na ožganem terenu, "
                        "klasificirano po uradni **USGS lestvici stopnje poškodovanosti**."
                    )
                    caveat = "**Opozorilo glede interpretacije:** Manjši lokalni žepi dima ali senc lahko lokalno vplivajo na razred nizke poškodovanosti."
                    extra = ""
                    sugg = (
                        "- *»Zakaj je toliko površine v razredu visoke ali zmerne poškodovanosti?«*\n"
                        "- *»Pokaži časovno vrsto NDVI za isto območje (2021–2025), da vidimo obnovo gozda.«*"
                    )
                else:
                    bg = (
                        "Analiza poškodovanosti gozda temelji na razliki **ΔNDVI (NDVI_po − NDVI_pred)**, "
                        "ki zazna nenaden padec klorofilne aktivnosti pri vetrolomu, sečnji, lubadarju ali hudi suši."
                    )
                    caveat = "**Opozorilo glede interpretacije:** Sezonske razlike v fenologiji listavcev lahko delno vplivajo na zmerne padce ΔNDVI."
                    extra = ""
                    sugg = (
                        "- *»Razloži pragove ΔNDVI za zmerno in močno izgubo vegetacije.«*\n"
                        "- *»Izračunaj še NBR za isto območje.«*"
                    )
                return (
                    f"### Rezultati analize za območje **{place}**\n\n"
                    f"**Ozadje in metodologija:** {bg}\n\n"
                    f"**Podatki in projekcija:** `{sensor}` (**{res_m} m**), primerjava **PRED `{d_pre}`** → **MED/PO `{d_ev}`** v metričnem koordinatnem sistemu **{crs}**.\n\n"
                    f"**Podrobna interpretacija rezultatov:**\n"
                    f"- **Ocenjena prizadeta površina:** **{ha:,.2f} ha** (**{km2:.3f} km²**, oziroma **{pct:.2f} %** analiziranega območja).{extra}\n"
                    f"- {caveat}\n"
                    f"- Na interaktivni karti spodaj sta v legendi slojev na voljo **oba sloja** — dejanski satelitski posnetek in maska prizadetosti.\n\n"
                    f"**Predlogi za nadaljevanje:**\n{sugg}"
                )
            else:
                bg = (
                    "All-weather **Sentinel-1 SAR RTC** radar penetrates storm clouds to separate newly inundated land from permanent water."
                    if d_type == DISASTER_FLOOD
                    else "Cloud-masked optical change detection (**dNBR / ΔNDVI**) quantifies ground severity classes."
                )
                return (
                    f"### Analysis Results for **{place}**\n\n"
                    f"**Background & Methodology:** {bg}\n\n"
                    f"- **Data & CRS:** `{sensor}` ({res_m} m), **PRE `{d_pre}`** → **EVENT/POST `{d_ev}`**, projected in **{crs}**.\n"
                    f"- **Total Affected Area:** **{ha:,.2f} ha** (**{km2:.3f} km²**, **{pct:.2f}%** of the AOI).\n"
                    f"- **Map tip:** Use the top-right Layer Control to toggle both the **analyzed satellite scene** and the **impact mask** independently.\n\n"
                    f"**Suggested follow-ups:**\n"
                    f"- *\"Explain the severity classes and sensor limitations in steep terrain.\"*\n"
                    f"- *\"Draft a concise report paragraph summarizing these numbers.\"*"
                )

        if kind == "terrain_dem":
            ds = analysis_context.get("dem_stats") or {}
            if lang == "sl":
                return (
                    f"### Analiza reliefa (Copernicus DEM 30 m) — **{place}**\n\n"
                    f"**Metodologija in podatki:** Uporabljen je digitalni model višin **Copernicus GLO-30 (30 m)** v metrični projekciji **{crs}** za izračun nadmorskih višin, naklonov, ekspozicije, analitičnega senčenja in vzdolžnega profila terena.\n\n"
                    f"**Podrobna interpretacija rezultatov:**\n"
                    f"- **Nadmorska višina:** min **`{ds.get('min_h', 0):.1f} m`**, povprečje **`{ds.get('mean_h', 0):.1f} m`**, max **`{ds.get('max_h', 0):.1f} m`** (relativna višinska razlika **`{ds.get('relief_diff_m', 0):.1f} m`**).\n"
                    f"- **Naklon pobočij:** povprečno **`{ds.get('mean_slope_deg', 0):.2f}°`**, največji naklon **`{ds.get('max_slope_deg', 0):.2f}°`**.\n"
                    f"- **Strma pobočja (> 20°):** **{ds.get('steep_20_ha', 0):,.2f} ha** (**{ds.get('steep_20_pct', 0):.1f} %** AOI); zelo strma (> 30°): **{ds.get('steep_30_ha', 0):,.2f} ha**.\n\n"
                    f"**Predlogi za nadaljevanje:**\n"
                    f"- *»Načrtuj GNSS izmero za {place}, da preverimo vpliv tega reliefa na vidnost satelitov.«*\n"
                    f"- *»Izračunaj še NDVI ali NDSI (sneg) za isto območje.«*"
                )
            return (
                f"### Terrain Analysis (Copernicus DEM 30 m) — **{place}**\n\n"
                f"- **Elevation:** min `{ds.get('min_h', 0):.1f} m`, mean `{ds.get('mean_h', 0):.1f} m`, max `{ds.get('max_h', 0):.1f} m` (relief `{ds.get('relief_diff_m', 0):.1f} m`).\n"
                f"- **Slope:** mean `{ds.get('mean_slope_deg', 0):.2f}°`, max `{ds.get('max_slope_deg', 0):.2f}°` | Steep >20°: **{ds.get('steep_20_ha', 0):,.2f} ha** ({ds.get('steep_20_pct', 0):.1f}%)."
            )

        if kind == "gnss_ephemeris_download":
            es = analysis_context.get("ephemeris_summary") or {}
            s_d = es.get("start_date", "")
            e_d = es.get("end_date", "")
            span = es.get("calendar_span", "")
            prods_s = ", ".join(es.get("product_types") or [])
            acs_s = ", ".join(es.get("analysis_centers") or [])
            unav_sl = es.get("unavailable_notes_sl") or []
            unav_en = es.get("unavailable_notes_en") or []
            alts = ", ".join(es.get("available_alternatives") or [])
            if lang == "sl":
                unav_block = ("\n- **Še ni objavljeno:** " + " ".join(unav_sl[:3])) if unav_sl else ""
                alt_block = (f"\n- **Že na voljo (hitrejše alternative):** **{alts}**") if alts else ""
                dl_line = (
                    f"- **Preverjanje razpoložljivosti:** izbrani produkti **{prods_s}** ({acs_s}) za obdobje `{s_d}` – `{e_d}` (`{span}`)."
                    if es.get("check_only")
                    else f"- **Preneseno v ZIP paket spodaj:** **{es.get('n_ok', 0)} / {es.get('n_total', 0)}** datotek ({prods_s}; centri: {acs_s}; ANTEX: {'da' if es.get('include_antex') else 'ne'})."
                )
                return (
                    f"### 📥 GNSS Efemeride — `{s_d}` .. `{e_d}` (`{span}`)\n\n"
                    f"**Standardni roki objave GNSS efemerid (IGS / CODE / ESOC):**\n"
                    f"- **BRDC (RINEX v3.xx):** 2–4 ure po koncu dneva (~1,0–1,5 m)\n"
                    f"- **Ultra-Rapid (ULT .sp3):** 3–9 ur (48-urni lok, ~3–5 cm opazovano)\n"
                    f"- **Rapid (RAP .sp3):** 17–41 ur (~2,5 cm)\n"
                    f"- **Final (FIN .sp3):** 12–18 dni po izmeri (~1,5–2,0 cm — najvišja geodetska kakovost)\n\n"
                    f"**Povzetek za izbrano obdobje:**\n"
                    f"{dl_line}{unav_block}{alt_block}\n\n"
                    f"ℹ️ *Geodetska opomba:* S satelita oddane efemeride (**BRDC**) se nanašajo na **fazni center antene satelita (APC)**, "
                    f"precizne efemeride (**.SP3**) pa na **težišče satelita (CoM)** — za primerjavo med njimi je potrebna datoteka **ANTEX (`igs20.atx`)**."
                )
            unav_block_e = ("\n- **Not yet published:** " + " ".join(unav_en[:3])) if unav_en else ""
            alt_block_e = (f"\n- **Already available faster tiers:** **{alts}**") if alts else ""
            dl_line_e = (
                f"- **Availability check:** products **{prods_s}** ({acs_s}) for `{s_d}` – `{e_d}` (`{span}`)."
                if es.get("check_only")
                else f"- **Downloaded in ZIP below:** **{es.get('n_ok', 0)} / {es.get('n_total', 0)}** files ({prods_s}; centers: {acs_s}; ANTEX: {'yes' if es.get('include_antex') else 'no'})."
            )
            return (
                f"### 📥 GNSS Ephemerides — `{s_d}` .. `{e_d}` (`{span}`)\n\n"
                f"**Standard Publication Latencies (IGS / CODE / ESOC):**\n"
                f"- **BRDC (RINEX v3.xx):** 2–4 h (~1.0–1.5 m) | **ULT:** 3–9 h (~3–5 cm) | **RAP:** 17–41 h (~2.5 cm) | **FIN:** 12–18 days (~1.5–2.0 cm)\n\n"
                f"{dl_line_e}{unav_block_e}{alt_block_e}\n\n"
                f"ℹ️ *Geodetic note:* Broadcast (**BRDC**) orbits refer to the satellite **Antenna Phase Center (APC)**, while precise (**.SP3**) orbits refer to the **Center of Mass (CoM)** — **ANTEX (`igs20.atx`)** is required when comparing them."
            )

        if kind == "gnss_plan":
            gs = analysis_context.get("gnss_summary") or {}
            strat = analysis_context.get("strategy") or {}
            kp_i = analysis_context.get("kp_info") or {}
            wins = ", ".join(gs.get("optimal_windows") or []) or ("ni optimalnega okna" if lang == "sl" else "none")
            svf_p = float(gs.get("svf_pct", 100.0 - float(gs.get("sky_blocked_pct", 0.0))))
            score_v = strat.get("score", "—")
            rec_method = strat.get("method_sl" if lang == "sl" else "method_en", "RTK / Static")
            mp_risk = strat.get("multipath_sl" if lang == "sl" else "multipath_en", "—")
            lat_s = analysis_context.get("wgs84_lat", "")
            lon_s = analysis_context.get("wgs84_lon", "")
            elev_s = analysis_context.get("station_elev_m")
            elev_txt = f"{float(elev_s):.1f} m" if elev_s is not None else "—"
            sug = analysis_context.get("suggested_open_point")
            sug_line = ""
            if isinstance(sug, dict):
                sug_line = (
                    f"\n- **Premik na bližnjo odprto točko:** `{sug['distance_m']} m` v azimutu `{sug['azimuth_deg']:.0f}°` "
                    f"(ciljni SVF **`{sug['target_svf_pct']:.1f} %`**, WGS84 `{sug['lat']:.6f}°, {sug['lon']:.6f}°`)."
                    if lang == "sl"
                    else f"\n- **Nearby open point:** `{sug['distance_m']} m` at azimuth `{sug['azimuth_deg']:.0f}°` "
                    f"(target SVF **`{sug['target_svf_pct']:.1f}%`**, WGS84 `{sug['lat']:.6f}°, {sug['lon']:.6f}°`)."
                )
            _obs_model = str(
                analysis_context.get("obstruction_model")
                or "OSM stavbe & drevesa (5 m) + ESA WorldCover 10 m + Copernicus DEM"
            )
            _cd_ctx = analysis_context.get("change_detection")
            _cd_line = ""
            if isinstance(_cd_ctx, dict) and _cd_ctx.get("has_notable_change"):
                _cd_txt = str(_cd_ctx.get("warning_sl" if lang == "sl" else "warning_en") or "").strip()
                if _cd_txt:
                    _cd_line = f"\n- 🔄 {_cd_txt}"
            if lang == "sl":
                return (
                    f"### 1. Ocena primernosti stojišča\n"
                    f"Stojišče **{place}** (`WGS84 {lat_s}, {lon_s}`, `H = {elev_txt}`) dosega oceno primernosti **`{score_v}/100`** "
                    f"(odprto nebo SVF **`{svf_p:.1f} %`**, povprečni PDOP **`{gs.get('mean_pdop_real', 0):.2f}`**, "
                    f"vidnih **`{gs.get('avg_vis_real', 0):.1f}`** satelitov iz 4 konstelacij `GPS + GLONASS + Galileo + BeiDou`, "
                    f"NOAA Kp **`{kp_i.get('kp', 2.0)}`**). Priporočena metoda: **{rec_method}**.\n\n"
                    f"### 2. Glavne ovire in tveganje večpotnosti (Multipath)\n"
                    f"- **Tveganje večpotnosti:** **{mp_risk}** (`{_obs_model}`).\n"
                    f"- **Zastiranje neba:** **`{100.0 - svf_p:.1f} %`**; največji kot horizonta **`{analysis_context.get('max_horizon_deg', '—')}°`**.{_cd_line}\n\n"
                    f"### 3. Kako prilagoditi in izboljšati izmero na terenu\n"
                    f"- **Optimalna časovna okna:** **{wins}**.\n"
                    f"- **Nastavitve sprejemnika:** vklopite vse 4 sisteme (`GPS + GLONASS + Galileo + BeiDou`), "
                    f"uporabite višji drog (`2,5–3,0 m`) ali stativ ter preverite elevacijsko masko (`{analysis_context.get('cutoff_deg', 15):.0f}°`).{sug_line}\n\n"
                    f"### 4. Predlog za naslednji korak\n"
                    f"- Priložite terensko fotografijo neba s stojišča za lokalno preverbo previsov/daljnovodov ali prenesite RINEX/SP3/EOM efemeride za ta datum."
                )
            return (
                f"### 1. Site Suitability Verdict\n"
                f"Station **{place}** (`WGS84 {lat_s}, {lon_s}`, `H = {elev_txt}`) scores **`{score_v}/100`** "
                f"(SVF **`{svf_p:.1f}%`**, mean PDOP **`{gs.get('mean_pdop_real', 0):.2f}`**, "
                f"**`{gs.get('avg_vis_real', 0):.1f}`** visible satellites across 4 constellations, NOAA Kp **`{kp_i.get('kp', 2.0)}`**). "
                f"Recommended method: **{rec_method}**.\n\n"
                f"### 2. Main Obstructions & Multipath Risk\n"
                f"- **Multipath risk:** **{mp_risk}** (`{_obs_model}`), sky blocked **`{100.0 - svf_p:.1f}%`**.\n\n"
                f"### 3. Field Survey Adjustments\n"
                f"- **Optimal Windows:** **{wins}**.{sug_line}\n\n"
                f"### 4. Next Step\n"
                f"- Upload a skyward field photo for local overhang checks or download RINEX/SP3/EOM products for this date."
            )

        if kind == "cloud_free_composite":
            cm = analysis_context.get("composite_meta") or {}
            if lang == "sl":
                return (
                    f"### Brezoblačni mediani mozaik — **{place}** (`{cm.get('date_start', '')}` – `{cm.get('date_end', '')}`)\n\n"
                    f"Združenih je bilo **{cm.get('scenes_used', 0)} najčistejših posnetkov** (`{sensor}`, **{res_m} m**, **{crs}**) z oblačnim maskiranjem in slikovnim medianiranjem po pikslih.\n\n"
                    f"- **Veljavna pokritost brez oblakov:** **{cm.get('valid_area_ha', 0):,.2f} ha** (**{cm.get('valid_pct', 0):.1f} %** AOI, mediana **{cm.get('median_obs_per_px', 0):.1f}** jasnih opazovanj na piksel).\n\n"
                    f"**Predlogi za nadaljevanje:**\n"
                    f"- *»Izračunaj še NDVI ali NDBI za isto območje.«*\n"
                    f"- *»Pošlji ta brezoblačni mozaik v Izdelavo karte za 300 DPI PDF izvoz.«*"
                )
            return (
                f"### Cloud-Free Median Composite — **{place}** (`{cm.get('date_start', '')}` – `{cm.get('date_end', '')}`)\n\n"
                f"Combined **{cm.get('scenes_used', 0)} clearest scenes** (`{sensor}`, {res_m} m, {crs}) — valid cloud-free area **{cm.get('valid_area_ha', 0):,.2f} ha** ({cm.get('valid_pct', 0):.1f}%)."
            )

        if kind == "change_comparison":
            c_dates = analysis_context.get("dates") or []
            csum = analysis_context.get("change_summary") or {}
            d1_s = c_dates[0] if c_dates else ""
            d2_s = c_dates[-1] if c_dates else ""
            if lang == "sl":
                return (
                    f"### Primerjava sprememb Prej / Potem (**{idx}**) — **{place}** (`{d1_s}` ↔ `{d2_s}`)\n\n"
                    f"Izvedena je bila piksel-na-piksel primerjava posnetkov **`{d1_s}`** in **`{d2_s}`** (`{sensor}`, **{res_m} m**, **{crs}**) s samodejnim preverjanjem jasnosti nad AOI.\n\n"
                    f"- **Povprečna sprememba Δ{idx}:** **`{csum.get('mean', 0.0):+.3f}`**\n"
                    f"- **Porast:** **{csum.get('pos_area_ha', 0.0):,.2f} ha** ({csum.get('pos_pct', 0.0):.1f} %) | **Upad:** **{csum.get('neg_area_ha', 0.0):,.2f} ha** ({csum.get('neg_pct', 0.0):.1f} %)\n"
                    f"- Spodaj lahko z interaktivno zoomabilno zaveso `↔` natančno pregledate spremembe na ravni parcel.\n\n"
                    f"**Predlogi za nadaljevanje:**\n"
                    f"- *»Pokaži še celotno večletno časovno vrsto {idx} za {place}.«*"
                )
            return (
                f"### Before / After Change Comparison (**{idx}**) — **{place}** (`{d1_s}` ↔ `{d2_s}`)\n\n"
                f"- **Mean Δ{idx}:** `{csum.get('mean', 0.0):+.3f}` | **Increase:** `{csum.get('pos_area_ha', 0.0):,.2f} ha` | **Decrease:** `{csum.get('neg_area_ha', 0.0):,.2f} ha`."
            )

        if kind == "spectral_index":
            st_d = analysis_context.get("stats") or {}
            d_str = str(analysis_context.get("date_str", ""))
            mean_v = float(st_d.get("mean", 0.0))
            med_v = float(st_d.get("median", 0.0))
            min_v = float(st_d.get("min", 0.0))
            max_v = float(st_d.get("max", 0.0))
            ha_v = float(st_d.get("valid_area_ha", 0.0))
            unit_s = " °C" if idx == "LST" else (" dB" if idx == "VV" else "")
            sn = analysis_context.get("snow_stats")
            snow_line = ""
            if isinstance(sn, dict):
                snow_line = (
                    f"\n- **Snežna/ledeniška pokritost (NDSI + DEM):** **{sn.get('snow_area_ha', 0):,.2f} ha** "
                    f"(**{sn.get('snow_pct', 0):.1f} %** AOI), spodnja snežna meja: **`{sn.get('snowline_min_m', '—')} m n. m.`**."
                    if lang == "sl"
                    else f"\n- **Snow/Glacier Cover (NDSI + DEM):** **{sn.get('snow_area_ha', 0):,.2f} ha** ({sn.get('snow_pct', 0):.1f}%), snowline: **`{sn.get('snowline_min_m', '—')} m a.s.l.`**."
                )
            if lang == "sl":
                return (
                    f"### Izračun indeksa **{idx}** za **{place}**\n\n"
                    f"Analiza je bila izvedena na najčistejšem posnetku **`{d_str}`** (`{sensor}`, **{res_m} m**) v geodetski projekciji **{crs}** z oblačnim maskiranjem.\n\n"
                    f"- **Povprečje / Mediana:** **`{mean_v:.3f}{unit_s}`** / **`{med_v:.3f}{unit_s}`** (razpon `{min_v:.3f}{unit_s}` do `{max_v:.3f}{unit_s}`)\n"
                    f"- **Veljavna analizirana površina:** **{ha_v:,.2f} ha**{snow_line}\n"
                    f"- **Interaktivna karta:** Spodaj sta pripravljena **oba sloja** — pravi barvni satelitski posnetek (RGB) in sloj indeksa **{idx}**, ki ju lahko ločeno vklapljate v legendi slojev.\n\n"
                    f"**Predlogi za nadaljevanje:**\n"
                    f"- *»Kaj pomeni povprečna vrednost {idx} = {mean_v:.3f}{unit_s} za to območje?«*\n"
                    f"- *»Izračunaj še NDWI ali analizo reliefa (DEM) za isto območje.«*"
                )
            return (
                f"### **{idx}** Spectral Analysis for **{place}**\n\n"
                f"Computed on the clearest scene (**`{d_str}`**, `{sensor}` at **{res_m} m**) in **{crs}** with cloud masking applied.\n\n"
                f"- **Mean / Median:** **`{mean_v:.3f}{unit_s}`** / **`{med_v:.3f}{unit_s}`** (range `{min_v:.3f}{unit_s}` to `{max_v:.3f}{unit_s}`)\n"
                f"- **Valid Analyzed Area:** **{ha_v:,.2f} ha**{snow_line}\n"
                f"- **Interactive Map:** Both the **True Color RGB satellite scene** and the **{idx} overlay** are toggleable in the map's Layer Control."
            )

        if kind in ("time_series", "time_series_and_comparison"):
            n_d = _sint(analysis_context.get("n_dates"), 0)
            d1 = str(analysis_context.get("date_start", ""))
            d2 = str(analysis_context.get("date_end", ""))
            mean_v = _sfloat(analysis_context.get("mean"), 0.0)
            min_ts = _sfloat(analysis_context.get("min"), 0.0)
            max_ts = _sfloat(analysis_context.get("max"), 0.0)
            slope = analysis_context.get("trend_slope_per_obs")
            excl_arch = list(analysis_context.get("excluded_archive_dates") or [])
            arch_note_sl = ""
            arch_note_en = ""
            if excl_arch:
                arch_str = ", ".join(excl_arch[:4]) + (" …" if len(excl_arch) > 4 else "")
                arch_note_sl = (
                    f"\n- **Radiometrična zanesljivost:** Starejši ali nasičeni posnetki pred letom 1990 "
                    f"(`{arch_str}`) so na voljo za vizualni pregled v primerjalniku, galeriji in Timelapse animaciji, "
                    f"medtem ko kvantitativna analiza sprememb (Δ), trend in izračun površin temeljijo na "
                    f"zanesljivejših podatkih od **`{d1}`** naprej."
                )
                arch_note_en = (
                    f"\n- **Radiometric Reliability:** Earlier or saturated archive scenes (`{arch_str}`) remain "
                    f"available for visual inspection in the comparator, gallery, and Timelapse animation, while the "
                    f"quantitative change map (Δ), trend regression, and area statistics are computed from the "
                    f"reliable baseline starting **`{d1}`**."
                )
            if lang == "sl":
                trend_txt = f" Linearni trend znaša **`{_sfloat(slope):+.4f}` na opazovanje**." if slope is not None else ""
                return (
                    f"### Časovna vrsta **{idx}** za **{place}** (`{d1}` – `{d2}`)\n\n"
                    f"Iz satelitskega arhiva `{sensor}` (**{res_m} m**, **{crs}**) je bilo obdelanih **{n_d} kakovostnih datumov** (interval: `{analysis_context.get('interval', '')}` z istim letnim časom in samodejno zamenjavo oblačnih datumov).\n\n"
                    f"- **Povprečna vrednost v obdobju:** **`{mean_v:.3f}`** (min `{min_ts:.3f}`, max `{max_ts:.3f}`).{trend_txt}{arch_note_sl}\n\n"
                    f"**Predlogi za nadaljevanje:**\n"
                    f"- *»Napiši kratek povzetek tega trenda za moje poročilo.«*\n"
                    f"- *»Primerjaj {idx} za {place} med {d1[:4]} in {d2[:4]} z interaktivno zaveso.«*"
                )
            return (
                f"### **{idx}** Time Series for **{place}** (`{d1}` – `{d2}`)\n\n"
                f"Processed **{n_d} reliable dates** from `{sensor}` (**{res_m} m**, **{crs}**).\n\n"
                f"- **Period Mean:** **`{mean_v:.3f}`** (min `{min_ts:.3f}`, max `{max_ts:.3f}`).{arch_note_en}"
            )

        if kind == "scene_rgb":
            d_str = str(analysis_context.get("date_str", ""))
            if lang == "sl":
                return (
                    f"### Satelitski posnetek za **{place}** (`{d_str}`)\n\n"
                    f"Naložen je najčistejši satelitski posnetek (`{sensor}`, **{res_m} m**, projekcija **{crs}**). "
                    f"Spodaj ga lahko približate na karti, prenesete kot georeferenciran GeoTIFF ali pošljete v modul za izdelavo 300 DPI karte.\n\n"
                    f"**Predlog:** *»Izračunaj še NDVI ali brezoblačni mozaik za isto območje.«*"
                )
            return (
                f"### Satellite Scene for **{place}** (`{d_str}`)\n\n"
                f"Loaded the clearest scene (`{sensor}`, **{res_m} m**, **{crs}**). You can inspect it interactively below, download the GeoTIFF, or send it to 300 DPI Cartography."
            )

        if kind == "carto_map":
            mc = analysis_context.get("layout_config") or {}
            scale_d = int(analysis_context.get("scale_denom", 10000))
            scale_str = f"{scale_d:,}".replace(",", " ")
            grid_m = int(analysis_context.get("grid_spacing_m", 1000))
            fmt_s = str(mc.get("paper_format", "A4_LANDSCAPE"))
            theme_s = str(mc.get("theme", "classic_light"))
            north_s = (
                f"{mc.get('north_position', 'top_right')} ({mc.get('north_style', 'classic_compass')})"
                if mc.get("show_north_arrow", True)
                else ("skrita" if lang == "sl" else "hidden")
            )
            scale_pos_s = (
                str(mc.get("scale_position", "bottom_left"))
                if mc.get("show_scale_bar", True)
                else ("skrito" if lang == "sl" else "hidden")
            )
            leg_s = (
                str(mc.get("legend_position", "right_panel"))
                if mc.get("show_legend", True)
                else ("skrita" if lang == "sl" else "hidden")
            )
            inset_s = (
                f"da ({mc.get('inset_position', 'right_panel_bottom')})"
                if mc.get("show_inset_map", False)
                else ("ne" if lang == "sl" else "off")
            )
            g_style = str(mc.get("grid_style", "lines")) if mc.get("show_grid", True) else ("brez" if lang == "sl" else "off")
            map_title = str(mc.get("title") or analysis_context.get("layer_title") or "")
            if lang == "sl":
                return (
                    f"### 🗺️ Pripravljena geodetska karta — **{map_title}**\n\n"
                    f"Karta je izrisana v strogi metrični projekciji **{crs}** (1:1 razmerje brez distorzije) in pripravljena za tisk v **300 DPI (PDF in PNG)**.\n\n"
                    f"- **Format in tema:** `{fmt_s}` · `{theme_s}`\n"
                    f"- **Izračunano merilo:** **M ≈ 1 : {scale_str}** · **Mreža:** `{g_style}` ({grid_m} m)\n"
                    f"- **Elementi:** severnica `{north_s}`, merilo `{scale_pos_s}`, legenda `{leg_s}`, pregledna karta `{inset_s}`\n\n"
                    f"Če želite premakniti katerikoli element, spremeniti barvo mreže, dodati opombo ali preklopiti na temno/svetlo temo, mi preprosto napišite!"
                )
            return (
                f"### 🗺️ Print-Ready Geodetic Map — **{map_title}**\n\n"
                f"Rendered in exact 1:1 metric projection **{crs}** with **300 DPI PDF & PNG** exports ready below.\n\n"
                f"- **Format & Theme:** `{fmt_s}` · `{theme_s}`\n"
                f"- **Computed Scale:** **M ≈ 1 : {scale_str}** · **Grid:** `{g_style}` ({grid_m} m)\n"
                f"- **Elements:** North arrow `{north_s}`, Scale bar `{scale_pos_s}`, Legend `{leg_s}`, Inset map `{inset_s}`\n\n"
                f"Tell me if you'd like to move any element, switch themes, toggle the locator map, or add a figure caption!"
            )

    # General QA / follow-up fallback when no Gemini API key is configured
    norm_q = _normalize_ascii(user_message)
    parts: list[str] = []
    if lang == "sl":
        if any(k in norm_q for k in ("porocil", "odstavek", "povzetek", "seminarsk")) and analysis_context:
            parts.append("**Predlog odstavka za poročilo (na podlagi zadnje analize):**\n")
            parts.append(f"> {analysis_context.get('technical_summary', '').replace(chr(10), ' ')}")
        elif any(k in norm_q for k in ("sar", "radar", "poplav")):
            parts.append(
                "**Sentinel-1 SAR (C-pas, 5,4 GHz)** je aktiven radarski senzor, ki oddaja lasten mikrovalovni signal in prodira skozi oblake ter dež. "
                "Mirna vodna gladina odbija radarski žarek zrcalno stran od satelita (zelo nizke vrednosti VV dB, pod −16 dB), zato poplavljene površine na SAR sliki izstopajo kot temna območja."
            )
        elif "ndvi" in norm_q:
            parts.append(
                "**NDVI = (NIR − Red) / (NIR + Red)** meri vitalnost in gostoto vegetacije na lestvici od **−1 do +1**:\n"
                "- `< 0,0`: voda, sneg ali oblaki\n"
                "- `0,0 – 0,2`: gola tla, asfalt, pozidane površine\n"
                "- `0,2 – 0,5`: redka vegetacija, travniki, sušni posevki\n"
                "- `> 0,6`: gost zdrav gozd ali bujna vegetacija"
            )
        elif any(k in norm_q for k in ("pdop", "gnss", "galileo", "skyplot")):
            parts.append(
                "**PDOP (Position Dilution of Precision)** meri geometrijsko kakovost razporeditve vidnih GNSS satelitov v 3D prostoru. "
                "Vrednosti **PDOP ≤ 2,5** ob najmanj 6 vidnih satelitih zagotavljajo zanesljivo geodetsko RTK / statično izmero."
            )
        elif any(k in norm_q for k in ("dnbr", "nbr", "pozar")):
            parts.append(
                "**dNBR = NBR_pred − NBR_po** primerja spektralni indeks ožganosti pred požarom in po njem (`NBR = (NIR − SWIR2) / (NIR + SWIR2)`). "
                "Pozitivne vrednosti dNBR nad `0,27` kažejo zmerno, nad `0,66` pa zelo visoko stopnjo poškodovanosti vegetacije in tal po USGS lestvici."
            )
        elif any(k in norm_q for k in ("landsat", "sentinel")):
            parts.append(
                "**Sentinel-2 (10 m)** ponuja najvišjo prostorsko ločljivost in 5-dnevno ponovljivost za obdobje od **2015 dalje**, "
                "medtem ko **Landsat Collection 2 (30 m)** omogoča neprekinjen zgodovinski arhiv od leta **1984** ter termalni kanal za izračun površinske temperature (**LST °C**)."
            )
        elif analysis_context:
            parts.append(
                f"Trenutno aktivna analiza v pogovoru je **{analysis_context.get('task_type')} ({analysis_context.get('index_name')})** "
                f"za **{analysis_context.get('resolved_place')}** v projekciji **{analysis_context.get('crs')}**."
            )
        else:
            parts.append(
                "Sem vaš geodetski AI pomočnik za daljinsko zaznavanje. Lahko zaženem analizo poplav (SAR), požarišč (dNBR), spektralnih indeksov (NDVI, NDWI, NDSI, LST), "
                "brezoblačnih mozaikov, primerjav Prej/Potem, časovnih vrst, Copernicus DEM 30 m reliefa ali načrtovanja GNSS izmere — samo opišite lokacijo in želeno analizo!"
            )

        if analysis_context and not any(k in norm_q for k in ("porocil", "odstavek", "povzetek")):
            if analysis_context.get("kind") == "disaster":
                parts.append(
                    f"\n*Kontekst zadnje analize ({analysis_context.get('resolved_place')}):* prizadeta površina **{analysis_context.get('affected_area_ha', 0):,.2f} ha** ({analysis_context.get('affected_pct', 0):.2f} % AOI)."
                )
            elif analysis_context.get("kind") == "spectral_index":
                st_c = analysis_context.get("stats") or {}
                parts.append(
                    f"\n*Kontekst zadnje analize ({analysis_context.get('resolved_place')}):* povprečje **{analysis_context.get('index_name')} = {st_c.get('mean', 0):.3f}**, veljavna površina **{st_c.get('valid_area_ha', 0):,.2f} ha**."
                )
        parts.append(
            "\n\n*ℹ️ Za popolno generativno razpravo v naravnem jeziku vnesite brezplačen Google Gemini API ključ v stranski vrstici (`⚙️ Gemini API in model`).*"
        )
        return "\n".join(parts)

    if analysis_context:
        parts.append(
            f"Active analysis context: **{analysis_context.get('task_type')} ({analysis_context.get('index_name')})** "
            f"for **{analysis_context.get('resolved_place')}** in **{analysis_context.get('crs')}**."
        )
    else:
        parts.append(
            "I'm your Geodetic Earth Observation assistant. I can run SAR floods, dNBR wildfires, NDVI/NDWI/NDSI/LST, cloud-free composites, Before/After comparisons, time series, Copernicus DEM terrain analysis, and GNSS mission planning."
        )
    return "\n\n".join(parts)


def _format_fusion_rationale_section(analysis_context: dict[str, Any] | None, lang: str = "sl") -> str:
    """Format a clear, educational Markdown subsection explaining why multiple satellite systems were combined."""
    if not isinstance(analysis_context, dict):
        return ""
    f_mode = str(analysis_context.get("fusion_mode") or FUSION_SINGLE)
    if f_mode == FUSION_SINGLE:
        return ""

    rationale = str(
        analysis_context.get("fusion_rationale_en" if lang == "en" else "fusion_rationale_sl") or ""
    ).strip()
    syn = analysis_context.get("synergy_metrics") if isinstance(analysis_context.get("synergy_metrics"), dict) else {}

    extra_bullets: list[str] = []
    if f_mode == FUSION_TEMPORAL_LANDSAT_S2:
        n_ls = syn.get("landsat_obs")
        n_s2 = syn.get("sentinel2_obs")
        if n_ls is not None and n_s2 is not None:
            extra_bullets.append(
                f"- **Število uporabljenih posnetkov:** `{n_ls}` zgodovinskih posnetkov Landsat (30 m) + `{n_s2}` sodobnih posnetkov Sentinel-2 (10–20 m)."
                if lang == "sl"
                else f"- **Harmonized observations:** `{n_ls}` historical Landsat (30 m) scenes + `{n_s2}` modern Sentinel-2 (10–20 m) scenes."
            )
        extra_bullets.append(
            "- **Znanstveno opozorilo (opomba k fuziji):** Zaradi razlike v prostorski ločljivosti (30 m vs. 10–20 m) in manjših razlik v spektralnih pasovih senzorjev OLI/TM in MSI sta rastrski mreži za karto sprememb Δ samodejno usklajeni v isti metrični projekciji."
            if lang == "sl"
            else "- **Scientific caveat:** Due to pixel-size differences (30 m vs. 10–20 m) and slight spectral bandpass differences between Landsat OLI/TM and Sentinel-2 MSI, grids are co-registered in the same metric projection for pixel-wise Δ maps."
        )
    elif f_mode == FUSION_SYNERGY_OPTICAL_THERMAL:
        if syn.get("lst_urban_mean_c") is not None and syn.get("lst_veg_mean_c") is not None:
            delta_c = syn.get("uhi_cooling_delta_c", round(syn["lst_urban_mean_c"] - syn["lst_veg_mean_c"], 2))
            extra_bullets.append(
                f"- **Kvantitativni učinek toplotnega otoka (UHI):** Povprečna temperatura pozidanih/golih površin (`NDVI < 0,2`) znaša **{syn['lst_urban_mean_c']:.1f} °C**, v gostih parkih/gozdovih (`NDVI > 0,5`) pa **{syn['lst_veg_mean_c']:.1f} °C** → hladilni učinek vegetacije: **−{abs(delta_c):.1f} °C**."
                if lang == "sl"
                else f"- **Quantitative Urban Heat Island (UHI) cooling:** Built-up/bare areas (`NDVI < 0.2`) average **{syn['lst_urban_mean_c']:.1f} °C** vs. dense vegetation/parks (`NDVI > 0.5`) at **{syn['lst_veg_mean_c']:.1f} °C** → vegetation cooling effect: **−{abs(delta_c):.1f} °C**."
            )
        if syn.get("pearson_r_ndvi_lst") is not None:
            extra_bullets.append(
                f"- **Korelacija NDVI ↔ LST:** Pearsonov koeficient `r = {syn['pearson_r_ndvi_lst']:+.3f}`."
                if lang == "sl"
                else f"- **NDVI ↔ LST correlation:** Pearson `r = {syn['pearson_r_ndvi_lst']:+.3f}`."
            )
        extra_bullets.append(
            "- **Znanstveno opozorilo:** Termalni kanal Landsat `ST_B10` ima 30 m (izvorno 100 m) ločljivost, medtem ko Sentinel-2 zagotavlja 10 m optični kontekst; za statistično korelacijo je NDVI prevzorčen na termalno mrežo."
            if lang == "sl"
            else "- **Scientific caveat:** Landsat `ST_B10` thermal imagery is provided at 30 m (native 100 m TIR) while Sentinel-2 provides 10 m optical detail; NDVI is aligned to the 30 m thermal grid for correlation."
        )
    elif f_mode == FUSION_SYNERGY_SAR_OPTICAL:
        if syn.get("s2_optical_date"):
            extra_bullets.append(
                f"- **Optični kontekst:** Na isto karto je dodan najbližji jasen posnetek Sentinel-2 L2A z dne `{syn['s2_optical_date']}` (RGB + NDWI)."
                if lang == "sl"
                else f"- **Optical context:** Paired with the nearest clear Sentinel-2 L2A scene from `{syn['s2_optical_date']}` (RGB + NDWI) on the same map."
            )
    elif f_mode == FUSION_SYNERGY_OPTICAL_DEM:
        if syn.get("dem_mean_m") is not None:
            extra_bullets.append(
                f"- **Reliefni kontekst (Copernicus DEM 30 m):** Nadmorska višina `{syn.get('dem_min_m')}–{syn.get('dem_max_m')} m` (povprečje `{syn.get('dem_mean_m')} m`), povprečni naklon `{syn.get('dem_mean_slope_deg')}°`."
                if lang == "sl"
                else f"- **Terrain context (Copernicus DEM 30 m):** Elevation `{syn.get('dem_min_m')}–{syn.get('dem_max_m')} m` (mean `{syn.get('dem_mean_m')} m`), mean slope `{syn.get('dem_mean_slope_deg')}°`."
            )

    heading = (
        "### 🛰️ Zakaj je bila uporabljena kombinacija več satelitskih sistemov"
        if lang == "sl"
        else "### 🛰️ Why Multiple Satellite Systems Were Combined"
    )
    body_lines = [heading, "", rationale]
    if extra_bullets:
        body_lines.append("")
        body_lines.extend(extra_bullets)
    return "\n\n" + "\n".join(body_lines)


def _build_gnss_narrative_system_prompt(lang_name: str, lang: str) -> str:
    """Dedicated actionable Field-Geodesy system prompt for GNSS suitability & mission planning."""
    if lang == "sl":
        s1 = "1. **Ocena primernosti stojišča**"
        s2 = "2. **Glavne ovire in tveganje večpotnosti (Multipath)**"
        s3 = "3. **Kako prilagoditi in izboljšati izmero na terenu**"
        s4 = "4. **Predlog za naslednji korak**"
        verdict_opts = "*Primerno za RTK / Mejna primernost / Neprimerno za RTK — potrebna statika ali premik*"
    else:
        s1 = "1. **Site Suitability Verdict**"
        s2 = "2. **Main Obstructions & Multipath Risk**"
        s3 = "3. **How to Adjust & Improve the Field Survey**"
        s4 = "4. **Suggested Next Step**"
        verdict_opts = "*Suitable for RTK / Marginal suitability / Unsuitable for RTK — use Static or relocate*"

    return (
        f"You are a senior Field Geodesy & GNSS Surveying Engineer advising a surveyor about a specific GNSS station. "
        f"Write a crisp, practical, directly actionable field report in clear, natural {lang_name} using clean Markdown.\n"
        f"Exact computed GNSS visibility, 360° horizon obstruction (`OSM stavbe (5 m) + ESA WorldCover 10 m (gozd) + Copernicus DEM` or fallback listed under `obstruction_model`), "
        f"4-constellation SGP4 (`GPS + GLONASS + Galileo + BeiDou`), and NOAA Kp results are provided in JSON below.\n\n"
        f"STRICT FORBIDDEN CONTENT (NEVER INCLUDE THESE):\n"
        f"- NEVER write generic geographic/historical background sections or essays about valleys, towns, or regions.\n"
        f"- NEVER write a generic remote-sensing methodology section, multi-satellite optical fusion essay, or optical index formulas.\n"
        f"- NEVER print raw internal JSON/Python key names or draw ASCII bar charts.\n"
        f"- NEVER invent numbers not present in the JSON.\n\n"
        f"MANDATORY 4-PART FIELD-ADVISOR STRUCTURE (use these exact 4 headings):\n"
        f"{s1}: Direct verdict in 2–3 crisp sentences giving the exact Site Score (/100), exact WGS84 & D96/TM (or UTM) coordinates, "
        f"DEM elevation H [m], SVF %, min/avg PDOP, visible satellites across all 4 active constellations, NOAA Kp, and clear verdict ({verdict_opts}). "
        f"Follow with a compact 5-row Markdown summary table containing ONLY the key numbers.\n"
        f"{s2}: Concise diagnosis of WHAT is blocking the sky and from WHICH azimuth sectors (cite exact compass sectors and elevation angles from the horizon sector peaks, "
        f"distance to nearest building/forest, and max horizon angle), and concretely explain the impact on carrier-phase ambiguity fixing (`Fixed` vs. `Float` / false-fix risk).\n"
        f"{s3}: Concrete, tailored operational adjustments based on the actual numbers:\n"
        f"  - **Method & duration:** Exact recommendation (e.g., RTK VRS SIGNAL with 2× independent initializations vs. Rapid Static 20–30 min vs. Static 45–60 min + RINEX post-processing).\n"
        f"  - **Optimal time windows:** Cite the exact top 2–3 time windows (hours, avg/max PDOP, min/mean satellites) and state which window is safest for continuous lock.\n"
        f"  - **Receiver & equipment setup:** Concrete advice on antenna pole height (e.g., raising from 2.0 m to 2.5–3.0 m or using a tripod), elevation cut-off mask (in Slovenian ALWAYS write **elevacijska maska** or **kot odseka** — NEVER write 'nadmorska maska'!), 15° vs. 10°–12° in obstructed sites vs. 15°–20° to suppress low-angle multipath, enabling all 4 constellations (`GPS + GLONASS + Galileo + BeiDou`), and IMU tilt-compensation limits.\n"
        f"  - **Point relocation or eccentric survey:** If `suggested_open_point` is present (non-null) in the JSON, ALWAYS cite its exact distance (`distance_m` m), azimuth (`azimuth_deg`°), target SVF (`svf_pct` %), and exact WGS84 & D96/TM coordinates — NEVER claim no open point was found! Recommend moving there OR setting up an eccentric RTK auxiliary point + total station (tahimetrija) tie-in.\n"
        f"{s4}: At most 2–3 brief, practical one-line follow-ups (e.g., uploading a skyward field photo for local overhang/powerline verification, or downloading RINEX/SP3/EOM ephemerides for that exact date)."
    )


def generate_conversational_reply(
    user_message: str,
    chat_history: Sequence[dict[str, Any]] | None = None,
    analysis_context: dict[str, Any] | None = None,
    *,
    api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
    lang: str = "sl",
    is_post_analysis: bool = False,
) -> dict[str, Any]:
    """Generate a rich, thorough, non-truncated multi-turn conversational geodetic EO reply."""
    resolved_key, _ = get_active_gemini_api_key(api_key)
    lang_name = "Slovenian" if lang == "sl" else "English"
    is_multi_sensor = bool(
        isinstance(analysis_context, dict)
        and str(analysis_context.get("fusion_mode") or FUSION_SINGLE) != FUSION_SINGLE
    )

    if resolved_key:
        if is_post_analysis and isinstance(analysis_context, dict) and analysis_context.get("kind") == "carto_map":
            sys_prompt = (
                f"You are an expert Geodetic Cartographer & Remote Sensing AI assistant. "
                f"Write a crisp, helpful response in natural {lang_name} using clean Markdown.\n"
                f"A publication-ready 300 DPI geodetic map was JUST generated from the user's request. "
                f"Summarize the exact applied cartographic configuration from the JSON (paper format, exact computed scale M ≈ 1 : ..., "
                f"metric CRS, theme, element placements for North arrow, Scale bar, Legend, Grid style & spacing, Inset map, custom note if any), "
                f"and warmly invite the user to ask for any further layout tweaks in natural language (e.g., moving elements, switching theme, changing grid spacing, or adding a caption)."
            )
        elif is_post_analysis and isinstance(analysis_context, dict) and analysis_context.get("kind") == "gnss_plan":
            sys_prompt = _build_gnss_narrative_system_prompt(lang_name, lang)
        elif is_post_analysis:
            fusion_instruction = (
                "\n- **MANDATORY MULTI-SENSOR SUBSECTION**: Because `fusion_mode != 'single'`, you MUST include a dedicated subsection titled "
                + (
                    "**🛰️ Zakaj je bila uporabljena kombinacija več satelitskih sistemov**"
                    if lang == "sl"
                    else "**🛰️ Why Multiple Satellite Systems Were Combined**"
                )
                + " clearly explaining which satellite systems were fused, WHY each was chosen (e.g., Landsat 30 m for pre-2017 history + Sentinel-2 10–20 m for 2017+, Sentinel-1 SAR penetrating clouds + Sentinel-2 optical RGB/NDWI, or Sentinel-2 10 m optical + Landsat ST_B10 LST °C for Urban Heat Island cooling), all quantitative cross-sensor metrics from `synergy_metrics`, and honest scientific caveats (pixel size / bandpass differences)."
                if is_multi_sensor
                else ""
            )
            archive_dates_ctx = (
                list(analysis_context.get("excluded_archive_dates") or [])
                if isinstance(analysis_context, dict)
                else []
            )
            archive_instruction = (
                "\n- **RADIOMETRIC RELIABILITY NOTE**: `excluded_archive_dates` is non-empty "
                f"({', '.join(archive_dates_ctx[:5])}). Explicitly explain in Methodology/Interpretation that those "
                "earlier pre-1990 or saturated archive scenes are kept available for visual inspection in the swipe "
                "comparator, gallery, and Timelapse animation, while the quantitative change map (Δ), trend regression, "
                "and area-loss statistics are computed strictly from the radiometrically reliable baseline (>= 1990)."
                if archive_dates_ctx
                else ""
            )
            sys_prompt = (
                f"You are an expert, insightful Geodetic & Remote Sensing (Earth Observation) AI specialist. "
                f"Write a thorough, complete, well-structured report in clear, natural {lang_name} using clean Markdown.\n"
                f"A real geodetic / satellite analysis was JUST executed for the user's request. Exact computed results are provided in JSON below.\n"
                f"STRICT FACTUALITY & FORMATTING RULES (NEVER VIOLATE):\n"
                f"- State ONLY the exact `used_sensors` and `used_date_start` → `used_date_end` provided in the JSON. "
                f"NEVER mention `MODIS` if `used_sensors` are `Landsat` / `Sentinel-2`, and NEVER claim MODIS existed before year 2000 (Terra MODIS launched in Dec 1999)!\n"
                f"- State the AOI geometry accurately as a **pravokotno/kvadratno analizno območje** (rectangular/square AOI) with exact area `actual_aoi_area_km2` km² (matching the raster pixel area used in `%` change calculations) — NEVER describe it as a circular area (`π r²`)!\n"
                f"- NEVER print internal Google Cloud project IDs (e.g. `project-bb8eae96-...`) — simply write **Google Earth Engine**.\n"
                f"- **NEVER print raw internal Python/JSON key names** such as `temporal_landsat_s2`, `used_scale_m`, `synergy_metrics`, `pos_area`, `neg_area`, `total_frames`, `transition_year`, `ts_delta`, or `spatial_delta_mean` anywhere in the user-facing text! Always express every concept in clean natural {lang_name}.\n"
                f"- **NEVER draw ASCII or text bar charts** inside code blocks (the app renders an interactive Plotly chart right below, and ASCII charts break tablet layouts).\n"
                f"- **VERIFIED INDEX FORMULA**: If you write the spectral index formula, copy `verified_index_formula` from the JSON VERBATIM (e.g., `NDBI = (SWIR1 - NIR) / (SWIR1 + NIR)`) — NEVER alter numerator/denominator signs!\n"
                f"- **UNIFIED Δ MATH**: In any summary table or KPI mention, use `ts_start_val`, `ts_end_val`, and `ts_delta` (`ts_end_val - ts_start_val`) consistently so the math holds identically to the KPI card (`end - start == Δ`). Only mention `spatial_delta_mean` separately if explaining pixel-wise raster differences.\n"
                f"- **EXACT FRAME COUNTS & TERMINOLOGY**: Distinguish clearly between `n_timeseries_points` (število datumov v časovni vrsti) and `n_visual_frames` (število vizualnih časovnih presekov / sličic v galeriji in Timelapse animaciji). In Slovenian, NEVER write 'časovnih okvar' — always write 'časovnih presekov' or 'sličic'.\n"
                f"- NEVER invent numbers not present in the JSON.\n"
                f"Start with a crisp **3-bullet executive summary** titled **📌 Ključne ugotovitve na kratko** (or **📌 Key Findings at a Glance** in EN) highlighting the headline numbers, main spatial/temporal trend, and practical takeaway, and then organize the full report into these 4 clear sections (with crisp headings in {lang_name}):\n"
                f"1. **Ozadje dogodka in območja** (or Background & Geographic Context in EN): Concise, insightful geographic/historical context about the analyzed place or event.\n"
                f"2. **Metodologija in podatki** (Methodology & Data): Exact sensors, WHY they were chosen, exact date span, spatial resolution, rectangular AOI area in km², verified index formula, and projected metric CRS.{fusion_instruction}{archive_instruction}\n"
                f"3. **Podrobna interpretacija rezultatov** (Detailed Interpretation of Results): Thoroughly explain EVERY key computed number from the JSON (`ha`, `km²`, `%`, min/mean/median/max, total Δ change, severity classes, snowline altitude, slope/relief, UHI cooling delta °C, or PDOP/satellite visibility & optimal windows), what those values physically mean on the ground, AND important scientific limitations/caveats.\n"
                f"4. **Predlogi za nadaljevanje** (Suggested Next Steps): 2–3 concrete follow-up analyses or questions the user can ask next in this chat."
            )
        else:
            sys_prompt = (
                f"You are an expert, friendly Geodetic & Remote Sensing (Earth Observation) AI specialist. "
                f"Respond thoroughly and clearly in natural {lang_name} using clean Markdown.\n"
                f"Use the provided recent analysis context (if any) to answer the user's follow-up question accurately with exact numbers, "
                f"explain geodetic/EO concepts clearly, or draft publication-ready report paragraphs when asked. Never fabricate metrics not present in the context. "
                f"Never print raw JSON/code variable names or draw ASCII bar charts."
            )

        ctx_block = (
            json.dumps(analysis_context, ensure_ascii=False)
            if isinstance(analysis_context, dict) and analysis_context
            else "None (no analysis executed yet in this session)."
        )
        full_sys = f"{sys_prompt}\n\nCURRENT EXECUTED ANALYSIS CONTEXT (JSON):\n{ctx_block}"

        contents: list[dict[str, Any]] = []
        for turn in list(chat_history or [])[-8:]:
            role = "user" if turn.get("role") == "user" else "model"
            txt = str(turn.get("content", "")).strip()
            if txt:
                contents.append({"role": role, "parts": [{"text": txt[:2500]}]})

        if not (
            contents
            and contents[-1]["role"] == "user"
            and contents[-1]["parts"][0]["text"].strip() == user_message.strip()
        ):
            contents.append({"role": "user", "parts": [{"text": user_message}]})

        payload = {
            "systemInstruction": {"parts": [{"text": full_sys}]},
            "contents": contents,
            "generationConfig": {
                "temperature": 0.4,
                "maxOutputTokens": 12288,
                "thinkingConfig": {"thinkingBudget": 1024},
            },
        }
        try:
            g_res = _call_gemini_with_failover(
                payload,
                free_api_key=resolved_key,
                model=model,
                timeout=45,
            )
            reply_text = str(g_res.get("text") or "")
            eff_used_model = str(g_res.get("used_model") or model)
            eff_api_tier = str(g_res.get("api_tier") or "free")
            eff_fb_sl = str(g_res.get("failover_note_sl") or "")
            eff_fb_en = str(g_res.get("failover_note_en") or "")
            if reply_text and _is_response_truncated(g_res, reply_text, require_section_3=False):
                logger.warning(
                    "Gemini reply truncated on model=%s; requesting seamless continuation via gemini-3.8-flash.",
                    eff_used_model,
                )
                cont_prompt = (
                    "Nadaljuj točno tam, kjer se je besedilo prekinilo, brez ponavljanja že napisanega, in zaključi vse preostale sekcije."
                    if lang == "sl"
                    else "Continue seamlessly from the exact point where your previous response stopped, without repeating prior text, and complete all remaining sections."
                )
                cont_payload = {
                    "systemInstruction": {"parts": [{"text": full_sys}]},
                    "contents": [
                        *contents,
                        {"role": "model", "parts": [{"text": reply_text}]},
                        {"role": "user", "parts": [{"text": cont_prompt}]},
                    ],
                    "generationConfig": {
                        "temperature": 0.35,
                        "maxOutputTokens": 8192,
                    },
                }
                try:
                    cont_res = _call_gemini_with_failover(
                        cont_payload,
                        free_api_key=resolved_key,
                        model="gemini-3.8-flash",
                        timeout=35,
                    )
                    cont_txt = str(cont_res.get("text") or "").strip()
                    if cont_txt:
                        sep = "" if (reply_text.endswith(("\n", " ")) or cont_txt.startswith((",", ".", ":", ";", ")", "]"))) else " "
                        reply_text = f"{reply_text}{sep}{cont_txt}"
                        eff_used_model = str(cont_res.get("used_model") or "gemini-3.8-flash")
                        eff_api_tier = str(cont_res.get("api_tier") or eff_api_tier)
                except Exception as cont_exc:
                    logger.warning("Gemini truncation continuation skipped: %s", cont_exc)
            if reply_text:
                return {
                    "text": reply_text,
                    "engine": "gemini",
                    "gemini_model": eff_used_model,
                    "used_model": eff_used_model,
                    "api_tier": eff_api_tier,
                    "finish_reason": str(g_res.get("finish_reason") or ""),
                    "fallback_note_sl": eff_fb_sl,
                    "fallback_note_en": eff_fb_en,
                }
        except Exception:
            pass

    local_txt = _generate_local_conversational_reply(
        user_message=user_message,
        analysis_context=analysis_context,
        lang=lang,
        is_post_analysis=is_post_analysis,
    )
    if is_post_analysis and is_multi_sensor:
        local_txt = local_txt + _format_fusion_rationale_section(analysis_context, lang=lang)
    return {
        "text": local_txt,
        "engine": "local",
        "gemini_model": None,
        "used_model": None,
        "api_tier": "local",
        "fallback_note_sl": "",
        "fallback_note_en": "",
    }


# ---------------------------------------------------------------------------
# Zero-LLM Visual Replay for Saved AI Conversations
# ---------------------------------------------------------------------------
_NON_VISUAL_ACTIONS: frozenset[str] = frozenset({"chat", "ask_clarification", "answer_only", "none"})


def has_visual_plan(assistant_msg: dict[str, Any] | None) -> bool:
    """Return True if a saved assistant message represents a satellite/geodetic visual analysis."""
    if not isinstance(assistant_msg, dict):
        return False
    action = str(assistant_msg.get("action") or "").strip().lower()
    if action in _NON_VISUAL_ACTIONS:
        return False
    if isinstance(assistant_msg.get("replay_spec"), dict) and assistant_msg["replay_spec"]:
        return True
    if action == "run_analysis":
        return True
    res_meta = assistant_msg.get("result_meta")
    if isinstance(res_meta, dict) and bool(res_meta.get("is_visual_analysis")):
        return True
    if assistant_msg.get("result_id"):
        return True
    rp = assistant_msg.get("replay_plan") or assistant_msg.get("plan")
    if isinstance(rp, dict) and (rp.get("task_type") or rp.get("action") or rp.get("sensor") or rp.get("index") or rp.get("index_name")):
        return True
    return False


def _parse_epsg_int(raw_crs: Any, default: int = 3794) -> int:
    """Extract integer EPSG code from 'EPSG:32633' or 32633 safely."""
    if isinstance(raw_crs, int) and raw_crs > 0:
        return raw_crs
    m = re.search(r"(\d{4,5})", str(raw_crs or ""))
    return int(m.group(1)) if m else int(default)


def build_replay_spec(
    plan: dict[str, Any],
    ai_out: dict[str, Any],
    user_prompt: str = "",
) -> dict[str, Any]:
    """Construct a complete, flat, 100% JSON-serializable ``replay_spec`` from resolved execution outputs."""
    resolved_lat = _sfloat(ai_out.get("lat"), _sfloat(plan.get("lat"), 46.0569))
    resolved_lon = _sfloat(ai_out.get("lon"), _sfloat(plan.get("lon"), 14.5058))
    resolved_radius = _sfloat(plan.get("radius_m"), 4000.0)
    raw_bbox = ai_out.get("bbox_4326")
    if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
        resolved_bbox = [float(x) for x in raw_bbox]
    else:
        b4326, _ = bbox_from_point_wgs84(resolved_lat, resolved_lon, resolved_radius)
        resolved_bbox = [float(x) for x in b4326]

    resolved_epsg = _parse_epsg_int(ai_out.get("crs") or plan.get("target_epsg") or plan.get("crs"), default=3794)
    resolved_sensors = list(plan.get("sensors") or ([plan["sensor"]] if plan.get("sensor") else [SENSOR_S2]))
    resolved_comp = list(ai_out.get("extra_indices") or plan.get("complementary_indices") or [])
    resolved_season = str(plan.get("target_season") or _resolve_ai_target_season(plan))

    task_raw = str(plan.get("task_type") or ai_out.get("kind") or "spectral_index").strip().lower()
    if task_raw == "ground_truthing":
        exif_m = ai_out.get("exif") if isinstance(ai_out.get("exif"), dict) else {}
        return {
            "version": 1,
            "action": "ground_truthing",
            "location_name": str(ai_out.get("resolved_place") or plan.get("place_name") or ""),
            "lat": round(float(resolved_lat), 6),
            "lon": round(float(resolved_lon), 6),
            "coords_locked": True,
            "heading_deg": ai_out.get("heading_deg") if ai_out.get("heading_deg") is not None else exif_m.get("heading_deg"),
            "coord_source": str(ai_out.get("coord_source") or plan.get("coord_source") or "exif"),
            "exif_captured_at": exif_m.get("captured_at"),
            "exif_camera_model": exif_m.get("camera_model"),
            "target_epsg": int(resolved_epsg),
            "engine": "stac",
            "user_prompt": str(user_prompt or plan.get("user_query") or ""),
        }
    if task_raw == "gnss_ephemeris_download":
        er = ai_out.get("ephemeris_result") or {}
        return {
            "version": 1,
            "action": "gnss_ephemeris_download",
            "start_date": str(er.get("start_date") or plan.get("start_date") or ""),
            "end_date": str(er.get("end_date") or plan.get("end_date") or ""),
            "product_types": list(er.get("product_types") if er.get("product_types") is not None else (plan.get("product_types") or [])),
            "analysis_centers": list(er.get("analysis_centers") or plan.get("analysis_centers") or ["CODE", "ESOC", "IGS"]),
            "include_antex": bool(er.get("include_antex", plan.get("include_antex", False))),
            "include_quasigeoid_slo": bool(er.get("include_quasigeoid_slo", plan.get("include_quasigeoid_slo", False))),
            "include_gpt3": bool(er.get("include_gpt3", plan.get("include_gpt3", False))),
            "include_ngs_antcal": bool(er.get("include_ngs_antcal", plan.get("include_ngs_antcal", False))),
            "include_eom": bool(er.get("include_eom", plan.get("include_eom", False))),
            "eom_step_seconds": int(er.get("eom_step_seconds", plan.get("eom_step_seconds", 300))),
            "decompress_gz": bool(er.get("decompress_gz", plan.get("decompress_gz", True))),
            "check_only": False,
            "engine": "igs_ephem",
            "user_prompt": str(user_prompt or plan.get("user_query") or ""),
        }
    if task_raw in ("gnss_plan", "gnss_planning"):
        g_res = ai_out.get("gnss_result") or {}
        p_obs = g_res.get("photo_obstruction") or plan.get("photo_obstruction")
        photo_summary_str = ""
        if isinstance(p_obs, dict) and p_obs.get("available"):
            photo_summary_str = (
                f"sky_open={p_obs.get('estimated_sky_openness_pct')}%, "
                f"mask={p_obs.get('estimated_local_mask_deg')}deg, "
                f"multipath={p_obs.get('multipath_risk')}, "
                f"dir={p_obs.get('compass_dir', 'unknown')}. "
                f"{str(p_obs.get('affected_sector_note') or '')[:180]}"
            ).strip()
        return {
            "version": 1,
            "action": "gnss_planning",
            "location_name": str(ai_out.get("resolved_place") or plan.get("place_name") or plan.get("location_name") or ""),
            "lat": round(float(resolved_lat), 6),
            "lon": round(float(resolved_lon), 6),
            "coords_locked": True,
            "target_epsg": int(resolved_epsg),
            "survey_date": str(g_res.get("plan_date") or plan.get("survey_date") or plan.get("event_date") or ""),
            "start_hour": int(_sint(g_res.get("session_start_hour", plan.get("start_hour")), 7)),
            "end_hour": int(_sint(g_res.get("session_end_hour", plan.get("end_hour")), 18)),
            "ant_height_m": float(_sfloat(g_res.get("ant_height_m", plan.get("ant_height_m")), 2.0)),
            "cutoff_deg": float(_sfloat(g_res.get("cutoff_deg", plan.get("cutoff_deg")), 15.0)),
            "constellations": list(g_res.get("constellations") or plan.get("constellations") or list(GNSS_CONSTELLATIONS)),
            "method_hint": str(plan.get("method_hint") or "auto"),
            "photo_obstruction_summary": photo_summary_str,
            "engine": "sgp4",
            "user_prompt": str(user_prompt or plan.get("user_query") or ""),
        }

    eo_spec: dict[str, Any] = {
        "version": 1,
        "action": str(plan.get("task_type") or ai_out.get("kind") or "spectral_index"),
        "location_name": str(ai_out.get("resolved_place") or plan.get("place_name") or plan.get("location_name") or ""),
        "lat": round(float(resolved_lat), 6),
        "lon": round(float(resolved_lon), 6),
        "radius_m": float(resolved_radius),
        "bbox_4326": resolved_bbox,
        "target_epsg": int(resolved_epsg),
        "start_date": str(plan.get("start_date") or ""),
        "end_date": str(plan.get("end_date") or ""),
        "target_season": resolved_season,
        "interval": str(ai_out.get("adaptive_interval") or plan.get("interval") or "Letno"),
        "primary_index": str(plan.get("index_name") or plan.get("primary_index") or "NDVI"),
        "complementary_indices": [str(x) for x in resolved_comp],
        "sensors": [str(x) for x in resolved_sensors],
        "fusion_mode": str(plan.get("fusion_mode") or FUSION_SINGLE),
        "resolution_m": int(_sint(plan.get("resolution_m"), 10)),
        "max_cloud": int(_sint(plan.get("max_cloud"), 25)),
        "engine": str(ai_out.get("engine") or plan.get("engine") or "stac"),
        "user_prompt": str(user_prompt or plan.get("user_query") or ""),
    }
    _vis_m = str(ai_out.get("vis_mode") or plan.get("vis_mode") or "").strip().upper()
    if _vis_m:
        eo_spec["vis_mode"] = _vis_m
    _latest_sc = str(ai_out.get("latest_scene_date") or plan.get("latest_scene_date") or "").strip()
    if _latest_sc:
        eo_spec["latest_scene_date"] = _latest_sc
    return eo_spec


def _extract_coords_from_text(text: str) -> tuple[float, float] | None:
    """Extract explicit WGS84 ``(lat, lon)`` coordinates from saved assistant narrative text or metadata."""
    if not text:
        return None
    # Pattern 1: φ = 47.08637°, λ = 12.71840°  (or phi / lambda)
    m_phi = re.search(
        r"(?:φ|phi|lat(?:itude)?)\s*[=:]\s*([+-]?\d{1,2}[.,]\d+)\s*°?\s*([NS])?[,;\s]+(?:λ|lambda|lon(?:gitude)?)\s*[=:]\s*([+-]?\d{1,3}[.,]\d+)\s*°?\s*([EW])?",
        text,
        re.IGNORECASE,
    )
    if m_phi:
        lat_v = float(m_phi.group(1).replace(",", "."))
        lon_v = float(m_phi.group(3).replace(",", "."))
        if m_phi.group(2) and m_phi.group(2).upper() == "S":
            lat_v = -abs(lat_v)
        if m_phi.group(4) and m_phi.group(4).upper() == "W":
            lon_v = -abs(lon_v)
        if -90.0 <= lat_v <= 90.0 and -180.0 <= lon_v <= 180.0:
            return lat_v, lon_v

    # Pattern 2: 47.08637° N, 12.71840° E
    m_dms = re.search(
        r"(\d{1,2}[.,]\d+)\s*°\s*([NS])\s*[,;\s]+(\d{1,3}[.,]\d+)\s*°\s*([EW])",
        text,
        re.IGNORECASE,
    )
    if m_dms:
        lat_v = float(m_dms.group(1).replace(",", ".")) * (-1.0 if m_dms.group(2).upper() == "S" else 1.0)
        lon_v = float(m_dms.group(3).replace(",", ".")) * (-1.0 if m_dms.group(4).upper() == "W" else 1.0)
        if -90.0 <= lat_v <= 90.0 and -180.0 <= lon_v <= 180.0:
            return lat_v, lon_v
    return None


def reconstruct_plan_without_llm(
    assistant_msg: dict[str, Any],
    user_prompt: str = "",
    *,
    lang: str = "sl",
) -> dict[str, Any]:
    """Build a complete executable EO plan from saved ``replay_spec`` / ``replay_plan`` with ZERO LLM calls.

    Priority 1: Uses ``assistant_msg['replay_spec']`` directly (exact resolved ``lat``, ``lon``,
        ``bbox_4326``, ``radius_m``, ``target_epsg``, dates, sensors, index, and engine) — NEVER
        re-geocodes and NEVER falls back to Ljubljana!
    Priority 2 (Legacy chats without ``replay_spec``): Extracts coordinates from saved assistant
        text/metadata (e.g. ``φ = 47.08637°, λ = 12.71840°``) or known landmarks/continental regions
        before running the deterministic local parser. Refuses to silently fall back to Ljubljana
        if the prompt/text clearly refers to another location.
    """
    # --- Priority 1: Exact saved replay_spec ---
    spec = assistant_msg.get("replay_spec")
    if isinstance(spec, dict) and str(spec.get("action") or "").strip().lower() == "gnss_ephemeris_download":
        sd_s = str(spec.get("start_date") or (date.today() - timedelta(days=2)).isoformat())
        ed_s = str(spec.get("end_date") or sd_s)
        return {
            "task_type": "gnss_ephemeris_download",
            "action": "gnss_ephemeris_download",
            "place_name": "GNSS",
            "sensor": "GNSS (IGS / CODE / ESOC)",
            "resolution_m": 10,
            "radius_m": 1000,
            "index_name": "GNSS",
            "start_date": sd_s,
            "end_date": ed_s,
            "event_date": sd_s,
            "product_types": list(spec.get("product_types") if spec.get("product_types") is not None else ["BRDC", "RAP", "FIN"]),
            "analysis_centers": list(spec.get("analysis_centers") or ["CODE", "ESOC", "IGS"]),
            "include_antex": bool(spec.get("include_antex", False)),
            "include_quasigeoid_slo": bool(spec.get("include_quasigeoid_slo", False)),
            "include_gpt3": bool(spec.get("include_gpt3", False)),
            "include_ngs_antcal": bool(spec.get("include_ngs_antcal", False)),
            "include_eom": bool(spec.get("include_eom", False)),
            "eom_step_seconds": int(spec.get("eom_step_seconds") or 300),
            "decompress_gz": bool(spec.get("decompress_gz", True)),
            "check_only": False,
            "engine": "igs_ephem",
            "user_query": str(user_prompt or spec.get("user_prompt") or ""),
            "user_prompt": str(user_prompt or spec.get("user_prompt") or ""),
        }
    if isinstance(spec, dict) and spec.get("lat") is not None and spec.get("lon") is not None:
        lat_v = float(spec["lat"])
        lon_v = float(spec["lon"])
        task_t = str(spec.get("action") or spec.get("task_type") or "spectral_index").strip().lower()
        if task_t == "ground_truthing":
            prompt_for_spec = str(user_prompt or spec.get("user_prompt") or spec.get("location_name") or "").strip()
            epsg_gt = int(_parse_epsg_int(spec.get("target_epsg"), default=3794 if is_in_slovenia(lat_v, lon_v) else 32633))
            return {
                "task_type": "ground_truthing",
                "action": "ground_truthing",
                "place_name": str(spec.get("location_name") or f"{lat_v:.5f}°, {lon_v:.5f}°"),
                "location": str(spec.get("location_name") or f"{lat_v:.5f}°, {lon_v:.5f}°"),
                "lat": lat_v,
                "lon": lon_v,
                "radius_m": 500,
                "heading_deg": spec.get("heading_deg"),
                "coord_source": str(spec.get("coord_source") or "exif"),
                "exif_captured_at": spec.get("exif_captured_at"),
                "exif_camera_model": spec.get("exif_camera_model"),
                "target_epsg": epsg_gt,
                "resolution_m": 10,
                "sensor": SENSOR_S2,
                "sensors": [SENSOR_S2, "esa-worldcover", "cop-dem-glo-30"],
                "start_date": "",
                "end_date": "",
                "event_date": str(spec.get("exif_captured_at") or "")[:10],
                "engine": "stac",
                "user_query": prompt_for_spec,
                "user_prompt": prompt_for_spec,
            }
        if task_t in ("gnss_planning", "gnss_plan"):
            s_date = str(spec.get("survey_date") or spec.get("event_date") or (date.today() + timedelta(days=1)).isoformat())
            prompt_for_spec = str(user_prompt or spec.get("user_prompt") or spec.get("location_name") or "").strip()
            raw_gnss: dict[str, Any] = {
                "task_type": "gnss_plan",
                "place_name": str(spec.get("location_name") or ""),
                "location": str(spec.get("location_name") or ""),
                "lat": lat_v,
                "lon": lon_v,
                "radius_m": 1500,
                "event_date": s_date,
                "start_date": s_date,
                "end_date": s_date,
            }
            norm_plan = validate_and_normalize_plan(raw_gnss, query=prompt_for_spec)
            norm_plan["task_type"] = "gnss_plan"
            norm_plan["lat"] = lat_v
            norm_plan["lon"] = lon_v
            norm_plan["coords_locked"] = bool(spec.get("coords_locked", True))
            norm_plan["place_name"] = str(spec.get("location_name") or norm_plan.get("place_name") or "")
            norm_plan["survey_date"] = s_date
            norm_plan["event_date"] = s_date
            norm_plan["start_hour"] = int(_sint(spec.get("start_hour"), 7))
            norm_plan["end_hour"] = int(_sint(spec.get("end_hour"), 18))
            norm_plan["ant_height_m"] = float(_sfloat(spec.get("ant_height_m"), 2.0))
            norm_plan["cutoff_deg"] = float(_sfloat(spec.get("cutoff_deg"), 15.0))
            norm_plan["constellations"] = list(spec.get("constellations") or list(GNSS_CONSTELLATIONS))
            norm_plan["method_hint"] = str(spec.get("method_hint") or "auto")
            if spec.get("target_epsg") is not None:
                norm_plan["target_epsg"] = int(_parse_epsg_int(spec["target_epsg"]))
            norm_plan["engine"] = "sgp4"
            norm_plan["user_query"] = prompt_for_spec
            norm_plan["user_prompt"] = prompt_for_spec
            return norm_plan

        sensors_list = list(spec.get("sensors") or [SENSOR_S2])
        prim_sensor = str(sensors_list[0]) if sensors_list else SENSOR_S2
        prim_idx = str(spec.get("primary_index") or spec.get("index") or "NDVI").strip().upper()
        if task_t not in VALID_TASKS:
            task_t = "time_series_and_comparison" if spec.get("start_date") != spec.get("end_date") else "spectral_index"
        raw_from_spec: dict[str, Any] = {
            "task_type": task_t,
            "place_name": str(spec.get("location_name") or ""),
            "location": str(spec.get("location_name") or ""),
            "lat": lat_v,
            "lon": lon_v,
            "radius_m": int(round(float(spec.get("radius_m") or 4000))),
            "sensor": prim_sensor,
            "sensors": sensors_list,
            "index_name": prim_idx,
            "start_date": str(spec.get("start_date") or ""),
            "end_date": str(spec.get("end_date") or ""),
            "interval": str(spec.get("interval") or "Letno"),
            "resolution_m": int(_sint(spec.get("resolution_m"), 10)),
            "include_comparison": task_t in ("time_series_and_comparison", "change_comparison"),
            "fusion_mode": str(spec.get("fusion_mode") or FUSION_SINGLE),
        }
        prompt_for_spec = str(user_prompt or spec.get("user_prompt") or spec.get("location_name") or "").strip()
        norm_plan = validate_and_normalize_plan(raw_from_spec, query=prompt_for_spec)
        # Strictly lock resolved replay_spec coordinates, radius, bbox, CRS, and engine!
        norm_plan["lat"] = lat_v
        norm_plan["lon"] = lon_v
        norm_plan["radius_m"] = int(round(float(spec.get("radius_m") or norm_plan["radius_m"])))
        norm_plan["place_name"] = str(spec.get("location_name") or norm_plan.get("place_name") or "")
        if isinstance(spec.get("bbox_4326"), (list, tuple)) and len(spec["bbox_4326"]) == 4:
            norm_plan["bbox_4326"] = [float(x) for x in spec["bbox_4326"]]
        if spec.get("target_epsg") is not None:
            norm_plan["target_epsg"] = int(_parse_epsg_int(spec["target_epsg"]))
        if spec.get("target_season"):
            norm_plan["target_season"] = str(spec["target_season"])
        if spec.get("complementary_indices") is not None:
            norm_plan["complementary_indices"] = list(spec["complementary_indices"])
        if spec.get("max_cloud") is not None:
            norm_plan["max_cloud"] = int(_sint(spec["max_cloud"], 25))
        if spec.get("vis_mode"):
            norm_plan["vis_mode"] = str(spec["vis_mode"]).strip().upper()
        norm_plan["engine"] = str(spec.get("engine") or "stac")
        norm_plan["sensors"] = sensors_list
        norm_plan["fusion_mode"] = str(spec.get("fusion_mode") or norm_plan.get("fusion_mode") or FUSION_SINGLE)
        norm_plan["user_query"] = prompt_for_spec
        norm_plan["user_prompt"] = prompt_for_spec
        return norm_plan

    # --- Priority 2: Legacy saved chats (no replay_spec yet) ---
    saved_raw = assistant_msg.get("replay_plan")
    if not isinstance(saved_raw, dict) or not saved_raw:
        saved_raw = assistant_msg.get("plan")
    saved: dict[str, Any] = dict(saved_raw) if isinstance(saved_raw, dict) else {}

    content_txt = str(assistant_msg.get("content") or "")
    meta_txt = json.dumps(assistant_msg.get("result_meta") or {}, ensure_ascii=False)
    prompt_txt = str(
        user_prompt
        or saved.get("user_prompt")
        or saved.get("user_query")
        or ""
    ).strip()

    # Scan saved assistant narrative & metadata for explicit coordinates or known landmarks
    extracted_coords = _extract_coords_from_text(content_txt) or _extract_coords_from_text(meta_txt)
    combined_search_txt = f"{prompt_txt} {content_txt[:800]}"
    cont_legacy = _detect_continental_polar_region(combined_search_txt)
    lm_legacy = _match_known_global_landmark(combined_search_txt)

    local_base: dict[str, Any] = {}
    if prompt_txt:
        try:
            local_base = parse_eo_request_local(prompt_txt)
        except Exception:
            local_base = {}

    merged: dict[str, Any] = dict(local_base)
    for k, v in saved.items():
        if v is not None and v != "":
            merged[k] = v

    if extracted_coords is not None and (merged.get("lat") is None or merged.get("lon") is None):
        merged["lat"], merged["lon"] = extracted_coords
    elif cont_legacy is not None and (merged.get("lat") is None or merged.get("lon") is None):
        merged["place_name"], merged["lat"], merged["lon"], merged["radius_m"] = (
            cont_legacy[0], cont_legacy[1], cont_legacy[2], cont_legacy[3]
        )
    elif lm_legacy is not None and (merged.get("lat") is None or merged.get("lon") is None):
        merged["place_name"], merged["lat"], merged["lon"] = lm_legacy[0], lm_legacy[1], lm_legacy[2]

    if not merged.get("place_name") and merged.get("location_name"):
        merged["place_name"] = merged["location_name"]
    if not merged.get("index_name"):
        merged["index_name"] = merged.get("index") or merged.get("primary_index") or merged.get("index_code")
    if not merged.get("task_type") and merged.get("action") and str(merged["action"]) in VALID_TASKS:
        merged["task_type"] = merged["action"]
    if not merged.get("sensor") and isinstance(merged.get("sensors"), (list, tuple)) and merged["sensors"]:
        merged["sensor"] = merged["sensors"][0]
    if prompt_txt and not merged.get("user_query"):
        merged["user_query"] = prompt_txt

    norm_plan = validate_and_normalize_plan(merged, query=prompt_txt or str(merged.get("place_name") or ""))

    # Guard: NEVER silently fall back to default Ljubljana on a legacy chat about another place!
    norm_hay = _normalize_ascii(combined_search_txt)
    if (
        norm_plan.get("lat") is None
        and _normalize_ascii(str(norm_plan.get("place_name") or "")) == "ljubljana"
        and "ljubljan" not in norm_hay
    ):
        raise ValueError(
            "Ta starejši pogovor še nima shranjenih natančnih koordinat (`replay_spec`). "
            "Prosimo, kliknite gumb 🔁 Ponovi enkrat, da se koordinate trajno shranijo za prihodnje ponovne nalaganje brez AI."
            if lang == "sl"
            else "This legacy conversation does not have saved exact coordinates (`replay_spec`) yet. "
            "Please click 🔁 Resend once so its exact coordinates are saved permanently for zero-LLM replay."
        )

    for keep_k in ("lat", "lon", "bbox_4326", "target_epsg", "crs", "engine", "fusion_mode", "target_season", "complementary_indices"):
        if saved.get(keep_k) is not None and saved.get(keep_k) != "":
            norm_plan[keep_k] = saved[keep_k]
    if prompt_txt:
        norm_plan["user_query"] = prompt_txt
        norm_plan["user_prompt"] = prompt_txt
    return norm_plan


def replay_visual_analysis_no_llm(
    assistant_msg: dict[str, Any],
    user_prompt: str = "",
    *,
    lang: str = "sl",
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Re-execute ONLY the satellite visual analysis using the saved ``replay_spec`` — ZERO Gemini/LLM calls.

    Restores ``frames``, ``delta_overlay_uri``, ``timelapse_rgb_gif_bytes``,
    ``timelapse_index_gif_bytes``, ``ts_df``, ``tif_bytes``, and ``analysis_context``
    while keeping the original saved assistant text untouched.
    """
    plan = reconstruct_plan_without_llm(assistant_msg, user_prompt=user_prompt, lang=lang)
    if str(plan.get("task_type") or "").strip().lower() == "ground_truthing":
        gt_lat = _sfloat(plan.get("lat"), 46.0569)
        gt_lon = _sfloat(plan.get("lon"), 14.5058)
        sat_ctx = fetch_ground_truth_satellite_context(
            gt_lat,
            gt_lon,
            lang=lang,
            progress_cb=progress_cb,
        )
        coord_src = str(plan.get("coord_source") or "exif")
        no_exif_note = (
            ""
            if coord_src != "fallback"
            else (
                "Fotografija ne vsebuje EXIF GPS lokacije — uporabljene so aktivne koordinate z zemljevida; za samodejno geolokacijo naložite izvirno fotografijo iz galerije telefona."
                if lang == "sl"
                else "Photo does not contain EXIF GPS coordinates — using active map coordinates; upload the original photo from your phone gallery for automatic geolocation."
            )
        )
        return {
            "kind": "ground_truthing",
            "plan": plan,
            "lat": sat_ctx["lat"],
            "lon": sat_ctx["lon"],
            "resolved_place": str(plan.get("place_name") or f"{gt_lat:.4f}°, {gt_lon:.4f}°"),
            "crs": sat_ctx["crs"],
            "bbox_4326": sat_ctx["bbox_4326"],
            "exif": {
                "has_gps": coord_src == "exif",
                "lat": sat_ctx["lat"],
                "lon": sat_ctx["lon"],
                "d96_e": sat_ctx.get("d96_e"),
                "d96_n": sat_ctx.get("d96_n"),
                "heading_deg": plan.get("heading_deg"),
                "captured_at": plan.get("exif_captured_at"),
                "camera_model": plan.get("exif_camera_model"),
            },
            "coord_source": coord_src,
            "no_exif_note": no_exif_note,
            "heading_deg": plan.get("heading_deg"),
            "satellite_metrics": sat_ctx["metrics"],
            "s2_rgb_overlay_uri": sat_ctx.get("s2_rgb_overlay_uri"),
            "s2_rgb_bounds": sat_ctx.get("s2_rgb_bounds"),
            "wc_overlay_uri": sat_ctx.get("wc_overlay_uri"),
            "wc_bounds": sat_ctx.get("wc_bounds"),
            "report_text": str(assistant_msg.get("content") or ""),
            "analysis_context": {
                "kind": "ground_truthing",
                "lat": sat_ctx["lat"],
                "lon": sat_ctx["lon"],
                "crs": sat_ctx["crs"],
                "satellite_metrics": sat_ctx["metrics"],
            },
        }
    explicit_epsg = f"EPSG:{_parse_epsg_int(plan['target_epsg'])}" if plan.get("target_epsg") else None
    return execute_ai_plan(plan, target_epsg=explicit_epsg, lang=lang, progress_cb=progress_cb)


def _offline_match_carto_style(prompt_text: str, lang: str = "sl") -> tuple[dict[str, Any], str]:
    """Deterministic Slovenian/English fallback style matcher when Gemini keys are offline or unavailable."""
    low = _normalize_ascii(prompt_text or "")
    if any(k in low for k in ("dtk", "topograf", "drzavn", "gurs", "survey", "klasik")):
        ov = {
            "theme": "classic_light",
            "frame_style": "double_geodetic",
            "font_family": "DejaVu Serif",
            "north_style": "topographic_dtk",
            "north_size": "medium",
            "north_position": "top_right",
            "scale_style": "double_subdivided",
            "scale_position": "bottom_left",
            "show_numeric_scale": True,
            "grid_style": "crosses",
            "grid_color": "dark",
            "legend_position": "bottom_panel",
            "title_position": "top_left",
            "show_footer": True,
            "use_free_positions": False,
        }
        rat = (
            "Topografski slog DTK: dvojni geodetski okvir, serifna pisava (DejaVu Serif), igla DTK, "
            "dvojno poddeljeno merilo, koordinatni križci in legenda spodaj."
            if lang == "sl"
            else "DTK topographic style: double geodetic neatline frame, serif font, DTK needle north arrow, "
            "double subdivided scale bar, coordinate crosses, and bottom legend panel."
        )
        return sanitize_layout_overrides(ov), rat
    if any(k in low for k in ("kriz", "temn", "dark", "poplav", "pozar", "crisis", "emergency")):
        ov = {
            "theme": "dark_technical",
            "frame_style": "double_geodetic",
            "font_family": "IBM Plex Sans",
            "north_style": "compass_rose",
            "north_size": "medium",
            "north_position": "top_right",
            "scale_style": "double_subdivided",
            "scale_position": "bottom_left",
            "grid_style": "crosses",
            "grid_color": "teal",
            "legend_position": "right_panel",
            "show_inset_map": True,
            "inset_position": "right_panel_bottom",
            "title_position": "top_left",
            "show_footer": True,
            "use_free_positions": False,
        }
        rat = (
            "Temni tehnični/krizni slog: temno ozadje, dvojni okvir, kompasna roža, zelenomodri križci in pregledna karta."
            if lang == "sl"
            else "Dark technical/crisis layout: dark sheet, double neatline, compass rose, teal crosses, and locator inset."
        )
        return sanitize_layout_overrides(ov), rat
    if any(k in low for k in ("poster", "minimal", "cist", "modern", "brez okvir")):
        ov = {
            "theme": "minimal_white",
            "frame_style": "none",
            "font_family": "DejaVu Sans",
            "north_style": "minimal_arrow",
            "north_size": "small",
            "north_position": "top_right",
            "scale_style": "topo_open",
            "scale_position": "bottom_left",
            "grid_style": "ticks_only",
            "grid_color": "dark",
            "legend_position": "inside_bottom_right",
            "title_position": "inside_top_center",
            "show_footer": False,
            "show_inset_map": False,
            "use_free_positions": False,
        }
        rat = (
            "Čist minimalistični slog: brez okvirja, naslov znotraj karte, minimalna severnica, odprto merilo in kompaktna legenda."
            if lang == "sl"
            else "Clean minimal style: frameless edge, inside-map centered title, minimal north arrow, open scale bar, compact inset legend."
        )
        return sanitize_layout_overrides(ov), rat

    # Default Academic / Master's Thesis preset
    ov = {
        "theme": "classic_light",
        "frame_style": "simple_thin",
        "font_family": "IBM Plex Sans",
        "north_style": "geodetic_star",
        "north_size": "medium",
        "north_position": "top_right",
        "scale_style": "double_subdivided",
        "scale_position": "bottom_left",
        "show_numeric_scale": True,
        "grid_style": "lines",
        "grid_color": "light",
        "legend_position": "right_panel",
        "show_inset_map": True,
        "inset_position": "right_panel_bottom",
        "title_position": "top_left",
        "show_footer": True,
        "use_free_positions": False,
    }
    rat = (
        "Akademski / magistrski slog: čista svetla podlaga, IBM Plex Sans, 8-kraka geodetska zvezda, "
        "dvojno poddeljeno merilo, pregledna karta in stranska legenda."
        if lang == "sl"
        else "Academic / thesis style: classic light paper, IBM Plex Sans, 8-point geodetic star, double subdivided scale, locator inset, and right legend."
    )
    return sanitize_layout_overrides(ov), rat


def suggest_cartographic_style_with_gemini(
    prompt_text: str,
    *,
    reference_image_bytes: bytes | None = None,
    current_config: dict[str, Any] | None = None,
    free_api_key: str | None = None,
    paid_api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
    lang: str = "sl",
) -> dict[str, Any]:
    """Use Gemini (or deterministic offline fallback) to adapt Kartografija layout & styling cleanly."""
    clean_prompt = str(prompt_text or "").strip()
    if not clean_prompt and not reference_image_bytes:
        clean_prompt = "Akademski geodetski slog za magistrsko nalogo" if lang == "sl" else "Clean academic thesis layout"

    keys = get_gemini_api_keys(free_key=free_api_key, paid_key=paid_api_key)
    has_key = bool(keys["free_key"] or keys["paid_key"])
    if not has_key:
        ov, rat = _offline_match_carto_style(clean_prompt, lang=lang)
        return {
            "overrides": ov,
            "rationale": rat,
            "used_model": "offline_preset",
            "failover_note_sl": "",
            "failover_note_en": "",
        }

    parts: list[dict[str, Any]] = []
    if reference_image_bytes:
        try:
            import base64

            jpeg_bytes = convert_heif_to_jpeg_bytes(
                reference_image_bytes,
                force_jpeg=True,
                max_dim=1024,
                quality=82,
            )
            if jpeg_bytes:
                jpeg_b64 = base64.b64encode(jpeg_bytes).decode("ascii")
                parts.append({"inline_data": {"mime_type": "image/jpeg", "data": jpeg_b64}})
        except Exception:
            pass

    cur_summary = {
        k: (current_config or {}).get(k)
        for k in (
            "paper_format", "theme", "frame_style", "font_family",
            "north_style", "scale_style", "grid_style", "legend_position",
            "title_position", "show_inset_map", "show_footer",
        )
        if isinstance(current_config, dict) and k in current_config
    }
    lang_lbl = "Slovenian" if lang == "sl" else "English"
    sys_txt = (
        "You are an expert cartographer designing a QGIS Print Layout for a geodetic metric map.\n"
        f"User request: {clean_prompt[:600]}\n"
        f"Current layout settings: {json.dumps(cur_summary, ensure_ascii=False)}\n"
        "Return STRICT JSON ONLY (no markdown fences) with a subset or full set of these exact valid enum values:\n"
        "- theme: 'classic_light' | 'minimal_white' | 'dark_technical'\n"
        "- paper_format: 'A4_LANDSCAPE' | 'A4_PORTRAIT' | 'A3_LANDSCAPE' | 'SQUARE_1_1'\n"
        "- frame_style: 'double_geodetic' | 'simple_thin' | 'none'\n"
        "- font_family: 'IBM Plex Sans' | 'DejaVu Serif' | 'DejaVu Sans'\n"
        "- north_style: 'classic_compass' | 'geodetic_star' | 'compass_rose' | 'minimal_arrow' | 'circle_arrow' | 'topographic_dtk'\n"
        "- north_size: 'small' | 'medium' | 'large'\n"
        "- north_position: 'top_right' | 'top_left' | 'bottom_right' | 'bottom_left'\n"
        "- scale_style: 'alternating_bar' | 'double_subdivided' | 'simple_line' | 'topo_open'\n"
        "- scale_position: 'bottom_left' | 'bottom_right' | 'top_left' | 'top_right'\n"
        "- show_numeric_scale: boolean\n"
        "- grid_style: 'lines' | 'crosses' | 'ticks_only'\n"
        "- grid_color: 'light' | 'dark' | 'teal'\n"
        "- legend_position: 'right_panel' | 'bottom_panel' | 'inside_bottom_right' | 'inside_top_right' | 'inside_bottom_left'\n"
        "- title_position: 'top_left' | 'top_center' | 'inside_top_left' | 'inside_top_center' | 'none'\n"
        "- show_inset_map: boolean\n"
        "- inset_position: 'right_panel_bottom' | 'bottom_right' | 'top_right' | 'bottom_left' | 'top_left'\n"
        "- show_footer: boolean\n"
        "- use_free_positions: boolean (set true ONLY if the user asks for custom floating/free placement or a non-standard arrangement; if true, include 'free_positions' with x,y in 0.08..0.92 for 'title','north','scale','legend','inset')\n"
        f"- rationale: concise 1-2 sentence explanation in {lang_lbl} of why these cartographic choices match the request/reference image.\n"
        "Respond strictly with valid JSON."
    )
    parts.insert(0, {"text": sys_txt})

    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.25,
            "maxOutputTokens": 8192,
        },
    }
    try:
        res = _call_gemini_with_failover(
            payload,
            free_api_key=free_api_key,
            paid_api_key=paid_api_key,
            model=model,
            timeout=30,
        )
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(res["text"]).strip(), flags=re.DOTALL).strip()
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise ValueError("Non-dict JSON from Gemini.")
        rat = str(parsed.pop("rationale", "") or "").strip()
        clean_ov = sanitize_layout_overrides(parsed)
        if not clean_ov:
            clean_ov, fallback_rat = _offline_match_carto_style(clean_prompt, lang=lang)
            rat = rat or fallback_rat
        return {
            "overrides": clean_ov,
            "rationale": rat or (
                "Postavitev in slog karte sta bila prilagojena glede na vaše zahteve."
                if lang == "sl"
                else "Map layout and styling updated based on your instructions."
            ),
            "used_model": str(res.get("used_model") or model),
            "failover_note_sl": str(res.get("failover_note_sl") or ""),
            "failover_note_en": str(res.get("failover_note_en") or ""),
        }
    except Exception:
        ov, rat = _offline_match_carto_style(clean_prompt, lang=lang)
        return {
            "overrides": ov,
            "rationale": rat,
            "used_model": "offline_fallback",
            "failover_note_sl": "Gemini slog ni bil dosegljiv — uporabljena pametna kartografska predloga.",
            "failover_note_en": "Gemini styling unavailable — applied smart cartographic preset.",
        }



