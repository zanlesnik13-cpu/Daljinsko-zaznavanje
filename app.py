"""Glavna spletna aplikacija za daljinsko zaznavanje (Multi-Sensor EO — Slovenija).

Geodetsko natančna obdelava posnetkov Sentinel-2 L2A (10 m, 2015–danes),
Landsat Collection 2 Level-2 (30 m, 1984–danes) in Sentinel-1 SAR RTC (10 m,
radarski posnetki skozi oblake) v D96/TM (EPSG:3794) in UTM 33N (EPSG:32633)
z neposrednim pretočnim nalaganjem COG iz Microsoft Planetary Computer STAC API.
Podpira interaktivno risanje poligonov (`rio.clip`), iskanje krajev (Nominatim),
interaktivni rastrski prikazovalnik (Plotly zoom/pan) ter dvojezični vmesnik (SL | EN).
"""

from __future__ import annotations

import base64
import gc
import hashlib
import html
import importlib
import inspect
import json
import math
import os
import re
import sys
import unicodedata
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Sequence

import folium
from folium.plugins import Draw, Fullscreen, MeasureControl
import matplotlib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
import streamlit.components.v1 as components
import xarray as xr
from shapely.geometry import box as shapely_box
from shapely.geometry import mapping, shape
from shapely.ops import unary_union
from streamlit_folium import st_folium

try:
    from streamlit_searchbox import st_searchbox
except ImportError:
    st_searchbox = None  # type: ignore[assignment]

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass

_APP_DIR = os.path.dirname(os.path.abspath(__file__))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

_LOCAL_MODULES_ORDER: tuple[str, ...] = (
    "github_sync",
    "auth",
    "projekti",
    "geodezija_crs",
    "map_overlay",
    "kartografija",
    "stac_loader",
    "analize",
    "casovne_vrste",
    "relief",
    "nesrece",
    "gee_engine",
    "gnss_ephemerides",
    "gnss_plan",
    "ai_pomocnik",
    "i18n",
)


def _reload_stale_local_modules() -> None:
    """Reload cached local modules when their .py files changed on disk (Streamlit Cloud hot-reload)."""
    any_reloaded = False
    for mod_name in _LOCAL_MODULES_ORDER:
        mod = sys.modules.get(mod_name)
        mod_path = os.path.join(_APP_DIR, f"{mod_name}.py")
        if mod is not None and os.path.exists(mod_path):
            try:
                disk_mtime = os.path.getmtime(mod_path)
                loaded_mtime = getattr(mod, "__dz_loaded_mtime__", None)
                if any_reloaded or loaded_mtime != disk_mtime:
                    reloaded = importlib.reload(mod)
                    setattr(reloaded, "__dz_loaded_mtime__", disk_mtime)
                    any_reloaded = True
            except Exception:
                pass


_reload_stale_local_modules()

from auth import (
    authenticate_user,
    create_session_token,
    load_user_profile,
    register_user,
    save_user_profile,
    sync_user_data_to_github,
    verify_session_token,
)
from github_sync import (
    get_github_sync_status,
    github_restore_all_on_startup,
    is_github_sync_configured,
    pull_user_data_from_github,
)
from projekti import (
    auto_title_from_prompt,
    create_chat_thread,
    delete_chat_thread,
    delete_map_layout,
    delete_user_project,
    export_user_bundle_json,
    import_user_bundle_json,
    list_map_layouts,
    list_user_projects,
    load_last_session,
    load_user_chat_threads,
    rename_chat_thread,
    save_last_session,
    save_map_layout,
    save_user_chat_threads,
    save_user_project,
    sort_chat_threads,
    toggle_pin_chat_thread,
)
from ai_pomocnik import (
    AI_EXAMPLE_PROMPTS,
    DEFAULT_GEMINI_MODEL,
    GEMINI_MODEL_OPTIONS,
    _deg_to_cardinal_code,
    _deg_to_cardinal_sl,
    _is_gnss_planning_query,
    analyze_field_photo_for_gnss,
    apply_incremental_layout_overrides,
    build_analysis_context_dict,
    build_replay_spec,
    convert_heif_to_jpeg_bytes,
    execute_ai_plan,
    extract_explicit_prompt_coords,
    extract_photo_exif,
    generate_conversational_reply,
    get_active_gemini_api_key,
    get_gemini_api_keys,
    has_visual_plan,
    list_available_gemini_models,
    parse_eo_request,
    replay_visual_analysis_no_llm,
    resolve_gemini_model_id,
    route_user_message,
    run_photo_ground_truthing,
    suggest_cartographic_style_with_gemini,
    verify_gemini_api_connection,
)
from analize import (
    GLACIER_CHANGE_RGBA_MAP,
    INDEX_CATEGORIES,
    OPTICAL_SIGNATURE_BANDS,
    SAR_METRICS,
    SPECTRAL_INDICES,
    SPECTRAL_INDICES_META,
    apply_cloud_mask,
    classify_glacier_change,
    compute_index,
    compute_index_stats,
    compute_quick_land_cover,
    compute_sar_water_mask,
    compute_snow_glacier_stats,
    compute_water_cleaned_ndsi,
    detect_new_proglacial_lake_mask,
    extract_sar_metric,
    extract_spectral_signature,
    get_required_bands_for_sensor,
    get_supported_indices_for_sensor,
)
from casovne_vrste import (
    classify_frame_sensor_group,
    compile_timelapse_gif,
    compile_timelapse_gif_fps,
    compute_change_detection,
    compute_change_summary,
    compute_cloud_free_composite,
    compute_dynamic_frame_delta,
    extract_time_series,
    filter_timelapse_frames,
    format_timelapse_frame_pill_label,
    generate_timelapse_frames,
    rebuild_timelapse_gif_from_frames,
    render_change_swipe_pair,
    render_multi_date_comparison,
)
from geodezija_crs import (
    CRS_D48GK,
    CRS_D96TM,
    CRS_UTM33N,
    EPSG_D48GK,
    EPSG_D96TM,
    EPSG_WGS84,
    bbox_from_point_d96tm,
    bbox_from_point_wgs84,
    clamp_polygon_to_max_area,
    clip_to_aoi_polygon,
    convert_from_wgs84_all,
    convert_to_wgs84,
    export_to_geotiff_bytes,
    format_crs_label,
    get_auto_metric_epsg,
    get_auto_utm_epsg,
    get_best_metric_crs,
    get_dynamic_aoi_limits,
    get_ram_limits,
    get_runtime_environment,
    get_safe_processing_resolution,
    is_codespaces,
    is_in_slovenia,
    parse_wgs84_pair,
    transform_coords,
    validate_aoi_geometry,
    validate_aoi_size,
)
import importlib as _importlib
import inspect as _inspect
import gnss_ephemerides as _gnss_ephem_mod

if (
    "EOM" not in getattr(_gnss_ephem_mod, "EPHEMERIS_PRODUCTS", ())
    or "include_eom" not in _inspect.signature(_gnss_ephem_mod.download_gnss_ephemerides_batch).parameters
):
    _gnss_ephem_mod = _importlib.reload(_gnss_ephem_mod)

from gnss_ephemerides import (
    ANALYSIS_CENTER_LABELS,
    ANALYSIS_CENTERS,
    EPHEMERIS_PRODUCT_SPECS,
    EPHEMERIS_PRODUCTS,
    check_ephemeris_availability,
    check_range_availability,
    date_to_gnss_calendar,
    download_gnss_ephemerides_batch,
    get_active_nasa_earthdata_token,
)
import gnss_plan as _gp_mod

if not (hasattr(_gp_mod, "PLOTLY_TOUCH_SAFE_CONFIG") and hasattr(_gp_mod, "make_plotly_touch_safe")):
    _gp_mod = importlib.reload(_gp_mod)

from gnss_plan import (
    CONSTELLATIONS as GNSS_CONSTELLATIONS,
    CONSTELLATION_COLORS as GNSS_CONST_COLORS,
    PLOTLY_TOUCH_SAFE_CONFIG,
    build_animated_skyplot_figure,
    build_gnss_dop_figure,
    build_gnss_field_report_txt,
    compute_dop_yaxis_upper,
    fetch_gnss_tle_catalog,
    fetch_noaa_kp_index,
    find_optimal_gnss_windows,
    make_plotly_touch_safe,
    recommend_gnss_survey_strategy,
    run_gnss_mission_plan,
)
from i18n import t
from kartografija import (
    DEFAULT_LAYOUT_CONFIG,
    LAYOUT_PRESETS,
    format_metric_number,
    merge_layout_config,
    process_custom_symbol_image,
    render_geodetic_map,
)
from map_overlay import (
    build_horizontal_colorbar_html,
    build_satellite_slippy_map,
    build_zoomable_swipe_map,
    expand_bbox_for_panning,
    raster_to_map_overlay_png,
    render_diverging_change_overlay,
)
from nesrece import (
    DISASTER_FLOOD,
    DISASTER_FOREST,
    DISASTER_TYPES,
    DISASTER_WILDFIRE,
    SLOVENIA_CASE_STUDIES,
    build_carto_discrete_items,
    build_slippy_rgba_map,
    get_class_specs,
    run_disaster_assessment,
)
from stac_loader import (
    DEFAULT_MIN_AOI_COVERAGE_PCT,
    HISTORICAL_MIN_DATE,
    INTERVAL_14D,
    INTERVAL_ALL,
    INTERVAL_MONTHLY,
    INTERVAL_SEASONAL,
    INTERVAL_YEARLY,
    MODIS_MIN_DATE,
    MODIS_SENSORS,
    SEASON_GLACIER_ABLATION,
    SEASON_SUMMER,
    SENSOR_LANDSAT,
    SENSOR_MODIS_LST,
    SENSOR_MODIS_SR,
    SENSOR_S1,
    SENSOR_S2,
    TEMPORAL_INTERVAL_KEYS,
    get_default_reliable_t1_index,
    YEARLY_SEASON_KEYS,
    YEARLY_SEASON_SPECS,
    filter_by_temporal_interval,
    is_natural_rgb_bands,
    load_copernicus_dem,
    load_scene,
    search_scenes,
    stretch_natural_rgb_uint8,
)
from relief import (
    TERRAIN_LAYER_SPECS,
    build_preset_transect_endpoints,
    compute_terrain_derivatives,
    extract_transect_profile,
    load_copernicus_dem as load_relief_dem,
)
import gee_engine as _gee_mod

_gee_needs_reload = not (
    hasattr(_gee_mod, "gee_build_composite_and_tiles")
    and hasattr(_gee_mod, "gee_compute_spectral_index_map")
    and hasattr(_gee_mod, "gee_fetch_print_raster")
    and "progress_cb" in inspect.signature(_gee_mod.gee_build_composite_and_tiles).parameters
    and "progress_cb" in inspect.signature(_gee_mod.gee_compute_spectral_index_map).parameters
)
if _gee_needs_reload:
    _gee_mod = importlib.reload(_gee_mod)

from gee_engine import (
    GEE_SUPPORTED_INDICES,
    disconnect_gee,
    ensure_gee_initialized,
    gee_build_composite_and_tiles,
    gee_compute_spectral_index_map,
    gee_fetch_print_raster,
    gee_run_temporal_analysis,
    get_gee_status,
    init_gee,
    is_gee_ready,
    select_gee_ws1_scale_m,
)

for _m_name in _LOCAL_MODULES_ORDER:
    _m_obj = sys.modules.get(_m_name)
    _m_path = os.path.join(_APP_DIR, f"{_m_name}.py")
    if _m_obj is not None and os.path.exists(_m_path):
        try:
            setattr(_m_obj, "__dz_loaded_mtime__", os.path.getmtime(_m_path))
        except Exception:
            pass

matplotlib.use("Agg")

# ---------------------------------------------------------------------------
# Konfiguracija strani (mora biti prvi Streamlit klic)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="GeoSat Plan",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Swiss Cartographic / Architectural Geodetic Instrument Design System
st.markdown(
    """<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
:root {
    --bg-page: #F5F6F8;
    --bg-surface: #FFFFFF;
    --bg-subtle: #ECEFF3;
    --border-hairline: #DDE2E8;
    --text-primary: #111827;
    --text-muted: #4B5563;
    --accent: #2563EB;
    --accent-hover: #1E40AF;
    --accent-soft: #E0EEFF;
    --accent-text: #1D4ED8;
    --nav-active-bg: #1E3A5F;
    --status-ok: #15803D;
    --status-warn: #B45309;
    --status-err: #B91C1C;
    --font-sans: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --text-heading: 1.25rem;
    --text-body: 0.9375rem;
    --text-sm: 0.8125rem;
    --geo-teal: var(--accent);
    --geo-teal-dark: var(--accent-hover);
    --geo-teal-soft: var(--accent-soft);
    --geo-slate: var(--text-primary);
    --geo-muted: var(--text-muted);
    --geo-border: var(--border-hairline);
    --geo-surface: var(--bg-surface);
    --geo-surface-alt: var(--bg-subtle);
    --geo-bg: var(--bg-page);
    --geo-radius: 8px;
}
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"], section.main, [data-testid="stChatMessageContainer"] {
    overflow-anchor: none !important;
    font-family: var(--font-sans) !important;
    color: var(--text-primary);
    background-color: var(--bg-page);
}
[data-testid="stAppViewContainer"] { background-color: var(--bg-page); }
.block-container { padding-top: 2.3rem !important; padding-bottom: 2.25rem !important; max-width: 1440px; }
[data-testid="stMain"] p, [data-testid="stMain"] li, [data-testid="stMain"] label { font-size: var(--text-body); line-height: 1.55; }
[data-testid="stMain"] p { max-width: 68ch; }
[data-testid="stMain"] h2 { font-size: var(--text-heading) !important; font-weight: 600 !important; letter-spacing: -0.02em !important; color: var(--text-primary) !important; margin-top: 1.1rem !important; margin-bottom: 0.45rem !important; }
[data-testid="stMain"] h3, [data-testid="stMain"] h4 { font-size: var(--text-body) !important; font-weight: 600 !important; letter-spacing: -0.01em !important; color: var(--text-primary) !important; margin-top: 0.75rem !important; margin-bottom: 0.35rem !important; }
[data-testid="stCaptionContainer"] p, .stCaption p { font-size: var(--text-sm) !important; color: var(--text-muted) !important; line-height: 1.45 !important; max-width: 72ch; }
table, [data-testid="stDataFrame"], [data-testid="stMetricValue"], .geo-meta-bar, .sb-status-val, .coord-box { font-variant-numeric: tabular-nums; }
/* Single-line Architectural Masthead */
.geo-header { display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 0.55rem 1.5rem; background: transparent; border-bottom: 1px solid var(--border-hairline); padding: 0.15rem 0 0.85rem 0; margin-bottom: 0.85rem; }
.geo-header-left { min-width: 240px; flex: 1 1 auto; }
.geo-header-title { font-family: var(--font-sans) !important; font-size: 1.75rem !important; font-weight: 700 !important; color: var(--text-primary) !important; letter-spacing: -0.03em !important; margin: 0 !important; padding: 0 !important; line-height: 1.15 !important; }
.geo-header-sub { font-size: var(--text-sm); font-weight: 400; color: var(--text-muted); margin: 0.25rem 0 0 0; line-height: 1.35; }
.geo-meta-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 0.2rem 0; font-size: var(--text-sm); font-weight: 500; color: var(--text-muted); line-height: 1.3; padding-bottom: 0.12rem; }
.geo-meta-item { display: inline-flex; align-items: baseline; gap: 0.3rem; padding: 0 0.72rem; border-left: 1px solid var(--border-hairline); white-space: nowrap; }
.geo-meta-item:first-child { border-left: none; padding-left: 0; }
.geo-meta-item:last-child { padding-right: 0; }
.geo-meta-strong { color: var(--text-primary); font-weight: 600; }
.geo-meta-accent { color: var(--accent-text); font-weight: 600; }
/* Top 5-Workspace Segmented Navigation Bar */
[class*="st-key-top_workspace_nav"] { margin-bottom: 0.35rem; }
[class*="st-key-top_workspace_nav"] [data-testid="stButtonGroup"] { background-color: #EEF2F6; border: 1px solid #DDE3EA; border-radius: 10px; padding: 4px 5px; display: inline-flex; width: 100%; }
[class*="st-key-top_workspace_nav"] [data-testid="stButtonGroup"] > div { flex-wrap: wrap !important; gap: 4px !important; width: 100%; }
[class*="st-key-top_workspace_nav"] [data-testid="stBaseButton-pills"], [class*="st-key-top_workspace_nav"] [data-testid="stBaseButton-segmented_control"] { background-color: transparent !important; border: 1px solid transparent !important; color: #475569 !important; font-family: var(--font-sans) !important; font-size: var(--text-body) !important; font-weight: 500 !important; border-radius: 7px !important; padding: 0.44rem 0.95rem !important; min-height: 2.4rem !important; transition: background-color 160ms cubic-bezier(0.22, 1, 0.36, 1), color 160ms cubic-bezier(0.22, 1, 0.36, 1) !important; }
[class*="st-key-top_workspace_nav"] [data-testid="stBaseButton-pills"]:hover, [class*="st-key-top_workspace_nav"] [data-testid="stBaseButton-segmented_control"]:hover { background-color: #E2E8F0 !important; color: #0F172A !important; border-color: transparent !important; }
[class*="st-key-top_workspace_nav"] [data-testid="stBaseButton-pillsActive"], [class*="st-key-top_workspace_nav"] [data-testid="stBaseButton-segmented_controlActive"] { background-color: var(--nav-active-bg) !important; border: 1px solid var(--nav-active-bg) !important; color: #FFFFFF !important; font-family: var(--font-sans) !important; font-size: var(--text-body) !important; font-weight: 600 !important; border-radius: 7px !important; padding: 0.44rem 0.95rem !important; min-height: 2.4rem !important; box-shadow: 0 1px 3px rgba(15, 23, 42, 0.16) !important; }
[class*="st-key-top_workspace_nav"] [data-testid="stBaseButton-pillsActive"] p, [class*="st-key-top_workspace_nav"] [data-testid="stBaseButton-segmented_controlActive"] p { color: #FFFFFF !important; font-weight: 600 !important; }
/* Filter & Mode Pills Across Entire App (Unmistakable Active State) */
[data-testid="stButtonGroup"] > div { flex-wrap: wrap !important; }
[data-testid="stBaseButton-pills"], [data-testid="stBaseButton-segmented_control"] { font-family: var(--font-sans) !important; font-size: var(--text-sm) !important; font-weight: 500 !important; border-radius: 7px !important; border: 1px solid #CBD5E1 !important; background-color: #FFFFFF !important; color: #334155 !important; transition: background-color 160ms cubic-bezier(0.22, 1, 0.36, 1), border-color 160ms cubic-bezier(0.22, 1, 0.36, 1), color 160ms cubic-bezier(0.22, 1, 0.36, 1) !important; }
[data-testid="stBaseButton-pills"]:hover, [data-testid="stBaseButton-segmented_control"]:hover { border-color: #94A3B8 !important; background-color: #F8FAFC !important; color: #0F172A !important; }
[data-testid="stBaseButton-pillsActive"], [data-testid="stBaseButton-segmented_controlActive"] { font-family: var(--font-sans) !important; font-size: var(--text-sm) !important; font-weight: 600 !important; border-radius: 7px !important; border: 1.5px solid #2563EB !important; background-color: #E0EEFF !important; color: #1D4ED8 !important; }
[data-testid="stBaseButton-pillsActive"] p, [data-testid="stBaseButton-segmented_controlActive"] p { color: #1D4ED8 !important; font-weight: 600 !important; }
/* Semantic RAM Status Indicator */
.ram-pill { font-size: var(--text-sm); font-weight: 500; font-variant-numeric: tabular-nums; border-radius: var(--geo-radius); padding: 0.42rem 0.65rem; margin: 0.4rem 0 0.5rem 0; line-height: 1.38; }
.ram-pill-ok { color: var(--status-ok); background-color: #F0FDF4; border: 1px solid #BBF7D0; }
.ram-pill-warn { color: var(--status-warn); background-color: #FFFBEB; border: 1px solid #FDE68A; }
.ram-pill-err { color: var(--status-err); background-color: #FEF2F2; border: 1px solid #FECACA; }
/* Geodetic Coordinate Readout */
.coord-box { font-family: var(--font-sans); font-size: var(--text-sm); line-height: 1.5; color: var(--text-primary); background-color: var(--bg-subtle); border: 1px solid var(--border-hairline); border-left: 3px solid var(--accent); border-radius: var(--geo-radius); padding: 0.5rem 0.7rem; margin: 0.35rem 0 0.5rem 0; }
.coord-box strong { color: var(--accent-text); font-weight: 600; }
/* Structural Framing — Zero Nested Card Cages */
div[data-testid="stVerticalBlockBorderWrapper"] { background-color: var(--bg-surface); border: 1px solid var(--border-hairline) !important; border-radius: var(--geo-radius) !important; box-shadow: none !important; }
div[data-testid="stExpander"] { border: 1px solid var(--border-hairline) !important; border-radius: var(--geo-radius) !important; background-color: var(--bg-surface) !important; box-shadow: none !important; }
div[data-testid="stExpander"] div[data-testid="stVerticalBlockBorderWrapper"] { border: none !important; background-color: transparent !important; padding: 0 !important; box-shadow: none !important; }
div[data-testid="stExpander"] summary { font-size: var(--text-body) !important; font-weight: 600 !important; color: var(--text-primary) !important; }
/* Precision KPI Metrics */
div[data-testid="stMetric"] { background-color: var(--bg-surface); border: 1px solid var(--border-hairline); border-radius: var(--geo-radius); padding: 0.65rem 0.9rem; box-shadow: none; }
div[data-testid="stMetric"] label { color: var(--text-muted); font-size: var(--text-sm) !important; font-weight: 500 !important; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: var(--text-primary); font-family: var(--font-sans) !important; font-variant-numeric: tabular-nums; font-size: var(--text-heading) !important; font-weight: 600 !important; letter-spacing: -0.02em; }
/* Sidebar */
section[data-testid="stSidebar"] { background-color: var(--bg-subtle); border-right: 1px solid var(--border-hairline); }
section[data-testid="stSidebar"] .block-container { padding-top: 1.1rem !important; }
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: var(--text-primary); font-size: var(--text-body); font-weight: 600; letter-spacing: -0.01em; margin-bottom: 0.3rem; }
/* Buttons: Calm Utility Secondary & Modern Steel-Cobalt Primary */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button { min-height: 2.5rem; font-family: var(--font-sans); font-size: var(--text-body); font-weight: 500; border-radius: 8px; border: 1px solid #CBD5E1; background-color: #F1F5F9; color: #0F172A; transition: background-color 160ms cubic-bezier(0.22, 1, 0.36, 1), border-color 160ms cubic-bezier(0.22, 1, 0.36, 1), color 160ms cubic-bezier(0.22, 1, 0.36, 1); }
.stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover { background-color: #E2E8F0; border-color: #94A3B8; color: #0F172A; }
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] { background-color: #E0EEFF !important; border: 1.5px solid #60A5FA !important; color: #1E40AF !important; font-weight: 600 !important; min-height: 2.5rem !important; border-radius: 8px !important; }
.stButton > button[kind="primary"] p, [data-testid="stBaseButton-primary"] p, [data-testid="stBaseButton-primaryFormSubmit"] p { color: #1E40AF !important; font-weight: 600 !important; }
.stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover { background-color: #DBEAFE !important; border-color: #2563EB !important; color: #1E3A8A !important; }
.stButton > button[kind="primary"]:hover p, [data-testid="stBaseButton-primary"]:hover p, [data-testid="stBaseButton-primaryFormSubmit"]:hover p { color: #1E3A8A !important; }
.stButton > button[kind="primary"]:active, .stButton > button[kind="primary"]:focus-visible, [data-testid="stBaseButton-primary"]:active, [data-testid="stBaseButton-primary"]:focus-visible { background-color: #BFDBFE !important; border-color: #2563EB !important; box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.20) !important; }
.stDownloadButton > button { background-color: #FFFFFF; color: #1D4ED8; border-color: #CBD5E1; font-weight: 500; }
.stDownloadButton > button:hover { background-color: #E0EEFF; border-color: #2563EB; color: #1E40AF; }
/* Subtabs */
button[data-baseweb="tab"] { font-family: var(--font-sans) !important; font-size: var(--text-body) !important; font-weight: 500 !important; color: #475569 !important; min-height: 2.5rem; padding: 0.45rem 0.95rem; transition: color 160ms cubic-bezier(0.22, 1, 0.36, 1), border-color 160ms cubic-bezier(0.22, 1, 0.36, 1); }
button[data-baseweb="tab"][aria-selected="true"] { color: #1D4ED8 !important; font-weight: 600 !important; }
/* Sidebar Active Context Panel */
.sb-status-card { background-color: var(--bg-surface); border: 1px solid var(--border-hairline); border-radius: var(--geo-radius); padding: 0.7rem 0.85rem; margin: 0.35rem 0 0.6rem 0; }
.sb-status-title { font-size: var(--text-sm); font-weight: 600; text-transform: none; letter-spacing: -0.01em; color: var(--text-primary); margin-bottom: 0.45rem; padding-bottom: 0.35rem; border-bottom: 1px solid var(--border-hairline); }
.sb-status-grid { display: grid; grid-template-columns: auto 1fr; gap: 0.28rem 0.65rem; align-items: baseline; font-size: var(--text-sm); line-height: 1.4; }
.sb-status-key { color: var(--text-muted); font-weight: 400; white-space: nowrap; }
.sb-status-val { color: var(--text-primary); font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-weight: 600; text-align: right; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.sb-env-badge { display: inline-block; margin-top: 0.5rem; padding: 0.18rem 0.5rem; border-radius: 4px; font-size: var(--text-sm); font-weight: 500; background-color: var(--bg-subtle); color: var(--text-muted); border: 1px solid var(--border-hairline); }
.sb-env-badge-hi { background-color: var(--accent-soft); color: var(--accent-text); border-color: rgba(37, 99, 235, 0.30); }
@media (max-width: 768px) { .block-container { padding-top: 1.5rem !important; padding-left: 0.85rem !important; padding-right: 0.85rem !important; } .geo-header-title { font-size: 1.45rem !important; } .geo-meta-item { padding: 0 0.5rem; } }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { transition: none !important; animation: none !important; } }
div[data-baseweb="select"] input, [data-baseweb="select"] input, [data-testid="stSelectbox"] input, .react-aria-ComboBox input { caret-color: transparent !important; cursor: pointer !important; user-select: none !important; -webkit-user-select: none !important; }
[data-testid="stChatMessage"] [data-testid="stTabs"], [data-testid="stChatMessage"] [data-testid="stVerticalBlock"] { overflow-anchor: none !important; }
[data-testid="stChatMessage"] [data-testid="stTabs"] [role="tabpanel"] { min-height: 510px; }
</style>""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Konstante in prednastavitve (stabilni ključi neodvisni od jezika)
# ---------------------------------------------------------------------------
SLOVENIA_CENTER_LAT: float = 46.1512
SLOVENIA_CENTER_LON: float = 14.9955
SLOVENIA_DEFAULT_ZOOM: int = 8

PHOTON_SEARCH_URL: str = "https://photon.komoot.io/api/"

NOMINATIM_SEARCH_URL: str = "https://nominatim.openstreetmap.org/search"
NOMINATIM_USER_AGENT: str = "DaljinskoZaznavanjeSLO/1.0 (https://github.com/zanlesnik13-cpu/Daljinsko-zaznavanje)"

PLOTLY_VIEWER_HEIGHT: int = 580
PLOTLY_VIEWER_CONFIG: dict[str, Any] = dict(PLOTLY_TOUCH_SAFE_CONFIG)

SLOVENIA_PRESETS: dict[str, dict[str, Any]] = {
    "Ljubljana (Barje/Center)": {
        "lat": 46.0569,
        "lon": 14.5058,
        "radius_m": 2500,
        "desc_key": "preset_ljubljana_desc",
    },
    "Triglav / Bohinjsko jezero": {
        "lat": 46.2830,
        "lon": 13.8580,
        "radius_m": 3500,
        "desc_key": "preset_triglav_desc",
    },
    "Maribor / Pohorje": {
        "lat": 46.5547,
        "lon": 15.6459,
        "radius_m": 3000,
        "desc_key": "preset_maribor_desc",
    },
    "Koper / Sečoveljske soline": {
        "lat": 45.4930,
        "lon": 13.6130,
        "radius_m": 3000,
        "desc_key": "preset_koper_desc",
    },
    "Kras (požarišče)": {
        "lat": 45.8550,
        "lon": 13.6450,
        "radius_m": 4000,
        "desc_key": "preset_kras_desc",
    },
    "Mura / Prekmurje": {
        "lat": 46.6620,
        "lon": 16.1660,
        "radius_m": 3500,
        "desc_key": "preset_mura_desc",
    },
}

SLOVENIA_PLACES_FALLBACK: dict[str, tuple[float, float]] = {
    "Ljubljana": (46.0569, 14.5058),
    "Maribor": (46.5547, 15.6459),
    "Celje": (46.2397, 15.2677),
    "Kranj": (46.2389, 14.3556),
    "Koper": (45.5481, 13.7302),
    "Novo mesto": (45.8040, 15.1689),
    "Nova Gorica": (45.9560, 13.6484),
    "Velenje": (46.3592, 15.1103),
    "Murska Sobota": (46.6625, 16.1664),
    "Ptuj": (46.4201, 15.8702),
    "Bled": (46.3683, 14.1146),
    "Bohinj": (46.2788, 13.8842),
    "Bohinjsko jezero": (46.2830, 13.8580),
    "Triglav": (46.3789, 13.8367),
    "Postojna": (45.7744, 14.2153),
    "Kamnik": (46.2259, 14.6121),
    "Domžale": (46.1377, 14.5937),
    "Škofja Loka": (46.1655, 14.3063),
    "Jesenice": (46.4306, 14.0669),
    "Izola": (45.5369, 13.6619),
    "Piran": (45.5283, 13.5683),
    "Portorož": (45.5143, 13.5921),
    "Slovenj Gradec": (46.5103, 15.0804),
    "Krško": (45.9591, 15.4917),
    "Brežice": (45.9033, 15.5911),
    "Kočevje": (45.6433, 14.8633),
    "Idrija": (46.0028, 14.0306),
    "Tolmin": (46.1830, 13.7332),
    "Bovec": (46.3380, 13.5524),
    "Kranjska Gora": (46.4845, 13.7857),
    "Logarska dolina": (46.3910, 14.6290),
    "Kras": (45.8550, 13.6450),
    "Sečovlje": (45.4930, 13.6130),
    "Sečoveljske soline": (45.4930, 13.6130),
    "Pohorje": (46.5180, 15.4750),
    "Cerknica": (45.7931, 14.3625),
    "Cerkniško jezero": (45.7520, 14.3750),
    "Ribnica": (45.7386, 14.7275),
    "Trbovlje": (46.1550, 15.0533),
    "Zagorje": (46.1318, 14.9969),
    "Zagorje ob Savi": (46.1318, 14.9969),
    "Litija": (46.0586, 14.8225),
    "Grosuplje": (45.9556, 14.6589),
    "Vrhnika": (45.9635, 14.2948),
    "Ajdovščina": (45.8860, 13.9095),
    "Sežana": (45.7092, 13.8733),
    "Radovljica": (46.3444, 14.1744),
    "Ljubljansko barje": (45.9950, 14.4600),
    "Velika planina": (46.2940, 14.6470),
}

SENSOR_KEYS: list[str] = [
    SENSOR_S2,
    SENSOR_LANDSAT,
    SENSOR_S1,
    SENSOR_MODIS_SR,
    SENSOR_MODIS_LST,
]
SENSOR_META: dict[str, dict[str, Any]] = {
    SENSOR_S2: {
        "label_key": "sensor_s2_label",
        "pill_key": "sensor_s2_pill",
        "short_name": "Sentinel-2 L2A",
        "file_prefix": "S2L2A",
        "min_date": date(2015, 6, 23),
        "res_options": [10, 20, 30, 60, 100, 250],
        "default_res": 10,
    },
    SENSOR_LANDSAT: {
        "label_key": "sensor_landsat_label",
        "pill_key": "sensor_landsat_pill",
        "short_name": "Landsat C2 L2",
        "file_prefix": "LandsatC2L2",
        "min_date": date(1984, 1, 1),
        "res_options": [30, 60, 100, 250],
        "default_res": 30,
    },
    SENSOR_S1: {
        "label_key": "sensor_s1_label",
        "pill_key": "sensor_s1_pill",
        "short_name": "Sentinel-1 SAR RTC",
        "file_prefix": "S1RTC",
        "min_date": date(2014, 10, 1),
        "res_options": [10, 20, 30, 60],
        "default_res": 10,
    },
    SENSOR_MODIS_SR: {
        "label_key": "sensor_modis_sr_label",
        "pill_key": "sensor_modis_sr_pill",
        "short_name": "MODIS 09A1 (500 m–1 km)",
        "file_prefix": "MODIS09A1",
        "min_date": MODIS_MIN_DATE,
        "res_options": [500, 1000, 2000],
        "default_res": 500,
    },
    SENSOR_MODIS_LST: {
        "label_key": "sensor_modis_lst_label",
        "pill_key": "sensor_modis_lst_pill",
        "short_name": "MODIS 11A2 LST (1 km)",
        "file_prefix": "MODIS11A2",
        "min_date": MODIS_MIN_DATE,
        "res_options": [1000, 2000],
        "default_res": 1000,
    },
}

CONTINENTAL_POLAR_PRESETS: dict[str, dict[str, Any]] = {
    "greenland": {
        "label_key": "preset_greenland",
        "lat": 72.0,
        "lon": -40.0,
        "radius_m": 550_000,
        "sensor": SENSOR_MODIS_SR,
        "res_m": 1000,
    },
    "antarctica": {
        "label_key": "preset_antarctica",
        "lat": -75.0,
        "lon": -106.0,
        "radius_m": 550_000,
        "sensor": SENSOR_MODIS_SR,
        "res_m": 1000,
    },
    "amazon_rondonia": {
        "label_key": "preset_amazon",
        "lat": -10.5,
        "lon": -62.5,
        "radius_m": 220_000,
        "sensor": SENSOR_MODIS_SR,
        "res_m": 500,
    },
}

BASEMAP_KEYS: list[str] = ["satellite", "topo", "osm"]
BASEMAP_SPECS: dict[str, dict[str, Any]] = {
    "satellite": {
        "label_key": "basemap_satellite",
        "short_label_key": "basemap_satellite_short",
        "tiles": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "attr": "Esri World Imagery",
        "max_zoom": 19,
    },
    "topo": {
        "label_key": "basemap_topo",
        "short_label_key": "basemap_topo_short",
        "tiles": "https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
        "attr": "Map data: © OpenStreetMap contributors, SRTM | Map style: © OpenTopoMap (CC-BY-SA)",
        "max_zoom": 17,
    },
    "osm": {
        "label_key": "basemap_osm",
        "short_label_key": "basemap_osm_short",
        "tiles": "OpenStreetMap",
        "attr": None,
        "max_zoom": 19,
    },
}

LOC_MODE_KEYS: list[str] = ["place", "d96", "wgs84"]
LOC_MODE_I18N: dict[str, str] = {
    "place": "loc_mode_place",
    "d96": "loc_mode_d96",
    "wgs84": "loc_mode_wgs84",
}

AOI_MODE_KEYS: list[str] = ["map", "draw", "manual", "preset", "geojson"]
AOI_MODE_I18N: dict[str, str] = {
    "map": "aoi_mode_map",
    "draw": "aoi_mode_draw",
    "manual": "aoi_mode_manual",
    "preset": "aoi_mode_preset",
    "geojson": "aoi_mode_geojson",
}

CRS_MODE_KEYS: list[str] = ["auto", "d96", "utm"]
CRS_MODE_I18N: dict[str, str] = {
    "auto": "crs_mode_auto",
    "d96": "crs_mode_d96",
    "utm": "crs_mode_utm",
}
CRS_KEYS: list[str] = [CRS_D96TM, CRS_UTM33N]
CRS_I18N: dict[str, str] = {
    CRS_D96TM: "crs_d96_label",
    CRS_UTM33N: "crs_utm_label",
}
CRS_SHORT_I18N: dict[str, str] = {
    CRS_D96TM: "crs_short_d96",
    CRS_UTM33N: "crs_short_utm",
}
CRS_PILL_I18N: dict[str, str] = {
    CRS_D96TM: "crs_pill_d96",
    CRS_UTM33N: "crs_pill_utm",
}

OPTICAL_COMPOSITE_SPECS: dict[str, dict[str, Any]] = {
    "RGB": {
        "bands": ["B04", "B03", "B02"],
        "label_key": "vis_rgb_label",
        "pill_key": "vis_rgb_pill",
        "desc_key": "vis_rgb_desc",
    },
    "NIR": {
        "bands": ["B08", "B04", "B03"],
        "label_key": "vis_nir_label",
        "pill_key": "vis_nir_pill",
        "desc_key": "vis_nir_desc",
    },
    "SWIR": {
        "bands": ["B12", "B08", "B04"],
        "label_key": "vis_swir_label",
        "pill_key": "vis_swir_pill",
        "desc_key": "vis_swir_desc",
    },
}

SAR_VIS_SPECS: dict[str, dict[str, Any]] = {
    "VV": {
        "bands": ["vv"],
        "var_names": ["VV"],
        "label_key": "sar_vis_vv_label",
        "pill_key": "sar_vis_vv_pill",
        "desc_key": "sar_vis_vv_desc",
    },
    "VH": {
        "bands": ["vh"],
        "var_names": ["VH"],
        "label_key": "sar_vis_vh_label",
        "pill_key": "sar_vis_vh_pill",
        "desc_key": "sar_vis_vh_desc",
    },
    "SAR_FC": {
        "bands": ["vv", "vh"],
        "var_names": ["VV", "VH"],
        "label_key": "sar_vis_fc_label",
        "pill_key": "sar_vis_fc_pill",
        "desc_key": "sar_vis_fc_desc",
    },
}

MODIS_LST_VIS_SPECS: dict[str, dict[str, Any]] = {
    "LST_DAY": {
        "bands": ["LST_Day_1km"],
        "var_names": ["LST"],
        "cmap": "turbo",
        "vmin": -10.0,
        "vmax": 45.0,
        "units": "°C",
        "label_key": "modis_lst_day_label",
        "pill_key": "modis_lst_day_pill",
        "desc_key": "modis_lst_day_desc",
    },
    "LST_NIGHT": {
        "bands": ["LST_Night_1km"],
        "var_names": ["LST_Night"],
        "cmap": "inferno",
        "vmin": -20.0,
        "vmax": 30.0,
        "units": "°C",
        "label_key": "modis_lst_night_label",
        "pill_key": "modis_lst_night_pill",
        "desc_key": "modis_lst_night_desc",
    },
    "LST_DELTA": {
        "bands": ["LST_Day_1km", "LST_Night_1km"],
        "var_names": ["LST_Delta"],
        "cmap": "RdBu_r",
        "vmin": -10.0,
        "vmax": 30.0,
        "units": "°C",
        "label_key": "modis_lst_delta_label",
        "pill_key": "modis_lst_delta_pill",
        "desc_key": "modis_lst_delta_desc",
    },
}

INDEX_KEYS: list[str] = ["NDVI", "NDWI", "MNDWI", "NDBI", "NBR", "NDSI"]
SAR_METRIC_KEYS: list[str] = ["VV", "VH", "VV_VH"]

SNOW_GLACIER_PRESETS: dict[str, dict[str, Any]] = {
    "triglav_kanin": {
        "label_key": "snow_preset_triglav",
        "lat": 46.378,
        "lon": 13.836,
        "radius_m": 4000,
    },
    "pasterze": {
        "label_key": "snow_preset_pasterze",
        "lat": 47.086,
        "lon": 12.725,
        "radius_m": 5000,
    },
    "aletsch": {
        "label_key": "snow_preset_aletsch",
        "lat": 46.440,
        "lon": 8.075,
        "radius_m": 7000,
    },
}

SNOW_MASK_DISCRETE_RGBA: dict[int, tuple[int, int, int, int]] = {
    0: (226, 232, 240, 80),    # Kopno / Brez snega (#E2E8F0 subtle)
    1: (14, 165, 233, 235),    # Sneg / Led / Ledenik (#0EA5E9 crisp ice cyan)
    255: (0, 0, 0, 0),         # NoData transparent
}

RELIEF_LAYER_KEYS: list[str] = ["elevation", "slope_deg", "aspect", "hillshade"]
RELIEF_LAYER_I18N: dict[str, str] = {
    "elevation": "relief_layer_elevation",
    "slope_deg": "relief_layer_slope_deg",
    "aspect": "relief_layer_aspect",
    "hillshade": "relief_layer_hillshade",
}
PROFILE_PRESET_KEYS: list[str] = ["w_e", "s_n", "sw_ne", "custom"]
PROFILE_PRESET_I18N: dict[str, str] = {
    "w_e": "profile_preset_we",
    "s_n": "profile_preset_sn",
    "sw_ne": "profile_preset_swne",
    "custom": "profile_preset_custom",
}


def _get_optical_index_keys(sensor: str) -> list[str]:
    """Return all supported optical spectral indices for ``sensor`` (12 for S2 incl. NDRE; 12 for Landsat incl. LST)."""
    return get_supported_indices_for_sensor(sensor)


def _fmt_index_pill(code: str, lang: str) -> str:
    if code == "LST":
        return t("idx_LST_pill", lang=lang)
    if code == "VV_VH":
        return t("sar_VV_VH_pill", lang=lang)
    return code


_INDEX_SELECTBOX_LABELS_SL: dict[str, str] = {
    "RGB": "Naravne barve (RGB)",
    "NIR": "Lažne barve (NIR)",
    "SWIR": "SWIR — Kmetijstvo / Požari",
    "NDVI": "NDVI — Vegetacija (vitalnost rastlinja)",
    "EVI": "EVI — Gosta vegetacija",
    "SAVI": "SAVI — Redka vegetacija / tla",
    "NDMI": "NDMI — Vlažnost vegetacije",
    "NDRE": "NDRE — Klorofil (rdeči rob)",
    "NDWI": "NDWI — Voda",
    "MNDWI": "MNDWI — Voda v mestih",
    "NDSI": "NDSI — Sneg in led",
    "NDBI": "NDBI — Pozidanost",
    "BSI": "BSI — Gola tla",
    "NBR": "NBR — Požarišča",
    "BAI": "BAI — Sveža požarišča",
    "LST": "LST — Temperatura površja [°C]",
    "VV": "VV — SAR odbojnost [dB]",
    "VH": "VH — SAR križna pol. [dB]",
    "VV_VH": "VV/VH — SAR razmerje [dB]",
    "SAR_RGB": "SAR — VV / VH / VV-VH RGB",
}
_INDEX_SELECTBOX_LABELS_EN: dict[str, str] = {
    "RGB": "True Color (RGB)",
    "NIR": "False Color (NIR)",
    "SWIR": "SWIR — Agriculture / Fires",
    "NDVI": "NDVI — Vegetation (Plant Vitality)",
    "EVI": "EVI — Enhanced Vegetation",
    "SAVI": "SAVI — Soil-Adjusted Vegetation",
    "NDMI": "NDMI — Canopy Moisture",
    "NDRE": "NDRE — Red-Edge Chlorophyll",
    "NDWI": "NDWI — Open Water",
    "MNDWI": "MNDWI — Urban Water",
    "NDSI": "NDSI — Snow & Ice",
    "NDBI": "NDBI — Built-Up / Urban",
    "BSI": "BSI — Bare Soil",
    "NBR": "NBR — Burn Ratio",
    "BAI": "BAI — Burned Area",
    "LST": "LST — Land Surface Temp [°C]",
    "VV": "VV — SAR Backscatter [dB]",
    "VH": "VH — SAR Cross-Pol [dB]",
    "VV_VH": "VV/VH — SAR Ratio [dB]",
    "SAR_RGB": "SAR — VV / VH / VV-VH RGB",
}


def _fmt_index_selectbox_opt(code: str, lang: str) -> str:
    """Clean human-readable label for spectral index / layer st.selectbox dropdowns."""
    c_u = str(code or "").strip().upper()
    tbl = _INDEX_SELECTBOX_LABELS_EN if lang == "en" else _INDEX_SELECTBOX_LABELS_SL
    if c_u in tbl:
        return tbl[c_u]
    meta = SPECTRAL_INDICES_META.get(c_u)
    if meta:
        nm = meta.get("name_en" if lang == "en" else "name_sl", c_u)
        return f"{c_u} — {nm}"
    return _fmt_index_pill(str(code), lang)


def _get_ws1_composite_layer_options(sensor: str) -> list[str]:
    """Return clean, deduplicated layer options for Workspace 1 Cloud-Free Mosaic."""
    if sensor == SENSOR_MODIS_LST:
        return ["LST"]
    supported = set(_get_optical_index_keys(sensor))
    return list(
        dict.fromkeys(
            [
                "RGB",
                "NIR",
                *[
                    c
                    for c in ("NDVI", "EVI", "NDWI", "MNDWI", "NDSI", "NDBI", "NBR", "NDMI")
                    if c in supported
                ],
            ]
        )
    )


def _render_index_info_card(
    index_code: str,
    lang: str,
    *,
    active_sensor: str = "sentinel-2-l2a",
) -> None:
    """Render a sleek minimalist info card describing the selected spectral index, formula, and interpretation."""
    meta = SPECTRAL_INDICES_META.get(str(index_code or "").strip().upper())
    if not meta:
        return
    name = meta["name_en"] if lang == "en" else meta["name_sl"]
    desc = meta["short_desc_en"] if lang == "en" else meta["short_desc_sl"]
    interp = meta["interpretation_en"] if lang == "en" else meta["interpretation_sl"]
    formula = meta["formula"]
    f_lbl = t("idx_formula_lbl", lang=lang)
    i_lbl = t("idx_interp_lbl", lang=lang)
    sensor_note = ""
    if meta.get("s2_only") and active_sensor != SENSOR_S2:
        sensor_note = f'<div style="margin-top:5px;font-size:12px;color:#B45309;">{t("idx_s2_only_badge", lang=lang)}</div>'
    elif meta.get("landsat_only") and active_sensor not in (SENSOR_LANDSAT, SENSOR_MODIS_LST):
        sensor_note = f'<div style="margin-top:5px;font-size:12px;color:#B45309;">{t("idx_ls_only_badge", lang=lang)}</div>'

    card_html = (
        '<div style="background:var(--bg-subtle,#ECEFF3);border:1px solid var(--border-hairline,#DDE2E8);'
        'border-left:3px solid var(--accent,#0F4C81);border-radius:6px;padding:10px 14px;margin:6px 0 12px 0;">'
        '<div style="display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:8px;">'
        f'<span style="font-size:0.9375rem;font-weight:600;color:var(--text-primary,#111827);">{meta["code"]}: {name}</span>'
        '<span style="font-size:0.8125rem;font-variant-numeric:tabular-nums;'
        f'background:var(--bg-surface,#FFFFFF);border:1px solid var(--border-hairline,#DDE2E8);color:var(--text-primary,#111827);padding:2px 8px;border-radius:4px;">{f_lbl}: {formula}</span>'
        '</div>'
        f'<div style="font-size:0.9375rem;color:var(--text-primary,#111827);margin-top:4px;line-height:1.5;max-width:68ch;">{desc}</div>'
        f'<div style="font-size:0.8125rem;color:var(--text-muted,#4B5563);margin-top:4px;"><b>{i_lbl}:</b> {interp}</div>'
        f'{sensor_note}'
        '</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)


def _render_all_indices_guide_expander(lang: str) -> None:
    """Render a clean collapsible quick-reference table of all 13 spectral indices."""
    with st.expander(t("idx_guide_expander", lang=lang), expanded=False):
        rows = []
        for code, m in SPECTRAL_INDICES_META.items():
            s_list = tuple(m.get("supported_sensors") or ())
            sens_txt = (
                "Sentinel-2"
                if s_list == ("sentinel-2-l2a",)
                else ("Landsat" if s_list == ("landsat-c2-l2",) else "S2 + Landsat")
            )
            rows.append(
                {
                    "Indeks" if lang == "sl" else "Index": code,
                    "Ime" if lang == "sl" else "Name": m["name_en"] if lang == "en" else m["name_sl"],
                    "Formula": m["formula"],
                    t("idx_best_for_lbl", lang=lang): m["best_for_en"] if lang == "en" else m["best_for_sl"],
                    "Senzor" if lang == "sl" else "Sensor": sens_txt,
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


INTERVAL_KEYS: list[str] = list(TEMPORAL_INTERVAL_KEYS)
SEASON_KEYS: list[str] = list(YEARLY_SEASON_KEYS) + (
    [SEASON_GLACIER_ABLATION] if SEASON_GLACIER_ABLATION not in YEARLY_SEASON_KEYS else []
)


def _safe_float(val: Any, default: float = 0.0) -> float:
    """Convert any optional numeric/string value to float safely without raising on None."""
    if val is None:
        return float(default)
    try:
        out = float(val)
        return out if np.isfinite(out) else float(default)
    except (TypeError, ValueError):
        return float(default)
INTERVAL_I18N: dict[str, str] = {
    INTERVAL_ALL: "interval_all",
    INTERVAL_14D: "interval_14d",
    INTERVAL_MONTHLY: "interval_monthly",
    INTERVAL_SEASONAL: "interval_seasonal",
    INTERVAL_YEARLY: "interval_yearly",
}

VIEWER_MODE_KEYS: list[str] = ["slippy", "plotly"]
VIEWER_MODE_I18N: dict[str, str] = {
    "slippy": "viewer_mode_slippy",
    "plotly": "viewer_mode_plotly",
}

SAR_WATER_DISCRETE_RGBA: dict[int, tuple[int, int, int, int]] = {
    0: (203, 213, 225, 130),   # Kopno / Land (#CBD5E1 semi-transparent)
    1: (3, 105, 161, 240),     # Voda / Poplava (#0369A1 crisp ocean blue)
    255: (0, 0, 0, 0),         # NoData transparent
}

CARTO_FORMAT_KEYS: list[str] = ["A4_LANDSCAPE", "A4_PORTRAIT", "A3_LANDSCAPE", "SQUARE_1_1"]
CARTO_FORMAT_I18N: dict[str, str] = {
    "A4_LANDSCAPE": "carto_fmt_a4_land",
    "A4_PORTRAIT": "carto_fmt_a4_port",
    "A3_LANDSCAPE": "carto_fmt_a3_land",
    "SQUARE_1_1": "carto_fmt_square",
}
CARTO_THEME_KEYS: list[str] = ["classic_light", "minimal_white", "dark_technical"]
CARTO_THEME_I18N: dict[str, str] = {
    "classic_light": "carto_theme_classic",
    "minimal_white": "carto_theme_minimal",
    "dark_technical": "carto_theme_dark",
}
CARTO_TITLE_POS_KEYS: list[str] = ["top_left", "top_center", "inside_top_left", "inside_top_center", "none"]
CARTO_TITLE_POS_I18N: dict[str, str] = {
    "top_left": "carto_tpos_top_left",
    "top_center": "carto_tpos_top_center",
    "inside_top_left": "carto_tpos_in_tl",
    "inside_top_center": "carto_tpos_in_tc",
    "none": "carto_tpos_none",
}
CARTO_NOTE_POS_KEYS: list[str] = ["bottom_left", "bottom_right", "below_legend", "none"]
CARTO_NOTE_POS_I18N: dict[str, str] = {
    "bottom_left": "carto_npos_bl",
    "bottom_right": "carto_npos_br",
    "below_legend": "carto_npos_leg",
    "none": "carto_npos_none",
}
CARTO_CORNER_KEYS: list[str] = ["top_right", "top_left", "bottom_right", "bottom_left"]
CARTO_CORNER_I18N: dict[str, str] = {
    "top_right": "carto_pos_tr",
    "top_left": "carto_pos_tl",
    "bottom_right": "carto_pos_br",
    "bottom_left": "carto_pos_bl",
}
CARTO_NORTH_STYLE_KEYS: list[str] = [
    "classic_compass",
    "geodetic_star",
    "compass_rose",
    "minimal_arrow",
    "circle_arrow",
    "topographic_dtk",
]
CARTO_NORTH_STYLE_I18N: dict[str, str] = {
    "classic_compass": "carto_nstyle_classic",
    "geodetic_star": "carto_nstyle_star",
    "compass_rose": "carto_nstyle_rose",
    "minimal_arrow": "carto_nstyle_minimal",
    "circle_arrow": "carto_nstyle_circle",
    "topographic_dtk": "carto_nstyle_dtk",
}
CARTO_NORTH_SIZE_KEYS: list[str] = ["small", "medium", "large"]
CARTO_NORTH_SIZE_I18N: dict[str, str] = {
    "small": "carto_nsize_small",
    "medium": "carto_nsize_medium",
    "large": "carto_nsize_large",
}
CARTO_SCALE_STYLE_KEYS: list[str] = [
    "alternating_bar",
    "double_subdivided",
    "simple_line",
    "topo_open",
]
CARTO_SCALE_STYLE_I18N: dict[str, str] = {
    "alternating_bar": "carto_sstyle_alt",
    "double_subdivided": "carto_sstyle_double",
    "simple_line": "carto_sstyle_line",
    "topo_open": "carto_sstyle_topo",
}
CARTO_FRAME_STYLE_KEYS: list[str] = ["simple_thin", "double_geodetic", "none"]
CARTO_FRAME_STYLE_I18N: dict[str, str] = {
    "simple_thin": "carto_fstyle_simple",
    "double_geodetic": "carto_fstyle_double",
    "none": "carto_fstyle_none",
}
CARTO_FONT_FAMILY_KEYS: list[str] = ["IBM Plex Sans", "DejaVu Serif", "DejaVu Sans"]
CARTO_LEGEND_POS_KEYS: list[str] = [
    "right_panel",
    "bottom_panel",
    "inside_bottom_right",
    "inside_top_right",
    "inside_bottom_left",
]
CARTO_LEGEND_POS_I18N: dict[str, str] = {
    "right_panel": "carto_lpos_right",
    "bottom_panel": "carto_lpos_bottom",
    "inside_bottom_right": "carto_lpos_in_br",
    "inside_top_right": "carto_lpos_in_tr",
    "inside_bottom_left": "carto_lpos_in_bl",
}
CARTO_INSET_POS_KEYS: list[str] = [
    "right_panel_bottom",
    "bottom_right",
    "top_right",
    "bottom_left",
    "top_left",
]
CARTO_INSET_POS_I18N: dict[str, str] = {
    "right_panel_bottom": "carto_ipos_right_bot",
    "bottom_right": "carto_pos_br",
    "top_right": "carto_pos_tr",
    "bottom_left": "carto_pos_bl",
    "top_left": "carto_pos_tl",
}
CARTO_GRID_OPTIONS: list[int] = [0, 250, 500, 1000, 2000, 5000]  # 0 = Auto
CARTO_GRID_TYPE_KEYS: list[str] = ["lines", "crosses", "ticks_only"]
CARTO_GRID_TYPE_I18N: dict[str, str] = {
    "lines": "carto_gtype_lines",
    "crosses": "carto_gtype_crosses",
    "ticks_only": "carto_gtype_ticks",
}
CARTO_GRID_STYLE_KEYS: list[str] = ["light", "dark", "teal"]
CARTO_GRID_STYLE_I18N: dict[str, str] = {
    "light": "carto_grid_light",
    "dark": "carto_grid_dark",
    "teal": "carto_grid_teal",
}
CARTO_AOI_COLOR_KEYS: list[str] = ["#0F766E", "#DC2626", "#FFFFFF", "#000000"]
CARTO_AOI_COLOR_I18N: dict[str, str] = {
    "#0F766E": "carto_aoi_col_teal",
    "#DC2626": "carto_aoi_col_red",
    "#FFFFFF": "carto_aoi_col_white",
    "#000000": "carto_aoi_col_black",
}

DISASTER_TYPE_KEYS: list[str] = list(DISASTER_TYPES)
DISASTER_TYPE_I18N: dict[str, str] = {
    DISASTER_FLOOD: "dis_type_flood",
    DISASTER_WILDFIRE: "dis_type_wildfire",
    DISASTER_FOREST: "dis_type_forest",
}
DISASTER_PRESET_KEYS: list[str] = list(SLOVENIA_CASE_STUDIES.keys())

WORKSPACE_KEYS: list[str] = [
    "ws_explore",
    "ws_temporal",
    "ws_geo",
    "ws_gnss",
    "ws_ai",
]
WS1_AOI_MODE_KEYS: list[str] = ["map", "draw", "preset", "geojson"]
WS1_AOI_MODE_I18N: dict[str, str] = {
    "map": "ws1_aoi_mode_map",
    "draw": "ws1_aoi_mode_draw",
    "preset": "ws1_aoi_mode_preset",
    "geojson": "ws1_aoi_mode_geojson",
}
YEARLY_SEASON_I18N: dict[str, str] = {
    "summer": "season_summer",
    "spring": "season_spring",
    "autumn": "season_autumn",
    "winter": "season_winter",
    "all_year": "season_all_year",
}


# ---------------------------------------------------------------------------
# Pomožne funkcije: stanje seje, sinhronizacija senzorja/datumov, iskanje STAC
# ---------------------------------------------------------------------------
def _init_session_state() -> None:
    """Inicializira spremenljivke seje."""
    today = date.today()
    default_start = today - timedelta(days=60)
    default_ts_start = today - timedelta(days=180)
    defaults: dict[str, Any] = {
        "lang": "sl",
        "active_workspace": "ws_explore",
        "pending_workspace": None,
        "active_location_label": "Ljubljana",
        "uploaded_geojson_aoi": None,
        "uploaded_geojson_name": None,
        "selected_sensor": SENSOR_S2,
        "active_sensor": SENSOR_S2,
        "sidebar_sensor_select": SENSOR_S2,
        "main_bar_sensor_select": SENSOR_S2,
        "tab3_sensor_select": SENSOR_S2,
        "search_start_date": default_start,
        "search_end_date": today,
        "sidebar_start_date": default_start,
        "sidebar_end_date": today,
        "_ws2_saved_start_date": default_ts_start,
        "_ws2_saved_end_date": today,
        "search_max_cloud": 20,
        "sidebar_max_cloud": 20,
        "tab3_max_cloud": 20,
        "exclude_l7_slc_off": True,
        "sidebar_l7_slc_exclude": True,
        "tab3_l7_slc_exclude": True,
        "exclude_partial_swaths": True,
        "sidebar_exclude_partial": True,
        "tab3_exclude_partial": True,
        "temporal_interval": INTERVAL_ALL,
        "sidebar_interval_select": INTERVAL_ALL,
        "tab3_interval_select": INTERVAL_ALL,
        "yearly_target_season": SEASON_SUMMER,
        "sidebar_yearly_season": SEASON_SUMMER,
        "tab3_yearly_season": SEASON_SUMMER,
        "expand_pan_buffer": True,
        "sidebar_expand_pan_buffer": True,
        "map_basemap": "satellite",
        "loc_search_mode": "place",
        "sidebar_aoi_mode": "map",
        "pending_aoi_mode": None,
        "pending_reset_scene_widgets": False,
        "map_jump_version": 0,
        "_map_recenter_needed": True,
        "aoi_camera_epoch": 1,
        "aoi_camera_zoom_override": None,
        "gnss_camera_epoch": 1,
        "_last_rendered_map_key": None,
        "map_lat": SLOVENIA_CENTER_LAT,
        "map_lon": SLOVENIA_CENTER_LON,
        "map_zoom": 10,
        "live_map_zoom": 10,
        "map_radius_m": 2000,
        "last_processed_click": None,
        "geocoded_place_msg": None,
        "drawn_polygon_4326": None,
        "draw_map_version": 0,
        "stac_items": [],
        "stac_summary_df": pd.DataFrame(),
        "stac_raw_summary_df": pd.DataFrame(),
        "stac_raw_items_by_date": {},
        "search_performed": False,
        "search_sensor": SENSOR_S2,
        "search_bbox_4326": None,
        "search_bbox_3794": None,
        "search_polygon_4326": None,
        "search_area_km2": None,
        # Tab 1 state
        "loaded_scene_ds": None,
        "loaded_scene_display_ds": None,
        "loaded_scene_overlay_cache": None,
        "loaded_scene_meta": None,
        "loaded_tif_bytes": None,
        "loaded_tif_filename": None,
        # Tab 2 state (optical, cloud-free composite & SAR)
        "tab2_index_da": None,
        "tab2_index_display_da": None,
        "tab2_index_overlay_cache": None,
        "tab2_index_stats": None,
        "tab2_index_meta": None,
        "tab2_tif_bytes": None,
        "tab2_tif_filename": None,
        "tab2_snow_mask_da": None,
        "tab2_snow_display_da": None,
        "tab2_snow_stats": None,
        "tab2_snow_tif_bytes": None,
        "tab2_snow_tif_filename": None,
        "tab2_relief_data": None,
        "tab2_relief_sent_to_carto": False,
        "sidebar_crs_mode": "auto",
        "tab2_comp_obj": None,
        "tab2_comp_meta": None,
        "tab2_comp_tif_bytes": None,
        "tab2_comp_tif_filename": None,
        "tab2_sar_ds": None,
        "tab2_sar_display_ds": None,
        "tab2_sar_meta": None,
        "tab2_sig_ds": None,
        "tab2_sig_meta": None,
        "tab2_lc_df": None,
        "tab2_lc_meta": None,
        "tab2_lc_tif_bytes": None,
        "tab2_lc_tif_filename": None,
        # Tab 3 state
        "tab3_ts_df": None,
        "tab3_ts_meta": None,
        "tab3_change_t1": None,
        "tab3_change_t2": None,
        "tab3_change_diff": None,
        "tab3_change_meta": None,
        "tab3_change_tif_bytes": None,
        "tab3_change_tif_filename": None,
        "tab3_swipe_png_t1": None,
        "tab3_swipe_png_t2": None,
        "tab3_comp_result": None,
        "tab3_timelapse_data": None,
        # Tab 4 Cartography / Print Layout state
        "tab4_carto_result": None,
        "tab4_carto_meta": None,
        "tab4_layout_config": merge_layout_config(),
        "tab4_last_render_sig": None,
        "tab4_pending_preset": None,
        "tab4_pending_layout_overrides": None,
        "tab4_custom_symbol_bytes": None,
        "tab4_custom_symbol_name": "",
        "tab4_gee_raster_cache": None,
        "tab4_ai_style_msg": None,
        # Tab 5 Natural Disaster Assessment state
        "tab5_disaster_result": None,
        "tab5_last_preset": "custom",
        "tab5_sent_to_carto": False,
        # Tab 6 AI EO Assistant (Conversational Gemini Agent) state
        "tab6_ai_result": None,
        "tab6_sent_to_carto": False,
        "tab6_gemini_key": "",
        "tab6_query_input": "",
        "gemini_model": DEFAULT_GEMINI_MODEL,
        "active_gemini_model": DEFAULT_GEMINI_MODEL,
        "gemini_custom_model": "",
        "gemini_discovered_models": [],
        "gemini_active_live_model": None,
        "ai_chat_messages": [],
        "ai_chat_results": {},
        "ai_chat_threads": [],
        "ai_active_thread_id": None,
        "_ai_threads_loaded_for": "__uninitialized__",
        "_ai_thread_runtime_cache": {},
        "ws5_show_history_panel": True,
        "ai_last_analysis_context": None,
        "ai_pending_chat_prompt": None,
        "ai_pending_rerun_turn": None,
        "ai_editing_turn_idx": None,
        "ai_show_all_turns": False,
        "ai_api_verify_result": None,
        "ai_last_map_layout": None,
        # Tab 7 GNSS Mission Planning state
        "tab7_gnss_result": None,
        # Resolution guard
        "last_rec_res_key": None,
        "selected_resolution": 10,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _clear_loaded_products() -> None:
    """Sprosti vse naložene rastre iz seje (zaščita 1 GB RAM pri menjavi AOI/senzorja)."""
    for key in (
        "loaded_scene_ds",
        "loaded_scene_display_ds",
        "loaded_scene_overlay_cache",
        "loaded_scene_meta",
        "loaded_tif_bytes",
        "loaded_tif_filename",
        "tab2_index_da",
        "tab2_index_display_da",
        "tab2_index_overlay_cache",
        "tab2_index_stats",
        "tab2_index_meta",
        "tab2_tif_bytes",
        "tab2_tif_filename",
        "tab2_snow_mask_da",
        "tab2_snow_display_da",
        "tab2_snow_stats",
        "tab2_snow_tif_bytes",
        "tab2_snow_tif_filename",
        "tab2_relief_data",
        "tab2_comp_obj",
        "tab2_comp_meta",
        "tab2_comp_tif_bytes",
        "tab2_comp_tif_filename",
        "tab2_sar_ds",
        "tab2_sar_display_ds",
        "tab2_sar_meta",
        "tab2_sig_ds",
        "tab2_sig_meta",
        "tab2_lc_df",
        "tab2_lc_meta",
        "tab2_lc_tif_bytes",
        "tab2_lc_tif_filename",
        "tab3_ts_df",
        "tab3_ts_meta",
        "tab3_change_t1",
        "tab3_change_t2",
        "tab3_change_diff",
        "tab3_change_meta",
        "tab3_change_tif_bytes",
        "tab3_change_tif_filename",
        "tab3_swipe_png_t1",
        "tab3_swipe_png_t2",
        "tab3_comp_result",
        "tab3_timelapse_data",
        "tab4_carto_result",
        "tab4_carto_meta",
        "tab5_disaster_result",
    ):
        st.session_state[key] = None
    gc.collect()


def _decode_data_uri_to_rgba(uri: str | None) -> np.ndarray | None:
    """Decode a ``data:image/png;base64,...`` overlay URI into an ``(H, W, 4)`` uint8 RGBA array."""
    if not uri or not isinstance(uri, str):
        return None
    try:
        import io
        from PIL import Image

        b64_part = uri.split(",", 1)[1] if "," in uri else uri
        raw = base64.b64decode(b64_part)
        with Image.open(io.BytesIO(raw)) as im:
            return np.asarray(im.convert("RGBA"), dtype=np.uint8)
    except Exception:
        return None


def _bbox_4326_to_metric_extent(bbox_4326: Sequence[float] | None, target_crs: str) -> tuple[float, float, float, float] | None:
    """Project WGS84 ``[west, south, east, north]`` into metric ``(min_e, max_e, min_n, max_n)``."""
    if not bbox_4326 or len(bbox_4326) != 4:
        return None
    try:
        from pyproj import Transformer

        w, s, e, n = [float(v) for v in bbox_4326]
        tr = Transformer.from_crs("EPSG:4326", str(target_crs), always_xy=True)
        xs, ys = tr.transform([w, e, w, e], [s, s, n, n])
        return (float(min(xs)), float(max(xs)), float(min(ys)), float(max(ys)))
    except Exception:
        return None


def _build_ai_custom_carto_layer(
    ai_res: dict[str, Any],
    choice_code: str,
    *,
    result_id: str,
    lang: str = "sl",
) -> dict[str, Any] | None:
    """Build a ready-to-print 300 DPI Kartografija source dict from the exact active AI Assistant layer."""
    if not isinstance(ai_res, dict):
        return None
    plan = ai_res.get("plan") or {}
    ai_crs = str(ai_res.get("crs") or CRS_D96TM)
    raw_place = str(ai_res.get("resolved_place") or plan.get("place_name") or "AOI").strip()
    if _has_non_latin_script(raw_place):
        raw_place = str(plan.get("place_name") or "").strip()
        if not raw_place or _has_non_latin_script(raw_place):
            lat_v = ai_res.get("lat")
            lon_v = ai_res.get("lon")
            raw_place = f"{float(lat_v):.4f}°, {float(lon_v):.4f}°" if (lat_v is not None and lon_v is not None) else "AOI"

    frames_list: list[dict[str, Any]] = sorted(
        [f for f in (ai_res.get("frames") or []) if isinstance(f, dict)],
        key=lambda f: str(f.get("date") or ""),
    )
    idx_code = str(plan.get("index_name") or "NDVI").upper()
    idx_spec = SPECTRAL_INDICES.get(idx_code, SPECTRAL_INDICES["NDVI"])
    n_fr = len(frames_list)

    # Resolve currently viewed t1, t2, and layer mode from live widget state
    def_t1 = int(ai_res.get("default_t1_index", 0)) if n_fr else 0
    if n_fr >= 2 and def_t1 >= n_fr - 1:
        def_t1 = 0
    idx_l = int(st.session_state.get(f"ai_mf_left_idx_{result_id}", def_t1)) if n_fr else 0
    idx_r = int(st.session_state.get(f"ai_mf_right_idx_{result_id}", max(0, n_fr - 1))) if n_fr else 0
    idx_l = max(0, min(idx_l, max(0, n_fr - 1)))
    idx_r = max(0, min(idx_r, max(0, n_fr - 1)))
    sw_mode = str(st.session_state.get(f"ai_chat_ts_sw_mode_{result_id}", "rgb") or "rgb")

    bbox_4326 = ai_res.get("bbox_4326")
    if not bbox_4326 and n_fr:
        b_fr = frames_list[idx_r].get("bounds_4326")
        if isinstance(b_fr, list) and len(b_fr) == 2:
            bbox_4326 = [float(b_fr[0][1]), float(b_fr[0][0]), float(b_fr[1][1]), float(b_fr[1][0])]

    extent_m = _bbox_4326_to_metric_extent(bbox_4326, ai_crs)
    res_m = float(ai_res.get("actual_resolution_m") or plan.get("resolution_m") or 20.0)
    prefix_lbl = "🤖 Iz AI pomočnika:" if lang == "sl" else "🤖 From AI Assistant:"

    # Helper to construct RGBA layer dict from a frame + layer type
    def _from_frame(fr: dict[str, Any], mode: str) -> dict[str, Any] | None:
        dt_s = str(fr.get("date") or "")
        plat_s = str(fr.get("platform") or fr.get("sensor_family") or "Satellite").strip()
        fr_res = float(fr.get("resolution_m") or res_m)
        fr_bnds = fr.get("bounds_4326")
        fr_bbox = (
            [float(fr_bnds[0][1]), float(fr_bnds[0][0]), float(fr_bnds[1][1]), float(fr_bnds[1][0])]
            if (isinstance(fr_bnds, list) and len(fr_bnds) == 2)
            else bbox_4326
        )
        fr_ext = _bbox_4326_to_metric_extent(fr_bbox, ai_crs) or extent_m

        if mode == "rgb":
            uri = fr.get("rgb_overlay_uri") or fr.get("index_overlay_uri")
            rgba = _decode_data_uri_to_rgba(uri)
            if rgba is None:
                return None
            return {
                "id": "karto_custom_ai_layer",
                "label": f"{prefix_lbl} {plat_s} RGB ({dt_s}) — {raw_place}",
                "pre_styled_rgba": rgba,
                "extent_m": fr_ext,
                "raster": None,
                "crs": ai_crs,
                "is_rgb": True,
                "bands": ["B04", "B03", "B02"],
                "use_percentile_stretch": False,
                "gamma": 1.0,
                "cmap_name": "Greys_r",
                "vmin": 0.0,
                "vmax": 1.0,
                "discrete_items": None,
                "legend_title": f"{plat_s} RGB",
                "legend_units": "",
                "stats_summary": [
                    ("Senzor" if lang == "sl" else "Sensor", plat_s),
                    ("Datum" if lang == "sl" else "Date", dt_s),
                    ("Ločljivost" if lang == "sl" else "Resolution", f"{int(round(fr_res))} m"),
                ],
                "default_title": f"{plat_s} RGB — {raw_place}",
                "default_subtitle": f"{dt_s} | {format_crs_label(ai_crs, short=True)}",
                "sensor_label": plat_s,
                "date_label": dt_s,
                "resolution_m": fr_res,
                "tif_bytes": ai_res.get("tif_bytes"),
                "tif_filename": ai_res.get("tif_filename") or f"AI_{plat_s}_RGB_{dt_s}.tif".replace(" ", "_"),
                "file_stem": f"AI_{plat_s}_RGB_{dt_s}".replace(" ", "_"),
                "aoi_bbox_4326": fr_bbox,
                "aoi_polygon_4326": None,
            }

        # Spectral index or complementary layer
        layer_code = idx_code if mode == "index" else str(mode).upper()
        l_spec = SPECTRAL_INDICES.get(layer_code, idx_spec)
        uri = (
            fr.get("index_overlay_uri")
            if mode == "index"
            else (fr.get("extra_overlays") or {}).get(mode) or fr.get("index_overlay_uri")
        )
        rgba = _decode_data_uri_to_rgba(uri)
        if rgba is None:
            return None
        is_swir_rgb = layer_code == "SWIR"
        return {
            "id": "karto_custom_ai_layer",
            "label": f"{prefix_lbl} {plat_s} {layer_code} ({dt_s}) — {raw_place}",
            "pre_styled_rgba": rgba,
            "extent_m": fr_ext,
            "raster": None,
            "crs": ai_crs,
            "is_rgb": is_swir_rgb,
            "bands": ["B12", "B08", "B04"] if is_swir_rgb else None,
            "use_percentile_stretch": False,
            "gamma": 1.0,
            "cmap_name": str(l_spec.get("cmap", "RdYlGn")),
            "vmin": float(l_spec.get("vmin", -1.0)),
            "vmax": float(l_spec.get("vmax", 1.0)),
            "discrete_items": None,
            "legend_title": f"{layer_code} ({plat_s})" if not is_swir_rgb else f"{plat_s} SWIR",
            "legend_units": "",
            "stats_summary": [
                ("Indeks" if lang == "sl" else "Index", layer_code),
                ("Datum" if lang == "sl" else "Date", dt_s),
                ("Senzor" if lang == "sl" else "Sensor", plat_s),
            ],
            "default_title": f"{layer_code} — {raw_place}",
            "default_subtitle": f"{plat_s} | {dt_s} | {format_crs_label(ai_crs, short=True)}",
            "sensor_label": plat_s,
            "date_label": dt_s,
            "resolution_m": fr_res,
            "tif_bytes": ai_res.get("tif_bytes"),
            "tif_filename": ai_res.get("tif_filename") or f"AI_{layer_code}_{dt_s}.tif".replace(" ", "_"),
            "file_stem": f"AI_{layer_code}_{dt_s}".replace(" ", "_"),
            "aoi_bbox_4326": fr_bbox,
            "aoi_polygon_4326": None,
        }

    if choice_code == "delta":
        diff_da = ai_res.get("diff_da")
        d1_s = frames_list[idx_l]["date"] if n_fr else str(plan.get("start_date") or "")
        d2_s = frames_list[idx_r]["date"] if n_fr else str(plan.get("end_date") or "")
        d_cmap = str(ai_res.get("delta_cmap") or "RdBu")
        d_vmin = float(ai_res.get("delta_vmin", -0.5))
        d_vmax = float(ai_res.get("delta_vmax", 0.5))
        rgba_d = None if diff_da is not None else _decode_data_uri_to_rgba(ai_res.get("delta_overlay_uri"))
        if diff_da is None and rgba_d is None:
            return _from_frame(frames_list[idx_r], "index") if n_fr else None
        return {
            "id": "karto_custom_ai_layer",
            "label": f"{prefix_lbl} Δ {idx_code} ({d1_s[:4]} → {d2_s[:4]}) — {raw_place}",
            "pre_styled_rgba": rgba_d,
            "extent_m": extent_m,
            "raster": diff_da,
            "crs": ai_crs,
            "is_rgb": False,
            "bands": None,
            "use_percentile_stretch": False,
            "gamma": 1.0,
            "cmap_name": d_cmap,
            "vmin": d_vmin,
            "vmax": d_vmax,
            "discrete_items": None,
            "legend_title": f"Δ {idx_code} ({d1_s[:4]} → {d2_s[:4]})",
            "legend_units": "",
            "stats_summary": [
                ("Obdobje" if lang == "sl" else "Period", f"{d1_s} → {d2_s}"),
                ("Indeks" if lang == "sl" else "Index", f"Δ {idx_code}"),
            ],
            "default_title": f"Karta sprememb Δ {idx_code} — {raw_place}" if lang == "sl" else f"Change Map Δ {idx_code} — {raw_place}",
            "default_subtitle": f"{d1_s} → {d2_s} | {format_crs_label(ai_crs, short=True)}",
            "sensor_label": str(ai_res.get("used_sensors_label") or plan.get("sensor") or "Satellite"),
            "date_label": f"{d1_s} → {d2_s}",
            "resolution_m": res_m,
            "tif_bytes": ai_res.get("tif_bytes"),
            "tif_filename": ai_res.get("tif_filename") or f"AI_Delta_{idx_code}_{d1_s}_{d2_s}.tif",
            "file_stem": f"AI_Delta_{idx_code}_{d1_s}_{d2_s}".replace(" ", "_"),
            "aoi_bbox_4326": bbox_4326,
            "aoi_polygon_4326": None,
        }

    if n_fr:
        if choice_code == "t1_rgb":
            return _from_frame(frames_list[idx_l], "rgb")
        if choice_code == "t2_rgb":
            return _from_frame(frames_list[idx_r], "rgb")
        if choice_code == "t2_index":
            return _from_frame(frames_list[idx_r], "index")
        # "current": match user's exact active comparison layer (RGB / index / extra) on t2
        return _from_frame(frames_list[idx_r], sw_mode)

    # Fallback to diff_da if no frames list
    if ai_res.get("diff_da") is not None:
        return _build_ai_custom_carto_layer(ai_res, "delta", result_id=result_id, lang=lang)
    return None


def _compute_modis_lst_stats_and_range(
    da: xr.DataArray | np.ndarray,
    vis_code: str = "LST_DAY",
) -> dict[str, float]:
    """Compute min/mean/max °C, valid pixel %, and display [vmin, vmax] for a MODIS 11A2 LST raster."""
    spec = MODIS_LST_VIS_SPECS.get(str(vis_code), MODIS_LST_VIS_SPECS["LST_DAY"])
    arr = np.asarray(da.values if hasattr(da, "values") else da, dtype=np.float32)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return {
            "min_c": float("nan"),
            "mean_c": float("nan"),
            "max_c": float("nan"),
            "valid_pct": 0.0,
            "vmin": float(spec["vmin"]),
            "vmax": float(spec["vmax"]),
        }
    p2, p98 = np.percentile(fin, [2.0, 98.0])
    vmin_u = float(math.floor(float(p2)))
    vmax_u = float(math.ceil(float(p98)))
    if vmax_u - vmin_u < 4.0:
        mid = 0.5 * (vmin_u + vmax_u)
        vmin_u = round(mid - 2.0, 1)
        vmax_u = round(mid + 2.0, 1)
    return {
        "min_c": round(float(np.min(fin)), 1),
        "mean_c": round(float(np.mean(fin)), 1),
        "max_c": round(float(np.max(fin)), 1),
        "valid_pct": round(100.0 * float(fin.size) / float(max(arr.size, 1)), 1),
        "vmin": vmin_u,
        "vmax": vmax_u,
    }


def _collect_carto_sources(lang: str) -> list[dict[str, Any]]:
    """Samodejno odkrije vse trenutno naložene/izračunane rastre iz Zavihkov 1–3 za izdelavo karte."""
    sources: list[dict[str, Any]] = []

    # 0. Explicit active layer sent directly from AI Assistant ("Pošlji v izdelavo karte")
    custom_ai_layer = st.session_state.get("karto_custom_ai_layer")
    if isinstance(custom_ai_layer, dict) and (
        custom_ai_layer.get("pre_styled_rgba") is not None
        or custom_ai_layer.get("raster") is not None
        or custom_ai_layer.get("is_lazy_gee")
    ):
        sources.append(custom_ai_layer)

    # 1. Tab 1: Loaded satellite scene (RGB / NIR / SWIR / SAR VV / VH / SAR_FC / MODIS LST °C)
    ds_t1 = st.session_state.get("loaded_scene_ds")
    meta_t1 = st.session_state.get("loaded_scene_meta")
    if ds_t1 is not None and isinstance(meta_t1, dict):
        vis_code = str(meta_t1.get("vis_code", "RGB"))
        is_sar = meta_t1.get("sensor") == SENSOR_S1
        is_modis_lst = meta_t1.get("sensor") == SENSOR_MODIS_LST
        bands_t1 = list(meta_t1.get("bands", []))
        if is_sar and vis_code in SAR_VIS_SPECS:
            vis_label = t(SAR_VIS_SPECS[vis_code]["pill_key"], lang=lang)
        elif is_modis_lst and vis_code in MODIS_LST_VIS_SPECS:
            vis_label = t(MODIS_LST_VIS_SPECS[vis_code]["pill_key"], lang=lang)
        else:
            vis_label = t(OPTICAL_COMPOSITE_SPECS.get(vis_code, OPTICAL_COMPOSITE_SPECS["RGB"])["pill_key"], lang=lang)

        if is_modis_lst:
            lst_spec = MODIS_LST_VIS_SPECS.get(vis_code, MODIS_LST_VIS_SPECS["LST_DAY"])
            var_k = bands_t1[0] if (bands_t1 and bands_t1[0] in ds_t1.data_vars) else next(iter(ds_t1.data_vars))
            da_lst_c = ds_t1[var_k]
            lst_st = meta_t1.get("lst_stats") or _compute_modis_lst_stats_and_range(da_lst_c, vis_code)
            use_pct_t1 = bool(st.session_state.get("tab1_stretch", True))
            vmin_lst = float(lst_st["vmin"]) if use_pct_t1 else float(lst_spec["vmin"])
            vmax_lst = float(lst_st["vmax"]) if use_pct_t1 else float(lst_spec["vmax"])
            stats_rows_t1: list[tuple[str, str]] = [
                (t("col_tile", lang=lang), str(meta_t1.get("mgrs_tile", ""))),
            ]
            if math.isfinite(float(lst_st.get("mean_c", float("nan")))):
                stats_rows_t1.extend(
                    [
                        ("Min", f"{lst_st['min_c']:.1f} °C"),
                        ("Povprečje" if lang == "sl" else "Mean", f"{lst_st['mean_c']:.1f} °C"),
                        ("Max", f"{lst_st['max_c']:.1f} °C"),
                    ]
                )
            sources.append(
                {
                    "id": "tab1_scene",
                    "label": t(
                        "carto_layer_tab1",
                        lang=lang,
                        sensor=meta_t1.get("sensor_name", "MODIS LST"),
                        vis=vis_label,
                        date=meta_t1.get("date_str", ""),
                    ),
                    "raster": da_lst_c,
                    "crs": meta_t1.get("crs", CRS_D96TM),
                    "is_rgb": False,
                    "bands": [var_k],
                    "use_percentile_stretch": False,
                    "gamma": 1.0,
                    "cmap_name": str(lst_spec["cmap"]),
                    "vmin": vmin_lst,
                    "vmax": vmax_lst,
                    "discrete_items": None,
                    "legend_title": vis_label,
                    "legend_units": "°C",
                    "stats_summary": stats_rows_t1,
                    "default_title": f"{meta_t1.get('sensor_name', 'MODIS 11A2 LST')} — {vis_label}",
                    "default_subtitle": f"{meta_t1.get('date_str', '')} | {meta_t1.get('mgrs_tile', '')}",
                    "sensor_label": str(meta_t1.get("sensor_name", "MODIS 11A2 LST (1 km)")),
                    "date_label": str(meta_t1.get("date_str", "")),
                    "resolution_m": float(meta_t1.get("resolution_m", 1000.0)),
                    "tif_bytes": st.session_state.get("loaded_tif_bytes"),
                    "tif_filename": st.session_state.get("loaded_tif_filename") or "modis_lst.tif",
                    "file_stem": f"{meta_t1.get('sensor', 'modis')}_{vis_code}_{meta_t1.get('date_str', 'map')}",
                }
            )
        else:
            is_rgb_t1 = (not is_sar) or (vis_code == "SAR_FC") or (len(bands_t1) >= 2 and set(bands_t1) == {"VV", "VH"})
            sar_spec = SAR_METRICS.get(vis_code, SAR_METRICS["VV"]) if (is_sar and not is_rgb_t1) else None
            sources.append(
                {
                    "id": "tab1_scene",
                    "label": t(
                        "carto_layer_tab1",
                        lang=lang,
                        sensor=meta_t1.get("sensor_name", "Satellite"),
                        vis=vis_label,
                        date=meta_t1.get("date_str", ""),
                    ),
                    "raster": ds_t1,
                    "crs": meta_t1.get("crs", CRS_D96TM),
                    "is_rgb": is_rgb_t1,
                    "bands": bands_t1,
                    "use_percentile_stretch": bool(st.session_state.get("tab1_stretch", True)),
                    "gamma": float(st.session_state.get("tab1_gamma", 1.0)),
                    "cmap_name": sar_spec["cmap"] if sar_spec else "Greys_r",
                    "vmin": float(sar_spec["vmin"]) if sar_spec else -22.0,
                    "vmax": float(sar_spec["vmax"]) if sar_spec else -2.0,
                    "discrete_items": None,
                    "legend_title": vis_label,
                    "legend_units": sar_spec["units"] if sar_spec else "",
                    "stats_summary": [
                        (t("col_tile", lang=lang), str(meta_t1.get("mgrs_tile", ""))),
                        (
                            t("col_cloud", lang=lang),
                            f"{meta_t1['cloud_cover']:.1f} %"
                            if meta_t1.get("cloud_cover") is not None
                            else ("SAR" if is_sar else "8D"),
                        ),
                    ],
                    "default_title": f"{meta_t1.get('sensor_name', 'Satellite')} — {vis_label}",
                    "default_subtitle": f"{meta_t1.get('date_str', '')} | {meta_t1.get('mgrs_tile', '')}",
                    "sensor_label": str(meta_t1.get("sensor_name", "Satellite")),
                    "date_label": str(meta_t1.get("date_str", "")),
                    "resolution_m": float(meta_t1.get("resolution_m", 10.0)),
                    "tif_bytes": st.session_state.get("loaded_tif_bytes"),
                    "tif_filename": st.session_state.get("loaded_tif_filename") or "satellite_scene.tif",
                    "file_stem": f"{meta_t1.get('sensor', 'sat')}_{vis_code}_{meta_t1.get('date_str', 'map')}",
                }
            )

    # 2. Tab 2B.1: Spectral Index
    idx_da = st.session_state.get("tab2_index_da")
    idx_meta = st.session_state.get("tab2_index_meta")
    idx_stats = st.session_state.get("tab2_index_stats")
    if idx_da is not None and isinstance(idx_meta, dict):
        idx_key = str(idx_meta.get("index_key", "NDVI"))
        spec = SPECTRAL_INDICES.get(idx_key, SPECTRAL_INDICES["NDVI"])
        stats_rows: list[tuple[str, str]] = []
        if isinstance(idx_stats, dict) and idx_stats.get("valid_pixels", 0) > 0:
            stats_rows = [
                ("Min", f"{idx_stats['min']:.3f}"),
                ("Mean" if lang == "en" else "Povprečje", f"{idx_stats['mean']:.3f}"),
                ("Median" if lang == "en" else "Mediana", f"{idx_stats['median']:.3f}"),
                ("Max", f"{idx_stats['max']:.3f}"),
                (t("m_valid_ha", lang=lang), f"{idx_stats['valid_area_ha']:,.1f} ha"),
            ]
        sources.append(
            {
                "id": "tab2_index",
                "label": t(
                    "carto_layer_tab2_idx",
                    lang=lang,
                    idx=idx_key,
                    sensor=idx_meta.get("sensor_name", "Optical"),
                    date=idx_meta.get("date_str", ""),
                ),
                "raster": idx_da,
                "crs": idx_meta.get("crs", CRS_D96TM),
                "is_rgb": False,
                "bands": None,
                "use_percentile_stretch": False,
                "gamma": 1.0,
                "cmap_name": spec["cmap"],
                "vmin": float(spec["vmin"]),
                "vmax": float(spec["vmax"]),
                "discrete_items": None,
                "legend_title": f"{idx_key} ({spec['formula']})",
                "legend_units": str(spec.get("units", "")),
                "stats_summary": stats_rows,
                "default_title": f"{idx_key} — {idx_meta.get('sensor_name', 'Satellite')}",
                "default_subtitle": f"{idx_meta.get('date_str', '')} | {idx_meta.get('mgrs_tile', '')}",
                "sensor_label": str(idx_meta.get("sensor_name", "Optical")),
                "date_label": str(idx_meta.get("date_str", "")),
                "resolution_m": float(idx_meta.get("resolution_m", 10.0)),
                "tif_bytes": st.session_state.get("tab2_tif_bytes"),
                "tif_filename": st.session_state.get("tab2_tif_filename") or f"{idx_key}.tif",
                "file_stem": f"{idx_key}_{idx_meta.get('date_str', 'map')}",
            }
        )

    # 2b. Tab 2B.1: Snow / Ice / Glacier Mask (NDSI)
    snow_mask_da = st.session_state.get("tab2_snow_mask_da")
    snow_stats = st.session_state.get("tab2_snow_stats")
    if snow_mask_da is not None and isinstance(snow_stats, dict) and isinstance(idx_meta, dict):
        sn_thr = float(snow_stats.get("ndsi_thresh", 0.40))
        sn_rows: list[tuple[str, str]] = [
            (t("snow_kpi_area", lang=lang), f"{snow_stats['snow_area_km2']:,.2f} km² ({snow_stats['snow_area_ha']:,.1f} ha)"),
            (t("snow_kpi_share", lang=lang), f"{snow_stats['snow_pct']:.1f} %"),
        ]
        if snow_stats.get("dem_available") and snow_stats.get("snowline_p10_m") is not None:
            sn_rows.append(
                (t("snow_kpi_snowline", lang=lang), f"{snow_stats['snowline_p10_m']:,.0f} m")
            )
        sources.append(
            {
                "id": "tab2_snow_mask",
                "label": t("carto_layer_tab2_snow", lang=lang, thr=sn_thr, date=idx_meta.get("date_str", "")),
                "raster": snow_mask_da,
                "crs": idx_meta.get("crs", CRS_D96TM),
                "is_rgb": False,
                "bands": None,
                "use_percentile_stretch": False,
                "gamma": 1.0,
                "cmap_name": "Blues",
                "vmin": 0.0,
                "vmax": 1.0,
                "discrete_items": [
                    (0, t("snow_mask_legend_free", lang=lang), "#E2E8F0"),
                    (1, t("snow_mask_legend_snow", lang=lang), "#0EA5E9"),
                ],
                "legend_title": f"NDSI ≥ {sn_thr:.2f}",
                "legend_units": "",
                "stats_summary": sn_rows,
                "default_title": f"Snow / Ice Extent (NDSI ≥ {sn_thr:.2f})" if lang == "en" else f"Obseg snega in ledu (NDSI ≥ {sn_thr:.2f})",
                "default_subtitle": f"{idx_meta.get('sensor_name', 'Optical')} | {idx_meta.get('date_str', '')}",
                "sensor_label": str(idx_meta.get("sensor_name", "Optical")),
                "date_label": str(idx_meta.get("date_str", "")),
                "resolution_m": float(idx_meta.get("resolution_m", 10.0)),
                "tif_bytes": st.session_state.get("tab2_snow_tif_bytes"),
                "tif_filename": st.session_state.get("tab2_snow_tif_filename") or "snow_mask.tif",
                "file_stem": f"SnowMask_NDSI_{idx_meta.get('date_str', 'map')}",
            }
        )

    # 2c. Tab 2: Copernicus DEM 30 m Terrain Layer (Elevation / Slope / Aspect / Hillshade)
    relief_data = st.session_state.get("tab2_relief_data")
    if isinstance(relief_data, dict) and relief_data.get("elevation") is not None:
        r_layer_key = str(st.session_state.get("tab2_relief_layer_sel", "elevation"))
        if r_layer_key not in RELIEF_LAYER_KEYS:
            r_layer_key = "elevation"
        r_da = relief_data[r_layer_key]
        r_stats = relief_data.get("stats", {})
        r_spec = TERRAIN_LAYER_SPECS[r_layer_key]
        r_crs = str(relief_data.get("crs", CRS_D96TM))
        r_lbl = t(RELIEF_LAYER_I18N[r_layer_key], lang=lang)
        if r_spec.get("auto_range"):
            r_vmin = float(r_stats.get("min_h", 0.0))
            r_vmax = max(r_vmin + 1.0, float(r_stats.get("max_h", 2500.0)))
        else:
            r_vmin = float(r_spec["vmin"])
            r_vmax = float(r_spec["vmax"])
        r_rows: list[tuple[str, str]] = [
            ("Min / Max [m]", f"{r_stats.get('min_h', 0.0):,.0f} – {r_stats.get('max_h', 0.0):,.0f} m"),
            ("ΔH", f"{r_stats.get('relief_diff_m', 0.0):,.0f} m"),
            (t("relief_kpi_slope", lang=lang), f"{r_stats.get('mean_slope_deg', 0.0):.1f}° / {r_stats.get('max_slope_deg', 0.0):.1f}°"),
            (t("relief_kpi_steep20", lang=lang), f"{r_stats.get('steep_20_ha', 0.0):,.1f} ha ({r_stats.get('steep_20_pct', 0.0):.1f}%)"),
        ]
        sources.append(
            {
                "id": "tab2_relief",
                "label": t("carto_layer_tab2_relief", lang=lang, layer=r_lbl, crs=format_crs_label(r_crs, short=True)),
                "raster": r_da,
                "crs": r_crs,
                "is_rgb": False,
                "bands": None,
                "use_percentile_stretch": False,
                "gamma": 1.0,
                "cmap_name": str(r_spec["cmap"]),
                "vmin": r_vmin,
                "vmax": r_vmax,
                "discrete_items": None,
                "legend_title": r_lbl,
                "legend_units": str(r_spec.get("units", "")),
                "stats_summary": r_rows,
                "default_title": f"Copernicus DEM — {r_lbl}",
                "default_subtitle": f"GLO-30 (30 m) | {format_crs_label(r_crs)}",
                "sensor_label": "Copernicus DEM 30 m",
                "date_label": "GLO-30",
                "resolution_m": float(r_stats.get("resolution_m", 30.0)),
                "tif_bytes": None,
                "tif_filename": f"CopernicusDEM_{r_layer_key}_{r_crs.replace('EPSG:', 'EPSG')}_30m.tif",
                "file_stem": f"CopernicusDEM_{r_layer_key}",
            }
        )

    # 3. Tab 2A: SAR Water / Flood Mask
    sar_ds = st.session_state.get("tab2_sar_ds")
    sar_meta = st.session_state.get("tab2_sar_meta")
    if sar_ds is not None and isinstance(sar_meta, dict):
        thr_db = float(st.session_state.get("tab2_sar_water_thr", -16.0))
        mask_da, water_stats = compute_sar_water_mask(
            sar_ds,
            threshold_db=thr_db,
            polarization="VV",
            resolution_m=float(sar_meta.get("resolution_m", 10.0)),
        )
        water_tif = export_to_geotiff_bytes(mask_da, target_epsg=sar_meta.get("crs", CRS_D96TM))
        sources.append(
            {
                "id": "tab2_sar_water",
                "label": t(
                    "carto_layer_tab2_sar",
                    lang=lang,
                    thr=thr_db,
                    date=sar_meta.get("date_str", ""),
                ),
                "raster": mask_da,
                "crs": sar_meta.get("crs", CRS_D96TM),
                "is_rgb": False,
                "bands": None,
                "use_percentile_stretch": False,
                "gamma": 1.0,
                "cmap_name": "Greys",
                "vmin": 0.0,
                "vmax": 1.0,
                "discrete_items": [
                    (1, f"{t('sar_water_legend_water', lang=lang)} (VV < {thr_db:.1f} dB)", "#0369A1"),
                    (0, t("sar_water_legend_land", lang=lang), "#CBD5E1"),
                ],
                "legend_title": t("sar_water_legend_water", lang=lang),
                "legend_units": "",
                "stats_summary": [
                    (t("m_water_ha", lang=lang), f"{water_stats['water_area_ha']:,.2f} ha"),
                    (t("m_water_pct", lang=lang), f"{water_stats['water_pct']:.2f} %"),
                    (t("m_valid_ha", lang=lang), f"{water_stats['valid_area_ha']:,.2f} ha"),
                ],
                "default_title": t("sar_water_map_title", lang=lang, thr=thr_db, date=sar_meta.get("date_str", "")),
                "default_subtitle": f"Sentinel-1 SAR RTC | {sar_meta.get('mgrs_tile', '')}",
                "sensor_label": "Sentinel-1 SAR RTC",
                "date_label": str(sar_meta.get("date_str", "")),
                "resolution_m": float(sar_meta.get("resolution_m", 10.0)),
                "tif_bytes": water_tif,
                "tif_filename": f"S1_WaterMask_{sar_meta.get('date_str', 'map')}.tif",
                "file_stem": f"S1_WaterMask_{sar_meta.get('date_str', 'map')}",
            }
        )

    # 4. Tab 2B.2: Cloud-Free Median Composite
    comp_obj = st.session_state.get("tab2_comp_obj")
    comp_meta = st.session_state.get("tab2_comp_meta")
    if comp_obj is not None and isinstance(comp_meta, dict):
        comp_mode = str(comp_meta.get("mode", "RGB_NIR"))
        d1 = str(comp_meta.get("date_start", ""))
        d2 = str(comp_meta.get("date_end", ""))
        if comp_mode == "RGB_NIR" and isinstance(comp_obj, xr.Dataset):
            comp_disp = str(st.session_state.get("tab2_comp_rgb_nir_toggle", "RGB"))
            comp_bands = ["B04", "B03", "B02"] if comp_disp == "RGB" else ["B08", "B04", "B03"]
            sources.append(
                {
                    "id": "tab2_composite",
                    "label": t("carto_layer_tab2_comp", lang=lang, mode=comp_disp, d1=d1, d2=d2),
                    "raster": comp_obj,
                    "crs": comp_meta.get("crs", CRS_D96TM),
                    "is_rgb": True,
                    "bands": comp_bands,
                    "use_percentile_stretch": bool(st.session_state.get("tab2_comp_stretch", True)),
                    "gamma": float(st.session_state.get("tab2_comp_gamma", 1.0)),
                    "cmap_name": "RdYlGn",
                    "vmin": 0.0,
                    "vmax": 1.0,
                    "discrete_items": None,
                    "legend_title": f"{comp_disp} Median",
                    "legend_units": "",
                    "stats_summary": [
                        (t("comp_m_scenes", lang=lang), f"{comp_meta.get('scenes_used', 0)}"),
                        (t("m_valid_pct", lang=lang), f"{comp_meta.get('valid_pct', 0.0):.1f} %"),
                    ],
                    "default_title": f"{comp_meta.get('sensor_name', 'Satellite')} — {comp_disp} Median",
                    "default_subtitle": f"{d1} – {d2} ({comp_meta.get('scenes_used', 0)} scenes)",
                    "sensor_label": str(comp_meta.get("sensor_name", "Optical")),
                    "date_label": f"{d1} – {d2}",
                    "resolution_m": float(comp_meta.get("resolution_m", 10.0)),
                    "tif_bytes": st.session_state.get("tab2_comp_tif_bytes"),
                    "tif_filename": st.session_state.get("tab2_comp_tif_filename") or f"composite_{comp_disp}.tif",
                    "file_stem": f"Composite_{comp_disp}_{d1}_{d2}",
                }
            )
        elif isinstance(comp_obj, xr.DataArray):
            spec_c = SPECTRAL_INDICES.get(comp_mode, SPECTRAL_INDICES["NDVI"])
            sources.append(
                {
                    "id": "tab2_composite",
                    "label": t("carto_layer_tab2_comp", lang=lang, mode=comp_mode, d1=d1, d2=d2),
                    "raster": comp_obj,
                    "crs": comp_meta.get("crs", CRS_D96TM),
                    "is_rgb": False,
                    "bands": None,
                    "use_percentile_stretch": False,
                    "gamma": 1.0,
                    "cmap_name": spec_c["cmap"],
                    "vmin": float(spec_c["vmin"]),
                    "vmax": float(spec_c["vmax"]),
                    "discrete_items": None,
                    "legend_title": f"{comp_mode} Median",
                    "legend_units": "",
                    "stats_summary": [
                        (t("comp_m_scenes", lang=lang), f"{comp_meta.get('scenes_used', 0)}"),
                        (t("m_valid_pct", lang=lang), f"{comp_meta.get('valid_pct', 0.0):.1f} %"),
                    ],
                    "default_title": f"{comp_mode} Median — {comp_meta.get('sensor_name', 'Satellite')}",
                    "default_subtitle": f"{d1} – {d2}",
                    "sensor_label": str(comp_meta.get("sensor_name", "Optical")),
                    "date_label": f"{d1} – {d2}",
                    "resolution_m": float(comp_meta.get("resolution_m", 10.0)),
                    "tif_bytes": st.session_state.get("tab2_comp_tif_bytes"),
                    "tif_filename": st.session_state.get("tab2_comp_tif_filename") or f"composite_{comp_mode}.tif",
                    "file_stem": f"Composite_{comp_mode}_{d1}_{d2}",
                }
            )

    # 5. Tab 3: Change Detection (Δ Map)
    diff_da = st.session_state.get("tab3_change_diff")
    ch_meta = st.session_state.get("tab3_change_meta")
    if diff_da is not None and isinstance(ch_meta, dict):
        ch_idx = str(ch_meta.get("index_key", "NDVI"))
        is_sar_ch = ch_meta.get("sensor") == SENSOR_S1
        ch_spec = SAR_METRICS.get(ch_idx) if is_sar_ch else SPECTRAL_INDICES.get(ch_idx, SPECTRAL_INDICES["NDVI"])
        diff_cmap = ch_spec["diff_cmap"] if ch_spec else "RdBu"
        lim = 6.0 if is_sar_ch else 0.5
        units_ch = "dB" if is_sar_ch else ""
        d_t1 = str(ch_meta.get("date_t1", ""))
        d_t2 = str(ch_meta.get("date_t2", ""))
        s_cfg = SENSOR_META.get(ch_meta.get("sensor", SENSOR_S2), SENSOR_META[SENSOR_S2])
        sources.append(
            {
                "id": "tab3_change",
                "label": t("carto_layer_tab3_change", lang=lang, idx=ch_idx, d1=d_t1, d2=d_t2),
                "raster": diff_da,
                "crs": ch_meta.get("crs", CRS_D96TM),
                "is_rgb": False,
                "bands": None,
                "use_percentile_stretch": False,
                "gamma": 1.0,
                "cmap_name": diff_cmap,
                "vmin": -lim,
                "vmax": lim,
                "discrete_items": None,
                "legend_title": f"Δ{ch_idx} (T2 − T1)",
                "legend_units": units_ch,
                "stats_summary": [
                    ("T1", d_t1),
                    ("T2", d_t2),
                ],
                "default_title": f"Δ{ch_idx} ({d_t1} → {d_t2})",
                "default_subtitle": s_cfg["short_name"],
                "sensor_label": s_cfg["short_name"],
                "date_label": f"{d_t1} → {d_t2}",
                "resolution_m": float(ch_meta.get("resolution_m", 10.0)),
                "tif_bytes": st.session_state.get("tab3_change_tif_bytes"),
                "tif_filename": st.session_state.get("tab3_change_tif_filename") or f"delta_{ch_idx}.tif",
                "file_stem": f"Delta_{ch_idx}_{d_t1}_to_{d_t2}",
            }
        )

    # 6. Tab 5: Natural Disaster Impact Map (Flood SAR / Wildfire dNBR / Forest dNDVI)
    dis_res = st.session_state.get("tab5_disaster_result")
    if isinstance(dis_res, dict) and dis_res.get("class_da") is not None:
        d_type = str(dis_res.get("disaster_type", DISASTER_FLOOD))
        d_type_lbl = t(DISASTER_TYPE_I18N.get(d_type, "dis_type_flood"), lang=lang)
        d_pre = str(dis_res.get("date_pre", ""))
        d_ev = str(dis_res.get("date_event", ""))
        d_sum = dis_res.get("summary", {})
        s_cfg_d = SENSOR_META.get(dis_res.get("sensor", SENSOR_S1), SENSOR_META[SENSOR_S1])
        dis_stats_rows: list[tuple[str, str]] = [
            (
                t("dis_kpi_affected_ha", lang=lang),
                f"{d_sum.get('affected_area_ha', 0.0):,.2f} ha",
            ),
            (
                t("dis_kpi_affected_pct", lang=lang),
                f"{d_sum.get('affected_pct', 0.0):.2f} %",
            ),
        ]
        if d_type == DISASTER_FLOOD:
            dis_stats_rows.append(
                (
                    "Stalna voda" if lang == "sl" else "Permanent water",
                    f"{d_sum.get('permanent_water_ha', 0.0):,.2f} ha",
                )
            )
        sources.append(
            {
                "id": "tab5_disaster",
                "label": t("carto_layer_tab5_disaster", lang=lang, dtype=d_type_lbl, d1=d_pre, d2=d_ev),
                "raster": dis_res["class_da"],
                "crs": dis_res.get("crs", CRS_D96TM),
                "is_rgb": False,
                "bands": None,
                "use_percentile_stretch": False,
                "gamma": 1.0,
                "cmap_name": "Greys",
                "vmin": 0.0,
                "vmax": 4.0,
                "discrete_items": build_carto_discrete_items(d_type, lang=lang),
                "legend_title": d_type_lbl,
                "legend_units": "",
                "stats_summary": dis_stats_rows,
                "default_title": f"{d_type_lbl} — {d_ev}",
                "default_subtitle": f"{s_cfg_d['short_name']} | {d_pre} → {d_ev}",
                "sensor_label": s_cfg_d["short_name"],
                "date_label": f"{d_pre} → {d_ev}",
                "resolution_m": float(dis_res.get("resolution_m", 20.0)),
                "tif_bytes": dis_res.get("tif_bytes"),
                "tif_filename": dis_res.get("tif_filename") or f"disaster_{d_type}.tif",
                "file_stem": f"Disaster_{d_type}_{d_pre}_to_{d_ev}",
                "aoi_bbox_4326": dis_res.get("bbox_4326"),
                "aoi_polygon_4326": dis_res.get("polygon_4326"),
            }
        )

    # 6B. Workspace 1 Active Google Earth Engine (GEE) Mosaics & Spectral Indices
    _gee_scene_c = st.session_state.get("ws1_scene_gee_tile_res") or st.session_state.get("ws1_gee_tile_res")
    if isinstance(_gee_scene_c, dict) and _gee_scene_c.get("tile_url"):
        _gs_k = str(_gee_scene_c.get("sensor") or "sentinel-2-l2a")
        _gs_name = SENSOR_META.get(_gs_k, {}).get("short_name", _gs_k.upper())
        _gs_vis = str(_gee_scene_c.get("vis_mode") or "RGB")
        _gs_d1 = str(_gee_scene_c.get("earliest_scene_date") or _gee_scene_c.get("start_date") or "")
        _gs_d2 = str(_gee_scene_c.get("latest_scene_date") or _gee_scene_c.get("end_date") or "")
        _gs_bnds = _gee_scene_c.get("bounds_4326")
        _gs_bbox = (
            [float(_gs_bnds[0][1]), float(_gs_bnds[0][0]), float(_gs_bnds[1][1]), float(_gs_bnds[1][0])]
            if (isinstance(_gs_bnds, list) and len(_gs_bnds) == 2)
            else None
        )
        _gs_band_lbls = {
            "RGB": ["B04", "B03", "B02"],
            "NIR": ["B08", "B04", "B03"],
            "SWIR": ["B12", "B08", "B04"],
        }.get(_gs_vis, ["VV", "VH", "VV-VH"] if "sentinel-1" in _gs_k else ["B04", "B03", "B02"])
        sources.append(
            {
                "id": "ws1_gee_scene",
                "is_lazy_gee": True,
                "gee_kind": "composite",
                "gee_meta": dict(_gee_scene_c),
                "label": f"🌍 GEE · {_gs_name} {_gs_vis} ({_gs_d1} → {_gs_d2})",
                "raster": None,
                "crs": CRS_D96TM,
                "is_rgb": True,
                "bands": _gs_band_lbls,
                "use_percentile_stretch": False,
                "gamma": 1.0,
                "cmap_name": "Greys_r",
                "vmin": 0.0,
                "vmax": 1.0,
                "discrete_items": None,
                "legend_title": f"GEE {_gs_vis}",
                "legend_units": "",
                "stats_summary": [
                    ("Posnetki" if lang == "sl" else "Scenes", f"{_gee_scene_c.get('n_scenes', 0)}"),
                    ("Zadnji" if lang == "sl" else "Latest", _gs_d2),
                    ("Površina" if lang == "sl" else "Area", f"{float(_gee_scene_c.get('area_km2', 0.0)):,.1f} km²"),
                ],
                "default_title": f"GEE {_gs_name} {_gs_vis}",
                "default_subtitle": f"{_gs_d1} → {_gs_d2} · n={_gee_scene_c.get('n_scenes', 0)}",
                "sensor_label": f"GEE {_gs_name}",
                "date_label": f"{_gs_d1} → {_gs_d2}",
                "resolution_m": float(_gee_scene_c.get("scale_m") or 20.0),
                "tif_bytes": None,
                "tif_filename": f"GEE_{_gs_name}_{_gs_vis}_{_gs_d2}.tif".replace(" ", "_"),
                "file_stem": f"GEE_{_gs_vis}_{_gs_d2}".replace(" ", "_"),
                "aoi_bbox_4326": _gs_bbox,
                "aoi_polygon_4326": None,
            }
        )

    _gee_idx_c = st.session_state.get("ws1_gee_idx_res")
    if isinstance(_gee_idx_c, dict) and _gee_idx_c.get("tile_url"):
        _gi_k = str(_gee_idx_c.get("sensor") or "sentinel-2-l2a")
        _gi_name = SENSOR_META.get(_gi_k, {}).get("short_name", _gi_k.upper())
        _gi_code = str(_gee_idx_c.get("index_name") or "NDVI")
        _gi_d1 = str(_gee_idx_c.get("earliest_scene_date") or _gee_idx_c.get("start_date") or "")
        _gi_d2 = str(_gee_idx_c.get("latest_scene_date") or _gee_idx_c.get("end_date") or "")
        _gi_bnds = _gee_idx_c.get("bounds_4326")
        _gi_bbox = (
            [float(_gi_bnds[0][1]), float(_gi_bnds[0][0]), float(_gi_bnds[1][1]), float(_gi_bnds[1][0])]
            if (isinstance(_gi_bnds, list) and len(_gi_bnds) == 2)
            else None
        )
        _gi_st = _gee_idx_c.get("stats") or {}
        sources.append(
            {
                "id": "ws1_gee_idx",
                "is_lazy_gee": True,
                "gee_kind": "index",
                "gee_meta": dict(_gee_idx_c),
                "label": f"🌍 GEE · Indeks {_gi_code} — {_gi_name} ({_gi_d2})",
                "raster": None,
                "crs": CRS_D96TM,
                "is_rgb": False,
                "bands": None,
                "use_percentile_stretch": False,
                "gamma": 1.0,
                "cmap_name": str(_gee_idx_c.get("cmap") or "RdYlGn"),
                "vmin": float(_gee_idx_c.get("vmin", -0.2)),
                "vmax": float(_gee_idx_c.get("vmax", 0.9)),
                "discrete_items": None,
                "legend_title": f"GEE {_gi_code}",
                "legend_units": "",
                "stats_summary": [
                    ("Povprečje" if lang == "sl" else "Mean", f"{float(_gi_st.get('mean', 0.0)):.3f}"),
                    ("Mediana" if lang == "sl" else "Median", f"{float(_gi_st.get('median', 0.0)):.3f}"),
                    ("Zadnji" if lang == "sl" else "Latest", _gi_d2),
                ],
                "default_title": f"GEE {_gi_code} — {_gi_name}",
                "default_subtitle": f"{_gi_d1} → {_gi_d2}",
                "sensor_label": f"GEE {_gi_name}",
                "date_label": f"{_gi_d1} → {_gi_d2}",
                "resolution_m": float(_gee_idx_c.get("scale_m") or 20.0),
                "tif_bytes": None,
                "tif_filename": f"GEE_{_gi_code}_{_gi_d2}.tif".replace(" ", "_"),
                "file_stem": f"GEE_{_gi_code}_{_gi_d2}".replace(" ", "_"),
                "aoi_bbox_4326": _gi_bbox,
                "aoi_polygon_4326": None,
            }
        )

    # 7. Tab 6: AI EO Assistant Raster Output (all spatial AI analyses incl. GEE)
    ai_res = st.session_state.get("tab6_ai_result")
    if isinstance(ai_res, dict) and ai_res.get("kind") in (
        "disaster",
        "spectral_index",
        "scene_rgb",
        "cloud_free_composite",
        "change_comparison",
        "terrain_dem",
    ):
        ai_plan = ai_res["plan"]
        ai_place = str(ai_plan.get("place_name", "AOI"))
        ai_crs = str(ai_res.get("crs", CRS_D96TM))
        ai_sensor_cfg = SENSOR_META.get(ai_plan.get("sensor", SENSOR_S2), SENSOR_META[SENSOR_S2])
        ai_kind = ai_res["kind"]
        ai_gee = ai_res.get("gee_tile_res")

        if (
            isinstance(ai_gee, dict)
            and ai_gee.get("tile_url")
            and ai_kind in ("spectral_index", "scene_rgb", "cloud_free_composite")
        ):
            if ai_kind == "spectral_index":
                idx_n = str(ai_gee.get("index_name") or ai_plan.get("index_name") or "NDVI")
                _gi_d1 = str(ai_gee.get("earliest_scene_date") or ai_gee.get("start_date") or "")
                _gi_d2 = str(ai_gee.get("latest_scene_date") or ai_gee.get("end_date") or "")
                _gi_st = ai_gee.get("stats") or ai_res.get("stats") or {}
                sources.append(
                    {
                        "id": "tab6_ai",
                        "is_lazy_gee": True,
                        "gee_kind": "index",
                        "gee_meta": dict(ai_gee),
                        "label": t("carto_layer_tab6_ai", lang=lang, title=f"GEE {idx_n} — {ai_place} ({_gi_d2})"),
                        "raster": None,
                        "crs": ai_crs,
                        "is_rgb": False,
                        "bands": None,
                        "use_percentile_stretch": False,
                        "gamma": 1.0,
                        "cmap_name": str(ai_gee.get("cmap") or "RdYlGn"),
                        "vmin": float(ai_gee.get("vmin", -0.2)),
                        "vmax": float(ai_gee.get("vmax", 0.9)),
                        "discrete_items": None,
                        "legend_title": f"GEE {idx_n}",
                        "legend_units": "",
                        "stats_summary": [
                            ("Mean" if lang == "en" else "Povprečje", f"{float(_gi_st.get('mean') or 0.0):.3f}"),
                            ("Median" if lang == "en" else "Mediana", f"{float(_gi_st.get('median') or 0.0):.3f}"),
                            ("Latest" if lang == "en" else "Zadnji", _gi_d2),
                        ],
                        "default_title": f"GEE {idx_n} — {ai_place}",
                        "default_subtitle": f"{ai_sensor_cfg['short_name']} | {_gi_d1} → {_gi_d2}",
                        "sensor_label": f"GEE {ai_sensor_cfg['short_name']}",
                        "date_label": f"{_gi_d1} → {_gi_d2}",
                        "resolution_m": float(ai_gee.get("scale_m") or ai_plan.get("resolution_m", 20.0)),
                        "tif_bytes": None,
                        "tif_filename": f"AI_GEE_{idx_n}_{ai_place}_{_gi_d2}.tif".replace(" ", "_"),
                        "file_stem": f"AI_GEE_{idx_n}_{ai_place}_{_gi_d2}".replace(" ", "_"),
                        "aoi_bbox_4326": ai_res.get("bbox_4326"),
                        "aoi_polygon_4326": None,
                    }
                )
            else:
                _gs_vis = str(ai_gee.get("vis_mode") or ai_res.get("vis_mode") or "RGB")
                _gs_d1 = str(ai_gee.get("earliest_scene_date") or ai_gee.get("start_date") or "")
                _gs_d2 = str(ai_gee.get("latest_scene_date") or ai_gee.get("end_date") or "")
                _gs_k = str(ai_gee.get("sensor") or ai_plan.get("sensor") or SENSOR_S2)
                _gs_band_lbls = {
                    "RGB": ["B04", "B03", "B02"],
                    "NIR": ["B08", "B04", "B03"],
                    "SWIR": ["B12", "B08", "B04"],
                }.get(_gs_vis, ["VV", "VH", "VV-VH"] if "sentinel-1" in _gs_k else ["B04", "B03", "B02"])
                sources.append(
                    {
                        "id": "tab6_ai",
                        "is_lazy_gee": True,
                        "gee_kind": "composite",
                        "gee_meta": dict(ai_gee),
                        "label": t("carto_layer_tab6_ai", lang=lang, title=f"GEE {_gs_vis} — {ai_place} ({_gs_d1} → {_gs_d2})"),
                        "raster": None,
                        "crs": ai_crs,
                        "is_rgb": True,
                        "bands": _gs_band_lbls,
                        "use_percentile_stretch": False,
                        "gamma": 1.0,
                        "cmap_name": "Greys_r",
                        "vmin": 0.0,
                        "vmax": 1.0,
                        "discrete_items": None,
                        "legend_title": f"GEE {_gs_vis}",
                        "legend_units": "",
                        "stats_summary": [
                            ("Posnetki" if lang == "sl" else "Scenes", f"{int(ai_gee.get('n_scenes') or 0)}"),
                            ("Zadnji" if lang == "sl" else "Latest", _gs_d2),
                            ("Površina" if lang == "sl" else "Area", f"{float(ai_gee.get('area_km2') or 0.0):,.1f} km²"),
                        ],
                        "default_title": f"GEE {ai_sensor_cfg['short_name']} {_gs_vis} — {ai_place}",
                        "default_subtitle": f"{_gs_d1} → {_gs_d2} · n={int(ai_gee.get('n_scenes') or 0)}",
                        "sensor_label": f"GEE {ai_sensor_cfg['short_name']}",
                        "date_label": f"{_gs_d1} → {_gs_d2}",
                        "resolution_m": float(ai_gee.get("scale_m") or ai_plan.get("resolution_m", 20.0)),
                        "tif_bytes": None,
                        "tif_filename": f"AI_GEE_{_gs_vis}_{ai_place}_{_gs_d2}.tif".replace(" ", "_"),
                        "file_stem": f"AI_GEE_{_gs_vis}_{ai_place}_{_gs_d2}".replace(" ", "_"),
                        "aoi_bbox_4326": ai_res.get("bbox_4326"),
                        "aoi_polygon_4326": None,
                    }
                )
        elif ai_kind == "disaster" and isinstance(ai_res.get("disaster_result"), dict) and ai_res["disaster_result"].get("class_da") is not None:
            d_obj = ai_res["disaster_result"]
            dt = str(d_obj["disaster_type"])
            dt_lbl = t(DISASTER_TYPE_I18N.get(dt, "dis_type_flood"), lang=lang)
            ds_sum = d_obj["summary"]
            sources.append(
                {
                    "id": "tab6_ai",
                    "label": t("carto_layer_tab6_ai", lang=lang, title=f"{dt_lbl} — {ai_place}"),
                    "raster": d_obj["class_da"],
                    "crs": ai_crs,
                    "is_rgb": False,
                    "bands": None,
                    "use_percentile_stretch": False,
                    "gamma": 1.0,
                    "cmap_name": "Greys",
                    "vmin": 0.0,
                    "vmax": 4.0,
                    "discrete_items": build_carto_discrete_items(dt, lang=lang),
                    "legend_title": dt_lbl,
                    "legend_units": "",
                    "stats_summary": [
                        (t("dis_kpi_affected_ha", lang=lang), f"{ds_sum['affected_area_ha']:,.2f} ha"),
                        (t("dis_kpi_affected_pct", lang=lang), f"{ds_sum['affected_pct']:.2f} %"),
                    ],
                    "default_title": f"{dt_lbl} — {ai_place}",
                    "default_subtitle": f"{ai_sensor_cfg['short_name']} | {d_obj['date_pre']} → {d_obj['date_event']}",
                    "sensor_label": ai_sensor_cfg["short_name"],
                    "date_label": f"{d_obj['date_pre']} → {d_obj['date_event']}",
                    "resolution_m": float(d_obj.get("resolution_m", 20.0)),
                    "tif_bytes": d_obj.get("tif_bytes"),
                    "tif_filename": d_obj.get("tif_filename") or f"AI_{dt}.tif",
                    "file_stem": f"AI_{dt}_{ai_place}_{d_obj['date_event']}",
                    "aoi_bbox_4326": ai_res.get("bbox_4326"),
                    "aoi_polygon_4326": None,
                }
            )
        elif ai_kind == "spectral_index" and ai_res.get("index_da") is not None:
            idx_n = str(ai_plan.get("index_name", "NDVI"))
            is_sar_ai = ai_plan.get("sensor") == SENSOR_S1
            spec_ai = SAR_METRICS.get(idx_n, SAR_METRICS["VV"]) if is_sar_ai else SPECTRAL_INDICES.get(idx_n, SPECTRAL_INDICES["NDVI"])
            st_ai = ai_res.get("stats", {})
            sources.append(
                {
                    "id": "tab6_ai",
                    "label": t("carto_layer_tab6_ai", lang=lang, title=f"{idx_n} — {ai_place} ({ai_res.get('date_str', '')})"),
                    "raster": ai_res["index_da"],
                    "crs": ai_crs,
                    "is_rgb": False,
                    "bands": None,
                    "use_percentile_stretch": False,
                    "gamma": 1.0,
                    "cmap_name": spec_ai["cmap"],
                    "vmin": float(spec_ai["vmin"]),
                    "vmax": float(spec_ai["vmax"]),
                    "discrete_items": None,
                    "legend_title": idx_n,
                    "legend_units": spec_ai.get("units", ""),
                    "stats_summary": [
                        ("Mean" if lang == "en" else "Povprečje", f"{st_ai.get('mean', 0.0):.3f}"),
                        ("Median" if lang == "en" else "Mediana", f"{st_ai.get('median', 0.0):.3f}"),
                        (t("m_valid_ha", lang=lang), f"{st_ai.get('valid_area_ha', 0.0):,.1f} ha"),
                    ],
                    "default_title": f"{idx_n} — {ai_place}",
                    "default_subtitle": f"{ai_sensor_cfg['short_name']} | {ai_res.get('date_str', '')}",
                    "sensor_label": ai_sensor_cfg["short_name"],
                    "date_label": str(ai_res.get("date_str", "")),
                    "resolution_m": float(ai_plan.get("resolution_m", 10.0)),
                    "tif_bytes": ai_res.get("tif_bytes"),
                    "tif_filename": ai_res.get("tif_filename") or f"AI_{idx_n}.tif",
                    "file_stem": f"AI_{idx_n}_{ai_place}_{ai_res.get('date_str', '')}",
                    "aoi_bbox_4326": ai_res.get("bbox_4326"),
                    "aoi_polygon_4326": None,
                }
            )
        elif ai_kind == "scene_rgb" and ai_res.get("scene_ds") is not None:
            sources.append(
                {
                    "id": "tab6_ai",
                    "label": t("carto_layer_tab6_ai", lang=lang, title=f"RGB — {ai_place} ({ai_res.get('date_str', '')})"),
                    "raster": ai_res["scene_ds"],
                    "crs": ai_crs,
                    "is_rgb": True,
                    "bands": ai_res.get("bands", ["B04", "B03", "B02"]),
                    "use_percentile_stretch": True,
                    "gamma": 1.0,
                    "cmap_name": "Greys_r",
                    "vmin": 0.0,
                    "vmax": 1.0,
                    "discrete_items": None,
                    "legend_title": "RGB" if ai_plan.get("sensor") != SENSOR_S1 else "SAR VV+VH",
                    "legend_units": "",
                    "stats_summary": [],
                    "default_title": f"{ai_sensor_cfg['short_name']} — {ai_place}",
                    "default_subtitle": f"{ai_res.get('date_str', '')} | {ai_res.get('tile', '')}",
                    "sensor_label": ai_sensor_cfg["short_name"],
                    "date_label": str(ai_res.get("date_str", "")),
                    "resolution_m": float(ai_plan.get("resolution_m", 10.0)),
                    "tif_bytes": ai_res.get("tif_bytes"),
                    "tif_filename": ai_res.get("tif_filename") or f"AI_RGB_{ai_place}.tif",
                    "file_stem": f"AI_RGB_{ai_place}_{ai_res.get('date_str', '')}",
                    "aoi_bbox_4326": ai_res.get("bbox_4326"),
                    "aoi_polygon_4326": None,
                }
            )
        elif ai_kind == "cloud_free_composite" and ai_res.get("scene_ds") is not None:
            cm = ai_res.get("composite_meta") or {}
            d_span = f"{cm.get('date_start', '')} → {cm.get('date_end', '')}"
            sources.append(
                {
                    "id": "tab6_ai",
                    "label": t("carto_layer_tab6_ai", lang=lang, title=f"Composite RGB — {ai_place} ({d_span})"),
                    "raster": ai_res["scene_ds"],
                    "crs": ai_crs,
                    "is_rgb": True,
                    "bands": ai_res.get("bands", ["B04", "B03", "B02"]),
                    "use_percentile_stretch": True,
                    "gamma": 1.0,
                    "cmap_name": "Greys_r",
                    "vmin": 0.0,
                    "vmax": 1.0,
                    "discrete_items": None,
                    "legend_title": "Cloud-Free Median RGB",
                    "legend_units": "",
                    "stats_summary": [
                        ("Posnetki" if lang == "sl" else "Scenes", f"{cm.get('scenes_used', 0)}"),
                        (t("m_valid_ha", lang=lang), f"{float(cm.get('valid_area_ha', 0.0)):,.1f} ha"),
                    ],
                    "default_title": f"Brezoblačni mozaik — {ai_place}" if lang == "sl" else f"Cloud-Free Composite — {ai_place}",
                    "default_subtitle": f"{ai_sensor_cfg['short_name']} | {d_span}",
                    "sensor_label": ai_sensor_cfg["short_name"],
                    "date_label": d_span,
                    "resolution_m": float(ai_plan.get("resolution_m", 10.0)),
                    "tif_bytes": ai_res.get("tif_bytes"),
                    "tif_filename": ai_res.get("tif_filename") or f"AI_Composite_{ai_place}.tif",
                    "file_stem": f"AI_Composite_{ai_place}",
                    "aoi_bbox_4326": ai_res.get("bbox_4326"),
                    "aoi_polygon_4326": None,
                }
            )
        elif ai_kind == "change_comparison" and ai_res.get("index_da") is not None:
            comp_r = ai_res.get("comparison_result") or {}
            c_dates = comp_r.get("dates") or ["t1", "t2"]
            d_span = f"{c_dates[0]} → {c_dates[-1]}"
            idx_n = str(ai_plan.get("index_name", "NDVI"))
            cs = ai_res.get("change_summary") or {}
            sources.append(
                {
                    "id": "tab6_ai",
                    "label": t("carto_layer_tab6_ai", lang=lang, title=f"Δ {idx_n} — {ai_place} ({d_span})"),
                    "raster": ai_res["index_da"],
                    "crs": ai_crs,
                    "is_rgb": False,
                    "bands": None,
                    "use_percentile_stretch": False,
                    "gamma": 1.0,
                    "cmap_name": "RdBu",
                    "vmin": -0.5 if idx_n != "LST" else -10.0,
                    "vmax": 0.5 if idx_n != "LST" else 10.0,
                    "discrete_items": None,
                    "legend_title": f"Δ {idx_n}",
                    "legend_units": "°C" if idx_n == "LST" else ("dB" if ai_plan.get("sensor") == SENSOR_S1 else ""),
                    "stats_summary": [
                        ("Δ Mean", f"{float(cs.get('mean', 0.0)):+.3f}"),
                        ("+" if lang == "sl" else "Gain", f"{float(cs.get('pos_area_ha', 0.0)):,.1f} ha"),
                        ("-" if lang == "sl" else "Loss", f"{float(cs.get('neg_area_ha', 0.0)):,.1f} ha"),
                    ],
                    "default_title": f"Δ {idx_n} — {ai_place}",
                    "default_subtitle": f"{ai_sensor_cfg['short_name']} | {d_span}",
                    "sensor_label": ai_sensor_cfg["short_name"],
                    "date_label": d_span,
                    "resolution_m": float(ai_plan.get("resolution_m", 10.0)),
                    "tif_bytes": ai_res.get("tif_bytes"),
                    "tif_filename": ai_res.get("tif_filename") or f"AI_Delta_{idx_n}_{ai_place}.tif",
                    "file_stem": f"AI_Delta_{idx_n}_{ai_place}",
                    "aoi_bbox_4326": ai_res.get("bbox_4326"),
                    "aoi_polygon_4326": None,
                }
            )
        elif ai_kind == "terrain_dem" and ai_res.get("index_da") is not None:
            ds_t = ai_res.get("dem_stats") or {}
            min_h = float(ds_t.get("min_h", 0.0))
            max_h = max(float(ds_t.get("max_h", 1000.0)), min_h + 10.0)
            sources.append(
                {
                    "id": "tab6_ai",
                    "label": t("carto_layer_tab6_ai", lang=lang, title=f"Copernicus DEM 30 m — {ai_place}"),
                    "raster": ai_res["index_da"],
                    "crs": ai_crs,
                    "is_rgb": False,
                    "bands": None,
                    "use_percentile_stretch": False,
                    "gamma": 1.0,
                    "cmap_name": "terrain",
                    "vmin": min_h,
                    "vmax": max_h,
                    "discrete_items": None,
                    "legend_title": "Nadmorska višina" if lang == "sl" else "Elevation",
                    "legend_units": "m",
                    "stats_summary": [
                        ("Min–Max", f"{min_h:,.0f}–{max_h:,.0f} m"),
                        ("Naklon" if lang == "sl" else "Mean Slope", f"{float(ds_t.get('mean_slope_deg', 0.0)):.1f}°"),
                    ],
                    "default_title": f"Copernicus DEM 30 m — {ai_place}",
                    "default_subtitle": "Copernicus GLO-30 | 30 m",
                    "sensor_label": "Copernicus DEM 30 m",
                    "date_label": "GLO-30",
                    "resolution_m": 30.0,
                    "tif_bytes": ai_res.get("tif_bytes"),
                    "tif_filename": ai_res.get("tif_filename") or f"AI_DEM30m_{ai_place}.tif",
                    "file_stem": f"AI_DEM30m_{ai_place}",
                    "aoi_bbox_4326": ai_res.get("bbox_4326"),
                    "aoi_polygon_4326": None,
                }
            )

    return sources


def _clip_raster_to_exact_aoi(
    obj: xr.DataArray | xr.Dataset,
    bbox_4326: Sequence[float] | None,
    polygon_4326: dict[str, Any] | None = None,
) -> xr.DataArray | xr.Dataset:
    """Izreže razširjeni (+35 %) raster natančno na izvirni AOI za točne površine, statistiko in GeoTIFF."""
    if polygon_4326 is not None:
        return clip_to_aoi_polygon(obj, polygon_4326, drop=True)
    if bbox_4326 is not None and len(bbox_4326) == 4:
        min_lon, min_lat, max_lon, max_lat = (float(v) for v in bbox_4326)
        box_geom = mapping(shapely_box(min_lon, min_lat, max_lon, max_lat))
        return clip_to_aoi_polygon(obj, box_geom, drop=True)
    return obj


def _get_tab1_overlay_entry(
    *,
    ds_disp: xr.Dataset,
    meta: dict[str, Any],
    use_percentile: bool,
    gamma: float,
    lang: str,
) -> tuple[str, list[list[float]], str]:
    """Vrne (in predpomni v seji) PNG prekrivni sloj v EPSG:4326 za naložen posnetek iz Zavihka 1."""
    is_sar = meta["sensor"] == SENSOR_S1
    is_modis_lst = meta["sensor"] == SENSOR_MODIS_LST
    vis_code = str(meta["vis_code"])
    cache_sig = (
        meta["scene_id"],
        vis_code,
        meta["crs"],
        meta["resolution_m"],
        bool(use_percentile),
        round(float(gamma), 2),
        bool(meta.get("expanded_pan", False)),
    )
    cached = st.session_state.get("loaded_scene_overlay_cache")
    if isinstance(cached, dict) and cached.get("sig") == cache_sig:
        png_uri, bounds = cached["png_uri"], cached["bounds"]
    else:
        if is_modis_lst:
            spec_lst = MODIS_LST_VIS_SPECS.get(vis_code, MODIS_LST_VIS_SPECS["LST_DAY"])
            var_k = meta["bands"][0] if (meta.get("bands") and meta["bands"][0] in ds_disp.data_vars) else next(iter(ds_disp.data_vars))
            lst_st = meta.get("lst_stats") or _compute_modis_lst_stats_and_range(ds_disp[var_k], vis_code)
            vmin_u = float(lst_st["vmin"]) if use_percentile else float(spec_lst["vmin"])
            vmax_u = float(lst_st["vmax"]) if use_percentile else float(spec_lst["vmax"])
            png_uri, bounds = raster_to_map_overlay_png(
                ds_disp[var_k],
                src_epsg=meta["crs"],
                is_rgb=False,
                cmap_name=str(spec_lst["cmap"]),
                vmin=vmin_u,
                vmax=vmax_u,
            )
        elif is_sar and vis_code in ("VV", "VH"):
            spec = SAR_METRICS[vis_code]
            png_uri, bounds = raster_to_map_overlay_png(
                ds_disp[vis_code],
                src_epsg=meta["crs"],
                is_rgb=False,
                cmap_name=str(spec["cmap"]),
                vmin=float(spec["vmin"]),
                vmax=float(spec["vmax"]),
            )
        elif is_sar:
            png_uri, bounds = raster_to_map_overlay_png(
                ds_disp,
                src_epsg=meta["crs"],
                is_rgb=True,
                bands=["VV", "VH"],
                use_percentile_stretch=bool(use_percentile),
                gamma=float(gamma),
                fixed_ranges=[(-22.0, -2.0), (-28.0, -8.0), (2.0, 14.0)],
            )
        else:
            png_uri, bounds = raster_to_map_overlay_png(
                ds_disp,
                src_epsg=meta["crs"],
                is_rgb=True,
                bands=list(meta["bands"]),
                use_percentile_stretch=bool(use_percentile),
                gamma=float(gamma),
            )
        st.session_state["loaded_scene_overlay_cache"] = {
            "sig": cache_sig,
            "png_uri": png_uri,
            "bounds": bounds,
        }

    if is_sar and vis_code in SAR_VIS_SPECS:
        vis_pill = t(SAR_VIS_SPECS[vis_code]["pill_key"], lang=lang)
    elif is_modis_lst and vis_code in MODIS_LST_VIS_SPECS:
        vis_pill = t(MODIS_LST_VIS_SPECS[vis_code]["pill_key"], lang=lang)
    else:
        vis_pill = t(OPTICAL_COMPOSITE_SPECS.get(vis_code, OPTICAL_COMPOSITE_SPECS["RGB"])["pill_key"], lang=lang)
    layer_name = f"🛰️ {meta['sensor_name']} {vis_pill} ({meta['date_str']})"
    return png_uri, bounds, layer_name


def _clamp_dates_for_sensor(sensor_key: str) -> None:
    """Zagotovi, da sta začetni in končni datum znotraj razpona [1984-01-01, danes]."""
    _ = sensor_key
    today = date.today()
    min_d: date = HISTORICAL_MIN_DATE
    cur_start: date = _clamp_date(
        st.session_state.get("search_start_date"),
        min_d,
        today,
        fallback=today - timedelta(days=60),
    )
    cur_end: date = _clamp_date(
        st.session_state.get("search_end_date"),
        min_d,
        today,
        fallback=today,
    )
    if cur_start > cur_end:
        cur_start = min_d

    st.session_state["search_start_date"] = cur_start
    st.session_state["search_end_date"] = cur_end
    st.session_state["sidebar_start_date"] = cur_start
    st.session_state["sidebar_end_date"] = cur_end
    st.session_state["ws1_start_date"] = cur_start
    st.session_state["ws1_end_date"] = cur_end
    if "_ws2_saved_start_date" not in st.session_state:
        st.session_state["_ws2_saved_start_date"] = today - timedelta(days=180)
    if "_ws2_saved_end_date" not in st.session_state:
        st.session_state["_ws2_saved_end_date"] = cur_end
    if "tab3_start_date" not in st.session_state:
        st.session_state["tab3_start_date"] = st.session_state["_ws2_saved_start_date"]
    if "tab3_end_date" not in st.session_state:
        st.session_state["tab3_end_date"] = cur_end


def _sync_sensor_state(source_key: str | None = None, explicit_sensor: str | None = None) -> None:
    """Sinhronizira izbrani senzor med stransko vrstico, glavno vrstico AOI in Zavihkom 3."""
    prev_sensor = str(st.session_state.get("selected_sensor", SENSOR_S2))
    raw_val = (
        explicit_sensor
        if explicit_sensor is not None
        else st.session_state.get(source_key or "selected_sensor", prev_sensor)
    )
    # Če uporabnik ponovno tapne že izbran gumb v segmented_control, ohranimo prejšnji senzor
    new_sensor = raw_val if raw_val in SENSOR_KEYS else prev_sensor

    st.session_state["selected_sensor"] = new_sensor
    st.session_state["active_sensor"] = new_sensor
    st.session_state["sidebar_sensor_select"] = new_sensor
    st.session_state["main_bar_sensor_select"] = new_sensor
    st.session_state["tab3_sensor_select"] = new_sensor

    if new_sensor != prev_sensor:
        st.session_state["stac_items"] = []
        st.session_state["stac_summary_df"] = pd.DataFrame()
        st.session_state["stac_raw_summary_df"] = pd.DataFrame()
        st.session_state["stac_raw_items_by_date"] = {}
        st.session_state["search_performed"] = False
        st.session_state["search_sensor"] = new_sensor
        st.session_state["last_rec_res_key"] = None
        default_res = SENSOR_META[new_sensor]["default_res"]
        st.session_state["selected_resolution"] = default_res
        st.session_state["resolution_m"] = default_res
        st.session_state[f"sidebar_res_select_{new_sensor}"] = default_res
        _clamp_dates_for_sensor(new_sensor)
        _clear_loaded_products()


def _sync_resolution_state(source_key: str) -> None:
    """Sinhronizira ročno izbrano prostorsko ločljivost (selected_resolution + resolution_m)."""
    cur_sensor = str(st.session_state.get("selected_sensor", SENSOR_S2))
    valid_opts = list(SENSOR_META.get(cur_sensor, {}).get("res_options", [10, 20, 30, 60]))
    raw = st.session_state.get(source_key)
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return
    if val in valid_opts:
        st.session_state["selected_resolution"] = val
        st.session_state["resolution_m"] = val
        st.session_state[f"sidebar_res_select_{cur_sensor}"] = val


def _clamp_date(
    val: Any,
    min_d: date,
    max_d: date,
    fallback: date | None = None,
) -> date:
    """Safely coerce and clamp any date-like value into ``[min_d, max_d]``."""
    lo, hi = (min_d, max_d) if min_d <= max_d else (max_d, min_d)
    d_val: date | None = None
    if isinstance(val, datetime):
        d_val = val.date()
    elif isinstance(val, date):
        d_val = val
    elif isinstance(val, str) and val.strip():
        try:
            d_val = date.fromisoformat(val.strip()[:10])
        except ValueError:
            d_val = None
    if d_val is None:
        d_val = fallback if isinstance(fallback, date) else date.today()
    if d_val < lo:
        return lo
    if d_val > hi:
        return hi
    return d_val


def _clamp_session_date(key: str, default_val: Any, min_d: date, max_d: date) -> date:
    """Clamp ``st.session_state[key]`` (if present) and ``default_val`` into ``[min_d, max_d]`` before ``st.date_input``."""
    clamped_def = _clamp_date(default_val, min_d, max_d)
    if key in st.session_state:
        clamped_cur = _clamp_date(st.session_state[key], min_d, max_d, fallback=clamped_def)
        if st.session_state[key] != clamped_cur:
            st.session_state[key] = clamped_cur
        return clamped_cur
    return clamped_def


def _sync_start_date_state(source_key: str) -> None:
    new_d = st.session_state.get(source_key)
    if isinstance(new_d, date):
        st.session_state["search_start_date"] = new_d
        st.session_state["sidebar_start_date"] = new_d
        st.session_state["_ws2_saved_start_date"] = new_d
        if source_key != "ws1_start_date":
            st.session_state["ws1_start_date"] = new_d
        if source_key != "tab3_start_date":
            st.session_state["tab3_start_date"] = new_d
    else:
        _fb = _clamp_date(
            st.session_state.get("search_start_date"),
            HISTORICAL_MIN_DATE,
            date.today(),
            fallback=date.today() - timedelta(days=60),
        )
        st.session_state[source_key] = _fb


def _sync_end_date_state(source_key: str) -> None:
    new_d = st.session_state.get(source_key)
    if isinstance(new_d, date):
        st.session_state["search_end_date"] = new_d
        st.session_state["sidebar_end_date"] = new_d
        st.session_state["_ws2_saved_end_date"] = new_d
        if source_key != "ws1_end_date":
            st.session_state["ws1_end_date"] = new_d
        if source_key != "tab3_end_date":
            st.session_state["tab3_end_date"] = new_d
    else:
        _fb = _clamp_date(
            st.session_state.get("search_end_date"),
            HISTORICAL_MIN_DATE,
            date.today(),
            fallback=date.today(),
        )
        st.session_state[source_key] = _fb


def _sync_max_cloud_state(source_key: str) -> None:
    val = st.session_state.get(source_key)
    if val is not None:
        c_int = int(val)
        st.session_state["search_max_cloud"] = c_int
        st.session_state["sidebar_max_cloud"] = c_int
        st.session_state["ws1_max_cloud"] = c_int
        st.session_state["tab3_max_cloud"] = c_int


def _sync_partial_filter_state(source_key: str) -> None:
    val = bool(st.session_state.get(source_key, True))
    st.session_state["exclude_partial_swaths"] = val
    st.session_state["sidebar_exclude_partial"] = val
    st.session_state["tab3_exclude_partial"] = val


def _sync_l7_slc_state(source_key: str) -> None:
    val = bool(st.session_state.get(source_key, True))
    st.session_state["exclude_l7_slc_off"] = val
    st.session_state["sidebar_l7_slc_exclude"] = val
    st.session_state["tab3_l7_slc_exclude"] = val


def _sync_interval_state(source_key: str | None = None, explicit_interval: str | None = None) -> None:
    """Sinhronizira časovni korak med stransko vrstico in Zavihkom 3 ter takoj prefiltrira obstoječe rezultate."""
    prev_int = str(st.session_state.get("temporal_interval", INTERVAL_ALL))
    raw_val = (
        explicit_interval
        if explicit_interval is not None
        else st.session_state.get(source_key or "temporal_interval", prev_int)
    )
    new_int = raw_val if raw_val in INTERVAL_KEYS else prev_int

    st.session_state["temporal_interval"] = new_int
    st.session_state["sidebar_interval_select"] = new_int
    st.session_state["tab3_interval_select"] = new_int

    cur_season = str(st.session_state.get("yearly_target_season", SEASON_SUMMER))
    raw_df = st.session_state.get("stac_raw_summary_df")
    raw_by_date = st.session_state.get("stac_raw_items_by_date")
    if (
        st.session_state.get("search_performed", False)
        and isinstance(raw_df, pd.DataFrame)
        and not raw_df.empty
        and isinstance(raw_by_date, dict)
        and raw_by_date
    ):
        grouped_f, df_f = filter_by_temporal_interval(
            raw_df, raw_by_date, interval_mode=new_int, target_season=cur_season
        )
        df_f.attrs["raw_summary_df"] = raw_df
        df_f.attrs["raw_items_by_date"] = raw_by_date
        st.session_state["stac_items"] = grouped_f
        st.session_state["stac_summary_df"] = df_f
        st.session_state["pending_reset_scene_widgets"] = True


def _sync_yearly_season_state(source_key: str | None = None, explicit_season: str | None = None) -> None:
    """Sinhronizira ciljno obdobje leta (Poletje/Pomlad/Jesen/Zima/Celotno leto) in takoj prefiltrira letne rezultate."""
    prev_season = str(st.session_state.get("yearly_target_season", SEASON_SUMMER))
    raw_val = (
        explicit_season
        if explicit_season is not None
        else st.session_state.get(source_key or "yearly_target_season", prev_season)
    )
    new_season = raw_val if raw_val in YEARLY_SEASON_KEYS else prev_season

    st.session_state["yearly_target_season"] = new_season
    st.session_state["sidebar_yearly_season"] = new_season
    st.session_state["tab3_yearly_season"] = new_season

    cur_int = str(st.session_state.get("temporal_interval", INTERVAL_ALL))
    raw_df = st.session_state.get("stac_raw_summary_df")
    raw_by_date = st.session_state.get("stac_raw_items_by_date")
    if (
        cur_int == INTERVAL_YEARLY
        and st.session_state.get("search_performed", False)
        and isinstance(raw_df, pd.DataFrame)
        and not raw_df.empty
        and isinstance(raw_by_date, dict)
        and raw_by_date
    ):
        grouped_f, df_f = filter_by_temporal_interval(
            raw_df, raw_by_date, interval_mode=cur_int, target_season=new_season
        )
        df_f.attrs["raw_summary_df"] = raw_df
        df_f.attrs["raw_items_by_date"] = raw_by_date
        st.session_state["stac_items"] = grouped_f
        st.session_state["stac_summary_df"] = df_f
        st.session_state["pending_reset_scene_widgets"] = True


WS2_DATE_PRESET_KEYS: tuple[str, ...] = ("6m", "2y", "5y", "10y", "1984_landsat")
WS2_DATE_PRESET_I18N: dict[str, str] = {
    "6m": "t3_preset_6m",
    "2y": "t3_preset_2y",
    "5y": "t3_preset_5y",
    "10y": "t3_preset_10y",
    "1984_landsat": "t3_preset_1984",
}


def _apply_tab3_date_preset(preset_code: str) -> None:
    """Hitro nastavi časovno obdobje (in pri 1984/1990+ samodejno preklopi na Landsat + Letno) v Zavihku 3."""
    today = date.today()
    if preset_code in ("1984_landsat", "1990_landsat"):
        _sync_sensor_state(explicit_sensor=SENSOR_LANDSAT)
        target_start = date(1984, 1, 1) if preset_code == "1984_landsat" else date(1990, 1, 1)
        _sync_interval_state(explicit_interval=INTERVAL_YEARLY)
    else:
        days_map = {"6m": 183, "2y": 730, "5y": 1826, "10y": 3652}
        target_start = today - timedelta(days=days_map.get(preset_code, 183))
        if target_start < HISTORICAL_MIN_DATE:
            target_start = HISTORICAL_MIN_DATE

    st.session_state["search_start_date"] = target_start
    st.session_state["search_end_date"] = today
    st.session_state["sidebar_start_date"] = target_start
    st.session_state["sidebar_end_date"] = today
    st.session_state["ws1_start_date"] = target_start
    st.session_state["ws1_end_date"] = today
    st.session_state["tab3_start_date"] = target_start
    st.session_state["tab3_end_date"] = today
    st.session_state["_ws2_saved_start_date"] = target_start
    st.session_state["_ws2_saved_end_date"] = today


def _detect_active_tab3_date_preset(start_d: date | None, end_d: date | None) -> str | None:
    """Detect which quick time-range preset matches the current WS2 start/end dates."""
    if not isinstance(start_d, date) or not isinstance(end_d, date):
        return None
    today = date.today()
    if abs((today - end_d).days) > 3:
        return None
    if start_d <= date(1984, 1, 10):
        return "1984_landsat"
    for code, days in (("6m", 183), ("2y", 730), ("5y", 1826), ("10y", 3652)):
        if abs((start_d - (today - timedelta(days=days))).days) <= 7:
            return code
    return None


def _on_tab3_date_preset_pill_change() -> None:
    picked = st.session_state.get("tab3_date_preset_pills")
    if picked in WS2_DATE_PRESET_KEYS:
        _apply_tab3_date_preset(str(picked))


def _apply_snow_glacier_preset(preset_key: str) -> None:
    """1-klik preklop na ledeniški / snežni primer: nastavi AOI, Avto-UTM CRS in indeks NDSI."""
    spec = SNOW_GLACIER_PRESETS.get(preset_key)
    if spec is None:
        return
    snapped_r = _snap_radius_to_step(int(spec["radius_m"]), max_rad_m=LARGE_AOI_MIN_RADIUS_CAP_M)
    st.session_state["map_lat"] = float(spec["lat"])
    st.session_state["map_lon"] = float(spec["lon"])
    st.session_state["map_radius_m"] = snapped_r
    st.session_state["_pending_aoi_radius_m"] = snapped_r
    st.session_state["active_location_label"] = t(spec["label_key"])
    st.session_state["pending_aoi_mode"] = "map"
    st.session_state["drawn_polygon_4326"] = None
    st.session_state["sidebar_crs_mode"] = "auto"
    st.session_state["tab2_index_select"] = "NDSI"
    st.session_state["tab2_index_select_pending"] = "NDSI"
    st.session_state["tab3_ts_metric_sentinel-2-l2a"] = "NDSI"
    st.session_state["tab3_ts_metric_landsat-c2-l2"] = "NDSI"
    st.session_state["tab3_ch_metric_sentinel-2-l2a"] = "NDSI"
    st.session_state["tab3_ch_metric_landsat-c2-l2"] = "NDSI"
    st.session_state["tab3_tl_layer_sentinel-2-l2a"] = "NDSI"
    st.session_state["tab3_tl_layer_landsat-c2-l2"] = "NDSI"
    _request_aoi_map_recenter()
    st.session_state["search_performed"] = False
    st.session_state["stac_items"] = []
    st.session_state["stac_summary_df"] = pd.DataFrame()
    _clear_loaded_products()


def _apply_continental_preset(preset_key: str) -> None:
    """1-klik preklop na kontinentalni / polarni primer: MODIS 500m–1km, Polarni CRS (EPSG:3413/3031) ali UTM."""
    spec = CONTINENTAL_POLAR_PRESETS.get(preset_key)
    if spec is None:
        return
    target_sensor = str(spec["sensor"])
    target_res = int(spec["res_m"])
    dyn_lims = get_dynamic_aoi_limits(target_sensor, target_res)
    eff_max_r = _get_effective_max_radius_m(target_sensor, target_res)
    clamped_r = _snap_radius_to_step(min(int(spec["radius_m"]), int(dyn_lims["max_radius_m"])), max_rad_m=eff_max_r)
    default_idx = "NDVI" if preset_key == "amazon_rondonia" else "NDSI"

    st.session_state["selected_sensor"] = target_sensor
    st.session_state["active_sensor"] = target_sensor
    st.session_state["sidebar_sensor_select"] = target_sensor
    st.session_state["main_bar_sensor_select"] = target_sensor
    st.session_state["selected_resolution"] = target_res
    st.session_state["resolution_m"] = target_res
    st.session_state[f"sidebar_res_select_{target_sensor}"] = target_res
    st.session_state["last_rec_res_key"] = f"{target_sensor}_{target_res}"

    st.session_state["map_lat"] = float(spec["lat"])
    st.session_state["map_lon"] = float(spec["lon"])
    st.session_state["map_radius_m"] = clamped_r
    st.session_state["_pending_aoi_radius_m"] = clamped_r
    st.session_state["active_location_label"] = t(spec["label_key"])
    st.session_state["pending_aoi_mode"] = "map"
    st.session_state["drawn_polygon_4326"] = None
    st.session_state["sidebar_crs_mode"] = "auto"
    st.session_state["tab2_index_select"] = default_idx
    st.session_state["tab2_index_select_pending"] = default_idx
    st.session_state[f"tab3_ts_metric_{target_sensor}"] = default_idx
    st.session_state[f"tab3_ch_metric_{target_sensor}"] = default_idx
    st.session_state[f"tab3_tl_layer_{target_sensor}"] = default_idx
    st.session_state["map_zoom"] = 5
    st.session_state["ws1_map_zoom"] = 5
    st.session_state["ws2_map_zoom"] = 5
    st.session_state["live_map_zoom"] = 5
    _request_aoi_map_recenter(zoom=5)
    st.session_state["search_performed"] = False
    st.session_state["stac_items"] = []
    st.session_state["stac_summary_df"] = pd.DataFrame()
    _clear_loaded_products()


def _format_interval_summary_caption(summary_df: pd.DataFrame, lang: str) -> str:
    """Sestavi jasen povzetek števila najdenih vs. izbranih reprezentativnih datumov in izločenih delnih preletov."""
    sel_n = int(len(summary_df))
    total_n = int(summary_df.attrs.get("total_dates_found", sel_n))
    partial_n = int(summary_df.attrs.get("filtered_partial_dates", 0))
    int_mode = str(summary_df.attrs.get("interval_mode", st.session_state.get("temporal_interval", INTERVAL_ALL)))
    int_label = t(INTERVAL_I18N.get(int_mode, "interval_all"), lang=lang)
    if int_mode == INTERVAL_YEARLY:
        season_k = str(summary_df.attrs.get("target_season", st.session_state.get("yearly_target_season", SEASON_SUMMER)))
        season_lbl = t(YEARLY_SEASON_I18N.get(season_k, "season_summer"), lang=lang)
        int_label = f"{int_label} · {season_lbl}"
    partial_note = t("partial_filtered_note", lang=lang, n=partial_n) if partial_n > 0 else ""
    return t(
        "interval_summary_caption",
        lang=lang,
        sel=sel_n,
        interval=int_label,
        total=total_n,
        partial_note=partial_note,
    )


def _execute_stac_search(
    *,
    sensor: str,
    bbox_4326: list[float],
    bbox_3794: list[float] | None,
    aoi_polygon_4326: dict[str, Any] | None,
    area_km2: float,
    start_date: date,
    end_date: date,
    max_cloud_cover: float,
    exclude_l7_slc_off: bool,
    exclude_partial_swaths: bool = True,
    interval_mode: str = INTERVAL_ALL,
    target_season: str | None = None,
    limit: int | None = None,
) -> None:
    """Izvede celotno zgodovinsko STAC iskanje s filtrom pokritosti AOI in časovnim vzorčenjem."""
    min_cov = DEFAULT_MIN_AOI_COVERAGE_PCT if exclude_partial_swaths else 0.0
    eff_season = str(
        target_season
        if target_season is not None
        else st.session_state.get("yearly_target_season", SEASON_SUMMER)
    )
    items_res, summary_res = search_scenes(
        sensor=sensor,
        bbox_4326=bbox_4326,
        start_date=start_date,
        end_date=end_date,
        max_cloud_cover=float(max_cloud_cover),
        limit=limit,
        exclude_l7_slc_off=exclude_l7_slc_off,
        aoi_polygon_4326=aoi_polygon_4326,
        min_coverage_pct=min_cov,
        interval_mode=interval_mode,
        target_season=eff_season,
    )
    st.session_state["stac_items"] = items_res
    st.session_state["stac_summary_df"] = summary_res
    st.session_state["stac_raw_summary_df"] = summary_res.attrs.get("raw_summary_df", summary_res)
    st.session_state["stac_raw_items_by_date"] = summary_res.attrs.get(
        "raw_items_by_date", summary_res.attrs.get("items_by_date", {})
    )
    st.session_state["search_performed"] = True
    st.session_state["search_sensor"] = sensor
    st.session_state["search_bbox_4326"] = list(bbox_4326)
    st.session_state["search_bbox_3794"] = list(bbox_3794) if bbox_3794 else None
    st.session_state["search_polygon_4326"] = aoi_polygon_4326
    st.session_state["search_area_km2"] = area_km2
    st.session_state["pending_reset_scene_widgets"] = True
    _clear_loaded_products()


def _touch_selector(
    label: str,
    options: list[Any],
    *,
    default: Any = None,
    format_func: Callable[[Any], str] | None = None,
    key: str | None = None,
    help: str | None = None,
    on_change: Callable[..., Any] | None = None,
    args: tuple[Any, ...] | None = None,
    label_visibility: str = "visible",
    use_pills: bool = False,
) -> Any:
    """Dotiku prijazen izbirnik (segmented_control / pills z rezervnim horizontalnim radio).

    Na tablicah nikoli ne odpre virtualne tipkovnice in vedno vrne veljavno vrednost iz ``options``.
    """
    shadow_key = f"__touch_last_{key}" if key is not None else None
    last_valid = st.session_state.get(shadow_key) if shadow_key is not None else None
    fallback_val = (
        last_valid
        if (last_valid in options)
        else (default if (default in options) else options[0])
    )
    has_preset_state = key is not None and key in st.session_state
    if has_preset_state and st.session_state[key] not in options:
        st.session_state[key] = fallback_val

    widget_fn = None
    if use_pills and hasattr(st, "pills"):
        widget_fn = st.pills
    elif hasattr(st, "segmented_control"):
        widget_fn = st.segmented_control

    if widget_fn is not None:
        kw: dict[str, Any] = {
            "label": label,
            "options": options,
            "selection_mode": "single",
            "label_visibility": label_visibility,
        }
        if "required" in inspect.signature(widget_fn).parameters:
            kw["required"] = True
        if format_func is not None:
            kw["format_func"] = format_func
        if key is not None:
            kw["key"] = key
        if not has_preset_state:
            kw["default"] = fallback_val
        if help is not None:
            kw["help"] = help
        if on_change is not None:
            kw["on_change"] = on_change
            if args is not None:
                kw["args"] = args
        val = widget_fn(**kw)
        resolved = val if (val in options) else fallback_val
        if shadow_key is not None:
            st.session_state[shadow_key] = resolved
        return resolved

    r_kw: dict[str, Any] = {
        "label": label,
        "options": options,
        "horizontal": True,
        "label_visibility": label_visibility,
    }
    if format_func is not None:
        r_kw["format_func"] = format_func
    if key is not None:
        r_kw["key"] = key
    if not has_preset_state:
        r_kw["index"] = options.index(fallback_val)
    if help is not None:
        r_kw["help"] = help
    if on_change is not None:
        r_kw["on_change"] = on_change
        if args is not None:
            r_kw["args"] = args
    val = st.radio(**r_kw)
    resolved = val if (val in options) else fallback_val
    if shadow_key is not None:
        st.session_state[shadow_key] = resolved
    return resolved


def _scene_touch_picker(
    label: str,
    *,
    num_scenes: int,
    default_idx: int,
    scene_labels: Sequence[str],
    pill_labels: Sequence[str],
    key: str,
    lang: str,
    page_size: int = 12,
) -> int:
    """Čist 1-vrstični izbirnik satelitskega posnetka ([◀ Prejšnji | st.selectbox | Naslednji ▶]) brez virtualne tipkovnice."""
    _ = pill_labels
    _ = page_size
    if num_scenes <= 0:
        return 0

    clamped_default = max(0, min(int(default_idx), num_scenes - 1))
    cur_raw = st.session_state.get(key, clamped_default)
    try:
        cur_idx = int(cur_raw)
    except (TypeError, ValueError):
        cur_idx = clamped_default
    if cur_idx < 0 or cur_idx >= num_scenes:
        cur_idx = clamped_default

    sb_key = f"__scene_sb_{key}"
    st.session_state[key] = cur_idx
    st.session_state[sb_key] = cur_idx

    def _step_scene(delta: int) -> None:
        nxt = max(0, min(num_scenes - 1, int(st.session_state.get(key, 0)) + delta))
        st.session_state[key] = nxt
        st.session_state[sb_key] = nxt

    def _on_sb_pick() -> None:
        picked = st.session_state.get(sb_key)
        if picked is not None:
            try:
                p_int = int(picked)
            except (TypeError, ValueError):
                p_int = cur_idx
            p_int = max(0, min(num_scenes - 1, p_int))
            st.session_state[key] = p_int

    st.markdown(f"**{label}**")
    c_prev, c_sb, c_next = st.columns([0.85, 2.5, 0.85], vertical_alignment="center")
    with c_prev:
        st.button(
            t("btn_prev_scene", lang=lang),
            width="stretch",
            disabled=(cur_idx <= 0),
            key=f"__btn_prev_{key}",
            on_click=_step_scene,
            args=(-1,),
        )
    with c_sb:
        st.selectbox(
            label,
            options=list(range(num_scenes)),
            format_func=lambda idx: f"{idx + 1}/{num_scenes} · {scene_labels[idx]}",
            key=sb_key,
            label_visibility="collapsed",
            on_change=_on_sb_pick,
        )
    with c_next:
        st.button(
            t("btn_next_scene", lang=lang),
            width="stretch",
            disabled=(cur_idx >= num_scenes - 1),
            key=f"__btn_next_{key}",
            on_click=_step_scene,
            args=(1,),
        )

    return int(st.session_state[key])


def _multi_date_touch_picker(
    label: str,
    *,
    num_scenes: int,
    pill_labels: Sequence[str],
    key: str,
    lang: str,
    page_size: int = 24,
) -> list[int]:
    """100 % dotiku prijazen več-izbirni izbirnik 2 ali 3 datumov (st.pills multi), brez virtualne tipkovnice."""
    if num_scenes <= 0:
        return []

    default_sel = [num_scenes - 1, 0] if num_scenes >= 2 else [0]
    raw_sel = st.session_state.get(key)
    if not isinstance(raw_sel, list):
        cur_sel = list(default_sel)
    else:
        cur_sel = [int(i) for i in raw_sel if isinstance(i, (int, np.integer)) and 0 <= int(i) < num_scenes]
        if not cur_sel and num_scenes >= 2:
            cur_sel = list(default_sel)
    st.session_state[key] = cur_sel

    num_pages = max(1, (num_scenes + page_size - 1) // page_size)
    active_page = 0
    if num_pages > 1:
        page_opts = list(range(num_pages))
        active_page = int(
            _touch_selector(
                t("scene_page_label", lang=lang),
                options=page_opts,
                default=0,
                format_func=lambda p: f"{p * page_size + 1}–{min(num_scenes, (p + 1) * page_size)}",
                key=f"__multi_pg_{key}",
                label_visibility="collapsed",
                use_pills=True,
            )
        )

    start_i = active_page * page_size
    end_i = min(num_scenes, start_i + page_size)
    page_indices = list(range(start_i, end_i))
    page_set = set(page_indices)
    in_page_sel = [i for i in cur_sel if i in page_set]
    off_page_sel = [i for i in cur_sel if i not in page_set]

    widget_key = f"__multi_pills_{key}_p{active_page}"
    if hasattr(st, "pills"):
        if widget_key not in st.session_state:
            st.session_state[widget_key] = in_page_sel
        picked_page = st.pills(
            label,
            options=page_indices,
            selection_mode="multi",
            format_func=lambda idx: pill_labels[idx],
            key=widget_key,
        )
        picked_page_list = [int(i) for i in (picked_page or []) if i in page_set]
    else:
        picked_page_list = [
            int(i)
            for i in st.multiselect(
                label,
                options=page_indices,
                default=in_page_sel,
                format_func=lambda idx: pill_labels[idx],
                key=widget_key,
            )
        ]

    merged = list(dict.fromkeys([*off_page_sel, *picked_page_list]))
    st.session_state[key] = merged
    return merged


def _render_html_iframe(html_str: str, height: int = 1) -> None:
    """Izriše HTML v iframe z uporabo novejšega ``st.iframe`` (brez opozoril o zastarelosti) ali ``components.html``."""
    if hasattr(st, "iframe"):
        st.iframe(html_str, height=max(1, int(height)))
    else:
        components.html(html_str, height=int(height), scrolling=False)


def _inject_tablet_no_keyboard_js() -> None:
    """Nastavi readonly + inputmode='none' na vse BaseWeb selectbox vnose (prepreči tipkovnico na tablicah)."""
    _render_html_iframe(
        """
<script>
(function() {
  try {
    const doc = window.parent.document;
    function lockSelectInputs() {
      const inputs = doc.querySelectorAll('[data-baseweb="select"] input');
      inputs.forEach((el) => {
        if (el.getAttribute('inputmode') !== 'none') {
          el.setAttribute('readonly', 'readonly');
          el.setAttribute('inputmode', 'none');
        }
      });
      doc.querySelectorAll('div[data-testid="stFileUploader"] input[type="file"], input[data-testid="stFileUploaderDropzoneInput"]').forEach((inp) => {
        var acc = (inp.getAttribute('accept') || '').toLowerCase();
        if (
          acc &&
          (acc.includes('.jpg') || acc.includes('.jpeg') || acc.includes('.png') || acc.includes('.webp') || acc.includes('.heic') || acc.includes('.heif')) &&
          !acc.includes('.geojson') &&
          !acc.includes('.json') &&
          !acc.includes('.csv') &&
          !acc.includes('.las') &&
          !acc.includes('.laz') &&
          !acc.includes('.tif')
        ) {
          if (acc !== '*/*') {
            inp.setAttribute('accept', '*/*');
          }
        }
      });
      doc.querySelectorAll('input[type="password"]').forEach((inp) => {
        if (inp.getAttribute('autocapitalize') !== 'off') inp.setAttribute('autocapitalize', 'off');
        if (inp.getAttribute('autocorrect') !== 'off') inp.setAttribute('autocorrect', 'off');
        if (inp.getAttribute('spellcheck') !== 'false') inp.setAttribute('spellcheck', 'false');
      });
      doc.querySelectorAll('section[data-testid="stSidebar"] input[type="text"]').forEach((inp) => {
        if (inp.getAttribute('autocapitalize') !== 'none') inp.setAttribute('autocapitalize', 'none');
        if (inp.getAttribute('autocorrect') !== 'off') inp.setAttribute('autocorrect', 'off');
        if (inp.getAttribute('spellcheck') !== 'false') inp.setAttribute('spellcheck', 'false');
      });
    }
    lockSelectInputs();
    if (!window.parent.__dzNoKbdObserver) {
      const observer = new MutationObserver(lockSelectInputs);
      observer.observe(doc.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['readonly', 'inputmode', 'accept', 'autocapitalize'] });
      window.parent.__dzNoKbdObserver = observer;
    }
  } catch (e) {}
})();
</script>
""",
        height=1,
    )


def _normalize_place_text(text: str) -> str:
    """Normalizira ime kraja (male črke, brez šumnikov/diakritičnih znakov) za zanesljivo ujemanje."""
    decomposed = unicodedata.normalize("NFKD", str(text or "").strip().lower())
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped).strip()


_COORD_PAIR_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s*[,;\s]+\s*([+-]?\d+(?:\.\d+)?)\s*$"
)


def _parse_direct_coords(query: str) -> tuple[float, float, str] | None:
    """Zazna prilepljene koordinate WGS84 (lat, lon) ali D96/TM (e, n > 1000)."""
    match = _COORD_PAIR_RE.match(str(query or "").strip())
    if not match:
        return None
    try:
        v1 = float(match.group(1))
        v2 = float(match.group(2))
    except ValueError:
        return None

    # D96/TM EPSG:3794 (vrednosti v metrih > 1000)
    if abs(v1) > 1000.0 and abs(v2) > 1000.0:
        try:
            lon, lat = transform_coords(v1, v2, EPSG_D96TM, EPSG_WGS84)
            if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
                return float(lat), float(lon), f"D96/TM (e = {v1:,.1f} m, n = {v2:,.1f} m)"
        except Exception:
            return None
        return None

    # WGS84 (lat, lon) v stopinjah
    if -90.0 <= v1 <= 90.0 and -180.0 <= v2 <= 180.0:
        return float(v1), float(v2), f"WGS84 ({v1:.5f}°, {v2:.5f}°)"
    return None


def _has_non_latin_script(text: str) -> bool:
    """Return True if ``text`` contains CJK/Hangul/Arabic/Hebrew/Indic/Thai characters unsupported by DejaVu Sans."""
    for ch in str(text or ""):
        cp = ord(ch)
        if (
            0x0590 <= cp <= 0x06FF  # Hebrew, Arabic
            or 0x0750 <= cp <= 0x08FF  # Arabic Ext
            or 0x0900 <= cp <= 0x109F  # Indic, Thai, Lao, Tibetan, Myanmar
            or 0x1100 <= cp <= 0x11FF  # Hangul Jamo
            or 0x1780 <= cp <= 0x17FF  # Khmer
            or 0x2E80 <= cp <= 0x33FF  # CJK Radicals, Kana, CJK Symbols
            or 0x3400 <= cp <= 0x4DBF  # CJK Ext A
            or 0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
            or 0xAC00 <= cp <= 0xD7AF  # Hangul Syllables
            or 0xF900 <= cp <= 0xFAFF  # CJK Compatibility Ideographs
            or 0xFB50 <= cp <= 0xFDFF  # Arabic Presentation Forms-A
            or 0xFE70 <= cp <= 0xFEFF  # Arabic Presentation Forms-B
            or 0xFF00 <= cp <= 0xFFEF  # Halfwidth/Fullwidth Forms
        ):
            return True
    return False


def _geocode_photon(query: str) -> tuple[float, float, str] | None:
    """Primarni spletni geokoder: Photon (Komoot), usmerjen proti Sloveniji z latiničnimi imeni."""
    headers = {
        "User-Agent": NOMINATIM_USER_AGENT,
        "Accept-Language": "sl,en;q=0.9",
    }
    params = {
        "q": query,
        "limit": 5,
        "lat": SLOVENIA_CENTER_LAT,
        "lon": SLOVENIA_CENTER_LON,
        "lang": "en",
    }
    resp = requests.get(PHOTON_SEARCH_URL, params=params, headers=headers, timeout=6)
    resp.raise_for_status()
    payload = resp.json()
    features = payload.get("features") if isinstance(payload, dict) else None
    if not isinstance(features, list) or not features:
        return None

    # Prednostno izberi zadetek v Sloveniji (countrycode == SI)
    chosen = features[0]
    for feat in features:
        props = feat.get("properties") or {}
        cc = str(props.get("countrycode", "")).upper()
        country = str(props.get("country", "")).lower()
        if cc == "SI" or "sloveni" in country:
            chosen = feat
            break

    coords = (chosen.get("geometry") or {}).get("coordinates") or []
    if len(coords) < 2:
        return None
    lon, lat = float(coords[0]), float(coords[1])
    props = chosen.get("properties") or {}
    name_parts = [
        str(props.get(k, "")).strip()
        for k in ("name", "city", "state", "county", "country")
        if str(props.get(k, "")).strip()
    ]
    dedup_parts: list[str] = []
    for p in name_parts:
        if p not in dedup_parts and not _has_non_latin_script(p):
            dedup_parts.append(p)
    display_name = ", ".join(dedup_parts) if dedup_parts else ""
    if not display_name or _has_non_latin_script(display_name):
        # Fall back to Nominatim (which supports Accept-Language: sl,en) for clean Latin names
        return None
    return lat, lon, display_name


def geocode_place_nominatim(
    query: str,
    lang: str = "sl",
) -> tuple[float, float, str] | None:
    """Rezervni geokoder 1: OpenStreetMap Nominatim API (najprej Slovenija, nato svet)."""
    clean_q = str(query or "").strip()
    if not clean_q:
        return None

    accept_lang_hdr = "en,sl;q=0.9" if lang == "en" else "sl,en;q=0.9"
    accept_lang_param = "en,sl" if lang == "en" else "sl,en"
    headers = {
        "User-Agent": NOMINATIM_USER_AGENT,
        "Accept-Language": accept_lang_hdr,
    }

    for country_filter in ("si", None):
        params: dict[str, Any] = {
            "q": clean_q,
            "format": "jsonv2",
            "limit": 1,
            "addressdetails": 0,
            "accept-language": accept_lang_param,
        }
        if country_filter:
            params["countrycodes"] = country_filter

        resp = requests.get(
            NOMINATIM_SEARCH_URL,
            params=params,
            headers=headers,
            timeout=6,
        )
        resp.raise_for_status()
        results = resp.json()
        if isinstance(results, list) and len(results) > 0:
            hit = results[0]
            lat = float(hit["lat"])
            lon = float(hit["lon"])
            display_name = str(hit.get("display_name", clean_q))
            if _has_non_latin_script(display_name):
                latin_parts = [p.strip() for p in display_name.split(",") if p.strip() and not _has_non_latin_script(p)]
                if latin_parts:
                    display_name = ", ".join(latin_parts)
                elif not _has_non_latin_script(clean_q):
                    display_name = clean_q
                else:
                    display_name = f"{lat:.4f}°, {lon:.4f}°"
            return lat, lon, display_name

    return None


def _geocode_local_slovenia(query: str) -> tuple[float, float, str] | None:
    """Rezervni geokoder 2: vgrajen seznam 45+ slovenskih krajev in naravnih znamenitosti."""
    norm_q = _normalize_place_text(query)
    if not norm_q:
        return None

    # 1. Natančno ujemanje brez šumnikov
    for place_name, (lat, lon) in SLOVENIA_PLACES_FALLBACK.items():
        if _normalize_place_text(place_name) == norm_q:
            return lat, lon, f"{place_name}, Slovenija"

    # 2. Delno ujemanje (začetek imena ali podniz)
    for place_name, (lat, lon) in SLOVENIA_PLACES_FALLBACK.items():
        norm_p = _normalize_place_text(place_name)
        if norm_p.startswith(norm_q) or norm_q in norm_p or norm_p in norm_q:
            return lat, lon, f"{place_name}, Slovenija"

    return None


@st.cache_data(ttl=3600, max_entries=32, show_spinner=False)
def geocode_place(
    query: str,
    lang: str = "sl",
) -> tuple[float, float, str] | None:
    """Zanesljiv 3-stopenjski geokoder s pametnim zaznavanjem koordinat.

    1. Pametno zaznavanje prilepljenih koordinat WGS84 (`lat, lon`) ali D96/TM (`e, n > 1000`).
    2. Primarni spletni geokoder: Photon API (Komoot, usmerjen v Slovenijo).
    3. Rezerva 1: OpenStreetMap Nominatim API.
    4. Rezerva 2: Vgrajen lokalni slovar 45+ slovenskih krajev (brez šumnikov).
    """
    clean_q = str(query or "").strip()
    if not clean_q:
        return None

    direct = _parse_direct_coords(clean_q)
    if direct is not None:
        return direct

    try:
        res_photon = _geocode_photon(clean_q)
        if res_photon is not None:
            return res_photon
    except Exception:
        pass

    try:
        res_nom = geocode_place_nominatim(clean_q, lang=lang)
        if res_nom is not None:
            return res_nom
    except Exception:
        pass

    return _geocode_local_slovenia(clean_q)


@st.cache_data(ttl=3600, max_entries=256, show_spinner=False)
def _fetch_places_autocomplete_cached(q_clean: str) -> list[tuple[str, dict[str, Any]]]:
    """Fetch ranked global Latin-script place suggestions via Photon API with Nominatim and local fallbacks."""
    q_norm = _normalize_place_text(q_clean)
    headers = {
        "User-Agent": NOMINATIM_USER_AGENT,
        "Accept-Language": "sl,en;q=0.9",
    }
    candidates: list[tuple[tuple[int, int, int, int, int], str, float, float]] = []
    seen_labels: set[str] = set()

    def _add_candidate(
        label: str,
        lat: float,
        lon: float,
        osm_val: str,
        cc: str,
        raw_idx: int,
        ptype: str = "",
    ) -> None:
        clean_lbl = str(label or "").strip()
        if not clean_lbl or _has_non_latin_script(clean_lbl):
            return
        lbl_key = _normalize_place_text(clean_lbl)
        if not lbl_key or lbl_key in seen_labels:
            return
        seen_labels.add(lbl_key)

        ov = str(osm_val or "").strip().lower()
        pt = str(ptype or "").strip().lower()
        if ov in ("capital", "city") or (
            pt == "city" and ov not in ("town", "village", "hamlet", "suburb", "quarter", "county", "municipality")
        ):
            type_rank = 0
        elif ov in ("town", "state", "country"):
            type_rank = 1
        elif ov in ("municipality", "borough", "province", "administrative", "district"):
            type_rank = 2
        elif ov in ("village", "suburb", "quarter", "county", "hamlet"):
            type_rank = 3
        else:
            type_rank = 4

        first_part_norm = _normalize_place_text(clean_lbl.split(",")[0])
        if q_norm and first_part_norm == q_norm:
            exact_rank = 0
        elif q_norm and first_part_norm.startswith(q_norm):
            exact_rank = 1
        else:
            exact_rank = 2
        major_exact_rank = 0 if (exact_rank == 0 and type_rank <= 1) else 1
        si_rank = 0 if str(cc or "").upper() == "SI" else 1
        candidates.append(
            ((major_exact_rank, type_rank, exact_rank, si_rank, raw_idx), clean_lbl, float(lat), float(lon))
        )

    # 1. Primary fast type-ahead: Photon (Komoot) global API
    try:
        resp = requests.get(
            PHOTON_SEARCH_URL,
            params={"q": q_clean, "limit": 10, "lang": "en"},
            headers=headers,
            timeout=2.5,
        )
        resp.raise_for_status()
        payload = resp.json()
        features = payload.get("features") if isinstance(payload, dict) else None
        if isinstance(features, list):
            for idx_f, feat in enumerate(features):
                coords = (feat.get("geometry") or {}).get("coordinates") or []
                if len(coords) < 2:
                    continue
                lon_f, lat_f = float(coords[0]), float(coords[1])
                props = feat.get("properties") or {}
                raw_parts = [
                    str(props.get(k, "")).strip()
                    for k in ("name", "city", "state", "county", "country")
                    if str(props.get(k, "")).strip()
                ]
                dedup_parts: list[str] = []
                seen_parts_l: set[str] = set()
                for part in raw_parts:
                    if _has_non_latin_script(part):
                        continue
                    pl = part.lower()
                    if pl not in seen_parts_l:
                        seen_parts_l.add(pl)
                        dedup_parts.append(part)
                if not dedup_parts:
                    continue
                # Keep Google-Maps-style compact label (up to 3 distinct levels: Place, State/Region, Country)
                if len(dedup_parts) > 3:
                    label_parts = [dedup_parts[0], dedup_parts[1], dedup_parts[-1]]
                else:
                    label_parts = dedup_parts
                label = ", ".join(label_parts)
                _add_candidate(
                    label=label,
                    lat=lat_f,
                    lon=lon_f,
                    osm_val=str(props.get("osm_value") or ""),
                    cc=str(props.get("countrycode") or ""),
                    raw_idx=idx_f,
                    ptype=str(props.get("type") or ""),
                )
    except Exception:
        pass

    # 2. Secondary fallback: OpenStreetMap Nominatim
    if not candidates:
        try:
            resp_n = requests.get(
                NOMINATIM_SEARCH_URL,
                params={
                    "q": q_clean,
                    "format": "jsonv2",
                    "limit": 5,
                    "addressdetails": 0,
                    "accept-language": "sl,en",
                },
                headers=headers,
                timeout=3.5,
            )
            resp_n.raise_for_status()
            rows_n = resp_n.json()
            if isinstance(rows_n, list):
                for idx_n, hit in enumerate(rows_n):
                    lat_n = float(hit["lat"])
                    lon_n = float(hit["lon"])
                    disp = str(hit.get("display_name") or "").strip()
                    parts_n = [p.strip() for p in disp.split(",") if p.strip() and not _has_non_latin_script(p)]
                    if not parts_n:
                        continue
                    label_n = ", ".join(parts_n[:3] if len(parts_n) <= 3 else [parts_n[0], parts_n[1], parts_n[-1]])
                    _add_candidate(
                        label=label_n,
                        lat=lat_n,
                        lon=lon_n,
                        osm_val=str(hit.get("addresstype") or hit.get("type") or ""),
                        cc="",
                        raw_idx=idx_n,
                        ptype=str(hit.get("type") or ""),
                    )
        except Exception:
            pass

    # 3. Local Slovenia fallback when offline
    if not candidates and q_norm:
        for idx_l, (place_name, (lat_l, lon_l)) in enumerate(SLOVENIA_PLACES_FALLBACK.items()):
            pn = _normalize_place_text(place_name)
            if pn.startswith(q_norm) or q_norm in pn:
                _add_candidate(
                    label=f"{place_name}, Slovenia",
                    lat=float(lat_l),
                    lon=float(lon_l),
                    osm_val="town",
                    cc="SI",
                    raw_idx=idx_l,
                    ptype="city",
                )

    candidates.sort(key=lambda item: item[0])
    out: list[tuple[str, dict[str, Any]]] = []
    for _rank, lbl, lat_v, lon_v in candidates[:6]:
        out.append((lbl, {"lat": round(lat_v, 6), "lon": round(lon_v, 6), "name": lbl}))
    return out


def _search_places_autocomplete(searchterm: str) -> list[tuple[str, dict[str, Any]]]:
    """Live Google-Maps-style global place/coordinate autocomplete callback for `st_searchbox`."""
    clean_q = str(searchterm or "").strip()
    if len(clean_q) < 2:
        return []

    direct = _parse_direct_coords(clean_q)
    if direct is not None:
        d_lat, d_lon, d_name = direct
        return [
            (
                f"📍 Koordinate: {d_name}",
                {"lat": round(float(d_lat), 6), "lon": round(float(d_lon), 6), "name": d_name},
            )
        ]

    return _fetch_places_autocomplete_cached(clean_q)


def _resolve_raw_place_text(raw_text: str, lang: str = "sl") -> dict[str, Any] | None:
    """Resolve raw un-clicked submit text to the top ranked suggestion (never a lesser county)."""
    clean_q = str(raw_text or "").strip()
    if not clean_q:
        return None
    hits = _search_places_autocomplete(clean_q)
    if hits:
        return dict(hits[0][1])
    geo = geocode_place(clean_q, lang=lang)
    if geo is not None:
        lat_g, lon_g, name_g = geo
        return {"lat": round(float(lat_g), 6), "lon": round(float(lon_g), 6), "name": str(name_g)}
    return None


def _radius_to_zoom(radius_m: float) -> int:
    """Compute a Leaflet zoom level that comfortably frames an AOI of ``radius_m``."""
    r = float(radius_m)
    if r <= 750.0:
        return 14
    if r <= 1500.0:
        return 13
    if r <= 3500.0:
        return 12
    if r <= 7000.0:
        return 11
    if r <= 15000.0:
        return 10
    if r <= 35000.0:
        return 9
    if r <= 75000.0:
        return 8
    if r <= 160000.0:
        return 7
    if r <= 250000.0:
        return 6
    if r <= 550000.0:
        return 5
    return 4


def _bbox_4326_to_equiv_radius_m(
    bbox_4326: Sequence[float] | None,
    fallback_m: float = 2000.0,
) -> float:
    """Approximate half-span in meters for a ``[min_lon, min_lat, max_lon, max_lat]`` bbox."""
    if not bbox_4326 or len(bbox_4326) < 4:
        return float(fallback_m)
    try:
        min_lon, min_lat, max_lon, max_lat = [float(v) for v in bbox_4326[:4]]
        half_lat_m = 0.5 * abs(max_lat - min_lat) * 111320.0
        c_lat = 0.5 * (min_lat + max_lat)
        half_lon_m = (
            0.5
            * abs(max_lon - min_lon)
            * 111320.0
            * max(0.15, math.cos(math.radians(c_lat)))
        )
        return max(200.0, max(half_lat_m, half_lon_m))
    except (TypeError, ValueError):
        return float(fallback_m)


def _request_aoi_map_recenter(zoom: int | None = None) -> None:
    """Trigger a one-shot camera recenter/fit on the next AOI st_folium render."""
    st.session_state["aoi_camera_epoch"] = int(st.session_state.get("aoi_camera_epoch", 1)) + 1
    st.session_state["aoi_camera_zoom_override"] = int(zoom) if zoom is not None else None
    st.session_state["_map_recenter_needed"] = True


def _request_gnss_map_recenter() -> None:
    """Trigger a one-shot camera recenter on the next GNSS st_folium render."""
    st.session_state["gnss_camera_epoch"] = int(st.session_state.get("gnss_camera_epoch", 1)) + 1


def _resolve_st_folium_camera(
    map_key: str,
    *,
    target_lat: float,
    target_lon: float,
    target_zoom: int,
    camera_epoch: int,
    radius_sig: int | None = None,
) -> tuple[list[float] | None, int | float | None]:
    """Return ``(center, zoom)`` ONLY on fresh mount, explicit recenter epoch, or radius change."""
    is_fresh_mount = st.session_state.get("_last_rendered_map_key") != map_key
    st.session_state["_last_rendered_map_key"] = map_key
    cam_state = st.session_state.setdefault(f"_map_cam_state_{map_key}", {})
    epoch_changed = cam_state.get("epoch") != int(camera_epoch)
    radius_changed = (
        radius_sig is not None
        and cam_state.get("radius_sig") is not None
        and cam_state.get("radius_sig") != int(radius_sig)
    )
    recenter_now = is_fresh_mount or epoch_changed or radius_changed
    cam_state["epoch"] = int(camera_epoch)
    if radius_sig is not None:
        cam_state["radius_sig"] = int(radius_sig)
    if not recenter_now:
        return None, None

    eff_center: list[float] = [round(float(target_lat), 6), round(float(target_lon), 6)]
    eff_zoom: int | float = int(target_zoom)
    if not is_fresh_mount:
        if eff_center == cam_state.get("last_sent_center"):
            eff_center = [round(float(target_lat) + 1e-6, 7), round(float(target_lon), 6)]
        if eff_zoom == cam_state.get("last_sent_zoom"):
            eff_zoom = float(int(target_zoom)) + 0.001

    cam_state["last_sent_center"] = eff_center
    cam_state["last_sent_zoom"] = eff_zoom
    st.session_state["_map_recenter_needed"] = False
    if map_key.endswith("_interactive_aoi_map") or "_aoi_draw_map_" in map_key:
        st.session_state["aoi_camera_zoom_override"] = None
    return eff_center, eff_zoom


def _jump_to_location(lat: float, lon: float, label: str, zoom: int = 12) -> None:
    """Premakne središče glavnega zemljevida na ``(lat, lon)``, posodobi AOI in prikaže potrditev."""
    e_val, n_val = transform_coords(lon, lat, EPSG_WGS84, EPSG_D96TM)
    st.session_state["map_lat"] = round(float(lat), 6)
    st.session_state["map_lon"] = round(float(lon), 6)
    cur_r = float(st.session_state.get("map_radius_m", 2000))
    eff_z = min(int(zoom), _radius_to_zoom(cur_r))
    st.session_state["map_zoom"] = eff_z
    st.session_state["ws1_map_zoom"] = eff_z
    st.session_state["ws2_map_zoom"] = eff_z
    st.session_state["live_map_zoom"] = eff_z
    _request_aoi_map_recenter(zoom=eff_z)
    st.session_state["pending_aoi_mode"] = "map"
    st.session_state["active_location_label"] = str(label).split(",")[0].strip() or str(label)
    st.session_state["geocoded_place_msg"] = t(
        "loc_jumped_banner",
        name=label,
        e=e_val,
        n=n_val,
        lat=float(lat),
        lon=float(lon),
    )
    st.rerun()


def _format_tile_label(tile: str, sensor: str = SENSOR_S2) -> str:
    clean = str(tile or "").strip()
    if not clean:
        return "—"
    if sensor == SENSOR_S2:
        parts = [p.strip() for p in clean.split("+") if p.strip()]
        formatted = [p if p.startswith("T") else f"T{p}" for p in parts]
        return " + ".join(formatted) if formatted else "—"
    return clean


def _d96tm_corners_to_wgs84_polygon(
    bbox_metric: list[float],
    metric_crs: int | str = EPSG_D96TM,
) -> list[list[float]]:
    min_e, min_n, max_e, max_n = bbox_metric
    corners_metric = [
        (min_e, min_n),
        (max_e, min_n),
        (max_e, max_n),
        (min_e, max_n),
        (min_e, min_n),
    ]
    poly_latlon: list[list[float]] = []
    for e_val, n_val in corners_metric:
        lon, lat = transform_coords(e_val, n_val, metric_crs, EPSG_WGS84)
        poly_latlon.append([lat, lon])
    return poly_latlon


def _polygon_bounds_to_bboxes(
    poly_geom_4326: dict[str, Any],
) -> tuple[list[float], list[float], float, float]:
    """Izračuna WGS84 in lokalni metrični okvir (D96/TM v SLO / lokalni UTM po svetu) ter središče."""
    geom = shape(poly_geom_4326)
    min_lon, min_lat, max_lon, max_lat = geom.bounds
    bbox_4326 = [float(min_lon), float(min_lat), float(max_lon), float(max_lat)]
    centroid = geom.centroid
    metric_crs, _ = get_best_metric_crs(float(centroid.y), float(centroid.x), mode="auto")
    e1, n1 = transform_coords(min_lon, min_lat, EPSG_WGS84, metric_crs)
    e2, n2 = transform_coords(max_lon, max_lat, EPSG_WGS84, metric_crs)
    bbox_metric = [min(e1, e2), min(n1, n2), max(e1, e2), max(n1, n2)]
    return bbox_4326, bbox_metric, float(centroid.y), float(centroid.x)


def _extract_drawn_polygon(map_out: Any) -> dict[str, Any] | None:
    """Izvleče zadnji narisani Polygon/MultiPolygon iz povratnih podatkov st_folium."""
    if not isinstance(map_out, dict):
        return None

    candidates: list[dict[str, Any]] = []
    last_active = map_out.get("last_active_drawing")
    if isinstance(last_active, dict):
        candidates.append(last_active)

    all_drawings = map_out.get("all_drawings")
    if isinstance(all_drawings, list):
        for item in reversed(all_drawings):
            if isinstance(item, dict):
                candidates.append(item)

    for feat in candidates:
        geom_obj = feat.get("geometry") if feat.get("type") == "Feature" else feat
        if isinstance(geom_obj, dict) and geom_obj.get("type") in ("Polygon", "MultiPolygon"):
            try:
                shp = shape(geom_obj)
                if not shp.is_empty and shp.area > 0:
                    return mapping(shp)
            except Exception:
                continue
    return None


def _add_standard_basemaps(
    fmap: folium.Map,
    *,
    active_key: str = "satellite",
    lang: str = "sl",
) -> None:
    """Dodaj vse 3 standardne podlage (Satelit Esri, Topografska OpenTopoMap, OpenStreetMap) v Leaflet LayerControl."""
    eff_key = active_key if active_key in BASEMAP_SPECS else "satellite"
    for k in BASEMAP_KEYS:
        spec = BASEMAP_SPECS[k]
        tile_kwargs: dict[str, Any] = {
            "tiles": spec["tiles"],
            "name": t(spec["label_key"], lang=lang),
            "overlay": False,
            "control": True,
            "show": (k == eff_key),
            "max_zoom": int(spec["max_zoom"]),
        }
        if spec["attr"]:
            tile_kwargs["attr"] = spec["attr"]
        folium.TileLayer(**tile_kwargs).add_to(fmap)
    from map_overlay import add_gurs_dof_basemap

    add_gurs_dof_basemap(fmap, lang=lang, show=False)


def _create_base_folium_map(
    center_lat: float,
    center_lon: float,
    zoom_start: int = 10,
    basemap_key: str = "satellite",
) -> folium.Map:
    """Ustvari Folium zemljevid z vsemi 3 podlagami (Satelit / Topografska / OSM) v Leaflet LayerControl."""
    active_key = basemap_key if basemap_key in BASEMAP_SPECS else "satellite"
    max_z = max(int(BASEMAP_SPECS[k]["max_zoom"]) for k in BASEMAP_KEYS)
    clamped_zoom = max(1, min(int(zoom_start), max_z))

    fmap = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=clamped_zoom,
        tiles=None,
        control_scale=True,
        max_zoom=max_z,
    )
    _add_standard_basemaps(
        fmap,
        active_key=active_key,
        lang=str(st.session_state.get("lang", "sl")),
    )
    return fmap


def _build_aoi_folium_map(
    center_lat: float,
    center_lon: float,
    bbox_3794: list[float] | None = None,
    bbox_4326: list[float] | None = None,
    polygon_geojson_4326: dict[str, Any] | None = None,
    zoom_start: int = 10,
    interactive_hint: bool = True,
    basemap_key: str = "satellite",
) -> folium.Map:
    """Ustvari Folium zemljevid s kartografsko oznako AOI v temno petrol-zeleni barvi."""
    fmap = _create_base_folium_map(
        center_lat=center_lat,
        center_lon=center_lon,
        zoom_start=zoom_start,
        basemap_key=basemap_key,
    )

    _ = interactive_hint

    if polygon_geojson_4326 is not None:
        folium.GeoJson(
            data={"type": "Feature", "geometry": polygon_geojson_4326, "properties": {}},
            name="AOI",
            style_function=lambda _feat: {
                "color": "#0F766E",
                "weight": 2.5,
                "fillColor": "#0F766E",
                "fillOpacity": 0.22,
                "interactive": False,
            },
            interactive=False,
        ).add_to(fmap)
    elif bbox_3794 is not None:
        eff_map_crs, _ = get_best_metric_crs(float(center_lat), float(center_lon), mode="auto")
        poly_coords = _d96tm_corners_to_wgs84_polygon(bbox_3794, metric_crs=eff_map_crs)
        folium.Polygon(
            locations=poly_coords,
            color="#0F766E",
            weight=2.5,
            fill=True,
            fill_color="#0F766E",
            fill_opacity=0.18,
            interactive=False,
        ).add_to(fmap)
    elif bbox_4326 is not None:
        min_lon, min_lat, max_lon, max_lat = bbox_4326
        folium.Rectangle(
            bounds=[[min_lat, min_lon], [max_lat, max_lon]],
            color="#0F766E",
            weight=2.5,
            fill=True,
            fill_color="#0F766E",
            fill_opacity=0.18,
            interactive=False,
        ).add_to(fmap)

    folium.CircleMarker(
        location=[center_lat, center_lon],
        radius=6,
        color="#0F172A",
        weight=2,
        fill=True,
        fill_color="#0F766E",
        fill_opacity=0.95,
        interactive=False,
    ).add_to(fmap)

    MeasureControl(
        position="topleft",
        primary_length_unit="meters",
        secondary_length_unit="kilometers",
        primary_area_unit="hectares",
        secondary_area_unit="sqkilometers",
    ).add_to(fmap)

    folium.LayerControl(position="topright", collapsed=True).add_to(fmap)
    return fmap


def _build_draw_folium_map(
    center_lat: float,
    center_lon: float,
    existing_polygon_4326: dict[str, Any] | None = None,
    zoom_start: int = 11,
    basemap_key: str = "satellite",
) -> folium.Map:
    """Ustvari interaktivni Folium zemljevid z orodjem Draw (poligon in pravokotnik)."""
    fmap = _create_base_folium_map(
        center_lat=center_lat,
        center_lon=center_lon,
        zoom_start=zoom_start,
        basemap_key=basemap_key,
    )

    if existing_polygon_4326 is not None:
        folium.GeoJson(
            data={"type": "Feature", "geometry": existing_polygon_4326, "properties": {}},
            name="AOI",
            style_function=lambda _feat: {
                "color": "#0F766E",
                "weight": 2.5,
                "fillColor": "#0F766E",
                "fillOpacity": 0.22,
                "interactive": False,
            },
            interactive=False,
        ).add_to(fmap)

    Draw(
        export=False,
        position="topleft",
        draw_options={
            "polyline": False,
            "circle": False,
            "circlemarker": False,
            "marker": False,
            "polygon": {
                "allowIntersection": False,
                "shapeOptions": {
                    "color": "#0F766E",
                    "weight": 2.5,
                    "fillColor": "#0F766E",
                    "fillOpacity": 0.22,
                },
            },
            "rectangle": {
                "shapeOptions": {
                    "color": "#0F766E",
                    "weight": 2.5,
                    "fillColor": "#0F766E",
                    "fillOpacity": 0.22,
                },
            },
        },
        edit_options={"edit": True, "remove": True},
    ).add_to(fmap)

    folium.LayerControl(position="topright", collapsed=True).add_to(fmap)

    MeasureControl(
        position="topright",
        primary_length_unit="meters",
        secondary_length_unit="kilometers",
        primary_area_unit="hectares",
        secondary_area_unit="sqkilometers",
    ).add_to(fmap)

    return fmap


def _build_aoi_base_map(
    basemap_key: str = "satellite",
    lang: str | None = None,
) -> folium.Map:
    """Static Folium base map (constant JS hash) so pan/zoom/clicks never reload the iframe."""
    active_key = basemap_key if basemap_key in BASEMAP_SPECS else "satellite"
    max_z = max(int(BASEMAP_SPECS[k]["max_zoom"]) for k in BASEMAP_KEYS)
    eff_lang = str(lang if lang is not None else st.session_state.get("lang", "sl"))
    fmap = folium.Map(
        location=[SLOVENIA_CENTER_LAT, SLOVENIA_CENTER_LON],
        zoom_start=10,
        tiles=None,
        control_scale=True,
        max_zoom=max_z,
    )
    _add_standard_basemaps(fmap, active_key=active_key, lang=eff_lang)
    Fullscreen(position="topleft").add_to(fmap)
    MeasureControl(
        position="topleft",
        primary_length_unit="meters",
        secondary_length_unit="kilometers",
        primary_area_unit="hectares",
        secondary_area_unit="sqkilometers",
    ).add_to(fmap)
    folium.LayerControl(position="topright", collapsed=True).add_to(fmap)
    return fmap


def _build_aoi_overlay_feature_group(
    *,
    center_lat: float,
    center_lon: float,
    bbox_3794: list[float] | None = None,
    bbox_4326: list[float] | None = None,
    polygon_geojson_4326: dict[str, Any] | None = None,
) -> folium.FeatureGroup:
    """Dynamic click-through AOI overlay FeatureGroup redrawn in-place by st_folium."""
    fg = folium.FeatureGroup(name="AOI")
    if polygon_geojson_4326 is not None:
        folium.GeoJson(
            data={"type": "Feature", "geometry": polygon_geojson_4326, "properties": {}},
            name="AOI",
            style_function=lambda _feat: {
                "color": "#0F766E",
                "weight": 2.5,
                "fillColor": "#0F766E",
                "fillOpacity": 0.22,
                "interactive": False,
            },
            interactive=False,
        ).add_to(fg)
    elif bbox_3794 is not None:
        eff_map_crs, _ = get_best_metric_crs(float(center_lat), float(center_lon), mode="auto")
        poly_coords = _d96tm_corners_to_wgs84_polygon(bbox_3794, metric_crs=eff_map_crs)
        folium.Polygon(
            locations=poly_coords,
            color="#0F766E",
            weight=2.5,
            fill=True,
            fill_color="#0F766E",
            fill_opacity=0.18,
            interactive=False,
        ).add_to(fg)
    elif bbox_4326 is not None:
        min_lon, min_lat, max_lon, max_lat = bbox_4326
        folium.Rectangle(
            bounds=[[min_lat, min_lon], [max_lat, max_lon]],
            color="#0F766E",
            weight=2.5,
            fill=True,
            fill_color="#0F766E",
            fill_opacity=0.18,
            interactive=False,
        ).add_to(fg)

    folium.CircleMarker(
        location=[center_lat, center_lon],
        radius=6,
        color="#0F172A",
        weight=2,
        fill=True,
        fill_color="#0F766E",
        fill_opacity=0.95,
        interactive=False,
    ).add_to(fg)
    return fg


def _build_draw_base_map(
    basemap_key: str = "satellite",
    lang: str | None = None,
) -> folium.Map:
    """Static Folium base map with Draw plugin (constant JS hash)."""
    active_key = basemap_key if basemap_key in BASEMAP_SPECS else "satellite"
    max_z = max(int(BASEMAP_SPECS[k]["max_zoom"]) for k in BASEMAP_KEYS)
    eff_lang = str(lang if lang is not None else st.session_state.get("lang", "sl"))
    fmap = folium.Map(
        location=[SLOVENIA_CENTER_LAT, SLOVENIA_CENTER_LON],
        zoom_start=11,
        tiles=None,
        control_scale=True,
        max_zoom=max_z,
    )
    _add_standard_basemaps(fmap, active_key=active_key, lang=eff_lang)
    Fullscreen(position="topleft").add_to(fmap)
    Draw(
        export=False,
        position="topleft",
        draw_options={
            "polyline": False,
            "circle": False,
            "circlemarker": False,
            "marker": False,
            "polygon": {
                "allowIntersection": False,
                "shapeOptions": {
                    "color": "#0F766E",
                    "weight": 2.5,
                    "fillColor": "#0F766E",
                    "fillOpacity": 0.22,
                },
            },
            "rectangle": {
                "shapeOptions": {
                    "color": "#0F766E",
                    "weight": 2.5,
                    "fillColor": "#0F766E",
                    "fillOpacity": 0.22,
                },
            },
        },
        edit_options={"edit": True, "remove": True},
    ).add_to(fmap)
    folium.LayerControl(position="topright", collapsed=True).add_to(fmap)
    MeasureControl(
        position="topright",
        primary_length_unit="meters",
        secondary_length_unit="kilometers",
        primary_area_unit="hectares",
        secondary_area_unit="sqkilometers",
    ).add_to(fmap)
    return fmap


def _build_draw_overlay_feature_group(
    existing_polygon_4326: dict[str, Any] | None,
) -> folium.FeatureGroup:
    """Dynamic AOI polygon FeatureGroup for the Draw map."""
    fg = folium.FeatureGroup(name="AOI")
    if existing_polygon_4326 is not None:
        folium.GeoJson(
            data={"type": "Feature", "geometry": existing_polygon_4326, "properties": {}},
            name="AOI",
            style_function=lambda _feat: {
                "color": "#0F766E",
                "weight": 2.5,
                "fillColor": "#0F766E",
                "fillOpacity": 0.22,
                "interactive": False,
            },
            interactive=False,
        ).add_to(fg)
    return fg


def _build_gnss_station_base_map(lang: str = "sl") -> folium.Map:
    """Static Folium base map for GNSS station picker (constant JS hash)."""
    fmap = folium.Map(
        location=[SLOVENIA_CENTER_LAT, SLOVENIA_CENTER_LON],
        zoom_start=14,
        tiles=None,
        control_scale=True,
        scrollWheelZoom=True,
        max_zoom=19,
    )
    Fullscreen(position="topleft").add_to(fmap)
    _add_standard_basemaps(fmap, active_key="satellite", lang=lang)
    folium.LayerControl(position="topright", collapsed=True).add_to(fmap)
    return fmap


def _build_gnss_station_overlay_fg(lat: float, lon: float) -> folium.FeatureGroup:
    """Dynamic GNSS station pin + 100 m reference circle FeatureGroup."""
    fg = folium.FeatureGroup(name="GNSS Station")
    folium.Marker(
        location=[lat, lon],
        icon=folium.Icon(color="red", icon="crosshairs", prefix="fa"),
        interactive=False,
    ).add_to(fg)
    folium.Circle(
        location=[lat, lon],
        radius=100,
        color="#0F766E",
        weight=2,
        fill=True,
        fill_opacity=0.10,
        interactive=False,
    ).add_to(fg)
    return fg


def _parse_geojson_aoi(
    uploaded_file: Any,
    fallback_radius_m: float = 2000.0,
) -> tuple[list[float], list[float], dict[str, Any] | None]:
    """Prebere naložen GeoJSON in vrne ``(bbox_4326, bbox_3794, polygon_geojson_4326)``."""
    raw_text = uploaded_file.getvalue().decode("utf-8")
    data = json.loads(raw_text)

    geoms = []
    gtype = data.get("type")
    if gtype == "FeatureCollection":
        for feat in data.get("features", []):
            geom_obj = feat.get("geometry")
            if geom_obj:
                geoms.append(shape(geom_obj))
    elif gtype == "Feature":
        geom_obj = data.get("geometry")
        if geom_obj:
            geoms.append(shape(geom_obj))
    elif gtype in {
        "Polygon",
        "MultiPolygon",
        "Point",
        "MultiPoint",
        "LineString",
        "MultiLineString",
        "GeometryCollection",
    }:
        geoms.append(shape(data))
    else:
        raise ValueError(t("geojson_type_error", gtype=gtype))

    if not geoms:
        raise ValueError(t("geojson_empty_error"))

    merged = unary_union(geoms)
    min_x, min_y, max_x, max_y = merged.bounds

    if not (
        -180.0 <= min_x <= 180.0
        and -180.0 <= max_x <= 180.0
        and -90.0 <= min_y <= 90.0
        and -90.0 <= max_y <= 90.0
    ):
        raise ValueError(t("geojson_crs_error"))

    if min_x == max_x or min_y == max_y:
        b4326, b3794 = bbox_from_point_wgs84(
            0.5 * (min_y + max_y),
            0.5 * (min_x + max_x),
            fallback_radius_m,
        )
        return b4326, b3794, None

    bbox_4326 = [float(min_x), float(min_y), float(max_x), float(max_y)]
    e1, n1 = transform_coords(min_x, min_y, EPSG_WGS84, EPSG_D96TM)
    e2, n2 = transform_coords(max_x, max_y, EPSG_WGS84, EPSG_D96TM)
    bbox_3794 = [min(e1, e2), min(n1, n2), max(e1, e2), max(n1, n2)]
    poly_dict = mapping(merged) if merged.geom_type in ("Polygon", "MultiPolygon") else None
    return bbox_4326, bbox_3794, poly_dict


# ---------------------------------------------------------------------------
# Interaktivni Plotly rastrski prikazovalnik (fiksna višina, zoom/pan, 1:1, sever zgoraj)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _mpl_to_plotly_colorscale(cmap_name: str, n: int = 32) -> list[list[Any]]:
    """Pretvori Matplotlib barvno lestvico v Plotly colorscale brez vijoličnih odtenkov."""
    cmap = matplotlib.colormaps[cmap_name]
    scale: list[list[Any]] = []
    for i in range(n):
        frac = float(i) / float(n - 1)
        r, g, b, _ = cmap(frac)
        scale.append([round(frac, 4), f"rgb({int(r * 255)},{int(g * 255)},{int(b * 255)})"])
    return scale


def _axis_labels_for_crs(target_crs: str) -> tuple[str, str]:
    if target_crs == CRS_D96TM:
        return t("axis_e_d96"), t("axis_n_d96")
    crs_lbl = format_crs_label(target_crs, short=False)
    return t("axis_e_utm_dyn", crs_label=crs_lbl), t("axis_n_utm_dyn", crs_label=crs_lbl)


def _stretch_channel(
    arr: np.ndarray,
    use_percentile_stretch: bool = True,
    fixed_range: tuple[float, float] = (0.0, 0.35),
    gamma: float = 1.0,
) -> np.ndarray:
    finite_vals = arr[np.isfinite(arr)]
    if finite_vals.size == 0:
        return np.zeros_like(arr, dtype=np.float32)

    eff_gamma = float(gamma)
    if use_percentile_stretch:
        is_opt_refl = bool(
            float(np.percentile(finite_vals, 99.0)) <= 1.25 and float(finite_vals.min()) >= -0.05
        )
        bright_frac = float(np.mean(finite_vals > 0.45)) if is_opt_refl else 0.0
        if is_opt_refl and bright_frac > 0.10:
            p_low, p_high = np.percentile(finite_vals, [1.0, 95.0])
            land_vals = finite_vals[finite_vals <= 0.45]
            if land_vals.size >= max(16, int(0.20 * finite_vals.size)):
                land_p98 = float(np.percentile(land_vals, 98.0))
                p_high = min(float(p_high), max(land_p98 * 1.20, 0.25))
            if abs(eff_gamma - 1.0) < 1e-6:
                eff_gamma = 1.25
        else:
            p_low, p_high = np.percentile(finite_vals, [2.0, 98.0])
        if p_high <= p_low:
            p_low, p_high = float(finite_vals.min()), float(finite_vals.max())
    else:
        p_low, p_high = fixed_range

    denom = max(float(p_high - p_low), 1e-6)
    stretched = np.clip((arr - np.float32(p_low)) / np.float32(denom), 0.0, 1.0)
    if eff_gamma != 1.0 and eff_gamma > 0:
        stretched = np.power(np.clip(stretched, 0.0, 1.0), np.float32(1.0 / eff_gamma))
    return stretched.astype(np.float32, copy=False)


def _compose_rgb_uint8(
    ds: xr.Dataset,
    bands: list[str],
    use_percentile_stretch: bool = True,
    gamma: float = 1.0,
    fixed_ranges: list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """Sestavi 3-kanalno sliko ``uint8 (H, W, 3)`` za interaktivni ``px.imshow``.

    Neveljavni piksli (npr. zunaj narisanega poligona) dobijo nevtralno svetlo
    kartografsko ozadje ``#F1F5F9`` (`241, 245, 249`).
    """
    channels: list[np.ndarray] = []
    valid_union = np.ones(ds[bands[0]].shape, dtype=bool)
    for b in bands:
        arr = ds[b].values.astype(np.float32, copy=False)
        valid_union &= np.isfinite(arr)
        channels.append(arr)

    bg_rgb = (241, 245, 249)
    if len(channels) == 3 and use_percentile_stretch and is_natural_rgb_bands(bands):
        eff_g = 1.18 if abs(float(gamma) - 1.0) < 1e-6 else float(gamma)
        return stretch_natural_rgb_uint8(
            channels[0],
            channels[1],
            channels[2],
            valid_mask=valid_union,
            gamma=eff_g,
            bg_rgb=bg_rgb,
        )

    uint8_channels: list[np.ndarray] = []
    for idx, arr in enumerate(channels):
        f_range = fixed_ranges[idx] if (fixed_ranges and idx < len(fixed_ranges)) else (0.0, 0.35)
        stretched = _stretch_channel(
            arr,
            use_percentile_stretch=use_percentile_stretch,
            fixed_range=f_range,
            gamma=gamma,
        )
        ch_u8 = np.where(
            valid_union,
            np.clip(np.round(stretched * 255.0), 0, 255),
            bg_rgb[idx],
        ).astype(np.uint8)
        uint8_channels.append(ch_u8)

    return np.stack(uint8_channels, axis=-1)


def render_interactive_raster_plotly(
    *,
    mode: str,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    title: str,
    target_crs: str,
    rgb_uint8: np.ndarray | None = None,
    z_data: np.ndarray | None = None,
    cmap_name: str = "RdYlGn",
    colorscale_override: list[list[Any]] | None = None,
    zmin: float | None = None,
    zmax: float | None = None,
    cbar_title: str = "",
    unit_suffix: str = "",
    show_scale: bool = True,
    height: int = PLOTLY_VIEWER_HEIGHT,
) -> go.Figure:
    """Ustvari interaktivni Plotly prikazovalnik z fiksno višino, zoom/pan in 1:1 merilom.

    Zagotavlja pravilno orientacijo **sever zgoraj (north-up)** tako, da večje
    vrednosti severne koordinate ``n [m]`` ležijo na vrhu prikaza (`autorange=True`).
    """
    x_label, y_label = _axis_labels_for_crs(target_crs)
    x_vals = np.asarray(x_coords, dtype=np.float64)
    y_vals = np.asarray(y_coords, dtype=np.float64)

    if mode == "rgb" and rgb_uint8 is not None:
        img = rgb_uint8
        # Če bi bile y koordinate naraščajoče, obrnemo vrstice, da je sever vedno zgoraj
        if y_vals.size > 1 and y_vals[0] < y_vals[-1]:
            img = img[::-1, :, :]
            y_vals = y_vals[::-1]

        fig = px.imshow(img, x=x_vals, y=y_vals)
        fig.update_traces(
            hovertemplate=(
                "<b>e</b>: %{x:,.1f} m<br>"
                "<b>n</b>: %{y:,.1f} m<br>"
                "<b>RGB</b>: (%{z})<extra></extra>"
            )
        )
    elif z_data is not None:
        cscale = (
            colorscale_override
            if colorscale_override is not None
            else _mpl_to_plotly_colorscale(cmap_name)
        )
        metric_lbl = cbar_title or "Value"
        fig = go.Figure(
            data=go.Heatmap(
                z=z_data,
                x=x_vals,
                y=y_vals,
                colorscale=cscale,
                zmin=zmin,
                zmax=zmax,
                showscale=show_scale,
                colorbar=dict(
                    title=dict(text=cbar_title, font=dict(size=12, color="#0F172A")),
                    tickfont=dict(size=11, color="#334155"),
                    thickness=16,
                    len=0.88,
                ),
                hoverongaps=False,
                hovertemplate=(
                    "<b>e</b>: %{x:,.1f} m<br>"
                    "<b>n</b>: %{y:,.1f} m<br>"
                    f"<b>{metric_lbl}</b>: %{{z:.3f}}{unit_suffix}<extra></extra>"
                ),
            )
        )
    else:
        raise ValueError("render_interactive_raster_plotly requires either rgb_uint8 or z_data.")

    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=14, color="#0F172A"),
            x=0.01,
            xanchor="left",
        ),
        xaxis=dict(
            title=dict(text=x_label, font=dict(size=12, color="#0F172A")),
            tickformat=",.0f",
            gridcolor="#CBD5E1",
            zeroline=False,
            constrain="domain",
        ),
        yaxis=dict(
            title=dict(text=y_label, font=dict(size=12, color="#0F172A")),
            tickformat=",.0f",
            gridcolor="#CBD5E1",
            zeroline=False,
            autorange=True,
            scaleanchor="x",
            scaleratio=1,
            constrain="domain",
        ),
        dragmode=False,
        plot_bgcolor="#F1F5F9",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=65, r=25, t=52, b=50),
        height=height,
    )
    return make_plotly_touch_safe(fig, hovermode="closest")


def _build_optical_rgb_plotly(
    ds: xr.Dataset,
    bands: list[str],
    composite_label: str,
    target_crs: str,
    use_percentile_stretch: bool,
    gamma: float,
    sensor_name: str = "Sentinel-2 L2A",
    tile_lbl: str = "—",
) -> go.Figure:
    rgb_u8 = _compose_rgb_uint8(ds, bands, use_percentile_stretch, gamma)
    res = float(ds.attrs.get("resolution_m", 10.0))
    date_str = str(ds.attrs.get("datetime", ""))[:10]
    title = (
        f"<b>{sensor_name} ({date_str} | {tile_lbl}) — {composite_label}</b><br>"
        f"<span style='font-size:12px;color:#475569'>"
        f"{t('fig_res_bands', crs=target_crs, res=res, bands='-'.join(bands))}</span>"
    )
    return render_interactive_raster_plotly(
        mode="rgb",
        x_coords=ds.coords["x"].values,
        y_coords=ds.coords["y"].values,
        rgb_uint8=rgb_u8,
        title=title,
        target_crs=target_crs,
    )


def _build_sar_scene_plotly(
    ds: xr.Dataset,
    vis_code: str,
    vis_label: str,
    target_crs: str,
    use_percentile_stretch: bool,
    gamma: float,
    tile_lbl: str = "—",
) -> go.Figure:
    """Interaktivni Plotly prikazovalnik za Sentinel-1 SAR (VV dB, VH dB ali SAR False Color)."""
    res = float(ds.attrs.get("resolution_m", 10.0))
    date_str = str(ds.attrs.get("datetime", ""))[:10]

    if vis_code in ("VV", "VH"):
        arr = ds[vis_code].values.astype(np.float32, copy=False)
        finite = arr[np.isfinite(arr)]
        if finite.size > 0 and use_percentile_stretch:
            vmin, vmax = np.percentile(finite, [2.0, 98.0])
            if vmax <= vmin:
                vmin, vmax = float(finite.min()), float(finite.max())
        else:
            vmin, vmax = (-22.0, -2.0) if vis_code == "VV" else (-28.0, -8.0)

        bands_txt = f"{vis_code} [dB]"
        title = (
            f"<b>Sentinel-1 SAR RTC ({date_str} | {tile_lbl}) — {vis_label}</b><br>"
            f"<span style='font-size:12px;color:#475569'>"
            f"{t('fig_res_bands', crs=target_crs, res=res, bands=bands_txt)}</span>"
        )
        return render_interactive_raster_plotly(
            mode="heatmap",
            x_coords=ds.coords["x"].values,
            y_coords=ds.coords["y"].values,
            z_data=arr,
            cmap_name="Greys_r",
            zmin=float(vmin),
            zmax=float(vmax),
            cbar_title=f"{vis_code} [dB]",
            unit_suffix=" dB",
            title=title,
            target_crs=target_crs,
        )

    # SAR False Color: R = VV [dB], G = VH [dB], B = VV - VH [dB]
    vv = ds["VV"].values.astype(np.float32, copy=False)
    vh = ds["VH"].values.astype(np.float32, copy=False)
    valid = np.isfinite(vv) & np.isfinite(vh)
    ratio = np.where(valid, vv - vh, np.nan).astype(np.float32)

    fc_ds = xr.Dataset(
        {
            "R": (("y", "x"), vv),
            "G": (("y", "x"), vh),
            "B": (("y", "x"), ratio),
        },
        coords=ds.coords,
    )
    rgb_u8 = _compose_rgb_uint8(
        fc_ds,
        ["R", "G", "B"],
        use_percentile_stretch=use_percentile_stretch,
        gamma=gamma,
        fixed_ranges=[(-20.0, 0.0), (-26.0, -6.0), (2.0, 14.0)],
    )
    bands_txt = "R:VV · G:VH · B:VV/VH [dB]"
    title = (
        f"<b>Sentinel-1 SAR RTC ({date_str} | {tile_lbl}) — {vis_label}</b><br>"
        f"<span style='font-size:12px;color:#475569'>"
        f"{t('fig_res_bands', crs=target_crs, res=res, bands=bands_txt)}</span>"
    )
    return render_interactive_raster_plotly(
        mode="rgb",
        x_coords=ds.coords["x"].values,
        y_coords=ds.coords["y"].values,
        rgb_uint8=rgb_u8,
        title=title,
        target_crs=target_crs,
    )


def _build_sar_water_plotly(
    mask_da: xr.DataArray,
    threshold_db: float,
    target_crs: str,
    date_str: str,
    tile_lbl: str,
    resolution_m: float,
) -> go.Figure:
    """Interaktivni Plotly prikazovalnik za dvoklasno SAR masko voda/poplav (0=Kopno, 1=Voda)."""
    raw = mask_da.values
    z_arr = np.where(raw == 255, np.nan, raw.astype(np.float32))
    # Diskretna kartografska lestvica: 0 = Kopno (#CBD5E1), 1 = Voda/Poplava (#0369A1)
    water_scale: list[list[Any]] = [
        [0.0, "#CBD5E1"],
        [0.499, "#CBD5E1"],
        [0.5, "#0369A1"],
        [1.0, "#0369A1"],
    ]
    title = (
        f"<b>{t('sar_water_map_title', thr=threshold_db, date=date_str)} | {tile_lbl}</b><br>"
        f"<span style='font-size:12px;color:#475569'>"
        f"{target_crs} | {resolution_m:.0f} m · "
        f"1 = {t('sar_water_legend_water')} (#0369A1) · 0 = {t('sar_water_legend_land')} (#CBD5E1)</span>"
    )
    fig = render_interactive_raster_plotly(
        mode="heatmap",
        x_coords=mask_da.coords["x"].values,
        y_coords=mask_da.coords["y"].values,
        z_data=z_arr,
        colorscale_override=water_scale,
        zmin=0.0,
        zmax=1.0,
        cbar_title=t("sar_water_legend_water"),
        title=title,
        target_crs=target_crs,
    )
    fig.data[0].colorbar.tickvals = [0.25, 0.75]
    fig.data[0].colorbar.ticktext = [t("sar_water_legend_land"), t("sar_water_legend_water")]
    return fig


def _build_modis_lst_plotly(
    ds: xr.Dataset,
    vis_code: str,
    vis_label: str,
    target_crs: str,
    tile_lbl: str = "—",
    *,
    vmin: float | None = None,
    vmax: float | None = None,
    var_name: str | None = None,
) -> go.Figure:
    """Interaktivni Plotly prikazovalnik za MODIS 11A2 LST v °C (Day, Night ali ΔT)."""
    spec = MODIS_LST_VIS_SPECS.get(str(vis_code), MODIS_LST_VIS_SPECS["LST_DAY"])
    vk = var_name or (spec["var_names"][0] if spec["var_names"][0] in ds.data_vars else next(iter(ds.data_vars)))
    da = ds[vk]
    arr = da.values.astype(np.float32, copy=False)
    stats = _compute_modis_lst_stats_and_range(arr, vis_code)
    zmin_u = float(vmin) if vmin is not None else float(stats["vmin"])
    zmax_u = float(vmax) if vmax is not None else float(stats["vmax"])
    res = float(ds.attrs.get("resolution_m", 1000.0))
    date_str = str(ds.attrs.get("datetime", ""))[:10]
    title = (
        f"<b>MODIS 11A2 LST ({date_str} | {tile_lbl}) — {vis_label}</b><br>"
        f"<span style='font-size:12px;color:#475569'>"
        f"{target_crs} | {res:.0f} m | °C</span>"
    )
    return render_interactive_raster_plotly(
        mode="heatmap",
        x_coords=ds.coords["x"].values,
        y_coords=ds.coords["y"].values,
        z_data=arr,
        cmap_name=str(spec["cmap"]),
        zmin=zmin_u,
        zmax=zmax_u,
        cbar_title=f"{vis_label} [°C]",
        unit_suffix=" °C",
        title=title,
        target_crs=target_crs,
    )


def _build_index_plotly(
    index_da: xr.DataArray,
    index_key: str,
    target_crs: str,
    date_str: str,
    tile_lbl: str,
    resolution_m: float,
    sensor_name: str = "",
) -> go.Figure:
    spec = SPECTRAL_INDICES[index_key]
    prefix = f"{sensor_name} · " if sensor_name else ""
    title = (
        f"<b>{prefix}{index_key} ({date_str} | {tile_lbl})</b><br>"
        f"<span style='font-size:12px;color:#475569'>"
        f"{target_crs} | {resolution_m:.0f} m | {spec['formula']}</span>"
    )
    return render_interactive_raster_plotly(
        mode="heatmap",
        x_coords=index_da.coords["x"].values,
        y_coords=index_da.coords["y"].values,
        z_data=index_da.values,
        cmap_name=spec["cmap"],
        zmin=float(spec["vmin"]),
        zmax=float(spec["vmax"]),
        cbar_title=index_key,
        title=title,
        target_crs=target_crs,
    )


def _build_change_plotly(
    da_t1: xr.DataArray,
    da_t2: xr.DataArray,
    da_diff: xr.DataArray,
    index_key: str,
    target_crs: str,
    date_t1: str,
    date_t2: str,
    resolution_m: float,
    is_sar: bool = False,
    view_layer: str = "diff",
) -> go.Figure:
    """Interaktivni Plotly prikazovalnik za zaznavo sprememb (Δ, t1 ali t2) v fiksnem okviru."""
    spec = SAR_METRICS[index_key] if is_sar else SPECTRAL_INDICES[index_key]
    unit_suffix = " dB" if is_sar else ""
    unit_bracket = " [dB]" if is_sar else ""

    if view_layer == "t1":
        da_show = da_t1
        cmap_name = spec["cmap"]
        vmin, vmax = float(spec["vmin"]), float(spec["vmax"])
        cbar_lbl = f"{index_key}{unit_bracket}"
        panel_title = t("change_panel_t1", idx=f"{index_key}{unit_bracket}", d1=date_t1)
    elif view_layer == "t2":
        da_show = da_t2
        cmap_name = spec["cmap"]
        vmin, vmax = float(spec["vmin"]), float(spec["vmax"])
        cbar_lbl = f"{index_key}{unit_bracket}"
        panel_title = t("change_panel_t2", idx=f"{index_key}{unit_bracket}", d2=date_t2)
    else:
        da_show = da_diff
        cmap_name = spec["diff_cmap"]
        valid_diff = da_diff.values[np.isfinite(da_diff.values)]
        if is_sar:
            if valid_diff.size > 0:
                abs_lim = float(np.percentile(np.abs(valid_diff), 98.0))
                abs_lim = max(min(abs_lim, 12.0), 3.0)
            else:
                abs_lim = 6.0
        else:
            if valid_diff.size > 0:
                abs_lim = float(np.percentile(np.abs(valid_diff), 98.0))
                abs_lim = max(min(abs_lim, 1.0), 0.2)
            else:
                abs_lim = 0.5
        vmin, vmax = -abs_lim, abs_lim
        cbar_lbl = f"Δ{index_key}{unit_bracket}"
        panel_title = f"{t('change_panel_diff', idx=f'{index_key}{unit_bracket}')} ({date_t2} − {date_t1})"

    title = (
        f"<b>{panel_title}</b><br>"
        f"<span style='font-size:12px;color:#475569'>{target_crs} | {resolution_m:.0f} m</span>"
    )
    return render_interactive_raster_plotly(
        mode="heatmap",
        x_coords=da_show.coords["x"].values,
        y_coords=da_show.coords["y"].values,
        z_data=da_show.values,
        cmap_name=cmap_name,
        zmin=vmin,
        zmax=vmax,
        cbar_title=cbar_lbl,
        unit_suffix=unit_suffix,
        title=title,
        target_crs=target_crs,
    )


def _build_sar_vv_histogram(
    vv_da: xr.DataArray,
    threshold_db: float,
    date_str: str,
) -> go.Figure:
    """Interaktivni histogram SAR VV [dB] s pragom za klasifikacijo vodnih površin."""
    valid_vals = vv_da.values[np.isfinite(vv_da.values)]
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=valid_vals,
            nbinsx=52,
            marker=dict(color="#0F766E", line=dict(color="#FFFFFF", width=0.5)),
            opacity=0.88,
            name="VV [dB]",
        )
    )
    fig.add_vline(
        x=float(threshold_db),
        line_width=2.2,
        line_dash="dash",
        line_color="#0369A1",
        annotation_text=f"VV < {threshold_db:.1f} dB",
        annotation_position="top left",
        annotation_font=dict(size=11, color="#0369A1"),
    )
    fig.update_layout(
        title=dict(text=t("t2_hist_title", idx="VV [dB]", date=date_str), font=dict(size=14, color="#0F172A")),
        xaxis=dict(title=t("t2_hist_xaxis", idx="VV [dB]"), gridcolor="#E2E8F0", zerolinecolor="#94A3B8"),
        yaxis=dict(title=t("t2_hist_yaxis"), gridcolor="#E2E8F0"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=45, r=20, t=48, b=42),
        height=320,
        showlegend=False,
    )
    return fig


def _build_spectral_signature_chart(
    sig_df: pd.DataFrame,
    sensor_name: str,
    date_str: str,
) -> go.Figure:
    """Interaktivni Plotly linijski graf spektralnega podpisa (valovna dolžina vs. odbojnost)."""
    fig = go.Figure()
    labels = [f"{r['band_name']}<br>({r['band']})" for _, r in sig_df.iterrows()]
    fig.add_trace(
        go.Scatter(
            x=sig_df["wavelength_nm"],
            y=sig_df["reflectance"],
            mode="lines+markers+text",
            text=labels,
            textposition="top center",
            textfont=dict(size=10, color="#334155"),
            line=dict(color="#0F766E", width=2.8),
            marker=dict(size=9, color="#0F766E", line=dict(color="#FFFFFF", width=1.5)),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "λ = %{x} nm<br>"
                "ρ = %{y:.4f}<extra></extra>"
            ),
            name=sensor_name,
        )
    )
    fin_refl = sig_df["reflectance"].dropna() if not sig_df.empty else pd.Series(dtype=float)
    y_max = (
        min(1.05, max(0.55, float(fin_refl.max()) * 1.22))
        if not fin_refl.empty and np.isfinite(float(fin_refl.max()))
        else 0.55
    )
    fig.update_layout(
        title=dict(
            text=t("sig_chart_title", sensor=sensor_name, date=date_str),
            font=dict(size=14, color="#0F172A"),
        ),
        xaxis=dict(
            title=t("sig_xaxis"),
            tickvals=list(sig_df["wavelength_nm"]),
            ticktext=[f"{int(w)} nm" for w in sig_df["wavelength_nm"]],
            gridcolor="#E2E8F0",
            range=[420, 2320],
        ),
        yaxis=dict(
            title=t("sig_yaxis"),
            gridcolor="#E2E8F0",
            zerolinecolor="#94A3B8",
            range=[0.0, y_max],
        ),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=52, r=24, t=52, b=46),
        height=350,
        showlegend=False,
    )
    return fig


def _build_land_cover_bar_chart(
    lc_df: pd.DataFrame,
    date_str: str,
    total_valid_ha: float,
    lang: str,
) -> go.Figure:
    """Horizontalni Plotly stolpčni graf površin [ha] in deležev [%] za 4 razrede rabe tal."""
    labels = [t(f"lc_{ck}", lang=lang) for ck in lc_df["class_key"]]
    text_ann = [f"{a:,.2f} ha ({p:.1f} %)" for a, p in zip(lc_df["area_ha"], lc_df["share_pct"])]
    fig = go.Figure(
        data=go.Bar(
            y=labels,
            x=lc_df["area_ha"],
            orientation="h",
            marker=dict(
                color=list(lc_df["color"]),
                line=dict(color="#FFFFFF", width=1),
            ),
            text=text_ann,
            textposition="auto",
            hovertemplate="<b>%{y}</b><br>%{x:,.2f} ha<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text=t("lc_chart_title", date=date_str, area=total_valid_ha),
            font=dict(size=14, color="#0F172A"),
        ),
        xaxis=dict(title=t("lc_col_area"), gridcolor="#E2E8F0"),
        yaxis=dict(autorange="reversed"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=20, r=24, t=48, b=42),
        height=280,
        showlegend=False,
    )
    return fig


def _render_before_after_swipe_html(
    png_t1_bytes: bytes,
    png_t2_bytes: bytes,
    label_t1: str,
    label_t2: str,
    height: int = 520,
) -> None:
    """Izriše samostojni HTML5/CSS/JS drsnik Prej / Potem (t₁ levo, t₂ desno) z miško ali dotikom."""
    b64_t1 = base64.b64encode(png_t1_bytes).decode("ascii")
    b64_t2 = base64.b64encode(png_t2_bytes).decode("ascii")
    safe_t1 = label_t1.replace("<", "&lt;").replace(">", "&gt;")
    safe_t2 = label_t2.replace("<", "&lt;").replace(">", "&gt;")

    html_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
    background: #FFFFFF;
    display: flex;
    justify-content: center;
    align-items: center;
    padding: 4px;
  }}
  .swipe-shell {{
    position: relative;
    width: 100%;
    max-width: 760px;
    height: {height - 16}px;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    overflow: hidden;
    background: #F1F5F9;
    user-select: none;
    touch-action: pan-y;
  }}
  .swipe-img {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: contain;
    pointer-events: none;
  }}
  .swipe-left-wrap {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    clip-path: inset(0 50% 0 0);
    pointer-events: none;
  }}
  .swipe-divider {{
    position: absolute;
    top: 0;
    bottom: 0;
    left: 50%;
    width: 3px;
    margin-left: -1.5px;
    background: #FFFFFF;
    box-shadow: 0 0 6px rgba(15, 23, 42, 0.55);
    pointer-events: none;
  }}
  .swipe-handle {{
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: 38px;
    height: 38px;
    border-radius: 50%;
    background: #0F766E;
    border: 2.5px solid #FFFFFF;
    color: #FFFFFF;
    font-size: 16px;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.35);
    pointer-events: none;
  }}
  .swipe-badge {{
    position: absolute;
    top: 12px;
    padding: 5px 10px;
    border-radius: 5px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12px;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: 0.01em;
    pointer-events: none;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.35);
  }}
  .badge-left {{
    left: 12px;
    background: rgba(15, 23, 42, 0.88);
    border-left: 3px solid #94A3B8;
  }}
  .badge-right {{
    right: 12px;
    background: rgba(15, 118, 110, 0.92);
    border-right: 3px solid #F8FAFC;
  }}
  .swipe-range {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    opacity: 0;
    cursor: ew-resize;
    z-index: 10;
    margin: 0;
  }}
</style>
</head>
<body>
  <div class="swipe-shell" id="shell">
    <img class="swipe-img" src="data:image/png;base64,{b64_t2}" alt="t2" />
    <div class="swipe-left-wrap" id="leftWrap">
      <img class="swipe-img" src="data:image/png;base64,{b64_t1}" alt="t1" />
    </div>
    <div class="swipe-divider" id="divider"></div>
    <div class="swipe-handle" id="handle">&#8596;</div>
    <div class="swipe-badge badge-left">{safe_t1}</div>
    <div class="swipe-badge badge-right">{safe_t2}</div>
    <input class="swipe-range" id="slider" type="range" min="0" max="100" value="50" aria-label="Before After Swipe" />
  </div>
  <script>
    const slider = document.getElementById('slider');
    const leftWrap = document.getElementById('leftWrap');
    const divider = document.getElementById('divider');
    const handle = document.getElementById('handle');
    function updatePos(val) {{
      const pct = Math.max(0, Math.min(100, Number(val)));
      leftWrap.style.clipPath = `inset(0 ${{100 - pct}}% 0 0)`;
      divider.style.left = pct + '%';
      handle.style.left = pct + '%';
    }}
    slider.addEventListener('input', (e) => updatePos(e.target.value));
    slider.addEventListener('change', (e) => updatePos(e.target.value));
    updatePos(50);
  </script>
</body>
</html>"""
    _render_html_iframe(html_doc, height=height)


def _build_index_histogram(
    index_da: xr.DataArray,
    stats: dict[str, float | int] | None = None,
    index_key: str = "",
    date_str: str = "",
) -> go.Figure:
    valid_vals = index_da.values[np.isfinite(index_da.values)]
    if not isinstance(stats, dict):
        stats = {
            "mean": float(np.mean(valid_vals)) if valid_vals.size else float("nan"),
            "median": float(np.median(valid_vals)) if valid_vals.size else float("nan"),
        }
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=valid_vals,
            nbinsx=48,
            marker=dict(color="#0F766E", line=dict(color="#FFFFFF", width=0.5)),
            opacity=0.88,
            name=index_key,
        )
    )
    mean_v = float(stats.get("mean", float("nan")))
    med_v = float(stats.get("median", float("nan")))
    if np.isfinite(mean_v):
        fig.add_vline(
            x=mean_v,
            line_width=2,
            line_dash="solid",
            line_color="#0F172A",
            annotation_text=f"{t('m_mean')}: {mean_v:.3f}",
            annotation_position="top right",
            annotation_font=dict(size=11, color="#0F172A"),
        )
    if np.isfinite(med_v):
        fig.add_vline(
            x=med_v,
            line_width=1.8,
            line_dash="dash",
            line_color="#B45309",
            annotation_text=f"{t('m_median')}: {med_v:.3f}",
            annotation_position="top left",
            annotation_font=dict(size=11, color="#B45309"),
        )

    fig.update_layout(
        title=dict(text=t("t2_hist_title", idx=index_key, date=date_str), font=dict(size=14, color="#0F172A")),
        xaxis=dict(title=t("t2_hist_xaxis", idx=index_key), gridcolor="#E2E8F0", zerolinecolor="#94A3B8"),
        yaxis=dict(title=t("t2_hist_yaxis"), gridcolor="#E2E8F0"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=45, r=20, t=48, b=42),
        height=330,
        showlegend=False,
    )
    return fig


def _build_time_series_chart(
    ts_df: pd.DataFrame,
    metric_label: str,
    target_crs: str,
    resolution_m: int,
    unit_suffix: str = "",
    *,
    exclude_archive: bool = True,
    lang: str = "sl",
) -> go.Figure:
    fig = go.Figure()

    if exclude_archive and "analysis_reliable" in ts_df.columns:
        _rel_m = ts_df["analysis_reliable"].astype(bool)
        ts_rel = ts_df.loc[_rel_m].reset_index(drop=True)
        ts_arch = ts_df.loc[~_rel_m].reset_index(drop=True)
        if len(ts_rel) < 2:
            ts_rel = ts_df
            ts_arch = ts_df.iloc[0:0]
    else:
        ts_rel = ts_df
        ts_arch = ts_df.iloc[0:0]

    is_dual_fusion = (
        "sensor_family" in ts_rel.columns
        and ts_rel["sensor_family"].nunique() >= 2
    )

    # Subtilen pas P10–P90 v kartografski petrol-zeleni barvi (na zanesljivi vrsti)
    if "p90" in ts_rel.columns and "p10" in ts_rel.columns and not ts_rel.empty:
        fig.add_trace(
            go.Scatter(
                x=ts_rel["date_str"],
                y=ts_rel["p90"],
                mode="lines",
                line=dict(width=0),
                hoverinfo="skip",
                showlegend=False,
                name="P90",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=ts_rel["date_str"],
                y=ts_rel["p10"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(15, 118, 110, 0.12)",
                name=t("ts_trace_band"),
                hoverinfo="skip",
            )
        )

    hover_valid = t("ts_hover_valid")
    if is_dual_fusion:
        ts_ls = ts_rel[ts_rel["sensor_family"].astype(str).str.contains("Landsat", case=False, na=False)]
        ts_s2 = ts_rel[ts_rel["sensor_family"].astype(str).str.contains("Sentinel-2", case=False, na=False)]
        if not ts_ls.empty:
            fig.add_trace(
                go.Scatter(
                    x=ts_ls["date_str"],
                    y=ts_ls["mean"],
                    mode="lines+markers",
                    name="Landsat (30 m)",
                    line=dict(color="#D97706", width=2.3),
                    marker=dict(size=7, color="#D97706", symbol="circle"),
                )
            )
        if not ts_s2.empty:
            fig.add_trace(
                go.Scatter(
                    x=ts_s2["date_str"],
                    y=ts_s2["mean"],
                    mode="lines+markers",
                    name="Sentinel-2 (10–20 m)",
                    line=dict(color="#0F766E", width=2.5),
                    marker=dict(size=7, color="#0F766E", symbol="diamond"),
                )
            )
        fig.add_vline(x="2017-01-01", line_width=1.4, line_dash="dot", line_color="#64748B")
        fig.add_annotation(
            x="2017-01-01",
            y=1.02,
            yref="paper",
            text=t("ai_fusion_transition_2017", lang=lang),
            showarrow=False,
            font=dict(size=11, color="#475569"),
            bgcolor="rgba(255,255,255,0.85)",
        )
    else:
        customdata = np.stack(
            [ts_rel["valid_pct"].values, ts_rel["p10"].values, ts_rel["p90"].values, ts_rel["std"].values],
            axis=-1,
        )
        fig.add_trace(
            go.Scatter(
                x=ts_rel["date_str"],
                y=ts_rel["mean"],
                mode="lines+markers",
                name=t("ts_trace_mean"),
                line=dict(color="#0F766E", width=2.5),
                marker=dict(size=7, color="#0F766E", line=dict(color="#FFFFFF", width=1.2)),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    f"{t('ts_trace_mean')}: %{{y:.3f}}{unit_suffix} (±%{{customdata[3]:.3f}})<br>"
                    f"P10–P90: %{{customdata[1]:.3f}} – %{{customdata[2]:.3f}}{unit_suffix}<br>"
                    f"{hover_valid}: %{{customdata[0]:.1f}}%<extra></extra>"
                ),
            )
        )

        fig.add_trace(
            go.Scatter(
                x=ts_rel["date_str"],
                y=ts_rel["median"],
                mode="lines+markers",
                name=t("ts_trace_median"),
                line=dict(color="#0F172A", width=1.8, dash="dash"),
                marker=dict(size=5, color="#0F172A"),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    f"{t('ts_trace_median')}: %{{y:.3f}}{unit_suffix}<br>"
                    f"{hover_valid}: %{{customdata[0]:.1f}}%<extra></extra>"
                ),
            )
        )

    if not ts_arch.empty:
        fig.add_trace(
            go.Scatter(
                x=ts_arch["date_str"],
                y=ts_arch["mean"],
                mode="markers",
                name=t("ai_ts_archive_trace", lang=lang),
                marker=dict(
                    size=9,
                    color="#94A3B8",
                    symbol="diamond-open",
                    line=dict(width=2, color="#64748B"),
                ),
            )
        )

    if len(ts_rel) >= 3:
        x_ord = np.arange(len(ts_rel), dtype=np.float64)
        slope, intercept = np.polyfit(x_ord, ts_rel["mean"].to_numpy(dtype=np.float64), 1)
        fig.add_trace(
            go.Scatter(
                x=ts_rel["date_str"],
                y=slope * x_ord + intercept,
                mode="lines",
                name="Trend",
                line=dict(color="#DC2626", width=1.8, dash="dash"),
            )
        )

    fig.update_layout(
        title=dict(
            text=t("ts_chart_title", idx=metric_label, crs=target_crs, res=resolution_m),
            font=dict(size=15, color="#0F172A"),
        ),
        xaxis=dict(title=t("ts_xaxis"), gridcolor="#E2E8F0", tickangle=-20),
        yaxis=dict(
            title=t("ts_yaxis", idx=f"{metric_label}{unit_suffix}"),
            gridcolor="#E2E8F0",
            zerolinecolor="#94A3B8",
        ),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=11, color="#0F172A"),
        ),
        margin=dict(l=50, r=20, t=65, b=50),
        height=410,
    )
    return fig


def _epoch_sort_key(item_or_group: Any) -> str:
    """Izvleče ISO časovni žig za kronološko razvrščanje posameznih ali združenih STAC posnetkov."""
    first = item_or_group[0] if isinstance(item_or_group, (list, tuple)) else item_or_group
    dt = getattr(first, "datetime", None)
    if dt is not None:
        return dt.isoformat()
    return str(first.properties.get("datetime", ""))


def _select_evenly_spaced_items(items: list[Any], max_epochs: int) -> list[Any]:
    """Kronološko izbere največ ``max_epochs`` enakomerno razporejenih posnetkov."""
    if len(items) <= max_epochs:
        return list(items)
    ordered = sorted(items, key=_epoch_sort_key)
    indices = np.linspace(0, len(ordered) - 1, num=max_epochs, dtype=int)
    seen: set[int] = set()
    selected = []
    for idx in indices:
        i = int(idx)
        if i not in seen:
            seen.add(i)
            selected.append(ordered[i])
    return selected


def _resolve_active_aoi_state(
    lang: str,
) -> tuple[str, list[float] | None, list[float] | None, dict[str, Any] | None, float, float, str | None, str]:
    """Iz stanja seje izračuna aktivni AOI (bbox, poligon, središče in oznako lokacije)."""
    aoi_mode_key = str(st.session_state.get("sidebar_aoi_mode", "map"))
    if aoi_mode_key not in WS1_AOI_MODE_KEYS:
        aoi_mode_key = "map"
        st.session_state["sidebar_aoi_mode"] = "map"

    center_lat = float(st.session_state.get("map_lat", SLOVENIA_CENTER_LAT))
    center_lon = float(st.session_state.get("map_lon", SLOVENIA_CENTER_LON))
    radius_m = int(st.session_state.get("map_radius_m", 2000))
    bbox_4326: list[float] | None = None
    bbox_3794: list[float] | None = None
    aoi_polygon_4326: dict[str, Any] | None = None
    aoi_error: str | None = None
    loc_label = str(st.session_state.get("active_location_label") or f"{center_lat:.4f}°, {center_lon:.4f}°")

    if aoi_mode_key == "draw":
        drawn_poly = st.session_state.get("drawn_polygon_4326")
        if drawn_poly is not None:
            aoi_polygon_4326 = drawn_poly
            bbox_4326, bbox_3794, center_lat, center_lon = _polygon_bounds_to_bboxes(drawn_poly)
            loc_label = "Narisani poligon" if lang == "sl" else "Drawn Polygon"
        else:
            loc_label = "Narišite poligon..." if lang == "sl" else "Draw polygon..."
    elif aoi_mode_key == "geojson":
        gj = st.session_state.get("uploaded_geojson_aoi")
        if isinstance(gj, dict) and gj.get("bbox_4326") is not None:
            bbox_4326 = list(gj["bbox_4326"])
            bbox_3794 = list(gj["bbox_3794"]) if gj.get("bbox_3794") is not None else None
            aoi_polygon_4326 = gj.get("polygon")
            center_lon = 0.5 * (bbox_4326[0] + bbox_4326[2])
            center_lat = 0.5 * (bbox_4326[1] + bbox_4326[3])
            loc_label = str(gj.get("name") or "GeoJSON")
        else:
            loc_label = "GeoJSON (ni naložen)" if lang == "sl" else "GeoJSON (not loaded)"
    else:
        bbox_4326, bbox_3794 = bbox_from_point_wgs84(center_lat, center_lon, float(radius_m))

    return aoi_mode_key, bbox_4326, bbox_3794, aoi_polygon_4326, center_lat, center_lon, aoi_error, loc_label


STAC_MAX_OPTICAL_KM2: float = 250.0
LARGE_AOI_MIN_RADIUS_CAP_M: int = 500_000
RADIUS_STEPS_M: tuple[int, ...] = (
    500, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 8000,
    10000, 15000, 25000, 40000, 60000, 100000, 150000, 200000, 250000,
    350000, 500000,
)
_RADIUS_MODIS_EXTRA_STEPS_M: tuple[int, ...] = (
    750000, 1000000,
)


def _get_radius_steps_for_cap(max_rad_m: int) -> list[int]:
    """Return non-linear logarithmic radius options up to ``max_rad_m``."""
    cap = max(500, int(max_rad_m))
    pool = list(RADIUS_STEPS_M)
    if cap > RADIUS_STEPS_M[-1]:
        pool.extend(_RADIUS_MODIS_EXTRA_STEPS_M)
    opts = list(dict.fromkeys(r for r in pool if r <= cap))
    return opts if opts else [500]


def _snap_radius_to_step(val_m: int | float | None, *, max_rad_m: int | None = None) -> int:
    """Snap any AOI radius in meters to the nearest step in ``RADIUS_STEPS_M``."""
    steps = _get_radius_steps_for_cap(max_rad_m) if max_rad_m is not None else list(RADIUS_STEPS_M)
    try:
        v = float(val_m) if val_m is not None else 2000.0
    except (TypeError, ValueError):
        v = 2000.0
    return int(min(steps, key=lambda s: abs(s - v)))


def _format_radius_step(m: int) -> str:
    """Format radius step cleanly in meters (< 1 km) or kilometers."""
    m_i = int(m)
    return f"{m_i} m" if m_i < 1000 else (f"{m_i / 1000:.1f} km" if m_i % 1000 else f"{m_i // 1000} km")


def _is_gee_engine_active() -> bool:
    """Return True only when GEE is connected AND the user selected the GEE processing engine."""
    return bool(is_gee_ready() and st.session_state.get("processing_engine", "pc") == "gee")


def _sync_processing_engine(source_key: str) -> None:
    """Synchronize processing_engine across sidebar and Workspace 2 pills before widget instantiation (zero rerun loops)."""
    val = st.session_state.get(source_key)
    if val in ("pc", "gee"):
        st.session_state["processing_engine"] = val
        st.session_state["sidebar_processing_engine_pill"] = val
        st.session_state["ws3_processing_engine_pill"] = val


def _get_effective_max_radius_m(sensor: str, resolution_m: float) -> int:
    """Cap S2/Landsat/S1 at regional 500,000 m and allow MODIS 500 m / LST up to 1,000,000 m."""
    _ = resolution_m
    s_norm = str(sensor or SENSOR_S2).strip().lower()
    if s_norm.startswith("modis"):
        return 1_000_000
    return LARGE_AOI_MIN_RADIUS_CAP_M


def should_use_gee_for_ws1(sensor: str, area_km2: float) -> tuple[bool, bool]:
    """Return ``(use_gee_auto, needs_gee_prompt)`` for Workspace 1 optical/SAR operations.

    - MODIS 500 m works natively via STAC without the 250 km² optical cap.
    - When ``area_km2 > STAC_MAX_OPTICAL_KM2`` for Sentinel-2 / Landsat / Sentinel-1:
      * If GEE is connected (``is_gee_ready()``), automatically route to GEE cloud tiles.
      * Otherwise, block local STAC OOM download and prompt user to connect GEE (or reduce radius / use MODIS).
    - When ``area_km2 <= STAC_MAX_OPTICAL_KM2``: use fast Planetary Computer STAC unless user toggled GEE engine.
    """
    s_norm = str(sensor or SENSOR_S2).strip().lower()
    if s_norm.startswith("modis"):
        return (False, False)
    if float(area_km2 or 0.0) > STAC_MAX_OPTICAL_KM2:
        if is_gee_ready():
            return (True, False)
        return (False, True)
    return (_is_gee_engine_active(), False)


def _build_gee_tile_folium_map(
    *,
    tile_url: str,
    layer_name: str,
    bounds_4326: list[list[float]] | None,
    center_lat: float,
    center_lon: float,
    aoi_polygon_4326: dict[str, Any] | None = None,
    opacity: float = 0.95,
    basemap_key: str = "satellite",
    lang: str = "sl",
) -> folium.Map:
    """Build an interactive Leaflet map with standard 3 basemaps, GEE XYZ TileLayer, AOI outline, and controls."""
    from folium.plugins import Fullscreen, MousePosition

    fmap = folium.Map(
        location=[float(center_lat), float(center_lon)],
        zoom_start=9,
        tiles=None,
        control_scale=True,
        prefer_canvas=True,
    )
    _add_standard_basemaps(fmap, active_key=basemap_key, lang=lang)
    folium.TileLayer(
        tiles=tile_url,
        attr="Google Earth Engine",
        name=layer_name,
        overlay=True,
        control=True,
        opacity=float(max(0.0, min(1.0, opacity))),
        max_zoom=18,
    ).add_to(fmap)
    if aoi_polygon_4326 is not None:
        folium.GeoJson(
            data={"type": "Feature", "geometry": aoi_polygon_4326, "properties": {}},
            name="📐 Meja AOI" if lang == "sl" else "📐 AOI Boundary",
            style_function=lambda _f: {
                "color": "#0EA5E9",
                "weight": 2.2,
                "dashArray": "6 4",
                "fillOpacity": 0.0,
            },
        ).add_to(fmap)
    elif bounds_4326 and len(bounds_4326) == 2:
        folium.Rectangle(
            bounds=bounds_4326,
            color="#0EA5E9",
            weight=2.2,
            dash_array="6 4",
            fill=False,
            tooltip="AOI",
        ).add_to(fmap)
    if bounds_4326 and len(bounds_4326) == 2:
        try:
            fmap.fit_bounds(bounds_4326)
        except Exception:
            pass
    MousePosition(
        position="bottomleft",
        separator=" , ",
        empty_string="",
        lng_first=False,
        num_digits=5,
        prefix="WGS84 (φ, λ):",
    ).add_to(fmap)
    Fullscreen(
        position="topleft",
        title="Celozaslonski način" if lang == "sl" else "Fullscreen",
        title_cancel="Izhod iz celozaslonskega načina" if lang == "sl" else "Exit Fullscreen",
        force_separate_button=True,
    ).add_to(fmap)
    folium.LayerControl(position="topright", collapsed=True).add_to(fmap)
    return fmap


def _render_ws1_gee_tile_map(
    *,
    tile_url: str,
    layer_name: str,
    bounds_4326: list[list[float]] | None,
    center_lat: float,
    center_lon: float,
    aoi_polygon_4326: dict[str, Any] | None,
    opacity: float,
    map_key: str,
    lang: str = "sl",
    embed_html: bool = False,
    basemap_key: str | None = None,
    height: int = 500,
) -> None:
    """Render a native Google Earth Engine XYZ TileLayer inside the unified Folium Leaflet map."""
    eff_bm = basemap_key or str(st.session_state.get("map_basemap", "satellite"))
    fmap = _build_gee_tile_folium_map(
        tile_url=tile_url,
        layer_name=layer_name,
        bounds_4326=bounds_4326,
        center_lat=center_lat,
        center_lon=center_lon,
        aoi_polygon_4326=aoi_polygon_4326,
        opacity=opacity,
        basemap_key=eff_bm,
        lang=lang,
    )
    if embed_html:
        components.html(fmap.get_root().render(), height=int(height), scrolling=False)
    else:
        st_folium(
            fmap,
            height=int(height),
            use_container_width=True,
            returned_objects=[],
            key=map_key,
        )


def _render_gee_composite_result_view(
    res_show: dict[str, Any],
    *,
    center_lat: float,
    center_lon: float,
    aoi_polygon_4326: dict[str, Any] | None,
    key_prefix: str,
    lang: str,
    embed_html: bool = False,
) -> None:
    """Shared KPI strip, scene range caption, opacity control, and GEE composite map (WS1 + WS5)."""
    latest_d = str(res_show.get("latest_scene_date") or res_show.get("end_date") or "—")
    earliest_d = str(res_show.get("earliest_scene_date") or res_show.get("start_date") or "—")
    recent_ds = [str(d) for d in (res_show.get("recent_scene_dates") or []) if d]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Zadnji posnetek" if lang == "sl" else "Latest Scene", latest_d)
    c2.metric("Posnetki v mozaiku" if lang == "sl" else "Scenes in Mosaic", f"{int(res_show.get('n_scenes') or 0)}")
    c3.metric("Senzor" if lang == "sl" else "Sensor", SENSOR_META.get(res_show.get("sensor", ""), {}).get("short_name", str(res_show.get("sensor") or "")))
    c4.metric("GEE merilo" if lang == "sl" else "GEE Scale", f"{int(res_show.get('scale_m') or 20)} m")
    c5.metric("Površina AOI" if lang == "sl" else "AOI Area", f"{float(res_show.get('area_km2') or 0.0):,.1f} km²")

    _recent_str = ", ".join(recent_ds[:3]) if recent_ds else latest_d
    st.caption(
        f"📅 **Razpon posnetkov v mozaiku:** {earliest_d} → {latest_d} · **Najnovejši datumi:** {_recent_str}"
        if lang == "sl"
        else f"📅 **Mosaic scene range:** {earliest_d} → {latest_d} · **Most recent dates:** {_recent_str}"
    )

    op_pct = st.slider(
        "Prosojnost sloja GEE [%]" if lang == "sl" else "GEE Layer Opacity [%]",
        min_value=10,
        max_value=100,
        value=95,
        step=5,
        key=f"{key_prefix}_gee_op_slider",
    )
    _vis_m = str(res_show.get("vis_mode") or "RGB")
    _render_ws1_gee_tile_map(
        tile_url=res_show["tile_url"],
        layer_name=f"🌍 GEE {_vis_m} ({earliest_d} → {latest_d}, zadnji: {latest_d})"
        if lang == "sl"
        else f"🌍 GEE {_vis_m} ({earliest_d} → {latest_d}, latest: {latest_d})",
        bounds_4326=res_show.get("bounds_4326"),
        center_lat=center_lat,
        center_lon=center_lon,
        aoi_polygon_4326=aoi_polygon_4326,
        opacity=float(op_pct) / 100.0,
        map_key=f"{key_prefix}_gee_map_{_vis_m}_{res_show.get('n_scenes', 0)}_{op_pct}",
        lang=lang,
        embed_html=embed_html,
        height=485 if embed_html else 500,
    )


def _render_gee_index_result_view(
    idx_show: dict[str, Any],
    *,
    center_lat: float,
    center_lon: float,
    aoi_polygon_4326: dict[str, Any] | None,
    key_prefix: str,
    lang: str,
    embed_html: bool = False,
) -> None:
    """Shared KPI strip, colorbar, opacity control, breakdown & GEE spectral index map (WS1 + WS5)."""
    st_d = idx_show.get("stats") or {}
    latest_d = str(idx_show.get("latest_scene_date") or idx_show.get("end_date") or "—")
    earliest_d = str(idx_show.get("earliest_scene_date") or idx_show.get("start_date") or "—")
    recent_ds = [str(d) for d in (idx_show.get("recent_scene_dates") or []) if d]

    def _fv(k: str) -> str:
        v = st_d.get(k)
        return f"{float(v):.3f}" if (v is not None and np.isfinite(float(v))) else "—"

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Zadnji posnetek" if lang == "sl" else "Latest Scene", latest_d)
    m2.metric(t("m_mean"), _fv("mean"))
    m3.metric(t("m_median"), _fv("median"))
    m4.metric("P10 / P90", f"{_fv('p10')} / {_fv('p90')}")
    m5.metric("Min / Max", f"{_fv('min')} / {_fv('max')}")
    m6.metric("Posnetki / merilo" if lang == "sl" else "Scenes / Scale", f"{int(idx_show.get('n_scenes') or 0)} · {int(idx_show.get('scale_m') or 20)} m")

    _recent_idx_str = ", ".join(recent_ds[:3]) if recent_ds else latest_d
    st.caption(
        f"📅 **Razpon posnetkov:** {earliest_d} → {latest_d} · **Najnovejši datumi:** {_recent_idx_str}"
        if lang == "sl"
        else f"📅 **Scene range:** {earliest_d} → {latest_d} · **Most recent dates:** {_recent_idx_str}"
    )

    _idx_lbl = str(idx_show.get("index_name") or "NDVI")
    st.markdown(
        build_horizontal_colorbar_html(
            cmap_name=str(idx_show.get("cmap", "RdYlGn")),
            vmin=float(idx_show.get("vmin", -0.2)),
            vmax=float(idx_show.get("vmax", 0.9)),
            label=f"{_idx_lbl} (GEE · {earliest_d} → {latest_d} · zadnji: {latest_d})"
            if lang == "sl"
            else f"{_idx_lbl} (GEE · {earliest_d} → {latest_d} · latest: {latest_d})",
        ),
        unsafe_allow_html=True,
    )
    op_i = st.slider(
        "Prosojnost sloja GEE [%]" if lang == "sl" else "GEE Layer Opacity [%]",
        min_value=10,
        max_value=100,
        value=85,
        step=5,
        key=f"{key_prefix}_gee_idx_op_slider",
    )
    _render_ws1_gee_tile_map(
        tile_url=idx_show["tile_url"],
        layer_name=f"🌍 GEE {_idx_lbl} (zadnji: {latest_d})"
        if lang == "sl"
        else f"🌍 GEE {_idx_lbl} (latest: {latest_d})",
        bounds_4326=idx_show.get("bounds_4326"),
        center_lat=center_lat,
        center_lon=center_lon,
        aoi_polygon_4326=aoi_polygon_4326,
        opacity=float(op_i) / 100.0,
        map_key=f"{key_prefix}_gee_idx_map_{_idx_lbl}_{idx_show.get('n_scenes', 0)}_{op_i}",
        lang=lang,
        embed_html=embed_html,
        height=485 if embed_html else 500,
    )
    cb_rows = idx_show.get("class_breakdown") or []
    if cb_rows:
        cb_df = pd.DataFrame(
            {
                ("Razred indeksa" if lang == "sl" else "Index Class"): [r["range"] for r in cb_rows],
                ("Površina [ha]" if lang == "sl" else "Area [ha]"): [r["area_ha"] for r in cb_rows],
                ("Delež [%]" if lang == "sl" else "Share [%]"): [r["pct"] for r in cb_rows],
            }
        )
        st.dataframe(cb_df, width="stretch", hide_index=True)


def _render_ws1_gee_composite_panel(
    *,
    sensor: str,
    bbox_4326: list[float] | None,
    aoi_polygon_4326: dict[str, Any] | None,
    center_lat: float,
    center_lon: float,
    area_km2: float,
    start_date: date,
    end_date: date,
    max_cloud_cover: float,
    lang: str,
    key_prefix: str,
) -> None:
    """Render seamless GEE median composite XYZ tile workflow for large AOIs in Workspace 1."""
    is_sar = sensor == SENSOR_S1
    if is_sar:
        vis_opts = ["VV", "VH", "SAR_RGB"]
    elif key_prefix == "ws1_comp":
        vis_opts = list(
            dict.fromkeys(
                [
                    "RGB",
                    "NIR",
                    "SWIR",
                    *[
                        c
                        for c in ("NDVI", "EVI", "NDWI", "MNDWI", "NDSI", "NDBI", "NBR", "NDMI")
                        if c in GEE_SUPPORTED_INDICES
                    ],
                ]
            )
        )
    else:
        vis_opts = ["RGB", "NIR", "SWIR"]

    vis_wkey = f"{key_prefix}_gee_vis_mode_{sensor}"
    if vis_wkey in st.session_state and st.session_state[vis_wkey] not in vis_opts:
        del st.session_state[vis_wkey]
    vis_lbl = (
        t("comp_mode_label", lang=lang)
        if key_prefix == "ws1_comp"
        else t("composite_select_label", lang=lang)
    )
    vis_mode = st.selectbox(
        vis_lbl,
        options=vis_opts,
        index=0,
        format_func=lambda k, _l=lang: _fmt_index_selectbox_opt(k, _l),
        key=vis_wkey,
    )
    if vis_mode in SPECTRAL_INDICES_META:
        _render_index_info_card(vis_mode, lang=lang, active_sensor=sensor)
    state_key = f"{key_prefix}_gee_tile_res"
    if st.button(
        t("ws1_gee_btn_composite", lang=lang, vis=vis_mode),
        type="primary",
        width="stretch",
        disabled=(bbox_4326 is None),
        key=f"{key_prefix}_gee_run_btn",
    ):
        _st_lbl = (
            f"Generiram GEE mozaik ({SENSOR_META[sensor]['short_name']} · {vis_mode})..."
            if lang == "sl"
            else f"Building GEE composite ({SENSOR_META[sensor]['short_name']} · {vis_mode})..."
        )
        with st.status(_st_lbl, expanded=True) as _gee_status:
            try:
                if (not is_sar) and vis_mode in GEE_SUPPORTED_INDICES:
                    res = gee_compute_spectral_index_map(
                        bbox_4326,
                        sensor=sensor,
                        index_name=str(vis_mode),
                        start_date=start_date,
                        end_date=end_date,
                        max_cloud_pct=float(max_cloud_cover),
                        polygon_geojson=aoi_polygon_4326,
                        progress_cb=lambda msg: _gee_status.write(msg),
                    )
                    res["_result_kind"] = "index"
                else:
                    res = gee_build_composite_and_tiles(
                        bbox_4326,
                        sensor=sensor,
                        start_date=start_date,
                        end_date=end_date,
                        max_cloud_pct=float(max_cloud_cover),
                        vis_mode=str(vis_mode),
                        polygon_geojson=aoi_polygon_4326,
                        progress_cb=lambda msg: _gee_status.write(msg),
                    )
                    res["_result_kind"] = "composite"
                st.session_state[state_key] = res
                _gee_status.update(
                    label=(
                        f"GEE mozaik pripravljen ({res['n_scenes']} posnetkov · zadnji {res.get('latest_scene_date', res['end_date'])})"
                        if lang == "sl"
                        else f"GEE composite ready ({res['n_scenes']} scenes · latest {res.get('latest_scene_date', res['end_date'])})"
                    ),
                    state="complete",
                    expanded=False,
                )
            except Exception as exc:
                _gee_status.update(label="GEE napaka" if lang == "sl" else "GEE error", state="error", expanded=False)
                st.error(f"GEE: {exc}")

    res_show = st.session_state.get(state_key)
    if isinstance(res_show, dict) and res_show.get("tile_url"):
        if res_show.get("_result_kind") == "index":
            _render_gee_index_result_view(
                res_show,
                center_lat=center_lat,
                center_lon=center_lon,
                aoi_polygon_4326=aoi_polygon_4326,
                key_prefix=key_prefix,
                lang=lang,
                embed_html=False,
            )
        else:
            _render_gee_composite_result_view(
                res_show,
                center_lat=center_lat,
                center_lon=center_lon,
                aoi_polygon_4326=aoi_polygon_4326,
                key_prefix=key_prefix,
                lang=lang,
                embed_html=False,
            )


def _render_ws1_gee_index_panel(
    *,
    sensor: str,
    bbox_4326: list[float] | None,
    aoi_polygon_4326: dict[str, Any] | None,
    center_lat: float,
    center_lon: float,
    area_km2: float,
    start_date: date,
    end_date: date,
    max_cloud_cover: float,
    lang: str,
) -> None:
    """Render seamless GEE server-side spectral index XYZ tile + exact statistics for large AOIs."""
    if sensor == SENSOR_S1:
        st.info(
            "Optični spektralni indeksi zahtevajo optični senzor (Sentinel-2 ali Landsat). Za SAR uporabite zavihek Posnetek."
            if lang == "sl"
            else "Optical spectral indices require an optical sensor (Sentinel-2 or Landsat). Use the Scene tab for SAR."
        )
        return
    gee_idx_opts = list(
        dict.fromkeys(
            c
            for c in ("NDVI", "EVI", "SAVI", "NDMI", "NDRE", "NDWI", "MNDWI", "NDSI", "NDBI", "BSI", "NBR", "BAI")
            if c in GEE_SUPPORTED_INDICES and (c != "NDRE" or sensor == SENSOR_S2)
        )
    )
    gee_idx_wkey = f"ws1_gee_idx_select_{sensor}"
    _pend_gee_idx = st.session_state.pop("tab2_index_select_pending", None)
    if _pend_gee_idx in gee_idx_opts:
        st.session_state[gee_idx_wkey] = _pend_gee_idx
    elif gee_idx_wkey in st.session_state and st.session_state[gee_idx_wkey] not in gee_idx_opts:
        del st.session_state[gee_idx_wkey]
    chosen_idx = st.selectbox(
        t("index_select_label"),
        options=gee_idx_opts,
        index=0,
        format_func=lambda k, _l=lang: _fmt_index_selectbox_opt(k, _l),
        key=gee_idx_wkey,
    )
    _render_index_info_card(chosen_idx, lang=lang, active_sensor=sensor)
    if st.button(
        t("ws1_gee_btn_index", lang=lang, idx=chosen_idx),
        type="primary",
        width="stretch",
        disabled=(bbox_4326 is None),
        key="ws1_gee_idx_run_btn",
    ):
        _idx_st_lbl = (
            f"Izračun spektralnega indeksa {chosen_idx} v GEE ({SENSOR_META[sensor]['short_name']})..."
            if lang == "sl"
            else f"Computing {chosen_idx} spectral index in GEE ({SENSOR_META[sensor]['short_name']})..."
        )
        with st.status(_idx_st_lbl, expanded=True) as _idx_status:
            try:
                idx_res = gee_compute_spectral_index_map(
                    bbox_4326,
                    sensor=sensor,
                    index_name=str(chosen_idx),
                    start_date=start_date,
                    end_date=end_date,
                    max_cloud_pct=float(max_cloud_cover),
                    polygon_geojson=aoi_polygon_4326,
                    progress_cb=lambda msg: _idx_status.write(msg),
                )
                st.session_state["ws1_gee_idx_res"] = idx_res
                _idx_status.update(
                    label=(
                        f"Indeks {chosen_idx} izračunan ({idx_res['n_scenes']} posnetkov · zadnji {idx_res.get('latest_scene_date', idx_res['end_date'])})"
                        if lang == "sl"
                        else f"{chosen_idx} computed ({idx_res['n_scenes']} scenes · latest {idx_res.get('latest_scene_date', idx_res['end_date'])})"
                    ),
                    state="complete",
                    expanded=False,
                )
            except Exception as exc:
                _idx_status.update(label="GEE napaka" if lang == "sl" else "GEE error", state="error", expanded=False)
                st.error(f"GEE: {exc}")

    idx_show = st.session_state.get("ws1_gee_idx_res")
    if isinstance(idx_show, dict) and idx_show.get("tile_url"):
        _render_gee_index_result_view(
            idx_show,
            center_lat=center_lat,
            center_lon=center_lon,
            aoi_polygon_4326=aoi_polygon_4326,
            key_prefix="ws1",
            lang=lang,
            embed_html=False,
        )


def _sync_ws1_radius(source_key: str = "ws1_map_radius_slider") -> None:
    val = st.session_state.get(source_key)
    if val is not None:
        prev_r = st.session_state.get("map_radius_m")
        cur_sensor = str(st.session_state.get("selected_sensor", SENSOR_S2))
        cur_res = float(st.session_state.get("selected_resolution", SENSOR_META.get(cur_sensor, {}).get("default_res", 10)))
        max_r = _get_effective_max_radius_m(cur_sensor, cur_res)
        clamped = _snap_radius_to_step(val, max_rad_m=max_r)
        st.session_state["map_radius_m"] = clamped
        st.session_state["ws1_map_radius_slider"] = clamped
        st.session_state["ws2_aoi_map_radius_slider"] = clamped
        if prev_r is None or int(clamped) != int(prev_r):
            _request_aoi_map_recenter()


def _sync_ws1_aoi_mode(source_key: str = "ws1_aoi_mode_ctrl") -> None:
    val = st.session_state.get(source_key)
    if val in WS1_AOI_MODE_KEYS:
        st.session_state["sidebar_aoi_mode"] = val


def _apply_slovenia_preset_ws1(preset_name: str) -> None:
    spec = SLOVENIA_PRESETS.get(preset_name)
    if spec is None:
        return
    cur_sensor = str(st.session_state.get("selected_sensor", SENSOR_S2))
    cur_res = float(
        st.session_state.get(
            "selected_resolution",
            SENSOR_META.get(cur_sensor, {}).get("default_res", 10),
        )
    )
    max_r = _get_effective_max_radius_m(cur_sensor, cur_res)
    clamped_r = _snap_radius_to_step(int(spec["radius_m"]), max_rad_m=max_r)
    st.session_state["map_lat"] = float(spec["lat"])
    st.session_state["map_lon"] = float(spec["lon"])
    st.session_state["map_radius_m"] = clamped_r
    st.session_state["_pending_aoi_radius_m"] = clamped_r
    st.session_state["active_location_label"] = preset_name
    _z_pres = _radius_to_zoom(clamped_r)
    st.session_state["map_zoom"] = _z_pres
    st.session_state["ws1_map_zoom"] = _z_pres
    st.session_state["ws2_aoi_map_zoom"] = _z_pres
    st.session_state["live_map_zoom"] = _z_pres
    _request_aoi_map_recenter()
    st.session_state["geocoded_place_msg"] = None


def _render_interactive_aoi_section(
    *,
    aoi_mode_key: str,
    center_lat: float,
    center_lon: float,
    bbox_3794: list[float] | None,
    bbox_4326: list[float] | None,
    aoi_polygon_4326: dict[str, Any] | None,
    lang: str,
    key_prefix: str = "main",
    show_sensor_row: bool = True,
    show_continental_presets: bool = True,
) -> None:
    """Izriše enotno vrstico (Senzor | Podlaga | Kraj / D96/TM / WGS84 | Način AOI) in 470 px zemljevid AOI."""
    kp = str(key_prefix or "main").strip()
    ws_kp = "ws1" if kp == "main" else kp
    prev_basemap = str(st.session_state.get("map_basemap", "satellite"))
    if prev_basemap not in BASEMAP_KEYS:
        prev_basemap = "satellite"

    place_search_clicked = False
    place_query = ""
    d96_jump_clicked = False
    e_jump = 0.0
    n_jump = 0.0
    wgs_jump_clicked = False
    lat_jump = center_lat
    lon_jump = center_lon

    with st.container(border=True):
        # Vrstica 1: Satelitski senzor + Prostorska ločljivost (podlage so v Leaflet LayerControl zgoraj desno)
        selected_basemap = prev_basemap
        if show_sensor_row:
            col_sensor, col_res = st.columns([1.45, 1.0], vertical_alignment="bottom")
            with col_sensor:
                _touch_selector(
                    t("sensor_select_label"),
                    options=SENSOR_KEYS,
                    default=str(st.session_state.get("selected_sensor", SENSOR_S2)),
                    format_func=lambda s, _lang=lang: t(SENSOR_META[s]["pill_key"], lang=_lang),
                    key=f"{kp}_bar_sensor_select",
                    on_change=_sync_sensor_state,
                    args=(f"{kp}_bar_sensor_select",),
                )
            with col_res:
                _cur_s_bar = str(st.session_state.get("selected_sensor", SENSOR_S2))
                _s_meta_bar = SENSOR_META.get(_cur_s_bar, SENSOR_META[SENSOR_S2])
                _bar_res_opts: list[int] = list(_s_meta_bar.get("res_options", [10, 20, 30, 60]))[:4]
                _cur_r_bar = int(
                    st.session_state.get(
                        "resolution_m",
                        st.session_state.get("selected_resolution", _s_meta_bar.get("default_res", 10)),
                    )
                )
                if _cur_r_bar not in _bar_res_opts:
                    _cur_r_bar = int(_s_meta_bar.get("default_res", _bar_res_opts[0]))
                    if _cur_r_bar not in _bar_res_opts:
                        _cur_r_bar = _bar_res_opts[0]
                _res_ctrl_key = f"{kp}_bar_res_ctrl_{_cur_s_bar}"
                st.session_state[_res_ctrl_key] = _cur_r_bar
                _touch_selector(
                    t("sb_ctx_res"),
                    options=_bar_res_opts,
                    default=_cur_r_bar,
                    format_func=lambda r: f"{int(r)} m",
                    key=_res_ctrl_key,
                    on_change=_sync_resolution_state,
                    args=(_res_ctrl_key,),
                    use_pills=True,
                )

        # Vrstica 2: Preklopnik načina iskanja (Kraj / D96/TM / WGS84) + obrazec za takojšen skok
        loc_mode = _touch_selector(
            t("loc_mode_label"),
            options=LOC_MODE_KEYS,
            default=str(st.session_state.get("loc_search_mode", "place")),
            format_func=lambda k, _lang=lang: t(LOC_MODE_I18N[k], lang=_lang),
            key=f"{kp}_loc_search_mode_ctrl",
            label_visibility="collapsed",
        )
        st.session_state["loc_search_mode"] = loc_mode

        center_sig = f"{round(center_lat, 5)}_{round(center_lon, 5)}"

        if loc_mode == "place":
            if st_searchbox is not None:
                _active_loc_cur = str(
                    st.session_state.get("active_location_label")
                    or f"{center_lat:.4f}°, {center_lon:.4f}°"
                ).strip()
                _sb_placeholder = (
                    f"Išči nov kraj ali koordinate (trenutno: {_active_loc_cur})..."
                    if lang == "sl"
                    else f"Search new place or coordinates (current: {_active_loc_cur})..."
                )
                _sb_key = f"{kp}_place_searchbox"
                _sb_last_key = f"_last_sb_{_sb_key}"
                sel_place = st_searchbox(
                    _search_places_autocomplete,
                    placeholder=_sb_placeholder,
                    default=None,
                    clear_on_submit=True,
                    rerun_on_update=True,
                    edit_after_submit="disabled",
                    debounce=250,
                    key=_sb_key,
                )
                if isinstance(sel_place, str) and sel_place.strip():
                    sel_place = _resolve_raw_place_text(sel_place.strip(), lang=lang)
                if isinstance(sel_place, dict) and "lat" in sel_place and "lon" in sel_place:
                    _sb_lat = round(float(sel_place["lat"]), 6)
                    _sb_lon = round(float(sel_place["lon"]), 6)
                    _sb_name = str(sel_place.get("name", "")).strip() or f"{_sb_lat:.4f}°, {_sb_lon:.4f}°"
                    _sb_sig = (_sb_lat, _sb_lon, _sb_name)
                    if isinstance(st.session_state.get(_sb_key), dict):
                        st.session_state[_sb_key]["result"] = None
                    if _sb_sig != st.session_state.get(_sb_last_key):
                        st.session_state[_sb_last_key] = _sb_sig
                        _jump_to_location(_sb_lat, _sb_lon, _sb_name, zoom=12)
                elif sel_place is None:
                    st.session_state[_sb_last_key] = None
            else:
                with st.form(f"{kp}_place_search_form", border=False):
                    c_in, c_go = st.columns([3.4, 1.0], vertical_alignment="bottom")
                    with c_in:
                        place_query = st.text_input(
                            t("place_search_label"),
                            value="",
                            placeholder=t("place_search_placeholder_smart"),
                            label_visibility="collapsed",
                            key=f"{kp}_place_search_input",
                        )
                    with c_go:
                        place_search_clicked = st.form_submit_button(
                            t("btn_place_search_short"),
                            type="secondary",
                            width="stretch",
                        )

        elif loc_mode == "d96":
            e_cur, n_cur = transform_coords(center_lon, center_lat, EPSG_WGS84, EPSG_D96TM)
            with st.form(f"{kp}_d96_jump_form", border=False):
                c_e, c_n, c_btn = st.columns([1.2, 1.2, 1.15], vertical_alignment="bottom")
                with c_e:
                    e_jump = st.number_input(
                        t("e_input_label"),
                        value=round(float(e_cur), 1),
                        step=100.0,
                        format="%.1f",
                        key=f"{kp}_d96_e_{center_sig}",
                    )
                with c_n:
                    n_jump = st.number_input(
                        t("n_input_label"),
                        value=round(float(n_cur), 1),
                        step=100.0,
                        format="%.1f",
                        key=f"{kp}_d96_n_{center_sig}",
                    )
                with c_btn:
                    d96_jump_clicked = st.form_submit_button(
                        t("btn_jump_coords"),
                        type="secondary",
                        width="stretch",
                    )

        else:
            with st.form(f"{kp}_wgs84_jump_form", border=False):
                c_lat, c_lon, c_btn = st.columns([1.2, 1.2, 1.15], vertical_alignment="bottom")
                with c_lat:
                    lat_jump = st.number_input(
                        t("lat_input_label"),
                        min_value=-90.0,
                        max_value=90.0,
                        value=round(float(center_lat), 6),
                        step=0.005,
                        format="%.6f",
                        key=f"{kp}_wgs84_lat_{center_sig}",
                    )
                with c_lon:
                    lon_jump = st.number_input(
                        t("lon_input_label"),
                        min_value=-180.0,
                        max_value=180.0,
                        value=round(float(center_lon), 6),
                        step=0.005,
                        format="%.6f",
                        key=f"{kp}_wgs84_lon_{center_sig}",
                    )
                with c_btn:
                    wgs_jump_clicked = st.form_submit_button(
                        t("btn_jump_coords"),
                        type="secondary",
                        width="stretch",
                    )

        # Vrstica 3: Kompakten nadzor AOI (Klik+radij / Risanje / Prednastavitve SLO / GeoJSON)
        aoi_mode_widget_key = f"{ws_kp}_aoi_mode_ctrl"
        rad_slider_key = f"{ws_kp}_map_radius_slider"
        c_aoi_mode, c_aoi_ctrl = st.columns([1.45, 1.25], vertical_alignment="bottom")
        with c_aoi_mode:
            st.session_state[aoi_mode_widget_key] = aoi_mode_key
            _touch_selector(
                t("ws1_aoi_mode_label"),
                options=WS1_AOI_MODE_KEYS,
                default=aoi_mode_key,
                format_func=lambda k, _lang=lang: t(WS1_AOI_MODE_I18N[k], lang=_lang),
                key=aoi_mode_widget_key,
                on_change=_sync_ws1_aoi_mode,
                args=(aoi_mode_widget_key,),
                use_pills=True,
            )
        with c_aoi_ctrl:
            cur_sensor_ws1 = str(st.session_state.get("selected_sensor", SENSOR_S2))
            cur_res_ws1 = float(
                st.session_state.get(
                    "selected_resolution",
                    SENSOR_META.get(cur_sensor_ws1, {}).get("default_res", 10),
                )
            )
            ram_lims_aoi = get_dynamic_aoi_limits(cur_sensor_ws1, cur_res_ws1)
            max_rad_m = _get_effective_max_radius_m(cur_sensor_ws1, cur_res_ws1)
            max_area_lim = 9_000_000.0 if (_is_gee_engine_active() or is_gee_ready()) else max(250_000.0, float(ram_lims_aoi["max_area_km2"]))
            if aoi_mode_key in ("map", "preset"):
                pend_r_sec = st.session_state.pop("_pending_aoi_radius_m", None)
                if pend_r_sec is not None:
                    st.session_state["map_radius_m"] = int(pend_r_sec)
                radius_opts = _get_radius_steps_for_cap(max_rad_m)
                cur_rad = _snap_radius_to_step(
                    st.session_state.get("map_radius_m", 2000),
                    max_rad_m=max_rad_m,
                )
                st.session_state["map_radius_m"] = cur_rad
                st.session_state[rad_slider_key] = cur_rad
                st.select_slider(
                    t("radius_label"),
                    options=radius_opts,
                    format_func=_format_radius_step,
                    key=rad_slider_key,
                    on_change=_sync_ws1_radius,
                    args=(rad_slider_key,),
                    help=t("radius_help"),
                )
            elif aoi_mode_key == "draw":
                if st.session_state.get("drawn_polygon_4326") is not None:
                    if st.button(t("btn_clear_polygon"), width="stretch", key=f"{ws_kp}_btn_clear_drawn_poly"):
                        st.session_state["drawn_polygon_4326"] = None
                        st.session_state["draw_map_version"] = int(st.session_state["draw_map_version"]) + 1
                        st.rerun()
                else:
                    st.caption(f"✏️ {t('draw_waiting_status')}")
            else:
                uploaded_geojson = st.file_uploader(
                    t("geojson_upload_label"),
                    type=["geojson", "json"],
                    help=t("geojson_upload_help"),
                    label_visibility="collapsed",
                    key=f"{ws_kp}_geojson_uploader",
                )
                if uploaded_geojson is not None:
                    try:
                        gj_b4326, gj_b3794, gj_poly = _parse_geojson_aoi(uploaded_geojson)
                        gj_poly, was_clamped_gj, _ = clamp_polygon_to_max_area(
                            gj_poly, max_area_km2=max_area_lim
                        )
                        if was_clamped_gj:
                            from shapely.geometry import shape as _shp_gj

                            gj_b4326 = list(_shp_gj(gj_poly).bounds)
                            st.session_state["aoi_clamped_notice"] = max_area_lim
                        prev_gj = st.session_state.get("uploaded_geojson_aoi")
                        if not isinstance(prev_gj, dict) or prev_gj.get("name") != uploaded_geojson.name:
                            st.session_state["uploaded_geojson_aoi"] = {
                                "bbox_4326": gj_b4326,
                                "bbox_3794": gj_b3794,
                                "polygon": gj_poly,
                                "name": uploaded_geojson.name,
                            }
                            if gj_b4326 and len(gj_b4326) == 4:
                                st.session_state["map_lat"] = round(0.5 * (float(gj_b4326[1]) + float(gj_b4326[3])), 6)
                                st.session_state["map_lon"] = round(0.5 * (float(gj_b4326[0]) + float(gj_b4326[2])), 6)
                                _eq_r_gj = _bbox_4326_to_equiv_radius_m(gj_b4326)
                                _request_aoi_map_recenter(zoom=_radius_to_zoom(_eq_r_gj))
                            else:
                                _request_aoi_map_recenter()
                            st.session_state["active_location_label"] = uploaded_geojson.name
                            st.rerun()
                    except Exception as exc:
                        st.error(t("geojson_error", err=exc))
                elif st.session_state.get("uploaded_geojson_aoi"):
                    st.caption(f"✅ {st.session_state['uploaded_geojson_aoi'].get('name', 'GeoJSON')}")

        if aoi_mode_key == "preset":
            preset_opts = list(SLOVENIA_PRESETS.keys())
            preset_key = f"{ws_kp}_preset_select"
            last_preset_key = f"__{ws_kp}_last_applied_preset"
            cur_preset = st.session_state.get(preset_key)
            if cur_preset not in preset_opts:
                cur_preset = preset_opts[0]
            chosen_preset = _touch_selector(
                t("preset_select_label"),
                options=preset_opts,
                default=cur_preset,
                key=preset_key,
                use_pills=True,
                label_visibility="collapsed",
            )
            if chosen_preset != st.session_state.get(last_preset_key):
                st.session_state[last_preset_key] = chosen_preset
                _apply_slovenia_preset_ws1(chosen_preset)
                st.rerun()
            st.caption(t(SLOVENIA_PRESETS[chosen_preset]["desc_key"]))

        if show_continental_presets:
            with st.expander(t("continental_presets_header"), expanded=False):
                cp_cols = st.columns(3)
                for cp_col, (cp_key, cp_spec) in zip(cp_cols, CONTINENTAL_POLAR_PRESETS.items()):
                    with cp_col:
                        st.button(
                            t(cp_spec["label_key"]),
                            width="stretch",
                            key=f"{ws_kp}_continental_preset_{cp_key}",
                            on_click=_apply_continental_preset,
                            args=(cp_key,),
                        )

    if selected_basemap != prev_basemap:
        st.session_state["map_basemap"] = selected_basemap
        live_z = st.session_state.get("live_map_zoom")
        if live_z is not None:
            st.session_state["map_zoom"] = int(live_z)

    if place_search_clicked and place_query.strip():
        try:
            geo_res = geocode_place(place_query, lang=lang)
            if geo_res is not None:
                found_lat, found_lon, found_name = geo_res
                _jump_to_location(found_lat, found_lon, found_name, zoom=12)
                st.rerun()
            else:
                st.warning(t("place_not_found_warn", query=place_query.strip()))
        except Exception as exc:
            st.error(t("place_search_error", err=exc))

    if d96_jump_clicked:
        try:
            j_lon, j_lat = transform_coords(float(e_jump), float(n_jump), EPSG_D96TM, EPSG_WGS84)
            _jump_to_location(
                float(j_lat),
                float(j_lon),
                f"D96/TM ({float(e_jump):,.0f}, {float(n_jump):,.0f})",
                zoom=12,
            )
            st.rerun()
        except Exception as exc:
            st.error(t("place_search_error", err=exc))

    if wgs_jump_clicked:
        _jump_to_location(
            float(lat_jump),
            float(lon_jump),
            f"WGS84 ({float(lat_jump):.4f}°, {float(lon_jump):.4f}°)",
            zoom=12,
        )
        st.rerun()

    if st.session_state.get("geocoded_place_msg"):
        st.success(f"📍 {st.session_state['geocoded_place_msg']}")

    # Način 1: Interaktivno risanje poligona / pravokotnika na 470 px zemljevidu
    if aoi_mode_key == "draw":
        st.caption(t("draw_main_hint"))
        draw_ver = int(st.session_state.get("draw_map_version", 0))
        draw_map_key = f"{kp}_aoi_draw_map_{draw_ver}"
        draw_base_map = _build_draw_base_map(basemap_key=selected_basemap, lang=lang)
        _cur_drawn = st.session_state.get("drawn_polygon_4326")
        draw_fg = _build_draw_overlay_feature_group(_cur_drawn)
        _cam_zoom_ovr_d = st.session_state.get("aoi_camera_zoom_override")
        if _cam_zoom_ovr_d is not None:
            _draw_target_z = int(_cam_zoom_ovr_d)
        elif _cur_drawn is not None and bbox_4326 is not None:
            _draw_target_z = _radius_to_zoom(_bbox_4326_to_equiv_radius_m(bbox_4326))
        else:
            _draw_target_z = _radius_to_zoom(float(st.session_state.get("map_radius_m", 2000)))
        eff_center_d, eff_zoom_d = _resolve_st_folium_camera(
            draw_map_key,
            target_lat=center_lat,
            target_lon=center_lon,
            target_zoom=_draw_target_z,
            camera_epoch=int(st.session_state.get("aoi_camera_epoch", 1)),
        )
        draw_out = st_folium(
            draw_base_map,
            feature_group_to_add=draw_fg,
            center=eff_center_d,
            zoom=eff_zoom_d,
            height=470,
            use_container_width=True,
            returned_objects=["last_active_drawing", "all_drawings"],
            key=draw_map_key,
        )
        extracted_poly = _extract_drawn_polygon(draw_out)
        if extracted_poly is not None:
            ram_max_draw = float(get_ram_limits()["max_area_km2"])
            extracted_poly, was_clamped_draw, _ = clamp_polygon_to_max_area(
                extracted_poly, max_area_km2=ram_max_draw
            )
            prev_poly = st.session_state.get("drawn_polygon_4326")
            if json.dumps(extracted_poly, sort_keys=True) != json.dumps(prev_poly, sort_keys=True):
                st.session_state["drawn_polygon_4326"] = extracted_poly
                if was_clamped_draw:
                    st.session_state["aoi_clamped_notice"] = ram_max_draw
                    st.session_state["draw_map_version"] = int(st.session_state.get("draw_map_version", 0)) + 1
                st.rerun()

        clamped_notice = st.session_state.pop("aoi_clamped_notice", None)
        if clamped_notice is not None:
            st.info(t("aoi_clamped_info", max_area=float(clamped_notice)))

    # Način 2: Velik interaktivni zemljevid (klik posodobi središče AOI brez osveževanja iframe-a)
    else:
        is_click_mode = aoi_mode_key in ("map", "preset")
        if is_click_mode:
            st.caption(t("map_click_hint"))

        aoi_map_key = f"{kp}_interactive_aoi_map"
        cur_rad_m = int(st.session_state.get("map_radius_m", 2000))
        _cam_zoom_ovr = st.session_state.get("aoi_camera_zoom_override")
        if aoi_mode_key == "upload" and bbox_4326 is not None:
            _aoi_target_z = _radius_to_zoom(_bbox_4326_to_equiv_radius_m(bbox_4326, float(cur_rad_m)))
        elif _cam_zoom_ovr is not None:
            _aoi_target_z = int(_cam_zoom_ovr)
        else:
            _aoi_target_z = _radius_to_zoom(float(cur_rad_m))

        eff_center, eff_zoom = _resolve_st_folium_camera(
            aoi_map_key,
            target_lat=center_lat,
            target_lon=center_lon,
            target_zoom=_aoi_target_z,
            camera_epoch=int(st.session_state.get("aoi_camera_epoch", 1)),
            radius_sig=(cur_rad_m if is_click_mode else None),
        )
        main_base_map = _build_aoi_base_map(
            basemap_key=selected_basemap,
            lang=lang,
        )
        aoi_fg = _build_aoi_overlay_feature_group(
            center_lat=center_lat,
            center_lon=center_lon,
            bbox_3794=bbox_3794,
            bbox_4326=bbox_4326,
            polygon_geojson_4326=aoi_polygon_4326,
        )
        map_out = st_folium(
            main_base_map,
            feature_group_to_add=aoi_fg,
            center=eff_center,
            zoom=eff_zoom,
            height=470,
            use_container_width=True,
            returned_objects=["last_clicked", "last_active_drawing"],
            key=aoi_map_key,
        )
        if isinstance(map_out, dict):
            clicked = map_out.get("last_clicked")
            if isinstance(clicked, dict) and "lat" in clicked and "lng" in clicked:
                new_lat = round(float(clicked["lat"]), 6)
                new_lon = round(float(clicked["lng"]), 6)
                click_sig = (new_lat, new_lon)
                click_sig_key = f"_last_handled_click_sig_{aoi_map_key}"
                if click_sig != st.session_state.get(click_sig_key):
                    st.session_state[click_sig_key] = click_sig
                    st.session_state["last_processed_click"] = click_sig
                    if is_click_mode and (abs(new_lat - center_lat) > 1e-6 or abs(new_lon - center_lon) > 1e-6):
                        st.session_state["map_lat"] = new_lat
                        st.session_state["map_lon"] = new_lon
                        st.session_state["active_location_label"] = f"{new_lat:.4f}°, {new_lon:.4f}°"
                        st.session_state["geocoded_place_msg"] = None
                        st.rerun()


# ---------------------------------------------------------------------------
# Glavni tok aplikacije
# ---------------------------------------------------------------------------
def _render_relief_and_profile_section(
    *,
    target_bbox: list[float] | None,
    target_polygon: dict[str, Any] | None,
    target_crs: str,
    bbox_metric: list[float] | None,
    center_lat: float,
    center_lon: float,
    aoi_valid: bool,
    lang: str,
    key_prefix: str = "tab2_rel",
) -> None:
    """Izriše modul ⛰️ Relief (Copernicus DEM 30 m) in Vzdolžni prerez (A → B) z opcijskim indeksom."""
    st.subheader(t("relief_header"))
    st.caption(t("relief_intro"))

    can_load = (target_bbox is not None) and aoi_valid
    load_dem_clicked = st.button(
        t("relief_btn_load"),
        type="primary",
        width="stretch",
        disabled=not can_load,
        key=f"{key_prefix}_btn_load_dem",
    )

    if load_dem_clicked and target_bbox is not None:
        with st.spinner(t("relief_spinner", crs=format_crs_label(target_crs))):
            try:
                st.session_state["tab2_relief_data"] = None
                st.session_state["tab2_relief_sent_to_carto"] = False
                gc.collect()

                dem_da = load_relief_dem(
                    bbox_4326=target_bbox,
                    target_epsg=target_crs,
                    resolution=30.0,
                    aoi_polygon_4326=target_polygon,
                )
                derivs = compute_terrain_derivatives(dem_da)
                derivs["crs"] = target_crs
                derivs["bbox_4326"] = list(target_bbox)
                derivs["bbox_metric"] = list(bbox_metric) if bbox_metric else None
                derivs["polygon_4326"] = target_polygon
                st.session_state["tab2_relief_data"] = derivs
                gc.collect()
            except Exception as exc:
                st.error(t("relief_error", err=exc))

    rel_data: dict[str, Any] | None = st.session_state.get("tab2_relief_data")
    if not isinstance(rel_data, dict) or rel_data.get("elevation") is None:
        return

    r_stats: dict[str, Any] = rel_data["stats"]
    r_crs = str(rel_data.get("crs", target_crs))
    dem_elev_da: xr.DataArray = rel_data["elevation"]

    # 1. KPI vrstica za relief
    rk1, rk2, rk3, rk4, rk5 = st.columns(5)
    rk1.metric(
        t("relief_kpi_elev"),
        f"{r_stats['mean_h']:,.0f} m",
        delta=f"{r_stats['min_h']:,.0f} – {r_stats['max_h']:,.0f} m",
        delta_color="off",
    )
    rk2.metric(t("relief_kpi_diff"), f"{r_stats['relief_diff_m']:,.0f} m")
    rk3.metric(
        t("relief_kpi_slope"),
        f"{r_stats['mean_slope_deg']:.1f}°",
        delta=f"max {r_stats['max_slope_deg']:.1f}°",
        delta_color="off",
    )
    rk4.metric(
        t("relief_kpi_steep20"),
        f"{r_stats['steep_20_ha']:,.1f} ha",
        delta=f"{r_stats['steep_20_pct']:.1f} %",
        delta_color="off",
    )
    rk5.metric(
        t("relief_kpi_steep30"),
        f"{r_stats['steep_30_ha']:,.1f} ha",
        delta=f"{r_stats['steep_30_pct']:.1f} %",
        delta_color="off",
    )

    # 2. Izbor sloja reliefa (dotiku prijazni žetoni) + prosojnost
    col_rl, col_rop = st.columns([1.6, 1.0], vertical_alignment="bottom")
    with col_rl:
        r_layer_key = _touch_selector(
            t("relief_layer_label"),
            options=RELIEF_LAYER_KEYS,
            default="elevation",
            format_func=lambda k, _lang=lang: t(RELIEF_LAYER_I18N[k], lang=_lang),
            key="tab2_relief_layer_sel",
            use_pills=True,
        )
    with col_rop:
        r_opacity = st.slider(
            t("relief_opacity_label"),
            min_value=0,
            max_value=100,
            value=85,
            step=5,
            key=f"{key_prefix}_opacity",
        )

    # 3. Nastavitev profila A → B (da ga lahko takoj narišemo tudi na interaktivnem zemljevidu!)
    st.divider()
    st.markdown(f"#### {t('profile_header')}")
    st.caption(t("profile_caption"))

    pr_preset = _touch_selector(
        t("profile_preset_label"),
        options=PROFILE_PRESET_KEYS,
        default="w_e",
        format_func=lambda k, _lang=lang: t(PROFILE_PRESET_I18N[k], lang=_lang),
        key=f"{key_prefix}_profile_preset",
        use_pills=True,
    )

    x_vals_d = np.asarray(dem_elev_da.coords["x"].values, dtype=np.float64)
    y_vals_d = np.asarray(dem_elev_da.coords["y"].values, dtype=np.float64)
    x_min_d, x_max_d = float(np.min(x_vals_d)), float(np.max(x_vals_d))
    y_min_d, y_max_d = float(np.min(y_vals_d)), float(np.max(y_vals_d))

    if pr_preset != "custom":
        pt_a, pt_b = build_preset_transect_endpoints(dem_elev_da, preset=pr_preset)
    else:
        def_a, def_b = build_preset_transect_endpoints(dem_elev_da, preset="w_e")
        pa1, pa2, pb1, pb2 = st.columns(4)
        with pa1:
            xa_in = st.number_input(
                t("profile_pt_a_e"),
                min_value=x_min_d,
                max_value=x_max_d,
                value=float(np.clip(def_a[0], x_min_d, x_max_d)),
                step=100.0,
                format="%.1f",
                key=f"{key_prefix}_xa",
            )
        with pa2:
            ya_in = st.number_input(
                t("profile_pt_a_n"),
                min_value=y_min_d,
                max_value=y_max_d,
                value=float(np.clip(def_a[1], y_min_d, y_max_d)),
                step=100.0,
                format="%.1f",
                key=f"{key_prefix}_ya",
            )
        with pb1:
            xb_in = st.number_input(
                t("profile_pt_b_e"),
                min_value=x_min_d,
                max_value=x_max_d,
                value=float(np.clip(def_b[0], x_min_d, x_max_d)),
                step=100.0,
                format="%.1f",
                key=f"{key_prefix}_xb",
            )
        with pb2:
            yb_in = st.number_input(
                t("profile_pt_b_n"),
                min_value=y_min_d,
                max_value=y_max_d,
                value=float(np.clip(def_b[1], y_min_d, y_max_d)),
                step=100.0,
                format="%.1f",
                key=f"{key_prefix}_yb",
            )
        pt_a = (float(xa_in), float(ya_in))
        pt_b = (float(xb_in), float(yb_in))

    # Pretvori A in B v WGS84 za prikaz oranžne linije A → B na interaktivnem Slippy zemljevidu
    transect_ll = None
    try:
        lon_a, lat_a = transform_coords(pt_a[0], pt_a[1], r_crs, EPSG_WGS84)
        lon_b, lat_b = transform_coords(pt_b[0], pt_b[1], r_crs, EPSG_WGS84)
        transect_ll = ((lat_a, lon_a), (lat_b, lon_b))
    except Exception:
        transect_ll = None

    # 4. Interaktivni Slippy zemljevid reliefa + barvna lestvica + GeoTIFF / Kartografija
    active_r_da: xr.DataArray = rel_data[r_layer_key]
    r_spec = TERRAIN_LAYER_SPECS[r_layer_key]
    r_lbl = t(RELIEF_LAYER_I18N[r_layer_key], lang=lang)
    if r_spec.get("auto_range"):
        r_vmin = float(r_stats.get("min_h", 0.0))
        r_vmax = max(r_vmin + 1.0, float(r_stats.get("max_h", 2500.0)))
    else:
        r_vmin = float(r_spec["vmin"])
        r_vmax = float(r_spec["vmax"])

    st.markdown(
        build_horizontal_colorbar_html(
            cmap_name=str(r_spec["cmap"]),
            vmin=r_vmin,
            vmax=r_vmax,
            label=f"Copernicus DEM 30 m — {r_lbl}",
            units=str(r_spec.get("units", "")),
        ),
        unsafe_allow_html=True,
    )

    r_uri, r_bnds = raster_to_map_overlay_png(
        active_r_da,
        src_epsg=r_crs,
        is_rgb=False,
        cmap_name=str(r_spec["cmap"]),
        vmin=r_vmin,
        vmax=r_vmax,
    )
    r_bbox_4326 = rel_data.get("bbox_4326") or target_bbox
    c_lat_r = 0.5 * (r_bbox_4326[1] + r_bbox_4326[3]) if r_bbox_4326 else center_lat
    c_lon_r = 0.5 * (r_bbox_4326[0] + r_bbox_4326[2]) if r_bbox_4326 else center_lon
    slippy_rel = build_satellite_slippy_map(
        center_lat=c_lat_r,
        center_lon=c_lon_r,
        zoom=None,
        basemap_mode=str(st.session_state.get("map_basemap", "satellite")),
        overlay_layers=[
            {
                "name": f"⛰️ {r_lbl}",
                "image": r_uri,
                "bounds": r_bnds,
                "opacity": float(r_opacity) / 100.0,
                "show": True,
                "zindex": 18,
            }
        ],
        aoi_bbox_4326=r_bbox_4326,
        aoi_polygon_geojson=rel_data.get("polygon_4326"),
        aoi_bbox_3794=rel_data.get("bbox_metric"),
        aoi_outline_label=t("slippy_aoi_outline"),
        transect_latlon=transect_ll,
        lang=lang,
    )
    st_folium(
        slippy_rel,
        height=470,
        use_container_width=True,
        returned_objects=[],
        key=f"{key_prefix}_slippy_{r_layer_key}_{r_opacity}_{pr_preset}_{st.session_state.get('map_basemap', 'satellite')}",
    )

    # GeoTIFF + Pošlji v Izdelavo karte
    r_tif_bytes = export_to_geotiff_bytes(active_r_da, target_epsg=r_crs)
    r_epsg_tag = r_crs.replace("EPSG:", "EPSG")
    r_dl1, r_dl2 = st.columns(2)
    with r_dl1:
        st.download_button(
            label=t("relief_btn_dl_tif"),
            data=r_tif_bytes,
            file_name=f"CopernicusDEM_{r_layer_key}_{r_epsg_tag}_30m.tif",
            mime="image/tiff",
            width="stretch",
            key=f"{key_prefix}_dl_tif_{r_layer_key}",
        )
    with r_dl2:
        if st.button(
            t("relief_btn_send_carto"),
            width="stretch",
            key=f"{key_prefix}_send_carto",
        ):
            st.session_state["tab4_pending_source_select"] = "tab2_relief"
            st.session_state["tab2_relief_sent_to_carto"] = True
            st.session_state["pending_workspace"] = "ws_geo"
            st.rerun(scope="app")

    if st.session_state.get("tab2_relief_sent_to_carto"):
        st.success(t("relief_sent_carto_ok"))

    # 5. Dual-axis Plotly vzdolžni prerez (Elevation + opcijski aktivni indeks iz Zavihka 2)
    ov_da = st.session_state.get("tab2_index_da")
    ov_meta = st.session_state.get("tab2_index_meta")
    ov_available = (ov_da is not None) and isinstance(ov_meta, dict)
    use_ov = False
    ov_label = ""
    if ov_available:
        ov_k = str(ov_meta.get("index_key", "Index"))
        ov_unit = " [°C]" if ov_k == "LST" else ""
        ov_label = f"{ov_k}{ov_unit} ({ov_meta.get('date_str', '')})"
        use_ov = st.checkbox(
            t("profile_overlay_chk", name=ov_label),
            value=True,
            key=f"{key_prefix}_use_overlay",
        )

    if np.hypot(pt_b[0] - pt_a[0], pt_b[1] - pt_a[1]) <= 1.0:
        st.warning(t("profile_same_pts_warn"))
    else:
        prof_df, prof_sum = extract_transect_profile(
            dem_elev_da,
            pt_a,
            pt_b,
            n_samples=150,
            overlay_da=(ov_da if use_ov else None),
            overlay_name=(ov_label if use_ov else None),
        )
        pk1, pk2, pk3, pk4 = st.columns(4)
        pk1.metric(
            t("profile_kpi_len"),
            f"{prof_sum['total_length_km']:.2f} km",
            delta=f"{prof_sum['total_length_m']:,.0f} m",
            delta_color="off",
        )
        pk2.metric(t("profile_kpi_ascent"), f"+{prof_sum['total_ascent_m']:,.0f} m")
        pk3.metric(t("profile_kpi_descent"), f"−{prof_sum['total_descent_m']:,.0f} m")
        pk4.metric(t("profile_kpi_slope"), f"{prof_sum['mean_slope_pct']:.1f} %")

        fig_prof = make_subplots(specs=[[{"secondary_y": True}]])
        fig_prof.add_trace(
            go.Scatter(
                x=prof_df["distance_m"],
                y=prof_df["elevation_m"],
                mode="lines",
                name=t("profile_yaxis_elev"),
                line=dict(color="#0F766E", width=2.4),
                fill="tozeroy",
                fillcolor="rgba(15, 118, 110, 0.18)",
                hovertemplate="d = %{x:,.0f} m<br>H = %{y:,.1f} m<extra></extra>",
            ),
            secondary_y=False,
        )
        if prof_sum.get("has_overlay") and "overlay_value" in prof_df.columns:
            fig_prof.add_trace(
                go.Scatter(
                    x=prof_df["distance_m"],
                    y=prof_df["overlay_value"],
                    mode="lines",
                    name=str(prof_sum["overlay_name"]),
                    line=dict(color="#EA580C", width=2.2),
                    hovertemplate="d = %{x:,.0f} m<br>" + str(prof_sum["overlay_name"]) + " = %{y:.3f}<extra></extra>",
                ),
                secondary_y=True,
            )
            fig_prof.update_yaxes(
                title_text=str(prof_sum["overlay_name"]),
                secondary_y=True,
                showgrid=False,
                color="#EA580C",
            )
        fig_prof.update_xaxes(title_text=t("profile_xaxis"), gridcolor="#E2E8F0")
        fig_prof.update_yaxes(
            title_text=t("profile_yaxis_elev"),
            secondary_y=False,
            gridcolor="#E2E8F0",
            color="#0F766E",
        )
        fig_prof.update_layout(
            title=t("profile_chart_title", crs=format_crs_label(r_crs, short=True)),
            height=410,
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            font=dict(color="#0F172A"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
            margin=dict(l=55, r=55, t=55, b=45),
        )
        st.plotly_chart(make_plotly_touch_safe(fig_prof, hovermode="x unified"), width="stretch", config=PLOTLY_TOUCH_SAFE_CONFIG, key=f"{key_prefix}_profile_plotly")

        st.download_button(
            label=t("profile_btn_dl_csv"),
            data=prof_df.to_csv(index=False).encode("utf-8"),
            file_name=f"profile_A_to_B_{r_epsg_tag}.csv",
            mime="text/csv",
            width="stretch",
            key=f"{key_prefix}_profile_dl_csv",
        )


# ---------------------------------------------------------------------------
# Hitri @st.fragment interaktivni prikazovalniki (brez ponovnega zagona app.py)
# ---------------------------------------------------------------------------
@st.fragment
def _render_tab1_scene_viewer_fragment(
    *,
    active_sensor: str,
    active_bbox: list[float] | None,
    active_polygon: dict[str, Any] | None,
    bbox_3794: list[float] | None,
    center_lat: float,
    center_lon: float,
    lang: str,
) -> None:
    """Fragment za pregledovalnik posnetka (Slippy Map / Plotly, prosojnost, razteg, gama)."""
    ds_show: xr.Dataset | None = st.session_state.get("loaded_scene_ds")
    _raw_disp = st.session_state.get("loaded_scene_display_ds")
    ds_disp_show: xr.Dataset | None = _raw_disp if _raw_disp is not None else ds_show
    meta: dict[str, Any] | None = st.session_state.get("loaded_scene_meta")

    if ds_show is None or meta is None or meta.get("sensor") != active_sensor:
        return

    st.divider()
    first_band = meta["bands"][0]
    h_px, w_px = ds_show[first_band].shape

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(t("m_date"), meta["date_str"])
    m2.metric(t("m_crs"), meta["crs"])
    m3.metric(t("m_res"), f"{meta['resolution_m']} m")
    m4.metric(t("m_dims"), f"{w_px} × {h_px} px")
    m5.metric(t("m_area"), f"{meta['area_km2']:.2f} km²")

    is_sar_active = active_sensor == SENSOR_S1
    is_modis_lst_active = active_sensor == SENSOR_MODIS_LST
    gamma_disabled = (is_sar_active and meta["vis_code"] in ("VV", "VH")) or is_modis_lst_active

    lst_stats_cur: dict[str, float] | None = None
    lst_spec_cur: dict[str, Any] | None = None
    if is_modis_lst_active:
        lst_spec_cur = MODIS_LST_VIS_SPECS.get(str(meta["vis_code"]), MODIS_LST_VIS_SPECS["LST_DAY"])
        lst_stats_cur = meta.get("lst_stats") or _compute_modis_lst_stats_and_range(
            ds_show[first_band], str(meta["vis_code"])
        )
        lk1, lk2, lk3, lk4 = st.columns(4)
        _mean_c = lst_stats_cur.get("mean_c", float("nan"))
        _min_c = lst_stats_cur.get("min_c", float("nan"))
        _max_c = lst_stats_cur.get("max_c", float("nan"))
        lk1.metric(t("modis_lst_kpi_min", lang=lang), f"{_min_c:.1f} °C" if math.isfinite(_min_c) else "—")
        lk2.metric(t("modis_lst_kpi_mean", lang=lang), f"{_mean_c:.1f} °C" if math.isfinite(_mean_c) else "—")
        lk3.metric(t("modis_lst_kpi_max", lang=lang), f"{_max_c:.1f} °C" if math.isfinite(_max_c) else "—")
        lk4.metric(t("modis_lst_kpi_valid", lang=lang), f"{float(lst_stats_cur.get('valid_pct', 0.0)):.1f} %")

    with st.container(border=True):
        c_vm, c_op, c_st, c_gm = st.columns([1.35, 1.0, 0.85, 1.0], vertical_alignment="bottom")
        with c_vm:
            t1_view_mode = _touch_selector(
                t("viewer_mode_label"),
                options=VIEWER_MODE_KEYS,
                default="slippy",
                format_func=lambda k, _lang=lang: t(VIEWER_MODE_I18N[k], lang=_lang),
                key="tab1_viewer_mode",
            )
        with c_op:
            t1_opacity_pct = st.slider(
                t("opacity_layer_label"),
                min_value=0,
                max_value=100,
                value=100,
                step=5,
                disabled=(t1_view_mode != "slippy"),
                key="tab1_overlay_opacity",
            )
        with c_st:
            use_percentile = st.checkbox(
                t("stretch_label"),
                value=True,
                help=t("stretch_help"),
                key="tab1_stretch",
            )
        with c_gm:
            gamma_val = st.slider(
                t("gamma_label"),
                min_value=0.5,
                max_value=2.2,
                value=1.0,
                step=0.05,
                disabled=gamma_disabled,
                key="tab1_gamma",
            )

    vmin_lst_disp = (
        float(lst_stats_cur["vmin"]) if (use_percentile and lst_stats_cur) else float(lst_spec_cur["vmin"])
    ) if (is_modis_lst_active and lst_spec_cur) else None
    vmax_lst_disp = (
        float(lst_stats_cur["vmax"]) if (use_percentile and lst_stats_cur) else float(lst_spec_cur["vmax"])
    ) if (is_modis_lst_active and lst_spec_cur) else None

    if t1_view_mode == "slippy" and ds_disp_show is not None:
        st.caption(t("slippy_hint"))
        if is_sar_active and meta["vis_code"] in ("VV", "VH"):
            s_spec = SAR_METRICS[meta["vis_code"]]
            st.markdown(
                build_horizontal_colorbar_html(
                    cmap_name=str(s_spec["cmap"]),
                    vmin=float(s_spec["vmin"]),
                    vmax=float(s_spec["vmax"]),
                    label=f"Sentinel-1 {meta['vis_code']}",
                    units="dB",
                ),
                unsafe_allow_html=True,
            )
        elif is_modis_lst_active and lst_spec_cur is not None and vmin_lst_disp is not None and vmax_lst_disp is not None:
            st.markdown(
                build_horizontal_colorbar_html(
                    cmap_name=str(lst_spec_cur["cmap"]),
                    vmin=float(vmin_lst_disp),
                    vmax=float(vmax_lst_disp),
                    label=f"MODIS 11A2 — {t(lst_spec_cur['pill_key'], lang=lang)}",
                    units="°C",
                ),
                unsafe_allow_html=True,
            )

        png_uri_t1, bounds_t1, layer_name_t1 = _get_tab1_overlay_entry(
            ds_disp=ds_disp_show,
            meta=meta,
            use_percentile=use_percentile,
            gamma=gamma_val,
            lang=lang,
        )
        c_lat_t1 = 0.5 * (active_bbox[1] + active_bbox[3]) if active_bbox is not None else center_lat
        c_lon_t1 = 0.5 * (active_bbox[0] + active_bbox[2]) if active_bbox is not None else center_lon
        slippy_t1 = build_satellite_slippy_map(
            center_lat=c_lat_t1,
            center_lon=c_lon_t1,
            zoom=None,
            basemap_mode=str(st.session_state.get("map_basemap", "satellite")),
            overlay_layers=[
                {
                    "name": layer_name_t1,
                    "image": png_uri_t1,
                    "bounds": bounds_t1,
                    "opacity": float(t1_opacity_pct) / 100.0,
                    "show": True,
                    "zindex": 15,
                }
            ],
            aoi_bbox_4326=active_bbox,
            aoi_polygon_geojson=active_polygon,
            aoi_bbox_3794=st.session_state.get("search_bbox_3794") or bbox_3794,
            aoi_outline_label=t("slippy_aoi_outline"),
            lang=lang,
        )
        st_folium(
            slippy_t1,
            height=470,
            use_container_width=True,
            returned_objects=[],
            key=(
                f"tab1_slippy_{meta['scene_id']}_{meta['vis_code']}_"
                f"{t1_opacity_pct}_{use_percentile}_{gamma_val:.2f}_"
                f"{st.session_state.get('map_basemap', 'satellite')}"
            ),
        )
        st.caption(t("geodetic_separation_caption", crs=meta["crs"]))
    else:
        st.caption(t("viewer_zoom_hint"))
        if is_modis_lst_active and lst_spec_cur is not None:
            vis_lbl = t(lst_spec_cur["label_key"], lang=lang)
            fig_scene = _build_modis_lst_plotly(
                ds=ds_show,
                vis_code=str(meta["vis_code"]),
                vis_label=vis_lbl,
                target_crs=meta["crs"],
                tile_lbl=meta["mgrs_tile"],
                vmin=vmin_lst_disp,
                vmax=vmax_lst_disp,
                var_name=first_band,
            )
        elif active_sensor == SENSOR_S1:
            vis_lbl = t(SAR_VIS_SPECS[meta["vis_code"]]["label_key"])
            fig_scene = _build_sar_scene_plotly(
                ds=ds_show,
                vis_code=meta["vis_code"],
                vis_label=vis_lbl,
                target_crs=meta["crs"],
                use_percentile_stretch=use_percentile,
                gamma=gamma_val,
                tile_lbl=meta["mgrs_tile"],
            )
        else:
            vis_lbl = t(OPTICAL_COMPOSITE_SPECS[meta["vis_code"]]["label_key"])
            fig_scene = _build_optical_rgb_plotly(
                ds=ds_show,
                bands=meta["bands"],
                composite_label=vis_lbl,
                target_crs=meta["crs"],
                use_percentile_stretch=use_percentile,
                gamma=gamma_val,
                sensor_name=meta["sensor_name"],
                tile_lbl=meta["mgrs_tile"],
            )

        st.plotly_chart(
            make_plotly_touch_safe(fig_scene, hovermode="closest"),
            width="stretch",
            config=PLOTLY_TOUCH_SAFE_CONFIG,
            key="tab1_plotly_raster_viewer",
        )

    if active_sensor == SENSOR_S1:
        cloud_disp = "— (SAR)"
    elif active_sensor in MODIS_SENSORS:
        cloud_disp = "8-dnevni mozaik" if lang == "sl" else "8-day composite"
    else:
        cloud_disp = "—" if meta["cloud_cover"] is None else f"{meta['cloud_cover']:.1f} %"

    if active_sensor == SENSOR_S2:
        pb_val = ds_show.attrs.get("processing_baseline", "—")
        off_yn = t("yes") if ds_show.attrs.get("radiometric_offset_applied") else t("no")
        cal_str = f"ESA PB {pb_val} (offset -1000: {off_yn})"
    elif active_sensor == SENSOR_LANDSAT:
        cal_str = "USGS C2 L2 (DN × 0.0000275 − 0.2)"
    elif active_sensor == SENSOR_MODIS_SR:
        cal_str = (
            "Produkt: 8-dnevni mozaik odboja (MOD09A1/MYD09A1, ×0.0001)"
            if lang == "sl"
            else "Product: 8-day Surface Reflectance Composite (MOD09A1/MYD09A1, ×0.0001)"
        )
    elif active_sensor == SENSOR_MODIS_LST:
        cal_str = (
            "Produkt: 8-dnevni LST mozaik (MOD11A2, ×0.02 − 273.15 °C)"
            if lang == "sl"
            else "Product: 8-day LST Composite (MOD11A2, ×0.02 − 273.15 °C)"
        )
    elif active_sensor == SENSOR_S1:
        cal_str = "Sentinel-1 RTC (10·log10 dB)"
    else:
        cal_str = str(active_sensor)

    st.caption(
        t(
            "caption_radiometry",
            scene_id=meta["scene_id"],
            platform=meta["platform"],
            cloud=cloud_disp,
            pb=cal_str,
        )
    )
    if active_sensor in MODIS_SENSORS:
        st.caption(t("modis_ocean_gee_hint", lang=lang))
        st.caption(t("modis_tile_seam_gee_note", lang=lang))

    tif_bytes = st.session_state.get("loaded_tif_bytes")
    _dl_c1, _dl_c2 = st.columns(2 if tif_bytes else 1)
    if tif_bytes:
        with _dl_c1:
            st.download_button(
                label=t("btn_download_rgb_tif"),
                data=tif_bytes,
                file_name=st.session_state.get("loaded_tif_filename") or "scene_clip.tif",
                mime="image/tiff",
                width="stretch",
                help=t("help_download_rgb_tif", bands=", ".join(meta["bands"]), crs=meta["crs"]),
            )
    with (_dl_c2 if tif_bytes else _dl_c1):
        if st.button(
            t("btn_send_tab1_carto", lang=lang),
            width="stretch",
            key="tab1_send_to_carto_btn",
        ):
            st.session_state["karto_custom_ai_layer"] = None
            st.session_state["tab4_pending_source_select"] = "tab1_scene"
            st.session_state["pending_workspace"] = "ws_geo"
            st.rerun(scope="app")


@st.fragment
def _render_tab2_sar_viewer_fragment(
    *,
    active_bbox: list[float] | None,
    active_polygon: dict[str, Any] | None,
    bbox_3794: list[float] | None,
    center_lat: float,
    center_lon: float,
    lang: str,
) -> None:
    """Fragment za dinamični prag SAR maske voda/poplav in prosojnost Slippy Map."""
    ds_sar_loaded: xr.Dataset | None = st.session_state.get("tab2_sar_ds")
    _raw_sar_disp = st.session_state.get("tab2_sar_display_ds")
    ds_sar_disp: xr.Dataset | None = _raw_sar_disp if _raw_sar_disp is not None else ds_sar_loaded
    sar_meta: dict[str, Any] | None = st.session_state.get("tab2_sar_meta")
    if ds_sar_loaded is None or sar_meta is None:
        return

    st.divider()
    with st.container(border=True):
        c_thr, c_vm, c_op = st.columns([1.2, 1.3, 1.0], vertical_alignment="bottom")
        with c_thr:
            sar_thr_db = st.slider(
                t("sar_water_thr_label"),
                min_value=-25.0,
                max_value=-8.0,
                value=-16.0,
                step=0.5,
                help=t("sar_water_thr_help"),
                key="tab2_sar_water_thr",
            )
        with c_vm:
            t2_sar_view_mode = _touch_selector(
                t("viewer_mode_label"),
                options=VIEWER_MODE_KEYS,
                default="slippy",
                format_func=lambda k, _lang=lang: t(VIEWER_MODE_I18N[k], lang=_lang),
                key="tab2_sar_viewer_mode",
            )
        with c_op:
            t2_sar_opacity_pct = st.slider(
                t("opacity_index_label"),
                min_value=0,
                max_value=100,
                value=85,
                step=5,
                disabled=(t2_sar_view_mode != "slippy"),
                key="tab2_sar_overlay_opacity",
            )

    mask_da, water_stats = compute_sar_water_mask(
        ds_sar_loaded,
        threshold_db=float(sar_thr_db),
        polarization="VV",
        resolution_m=float(sar_meta["resolution_m"]),
    )
    vv_stats = compute_index_stats(ds_sar_loaded["VV"], resolution_m=float(sar_meta["resolution_m"]))

    if water_stats["valid_pixels"] == 0:
        st.warning(t("t2_no_valid_pixels"))
        return

    w1, w2, w3, w4 = st.columns(4)
    w1.metric(t("m_water_ha"), f"{water_stats['water_area_ha']:,.2f} ha")
    w2.metric(t("m_water_pct"), f"{water_stats['water_pct']:.2f} %")
    w3.metric(t("m_sar_vv_mean"), f"{vv_stats['mean']:.2f} dB")
    w4.metric(t("m_valid_ha"), f"{water_stats['valid_area_ha']:,.2f} ha")

    if t2_sar_view_mode == "slippy" and ds_sar_disp is not None:
        mask_disp_da, _ = compute_sar_water_mask(
            ds_sar_disp,
            threshold_db=float(sar_thr_db),
            polarization="VV",
            resolution_m=float(sar_meta["resolution_m"]),
        )
        st.caption(t("slippy_hint"))
        st.markdown(
            build_horizontal_colorbar_html(
                cmap_name="Greys",
                vmin=0.0,
                vmax=1.0,
                label=t("sar_water_map_title", thr=sar_thr_db, date=sar_meta["date_str"]),
                discrete_items=[
                    (t("sar_water_legend_water"), "#0369A1"),
                    (t("sar_water_legend_land"), "#CBD5E1"),
                ],
            ),
            unsafe_allow_html=True,
        )
        w_uri, w_bounds = raster_to_map_overlay_png(
            mask_disp_da,
            src_epsg=sar_meta["crs"],
            is_rgb=False,
            discrete_rgba_map=SAR_WATER_DISCRETE_RGBA,
        )
        c_lat_s1 = 0.5 * (active_bbox[1] + active_bbox[3]) if active_bbox is not None else center_lat
        c_lon_s1 = 0.5 * (active_bbox[0] + active_bbox[2]) if active_bbox is not None else center_lon
        slippy_s1 = build_satellite_slippy_map(
            center_lat=c_lat_s1,
            center_lon=c_lon_s1,
            zoom=None,
            basemap_mode=str(st.session_state.get("map_basemap", "satellite")),
            overlay_layers=[
                {
                    "name": f"🌊 SAR Water Mask ({sar_meta['date_str']}, VV < {sar_thr_db:.1f} dB)",
                    "image": w_uri,
                    "bounds": w_bounds,
                    "opacity": float(t2_sar_opacity_pct) / 100.0,
                    "show": True,
                    "zindex": 20,
                }
            ],
            aoi_bbox_4326=active_bbox,
            aoi_polygon_geojson=active_polygon,
            aoi_bbox_3794=st.session_state.get("search_bbox_3794") or bbox_3794,
            aoi_outline_label=t("slippy_aoi_outline"),
            lang=lang,
        )
        st_folium(
            slippy_s1,
            height=470,
            use_container_width=True,
            returned_objects=[],
            key=(
                f"tab2_sar_slippy_{sar_meta['scene_id']}_{sar_thr_db:.1f}_"
                f"{t2_sar_opacity_pct}_{st.session_state.get('map_basemap', 'satellite')}"
            ),
        )
        st.caption(t("geodetic_separation_caption", crs=sar_meta["crs"]))
    else:
        st.caption(t("viewer_zoom_hint"))
        fig_water = _build_sar_water_plotly(
            mask_da=mask_da,
            threshold_db=float(sar_thr_db),
            target_crs=sar_meta["crs"],
            date_str=sar_meta["date_str"],
            tile_lbl=sar_meta["mgrs_tile"],
            resolution_m=float(sar_meta["resolution_m"]),
        )
        st.plotly_chart(
            make_plotly_touch_safe(fig_water, hovermode="closest"),
            width="stretch",
            config=PLOTLY_TOUCH_SAFE_CONFIG,
            key="tab2_sar_water_plotly_viewer",
        )

    hist_vv = _build_sar_vv_histogram(
        vv_da=ds_sar_loaded["VV"],
        threshold_db=float(sar_thr_db),
        date_str=sar_meta["date_str"],
    )
    st.plotly_chart(make_plotly_touch_safe(hist_vv, hovermode="closest"), width="stretch", config=PLOTLY_TOUCH_SAFE_CONFIG, key="tab2_sar_vv_hist")

    water_tif_bytes = export_to_geotiff_bytes(mask_da, target_epsg=sar_meta["crs"])
    epsg_num = sar_meta["crs"].replace("EPSG:", "")
    thr_tag = f"{sar_thr_db:.1f}".replace("-", "m").replace(".", "p")
    water_fname = (
        f"S1RTC_{sar_meta['date_str']}_WaterMask_VV_{thr_tag}dB_"
        f"EPSG{epsg_num}_{sar_meta['resolution_m']}m.tif"
    )
    st.download_button(
        label=t("btn_download_sar_water_tif"),
        data=water_tif_bytes,
        file_name=water_fname,
        mime="image/tiff",
        width="stretch",
    )


@st.fragment
def _render_tab2_index_viewer_fragment(
    *,
    active_sensor: str,
    active_bbox: list[float] | None,
    active_polygon: dict[str, Any] | None,
    bbox_3794: list[float] | None,
    center_lat: float,
    center_lon: float,
    lang: str,
) -> None:
    """Fragment za prikaz spektralnega indeksa / NDSI snega / LST °C z nastavitvijo prosojnosti."""
    idx_da: xr.DataArray | None = st.session_state.get("tab2_index_da")
    _raw_idx_disp = st.session_state.get("tab2_index_display_da")
    idx_disp_da: xr.DataArray | None = _raw_idx_disp if _raw_idx_disp is not None else idx_da
    idx_stats: dict[str, Any] | None = st.session_state.get("tab2_index_stats")
    idx_meta: dict[str, Any] | None = st.session_state.get("tab2_index_meta")

    if (
        idx_da is None
        or idx_stats is None
        or idx_meta is None
        or idx_meta.get("sensor") != active_sensor
    ):
        return

    st.divider()
    if idx_stats["valid_pixels"] == 0:
        st.warning(t("t2_no_valid_pixels"))
        return

    sn_stats_show = st.session_state.get("tab2_snow_stats")
    sn_disp_show = st.session_state.get("tab2_snow_display_da")
    if idx_meta.get("index_key") == "NDSI" and isinstance(sn_stats_show, dict):
        s1, s2, s3, s4 = st.columns(4)
        s1.metric(
            t("snow_kpi_area"),
            f"{sn_stats_show['snow_area_km2']:,.2f} km²",
            delta=f"{sn_stats_show['snow_area_ha']:,.1f} ha",
            delta_color="off",
        )
        s2.metric(
            t("snow_kpi_share"),
            f"{sn_stats_show['snow_pct']:.1f} %",
            delta=format_crs_label(idx_meta["crs"], short=True),
            delta_color="off",
        )
        if (
            sn_stats_show.get("dem_available")
            and sn_stats_show.get("snowline_p10_m") is not None
        ):
            s3.metric(
                t("snow_kpi_snowline"),
                f"{sn_stats_show['snowline_p10_m']:,.0f} m n.m.",
            )
            s4.metric(
                t("snow_kpi_elev_range"),
                f"{sn_stats_show['snow_median_elev_m']:,.0f} / {sn_stats_show['snow_max_elev_m']:,.0f} m",
            )
        else:
            s3.metric(t("snow_kpi_snowline"), t("snow_kpi_snowline_na"))
            s4.metric(t("m_valid_ha"), f"{idx_stats['valid_area_ha']:,.1f} ha")
        st.caption(t("snow_depth_scientific_note"))

    if idx_meta.get("index_key") == "LST":
        lst_range = float(idx_stats["max"]) - float(idx_stats["min"])
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric(t("lst_kpi_min"), f"{idx_stats['min']:.1f} °C")
        k2.metric(t("lst_kpi_mean"), f"{idx_stats['mean']:.1f} °C")
        k3.metric(t("lst_kpi_max"), f"{idx_stats['max']:.1f} °C")
        k4.metric(t("lst_kpi_range"), f"{lst_range:.1f} °C")
        k5.metric(t("m_valid_ha"), f"{idx_stats['valid_area_ha']:,.2f} ha")
    else:
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric(t("m_mean"), f"{idx_stats['mean']:.3f}")
        k2.metric(t("m_median"), f"{idx_stats['median']:.3f}")
        k3.metric(t("m_std"), f"{idx_stats['std']:.3f}")
        k4.metric(t("m_valid_pct"), f"{idx_stats['valid_pct']:.1f} %")
        k5.metric(t("m_valid_ha"), f"{idx_stats['valid_area_ha']:,.2f} ha")

    col_vm2, col_op2 = st.columns([1.65, 1.0], vertical_alignment="bottom")
    with col_vm2:
        t2_view_mode = _touch_selector(
            t("viewer_mode_label"),
            options=VIEWER_MODE_KEYS,
            default="slippy",
            format_func=lambda k, _lang=lang: t(VIEWER_MODE_I18N[k], lang=_lang),
            key="tab2_index_viewer_mode",
        )
    with col_op2:
        t2_opacity_pct = st.slider(
            t("opacity_index_label"),
            min_value=0,
            max_value=100,
            value=85,
            step=5,
            disabled=(t2_view_mode != "slippy"),
            key="tab2_index_overlay_opacity",
        )

    if t2_view_mode == "slippy" and idx_disp_da is not None:
        idx_key_s = str(idx_meta["index_key"])
        idx_spec = SPECTRAL_INDICES[idx_key_s]
        st.caption(t("slippy_hint"))
        st.markdown(
            build_horizontal_colorbar_html(
                cmap_name=str(idx_spec["cmap"]),
                vmin=float(idx_spec["vmin"]),
                vmax=float(idx_spec["vmax"]),
                label=f"{idx_meta['sensor_name']} — {idx_key_s} ({idx_meta['date_str']})",
                units=str(idx_spec.get("units", "")),
            ),
            unsafe_allow_html=True,
        )

        idx_cache_sig = (
            idx_meta.get("scene_id", idx_meta["date_str"]),
            idx_key_s,
            idx_meta["crs"],
            idx_meta["resolution_m"],
            bool(idx_meta.get("mask_clouds", True)),
            bool(idx_meta.get("expanded_pan", False)),
        )
        idx_cached = st.session_state.get("tab2_index_overlay_cache")
        if isinstance(idx_cached, dict) and idx_cached.get("sig") == idx_cache_sig:
            idx_uri, idx_bounds = idx_cached["png_uri"], idx_cached["bounds"]
        else:
            idx_uri, idx_bounds = raster_to_map_overlay_png(
                idx_disp_da,
                src_epsg=idx_meta["crs"],
                is_rgb=False,
                cmap_name=str(idx_spec["cmap"]),
                vmin=float(idx_spec["vmin"]),
                vmax=float(idx_spec["vmax"]),
            )
            st.session_state["tab2_index_overlay_cache"] = {
                "sig": idx_cache_sig,
                "png_uri": idx_uri,
                "bounds": idx_bounds,
            }

        t2_overlays: list[dict[str, Any]] = []
        if idx_meta.get("rgb_overlay_uri") and idx_meta.get("rgb_overlay_bounds"):
            t2_overlays.append(
                {
                    "name": f"🛰️ RGB ({idx_meta['date_str']})",
                    "image": idx_meta["rgb_overlay_uri"],
                    "bounds": idx_meta["rgb_overlay_bounds"],
                    "opacity": 1.0,
                    "show": True,
                    "zindex": 12,
                }
            )
        else:
            _raw_t1_disp = st.session_state.get("loaded_scene_display_ds")
            t1_disp = _raw_t1_disp if _raw_t1_disp is not None else st.session_state.get("loaded_scene_ds")
            t1_meta = st.session_state.get("loaded_scene_meta")
            if t1_disp is not None and t1_meta is not None and t1_meta.get("sensor") == active_sensor:
                try:
                    t1_uri, t1_bnds, t1_lbl = _get_tab1_overlay_entry(
                        ds_disp=t1_disp,
                        meta=t1_meta,
                        use_percentile=bool(st.session_state.get("tab1_stretch", True)),
                        gamma=float(st.session_state.get("tab1_gamma", 1.0)),
                        lang=lang,
                    )
                    t2_overlays.append(
                        {
                            "name": t1_lbl,
                            "image": t1_uri,
                            "bounds": t1_bnds,
                            "opacity": 1.0,
                            "show": False,
                            "zindex": 12,
                        }
                    )
                except Exception:
                    pass

        t2_overlays.append(
            {
                "name": f"📊 {idx_key_s} ({idx_meta['date_str']})",
                "image": idx_uri,
                "bounds": idx_bounds,
                "opacity": float(t2_opacity_pct) / 100.0,
                "show": not (idx_key_s == "NDSI" and sn_disp_show is not None),
                "zindex": 18,
            }
        )

        if idx_key_s == "NDSI" and sn_disp_show is not None and isinstance(sn_stats_show, dict):
            try:
                sn_uri, sn_bnds = raster_to_map_overlay_png(
                    sn_disp_show,
                    src_epsg=idx_meta["crs"],
                    is_rgb=False,
                    discrete_rgba_map=SNOW_MASK_DISCRETE_RGBA,
                )
                t2_overlays.append(
                    {
                        "name": t("snow_mask_layer_name", thr=float(sn_stats_show.get("ndsi_thresh", 0.40))),
                        "image": sn_uri,
                        "bounds": sn_bnds,
                        "opacity": float(t2_opacity_pct) / 100.0,
                        "show": True,
                        "zindex": 22,
                    }
                )
            except Exception:
                pass

        c_lat_t2 = 0.5 * (active_bbox[1] + active_bbox[3]) if active_bbox is not None else center_lat
        c_lon_t2 = 0.5 * (active_bbox[0] + active_bbox[2]) if active_bbox is not None else center_lon
        slippy_t2 = build_satellite_slippy_map(
            center_lat=c_lat_t2,
            center_lon=c_lon_t2,
            zoom=None,
            basemap_mode=str(st.session_state.get("map_basemap", "satellite")),
            overlay_layers=t2_overlays,
            aoi_bbox_4326=active_bbox,
            aoi_polygon_geojson=active_polygon,
            aoi_bbox_3794=st.session_state.get("search_bbox_3794") or bbox_3794,
            aoi_outline_label=t("slippy_aoi_outline"),
            lang=lang,
        )
        st_folium(
            slippy_t2,
            height=470,
            use_container_width=True,
            returned_objects=[],
            key=(
                f"tab2_idx_slippy_{idx_meta.get('scene_id', idx_meta['date_str'])}_"
                f"{idx_key_s}_{t2_opacity_pct}_{len(t2_overlays)}_"
                f"{st.session_state.get('map_basemap', 'satellite')}"
            ),
        )
        st.caption(t("geodetic_separation_caption", crs=idx_meta["crs"]))
    else:
        st.caption(t("viewer_zoom_hint"))
        fig_idx = _build_index_plotly(
            index_da=idx_da,
            index_key=idx_meta["index_key"],
            target_crs=idx_meta["crs"],
            date_str=idx_meta["date_str"],
            tile_lbl=idx_meta["mgrs_tile"],
            resolution_m=float(idx_meta["resolution_m"]),
            sensor_name=idx_meta["sensor_name"],
        )
        st.plotly_chart(
            make_plotly_touch_safe(fig_idx, hovermode="closest"),
            width="stretch",
            config=PLOTLY_TOUCH_SAFE_CONFIG,
            key="tab2_index_plotly_viewer",
        )

    fig_hist = _build_index_histogram(
        index_da=idx_da,
        stats=st.session_state.get("tab2_stats"),
        index_key=idx_meta["index_key"],
        date_str=idx_meta["date_str"],
    )
    st.plotly_chart(make_plotly_touch_safe(fig_hist, hovermode="closest"), width="stretch", config=PLOTLY_TOUCH_SAFE_CONFIG, key="tab2_index_hist")

    idx_tif_bytes = st.session_state.get("tab2_tif_bytes")
    if idx_tif_bytes:
        st.download_button(
            label=t("btn_download_index_tif", idx=idx_meta["index_key"]),
            data=idx_tif_bytes,
            file_name=st.session_state.get("tab2_tif_filename") or f"{idx_meta['index_key']}.tif",
            mime="image/tiff",
            width="stretch",
            help=t("help_download_index_tif", idx=idx_meta["index_key"], crs=idx_meta["crs"]),
        )
    sn_tif_bytes = st.session_state.get("tab2_snow_tif_bytes")
    if idx_meta.get("index_key") == "NDSI" and sn_tif_bytes:
        st.download_button(
            label=t("btn_download_snow_tif"),
            data=sn_tif_bytes,
            file_name=st.session_state.get("tab2_snow_tif_filename") or "snow_mask_NDSI.tif",
            mime="image/tiff",
            width="stretch",
            key="tab2_dl_snow_mask_tif",
        )


def _ws2_all_core_bands_for_sensor(sensor: str, layer_mode: str) -> list[str]:
    """Return a compact superset of bands so switching RGB <-> NDVI/NDBI/NDWI/NDSI/NBR is instant (<1s) from cache."""
    s_norm = str(sensor or SENSOR_S2).strip().lower()
    lm = str(layer_mode or "RGB").strip().upper()
    if s_norm == SENSOR_S1:
        return ["vv", "vh"]
    if s_norm == SENSOR_S2:
        return ["B02", "B03", "B04", "B05", "B08", "B11", "B12", "SCL"]
    if s_norm == SENSOR_LANDSAT:
        bands = ["B02", "B03", "B04", "B08", "B11", "B12", "QA_PIXEL"]
        if lm == "LST":
            bands.append("ST_B10")
        return bands
    if lm in SPECTRAL_INDICES:
        return get_required_bands_for_sensor(sensor, lm, include_cloud_mask=False)
    return ["B02", "B03", "B04", "B08", "B11", "B12"]


def _fetch_ws2_comp_cached_bundle(
    *,
    cache_key: tuple[Any, ...],
    chosen_groups: list[Any],
    chosen_dates: list[str],
    bbox_4326: Sequence[float],
    target_epsg: str,
    resolution: float,
    sensor: str,
    layer_mode: str,
    aoi_polygon_4326: dict[str, Any] | None,
    all_candidates: Sequence[Any],
    candidates_by_date: dict[str, Any] | None,
    auto_cloud_fallback: bool,
    same_season_months: tuple[int, ...] | None,
) -> dict[str, Any]:
    """Download core bands for 2–3 dates concurrently ONCE and cache them in session_state for instant layer switching."""
    from concurrent.futures import ThreadPoolExecutor
    from casovne_vrste import load_clear_scene_with_fallback

    existing = st.session_state.get("ws2_comp_ds_cache")
    req_bands = _ws2_all_core_bands_for_sensor(sensor, layer_mode)
    if (
        isinstance(existing, dict)
        and existing.get("key") == cache_key
        and all(b in (existing.get("bands_loaded") or []) for b in req_bands)
    ):
        return existing

    is_sar = str(sensor) == SENSOR_S1

    def _load_one(idx_i: int, grp_i: Any, d_str: str) -> tuple[int, str, xr.Dataset, dict[str, Any]]:
        c_pool: list[Any] = []
        if candidates_by_date and str(d_str) in candidates_by_date:
            c_pool.extend(candidates_by_date[str(d_str)])
        if all_candidates:
            c_pool.extend(all_candidates)
        if not c_pool:
            c_pool = [grp_i]
        ds_ep, fb_info = load_clear_scene_with_fallback(
            target_date=str(d_str),
            all_candidates=c_pool,
            bbox_4326=bbox_4326,
            target_epsg=target_epsg,
            sensor=sensor,
            resolution=float(resolution),
            min_clear_pct=75.0,
            bands=req_bands,
            primary_group=grp_i,
            aoi_polygon_4326=aoi_polygon_4326,
            auto_fallback=bool(auto_cloud_fallback and not is_sar),
            same_season_months=same_season_months,
        )
        return idx_i, str(fb_info.get("actual_date") or d_str), ds_ep, fb_info

    loaded_rows: list[tuple[int, str, xr.Dataset, dict[str, Any]]] = []
    with ThreadPoolExecutor(max_workers=min(3, max(1, len(chosen_groups)))) as ex:
        futs = [ex.submit(_load_one, i, g, d) for i, (g, d) in enumerate(zip(chosen_groups, chosen_dates))]
        for f in futs:
            loaded_rows.append(f.result())
    loaded_rows.sort(key=lambda r: r[0])

    bundle = {
        "key": cache_key,
        "sensor": sensor,
        "crs": str(target_epsg),
        "resolution_m": int(round(float(resolution))),
        "bbox_4326": list(bbox_4326),
        "bands_loaded": list(req_bands),
        "dates": [r[1] for r in loaded_rows],
        "datasets": [r[2] for r in loaded_rows],
        "replacements": [r[3] for r in loaded_rows if isinstance(r[3], dict) and r[3].get("replaced")],
    }
    st.session_state["ws2_comp_ds_cache"] = bundle
    return bundle


def _build_ws2_comp_res_from_bundle(
    bundle: dict[str, Any],
    layer_mode: str,
    *,
    mask_clouds: bool = True,
) -> dict[str, Any]:
    """Instantly build swipe overlays, side-by-side PNGs, and Δ DataArray from cached WS2 scene datasets (<1s)."""
    from PIL import Image
    from casovne_vrste import _stretch_rgb_for_pil, pil_to_png_bytes, render_dataarray_to_pil

    sensor = str(bundle["sensor"])
    target_crs = str(bundle["crs"])
    res_m = int(bundle["resolution_m"])
    dates = list(bundle["dates"])
    datasets: list[xr.Dataset] = list(bundle["datasets"])
    is_sar = sensor == SENSOR_S1
    lm = str(layer_mode or "RGB").strip().upper()
    is_rgb_like = (not is_sar) and lm in ("RGB", "NIR")

    swipe_pngs: list[bytes] = []
    strip_pngs: list[bytes] = []
    overlay_uris: list[str] = []
    overlay_bounds: list[list[list[float]]] = []
    das: list[xr.DataArray] = []
    target_sz: tuple[int, int] | None = None

    for ds_raw, dt_s in zip(datasets, dates):
        y_coords = np.asarray(ds_raw.coords["y"].values, dtype=np.float64)
        if is_rgb_like:
            rgb_bands = ["B04", "B03", "B02"] if lm == "RGB" else ["B08", "B04", "B03"]
            uri_o, bnds_o = raster_to_map_overlay_png(
                ds_raw,
                src_epsg=target_crs,
                is_rgb=True,
                bands=rgb_bands,
                max_width=1300,
            )
            rgb_u8 = _stretch_rgb_for_pil(ds_raw, rgb_bands, y_coords)
            pil_im = Image.fromarray(rgb_u8, mode="RGB")
            if target_sz is None:
                target_sz = pil_im.size
            elif pil_im.size != target_sz:
                pil_im = pil_im.resize(target_sz, Image.Resampling.BILINEAR)
            png_b = pil_to_png_bytes(pil_im)
            swipe_pngs.append(png_b)
            strip_pngs.append(png_b)
            overlay_uris.append(uri_o)
            overlay_bounds.append(bnds_o)
        elif is_sar:
            da_m = extract_sar_metric(ds_raw, lm)
            s_spec = SAR_METRICS[lm]
            uri_o, bnds_o = raster_to_map_overlay_png(
                da_m,
                src_epsg=target_crs,
                is_rgb=False,
                cmap_name=str(s_spec["cmap"]),
                vmin=float(s_spec["vmin"]),
                vmax=float(s_spec["vmax"]),
                max_width=1300,
            )
            pil_im = render_dataarray_to_pil(
                da_m,
                cmap_name=str(s_spec["cmap"]),
                vmin=float(s_spec["vmin"]),
                vmax=float(s_spec["vmax"]),
                stamp_text=f"{dt_s} | {lm}",
                max_width=700,
                target_size=target_sz,
            )
            if target_sz is None:
                target_sz = pil_im.size
            png_b = pil_to_png_bytes(pil_im)
            swipe_pngs.append(png_b)
            strip_pngs.append(png_b)
            overlay_uris.append(uri_o)
            overlay_bounds.append(bnds_o)
            das.append(da_m)
        else:
            ds_use = ds_raw
            if mask_clouds:
                ds_use, _ = apply_cloud_mask(ds_raw, mask_clouds=True, sensor=sensor)
            da_m = compute_index(ds_use, lm)
            i_spec = SPECTRAL_INDICES[lm]
            uri_o, bnds_o = raster_to_map_overlay_png(
                da_m,
                src_epsg=target_crs,
                is_rgb=False,
                cmap_name=str(i_spec["cmap"]),
                vmin=float(i_spec["vmin"]),
                vmax=float(i_spec["vmax"]),
                max_width=1300,
            )
            pil_im = render_dataarray_to_pil(
                da_m,
                cmap_name=str(i_spec["cmap"]),
                vmin=float(i_spec["vmin"]),
                vmax=float(i_spec["vmax"]),
                stamp_text=f"{dt_s} | {lm}",
                max_width=700,
                target_size=target_sz,
            )
            if target_sz is None:
                target_sz = pil_im.size
            png_b = pil_to_png_bytes(pil_im)
            swipe_pngs.append(png_b)
            strip_pngs.append(png_b)
            overlay_uris.append(uri_o)
            overlay_bounds.append(bnds_o)
            das.append(da_m)

    da_first = das[0] if len(das) >= 2 else None
    da_last = das[-1] if len(das) >= 2 else None
    diff_da = None
    diff_tif = None
    diff_fname = None
    if da_first is not None and da_last is not None:
        from rasterio.enums import Resampling as _RioResamp

        da_l_al = da_last
        if da_l_al.shape != da_first.shape or da_l_al.rio.transform() != da_first.rio.transform():
            da_l_al = da_l_al.rio.reproject_match(da_first, resampling=_RioResamp.bilinear)
        diff_vals = (da_l_al.values.astype(np.float32) - da_first.values.astype(np.float32))
        diff_da = xr.DataArray(diff_vals, dims=da_first.dims, coords=da_first.coords, name=f"Delta_{lm}")
        if da_first.rio.crs is not None:
            diff_da = diff_da.rio.write_crs(da_first.rio.crs, inplace=False)
        diff_da = diff_da.rio.write_nodata(np.nan, inplace=False)
        diff_tif = export_to_geotiff_bytes(diff_da, target_epsg=target_crs)
        epsg_num = target_crs.replace("EPSG:", "")
        prefix = SENSOR_META.get(sensor, SENSOR_META[SENSOR_S2])["file_prefix"]
        diff_fname = f"{prefix}_delta_{lm}_{dates[0]}_to_{dates[-1]}_EPSG{epsg_num}_{res_m}m.tif"

        st.session_state["tab3_change_t1"] = da_first
        st.session_state["tab3_change_t2"] = da_last
        st.session_state["tab3_change_diff"] = diff_da
        st.session_state["tab3_change_meta"] = {
            "sensor": sensor,
            "index_key": lm,
            "date_t1": dates[0],
            "date_t2": dates[-1],
            "crs": target_crs,
            "resolution_m": res_m,
        }
        st.session_state["tab3_change_tif_bytes"] = diff_tif
        st.session_state["tab3_change_tif_filename"] = diff_fname

    return {
        "dates": dates,
        "layer_mode": lm,
        "sensor": sensor,
        "crs": target_crs,
        "resolution_m": res_m,
        "bbox_4326": bundle.get("bbox_4326"),
        "swipe_pngs": swipe_pngs,
        "strip_pngs": strip_pngs,
        "overlay_uris": overlay_uris,
        "overlay_bounds": overlay_bounds,
        "replacements": list(bundle.get("replacements") or []),
        "da_first": da_first,
        "da_last": da_last,
        "diff_da": diff_da,
        "tif_bytes": diff_tif,
        "tif_filename": diff_fname,
    }


def _render_comp3_swipe_fragment(
    *,
    active_sensor: str,
    ch_threshold: float,
    lang: str,
    active_bbox: Sequence[float] | None = None,
    active_polygon: dict[str, Any] | None = None,
    bbox_3794: Sequence[float] | None = None,
    center_lat: float = 46.0569,
    center_lon: float = 14.5058,
    swipe_opacity_pct: int = 95,
    show_delta_map: bool = True,
) -> None:
    """Interaktivna 2–3 datumska primerjava (zoomabilna zavesa, pas, Δ karta in prenos v Kartografijo)."""
    comp_show: dict[str, Any] | None = st.session_state.get("tab3_comp_result")
    if not (
        isinstance(comp_show, dict)
        and comp_show.get("sensor") == active_sensor
        and len(comp_show.get("swipe_pngs") or []) >= 2
    ):
        return

    c_dates: list[str] = list(comp_show["dates"])
    c_swipes: list[bytes] = list(comp_show["swipe_pngs"])
    c_strips: list[bytes] = list(comp_show["strip_pngs"])
    c_overlay_uris: list[str] = list(comp_show.get("overlay_uris") or [])
    c_overlay_bounds: list[list[list[float]]] = list(comp_show.get("overlay_bounds") or [])
    c_replacements: list[dict[str, Any]] = list(comp_show.get("replacements") or [])
    c_layer = str(comp_show["layer_mode"])
    c_is_sar = comp_show.get("sensor") == SENSOR_S1
    c_is_lst = (not c_is_sar) and c_layer == "LST"
    c_is_rgb = (not c_is_sar) and c_layer in ("RGB", "NIR")
    unit_b = " [dB]" if c_is_sar else (" [°C]" if c_is_lst else "")
    idx_lbl = f"{c_layer}{unit_b}"

    # Prikaz jasnih obvestil o samodejni zamenjavi oblačnih posnetkov nad AOI
    for rep in c_replacements:
        st.info(
            t(
                "comp3_replaced_badge",
                req=str(rep.get("requested_date", "")),
                orig_pct=float(rep.get("original_clear_pct", 0.0)),
                act=str(rep.get("actual_date", "")),
                act_pct=float(rep.get("actual_clear_pct", 0.0)),
            )
        )

    st.markdown(f"#### {t('swipe_header')}")
    has_zoom_swipe = (
        len(c_overlay_uris) == len(c_dates)
        and len(c_overlay_bounds) == len(c_dates)
        and all(bool(u) for u in c_overlay_uris)
    )
    st.caption(t("swipe_zoom_hint") if has_zoom_swipe else t("swipe_hint"))

    if len(c_dates) == 3:
        pair_map = {"0_1": (0, 1), "1_2": (1, 2), "0_2": (0, 2)}
        pair_choice = _touch_selector(
            t("comp3_swipe_pair_label"),
            options=["0_1", "1_2", "0_2"],
            default="0_2",
            format_func=lambda pk: (
                f"t{pair_map[pk][0] + 1} ({c_dates[pair_map[pk][0]]}) ↔ "
                f"t{pair_map[pk][1] + 1} ({c_dates[pair_map[pk][1]]})"
            ),
            key=f"tab3_comp3_pair_{active_sensor}",
            use_pills=True,
        )
        i_a, i_b = pair_map[pair_choice]
    else:
        i_a, i_b = 0, 1

    comp_bbox = comp_show.get("bbox_4326") or active_bbox
    if has_zoom_swipe:
        c_lat_s = (
            0.5 * (float(comp_bbox[1]) + float(comp_bbox[3]))
            if (comp_bbox is not None and len(comp_bbox) == 4)
            else float(center_lat)
        )
        c_lon_s = (
            0.5 * (float(comp_bbox[0]) + float(comp_bbox[2]))
            if (comp_bbox is not None and len(comp_bbox) == 4)
            else float(center_lon)
        )
        swipe_html = build_zoomable_swipe_map(
            overlay_uri_t1=c_overlay_uris[i_a],
            bounds_t1=c_overlay_bounds[i_a],
            overlay_uri_t2=c_overlay_uris[i_b],
            bounds_t2=c_overlay_bounds[i_b],
            label_t1=f"t{i_a + 1}: {c_dates[i_a]} ({idx_lbl})",
            label_t2=f"t{i_b + 1}: {c_dates[i_b]} ({idx_lbl})",
            center_lat=c_lat_s,
            center_lon=c_lon_s,
            basemap_mode=str(st.session_state.get("map_basemap", "satellite")),
            aoi_bbox_4326=comp_bbox,
            aoi_polygon_geojson=active_polygon,
            aoi_bbox_3794=bbox_3794,
            aoi_outline_label=t("slippy_aoi_outline"),
            height=470,
            opacity=float(swipe_opacity_pct) / 100.0,
            lang=lang,
        )
        components.html(swipe_html, height=480, scrolling=False)
    else:
        _render_before_after_swipe_html(
            png_t1_bytes=c_swipes[i_a],
            png_t2_bytes=c_swipes[i_b],
            label_t1=f"t{i_a + 1}: {c_dates[i_a]} ({idx_lbl})",
            label_t2=f"t{i_b + 1}: {c_dates[i_b]} ({idx_lbl})",
            height=520,
        )

    st.markdown(f"#### {t('comp3_strip_header', n=len(c_dates))}")
    strip_cols = st.columns(len(c_dates))
    for s_idx, col_st in enumerate(strip_cols):
        with col_st:
            st.image(c_strips[s_idx], width="stretch")
            st.caption(f"**t{s_idx + 1}:** `{c_dates[s_idx]}` · {idx_lbl}")

    da_t1_s = comp_show.get("da_first")
    da_t2_s = comp_show.get("da_last")
    da_diff_s = comp_show.get("diff_da")
    if show_delta_map and da_t1_s is not None and da_t2_s is not None and da_diff_s is not None:
        st.markdown(f"#### {t('comp3_delta_header', d_first=c_dates[0], d_last=c_dates[-1])}")
        summary = compute_change_summary(
            da_diff_s,
            resolution_m=float(comp_show["resolution_m"]),
            threshold=float(ch_threshold),
        )
        if summary["valid_pixels"] == 0:
            st.warning(t("t2_no_valid_pixels"))
        else:
            mean_str = (
                f"{summary['mean']:+.2f} dB"
                if c_is_sar
                else (f"{summary['mean']:+.2f} °C" if c_is_lst else f"{summary['mean']:+.3f}")
            )
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric(t("change_m_mean"), mean_str)
            c2.metric(
                t("change_m_pos", thr=ch_threshold),
                f"{summary['pos_area_ha']:,.2f} ha",
                delta=f"{summary['pos_pct']:.1f} %",
            )
            c3.metric(
                t("change_m_neg", thr=ch_threshold),
                f"{summary['neg_area_ha']:,.2f} ha",
                delta=f"-{summary['neg_pct']:.1f} %",
                delta_color="inverse",
            )
            c4.metric(
                t("change_m_stable", thr=ch_threshold),
                f"{summary['stable_area_ha']:,.2f} ha",
                delta=f"{summary['stable_pct']:.1f} %",
                delta_color="off",
            )
            c5.metric(
                t("change_m_valid"),
                f"{summary['valid_area_ha']:,.2f} ha",
                delta=f"{summary['valid_pct']:.1f} %",
                delta_color="off",
            )

            layer_labels = {
                "diff": t("change_panel_diff", idx=idx_lbl),
                "t1": t("change_panel_t1", idx=idx_lbl, d1=c_dates[0]),
                "t2": t("change_panel_t2", idx=idx_lbl, d2=c_dates[-1]),
            }
            view_layer = st.radio(
                t("composite_select_label"),
                options=["diff", "t1", "t2"],
                index=0,
                horizontal=True,
                format_func=lambda k: layer_labels[k],
                label_visibility="collapsed",
                key="tab3_change_layer_radio",
            )

            st.caption(t("viewer_zoom_hint"))
            fig_ch = _build_change_plotly(
                da_t1=da_t1_s,
                da_t2=da_t2_s,
                da_diff=da_diff_s,
                index_key=c_layer,
                target_crs=str(comp_show["crs"]),
                date_t1=c_dates[0],
                date_t2=c_dates[-1],
                resolution_m=float(comp_show["resolution_m"]),
                is_sar=c_is_sar,
                view_layer=view_layer,
            )
            st.plotly_chart(
                make_plotly_touch_safe(fig_ch, hovermode="closest"),
                width="stretch",
                config=PLOTLY_TOUCH_SAFE_CONFIG,
                key="tab3_change_plotly_viewer",
            )

    # Direct transfer of exact active comparison layer (t2 RGB / spectral index / Δ) to Kartografija
    diff_bytes = comp_show.get("tif_bytes")
    btn_cols = st.columns([1.15, 1.0] if diff_bytes else [1.0])
    with btn_cols[0]:
        if st.button(
            "🖨️ Pošlji trenutni sloj v Kartografijo" if lang == "sl" else "🖨️ Send Current Layer to Cartography",
            type="primary",
            width="stretch",
            key=f"tab3_comp_send_karto_{active_sensor}_{c_layer}",
        ):
            _loc_lbl_ws2 = str(st.session_state.get("active_location_label") or "AOI").strip()
            if _has_non_latin_script(_loc_lbl_ws2):
                _loc_lbl_ws2 = f"{float(center_lat):.4f}°, {float(center_lon):.4f}°"
            _s_short = SENSOR_META.get(active_sensor, SENSOR_META[SENSOR_S2])["short_name"]
            _crs_use = str(comp_show.get("crs") or CRS_D96TM)
            _ext_m = _bbox_4326_to_metric_extent(comp_bbox, _crs_use)
            _use_delta_export = bool(show_delta_map and da_diff_s is not None and not c_is_rgb)
            if _use_delta_export:
                _k_layer = {
                    "id": "karto_custom_ai_layer",
                    "label": f"🗺️ Primerjava: Δ {c_layer} ({c_dates[0]} → {c_dates[-1]}) — {_loc_lbl_ws2}",
                    "pre_styled_rgba": None,
                    "extent_m": _ext_m,
                    "raster": da_diff_s,
                    "crs": _crs_use,
                    "is_rgb": False,
                    "bands": None,
                    "use_percentile_stretch": False,
                    "gamma": 1.0,
                    "cmap_name": "RdBu",
                    "vmin": -0.5 if not c_is_sar else -6.0,
                    "vmax": 0.5 if not c_is_sar else 6.0,
                    "discrete_items": None,
                    "legend_title": f"Δ {idx_lbl}",
                    "legend_units": "",
                    "stats_summary": [
                        ("Obdobje" if lang == "sl" else "Period", f"{c_dates[0]} → {c_dates[-1]}"),
                        ("Senzor" if lang == "sl" else "Sensor", _s_short),
                    ],
                    "default_title": f"Karta sprememb Δ {c_layer} — {_loc_lbl_ws2}" if lang == "sl" else f"Change Map Δ {c_layer} — {_loc_lbl_ws2}",
                    "default_subtitle": f"{_s_short} | {c_dates[0]} → {c_dates[-1]} | {format_crs_label(_crs_use, short=True)}",
                    "sensor_label": _s_short,
                    "date_label": f"{c_dates[0]} → {c_dates[-1]}",
                    "resolution_m": float(comp_show.get("resolution_m", 20)),
                    "tif_bytes": diff_bytes,
                    "tif_filename": comp_show.get("tif_filename") or f"delta_{c_layer}.tif",
                    "file_stem": f"WS2_Delta_{c_layer}_{c_dates[0]}_{c_dates[-1]}".replace(" ", "_"),
                    "aoi_bbox_4326": comp_bbox,
                    "aoi_polygon_4326": active_polygon,
                }
            else:
                _rgba_t2 = _decode_data_uri_to_rgba(c_overlay_uris[i_b]) if has_zoom_swipe else None
                _sp = SPECTRAL_INDICES.get(c_layer, SAR_METRICS.get(c_layer, {}))
                _k_layer = {
                    "id": "karto_custom_ai_layer",
                    "label": f"🗺️ Primerjava: {_s_short} {c_layer} ({c_dates[i_b]}) — {_loc_lbl_ws2}",
                    "pre_styled_rgba": _rgba_t2,
                    "extent_m": _ext_m,
                    "raster": da_t2_s if (da_t2_s is not None and not c_is_rgb) else None,
                    "crs": _crs_use,
                    "is_rgb": c_is_rgb,
                    "bands": (["B04", "B03", "B02"] if c_layer == "RGB" else ["B08", "B04", "B03"]) if c_is_rgb else None,
                    "use_percentile_stretch": False,
                    "gamma": 1.0,
                    "cmap_name": str(_sp.get("cmap", "RdYlGn")),
                    "vmin": float(_sp.get("vmin", -1.0)),
                    "vmax": float(_sp.get("vmax", 1.0)),
                    "discrete_items": None,
                    "legend_title": f"{_s_short} {idx_lbl}",
                    "legend_units": "",
                    "stats_summary": [
                        ("Senzor" if lang == "sl" else "Sensor", _s_short),
                        ("Datum" if lang == "sl" else "Date", c_dates[i_b]),
                    ],
                    "default_title": f"{_s_short} {c_layer} — {_loc_lbl_ws2}",
                    "default_subtitle": f"{c_dates[i_b]} | {format_crs_label(_crs_use, short=True)}",
                    "sensor_label": _s_short,
                    "date_label": c_dates[i_b],
                    "resolution_m": float(comp_show.get("resolution_m", 20)),
                    "tif_bytes": diff_bytes,
                    "tif_filename": comp_show.get("tif_filename") or f"{c_layer}_{c_dates[i_b]}.tif",
                    "file_stem": f"WS2_{c_layer}_{c_dates[i_b]}".replace(" ", "_"),
                    "aoi_bbox_4326": comp_bbox,
                    "aoi_polygon_4326": active_polygon,
                }
            st.session_state["karto_custom_ai_layer"] = _k_layer
            st.session_state["tab4_pending_source_select"] = "karto_custom_ai_layer"
            st.session_state["_pending_nav_ws"] = "ws_geo"
            st.rerun(scope="app")
    if diff_bytes:
        with btn_cols[1]:
            st.download_button(
                label=t("btn_download_change_tif"),
                data=diff_bytes,
                file_name=comp_show.get("tif_filename") or "change_map.tif",
                mime="image/tiff",
                width="stretch",
                key=f"tab3_comp_dl_tif_{active_sensor}_{c_layer}",
            )


_QGIS_PAD_CSS = """
.dz-qgis-wrap {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  user-select: none;
  touch-action: none;
}
.dz-qgis-sheet {
  position: relative;
  width: 100%;
  background: #FFFFFF;
  border: 1.5px solid #334155;
  border-radius: 6px;
  box-shadow: inset 0 0 0 4px #F8FAFC, 0 2px 8px rgba(15, 23, 42, 0.08);
  overflow: hidden;
  background-image:
    linear-gradient(to right, rgba(148,163,184,0.18) 1px, transparent 1px),
    linear-gradient(to bottom, rgba(148,163,184,0.18) 1px, transparent 1px);
  background-size: 10% 10%;
}
.dz-qgis-mapzone {
  position: absolute;
  left: 8%;
  top: 10%;
  width: 84%;
  height: 78%;
  border: 1px dashed #94A3B8;
  background: rgba(241, 245, 249, 0.45);
  pointer-events: none;
}
.dz-qgis-item {
  position: absolute;
  transform: translate(-50%, -50%);
  padding: 4px 8px;
  border-radius: 6px;
  font-size: 11px;
  font-weight: 700;
  cursor: grab;
  white-space: nowrap;
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.16);
  border: 1.5px solid #0F766E;
  background: rgba(255, 255, 255, 0.94);
  color: #0F172A;
  z-index: 5;
}
.dz-qgis-item:active {
  cursor: grabbing;
  transform: translate(-50%, -50%) scale(1.04);
  z-index: 20;
}
.dz-qgis-hud {
  margin-top: 5px;
  font-size: 11px;
  color: #475569;
  display: flex;
  justify-content: space-between;
  font-variant-numeric: tabular-nums;
}
"""

_QGIS_PAD_JS = """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  if (!data) return;
  let root = parentElement.querySelector('.dz-qgis-wrap');
  if (!root) {
    root = document.createElement('div');
    root.className = 'dz-qgis-wrap';
    parentElement.appendChild(root);
  }
  const aspect = Number(data.aspect || 1.414);
  const items = Array.isArray(data.items) ? data.items : [];
  const hintTxt = String(data.hint || 'Drag blocks to position (X, Y %)');

  root.innerHTML = '';
  const sheet = document.createElement('div');
  sheet.className = 'dz-qgis-sheet';
  sheet.style.aspectRatio = String(aspect);
  sheet.style.minHeight = '165px';
  sheet.style.maxHeight = '265px';

  const mapZone = document.createElement('div');
  mapZone.className = 'dz-qgis-mapzone';
  sheet.appendChild(mapZone);

  const hud = document.createElement('div');
  hud.className = 'dz-qgis-hud';
  const hudLeft = document.createElement('span');
  hudLeft.textContent = hintTxt;
  const hudRight = document.createElement('span');
  hudRight.textContent = '';
  hud.appendChild(hudLeft);
  hud.appendChild(hudRight);

  items.forEach((it) => {
    const chip = document.createElement('div');
    chip.className = 'dz-qgis-item';
    chip.textContent = it.label;
    chip.style.borderColor = it.color || '#0F766E';
    chip.style.left = (Number(it.x) * 100).toFixed(1) + '%';
    chip.style.top = ((1.0 - Number(it.y)) * 100).toFixed(1) + '%';

    let curX = Number(it.x);
    let curY = Number(it.y);
    let dragging = false;

    const updateFromClient = (clientX, clientY) => {
      const rect = sheet.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      curX = Math.max(0.04, Math.min(0.96, (clientX - rect.left) / rect.width));
      const yFromTop = Math.max(0.04, Math.min(0.96, (clientY - rect.top) / rect.height));
      curY = 1.0 - yFromTop;
      chip.style.left = (curX * 100).toFixed(1) + '%';
      chip.style.top = (yFromTop * 100).toFixed(1) + '%';
      hudRight.textContent = it.label + ': X=' + Math.round(curX * 100) + '% · Y=' + Math.round(curY * 100) + '%';
    };

    chip.addEventListener('pointerdown', (ev) => {
      ev.preventDefault();
      dragging = true;
      if (chip.setPointerCapture) chip.setPointerCapture(ev.pointerId);
      updateFromClient(ev.clientX, ev.clientY);
    });
    chip.addEventListener('pointermove', (ev) => {
      if (!dragging) return;
      ev.preventDefault();
      updateFromClient(ev.clientX, ev.clientY);
    });
    const finishDrag = (ev) => {
      if (!dragging) return;
      dragging = false;
      updateFromClient(ev.clientX, ev.clientY);
      setTriggerValue('moved', {
        id: it.id,
        x: Math.round(curX * 1000) / 1000,
        y: Math.round(curY * 1000) / 1000,
        nonce: Date.now()
      });
    };
    chip.addEventListener('pointerup', finishDrag);
    chip.addEventListener('pointercancel', finishDrag);
    sheet.appendChild(chip);
  });

  root.appendChild(sheet);
  root.appendChild(hud);
}
"""

_QGIS_LAYOUT_PAD_V2 = (
    st.components.v2.component(
        "dz_qgis_layout_pad_v2",
        html="",
        css=_QGIS_PAD_CSS,
        js=_QGIS_PAD_JS,
        isolate_styles=True,
    )
    if hasattr(st, "components") and hasattr(st.components, "v2")
    else None
)


_CARTO_DEFAULT_FREE_POS: dict[str, dict[str, float]] = {
    "title": {"x": 0.05, "y": 0.93},
    "north": {"x": 0.88, "y": 0.84},
    "scale": {"x": 0.18, "y": 0.14},
    "legend": {"x": 0.87, "y": 0.52},
    "inset": {"x": 0.87, "y": 0.22},
    "custom_symbol": {"x": 0.90, "y": 0.88},
}

_KARTO_MANUAL_POS_DEFAULTS: dict[str, tuple[int, int]] = {
    "title": (5, 93),
    "north_arrow": (88, 84),
    "scale_bar": (18, 14),
    "legend": (87, 52),
    "inset_map": (87, 22),
    "custom_logo": (90, 88),
}
_KARTO_MANUAL_TO_CARTO_KEY: dict[str, str] = {
    "title": "title",
    "north_arrow": "north",
    "scale_bar": "scale",
    "legend": "legend",
    "inset_map": "inset",
    "custom_logo": "custom_symbol",
}
_CARTO_TO_KARTO_MANUAL_KEY: dict[str, str] = {v: k for k, v in _KARTO_MANUAL_TO_CARTO_KEY.items()}


def _apply_carto_layout_to_widgets(overrides: dict[str, Any]) -> None:
    """Apply a ``MapLayoutConfig`` partial override dict onto Workspace 3/4 widget session keys before widget creation."""
    cfg = merge_layout_config(overrides)
    mapping = {
        "tab4_page_format": cfg["paper_format"],
        "tab4_theme": cfg["theme"],
        "tab4_frame_style": cfg["frame_style"],
        "tab4_font_family": cfg["font_family"],
        "tab4_chk_title": bool(cfg["show_title"]),
        "tab4_title_pos": cfg["title_position"],
        "tab4_chk_footer": bool(cfg["show_footer"]),
        "tab4_note_pos": cfg["custom_note_position"],
        "tab4_chk_grid": bool(cfg["show_grid"]),
        "tab4_grid_type": cfg["grid_style"],
        "tab4_grid_style": cfg["grid_color"],
        "tab4_grid_alpha": float(cfg["grid_alpha"]),
        "tab4_grid_spacing": 0 if cfg["grid_spacing"] == "auto" else int(cfg["grid_spacing"]),
        "tab4_chk_aoi": bool(cfg["show_aoi_outline"]),
        "tab4_aoi_color": cfg["aoi_outline_color"],
        "karto_chk_north": bool(cfg["show_north_arrow"]),
        "karto_north_pos": cfg["north_position"],
        "karto_north_style": cfg["north_style"],
        "karto_north_size": cfg["north_size"],
        "karto_chk_scalebar": bool(cfg["show_scale_bar"]),
        "karto_scale_pos": cfg["scale_position"],
        "karto_scale_style": cfg["scale_style"],
        "karto_chk_num_scale": bool(cfg["show_numeric_scale"]),
        "karto_chk_legend": bool(cfg["show_legend"]),
        "karto_legend_pos": cfg["legend_position"],
        "karto_chk_leg_meta": bool(cfg["show_metadata_in_legend"]),
        "karto_chk_inset": bool(cfg["show_inset_map"]),
        "karto_inset_pos": cfg["inset_position"],
        "tab4_use_free_pos": bool(cfg.get("use_free_positions", False)),
        "karto_pos_mode": "manual" if bool(cfg.get("use_free_positions", False)) else "preset",
        "karto_sym_mode": str(cfg.get("custom_symbol_mode", "none")),
        "karto_sym_rm_bg": bool(cfg.get("custom_symbol_remove_bg", True)),
        "karto_sym_size": int(cfg.get("custom_symbol_size_pct", 12)),
        "karto_sym_x": int(round(float(cfg.get("custom_symbol_x", 0.90)) * 100)),
        "karto_sym_y": int(round(float(cfg.get("custom_symbol_y", 0.88)) * 100)),
    }
    for wk, wv in mapping.items():
        st.session_state[wk] = wv
        st.session_state[f"__touch_last_{wk}"] = wv

    if isinstance(cfg.get("free_positions"), dict) and cfg["free_positions"]:
        fp_merged = {k: dict(v) for k, v in _CARTO_DEFAULT_FREE_POS.items()}
        fp_merged.update(cfg["free_positions"])
        st.session_state["tab4_free_positions"] = fp_merged
        manual_sync = dict(_KARTO_MANUAL_POS_DEFAULTS)
        for c_k, c_pt in fp_merged.items():
            m_k = _CARTO_TO_KARTO_MANUAL_KEY.get(c_k, c_k)
            if m_k in manual_sync and isinstance(c_pt, dict):
                px_i = max(0, min(100, int(round(float(c_pt.get("x", 0.5)) * 100))))
                py_i = max(0, min(100, int(round(float(c_pt.get("y", 0.5)) * 100))))
                manual_sync[m_k] = (px_i, py_i)
        st.session_state["karto_manual_pos"] = manual_sync
        for _mk, (_mx, _my) in manual_sync.items():
            st.session_state[f"karto_pos_x_{_mk}"] = int(_mx)
            st.session_state[f"karto_pos_y_{_mk}"] = int(_my)

    if overrides.get("title"):
        st.session_state["tab4_title_input"] = str(overrides["title"])
    if overrides.get("subtitle") is not None and "subtitle" in overrides:
        st.session_state["tab4_subtitle_input"] = str(overrides["subtitle"])
    if overrides.get("author"):
        st.session_state["tab4_author_input"] = str(overrides["author"])
    if "custom_note_text" in overrides:
        st.session_state["tab4_note_input"] = str(overrides["custom_note_text"] or "")
    if "legend_title" in overrides and overrides["legend_title"]:
        st.session_state["karto_leg_title_input"] = str(overrides["legend_title"])


def _fetch_esri_basemap_print_rgba(
    bbox_4326: Sequence[float],
    target_epsg: str,
    *,
    max_dim: int = 900,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Fetch Esri World Imagery RGBA for an AOI bbox (or synthetic topographic canvas offline) as print fallback."""
    from PIL import Image

    bb = [float(v) for v in bbox_4326[:4]]
    ext_m = _bbox_4326_to_metric_extent(bb, str(target_epsg))
    if ext_m is None:
        ext_m = (0.0, 1000.0, 0.0, 1000.0)

    c_key = (tuple(round(v, 4) for v in bb), str(target_epsg), int(max_dim))
    cached_fb = st.session_state.get("tab4_esri_fallback_cache")
    if isinstance(cached_fb, dict) and cached_fb.get("key") == c_key and cached_fb.get("rgba") is not None:
        return cached_fb["rgba"], tuple(cached_fb["extent_m"])

    w, s, e, n = bb
    c_lat = 0.5 * (s + n)
    w_deg = max(1e-5, abs(e - w) * max(0.15, math.cos(math.radians(c_lat))))
    h_deg = max(1e-5, abs(n - s))
    if w_deg >= h_deg:
        px_w = int(max(300, min(max_dim, 800)))
        px_h = int(max(240, min(max_dim, round(px_w * (h_deg / w_deg)))))
    else:
        px_h = int(max(300, min(max_dim, 800)))
        px_w = int(max(240, min(max_dim, round(px_h * (w_deg / h_deg)))))

    rgba_u8: np.ndarray | None = None
    try:
        esri_url = (
            "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export"
            f"?bbox={w:.6f},{s:.6f},{e:.6f},{n:.6f}&bboxSR=4326&imageSR=3857"
            f"&size={px_w},{px_h}&format=png&f=image"
        )
        resp = requests.get(esri_url, timeout=8)
        if resp.ok and resp.content:
            import io as _io_fb

            with Image.open(_io_fb.BytesIO(resp.content)) as im_fb:
                rgba_u8 = np.asarray(im_fb.convert("RGBA"), dtype=np.uint8)
    except Exception:
        rgba_u8 = None

    if rgba_u8 is None or rgba_u8.ndim != 3 or rgba_u8.shape[2] != 4:
        yy, xx = np.mgrid[0:400, 0:400]
        base_r = np.clip(230.0 - 8.0 * np.sin(xx / 48.0) + 6.0 * np.cos(yy / 42.0), 205, 245)
        base_g = np.clip(236.0 - 6.0 * np.sin(xx / 48.0) + 5.0 * np.cos(yy / 42.0), 210, 248)
        base_b = np.clip(242.0 - 4.0 * np.sin(xx / 48.0) + 4.0 * np.cos(yy / 42.0), 215, 250)
        rgba_u8 = np.stack(
            [
                base_r.astype(np.uint8),
                base_g.astype(np.uint8),
                base_b.astype(np.uint8),
                np.full((400, 400), 255, dtype=np.uint8),
            ],
            axis=-1,
        )

    st.session_state["tab4_esri_fallback_cache"] = {
        "key": c_key,
        "rgba": rgba_u8,
        "extent_m": tuple(ext_m),
    }
    return rgba_u8, tuple(ext_m)


def _materialize_carto_source(
    src: dict[str, Any],
    *,
    eff_bbox: Sequence[float] | None,
    active_polygon: dict[str, Any] | None,
    lang: str,
    area_km2: float | None = None,
) -> dict[str, Any]:
    """Resolve lazy DEM or lazy GEE print rasters into ready-to-render arrays with Esri/basemap fallback."""
    out = dict(src)
    bb = list(eff_bbox or out.get("aoi_bbox_4326") or [])
    if len(bb) < 4:
        return out

    if out.get("is_lazy_dem"):
        if area_km2 is None:
            w, s, e, n = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
            c_lat = 0.5 * (s + n)
            est_area = abs(e - w) * 111.32 * max(0.12, math.cos(math.radians(c_lat))) * abs(n - s) * 111.32
        else:
            est_area = float(area_km2)
        dem_res_print = float(min(500.0, max(30.0, math.ceil(math.sqrt(max(est_area, 1.0) * 1e6 / 1_000_000.0) / 30.0) * 30.0)))
        dem_cache_key = (
            tuple(round(float(v), 4) for v in bb[:4]),
            str(out["crs"]),
            int(dem_res_print),
        )
        try:
            cached_dem = st.session_state.get("tab4_aoi_dem_cache")
            if isinstance(cached_dem, dict) and cached_dem.get("key") == dem_cache_key and cached_dem.get("da") is not None:
                dem_da = cached_dem["da"]
            else:
                dem_da = load_copernicus_dem(
                    bbox_4326=bb,
                    target_epsg=str(out["crs"]),
                    resolution=dem_res_print,
                    aoi_polygon_4326=active_polygon,
                )
                if dem_da is None:
                    raise RuntimeError(
                        "Copernicus DEM 30 m ni na voljo."
                        if lang == "sl"
                        else "Copernicus DEM 30 m is unavailable."
                    )
                st.session_state["tab4_aoi_dem_cache"] = {
                    "key": dem_cache_key,
                    "da": dem_da,
                }
            vals = np.asarray(dem_da.values, dtype=np.float32)
            fin = vals[np.isfinite(vals)]
            if fin.size == 0:
                raise RuntimeError(
                    "Naloženi reliefni raster nima veljavnih pikslov."
                    if lang == "sl"
                    else "Loaded DEM raster contains no valid elevation pixels."
                )
            out["raster"] = dem_da
            out["resolution_m"] = float(dem_res_print)
            out["vmin"] = float(np.nanpercentile(fin, 2))
            out["vmax"] = max(float(np.nanpercentile(fin, 98)), float(np.nanpercentile(fin, 2)) + 1.0)
            out["stats_summary"] = [
                ("Min H", f"{float(np.nanmin(fin)):,.0f} m"),
                ("Max H", f"{float(np.nanmax(fin)):,.0f} m"),
                ("Povprečje H" if lang == "sl" else "Mean H", f"{float(np.nanmean(fin)):,.0f} m"),
            ]
        except Exception as exc:
            rgba_fb, ext_fb = _fetch_esri_basemap_print_rgba(bb, str(out["crs"]))
            out["pre_styled_rgba"] = rgba_fb
            out["extent_m"] = ext_fb
            out["raster"] = None
            out["is_rgb"] = True
            out["sensor_label"] = "Esri World Imagery (Fallback)"
            out["_fallback_warning"] = (
                f"⚠️ Copernicus DEM ni dosegljiv ({exc}) — uporabljen satelitski Esri podložni mozaik."
                if lang == "sl"
                else f"⚠️ Copernicus DEM unavailable ({exc}) — using Esri basemap fallback."
            )
    elif out.get("is_lazy_gee"):
        g_meta = out.get("gee_meta") or {}
        g_bbox_use = out.get("aoi_bbox_4326") or bb
        gee_cache_key = (
            str(out.get("id")),
            str(out.get("gee_kind")),
            str(g_meta.get("sensor")),
            str(g_meta.get("vis_mode") or g_meta.get("index_name")),
            str(g_meta.get("start_date")),
            str(g_meta.get("end_date")),
            str(out["crs"]),
            tuple(round(float(v), 4) for v in g_bbox_use[:4]),
        )
        try:
            cached_gee = st.session_state.get("tab4_gee_raster_cache")
            if isinstance(cached_gee, dict) and cached_gee.get("key") == gee_cache_key and isinstance(cached_gee.get("data"), dict):
                g_print = cached_gee["data"]
            else:
                g_print = gee_fetch_print_raster(
                    g_bbox_use,
                    sensor=str(g_meta.get("sensor") or "sentinel-2-l2a"),
                    start_date=g_meta.get("start_date"),
                    end_date=g_meta.get("end_date"),
                    max_cloud_pct=float(st.session_state.get("search_max_cloud", 25.0)),
                    vis_mode=str(g_meta.get("vis_mode") or "RGB"),
                    index_name=(str(g_meta["index_name"]) if out.get("gee_kind") == "index" else None),
                    target_epsg=str(out["crs"]),
                    polygon_geojson=active_polygon,
                    max_dim=1400,
                )
                st.session_state["tab4_gee_raster_cache"] = {
                    "key": gee_cache_key,
                    "data": g_print,
                }
            out["pre_styled_rgba"] = g_print["rgba_u8"]
            out["extent_m"] = g_print["extent_m"]
            out["raster"] = g_print["raster_da"]
        except Exception as exc:
            rgba_fb, ext_fb = _fetch_esri_basemap_print_rgba(g_bbox_use, str(out["crs"]))
            out["pre_styled_rgba"] = rgba_fb
            out["extent_m"] = ext_fb
            out["raster"] = None
            out["is_rgb"] = True
            out["sensor_label"] = "Esri World Imagery (Fallback)"
            out["_fallback_warning"] = (
                f"⚠️ Prenos GEE rastra ni uspel ({exc}) — uporabljen Esri podložni mozaik."
                if lang == "sl"
                else f"⚠️ GEE raster fetch failed ({exc}) — using Esri basemap fallback."
            )
    return out


@st.fragment
def _render_cartography_fragment(
    *,
    active_sensor: str,
    active_sensor_cfg: dict[str, Any],
    active_bbox: list[float] | None,
    active_polygon: dict[str, Any] | None,
    target_crs: str,
    selected_resolution: int,
    area_km2: float,
    search_performed: bool,
    items: list[Any],
    summary_df: pd.DataFrame,
    default_scene_idx: int,
    lang: str,
    center_lat: float | None = None,
    center_lon: float | None = None,
    fallback_bbox: list[float] | None = None,
) -> None:
    """Fragment za QGIS-slog kartografski studio (300 DPI PDF/PNG/GeoTIFF, GEE sloji, X/Y postavitev, AI slog)."""
    st.subheader(t("carto_header"))
    st.caption(t("carto_intro"))

    eff_bbox = active_bbox or fallback_bbox
    eff_lat = float(center_lat if center_lat is not None else st.session_state.get("map_lat", 46.0569))
    eff_lon = float(center_lon if center_lon is not None else st.session_state.get("map_lon", 14.5058))
    if eff_bbox is None:
        _r_def = max(500.0, float(st.session_state.get("map_radius_m", 2000)))
        eff_bbox, _ = create_bbox_from_center(eff_lat, eff_lon, _r_def)

    eff_loc_lbl = str(st.session_state.get("active_location_label") or f"{eff_lat:.4f}°, {eff_lon:.4f}°")

    carto_sources = _collect_carto_sources(lang)
    has_loaded_sat_layer = len(carto_sources) > 0

    # Always include an immediate AOI Basemap + Copernicus DEM 30m source so Kartografija works on 1st load
    carto_sources.append(
        {
            "id": "aoi_dem_base",
            "is_lazy_dem": True,
            "label": (
                f"🗺️ Aktivno območje AOI — Relief (Copernicus DEM 30 m) · {eff_loc_lbl}"
                if lang == "sl"
                else f"🗺️ Active AOI — Relief (Copernicus DEM 30 m) · {eff_loc_lbl}"
            ),
            "raster": None,
            "crs": target_crs,
            "is_rgb": False,
            "bands": None,
            "use_percentile_stretch": False,
            "gamma": 1.0,
            "cmap_name": "terrain",
            "vmin": None,
            "vmax": None,
            "discrete_items": None,
            "legend_title": "Nadmorska višina [m]" if lang == "sl" else "Elevation [m]",
            "legend_units": "m",
            "stats_summary": [
                ("Lokacija" if lang == "sl" else "Location", eff_loc_lbl),
                ("Površina AOI" if lang == "sl" else "AOI Area", f"{area_km2:,.1f} km²"),
            ],
            "default_title": f"{'Topografska karta reliefa' if lang == 'sl' else 'Topographic Relief Map'} — {eff_loc_lbl}",
            "default_subtitle": f"Copernicus DEM 30 m | {format_crs_label(target_crs, short=True)}",
            "sensor_label": "Copernicus DEM 30 m",
            "date_label": date.today().isoformat(),
            "resolution_m": 30.0,
            "tif_bytes": None,
            "tif_filename": f"copernicus_dem_{date.today().isoformat()}.tif",
            "file_stem": f"aoi_dem_{date.today().isoformat()}",
            "aoi_bbox_4326": eff_bbox,
            "aoi_polygon_4326": active_polygon,
        }
    )

    # Apply any pending 1-click preset or AI layout overrides BEFORE instantiating widgets
    _pend_carto_w = st.session_state.pop("_pending_carto_widget_state", None)
    if isinstance(_pend_carto_w, dict):
        for _cwk, _cwv in _pend_carto_w.items():
            st.session_state[_cwk] = _cwv
            st.session_state[f"__touch_last_{_cwk}"] = _cwv
    pending_preset = st.session_state.pop("tab4_pending_preset", None)
    if pending_preset in LAYOUT_PRESETS:
        cur_merged = dict(st.session_state.get("tab4_layout_config") or DEFAULT_LAYOUT_CONFIG)
        cur_merged.update(LAYOUT_PRESETS[pending_preset])
        _apply_carto_layout_to_widgets(cur_merged)

    pending_overrides = st.session_state.pop("tab4_pending_layout_overrides", None)
    if isinstance(pending_overrides, dict) and pending_overrides:
        cur_merged = dict(st.session_state.get("tab4_layout_config") or DEFAULT_LAYOUT_CONFIG)
        cur_merged.update(pending_overrides)
        _apply_carto_layout_to_widgets(cur_merged)

    # Initialize toggle/slider widget keys cleanly via setdefault
    for _wk, _wdef in (
        ("tab4_chk_title", True),
        ("tab4_chk_footer", True),
        ("karto_chk_north", True),
        ("karto_chk_scalebar", True),
        ("karto_chk_num_scale", True),
        ("karto_chk_legend", True),
        ("karto_chk_leg_meta", True),
        ("karto_chk_inset", False),
        ("tab4_chk_grid", True),
        ("tab4_grid_alpha", 0.45),
        ("tab4_chk_aoi", True),
        ("tab4_frame_style", "simple_thin"),
        ("tab4_font_family", "IBM Plex Sans"),
        ("tab4_use_free_pos", False),
        ("karto_pos_mode", "preset"),
        ("karto_sym_mode", "none"),
        ("karto_sym_rm_bg", True),
        ("karto_sym_size", 12),
        ("karto_sym_x", 90),
        ("karto_sym_y", 88),
        ("karto_free_el_select", "north_arrow"),
    ):
        st.session_state.setdefault(_wk, _wdef)

    if not isinstance(st.session_state.get("tab4_free_positions"), dict):
        st.session_state["tab4_free_positions"] = {k: dict(v) for k, v in _CARTO_DEFAULT_FREE_POS.items()}

    if not isinstance(st.session_state.get("karto_manual_pos"), dict):
        _init_mp: dict[str, tuple[int, int]] = {}
        _leg_fp = st.session_state.get("tab4_free_positions") or {}
        for _mk, _mdef in _KARTO_MANUAL_POS_DEFAULTS.items():
            _ck = _KARTO_MANUAL_TO_CARTO_KEY[_mk]
            _lpt = _leg_fp.get(_ck)
            if isinstance(_lpt, dict) and ("x" in _lpt or "y" in _lpt):
                try:
                    _lx = max(2, min(98, int(round(float(_lpt.get("x", _mdef[0] / 100.0)) * 100))))
                    _ly = max(2, min(98, int(round(float(_lpt.get("y", _mdef[1] / 100.0)) * 100))))
                    _init_mp[_mk] = (_lx, _ly)
                    continue
                except Exception:
                    pass
            _init_mp[_mk] = (int(_mdef[0]), int(_mdef[1]))
        st.session_state["karto_manual_pos"] = _init_mp
    else:
        _norm_mp = dict(st.session_state["karto_manual_pos"])
        for _mk, _mdef in _KARTO_MANUAL_POS_DEFAULTS.items():
            _val = _norm_mp.get(_mk)
            if not (isinstance(_val, (tuple, list)) and len(_val) >= 2):
                _norm_mp[_mk] = (int(_mdef[0]), int(_mdef[1]))
            else:
                _norm_mp[_mk] = (max(0, min(100, int(_val[0]))), max(0, min(100, int(_val[1]))))
        st.session_state["karto_manual_pos"] = _norm_mp

    _cur_el_sel_raw = str(st.session_state.get("karto_free_el_select") or "north_arrow")
    if _cur_el_sel_raw in _CARTO_TO_KARTO_MANUAL_KEY:
        st.session_state["karto_free_el_select"] = _CARTO_TO_KARTO_MANUAL_KEY[_cur_el_sel_raw]
    elif _cur_el_sel_raw not in _KARTO_MANUAL_POS_DEFAULTS:
        st.session_state["karto_free_el_select"] = "north_arrow"

    # Normalize legacy lowercase paper_format value if persisted in session state
    if st.session_state.get("tab4_page_format") not in CARTO_FORMAT_KEYS:
        legacy_f = str(st.session_state.get("tab4_page_format") or "A4_LANDSCAPE").lower()
        st.session_state["tab4_page_format"] = {
            "a4_landscape": "A4_LANDSCAPE",
            "a4_portrait": "A4_PORTRAIT",
            "a3_landscape": "A3_LANDSCAPE",
            "square": "SQUARE_1_1",
        }.get(legacy_f, "A4_LANDSCAPE")

    st.markdown(
        """
<style>
@media (min-width: 900px) {
  [data-testid="stHorizontalBlock"]:has(.karto-sticky-preview-marker) {
    align-items: flex-start !important;
  }
  [data-testid="stColumn"]:has(.karto-sticky-preview-marker),
  [data-testid="column"]:has(.karto-sticky-preview-marker) {
    position: sticky !important;
    top: 3.75rem !important;
    align-self: flex-start !important;
    z-index: 2;
  }
}
</style>
        """,
        unsafe_allow_html=True,
    )

    col_cfg, col_prev = st.columns([0.42, 0.58], gap="large")

    with col_cfg:
        src_ids = [s["id"] for s in carto_sources]
        src_map = {s["id"]: s for s in carto_sources}
        pending_src = st.session_state.pop("tab4_pending_source_select", None)
        if pending_src in src_ids:
            st.session_state["tab4_source_select"] = pending_src
            st.session_state["tab4_last_src_sig"] = None
        if st.session_state.get("tab4_source_select") not in src_ids:
            st.session_state["tab4_source_select"] = src_ids[0]

        k_tab_layer, k_tab_text, k_tab_elem, k_tab_ai = st.tabs(
            [
                "1. Sloj & Papir" if lang == "sl" else "1. Layer & Paper",
                "2. Besedilo & Mreža" if lang == "sl" else "2. Text & Grid",
                "3. Elementi & Premik" if lang == "sl" else "3. Elements & Move",
                "4. AI slog" if lang == "sl" else "4. AI Style",
            ]
        )

        # --- TAB 1: Sloj & Papir (Layer, CRS, Paper, Frame, Font & Presets) ---
        with k_tab_layer:
            selected_src_id = st.selectbox(
                t("carto_layer_label"),
                options=src_ids,
                format_func=lambda sid: src_map[sid]["label"],
                key="tab4_source_select",
            )
            src = dict(src_map[selected_src_id])

            _carto_crs_mode = _touch_selector(
                t("output_crs_label"),
                options=CRS_MODE_KEYS,
                default=str(st.session_state.get("sidebar_crs_mode", "auto")),
                format_func=lambda m, _lang=lang: t(CRS_MODE_I18N[m], lang=_lang),
                key="tab4_crs_mode_select",
                use_pills=True,
            )
            st.session_state["sidebar_crs_mode"] = str(_carto_crs_mode)
            carto_target_crs, _ = get_best_metric_crs(eff_lat, eff_lon, mode=str(_carto_crs_mode))
            if src.get("is_lazy_dem"):
                src["crs"] = carto_target_crs
                src["default_subtitle"] = f"Copernicus DEM 30 m | {format_crs_label(carto_target_crs, short=True)}"
            elif src.get("is_lazy_gee"):
                src["crs"] = carto_target_crs

            if not has_loaded_sat_layer and search_performed and items and not summary_df.empty:
                if st.button(
                    t("carto_btn_quick_load"),
                    type="secondary",
                    width="stretch",
                    key="tab4_quick_load_btn",
                ):
                    is_sar_ql = active_sensor == SENSOR_S1
                    is_lst_ql = active_sensor == SENSOR_MODIS_LST
                    if is_sar_ql:
                        ql_vis = "SAR_FC"
                        ql_bands = SAR_VIS_SPECS[ql_vis]["bands"]
                        ql_vars = SAR_VIS_SPECS[ql_vis]["var_names"]
                    elif is_lst_ql:
                        ql_vis = "LST_DAY"
                        ql_bands = MODIS_LST_VIS_SPECS[ql_vis]["bands"]
                        ql_vars = MODIS_LST_VIS_SPECS[ql_vis]["var_names"]
                    else:
                        ql_vis = "RGB"
                        ql_bands = OPTICAL_COMPOSITE_SPECS[ql_vis]["bands"]
                        ql_vars = OPTICAL_COMPOSITE_SPECS[ql_vis]["bands"]
                    ql_res = max(1000, int(selected_resolution)) if is_lst_ql else int(selected_resolution)
                    ql_row = summary_df.iloc[default_scene_idx]
                    ql_item = items[default_scene_idx]
                    with st.spinner(t("carto_quick_load_spinner", crs=carto_target_crs)):
                        try:
                            ds_ql = load_scene(
                                sensor=active_sensor,
                                item=ql_item,
                                bbox_4326=eff_bbox,
                                bands=ql_bands,
                                target_epsg=carto_target_crs,
                                resolution=ql_res,
                                aoi_polygon_4326=active_polygon,
                            )
                            ql_tif = export_to_geotiff_bytes(ds_ql[ql_vars], target_epsg=carto_target_crs)
                            epsg_num_ql = carto_target_crs.split(":")[-1]
                            ql_fname = (
                                f"{active_sensor_cfg['file_prefix']}_{ql_vis}_"
                                f"{ql_row['date_str']}_EPSG{epsg_num_ql}_{ql_res}m.tif"
                            )
                            ql_meta: dict[str, Any] = {
                                "sensor": active_sensor,
                                "sensor_name": active_sensor_cfg["short_name"],
                                "date_str": str(ql_row["date_str"]),
                                "cloud_cover": (
                                    None if pd.isna(ql_row["cloud_cover"]) else float(ql_row["cloud_cover"])
                                ),
                                "mgrs_tile": _format_tile_label(str(ql_row["mgrs_tile"]), sensor=active_sensor),
                                "platform": str(ql_row["platform"]),
                                "scene_id": str(ql_row["id"]),
                                "crs": carto_target_crs,
                                "resolution_m": int(ql_res),
                                "bands": ql_vars,
                                "vis_code": ql_vis,
                                "area_km2": float(st.session_state["search_area_km2"] or area_km2),
                                "expanded_pan": False,
                            }
                            if is_lst_ql:
                                ql_var0 = ql_vars[0] if ql_vars[0] in ds_ql.data_vars else next(iter(ds_ql.data_vars))
                                ql_meta["lst_stats"] = _compute_modis_lst_stats_and_range(ds_ql[ql_var0], ql_vis)
                            st.session_state["loaded_scene_ds"] = ds_ql
                            st.session_state["loaded_scene_display_ds"] = ds_ql
                            st.session_state["loaded_scene_overlay_cache"] = None
                            st.session_state["loaded_scene_meta"] = ql_meta
                            st.session_state["loaded_tif_bytes"] = ql_tif
                            st.session_state["loaded_tif_filename"] = ql_fname
                            st.session_state["tab4_pending_source_select"] = "tab1_scene"
                            gc.collect()
                            st.rerun(scope="fragment")
                        except Exception as exc:
                            st.error(t("load_scene_error", err=exc))

            if st.session_state.get("tab4_last_src_sig") != src["label"]:
                st.session_state["tab4_title_input"] = src["default_title"]
                st.session_state["tab4_subtitle_input"] = src["default_subtitle"]
                st.session_state["karto_leg_title_input"] = str(src.get("legend_title") or "")
                st.session_state["tab4_last_src_sig"] = src["label"]

            if "tab4_author_input" not in st.session_state:
                st.session_state["tab4_author_input"] = t("carto_author_default")
            if "tab4_note_input" not in st.session_state:
                st.session_state["tab4_note_input"] = ""
            if "karto_leg_title_input" not in st.session_state:
                st.session_state["karto_leg_title_input"] = str(src.get("legend_title") or "")

            carto_fmt = _touch_selector(
                t("carto_format_label"),
                options=CARTO_FORMAT_KEYS,
                default="A4_LANDSCAPE",
                format_func=lambda k, _lang=lang: t(CARTO_FORMAT_I18N[k], lang=_lang),
                key="tab4_page_format",
                use_pills=True,
            )
            carto_theme = _touch_selector(
                t("carto_theme_label"),
                options=CARTO_THEME_KEYS,
                default="classic_light",
                format_func=lambda k, _lang=lang: t(CARTO_THEME_I18N[k], lang=_lang),
                key="tab4_theme",
                use_pills=True,
            )
            frame_style = _touch_selector(
                t("carto_frame_style_label"),
                options=CARTO_FRAME_STYLE_KEYS,
                default="simple_thin",
                format_func=lambda k, _lang=lang: t(CARTO_FRAME_STYLE_I18N[k], lang=_lang),
                key="tab4_frame_style",
                use_pills=True,
            )
            font_family = _touch_selector(
                t("carto_font_label"),
                options=CARTO_FONT_FAMILY_KEYS,
                default="IBM Plex Sans",
                key="tab4_font_family",
                use_pills=True,
            )

            st.caption(t("carto_presets_label"))
            pr_c1, pr_c2, pr_c3 = st.columns(3)
            with pr_c1:
                if st.button(t("carto_preset_thesis"), width="stretch", key="tab4_preset_thesis"):
                    st.session_state["tab4_pending_preset"] = "thesis"
                    st.rerun(scope="fragment")
            with pr_c2:
                if st.button(t("carto_preset_poster"), width="stretch", key="tab4_preset_poster"):
                    st.session_state["tab4_pending_preset"] = "poster"
                    st.rerun(scope="fragment")
            with pr_c3:
                if st.button(t("carto_preset_crisis"), width="stretch", key="tab4_preset_crisis"):
                    st.session_state["tab4_pending_preset"] = "crisis"
                    st.rerun(scope="fragment")

            _auth_u_ws4 = st.session_state.get("auth_user")
            if isinstance(_auth_u_ws4, dict) and _auth_u_ws4.get("username"):
                _uname_ws4 = str(_auth_u_ws4["username"])
                with st.expander(f"💾 {t('carto_saved_tpl_header', lang=lang)}", expanded=False):
                    sv_c1, sv_c2 = st.columns([1.45, 0.95], gap="small")
                    with sv_c1:
                        tpl_name_in = st.text_input(
                            t("carto_saved_tpl_header", lang=lang),
                            placeholder=t("carto_saved_tpl_name_ph", lang=lang),
                            label_visibility="collapsed",
                            key="tab4_saved_tpl_name_in",
                        )
                    with sv_c2:
                        if st.button(
                            t("carto_saved_tpl_save_btn", lang=lang),
                            width="stretch",
                            key="tab4_saved_tpl_save_btn",
                        ):
                            clean_tn = str(tpl_name_in or "").strip()
                            if clean_tn:
                                cur_cfg_save = dict(
                                    st.session_state.get("tab4_layout_config") or DEFAULT_LAYOUT_CONFIG
                                )
                                save_map_layout(_uname_ws4, clean_tn, cur_cfg_save, sync=True)
                                _maybe_auto_save_session()
                                st.success(t("carto_saved_tpl_saved_ok", lang=lang, name=clean_tn))
                                st.rerun(scope="fragment")

                    _user_layouts = list_map_layouts(_uname_ws4)
                    if _user_layouts:
                        _lnames = list(_user_layouts.keys())
                        sel_tpl = st.selectbox(
                            t("carto_saved_tpl_select_label", lang=lang),
                            options=_lnames,
                            key="tab4_saved_tpl_select",
                        )
                        tl_c1, tl_c2 = st.columns(2, gap="small")
                        with tl_c1:
                            if st.button(
                                t("carto_saved_tpl_load_btn", lang=lang),
                                width="stretch",
                                key="tab4_saved_tpl_load_btn",
                            ):
                                _cfg_load = (_user_layouts.get(sel_tpl) or {}).get("config")
                                if isinstance(_cfg_load, dict):
                                    st.session_state["tab4_pending_layout_overrides"] = dict(_cfg_load)
                                    st.toast(t("carto_saved_tpl_loaded_ok", lang=lang, name=sel_tpl))
                                    st.rerun(scope="fragment")
                        with tl_c2:
                            if st.button(
                                t("carto_saved_tpl_del_btn", lang=lang),
                                width="stretch",
                                key="tab4_saved_tpl_del_btn",
                            ):
                                delete_map_layout(_uname_ws4, sel_tpl, sync=True)
                                st.success(t("carto_saved_tpl_deleted_ok", lang=lang, name=sel_tpl))
                                st.rerun(scope="fragment")

        # --- TAB 2: Besedilo & Mreža (Title, Notes, Footer, Grid & AOI) ---
        with k_tab_text:
            chk_title = st.toggle(t("carto_chk_title"), key="tab4_chk_title")
            title_pos = _touch_selector(
                t("carto_title_pos_label"),
                options=CARTO_TITLE_POS_KEYS,
                default="top_left",
                format_func=lambda k, _lang=lang: t(CARTO_TITLE_POS_I18N[k], lang=_lang),
                key="tab4_title_pos",
                use_pills=True,
            )
            carto_title = st.text_input(t("carto_title_label"), key="tab4_title_input")
            carto_subtitle = st.text_input(t("carto_subtitle_label"), key="tab4_subtitle_input")
            carto_author = st.text_input(t("carto_author_label"), key="tab4_author_input")

            carto_note = st.text_input(
                t("carto_note_label"),
                placeholder=t("carto_note_placeholder"),
                key="tab4_note_input",
            )
            note_pos = _touch_selector(
                t("carto_note_pos_label"),
                options=CARTO_NOTE_POS_KEYS,
                default="bottom_right",
                format_func=lambda k, _lang=lang: t(CARTO_NOTE_POS_I18N[k], lang=_lang),
                key="tab4_note_pos",
                use_pills=True,
            )
            chk_footer = st.toggle(t("carto_chk_footer"), key="tab4_chk_footer")
            st.divider()

            chk_grid = st.toggle(t("carto_chk_grid"), key="tab4_chk_grid")
            grid_type = _touch_selector(
                t("carto_grid_type_label"),
                options=CARTO_GRID_TYPE_KEYS,
                default="lines",
                format_func=lambda k, _lang=lang: t(CARTO_GRID_TYPE_I18N[k], lang=_lang),
                key="tab4_grid_type",
                use_pills=True,
            )

            def _fmt_grid_opt(val: int, _lang: str = lang) -> str:
                if val == 0:
                    return t("carto_grid_auto", lang=_lang)
                return f"{val // 1000} km" if val >= 1000 else f"{val} m"

            carto_grid_val = _touch_selector(
                t("carto_grid_spacing_label"),
                options=CARTO_GRID_OPTIONS,
                default=0,
                format_func=_fmt_grid_opt,
                key="tab4_grid_spacing",
                use_pills=True,
            )
            carto_grid_color = _touch_selector(
                t("carto_grid_style_label"),
                options=CARTO_GRID_STYLE_KEYS,
                default="light",
                format_func=lambda k, _lang=lang: t(CARTO_GRID_STYLE_I18N[k], lang=_lang),
                key="tab4_grid_style",
                use_pills=True,
            )
            carto_grid_alpha = st.slider(
                t("carto_grid_alpha_label"),
                0.10,
                1.00,
                step=0.05,
                key="tab4_grid_alpha",
            )
            st.divider()
            chk_aoi = st.toggle(t("carto_chk_aoi"), key="tab4_chk_aoi")
            aoi_col = _touch_selector(
                t("carto_aoi_color_label"),
                options=CARTO_AOI_COLOR_KEYS,
                default="#0F766E",
                format_func=lambda k, _lang=lang: t(CARTO_AOI_COLOR_I18N[k], lang=_lang),
                key="tab4_aoi_color",
                use_pills=True,
            )

        # --- TAB 3: Elementi & Premik (Corners vs Manual X/Y + Cartographic Elements) ---
        with k_tab_elem:
            pos_mode = _touch_selector(
                "Postavitev elementov:" if lang == "sl" else "Element placement:",
                options=["preset", "manual"],
                default="manual" if st.session_state.get("tab4_use_free_pos", False) else "preset",
                format_func=lambda m: (
                    ("📐 Vogali (hitro)" if lang == "sl" else "📐 Corners (fast)")
                    if m == "preset"
                    else ("✋ Ročna postavitev (X / Y)" if lang == "sl" else "✋ Manual Placement (X / Y)")
                ),
                key="karto_pos_mode",
                use_pills=True,
            )
            use_free_pos = pos_mode == "manual"
            st.session_state["tab4_use_free_pos"] = use_free_pos

            if use_free_pos:
                _el_labels = {
                    "north_arrow": "Severnica" if lang == "sl" else "North Arrow",
                    "scale_bar": "Grafično merilo" if lang == "sl" else "Scale Bar",
                    "title": "Naslov" if lang == "sl" else "Title",
                    "legend": "Legenda" if lang == "sl" else "Legend",
                    "inset_map": "Pregledna karta" if lang == "sl" else "Overview Map",
                    "custom_logo": "Lastni logotip" if lang == "sl" else "Custom Logo",
                }
                _el_colors = {
                    "title": "#0F766E",
                    "north_arrow": "#0284C7",
                    "scale_bar": "#D97706",
                    "legend": "#475569",
                    "inset_map": "#DC2626",
                    "custom_logo": "#059669",
                }
                _manual_el_opts = ["north_arrow", "scale_bar", "title", "legend", "inset_map", "custom_logo"]

                def _nudge_karto_el(el_k: str, dx: int, dy: int) -> None:
                    _mp = dict(st.session_state.get("karto_manual_pos") or _KARTO_MANUAL_POS_DEFAULTS)
                    _cx, _cy = _mp.get(el_k, _KARTO_MANUAL_POS_DEFAULTS.get(el_k, (50, 50)))
                    _nx = max(2, min(98, int(_cx) + int(dx)))
                    _ny = max(2, min(98, int(_cy) + int(dy)))
                    _mp[el_k] = (_nx, _ny)
                    st.session_state["karto_manual_pos"] = _mp
                    st.session_state[f"karto_pos_x_{el_k}"] = _nx
                    st.session_state[f"karto_pos_y_{el_k}"] = _ny
                    if el_k == "custom_logo":
                        st.session_state["karto_sym_x"] = max(4, min(96, _nx))
                        st.session_state["karto_sym_y"] = max(4, min(96, _ny))

                def _reset_all_karto_manual_pos() -> None:
                    _fresh_mp = {k: (int(v[0]), int(v[1])) for k, v in _KARTO_MANUAL_POS_DEFAULTS.items()}
                    st.session_state["karto_manual_pos"] = _fresh_mp
                    for _mk, (_mx, _my) in _fresh_mp.items():
                        st.session_state[f"karto_pos_x_{_mk}"] = _mx
                        st.session_state[f"karto_pos_y_{_mk}"] = _my
                    st.session_state["karto_sym_x"] = max(4, min(96, _fresh_mp["custom_logo"][0]))
                    st.session_state["karto_sym_y"] = max(4, min(96, _fresh_mp["custom_logo"][1]))

                _raw_sel_el = str(st.session_state.get("karto_free_el_select") or "north_arrow")
                if _raw_sel_el in _CARTO_TO_KARTO_MANUAL_KEY:
                    st.session_state["karto_free_el_select"] = _CARTO_TO_KARTO_MANUAL_KEY[_raw_sel_el]
                elif _raw_sel_el not in _manual_el_opts:
                    st.session_state["karto_free_el_select"] = "north_arrow"

                selected_elem = st.selectbox(
                    "Izberi element za premik" if lang == "sl" else "Select element to move",
                    options=_manual_el_opts,
                    format_func=lambda k: _el_labels.get(k, k),
                    key="karto_free_el_select",
                )

                _cur_mp = dict(st.session_state.get("karto_manual_pos") or _KARTO_MANUAL_POS_DEFAULTS)
                _cur_ex, _cur_ey = _cur_mp.get(selected_elem, _KARTO_MANUAL_POS_DEFAULTS[selected_elem])
                _kx = f"karto_pos_x_{selected_elem}"
                _ky = f"karto_pos_y_{selected_elem}"
                st.session_state.setdefault(_kx, int(_cur_ex))
                st.session_state.setdefault(_ky, int(_cur_ey))

                fc1, fc2 = st.columns(2)
                with fc1:
                    el_x = int(
                        st.slider(
                            "Vodoravni položaj X [%]" if lang == "sl" else "Horizontal position X [%]",
                            min_value=0,
                            max_value=100,
                            step=1,
                            key=_kx,
                        )
                    )
                with fc2:
                    el_y = int(
                        st.slider(
                            "Navpični položaj Y [%]" if lang == "sl" else "Vertical position Y [%]",
                            min_value=0,
                            max_value=100,
                            step=1,
                            key=_ky,
                        )
                    )
                _cur_mp[selected_elem] = (el_x, el_y)
                st.session_state["karto_manual_pos"] = _cur_mp
                if selected_elem == "custom_logo":
                    st.session_state["karto_sym_x"] = max(4, min(96, el_x))
                    st.session_state["karto_sym_y"] = max(4, min(96, el_y))

                nb1, nb2, nb3, nb4, nb5 = st.columns([1.0, 1.0, 1.0, 1.0, 1.35], gap="small")
                with nb1:
                    st.button(
                        "◀ -5%",
                        width="stretch",
                        key=f"karto_nudge_l_{selected_elem}",
                        on_click=_nudge_karto_el,
                        args=(selected_elem, -5, 0),
                    )
                with nb2:
                    st.button(
                        "▶ +5%",
                        width="stretch",
                        key=f"karto_nudge_r_{selected_elem}",
                        on_click=_nudge_karto_el,
                        args=(selected_elem, 5, 0),
                    )
                with nb3:
                    st.button(
                        "▲ +5%",
                        width="stretch",
                        key=f"karto_nudge_u_{selected_elem}",
                        on_click=_nudge_karto_el,
                        args=(selected_elem, 0, 5),
                    )
                with nb4:
                    st.button(
                        "▼ -5%",
                        width="stretch",
                        key=f"karto_nudge_d_{selected_elem}",
                        on_click=_nudge_karto_el,
                        args=(selected_elem, 0, -5),
                    )
                with nb5:
                    st.button(
                        "↺ Ponastavi" if lang == "sl" else "↺ Reset",
                        width="stretch",
                        key="karto_reset_free_pos_btn",
                        on_click=_reset_all_karto_manual_pos,
                    )

                _sheet_aspect = {
                    "A4_LANDSCAPE": 297.0 / 210.0,
                    "A4_PORTRAIT": 210.0 / 297.0,
                    "A3_LANDSCAPE": 420.0 / 297.0,
                    "SQUARE_1_1": 1.0,
                }.get(str(carto_fmt), 1.414)

                _mini_chips: list[str] = []
                for eid in _manual_el_opts:
                    _px_i, _py_i = _cur_mp.get(eid, _KARTO_MANUAL_POS_DEFAULTS[eid])
                    _ex = float(_px_i)
                    _ey_top = 100.0 - float(_py_i)
                    _is_sel = eid == selected_elem
                    _bdr = "2px solid #2563EB" if _is_sel else f"1.2px solid {_el_colors[eid]}"
                    _bg_c = "#EFF6FF" if _is_sel else "rgba(255,255,255,0.92)"
                    _z_i = 12 if _is_sel else 6
                    _coord_s = f" ({int(round(_ex))}%, {int(round(_py_i))}%)" if _is_sel else ""
                    _mini_chips.append(
                        f'<div data-karto-el="{html.escape(eid)}" data-karto-x="{int(round(_ex))}" data-karto-y="{int(round(_py_i))}" '
                        f'style="position:absolute;left:{_ex:.1f}%;top:{_ey_top:.1f}%;'
                        f'transform:translate(-50%,-50%);padding:2px 6px;border-radius:5px;'
                        f'font-size:10px;font-weight:700;white-space:nowrap;z-index:{_z_i};'
                        f'background:{_bg_c};color:#0F172A;border:{_bdr};'
                        f'box-shadow:0 1px 4px rgba(15,23,42,0.14);">'
                        f'{html.escape(_el_labels[eid])}{html.escape(_coord_s)}</div>'
                    )
                _mini_sheet_html = (
                    f'<div data-karto-schematic="1" class="karto-layout-schematic" '
                    f'style="position:relative;width:100%;aspect-ratio:{_sheet_aspect:.3f};'
                    f'min-height:135px;max-height:210px;background:#FFFFFF;border:1.5px solid #334155;'
                    f'border-radius:6px;margin:4px 0 8px 0;overflow:hidden;'
                    f'background-image:linear-gradient(to right,rgba(148,163,184,0.16) 1px,transparent 1px),'
                    f'linear-gradient(to bottom,rgba(148,163,184,0.16) 1px,transparent 1px);'
                    f'background-size:10% 10%;">'
                    f'<div style="position:absolute;left:8%;top:10%;width:84%;height:78%;'
                    f'border:1px dashed #94A3B8;background:rgba(241,245,249,0.45);"></div>'
                    + "".join(_mini_chips)
                    + "</div>"
                )
                st.markdown(_mini_sheet_html, unsafe_allow_html=True)
                st.divider()

            manual_pos_now: dict[str, tuple[int, int]] = dict(
                st.session_state.get("karto_manual_pos") or _KARTO_MANUAL_POS_DEFAULTS
            )
            fp_state: dict[str, dict[str, float]] = {
                _KARTO_MANUAL_TO_CARTO_KEY[m_k]: {
                    "x": round(float(manual_pos_now.get(m_k, def_xy)[0]) / 100.0, 3),
                    "y": round(float(manual_pos_now.get(m_k, def_xy)[1]) / 100.0, 3),
                }
                for m_k, def_xy in _KARTO_MANUAL_POS_DEFAULTS.items()
            }
            st.session_state["tab4_free_positions"] = fp_state

            # North Arrow (6 styles)
            chk_north = st.toggle(t("carto_chk_north"), key="karto_chk_north")
            if not use_free_pos:
                north_pos = _touch_selector(
                    t("carto_north_pos_label"),
                    options=CARTO_CORNER_KEYS,
                    default="top_right",
                    format_func=lambda k, _lang=lang: t(CARTO_CORNER_I18N[k], lang=_lang),
                    key="karto_north_pos",
                    use_pills=True,
                )
            else:
                north_pos = str(st.session_state.get("karto_north_pos", "top_right"))
            north_style = _touch_selector(
                t("carto_north_style_label"),
                options=CARTO_NORTH_STYLE_KEYS,
                default="classic_compass",
                format_func=lambda k, _lang=lang: t(CARTO_NORTH_STYLE_I18N[k], lang=_lang),
                key="karto_north_style",
                use_pills=True,
            )
            north_size = _touch_selector(
                t("carto_north_size_label"),
                options=CARTO_NORTH_SIZE_KEYS,
                default="medium",
                format_func=lambda k, _lang=lang: t(CARTO_NORTH_SIZE_I18N[k], lang=_lang),
                key="karto_north_size",
                use_pills=True,
            )
            st.divider()

            # Scale Bar (4 styles)
            chk_scale = st.toggle(t("carto_chk_scalebar"), key="karto_chk_scalebar")
            if not use_free_pos:
                scale_pos = _touch_selector(
                    t("carto_scale_pos_label"),
                    options=CARTO_CORNER_KEYS,
                    default="bottom_left",
                    format_func=lambda k, _lang=lang: t(CARTO_CORNER_I18N[k], lang=_lang),
                    key="karto_scale_pos",
                    use_pills=True,
                )
            else:
                scale_pos = str(st.session_state.get("karto_scale_pos", "bottom_left"))
            scale_style = _touch_selector(
                t("carto_scale_style_label"),
                options=CARTO_SCALE_STYLE_KEYS,
                default="alternating_bar",
                format_func=lambda k, _lang=lang: t(CARTO_SCALE_STYLE_I18N[k], lang=_lang),
                key="karto_scale_style",
                use_pills=True,
            )
            chk_num_scale = st.toggle(t("carto_chk_num_scale"), key="karto_chk_num_scale")
            st.divider()

            # Legend & Inset
            chk_legend = st.toggle(t("carto_chk_legend"), key="karto_chk_legend")
            if not use_free_pos:
                legend_pos = _touch_selector(
                    t("carto_leg_pos_label"),
                    options=CARTO_LEGEND_POS_KEYS,
                    default="right_panel",
                    format_func=lambda k, _lang=lang: t(CARTO_LEGEND_POS_I18N[k], lang=_lang),
                    key="karto_legend_pos",
                    use_pills=True,
                )
            else:
                legend_pos = str(st.session_state.get("karto_legend_pos", "right_panel"))
            carto_leg_title = st.text_input(t("carto_leg_title_label"), key="karto_leg_title_input")
            chk_leg_meta = st.toggle(t("carto_chk_leg_meta"), key="karto_chk_leg_meta")
            st.divider()

            chk_inset = st.toggle(t("carto_chk_inset"), key="karto_chk_inset")
            if not use_free_pos:
                inset_pos = _touch_selector(
                    t("carto_inset_pos_label"),
                    options=CARTO_INSET_POS_KEYS,
                    default="right_panel_bottom",
                    format_func=lambda k, _lang=lang: t(CARTO_INSET_POS_I18N[k], lang=_lang),
                    key="karto_inset_pos",
                    use_pills=True,
                )
            else:
                inset_pos = str(st.session_state.get("karto_inset_pos", "right_panel_bottom"))
            st.divider()

            # --- Custom Uploaded Symbol / Logo / North Arrow ---
            st.markdown(f"**{'🖼️ Lastni znak / logotip / severnica' if lang == 'sl' else '🖼️ Custom Emblem / Logo / North Arrow'}**")
            up_sym = st.file_uploader(
                "Naložite znak / logotip (JPG / PNG / WEBP / HEIC / HEIF)"
                if lang == "sl"
                else "Upload symbol or logo (JPG / PNG / WEBP / HEIC / HEIF)",
                type=["jpg", "jpeg", "png", "webp", "heic", "heif"],
                key="tab4_custom_sym_uploader",
            )
            if up_sym is not None:
                _up_raw = up_sym.getvalue()
                if _up_raw:
                    _up_sig = f"{up_sym.name}:{len(_up_raw)}:{hashlib.sha1(_up_raw).hexdigest()[:12]}"
                    if _up_sig != st.session_state.get("tab4_custom_symbol_sig"):
                        try:
                            _conv_sym = convert_heif_to_jpeg_bytes(
                                _up_raw,
                                filename=str(up_sym.name or ""),
                            )
                        except Exception:
                            _conv_sym = _up_raw
                        st.session_state["tab4_custom_symbol_bytes"] = _conv_sym or _up_raw
                        st.session_state["tab4_custom_symbol_name"] = str(up_sym.name or "symbol.png")
                        st.session_state["tab4_custom_symbol_sig"] = _up_sig
                        if st.session_state.get("karto_sym_mode", "none") == "none":
                            st.session_state["karto_sym_mode"] = "logo"

            has_sym_bytes = bool(st.session_state.get("tab4_custom_symbol_bytes"))
            if has_sym_bytes:
                def _on_karto_sym_xy_change() -> None:
                    _sx = max(4, min(96, int(st.session_state.get("karto_sym_x", 90))))
                    _sy = max(4, min(96, int(st.session_state.get("karto_sym_y", 88))))
                    _mp = dict(st.session_state.get("karto_manual_pos") or _KARTO_MANUAL_POS_DEFAULTS)
                    _mp["custom_logo"] = (_sx, _sy)
                    st.session_state["karto_manual_pos"] = _mp
                    st.session_state["karto_pos_x_custom_logo"] = _sx
                    st.session_state["karto_pos_y_custom_logo"] = _sy

                sym_mode = _touch_selector(
                    "Uporabi kot:" if lang == "sl" else "Use symbol as:",
                    options=["none", "logo", "replace_north"],
                    default="none",
                    format_func=lambda m: {
                        "none": "Brez" if lang == "sl" else "None",
                        "logo": "Logotip / kartografski znak" if lang == "sl" else "Logo / Emblem",
                        "replace_north": "Zamenjaj severnico" if lang == "sl" else "Replace North Arrow",
                    }.get(m, m),
                    key="karto_sym_mode",
                    use_pills=True,
                )
                sym_rm_bg = st.toggle(
                    "Samodejno odstrani belo ozadje (prosojnost)" if lang == "sl" else "Auto-remove white background (transparent)",
                    key="karto_sym_rm_bg",
                )
                sym_size_pct = int(
                    st.slider(
                        "Velikost znaka [%]" if lang == "sl" else "Symbol size [%]",
                        min_value=5,
                        max_value=25,
                        step=1,
                        key="karto_sym_size",
                    )
                )
                sc_x, sc_y = st.columns(2)
                with sc_x:
                    sym_x_pct = int(
                        st.slider(
                            "X znak [%]" if lang == "sl" else "Logo X [%]",
                            4,
                            96,
                            step=1,
                            key="karto_sym_x",
                            on_change=_on_karto_sym_xy_change,
                        )
                    )
                with sc_y:
                    sym_y_pct = int(
                        st.slider(
                            "Y znak [%]" if lang == "sl" else "Logo Y [%]",
                            4,
                            96,
                            step=1,
                            key="karto_sym_y",
                            on_change=_on_karto_sym_xy_change,
                        )
                    )

                _prev_c1, _prev_c2 = st.columns([0.45, 0.55], vertical_alignment="center")
                with _prev_c1:
                    _sym_rgba_prev = process_custom_symbol_image(
                        st.session_state["tab4_custom_symbol_bytes"],
                        remove_white_bg=bool(sym_rm_bg),
                        max_dim=180,
                    )
                    if _sym_rgba_prev is not None:
                        st.image(_sym_rgba_prev, width=84)
                with _prev_c2:
                    if st.button("🗑️ Odstrani znak" if lang == "sl" else "🗑️ Clear symbol", width="stretch", key="karto_sym_clear_btn"):
                        st.session_state["tab4_custom_symbol_bytes"] = None
                        st.session_state["tab4_custom_symbol_name"] = ""
                        st.session_state["tab4_custom_symbol_sig"] = ""
                        _pcw = dict(st.session_state.get("_pending_carto_widget_state") or {})
                        _pcw["karto_sym_mode"] = "none"
                        st.session_state["_pending_carto_widget_state"] = _pcw
                        st.rerun(scope="fragment")
            else:
                sym_mode = str(st.session_state.get("karto_sym_mode", "none"))
                sym_rm_bg = bool(st.session_state.get("karto_sym_rm_bg", True))
                sym_size_pct = int(st.session_state.get("karto_sym_size", 12))
                sym_x_pct = int(st.session_state.get("karto_sym_x", 90))
                sym_y_pct = int(st.session_state.get("karto_sym_y", 88))

        # Build unified MapLayoutConfig from current composer controls (strictly JSON-serializable!)
        active_layout_cfg = merge_layout_config(
            {
                "paper_format": str(carto_fmt),
                "theme": str(carto_theme),
                "frame_style": str(frame_style),
                "font_family": str(font_family),
                "show_title": bool(chk_title),
                "title": str(carto_title or ""),
                "subtitle": str(carto_subtitle or ""),
                "author": str(carto_author or ""),
                "title_position": str(title_pos),
                "show_footer": bool(chk_footer),
                "custom_note_text": str(carto_note or ""),
                "custom_note_position": str(note_pos),
                "show_grid": bool(chk_grid),
                "grid_spacing": "auto" if int(carto_grid_val) == 0 else int(carto_grid_val),
                "grid_style": str(grid_type),
                "grid_color": str(carto_grid_color),
                "grid_alpha": float(carto_grid_alpha),
                "show_aoi_outline": bool(chk_aoi),
                "aoi_outline_color": str(aoi_col),
                "show_north_arrow": bool(chk_north),
                "north_position": str(north_pos),
                "north_style": str(north_style),
                "north_size": str(north_size),
                "show_scale_bar": bool(chk_scale),
                "scale_position": str(scale_pos),
                "scale_style": str(scale_style),
                "show_numeric_scale": bool(chk_num_scale),
                "show_legend": bool(chk_legend),
                "legend_position": str(legend_pos),
                "legend_title": str(carto_leg_title or src.get("legend_title") or ""),
                "show_metadata_in_legend": bool(chk_leg_meta),
                "show_inset_map": bool(chk_inset),
                "inset_position": str(inset_pos),
                "use_free_positions": bool(use_free_pos),
                "free_positions": fp_state if use_free_pos else {},
                "custom_symbol_mode": str(sym_mode),
                "custom_symbol_remove_bg": bool(sym_rm_bg),
                "custom_symbol_size_pct": int(sym_size_pct),
                "custom_symbol_x": round(float(sym_x_pct) / 100.0, 3),
                "custom_symbol_y": round(float(sym_y_pct) / 100.0, 3),
                "markers": list((st.session_state.get("tab4_layout_config") or {}).get("markers") or []),
            }
        )
        st.session_state["tab4_layout_config"] = active_layout_cfg

        # --- TAB 4: AI slog (AI Cartographic Stylist - Gemini) ---
        with k_tab_ai:
            st.caption(
                "Opišite želeni slog ali priložite vzorčno karto/logotip — Gemini prilagodi okvir, pisavo, severnico, merilo in postavitev."
                if lang == "sl"
                else "Describe a cartographic style or attach a reference map/symbol — Gemini adapts frame, fonts, north arrow, scale bar, and layout."
            )
            ai_ref_img = st.file_uploader(
                "Vzorčna karta / simbol (neobvezno)" if lang == "sl" else "Reference map / emblem (optional)",
                type=["png", "jpg", "jpeg"],
                key="tab4_ai_style_ref_img",
            )
            ai_style_prompt = st.text_input(
                "Navodila za slog karte" if lang == "sl" else "Cartographic style prompt",
                placeholder="npr. Slog državne topografske karte DTK z dvojnim okvirjem in legendo spodaj"
                if lang == "sl"
                else "e.g. Classic topographic DTK style with double frame and bottom legend",
                key="tab4_ai_style_prompt",
            )
            def _set_carto_ai_style_prompt(prompt_txt: str) -> None:
                st.session_state["tab4_ai_style_prompt"] = prompt_txt

            qp1, qp2, qp3 = st.columns(3)
            with qp1:
                st.button(
                    "DTK topografska" if lang == "sl" else "DTK Topographic",
                    width="stretch",
                    key="tab4_ai_qp_dtk",
                    on_click=_set_carto_ai_style_prompt,
                    args=("Slog državne topografske karte DTK z dvojnim okvirjem in legendo spodaj",),
                )
            with qp2:
                st.button(
                    "Magistrska" if lang == "sl" else "Thesis Clean",
                    width="stretch",
                    key="tab4_ai_qp_thesis",
                    on_click=_set_carto_ai_style_prompt,
                    args=("Čist akademski slog za magistrsko nalogo s pregledno karto",),
                )
            with qp3:
                st.button(
                    "Krizna temna" if lang == "sl" else "Dark Crisis",
                    width="stretch",
                    key="tab4_ai_qp_dark",
                    on_click=_set_carto_ai_style_prompt,
                    args=("Temna tehnična krizna karta z dvojnim okvirjem in kompasno rožo",),
                )

            if st.button(
                "✨ Prilagodi slog karte z AI" if lang == "sl" else "✨ Adapt Map Style with AI",
                type="secondary",
                width="stretch",
                key="tab4_ai_apply_style_btn",
            ):
                with st.spinner("Gemini prilagaja kartografski slog..." if lang == "sl" else "Adapting cartographic style with Gemini..."):
                    _free_k_ai, _ = get_active_gemini_api_key(st.session_state.get("tab6_gemini_key"))
                    _keys_all = get_gemini_api_keys(free_key=_free_k_ai)
                    _ai_style_res = suggest_cartographic_style_with_gemini(
                        str(st.session_state.get("tab4_ai_style_prompt") or ai_style_prompt or ""),
                        reference_image_bytes=(ai_ref_img.getvalue() if ai_ref_img is not None else None),
                        current_config=active_layout_cfg,
                        free_api_key=_keys_all.get("free_key"),
                        paid_api_key=_keys_all.get("paid_key"),
                        model=str(st.session_state.get("gemini_model") or DEFAULT_GEMINI_MODEL),
                        lang=lang,
                    )
                    if _ai_style_res.get("overrides"):
                        st.session_state["tab4_pending_layout_overrides"] = _ai_style_res["overrides"]
                        st.session_state["tab4_ai_style_msg"] = (
                            f"✨ **{_ai_style_res.get('used_model', 'Gemini')}:** {_ai_style_res.get('rationale', '')}"
                        )
                        st.session_state["_carto_gen_requested"] = True
                        st.rerun(scope="fragment")

            if st.session_state.get("tab4_ai_style_msg"):
                st.info(str(st.session_state["tab4_ai_style_msg"]))

        auto_live = st.toggle(t("carto_auto_live_toggle"), value=True, key="tab4_auto_live_preview")

        def _mark_carto_gen_requested() -> None:
            st.session_state["_carto_gen_requested"] = True

        _btn_lbl_carto = (
            "Pripravi karto za tisk (300 DPI PNG / PDF)"
            if lang == "sl"
            else "Prepare Print Map (300 DPI PNG / PDF)"
        )
        btn_gen_map = st.button(
            _btn_lbl_carto,
            type="primary",
            width="stretch",
            key="tab4_btn_generate",
            on_click=_mark_carto_gen_requested,
        )

        _sym_bytes_now = st.session_state.get("tab4_custom_symbol_bytes")
        _sym_digest = hashlib.md5(bytes(_sym_bytes_now)).hexdigest()[:10] if _sym_bytes_now else "none"
        cur_render_sig = (
            str(src["id"]),
            str(src["label"]),
            tuple(round(float(v), 4) for v in eff_bbox[:4]),
            str(src["crs"]),
            "manual" if use_free_pos else "preset",
            tuple(sorted((k, (int(v[0]), int(v[1]))) for k, v in manual_pos_now.items())) if use_free_pos else (),
            json.dumps(active_layout_cfg, sort_keys=True, default=str),
            _sym_digest,
            lang,
        )
        cur_res_obj = st.session_state.get("tab4_carto_result")
        already_rendered = isinstance(cur_res_obj, dict) and bool(cur_res_obj.get("png_preview_bytes"))
        explicit_gen = bool(btn_gen_map) or bool(st.session_state.pop("_carto_gen_requested", False))
        sig_changed = st.session_state.get("tab4_last_render_sig") != cur_render_sig
        need_hires_now = explicit_gen and (
            not already_rendered
            or sig_changed
            or not bool((cur_res_obj or {}).get("is_hires_ready"))
        )
        should_render = need_hires_now or (auto_live and (not already_rendered or sig_changed))

        if should_render:
            with st.spinner(t("carto_spinner")):
                try:
                    src_mat = _materialize_carto_source(
                        src,
                        eff_bbox=eff_bbox,
                        active_polygon=active_polygon,
                        lang=lang,
                        area_km2=area_km2,
                    )

                    res_map = render_geodetic_map(
                        src_mat,
                        layout_config=active_layout_cfg,
                        custom_symbol_bytes=_sym_bytes_now,
                        aoi_polygon_geojson=(
                            src_mat["aoi_polygon_4326"] if "aoi_polygon_4326" in src_mat else active_polygon
                        ),
                        aoi_bbox_4326=src_mat.get("aoi_bbox_4326") or eff_bbox,
                        aoi_legend_label=t("slippy_aoi_outline"),
                        lang=lang,
                        preview_only=(not need_hires_now),
                        manual_positions=(manual_pos_now if use_free_pos else None),
                    )

                    tif_out = src_mat.get("tif_bytes")
                    if tif_out is None and src_mat.get("raster") is not None:
                        try:
                            tif_src = (
                                src_mat["raster"][src_mat["bands"]]
                                if (isinstance(src_mat["raster"], xr.Dataset) and src_mat.get("bands"))
                                else src_mat["raster"]
                            )
                            tif_out = export_to_geotiff_bytes(tif_src, target_epsg=src_mat["crs"])
                        except Exception:
                            tif_out = None

                    epsg_tag = str(src_mat["crs"]).replace(":", "")
                    stem = f"{src_mat['file_stem']}_{epsg_tag}_{str(carto_fmt).lower()}"
                    st.session_state["tab4_carto_result"] = res_map
                    st.session_state["karto_png_bytes"] = res_map.get("png_hires_bytes") or res_map.get("png_preview_bytes")
                    st.session_state["karto_pdf_bytes"] = res_map.get("pdf_bytes")
                    st.session_state["tab4_carto_warning"] = src_mat.get("_fallback_warning")
                    st.session_state["tab4_last_mat_src"] = src_mat
                    st.session_state["tab4_carto_meta"] = {
                        "crs": str(src_mat["crs"]),
                        "stem": stem,
                        "tif_bytes": tif_out,
                        "tif_filename": src_mat.get("tif_filename") or f"{stem}.tif",
                    }
                    st.session_state["tab4_last_render_sig"] = cur_render_sig
                    gc.collect()
                except Exception as exc:
                    st.error(t("carto_error", err=exc))

    with col_prev:
        st.markdown('<span class="karto-sticky-preview-marker" style="display:none;"></span>', unsafe_allow_html=True)
        st.markdown(f"#### {t('carto_preview_header')}")
        carto_res: dict[str, Any] | None = st.session_state.get("tab4_carto_result")
        carto_meta: dict[str, Any] | None = st.session_state.get("tab4_carto_meta")
        carto_warn = st.session_state.get("tab4_carto_warning")
        mat_src_cached: dict[str, Any] | None = st.session_state.get("tab4_last_mat_src")

        def _render_aoi_leaflet_preview() -> None:
            w_c, s_c, e_c, n_c = [float(v) for v in eff_bbox[:4]]
            c_lat_prev = 0.5 * (s_c + n_c)
            c_lon_prev = 0.5 * (w_c + e_c)
            _prev_rad_m = _bbox_4326_to_equiv_radius_m(
                eff_bbox,
                float(st.session_state.get("map_radius_m", 2000)),
            )
            _prev_zoom = _radius_to_zoom(_prev_rad_m)
            m_prev = folium.Map(
                location=[c_lat_prev, c_lon_prev],
                zoom_start=_prev_zoom,
                tiles=None,
                control_scale=True,
                prefer_canvas=True,
            )
            _add_standard_basemaps(m_prev, active_key="satellite", lang=lang)
            Fullscreen(position="topleft").add_to(m_prev)
            if active_polygon is not None:
                folium.GeoJson(
                    data={"type": "Feature", "geometry": active_polygon, "properties": {}},
                    name="Meja AOI" if lang == "sl" else "AOI Boundary",
                    style_function=lambda _f: {
                        "color": str(aoi_col),
                        "weight": 2.4,
                        "dashArray": "6 4",
                        "fillOpacity": 0.08,
                        "interactive": False,
                    },
                ).add_to(m_prev)
            else:
                folium.Rectangle(
                    bounds=[[s_c, w_c], [n_c, e_c]],
                    color=str(aoi_col),
                    weight=2.4,
                    dash_array="6 4",
                    fill=True,
                    fill_opacity=0.08,
                    interactive=False,
                ).add_to(m_prev)
            folium.LayerControl(position="topright", collapsed=True).add_to(m_prev)
            st_folium(
                m_prev,
                center=[c_lat_prev, c_lon_prev],
                zoom=_prev_zoom,
                height=470,
                use_container_width=True,
                returned_objects=[],
                key=f"tab4_initial_aoi_preview_{round(w_c,3)}_{round(s_c,3)}_{round(e_c,3)}_{round(n_c,3)}_{_prev_zoom}",
            )

        prev_tab_print, prev_tab_aoi = st.tabs(
            [
                "🖨️ Predogled tiskane karte" if lang == "sl" else "🖨️ Print Map Preview",
                "🗺️ Pregled območja (AOI)" if lang == "sl" else "🗺️ Area Overview (AOI)",
            ]
        )
        with prev_tab_print:
            if carto_warn:
                st.warning(str(carto_warn))
            if isinstance(carto_res, dict) and carto_res.get("png_preview_bytes") and isinstance(carto_meta, dict):
                st.image(carto_res["png_preview_bytes"], width="stretch")
                st.caption(
                    t(
                        "carto_preview_caption",
                        scale=format_metric_number(carto_res["scale_denom"]),
                        grid=format_metric_number(carto_res["grid_spacing_m"]),
                        crs=carto_meta["crs"],
                    )
                )

                _dl_src_snap = mat_src_cached if isinstance(mat_src_cached, dict) else src
                _dl_cfg_snap = dict(active_layout_cfg)
                _dl_sym_snap = _sym_bytes_now
                _dl_poly_snap = (
                    _dl_src_snap["aoi_polygon_4326"] if "aoi_polygon_4326" in _dl_src_snap else active_polygon
                )
                _dl_bbox_snap = _dl_src_snap.get("aoi_bbox_4326") or eff_bbox
                _dl_aoi_lbl_snap = t("slippy_aoi_outline")

                def _build_hires_export(kind: str) -> bytes:
                    if carto_res.get("is_hires_ready") and isinstance(carto_res.get(kind), (bytes, bytearray)):
                        return bytes(carto_res[kind])
                    hi_res = render_geodetic_map(
                        _dl_src_snap,
                        layout_config=_dl_cfg_snap,
                        custom_symbol_bytes=_dl_sym_snap,
                        aoi_polygon_geojson=_dl_poly_snap,
                        aoi_bbox_4326=_dl_bbox_snap,
                        aoi_legend_label=_dl_aoi_lbl_snap,
                        lang=lang,
                        preview_only=False,
                    )
                    carto_res["png_hires_bytes"] = hi_res["png_hires_bytes"]
                    carto_res["pdf_bytes"] = hi_res["pdf_bytes"]
                    carto_res["is_hires_ready"] = True
                    return bytes(carto_res.get(kind) or b"")

                def _dl_hires_png() -> bytes:
                    return _build_hires_export("png_hires_bytes")

                def _dl_hires_pdf() -> bytes:
                    return _build_hires_export("pdf_bytes")

                has_tif_dl = bool(carto_meta.get("tif_bytes"))
                dl_cols = st.columns(3 if has_tif_dl else 2)
                with dl_cols[0]:
                    st.download_button(
                        label="🖼️ Prenesi PNG (300 DPI)" if lang == "sl" else "🖼️ Download PNG (300 DPI)",
                        data=(
                            carto_res["png_hires_bytes"]
                            if (carto_res.get("is_hires_ready") and isinstance(carto_res.get("png_hires_bytes"), (bytes, bytearray)))
                            else _dl_hires_png
                        ),
                        file_name=f"{carto_meta['stem']}_300dpi.png",
                        mime="image/png",
                        width="stretch",
                        on_click="ignore",
                        key="tab4_dl_png",
                    )
                with dl_cols[1]:
                    st.download_button(
                        label="📄 Prenesi PDF (vektorski tisk)" if lang == "sl" else "📄 Download PDF (Vector Print)",
                        data=(
                            carto_res["pdf_bytes"]
                            if (carto_res.get("is_hires_ready") and isinstance(carto_res.get("pdf_bytes"), (bytes, bytearray)))
                            else _dl_hires_pdf
                        ),
                        file_name=f"{carto_meta['stem']}_300dpi.pdf",
                        mime="application/pdf",
                        width="stretch",
                        on_click="ignore",
                        key="tab4_dl_pdf",
                    )
                if has_tif_dl:
                    with dl_cols[2]:
                        st.download_button(
                            label=t("carto_btn_dl_tif"),
                            data=carto_meta["tif_bytes"],
                            file_name=carto_meta["tif_filename"],
                            mime="image/tiff",
                            width="stretch",
                            on_click="ignore",
                            key="tab4_dl_tif",
                        )
            else:
                st.info(
                    f"📍 **{eff_loc_lbl}** · {format_crs_label(carto_target_crs, short=True)} · "
                    f"{area_km2:,.1f} km² — "
                    + (
                        "kliknite »Pripravi karto za tisk (300 DPI PNG / PDF)« za izris tiskane karte."
                        if lang == "sl"
                        else "click 'Prepare Print Map (300 DPI PNG / PDF)' to render the print sheet."
                    )
                )
        with prev_tab_aoi:
            _render_aoi_leaflet_preview()


def _render_gnss_strategy_card(gnss_res: dict[str, Any], *, lang: str = "sl") -> None:
    """Render a compact geodetic RTK/SIGNAL vs. Static strategy, Multipath Risk & Site Score (0–100) card."""
    g_sum = gnss_res.get("summary") or {}
    strat = gnss_res.get("strategy") or g_sum.get("strategy")
    if not isinstance(strat, dict):
        kp_i = gnss_res.get("kp_info") or fetch_noaa_kp_index()
        svf_v = float(g_sum.get("svf_pct", 100.0 - float(g_sum.get("obstacle_blocked_pct", 0.0))))
        mp_v = "Visoko" if svf_v < 50.0 else ("Zmerno" if svf_v < 75.0 else "Nizko")
        mean_p = g_sum.get("mean_pdop_real", 2.0)
        strat = recommend_gnss_survey_strategy(
            svf_pct=svf_v,
            mean_pdop=float(mean_p) if (mean_p is not None and np.isfinite(float(mean_p))) else 4.0,
            kp_index=float(kp_i.get("kp", 2.0)),
            multipath_risk=mp_v,
            in_slovenia=is_in_slovenia(float(gnss_res.get("lat", 46.0)), float(gnss_res.get("lon", 14.5))),
            avg_vis_sats=float(g_sum.get("avg_vis_real", 14.0)),
        )
    col_hex = str(strat.get("color_hex") or "#16A34A")
    score = int(strat.get("site_score", 80))
    method_txt = str(strat.get("recommended_method_en" if lang == "en" else "recommended_method_sl") or "")
    dur_txt = str(strat.get("recommended_duration_en" if lang == "en" else "recommended_duration_sl") or "")
    mp_txt = str(strat.get("multipath_risk_en" if lang == "en" else "multipath_risk_sl") or "")
    rating_txt = str(strat.get("rating_en" if lang == "en" else "rating_sl") or "")
    warns = list(strat.get("warnings_en" if lang == "en" else "warnings_sl") or [])
    warn_html = (
        "<div style='margin-top:6px;padding-top:6px;border-top:1px dashed #CBD5E1;font-size:12px;color:#991B1B;'>"
        + "<br>".join(f"⚠️ {html.escape(str(w))}" for w in warns)
        + "</div>"
        if warns
        else ""
    )
    bg_c = "#F0FDF4" if col_hex == "#16A34A" else ("#FFFBEB" if col_hex == "#D97706" else "#FEF2F2")
    bd_c = "#BBF7D0" if col_hex == "#16A34A" else ("#FDE68A" if col_hex == "#D97706" else "#FECACA")
    st.markdown(
        f'<div style="background:{bg_c};border:1px solid {bd_c};border-left:4px solid {col_hex};'
        f'border-radius:10px;padding:10px 14px;margin:8px 0 10px 0;color:#0F172A;font-size:12.8px;line-height:1.48;">'
        f'<div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;">'
        f'<span style="font-weight:700;font-size:13.5px;">{html.escape(t("gnss_strategy_title"))} — {html.escape(rating_txt)}</span>'
        f'<span style="background:{col_hex};color:#FFFFFF;font-weight:700;padding:2px 10px;border-radius:999px;font-size:12px;">'
        f'{"Ocena stojišča" if lang == "sl" else "Site Score"}: {score}/100</span>'
        f'</div>'
        f'<div style="margin-top:5px;">'
        f'<b>{"Priporočena metoda" if lang == "sl" else "Recommended Method"}:</b> {html.escape(method_txt)} · '
        f'<b>{"Večpotnost (Multipath)" if lang == "sl" else "Multipath Risk"}:</b> {html.escape(mp_txt)}<br>'
        f'<b>{"Priporočen postopek" if lang == "sl" else "Recommended Session"}:</b> {html.escape(dur_txt)}'
        f'</div>{warn_html}</div>',
        unsafe_allow_html=True,
    )

    # Optional Field-Photo Vision Analysis Summary Card
    p_obs = gnss_res.get("photo_obstruction")
    if isinstance(p_obs, dict) and p_obs.get("available"):
        obs_types_s = ", ".join(p_obs.get("obstruction_types") or []) or "—"
        st.markdown(
            f'<div style="background:#FAF5FF;border:1px solid #E9D5FF;border-left:4px solid #9333EA;'
            f'border-radius:10px;padding:9px 13px;margin:4px 0 10px 0;color:#3B0764;font-size:12.5px;line-height:1.45;">'
            f'<b>📷 {"Analiza terenske fotografije (Gemini Vision)" if lang == "sl" else "Field Photo Vision Analysis (Gemini Vision)"}:</b> '
            f'{"Odprto nebo" if lang == "sl" else "Sky openness"} ≈ <b>{p_obs.get("estimated_sky_openness_pct")}%</b> · '
            f'{"Lokalna maska" if lang == "sl" else "Local mask"} ≈ <b>{p_obs.get("estimated_local_mask_deg")}°</b> · '
            f'{"Zaznane ovire" if lang == "sl" else "Detected obstructions"}: {html.escape(obs_types_s)}<br>'
            f'{html.escape(str(p_obs.get("affected_sector_note") or ""))} '
            f'<i>{html.escape(str(p_obs.get("field_setup_tips") or ""))}</i>'
            f'</div>',
            unsafe_allow_html=True,
        )
    elif isinstance(p_obs, dict) and (p_obs.get("note_sl") or p_obs.get("note_en")):
        st.caption(f"📷 {p_obs.get('note_en' if lang == 'en' else 'note_sl')}")


def _build_gnss_open_sky_folium_map(
    gnss_res: dict[str, Any],
    *,
    chosen_ep_idx: int = 0,
    show_open_sky: bool = True,
    show_s2_rgb: bool = False,
    extra_layer: str = "none",
    open_sky_opacity_pct: int = 45,
    lang: str = "sl",
) -> folium.Map:
    """Build the Leaflet Open-Sky GNSS suitability + thematic layers (DEM / WorldCover / NDVI / S2 RGB) + satellite projection map."""
    from folium.plugins import Fullscreen

    sta_lat = float(gnss_res["lat"])
    sta_lon = float(gnss_res["lon"])
    os_inf = gnss_res.get("open_sky_info")
    s2_inf = gnss_res.get("s2_info") or {}

    eff_extra = str(extra_layer or ("s2_rgb" if show_s2_rgb else "none")).strip().lower()

    s2_rgb_uri = (
        (os_inf.get("s2_rgb_overlay_uri") if isinstance(os_inf, dict) else None)
        or s2_inf.get("s2_rgb_overlay_uri")
    )
    open_sky_bnds = (
        (os_inf.get("open_sky_bounds_4326") if isinstance(os_inf, dict) else None)
        or (os_inf.get("overlay_bounds_4326") if isinstance(os_inf, dict) else None)
        or s2_inf.get("open_sky_bounds_4326")
        or s2_inf.get("overlay_bounds_4326")
    )
    s2_rgb_bnds = (
        (os_inf.get("s2_rgb_bounds_4326") if isinstance(os_inf, dict) else None)
        or s2_inf.get("s2_rgb_bounds_4326")
        or open_sky_bnds
    )
    dem_uri = (
        (os_inf.get("dem_relief_overlay_uri") if isinstance(os_inf, dict) else None)
        or gnss_res.get("dem_relief_overlay_uri")
    )
    dem_bnds = (
        (os_inf.get("dem_bounds_4326") if isinstance(os_inf, dict) else None)
        or gnss_res.get("dem_bounds_4326")
        or s2_rgb_bnds
        or open_sky_bnds
    )
    wc_uri = (
        (os_inf.get("worldcover_overlay_uri") if isinstance(os_inf, dict) else None)
        or gnss_res.get("worldcover_overlay_uri")
        or s2_inf.get("worldcover_overlay_uri")
    )
    wc_bnds = (
        (os_inf.get("worldcover_bounds_4326") if isinstance(os_inf, dict) else None)
        or gnss_res.get("worldcover_bounds_4326")
        or s2_inf.get("worldcover_bounds_4326")
        or s2_rgb_bnds
        or open_sky_bnds
    )
    ndvi_uri = (
        (os_inf.get("ndvi_overlay_uri") if isinstance(os_inf, dict) else None)
        or gnss_res.get("ndvi_overlay_uri")
        or s2_inf.get("ndvi_overlay_uri")
    )
    ndvi_bnds = (
        (os_inf.get("ndvi_bounds_4326") if isinstance(os_inf, dict) else None)
        or gnss_res.get("ndvi_bounds_4326")
        or s2_inf.get("ndvi_bounds_4326")
        or s2_rgb_bnds
        or open_sky_bnds
    )

    has_s2_rgb = bool(s2_rgb_uri and s2_rgb_bnds)
    has_dem = bool(dem_uri and dem_bnds)
    has_wc = bool(wc_uri and wc_bnds)
    has_ndvi = bool(ndvi_uri and ndvi_bnds)

    sensor_lbl = str(s2_inf.get("sensor_used") or "Sentinel-2")
    scene_dt_lbl = str(s2_inf.get("scene_date") or "").strip()
    layer_op = max(0.15, min(0.85, float(open_sky_opacity_pct) / 100.0))
    thematic_op = max(0.35, min(0.92, layer_op + 0.25))

    m_sky = folium.Map(
        location=[sta_lat, sta_lon],
        zoom_start=15 if eff_extra in ("s2_rgb", "dem", "worldcover", "ndvi") else 16,
        tiles=None,
        control_scale=True,
        scrollWheelZoom=True,
    )
    Fullscreen(position="topleft").add_to(m_sky)
    _add_standard_basemaps(m_sky, active_key="satellite", lang=lang)

    # Render selectable ±1.4 km thematic context layers BELOW the ±350 m Open-Sky overlay (zindex=200..215 < 300)
    if has_s2_rgb:
        folium.raster_layers.ImageOverlay(
            image=s2_rgb_uri,
            bounds=s2_rgb_bnds,
            opacity=0.90,
            zindex=200,
            show=(eff_extra == "s2_rgb"),
            name=f"🛰️ {sensor_lbl} RGB ({scene_dt_lbl})" if scene_dt_lbl else f"🛰️ {sensor_lbl} RGB",
        ).add_to(m_sky)
    if has_dem:
        folium.raster_layers.ImageOverlay(
            image=dem_uri,
            bounds=dem_bnds,
            opacity=thematic_op,
            zindex=205,
            show=(eff_extra == "dem"),
            name="🏔️ Copernicus DEM (Relief)" if lang == "sl" else "🏔️ Copernicus DEM (Relief)",
        ).add_to(m_sky)
    if has_wc:
        folium.raster_layers.ImageOverlay(
            image=wc_uri,
            bounds=wc_bnds,
            opacity=thematic_op,
            zindex=210,
            show=(eff_extra == "worldcover"),
            name="🌲 ESA WorldCover 10 m (Pokrovnost)" if lang == "sl" else "🌲 ESA WorldCover 10 m (Land Cover)",
        ).add_to(m_sky)
    if has_ndvi:
        folium.raster_layers.ImageOverlay(
            image=ndvi_uri,
            bounds=ndvi_bnds,
            opacity=thematic_op,
            zindex=215,
            show=(eff_extra == "ndvi"),
            name="🌿 Vegetacija (Sentinel-2 NDVI)" if lang == "sl" else "🌿 Vegetation (Sentinel-2 NDVI)",
        ).add_to(m_sky)

    if isinstance(os_inf, dict) and open_sky_bnds and os_inf.get("open_sky_overlay_uri"):
        folium.raster_layers.ImageOverlay(
            image=os_inf["open_sky_overlay_uri"],
            bounds=open_sky_bnds,
            opacity=layer_op,
            zindex=300,
            show=bool(show_open_sky),
            name="🩵 Območje odprtega neba (±350 m)" if lang == "sl" else "🩵 GNSS Open-Sky Suitability (±350 m)",
        ).add_to(m_sky)
        # Subtle dashed cyan border outlining the ±350 m Open-Sky analysis zone
        folium.Rectangle(
            bounds=open_sky_bnds,
            color="#00D4FF",
            weight=1.6,
            opacity=0.85,
            fill=False,
            dash_array="6 4",
            interactive=False,
        ).add_to(m_sky)

    ch_ov_uri = gnss_res.get("change_overlay_uri") or (s2_inf.get("change_overlay_uri") if isinstance(s2_inf, dict) else None)
    ch_ov_bnds = gnss_res.get("change_overlay_bounds_4326") or (s2_inf.get("change_overlay_bounds_4326") if isinstance(s2_inf, dict) else None) or open_sky_bnds
    if ch_ov_uri and ch_ov_bnds:
        folium.raster_layers.ImageOverlay(
            image=ch_ov_uri,
            bounds=ch_ov_bnds,
            opacity=0.82,
            zindex=320,
            show=True,
            name="🟠 Zaznane spremembe (novogradnje / poseki)" if lang == "sl" else "🟠 Detected Changes (new buildings / felling)",
        ).add_to(m_sky)

    # Distance rings around station (100 m, 200 m, 280 m)
    for r_m, dash_a in ((100, "4 4"), (200, "4 4"), (280, "2 6")):
        folium.Circle(
            location=[sta_lat, sta_lon],
            radius=r_m,
            color="#FFFFFF",
            weight=1.2,
            opacity=0.7,
            fill=False,
            dash_array=dash_a,
            interactive=False,
        ).add_to(m_sky)

    # Station marker
    folium.Marker(
        location=[sta_lat, sta_lon],
        tooltip=f"📍 GNSS ({sta_lat:.5f}°, {sta_lon:.5f}°)",
        icon=folium.Icon(color="red", icon="crosshairs", prefix="fa"),
    ).add_to(m_sky)

    # Optional nearest optimal Open-Sky offset point
    near_pt = os_inf.get("nearest_open_point") if isinstance(os_inf, dict) else None
    if isinstance(near_pt, dict) and near_pt.get("lat") is not None and near_pt.get("lon") is not None:
        folium.Marker(
            location=[near_pt["lat"], near_pt["lon"]],
            tooltip=(
                f"🎯 Predlagana odprta točka · {near_pt['dist_m']:.0f} m (Az {near_pt['az_deg']:.0f}°) · SVF {near_pt['svf_pct']:.0f}%"
                if lang == "sl"
                else f"🎯 Suggested Open-Sky Point · {near_pt['dist_m']:.0f} m (Az {near_pt['az_deg']:.0f}°) · SVF {near_pt['svf_pct']:.0f}%"
            ),
            icon=folium.Icon(color="cadetblue", icon="check-circle", prefix="fa"),
        ).add_to(m_sky)
        folium.PolyLine(
            locations=[[sta_lat, sta_lon], [near_pt["lat"], near_pt["lon"]]],
            color="#00D4FF",
            weight=2.5,
            dash_array="6 4",
        ).add_to(m_sky)

    # Pure client-side 24h satellite projection animation (Play/Pause + time scrubber, ZERO Streamlit reruns)
    all_ep_sats = gnss_res.get("epoch_sat_states") or []
    tl_df_map = gnss_res.get("timeline_df")
    if isinstance(tl_df_map, pd.DataFrame) and "time_str" in tl_df_map.columns and not tl_df_map.empty:
        t_labels_map = [str(x) for x in tl_df_map["time_str"].tolist()]
    else:
        t_labels_map = [f"{(i * 15) // 60:02d}:{(i * 15) % 60:02d}" for i in range(len(all_ep_sats))]
    tz_lbl_map = str(gnss_res.get("tz_name") or "UTC")
    tz_short_map = "CET/CEST" if "Ljubljana" in tz_lbl_map else tz_lbl_map
    ep_idx_safe = max(0, min(int(chosen_ep_idx), max(0, len(all_ep_sats) - 1)))

    m_per_deg_lat = 111_320.0
    m_per_deg_lon = max(10_000.0, 111_320.0 * float(np.cos(np.radians(sta_lat))))
    const_code_map = {"GPS": "G", "GLONASS": "R", "Galileo": "E", "BeiDou": "C"}
    const_color_map = {
        "G": GNSS_CONST_COLORS.get("GPS", "#2563EB"),
        "R": GNSS_CONST_COLORS.get("GLONASS", "#DC2626"),
        "E": GNSS_CONST_COLORS.get("Galileo", "#D97706"),
        "C": GNSS_CONST_COLORS.get("BeiDou", "#059669"),
    }
    const_name_map = {"G": "GPS", "R": "GLONASS", "E": "Galileo", "C": "BeiDou"}

    anim_frames: list[dict[str, Any]] = []
    for e_i, ep_list in enumerate(all_ep_sats):
        s_rows: list[list[Any]] = []
        vis_cnt = 0
        for sat in ep_list:
            az_d = float(sat["az_deg"])
            el_d = float(sat["el_deg"])
            az_r = float(np.radians(az_d))
            proj_r_m = ((90.0 - el_d) / 90.0) * 280.0
            s_lat = round(sta_lat + (proj_r_m * float(np.cos(az_r))) / m_per_deg_lat, 6)
            s_lon = round(sta_lon + (proj_r_m * float(np.sin(az_r))) / m_per_deg_lon, 6)
            vis_ok = 1 if bool(sat["visible_real"]) else 0
            if vis_ok:
                vis_cnt += 1
            cc = const_code_map.get(str(sat.get("constellation", "GPS")), "G")
            s_rows.append([s_lat, s_lon, str(sat.get("prn", "")), cc, int(round(el_d)), int(round(az_d)), vis_ok])
        t_lbl = t_labels_map[e_i] if e_i < len(t_labels_map) else f"{(e_i * 15) // 60:02d}:{(e_i * 15) % 60:02d}"
        anim_frames.append({"t": t_lbl, "v": vis_cnt, "s": s_rows})

    folium.LayerControl(position="topright", collapsed=True).add_to(m_sky)

    if anim_frames:
        map_js_var = m_sky.get_name()
        anim_cfg_json = json.dumps(
            {
                "sta": [round(sta_lat, 6), round(sta_lon, 6)],
                "idx": ep_idx_safe,
                "tz": tz_short_map,
                "colors": const_color_map,
                "names": const_name_map,
                "playLbl": "▶ Predvajaj" if lang == "sl" else "▶ Play",
                "pauseLbl": "⏸ Pavza" if lang == "sl" else "⏸ Pause",
                "visLbl": "Vidnih" if lang == "sl" else "Visible",
                "satUnit": "sat." if lang == "sl" else "sats",
                "blockedLbl": " · Oviran" if lang == "sl" else " · Blocked",
                "frames": anim_frames,
            },
            separators=(",", ":"),
        )
        anim_html = f"""
<style>
.gnss-anim-bar {{
  background: rgba(255, 255, 255, 0.94);
  backdrop-filter: blur(8px);
  border: 1px solid #CBD5E1;
  border-radius: 10px;
  box-shadow: 0 4px 14px rgba(15, 23, 42, 0.14);
  padding: 7px 11px;
  display: flex;
  align-items: center;
  gap: 10px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  color: #0F172A;
  min-width: 310px;
  max-width: calc(100vw - 36px);
  flex-wrap: wrap;
}}
.gnss-anim-btn {{
  background: #E0F2FE;
  color: #0369A1;
  border: 1px solid #7DD3FC;
  border-radius: 7px;
  padding: 4px 11px;
  font-size: 12.5px;
  font-weight: 700;
  cursor: pointer;
  white-space: nowrap;
  transition: background 0.15s ease;
}}
.gnss-anim-btn:hover {{ background: #BAE6FD; }}
.gnss-anim-btn.playing {{
  background: #FEF3C7;
  color: #92400E;
  border-color: #FCD34D;
}}
.gnss-anim-slider {{
  flex: 1 1 130px;
  min-width: 110px;
  accent-color: #0284C7;
  cursor: pointer;
  margin: 0;
}}
.gnss-anim-badge {{
  font-size: 12px;
  font-weight: 700;
  color: #0F172A;
  background: #F1F5F9;
  border: 1px solid #CBD5E1;
  border-radius: 7px;
  padding: 3px 9px;
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}}
</style>
<script>
(function() {{
  var cfg = {anim_cfg_json};
  function initGnssAnim() {{
    var mapObj = window["{map_js_var}"];
    if (!mapObj || typeof L === "undefined") {{
      setTimeout(initGnssAnim, 60);
      return;
    }}
    var satGroup = L.layerGroup().addTo(mapObj);
    var markers = {{}};
    var rays = {{}};
    var trails = {{}};
    var curIdx = cfg.idx || 0;
    var timer = null;

    function buildTrailCoords(idx, prn) {{
      var pts = [];
      var start = Math.max(0, idx - 4);
      for (var k = start; k <= idx; k++) {{
        var fr = cfg.frames[k].s;
        for (var j = 0; j < fr.length; j++) {{
          if (fr[j][2] === prn) {{
            pts.push([fr[j][0], fr[j][1]]);
            break;
          }}
        }}
      }}
      return pts;
    }}

    function renderFrame(idx) {{
      curIdx = ((idx % cfg.frames.length) + cfg.frames.length) % cfg.frames.length;
      var fr = cfg.frames[curIdx];
      var activePrns = {{}};
      for (var i = 0; i < fr.s.length; i++) {{
        var r = fr.s[i];
        var lat = r[0], lon = r[1], prn = r[2], cc = r[3], el = r[4], az = r[5], vis = r[6] === 1;
        activePrns[prn] = true;
        var col = vis ? (cfg.colors[cc] || "#2563EB") : "#94A3B8";
        var cname = cfg.names[cc] || cc;
        var tip = prn + " (" + cname + ") · El " + el + "° · Az " + az + "°" + (vis ? "" : cfg.blockedLbl);

        if (!markers[prn]) {{
          markers[prn] = L.circleMarker([lat, lon], {{
            radius: vis ? 6.5 : 4.5,
            color: vis ? "#FFFFFF" : "#64748B",
            weight: 1.5,
            fill: true,
            fillColor: col,
            fillOpacity: vis ? 0.95 : 0.35
          }}).bindTooltip(tip).addTo(satGroup);
        }} else {{
          markers[prn].setLatLng([lat, lon]);
          markers[prn].setStyle({{
            radius: vis ? 6.5 : 4.5,
            color: vis ? "#FFFFFF" : "#64748B",
            fillColor: col,
            fillOpacity: vis ? 0.95 : 0.35
          }});
          markers[prn].setTooltipContent(tip);
          if (!satGroup.hasLayer(markers[prn])) satGroup.addLayer(markers[prn]);
        }}

        if (vis) {{
          if (!rays[prn]) {{
            rays[prn] = L.polyline([cfg.sta, [lat, lon]], {{
              color: col, weight: 1.0, opacity: 0.38
            }}).addTo(satGroup);
          }} else {{
            rays[prn].setLatLngs([cfg.sta, [lat, lon]]);
            rays[prn].setStyle({{ color: col, opacity: 0.38 }});
            if (!satGroup.hasLayer(rays[prn])) satGroup.addLayer(rays[prn]);
          }}
          var tPts = buildTrailCoords(curIdx, prn);
          if (tPts.length >= 2) {{
            if (!trails[prn]) {{
              trails[prn] = L.polyline(tPts, {{
                color: col, weight: 1.3, opacity: 0.42, dashArray: "3 5"
              }}).addTo(satGroup);
            }} else {{
              trails[prn].setLatLngs(tPts);
              trails[prn].setStyle({{ color: col }});
              if (!satGroup.hasLayer(trails[prn])) satGroup.addLayer(trails[prn]);
            }}
          }} else if (trails[prn] && satGroup.hasLayer(trails[prn])) {{
            satGroup.removeLayer(trails[prn]);
          }}
        }} else {{
          if (rays[prn] && satGroup.hasLayer(rays[prn])) satGroup.removeLayer(rays[prn]);
          if (trails[prn] && satGroup.hasLayer(trails[prn])) satGroup.removeLayer(trails[prn]);
        }}
      }}
      for (var p in markers) {{
        if (!activePrns[p]) {{
          if (satGroup.hasLayer(markers[p])) satGroup.removeLayer(markers[p]);
          if (rays[p] && satGroup.hasLayer(rays[p])) satGroup.removeLayer(rays[p]);
          if (trails[p] && satGroup.hasLayer(trails[p])) satGroup.removeLayer(trails[p]);
        }}
      }}
      if (sliderEl) sliderEl.value = String(curIdx);
      if (badgeEl) badgeEl.textContent = fr.t + " (" + cfg.tz + ") · " + cfg.visLbl + ": " + fr.v + " " + cfg.satUnit;
    }}

    var btnEl = null, sliderEl = null, badgeEl = null;
    var AnimCtrl = L.Control.extend({{
      options: {{ position: "bottomleft" }},
      onAdd: function() {{
        var div = L.DomUtil.create("div", "gnss-anim-bar");
        L.DomEvent.disableClickPropagation(div);
        L.DomEvent.disableScrollPropagation(div);

        btnEl = L.DomUtil.create("button", "gnss-anim-btn", div);
        btnEl.type = "button";
        btnEl.textContent = cfg.playLbl;

        sliderEl = L.DomUtil.create("input", "gnss-anim-slider", div);
        sliderEl.type = "range";
        sliderEl.min = "0";
        sliderEl.max = String(Math.max(0, cfg.frames.length - 1));
        sliderEl.step = "1";
        sliderEl.value = String(curIdx);

        badgeEl = L.DomUtil.create("span", "gnss-anim-badge", div);

        function stopPlay() {{
          if (timer !== null) {{
            clearInterval(timer);
            timer = null;
          }}
          btnEl.textContent = cfg.playLbl;
          btnEl.classList.remove("playing");
        }}
        function startPlay() {{
          if (timer !== null) return;
          btnEl.textContent = cfg.pauseLbl;
          btnEl.classList.add("playing");
          timer = setInterval(function() {{
            renderFrame(curIdx + 1);
          }}, 400);
        }}

        btnEl.addEventListener("click", function(ev) {{
          ev.preventDefault();
          if (timer !== null) stopPlay(); else startPlay();
        }});
        sliderEl.addEventListener("input", function() {{
          renderFrame(parseInt(sliderEl.value, 10) || 0);
        }});

        return div;
      }}
    }});
    new AnimCtrl().addTo(mapObj);
    renderFrame(curIdx);
  }}
  if (document.readyState === "loading") {{
    document.addEventListener("DOMContentLoaded", initGnssAnim);
  }} else {{
    setTimeout(initGnssAnim, 50);
  }}
}})();
</script>
"""
        m_sky.get_root().html.add_child(folium.Element(anim_html))

    return m_sky


@st.fragment
def _render_gnss_open_sky_map_fragment(gnss_res: dict[str, Any], lang: str, key_prefix: str = "ws5") -> None:
    """Fragment za satelitsko karto odprtega neba (Esri + S2 RGB / DEM / WorldCover / NDVI + Open-Sky + projekcija satelitov)."""
    tl_df: pd.DataFrame = gnss_res["timeline_df"]
    t_labels = tl_df["time_str"].tolist()
    if not t_labels:
        st.warning("Ni razpoložljivih časovnih epoh za prikaz satelitske karte." if lang == "sl" else "No timeline epochs available for map rendering.")
        return
    default_ep_idx = min(48, max(0, len(t_labels) - 1))

    os_inf = gnss_res.get("open_sky_info")
    s2_inf = gnss_res.get("s2_info") or {}
    lc_src_lbl = str(
        (os_inf.get("landcover_source") if isinstance(os_inf, dict) else None)
        or s2_inf.get("landcover_source")
        or ""
    ).strip()

    # Compact opacity slider above Leaflet map (all 5 overlays + 3 basemaps toggle natively in LayerControl)
    c_op, c_hint = st.columns([1.15, 1.85], vertical_alignment="center")
    with c_op:
        open_sky_opacity_pct = st.slider(
            "Prosojnost slojev [%]" if lang == "sl" else "Layer opacity [%]",
            min_value=15,
            max_value=85,
            value=45,
            step=5,
            key=f"{key_prefix}_map_open_sky_opacity",
        )
    with c_hint:
        st.caption(
            "🗺️ Vse sloje (Sentinel-2 RGB, DEM, WorldCover, NDVI, Odprto nebo) in podlage vklapljate v meniju slojev zgoraj desno."
            if lang == "sl"
            else "🗺️ Toggle all thematic layers (Sentinel-2 RGB, DEM, WorldCover, NDVI, Open-Sky) and basemaps in the top-right layer menu."
        )

    m_sky = _build_gnss_open_sky_folium_map(
        gnss_res,
        chosen_ep_idx=int(default_ep_idx),
        show_open_sky=True,
        extra_layer="none",
        open_sky_opacity_pct=int(open_sky_opacity_pct),
        lang=lang,
    )
    components.html(m_sky.get_root().render(), height=500, scrolling=False)

    dot_style = "display:inline-block;width:11px;height:11px;border-radius:50%;vertical-align:middle;margin-right:4px;border:1px solid rgba(15,23,42,0.25);"

    # Compact high-contrast legend matching Cyan / Yellow / Crimson overlay + dynamic model source badge
    near_pt = os_inf.get("nearest_open_point") if isinstance(os_inf, dict) else None
    ch_det = gnss_res.get("change_detection") or (s2_inf.get("change_detection") if isinstance(s2_inf, dict) else None)
    dyn_caption = ""
    if isinstance(ch_det, dict):
        dyn_caption = str(ch_det.get("model_caption_sl" if lang == "sl" else "model_caption_en") or "").strip()
    if not dyn_caption and lc_src_lbl:
        dyn_caption = f"{'Model ovir' if lang == 'sl' else 'Obstacle model'}: {lc_src_lbl}"
    if isinstance(os_inf, dict):
        lc_badge = f" · {html.escape(dyn_caption)}" if dyn_caption else ""
        st.markdown(
            f'<div style="font-size:12.5px;color:#334155;margin:4px 0 8px 0;line-height:1.5;">'
            f'<span style="{dot_style}background:#00D4FF;"></span>'
            f'{"Odprto nebo (SVF ≥ 75%)" if lang == "sl" else "Open Sky (SVF ≥ 75%)"}: <b>{float(os_inf.get("open_pct", 0.0)):.1f} %</b> · '
            f'<span style="{dot_style}background:#FACC15;"></span>'
            f'{"Delno ovirano (45–75%)" if lang == "sl" else "Marginal (45–75%)"}: <b>{float(os_inf.get("marginal_pct", 0.0)):.1f} %</b> · '
            f'<span style="{dot_style}background:#E11D48;"></span>'
            f'{"Ovirano (< 45%)" if lang == "sl" else "Obstructed (< 45%)"}: <b>{float(os_inf.get("obstructed_pct", 0.0)):.1f} %</b>'
            f'{lc_badge} · 🔵 GPS · 🔴 GLONASS · 🟡 Galileo · 🟢 BeiDou</div>',
            unsafe_allow_html=True,
        )
        if isinstance(ch_det, dict) and ch_det.get("lidar_active"):
            lk1, lk2, lk3 = st.columns([1.6, 1.0, 1.0])
            lk1.metric(
                t("gnss_lidar_kpi_source", lang=lang),
                str(ch_det.get("canopy_source") or "GURS LiDAR (2 m nDSM) + OSM/S2"),
            )
            lk2.metric(
                t("gnss_lidar_kpi_new_bldg", lang=lang),
                f"{float(ch_det.get('new_builtup_candidate_m2') or 0.0):.0f} m²",
            )
            lk3.metric(
                t("gnss_lidar_kpi_cleared", lang=lang),
                f"{float(ch_det.get('cleared_canopy_m2') or 0.0):.0f} m²",
            )
        if isinstance(ch_det, dict) and ch_det.get("has_notable_change"):
            ch_msg = str(ch_det.get("warning_sl" if lang == "sl" else "warning_en") or "").strip()
            if ch_msg:
                st.info(f"🔄 {ch_msg}")
        _fb_lidar_note = str(gnss_res.get("lidar_fallback_note_sl" if lang == "sl" else "lidar_fallback_note_en") or "").strip()
        if _fb_lidar_note and not gnss_res.get("lidar_active"):
            st.caption(f"ℹ️ {_fb_lidar_note}")
        if isinstance(near_pt, dict):
            st.info(
                f"🎯 **{'Predlagana najbližja odprta točka' if lang == 'sl' else 'Nearest Optimal Open-Sky Point'}:** "
                f"**{near_pt['dist_m']:.0f} m** (Az **{near_pt['az_deg']:.0f}°**) · "
                f"SVF **{near_pt['svf_pct']:.0f} %** · WGS84: `{near_pt['lat']:.6f}°, {near_pt['lon']:.6f}°`"
            )
        if key_prefix == "ws5":
            if st.button(t("gnss_ask_ai_btn", lang=lang), key=f"{key_prefix}_ask_ai_gnss_btn", width="stretch"):
                _g_lat_q = float(gnss_res.get("lat", 46.051))
                _g_lon_q = float(gnss_res.get("lon", 14.506))
                _g_dt_q = str(gnss_res.get("plan_date", ""))
                _lidar_note = ""
                if isinstance(ch_det, dict) and ch_det.get("lidar_active"):
                    _nb_m2 = float(ch_det.get("new_builtup_candidate_m2") or 0.0)
                    _cl_m2 = float(ch_det.get("cleared_canopy_m2") or 0.0)
                    _lidar_note = (
                        f" (GURS LiDAR 2 m nDSM aktiven; novogradnje: {_nb_m2:.0f} m², poseki: {_cl_m2:.0f} m²)"
                        if lang == "sl"
                        else f" (GURS LiDAR 2 m nDSM active; new buildings: {_nb_m2:.0f} m², cleared trees: {_cl_m2:.0f} m²)"
                    )
                st.session_state["_ai_prefill_prompt"] = (
                    f"Oceni GNSS pogoje na točki {_g_lat_q:.6f}, {_g_lon_q:.6f} za datum {_g_dt_q}{_lidar_note}."
                    if lang == "sl"
                    else f"Assess GNSS conditions at {_g_lat_q:.6f}, {_g_lon_q:.6f} for {_g_dt_q}{_lidar_note}."
                )
                st.session_state["_ai_gnss_lidar_context"] = ch_det if isinstance(ch_det, dict) else None
                st.session_state["_pending_workspace_jump"] = "ws_ai"
                st.rerun()
    else:
        st.caption("🔵 GPS · 🔴 GLONASS · 🟡 Galileo · 🟢 BeiDou (polni krogi = vidni, sivi = ovirani)")


@st.fragment
def _render_gnss_skyplot_fragment(gnss_res: dict[str, Any], lang: str, key_prefix: str = "ws5") -> None:
    """Fragment za časovni drsnik, animirani 4-konstelacijski polarni GNSS Skyplot in tabelo satelitov."""
    tl_df: pd.DataFrame = gnss_res["timeline_df"]
    t_labels = tl_df["time_str"].tolist()
    default_ep_idx = min(48, max(0, len(t_labels) - 1))
    chosen_ep_idx = st.select_slider(
        "⏱️ Čas opazovanja" if lang == "sl" else "⏱️ Observation Time",
        options=list(range(len(t_labels))),
        value=default_ep_idx,
        format_func=lambda idx: f"{t_labels[idx]} ({gnss_res['tz_name']})",
        key=f"{key_prefix}_skyplot_epoch_slider",
    )

    ep_row = tl_df.iloc[int(chosen_ep_idx)]
    g_sum = gnss_res.get("summary") or {}
    svf_val = float(g_sum.get("svf_pct", 100.0 - float(g_sum.get("obstacle_blocked_pct", 0.0))))

    vis_sats_ep = int(ep_row.get("visible_real", 0))

    def _dop_badge(val: Any) -> tuple[str, str]:
        if pd.isna(val):
            if vis_sats_ep < 4:
                return "N/A (< 4 sat.)", "#DC2626"
            return ("> 999 (Slabo)" if lang == "sl" else "> 999 (Poor)"), "#DC2626"
        v = float(val)
        if v > 999.0:
            return ("> 999 (Slabo)" if lang == "sl" else "> 999 (Poor)"), "#DC2626"
        if v < 2.0:
            return f"{v:.2f} ({'Odlično' if lang == 'sl' else 'Excellent'})", "#16A34A"
        if v < 4.0:
            return f"{v:.2f} ({'Dobro' if lang == 'sl' else 'Good'})", "#0284C7"
        if v < 6.0:
            return f"{v:.2f} ({'Zmerno' if lang == 'sl' else 'Moderate'})", "#D97706"
        if v >= 10.0:
            return f"{v:.1f} ({'Slabo' if lang == 'sl' else 'Poor'})", "#DC2626"
        return f"{v:.2f} ({'Slabo' if lang == 'sl' else 'Poor'})", "#DC2626"

    pdop_txt, pdop_col = _dop_badge(ep_row["pdop_real"])
    hdop_v = f"{float(ep_row['hdop_real']):.2f}" if pd.notna(ep_row["hdop_real"]) else "—"
    vdop_v = f"{float(ep_row['vdop_real']):.2f}" if pd.notna(ep_row["vdop_real"]) else "—"
    gdop_v = f"{float(ep_row['gdop_real']):.2f}" if pd.notna(ep_row["gdop_real"]) else "—"
    const_break = (
        f"GPS: {int(ep_row.get('vis_GPS', 0))} | GLO: {int(ep_row.get('vis_GLONASS', 0))} | "
        f"GAL: {int(ep_row.get('vis_Galileo', 0))} | BDS: {int(ep_row.get('vis_BeiDou', 0))}"
    )

    # Live Responsive KPI Strip updating instantly with slider
    st.markdown(
        f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px;margin:6px 0 10px 0;">'
        f'<div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:9px 11px;">'
        f'<div style="font-size:11px;font-weight:600;color:#64748B;">{"Vidni sateliti" if lang == "sl" else "Visible Satellites"}</div>'
        f'<div style="font-size:18px;font-weight:700;color:#0F172A;">{int(ep_row["visible_real"])}</div>'
        f'<div style="font-size:10.5px;color:#475569;">{html.escape(const_break)}</div></div>'
        f'<div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:9px 11px;">'
        f'<div style="font-size:11px;font-weight:600;color:#64748B;">PDOP</div>'
        f'<div style="font-size:16px;font-weight:700;color:{pdop_col};">{html.escape(pdop_txt)}</div>'
        f'<div style="font-size:10.5px;color:#475569;">GDOP: {gdop_v}</div></div>'
        f'<div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:9px 11px;">'
        f'<div style="font-size:11px;font-weight:600;color:#64748B;">HDOP / VDOP</div>'
        f'<div style="font-size:17px;font-weight:700;color:#0F172A;">{hdop_v} / {vdop_v}</div>'
        f'<div style="font-size:10.5px;color:#475569;">{"Horizontalno / Vertikalno" if lang == "sl" else "Horizontal / Vertical"}</div></div>'
        f'<div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:9px 11px;">'
        f'<div style="font-size:11px;font-weight:600;color:#64748B;">Sky View Factor (SVF)</div>'
        f'<div style="font-size:18px;font-weight:700;color:#0F766E;">{svf_val:.1f} %</div>'
        f'<div style="font-size:10.5px;color:#475569;">{"Zastiranje" if lang == "sl" else "Blocked"}: {max(0.0, round(100.0 - svf_val, 1)):.1f} %</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Animated Polar Skyplot with Play/Pause + ground tracks + terrain/canopy horizon
    fig_sky = build_animated_skyplot_figure(
        gnss_res,
        selected_ep_idx=int(chosen_ep_idx),
        lang=lang,
    )
    st.plotly_chart(make_plotly_touch_safe(fig_sky, hovermode="closest"), width="stretch", config=PLOTLY_TOUCH_SAFE_CONFIG, key=f"{key_prefix}_skyplot_plotly")

    # Compact Table of Satellites at Selected Epoch
    ep_sats = gnss_res["epoch_sat_states"][int(chosen_ep_idx)]
    sat_rows = []
    for s in sorted(ep_sats, key=lambda x: (-int(bool(x["visible_real"])), -float(x["el_deg"]))):
        if s["visible_real"]:
            st_lbl = "✅ Viden" if lang == "sl" else "✅ Visible"
        elif s.get("blocked_by_obstacle"):
            st_lbl = "🌲 Oviran (horizont)" if lang == "sl" else "🌲 Obstructed (horizon)"
        else:
            st_lbl = "📉 Pod masko" if lang == "sl" else "📉 Below mask"
        sat_rows.append(
            {
                ("Sistem" if lang == "sl" else "System"): s["constellation"],
                ("Satelit / PRN" if lang == "sl" else "Satellite / PRN"): f"{s['prn']} ({s.get('sat_name', s['prn'])})",
                ("Azimut [°]" if lang == "sl" else "Azimuth [°]"): round(float(s["az_deg"]), 1),
                ("Elevacija [°]" if lang == "sl" else "Elevation [°]"): round(float(s["el_deg"]), 1),
                "Status": st_lbl,
            }
        )
    if sat_rows:
        with st.expander(
            f"📋 {'Seznam satelitov ob' if lang == 'sl' else 'Satellites at'} {t_labels[int(chosen_ep_idx)]} ({len(sat_rows)})",
            expanded=False,
        ):
            st.dataframe(pd.DataFrame(sat_rows), width="stretch", hide_index=True)


@st.fragment
def _render_gnss_ephemerides_tab_fragment(default_date: date, lang: str) -> None:
    """Fragment za večdnevni prenos GNSS efemerid (RINEX v3 BRDC & SP3 ULT/RAP/FIN) + ANTEX in preverjanje razpoložljivosti."""
    st.markdown(t("gnss_ephem_intro"))

    # 1. Single-Day vs. Multi-Day Date Picker Mode + Instant GPS Week (WWWW) & DOY (DDD) Badge
    ep_min_d = date(2015, 1, 1)
    ep_max_d = date.today() + timedelta(days=365)
    ep_def_start = _clamp_session_date("ws5_ephem_start_date", default_date, ep_min_d, ep_max_d)
    ep_def_end = _clamp_session_date("ws5_ephem_end_date", ep_def_start, ep_min_d, ep_max_d)
    if ep_def_end < ep_def_start:
        ep_def_end = ep_def_start
        if "ws5_ephem_end_date" in st.session_state:
            st.session_state["ws5_ephem_end_date"] = ep_def_end

    _date_mode_lbls = {
        "single": t("gnss_ephem_mode_single"),
        "range": t("gnss_ephem_mode_range"),
    }
    ep_date_mode_raw = st.pills(
        t("gnss_ephem_date_mode_lbl"),
        options=["single", "range"],
        default="single",
        selection_mode="single",
        format_func=lambda k: _date_mode_lbls.get(k, k),
        key="ws5_ephem_date_mode",
    )
    ep_date_mode = str(ep_date_mode_raw or "single")

    if ep_date_mode == "single":
        ep_start_kwargs: dict[str, Any] = {
            "min_value": ep_min_d,
            "max_value": ep_max_d,
            "key": "ws5_ephem_start_date",
        }
        if "ws5_ephem_start_date" not in st.session_state:
            ep_start_kwargs["value"] = ep_def_start
        ep_start = st.date_input(t("gnss_ephem_single_date"), **ep_start_kwargs)
        ep_end = ep_start
    else:
        dc1, dc2 = st.columns(2)
        with dc1:
            ep_start_kwargs = {
                "min_value": ep_min_d,
                "max_value": ep_max_d,
                "key": "ws5_ephem_start_date",
            }
            if "ws5_ephem_start_date" not in st.session_state:
                ep_start_kwargs["value"] = ep_def_start
            ep_start = st.date_input(t("gnss_ephem_from"), **ep_start_kwargs)
        with dc2:
            ep_end_kwargs: dict[str, Any] = {
                "min_value": ep_min_d,
                "max_value": ep_max_d,
                "key": "ws5_ephem_end_date",
            }
            if "ws5_ephem_end_date" not in st.session_state:
                ep_end_kwargs["value"] = ep_def_end
            ep_end = st.date_input(t("gnss_ephem_to"), **ep_end_kwargs)
        if ep_end < ep_start:
            ep_start, ep_end = ep_end, ep_start

    # Always compute live GPS week & DOY directly from the current widget return values
    if isinstance(ep_start, datetime):
        ep_start = ep_start.date()
    if isinstance(ep_end, datetime):
        ep_end = ep_end.date()
    n_sel_days = (ep_end - ep_start).days + 1
    if n_sel_days > 31:
        st.warning(
            f"Izbranih je {n_sel_days} dni — paketni prenos je omejen na največ 31 dni naenkrat (obdelanih bo prvih 31 dni)."
            if lang == "sl"
            else f"{n_sel_days} days selected — batch download is capped at 31 days per archive (first 31 days will be processed)."
        )

    cal_s = date_to_gnss_calendar(ep_start)
    cal_e = date_to_gnss_calendar(ep_end)
    cal_span_txt = (
        f"<b>{cal_s['date']}</b> · GPS teden <b>{cal_s['gps_week_str']}</b> (dan {cal_s['gps_dow']}) · DOY <b>{cal_s['doy_str']}</b> "
        f"(1 {'dan' if lang == 'sl' else 'day'}) · MJD {cal_s['mjd']}"
        if ep_start == ep_end
        else f"<b>{cal_s['date']} → {cal_e['date']}</b> · GPS teden <b>{cal_s['gps_week_str']}–{cal_e['gps_week_str']}</b> · DOY <b>{cal_s['doy_str']}–{cal_e['doy_str']}</b> ({min(n_sel_days, 31)} {'dni' if lang == 'sl' else 'days'})"
    )
    era_note = (
        "IGS20 (dolga imena RINEX3/SP3)"
        if cal_s["is_igs20_era"]
        else ("Pred-2023 (klasična kratka imena)" if lang == "sl" else "Pre-2023 (legacy short names)")
    )
    st.markdown(
        f'<div style="background:#F8FAFC;border:1px solid #CBD5E1;border-radius:8px;padding:7px 12px;'
        f'margin:4px 0 10px 0;font-size:12.5px;color:#0F172A;">'
        f'📅 <b>{"GNSS koledar" if lang == "sl" else "GNSS Calendar"}:</b> {cal_span_txt} · '
        f'<b>{"Okvir" if lang == "sl" else "Frame"}:</b> {html.escape(era_note)}</div>',
        unsafe_allow_html=True,
    )

    # 2. 1-Click Geodetic Workflow Presets (versioned widget keys avoid StreamlitAPIException)
    _ep_ver = int(st.session_state.get("ws5_ephem_preset_ver", 0))
    _ep_presets = [
        (
            "vaja1_static",
            "📐 Statična izmera (Vaja 1)" if lang == "sl" else "📐 Static Survey (Ex. 1)",
            ["FIN"],
            ["CODE", "ESOC"],
            ["ANTEX", "SLO_VRP2016"],
        ),
        (
            "vaja2_ppp",
            "🎯 PPP obdelava (Vaja 2)" if lang == "sl" else "🎯 PPP Processing (Ex. 2)",
            ["FIN", "CLK", "ERP"],
            ["CODE", "ESOC"],
            ["ANTEX", "GPT3"],
        ),
        (
            "vaja4_nav",
            "🧭 Navigacijska rešitev (Vaja 4)" if lang == "sl" else "🧭 Navigation Solution (Ex. 4)",
            ["BRDC_V2", "FIN", "CLK", "BIA"],
            ["CODE", "GFZ"],
            ["GPT3"],
        ),
        (
            "vaja5_ephem",
            "🛰️ Analiza efemerid (Vaja 5)" if lang == "sl" else "🛰️ Ephemeris Analysis (Ex. 5)",
            ["BRDC", "ULT", "RAP", "FIN", "EOM"],
            ["CODE", "ESOC", "IGS"],
            ["ANTEX"],
        ),
    ]
    st.caption("⚡ **Hitri geodetski kompleti (1-klik):**" if lang == "sl" else "⚡ **Quick Geodetic Workflow Presets (1-click):**")
    _pcols = st.columns(4)
    for _pi, (_pkey, _plbl, _p_daily, _p_acs, _p_static) in enumerate(_ep_presets):
        with _pcols[_pi]:
            if st.button(_plbl, key=f"ws5_ephem_preset_{_pkey}", width="stretch"):
                _next_v = _ep_ver + 1
                st.session_state["ws5_ephem_preset_ver"] = _next_v
                st.session_state["ws5_ephem_def_daily"] = list(_p_daily)
                st.session_state["ws5_ephem_def_acs"] = list(_p_acs)
                st.session_state["ws5_ephem_def_static"] = list(_p_static)
                st.rerun()

    # 3. Compact Latency & Live Availability Reference Table
    with st.expander(
        "📋 Referenčna tabela zamikov objave in natančnosti (GNSS produkti)"
        if lang == "sl"
        else "📋 GNSS Product Latency & Accuracy Reference Table",
        expanded=False,
    ):
        ref_rows = []
        for p_code in EPHEMERIS_PRODUCTS:
            sp = EPHEMERIS_PRODUCT_SPECS[p_code]
            av = check_ephemeris_availability(ep_end, p_code)
            ref_rows.append(
                {
                    ("Produkt" if lang == "sl" else "Product"): sp["name_en" if lang == "en" else "name_sl"],
                    ("Zamik objave" if lang == "sl" else "Latency"): sp["latency_label_en" if lang == "en" else "latency_label_sl"],
                    ("Natančnost" if lang == "sl" else "Accuracy"): sp["accuracy_en" if lang == "en" else "accuracy_sl"],
                    (f"Status ({ep_end.isoformat()})" if lang == "sl" else f"Status ({ep_end.isoformat()})"): (
                        f"{av['emoji']} {av['status_label_en' if lang == 'en' else 'status_label_sl']}"
                        + (f" ({av['expected_release_date']})" if av["status"] != "available" else "")
                    ),
                }
            )
        st.dataframe(pd.DataFrame(ref_rows), hide_index=True, width="stretch")

    # 4. Grouped Selection Controls (Daily Products, Analysis Centers, Static Reference Models)
    _prod_lbls = {
        "BRDC": "📡 BRDC v3 (Multi-GNSS .rnx)" if lang == "sl" else "📡 BRDC v3 (Multi-GNSS .rnx)",
        "BRDC_V2": "📻 BRDC v2 (GPS .YYn + GLO .YYg)" if lang == "sl" else "📻 BRDC v2 (GPS .YYn + GLO .YYg)",
        "ULT": "⚡ SP3 Ultra-Rapid (ULT)",
        "RAP": "🚀 SP3 Rapid (RAP)",
        "FIN": "🎯 SP3 Final (FIN)",
        "CLK": "⏱️ Ure satelitov (CLK)" if lang == "sl" else "⏱️ Satellite Clocks (CLK)",
        "ERP": "🌍 Orientacija Zemlje (ERP)" if lang == "sl" else "🌍 Earth Rotation (ERP)",
        "EOM": "🌍 Earth Orientation Matrix ITRF→ICRF (IERS)",
        "BIA": "📐 Kodni zamiki DCB/OSB (BIA)" if lang == "sl" else "📐 Code/Phase Biases (BIA)",
        "IONEX": "🌐 Ionosfera (IONEX)" if lang == "sl" else "🌐 Ionosphere (IONEX)",
    }
    _def_daily = st.session_state.get("ws5_ephem_def_daily", ["BRDC", "RAP"])
    _def_acs = st.session_state.get("ws5_ephem_def_acs", ["CODE", "ESOC"])
    _def_static = st.session_state.get("ws5_ephem_def_static", ["ANTEX"])

    sel_prods_raw = st.pills(
        "Dnevni efemeridni in GNSS produkti (za izbrani datumski razpon)"
        if lang == "sl"
        else "Daily Ephemeris & GNSS Products (for selected date range)",
        options=list(EPHEMERIS_PRODUCTS),
        default=_def_daily,
        selection_mode="multi",
        format_func=lambda k: _prod_lbls.get(k, k),
        key=f"ws5_ephem_prod_pills_v{_ep_ver}",
    )
    sel_prods = list(sel_prods_raw) if sel_prods_raw else []

    eom_step_s = 300
    if "EOM" in sel_prods:
        _eom_step_lbls = {
            150: "150 s (2,5 min)" if lang == "sl" else "150 s (2.5 min)",
            300: "300 s (5 min SP3)",
            900: "900 s (15 min SP3)",
            3600: "3600 s (1 h)",
        }
        eom_step_sel = st.pills(
            t("gnss_ephem_eom_step_lbl"),
            options=[150, 300, 900, 3600],
            default=300,
            selection_mode="single",
            format_func=lambda v: _eom_step_lbls.get(v, f"{v} s"),
            key="ws5_ephem_eom_step_s",
        )
        eom_step_s = int(eom_step_sel) if eom_step_sel else 300

    sel_acs_raw = st.pills(
        t("gnss_ephem_ac_lbl"),
        options=list(ANALYSIS_CENTERS),
        default=_def_acs,
        selection_mode="multi",
        format_func=lambda k: ANALYSIS_CENTER_LABELS.get(k, k),
        key=f"ws5_ephem_ac_pills_v{_ep_ver}",
    )
    sel_acs = list(sel_acs_raw) if sel_acs_raw else ["CODE"]

    _static_lbls = {
        "ANTEX": "📐 ANTEX (igs20.atx)",
        "SLO_VRP2016": "🇸🇮 Kvazigeoid SLO_VRP2016/Koper (GRD/GRI, XYZ, GEM)"
        if lang == "sl"
        else "🇸🇮 Quasigeoid SLO_VRP2016/Koper (GRD/GRI, XYZ, GEM)",
        "GPT3": "☁️ Troposfera GPT3 (TU Wien)" if lang == "sl" else "☁️ Troposphere GPT3 (TU Wien)",
        "NGS_ANTCAL": "📡 NGS ANTCAL (ngs20.atx)",
    }
    sel_static_raw = st.pills(
        "Referenčni geodetski modeli (neodvisni od datuma)"
        if lang == "sl"
        else "Reference Geodetic Models (date-independent)",
        options=["ANTEX", "SLO_VRP2016", "GPT3", "NGS_ANTCAL"],
        default=_def_static,
        selection_mode="multi",
        format_func=lambda k: _static_lbls.get(k, k),
        key=f"ws5_ephem_static_pills_v{_ep_ver}",
    )
    sel_static = set(sel_static_raw or [])
    inc_antex = "ANTEX" in sel_static
    inc_quasigeoid = "SLO_VRP2016" in sel_static
    inc_gpt3 = "GPT3" in sel_static
    inc_ngs_antcal = "NGS_ANTCAL" in sel_static

    sel_qg_fmts = ["GRD/GRI", "XYZ", "GEM"]
    if inc_quasigeoid:
        _qg_raw = st.pills(
            "Formati kvazigeoida SLO_VRP2016/Koper (SVS2010)"
            if lang == "sl"
            else "SLO_VRP2016/Koper Quasigeoid Formats (SVS2010)",
            options=["GRD/GRI", "XYZ", "GEM"],
            default=["GRD/GRI", "XYZ", "GEM"],
            selection_mode="multi",
            key="ws5_ephem_qg_fmts",
        )
        sel_qg_fmts = list(_qg_raw) if _qg_raw else ["GEM"]

    decomp_gz = st.checkbox(t("gnss_ephem_ungz_lbl"), value=True, key="ws5_ephem_decomp_gz")

    # 5. Live Pre-Download Availability Banner
    avail_parts: list[str] = []
    unavail_parts: list[str] = []
    if sel_prods:
        rng_av = check_range_availability(ep_start, ep_end, sel_prods)
        for item in rng_av:
            pt = item["product_type"]
            if item["n_unavailable"] == 0 and item["n_pending"] == 0:
                avail_parts.append(f"🟢 <b>{pt}</b> ({item['n_available']}/{item['n_days']})")
            elif item["n_unavailable"] > 0:
                unavail_parts.append(
                    f"🔴 <b>{pt}</b>: {item['n_unavailable']}/{item['n_days']} "
                    + (
                        f"še ni objavljeno (predvidoma {item['latest_expected_release']})"
                        if lang == "sl"
                        else f"not yet published (expected {item['latest_expected_release']})"
                    )
                )
            else:
                unavail_parts.append(
                    f"🟡 <b>{pt}</b>: {item['n_pending']}/{item['n_days']} "
                    + (
                        f"v objavi (do {item['latest_expected_release']})"
                        if lang == "sl"
                        else f"pending release (by {item['latest_expected_release']})"
                    )
                )
    for _st_code in ("ANTEX", "SLO_VRP2016", "GPT3", "NGS_ANTCAL"):
        if _st_code in sel_static:
            avail_parts.append(f"🟢 <b>{_st_code}</b>")

    banner_bg = "#ECFDF5" if not unavail_parts else "#FFFBEB"
    banner_bd = "#A7F3D0" if not unavail_parts else "#FDE68A"
    banner_fg = "#065F46" if not unavail_parts else "#92400E"
    lines_b = []
    if avail_parts:
        lines_b.append(("<b>Že na voljo:</b> " if lang == "sl" else "<b>Available now:</b> ") + " · ".join(avail_parts))
    if unavail_parts:
        lines_b.append(("<b>Opozorilo objave:</b> " if lang == "sl" else "<b>Release notice:</b> ") + " · ".join(unavail_parts))
    if lines_b:
        st.markdown(
            f'<div style="background:{banner_bg};border:1px solid {banner_bd};border-radius:10px;'
            f'padding:8px 12px;margin:6px 0 10px 0;font-size:12.5px;color:{banner_fg};line-height:1.5;">'
            + "<br>".join(lines_b)
            + "</div>",
            unsafe_allow_html=True,
        )

    # 6. Batch Download Action & Result Summary Table
    nasa_tok, nasa_src = get_active_nasa_earthdata_token(st.session_state.get("sidebar_nasa_earthdata_token"))
    if nasa_tok:
        st.caption(f"🛰️ NASA CDDIS Bearer token active ({nasa_src}).")

    _can_dl = bool(sel_prods or sel_static)
    if st.button(
        t("gnss_ephem_btn_dl"),
        type="primary",
        width="stretch",
        disabled=not _can_dl,
        key="ws5_ephem_btn_download",
    ):
        ep_prog = st.progress(0.0)
        ep_stat = st.empty()

        def _on_ep_prog(frac: float, msg: str) -> None:
            ep_prog.progress(min(max(float(frac), 0.0), 1.0))
            ep_stat.caption(msg)

        try:
            dl_res = download_gnss_ephemerides_batch(
                start_date=ep_start,
                end_date=ep_end,
                product_types=sel_prods,
                analysis_centers=sel_acs,
                include_antex=bool(inc_antex),
                include_quasigeoid_slo=bool(inc_quasigeoid),
                quasigeoid_formats=sel_qg_fmts,
                include_gpt3=bool(inc_gpt3),
                include_ngs_antcal=bool(inc_ngs_antcal),
                include_eom=bool("EOM" in sel_prods),
                eom_step_seconds=int(eom_step_s),
                decompress_gz=bool(decomp_gz),
                nasa_token=nasa_tok,
                lang=lang,
                progress_cb=_on_ep_prog,
            )
            st.session_state["ws5_ephem_dl_result"] = dl_res
            ep_prog.empty()
            ep_stat.empty()
        except Exception as exc:
            ep_prog.empty()
            ep_stat.empty()
            st.error(f"Napaka pri prenosu GNSS produktov: {exc}" if lang == "sl" else f"GNSS download error: {exc}")

    dl_cached = st.session_state.get("ws5_ephem_dl_result")
    if isinstance(dl_cached, dict) and dl_cached.get("records"):
        st.success(
            f"✅ {'Prenesenih datotek' if lang == 'sl' else 'Downloaded files'}: **{dl_cached['n_ok']} / {dl_cached['n_total']}**"
            + (
                f" · 🔴 {'Še ni na voljo' if lang == 'sl' else 'Unavailable'}: {dl_cached['n_unavailable']}"
                if dl_cached.get("n_unavailable")
                else ""
            )
            + (
                f" · 🔗 {'Ročna povezava' if lang == 'sl' else 'Manual link'}: {dl_cached['n_manual']}"
                if dl_cached.get("n_manual")
                else ""
            )
            + (
                f" · ⚠️ {'Neuspešno' if lang == 'sl' else 'Failed'}: {dl_cached['n_failed']}"
                if dl_cached.get("n_failed")
                else ""
            )
        )
        res_df = pd.DataFrame(
            [
                {
                    ("Datum" if lang == "sl" else "Date"): r["date"],
                    "GPS W / DOY": f"{r['gps_week']} / {r['doy']:03d}" if r["gps_week"] else r["date"],
                    ("Produkt" if lang == "sl" else "Product"): r["product_type"],
                    ("Center" if lang == "sl" else "Center"): r["analysis_center"],
                    ("Datoteka" if lang == "sl" else "File"): r["filename"] or "—",
                    ("Velikost" if lang == "sl" else "Size"): f"{r['size_kb']:.1f} KB" if r["size_kb"] else "—",
                    ("Vir" if lang == "sl" else "Source"): r["source_mirror"] or "—",
                    "Status": (
                        "🟢 Preneseno"
                        if r["status"] == "ok"
                        else (
                            "🟡 V objavi"
                            if r["status"] == "pending"
                            else (
                                "🔴 Še ni na voljo"
                                if r["status"] == "unavailable"
                                else (
                                    "ℹ️ Arhiv očiščen"
                                    if r["status"] == "pruned"
                                    else ("🔗 Ročni prenos" if r["status"] == "manual_link" else "⚠️ Ni najdeno")
                                )
                            )
                        )
                    )
                    if lang == "sl"
                    else (
                        "🟢 Downloaded"
                        if r["status"] == "ok"
                        else (
                            "🟡 Pending"
                            if r["status"] == "pending"
                            else (
                                "🔴 Unavailable"
                                if r["status"] == "unavailable"
                                else (
                                    "ℹ️ Archive pruned"
                                    if r["status"] == "pruned"
                                    else ("🔗 Manual link" if r["status"] == "manual_link" else "⚠️ Not found")
                                )
                            )
                        )
                    ),
                    ("Opomba" if lang == "sl" else "Note"): r.get("note") or "",
                }
                for r in dl_cached["records"]
            ]
        )
        st.dataframe(res_df, hide_index=True, width="stretch")
        for _mr in dl_cached["records"]:
            if _mr.get("status") == "manual_link" and _mr.get("source_url"):
                st.info(f"🔗 **{_mr.get('filename')}**: {_mr.get('source_url')}")
        st.download_button(
            label=t("gnss_ephem_btn_save_zip"),
            data=dl_cached["zip_bytes"],
            file_name=dl_cached["zip_filename"],
            mime="application/zip",
            type="primary",
            width="stretch",
            key="ws5_ephem_dl_zip_btn",
        )


def _resolve_ai_target_carto_layer(target_layer: str, lang: str) -> dict[str, Any] | None:
    """Resolve the best available raster layer for AI chat-driven map generation.

    Priority order:
    1. Latest spatial AI result (``tab6_ai``), respecting ``target_layer`` (``satellite_rgb`` vs ``analysis_mask``).
    2. Any active loaded layer from Workspaces 1, 2, or 3 (``_collect_carto_sources``).
    3. ``None`` if no spatial raster is loaded anywhere in the session yet.
    """
    sources = _collect_carto_sources(lang)
    ai_res = st.session_state.get("tab6_ai_result")

    # If user specifically asked for the satellite RGB scene of the latest AI result
    if target_layer == "satellite_rgb":
        for s in sources:
            if s["id"] == "tab6_ai" and s.get("is_rgb"):
                return s
        if isinstance(ai_res, dict) and isinstance(ai_res.get("scene_ds"), xr.Dataset):
            ai_plan = ai_res.get("plan") or {}
            ai_place = str(ai_plan.get("place_name") or "AOI")
            ai_crs = str(ai_res.get("crs", CRS_D96TM))
            ai_sensor_cfg = SENSOR_META.get(ai_plan.get("sensor", SENSOR_S2), SENSOR_META[SENSOR_S2])
            return {
                "id": "tab6_ai",
                "label": t("carto_layer_tab6_ai", lang=lang, title=f"RGB — {ai_place}"),
                "raster": ai_res["scene_ds"],
                "crs": ai_crs,
                "is_rgb": True,
                "bands": ai_res.get("bands", ["B04", "B03", "B02"]),
                "use_percentile_stretch": True,
                "gamma": 1.0,
                "cmap_name": "Greys_r",
                "vmin": 0.0,
                "vmax": 1.0,
                "discrete_items": None,
                "legend_title": "RGB" if ai_plan.get("sensor") != SENSOR_S1 else "SAR VV+VH",
                "legend_units": "",
                "stats_summary": [],
                "default_title": f"{ai_sensor_cfg['short_name']} RGB — {ai_place}",
                "default_subtitle": f"{ai_res.get('date_str', '')} | {ai_res.get('tile', '')}",
                "sensor_label": ai_sensor_cfg["short_name"],
                "date_label": str(ai_res.get("date_str", "")),
                "resolution_m": float(ai_plan.get("resolution_m", 10.0)),
                "tif_bytes": ai_res.get("tif_bytes"),
                "tif_filename": ai_res.get("tif_filename") or f"AI_RGB_{ai_place}.tif",
                "file_stem": f"AI_RGB_{ai_place}",
                "aoi_bbox_4326": ai_res.get("bbox_4326"),
                "aoi_polygon_4326": None,
            }
        # Fall back to any RGB source loaded in Workspace 1/2
        for s in sources:
            if s.get("is_rgb"):
                return s

    if target_layer == "workspace_layer":
        for s in sources:
            if s["id"] != "tab6_ai":
                return s

    # Priority 1: latest AI spatial layer (`tab6_ai`)
    for s in sources:
        if s["id"] == "tab6_ai":
            return s

    # Priority 2: any loaded Workspace 1/2/3 layer
    return sources[0] if sources else None


KEEP_EXPANDED_TURNS: int = 2


def group_ai_chat_turns(chat_messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group flat ``ai_chat_messages`` into logical Q&A turns.

    Each turn dictionary contains:
    ``turn_idx``, ``user_msg_idx``, ``user_msg``, ``assistant_msg_idx``, ``assistant_msg``.
    """
    turns: list[dict[str, Any]] = []
    for idx, msg in enumerate(chat_messages or []):
        if not isinstance(msg, dict):
            continue
        role = "user" if msg.get("role") == "user" else "assistant"
        if role == "user":
            turns.append(
                {
                    "turn_idx": len(turns),
                    "user_msg_idx": idx,
                    "user_msg": msg,
                    "assistant_msg_idx": None,
                    "assistant_msg": None,
                }
            )
        else:
            if turns and turns[-1].get("assistant_msg") is None:
                turns[-1]["assistant_msg_idx"] = idx
                turns[-1]["assistant_msg"] = msg
            else:
                turns.append(
                    {
                        "turn_idx": len(turns),
                        "user_msg_idx": None,
                        "user_msg": None,
                        "assistant_msg_idx": idx,
                        "assistant_msg": msg,
                    }
                )
    return turns


def build_collapsed_turn_label(
    turn: dict[str, Any],
    *,
    chat_results: dict[str, Any] | None = None,
    lang: str = "sl",
    max_prompt_chars: int = 75,
) -> str:
    """Build a concise, scannable expander header for an older collapsed AI chat turn."""
    num = int(turn.get("turn_idx", 0)) + 1
    user_msg = turn.get("user_msg") or {}
    asst_msg = turn.get("assistant_msg") or {}

    raw_prompt = " ".join(str(user_msg.get("content") or "").split())
    if len(raw_prompt) > max_prompt_chars:
        snippet = raw_prompt[: max(max_prompt_chars - 1, 10)].rstrip() + "…"
    else:
        snippet = raw_prompt or "…"

    suffix = ""
    res_id = asst_msg.get("result_id")
    res_obj = (chat_results or {}).get(str(res_id)) if res_id else None
    plan = asst_msg.get("plan") if isinstance(asst_msg.get("plan"), dict) else None

    if isinstance(res_obj, dict) and res_obj.get("kind") == "carto_map":
        l_cfg = res_obj.get("layout_config") or {}
        m_title = str(l_cfg.get("title") or res_obj.get("stem") or t("ai_chat_map_badge", lang=lang)).strip()
        if len(m_title) > 40:
            m_title = m_title[:39].rstrip() + "…"
        suffix = f" — 🗺️ {m_title}"
    elif isinstance(res_obj, dict) or isinstance(plan, dict):
        place = str(
            (res_obj or {}).get("resolved_place")
            or (plan or {}).get("place_name")
            or ""
        ).strip()
        idx_tag = str(
            (res_obj or {}).get("index_name")
            or (plan or {}).get("index_name")
            or (plan or {}).get("task_type")
            or ""
        ).strip()
        s_date = str((plan or {}).get("start_date") or "").strip()
        e_date = str((plan or {}).get("end_date") or "").strip()
        period_tag = ""
        if len(s_date) >= 4 and len(e_date) >= 4:
            y1, y2 = s_date[:4], e_date[:4]
            period_tag = y1 if y1 == y2 else f"{y1}–{y2}"
        elif len(e_date) >= 4:
            period_tag = e_date[:4]

        meta_parts = [p for p in (idx_tag, period_tag) if p]
        meta_str = f" ({', '.join(meta_parts)})" if meta_parts else ""
        if place or meta_str:
            suffix = f" — 🛰️ {place}{meta_str}".rstrip()

    return f'💬 #{num} · "{snippet}"{suffix}'


def _ensure_ai_chat_threads_loaded(username: str | None) -> list[dict[str, Any]]:
    """Ensure ``st.session_state['ai_chat_threads']`` and ``ai_active_thread_id`` are initialized for user/guest."""
    owner_key = str(username or "__guest__")
    if st.session_state.get("_ai_threads_loaded_for") != owner_key:
        if username:
            loaded = load_user_chat_threads(username)
        else:
            loaded = list(st.session_state.get("ai_chat_threads") or [])
        st.session_state["ai_chat_threads"] = sort_chat_threads(loaded)
        st.session_state["_ai_threads_loaded_for"] = owner_key
        st.session_state["ai_active_thread_id"] = None

    threads: list[dict[str, Any]] = list(st.session_state.get("ai_chat_threads") or [])
    cur_msgs = list(st.session_state.get("ai_chat_messages") or [])
    active_id = st.session_state.get("ai_active_thread_id")

    # If active_id is missing or no longer exists, pick/create one cleanly
    if not active_id or not any(str(th.get("id")) == str(active_id) for th in threads):
        if cur_msgs:
            first_u = next((str(m.get("content") or "") for m in cur_msgs if m.get("role") == "user"), "")
            new_th = create_chat_thread(first_u)
            new_th["messages"] = list(cur_msgs)
            new_th["last_analysis_context"] = st.session_state.get("ai_last_analysis_context")
            new_th["last_map_layout"] = st.session_state.get("ai_last_map_layout")
            threads = sort_chat_threads([new_th] + threads)
            st.session_state["ai_chat_threads"] = threads
            st.session_state["ai_active_thread_id"] = new_th["id"]
        elif threads:
            first_th = threads[0]
            st.session_state["ai_active_thread_id"] = first_th["id"]
            st.session_state["ai_chat_messages"] = list(first_th.get("messages") or [])
            st.session_state["ai_last_analysis_context"] = first_th.get("last_analysis_context")
            st.session_state["ai_last_map_layout"] = first_th.get("last_map_layout")
            rt_cache = st.session_state.get("_ai_thread_runtime_cache") or {}
            cached = rt_cache.get(first_th["id"]) or {}
            st.session_state["ai_chat_results"] = dict(cached.get("ai_chat_results") or {})
            st.session_state["tab6_ai_result"] = cached.get("tab6_ai_result")
        else:
            fresh = create_chat_thread("")
            threads = [fresh]
            st.session_state["ai_chat_threads"] = threads
            st.session_state["ai_active_thread_id"] = fresh["id"]
    return list(st.session_state.get("ai_chat_threads") or [])


def _snapshot_active_thread_to_store(username: str | None, *, sync_cloud: bool = False) -> None:
    """Sync the active chat messages + runtime visual cache into ``ai_chat_threads`` and optionally GitHub Cloud."""
    active_id = st.session_state.get("ai_active_thread_id")
    if not active_id:
        return
    threads: list[dict[str, Any]] = list(st.session_state.get("ai_chat_threads") or [])
    cur_msgs = list(st.session_state.get("ai_chat_messages") or [])
    cur_ctx = st.session_state.get("ai_last_analysis_context")
    cur_layout = st.session_state.get("ai_last_map_layout")

    # Save runtime visual payloads (frames, overlays, GIFs) in-memory for instant in-session switching,
    # capped to the 3 most recently used threads so 1 GB Streamlit Cloud RAM never overflows.
    rt_cache = dict(st.session_state.get("_ai_thread_runtime_cache") or {})
    rt_cache.pop(str(active_id), None)
    rt_cache[str(active_id)] = {
        "ai_chat_results": dict(st.session_state.get("ai_chat_results") or {}),
        "tab6_ai_result": st.session_state.get("tab6_ai_result"),
        "ai_last_analysis_context": cur_ctx,
        "ai_last_map_layout": cur_layout,
    }
    while len(rt_cache) > 3:
        oldest_tid = next(iter(rt_cache))
        if oldest_tid == str(active_id):
            break
        rt_cache.pop(oldest_tid, None)
    st.session_state["_ai_thread_runtime_cache"] = rt_cache

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    found = False
    for th in threads:
        if str(th.get("id")) == str(active_id):
            th["messages"] = list(cur_msgs)
            th["last_analysis_context"] = cur_ctx
            th["last_map_layout"] = cur_layout
            if cur_msgs:
                th["updated_at"] = now_iso
                cur_t = str(th.get("title") or "").strip()
                if not cur_t or cur_t.lower() in ("nov pogovor", "new chat"):
                    first_u = next(
                        (str(m.get("content") or "") for m in cur_msgs if m.get("role") == "user"),
                        "",
                    )
                    if first_u:
                        th["title"] = auto_title_from_prompt(first_u)
            found = True
            break

    if not found and cur_msgs:
        first_u = next((str(m.get("content") or "") for m in cur_msgs if m.get("role") == "user"), "")
        new_th = create_chat_thread(first_u)
        new_th["id"] = str(active_id)
        new_th["messages"] = list(cur_msgs)
        new_th["last_analysis_context"] = cur_ctx
        new_th["last_map_layout"] = cur_layout
        threads.insert(0, new_th)

    # Persist only non-empty threads to disk/GitHub (keep empty draft in session only)
    st.session_state["ai_chat_threads"] = sort_chat_threads(threads)
    if username and sync_cloud:
        non_empty = [th for th in st.session_state["ai_chat_threads"] if th.get("messages")]
        if non_empty:
            saved = save_user_chat_threads(username, non_empty, sync=True, show_toast=False)
            # Keep active empty draft if active thread has no messages yet
            if not cur_msgs:
                active_draft = next(
                    (th for th in st.session_state["ai_chat_threads"] if str(th.get("id")) == str(active_id)),
                    None,
                )
                if active_draft is not None and not any(str(x.get("id")) == str(active_id) for x in saved):
                    saved = [active_draft] + saved
            st.session_state["ai_chat_threads"] = saved


def _bump_ws5_scroll_nonce() -> None:
    """Increment one-shot scroll nonce so Workspace 5 smoothly scrolls to the latest turn once."""
    st.session_state["_ws5_scroll_nonce"] = int(st.session_state.get("_ws5_scroll_nonce", 0)) + 1


def get_turn_expanded_state(
    expanded_map: dict[str, bool] | None,
    thread_id: str,
    turn_idx: int,
    total_turns: int,
    *,
    keep_expanded: int = KEEP_EXPANDED_TURNS,
) -> bool:
    """Return whether a given Q&A turn should render expanded (defaults: latest 2 True, older False)."""
    key = f"{thread_id}_{int(turn_idx)}"
    if isinstance(expanded_map, dict) and key in expanded_map:
        return bool(expanded_map[key])
    return int(turn_idx) >= max(0, int(total_turns) - int(keep_expanded))


def toggle_turn_expanded_state(
    expanded_map: dict[str, bool] | None,
    thread_id: str,
    turn_idx: int,
    total_turns: int,
    *,
    keep_expanded: int = KEEP_EXPANDED_TURNS,
) -> dict[str, bool]:
    """Return an updated copy of ``expanded_map`` with the specified turn manually toggled."""
    updated = dict(expanded_map or {})
    cur_val = get_turn_expanded_state(
        updated,
        thread_id,
        turn_idx,
        total_turns,
        keep_expanded=keep_expanded,
    )
    updated[f"{thread_id}_{int(turn_idx)}"] = not cur_val
    return updated


def _activate_ai_chat_thread(thread_id: str, username: str | None) -> None:
    """Switch active conversation to ``thread_id``, restoring in-session visuals instantaneously when cached."""
    _snapshot_active_thread_to_store(username, sync_cloud=False)
    threads: list[dict[str, Any]] = list(st.session_state.get("ai_chat_threads") or [])
    target = next((th for th in threads if str(th.get("id")) == str(thread_id)), None)
    if target is None:
        return

    rt_cache = st.session_state.get("_ai_thread_runtime_cache") or {}
    cached = rt_cache.get(str(thread_id)) or {}

    st.session_state["ai_active_thread_id"] = str(thread_id)
    st.session_state["ai_chat_messages"] = list(target.get("messages") or [])
    st.session_state["ai_chat_results"] = dict(cached.get("ai_chat_results") or {})
    st.session_state["tab6_ai_result"] = cached.get("tab6_ai_result")
    st.session_state["ai_last_analysis_context"] = (
        cached.get("ai_last_analysis_context")
        if cached.get("ai_last_analysis_context") is not None
        else target.get("last_analysis_context")
    )
    st.session_state["ai_last_map_layout"] = (
        cached.get("ai_last_map_layout")
        if cached.get("ai_last_map_layout") is not None
        else target.get("last_map_layout")
    )
    st.session_state["tab6_sent_to_carto"] = False
    st.session_state["ai_pending_chat_prompt"] = None
    st.session_state["ai_pending_rerun_turn"] = None
    st.session_state["ai_editing_turn_idx"] = None
    st.session_state["ai_show_all_turns"] = False
    if target.get("messages"):
        _bump_ws5_scroll_nonce()


def _start_new_ai_chat_thread(username: str | None) -> None:
    """Create and activate a fresh empty chat thread WITHOUT deleting the current conversation."""
    has_active_msgs = bool(st.session_state.get("ai_chat_messages"))
    _snapshot_active_thread_to_store(username, sync_cloud=bool(username and has_active_msgs))
    threads: list[dict[str, Any]] = list(st.session_state.get("ai_chat_threads") or [])
    # Reuse an existing empty draft at the top if present so clicking 'New chat' twice doesn't spam drafts
    existing_empty = next((th for th in threads if not th.get("messages")), None)
    if existing_empty is not None:
        _activate_ai_chat_thread(str(existing_empty["id"]), username)
        return
    fresh = create_chat_thread("")
    threads = [fresh] + threads
    st.session_state["ai_chat_threads"] = threads
    _activate_ai_chat_thread(str(fresh["id"]), username)


def _render_ai_chat_turn(
    turn: dict[str, Any],
    *,
    target_crs: str,
    lang: str,
    thread_id: str = "",
    total_turns: int = 1,
    is_expanded: bool = True,
    chat_results: dict[str, Any] | None = None,
) -> None:
    """Render a single AI Q&A turn with inline Edit, Resend, and manual Collapse/Expand controls."""
    t_idx = int(turn.get("turn_idx", 0))
    user_msg = turn.get("user_msg")
    user_msg_idx = turn.get("user_msg_idx")
    asst_msg = turn.get("assistant_msg")
    has_asst = isinstance(asst_msg, dict)

    if isinstance(user_msg, dict):
        user_text = str(user_msg.get("content") or "")
        with st.chat_message("user"):
            st.markdown(user_text)
            if user_msg_idx is not None:
                if has_asst:
                    _sp_u, col_edit, col_resend, col_tog = st.columns([4.6, 1.25, 1.25, 1.9], gap="small")
                else:
                    _sp_u, col_edit, col_resend = st.columns([6.4, 1.3, 1.3], gap="small")
                    col_tog = None
                with col_edit:
                    if st.button(
                        t("ai_turn_edit_btn", lang=lang),
                        key=f"edit_btn_{thread_id}_{t_idx}",
                        width="stretch",
                    ):
                        st.session_state["ai_editing_turn_idx"] = t_idx
                        st.rerun()
                with col_resend:
                    if st.button(
                        t("ai_turn_resend_btn", lang=lang),
                        key=f"resend_btn_{thread_id}_{t_idx}",
                        width="stretch",
                    ):
                        st.session_state["ai_editing_turn_idx"] = None
                        st.session_state["ai_pending_rerun_turn"] = {
                            "user_msg_idx": int(user_msg_idx),
                            "prompt": user_text,
                            "prev_result_id": asst_msg.get("result_id") if has_asst else None,
                            "prev_action": asst_msg.get("action") if has_asst else None,
                            "prev_replay_spec": asst_msg.get("replay_spec") if has_asst else None,
                        }
                        st.rerun()
                if col_tog is not None:
                    with col_tog:
                        tog_lbl = (
                            t("ai_turn_collapse_btn", lang=lang)
                            if is_expanded
                            else t("ai_turn_expand_btn", lang=lang)
                        )
                        if st.button(
                            tog_lbl,
                            key=f"tog_turn_btn_{thread_id}_{t_idx}",
                            width="stretch",
                        ):
                            cur_map = st.session_state.get("ws5_turn_expanded") or {}
                            st.session_state["ws5_turn_expanded"] = toggle_turn_expanded_state(
                                cur_map,
                                thread_id,
                                t_idx,
                                total_turns,
                            )
                            st.rerun()

                if st.session_state.get("ai_editing_turn_idx") == t_idx:
                    edited_val = st.text_area(
                        t("ai_turn_edit_label", lang=lang),
                        value=user_text,
                        key=f"edit_ta_{thread_id}_{t_idx}",
                        height=90,
                    )
                    ec_send, ec_cancel, _ec_sp = st.columns([2.2, 1.3, 4.5], gap="small")
                    with ec_send:
                        if st.button(
                            t("ai_turn_edit_send", lang=lang),
                            type="primary",
                            key=f"edit_submit_{thread_id}_{t_idx}",
                            width="stretch",
                        ):
                            clean_ed = str(edited_val or "").strip()
                            if clean_ed:
                                st.session_state["ai_editing_turn_idx"] = None
                                st.session_state["ai_pending_rerun_turn"] = {
                                    "user_msg_idx": int(user_msg_idx),
                                    "prompt": clean_ed,
                                }
                                st.rerun()
                    with ec_cancel:
                        if st.button(
                            t("ai_turn_edit_cancel", lang=lang),
                            key=f"edit_cancel_{thread_id}_{t_idx}",
                            width="stretch",
                        ):
                            st.session_state["ai_editing_turn_idx"] = None
                            st.rerun()

    if has_asst:
        if is_expanded:
            with st.chat_message("assistant"):
                res_id = asst_msg.get("result_id")
                has_live_visuals = bool(
                    res_id and isinstance((chat_results or {}).get(str(res_id)), dict)
                )
                is_gt_top = (
                    has_live_visuals
                    and str(asst_msg.get("action") or "").strip().lower() == "ground_truthing"
                )
                if is_gt_top:
                    _render_ai_chat_analysis_fragment(
                        result_id=str(res_id),
                        target_crs=target_crs,
                        lang=lang,
                    )
                st.markdown(str(asst_msg.get("content") or ""))
                used_m_badge = str(asst_msg.get("used_model") or "").strip()
                tier_badge = str(asst_msg.get("api_tier") or "").strip().lower()
                if used_m_badge:
                    if tier_badge == "paid":
                        tier_txt = "💳 Paid API (preklop)" if lang == "sl" else "💳 Paid API (failover)"
                        t_bg, t_fg = "#FEF3C7", "#92400E"
                    elif tier_badge == "free":
                        tier_txt = "🆓 Free API"
                        t_bg, t_fg = "#ECFDF5", "#065F46"
                    else:
                        tier_txt = "🖥️ Lokalno" if lang == "sl" else "🖥️ Local"
                        t_bg, t_fg = "#F1F5F9", "#334155"
                    st.markdown(
                        f'<div style="margin:2px 0 6px 0;"><span style="display:inline-block;background:{t_bg};color:{t_fg};'
                        f'font-size:11.5px;font-weight:600;padding:2px 9px;border-radius:999px;border:1px solid #E2E8F0;">'
                        f'⚡ {html.escape(used_m_badge)} · {html.escape(tier_txt)}</span></div>',
                        unsafe_allow_html=True,
                    )
                fb_chat = str(asst_msg.get("fallback_note") or "").strip()
                if tier_badge == "paid" and fb_chat:
                    for _dup_p in (
                        "Free API zaseden/kvota → uporabljen Paid API",
                        "Free API busy/quota → switched to Paid API",
                    ):
                        fb_chat = fb_chat.replace(_dup_p, "")
                    fb_chat = " · ".join(p.strip() for p in fb_chat.split("·") if p.strip())
                if fb_chat:
                    st.caption(f"ℹ️ {fb_chat}")
                if has_live_visuals and not is_gt_top:
                    _render_ai_chat_analysis_fragment(
                        result_id=str(res_id),
                        target_crs=target_crs,
                        lang=lang,
                    )
                elif (not has_live_visuals) and has_visual_plan(asst_msg):
                    with st.container(border=True):
                        rc_txt, rc_btn = st.columns([2.2, 1.35], vertical_alignment="center")
                        with rc_txt:
                            st.caption(t("ai_replay_saved_note", lang=lang))
                        with rc_btn:
                            _is_ephem_replay = (
                                str(asst_msg.get("action") or "") == "gnss_ephemeris_download"
                                or str((asst_msg.get("replay_spec") or {}).get("action") or "") == "gnss_ephemeris_download"
                            )
                            replay_clicked = st.button(
                                t("ai_ephem_replay_btn", lang=lang) if _is_ephem_replay else t("ai_replay_btn", lang=lang),
                                type="primary",
                                width="stretch",
                                key=f"ai_replay_no_llm_{thread_id}_{t_idx}",
                                help=t("ai_replay_btn_help", lang=lang),
                            )
                    if replay_clicked:
                        with st.spinner(t("ai_replay_spinner", lang=lang)):
                            try:
                                _rep_spec_raw = asst_msg.get("replay_spec") or {}
                                _rep_action = str(asst_msg.get("action") or _rep_spec_raw.get("action") or "").strip().lower()
                                if _rep_action == "generate_map":
                                    _t_layer_m = str(_rep_spec_raw.get("target_layer") or "latest_ai")
                                    _t_src_m = _resolve_ai_target_carto_layer(_t_layer_m, lang=lang)
                                    if _t_src_m is None:
                                        raise RuntimeError(t("ai_map_no_layer_clarify"))
                                    _sess_bbox_m = st.session_state.get("search_bbox_4326")
                                    if not _sess_bbox_m:
                                        _sess_bbox_m, _ = create_bbox_from_center(
                                            float(st.session_state.get("map_lat", 46.0569)),
                                            float(st.session_state.get("map_lon", 14.5058)),
                                            max(500.0, float(st.session_state.get("map_radius_m", 2000))),
                                        )
                                    _sess_poly_m = st.session_state.get("search_polygon_4326") or (
                                        st.session_state.get("custom_polygon_geojson")
                                        if st.session_state.get("aoi_mode") == "draw"
                                        else None
                                    )
                                    _eff_bb_m = list(_t_src_m.get("aoi_bbox_4326") or _sess_bbox_m or [])
                                    _eff_pl_m = (
                                        _t_src_m["aoi_polygon_4326"]
                                        if "aoi_polygon_4326" in _t_src_m
                                        else _sess_poly_m
                                    )
                                    _t_src_m = _materialize_carto_source(
                                        _t_src_m,
                                        eff_bbox=_eff_bb_m,
                                        active_polygon=_eff_pl_m,
                                        lang=lang,
                                    )
                                    _rep_cfg_m = apply_incremental_layout_overrides(
                                        None,
                                        _rep_spec_raw.get("layout_config"),
                                        reset_layout=True,
                                    )
                                    _rep_map_res = render_geodetic_map(
                                        _t_src_m,
                                        layout_config=_rep_cfg_m,
                                        custom_symbol_bytes=st.session_state.get("tab4_custom_symbol_bytes"),
                                        dpi=150,
                                        aoi_polygon_geojson=_eff_pl_m,
                                        aoi_bbox_4326=_eff_bb_m or None,
                                        aoi_legend_label=t("slippy_aoi_outline"),
                                        lang=lang,
                                    )
                                    _m_crs_r = str(_t_src_m.get("crs", target_crs))
                                    _m_stem_r = str(
                                        _rep_spec_raw.get("stem")
                                        or f"{_t_src_m.get('file_stem', 'AI_Map')}_{_m_crs_r.replace(':', '')}"
                                    )
                                    restored_out = {
                                        "kind": "carto_map",
                                        "crs": _m_crs_r,
                                        "stem": _m_stem_r,
                                        "layer_source_id": str(_rep_spec_raw.get("layer_source_id") or _t_src_m.get("id") or "tab6_ai"),
                                        "layout_config": _rep_cfg_m,
                                        "map_result": _rep_map_res,
                                        "tif_bytes": _t_src_m.get("tif_bytes"),
                                        "tif_filename": _t_src_m.get("tif_filename") or f"{_m_stem_r}.tif",
                                    }
                                else:
                                    restored_out = replay_visual_analysis_no_llm(
                                        asst_msg,
                                        user_prompt=user_text,
                                        lang=lang,
                                    )
                                new_res_key = str(
                                    res_id
                                    or f"ai_replay_{t_idx}_{datetime.now().strftime('%H%M%S')}"
                                )
                                res_store = dict(st.session_state.get("ai_chat_results") or {})
                                res_store[new_res_key] = restored_out
                                if len(res_store) > 6:
                                    oldest_k = next(iter(res_store))
                                    if oldest_k != new_res_key:
                                        res_store.pop(oldest_k, None)
                                st.session_state["ai_chat_results"] = res_store
                                st.session_state["tab6_ai_result"] = restored_out
                                st.session_state["tab6_sent_to_carto"] = False
                                if isinstance(restored_out.get("analysis_context"), dict):
                                    st.session_state["ai_last_analysis_context"] = restored_out["analysis_context"]
                                # Attach restored result_id to the exact assistant message while keeping content untouched
                                asst_msg["result_id"] = new_res_key
                                asst_idx = turn.get("asst_msg_idx")
                                cur_msgs_ref = st.session_state.get("ai_chat_messages")
                                if (
                                    isinstance(cur_msgs_ref, list)
                                    and isinstance(asst_idx, int)
                                    and 0 <= asst_idx < len(cur_msgs_ref)
                                ):
                                    cur_msgs_ref[asst_idx]["result_id"] = new_res_key
                                # Update 3-thread LRU runtime cache for this thread
                                rt_cache = dict(st.session_state.get("_ai_thread_runtime_cache") or {})
                                rt_cache[str(thread_id)] = {
                                    "ai_chat_results": dict(res_store),
                                    "ai_last_analysis_context": st.session_state.get("ai_last_analysis_context"),
                                    "ai_last_map_layout": st.session_state.get("ai_last_map_layout"),
                                    "tab6_ai_result": restored_out,
                                }
                                while len(rt_cache) > 3:
                                    oldest_tid = next(iter(rt_cache))
                                    if oldest_tid == str(thread_id):
                                        break
                                    rt_cache.pop(oldest_tid, None)
                                st.session_state["_ai_thread_runtime_cache"] = rt_cache
                                st.rerun()
                            except Exception as _rep_exc:
                                st.error(t("ai_replay_error", lang=lang, err=_rep_exc))
        else:
            collapsed_lbl = build_collapsed_turn_label(
                turn,
                chat_results=chat_results or {},
                lang=lang,
            )
            with st.chat_message("assistant"):
                st.caption(t("ai_turn_collapsed_card", lang=lang, summary=collapsed_lbl))


@st.fragment
def render_interactive_timelapse_panel(
    frames: list[dict[str, Any]],
    *,
    key_prefix: str,
    index_label: str = "NDVI",
    place_stem: str = "AOI",
    lang: str = "sl",
    default_fps: float = 1.5,
    duration_ms_override: int | None = None,
    show_mode_and_fps: bool = True,
    fixed_mode: str = "rgb",
    gif_cache: dict[Any, bytes] | None = None,
) -> None:
    """Reusable touch-friendly Visual Timelapse panel with 1-tap frame exclusion & sensor quick-filters.

    Wrapped in ``@st.fragment`` so toggling individual frames, quick-filter chips, layer mode,
    or FPS regenerates the GIF instantaneously in memory without reloading the page or jumping scroll.
    """
    if not frames:
        st.info(t("tl_need_two_frames", lang=lang))
        return

    n_total = len(frames)
    all_indices = list(range(n_total))

    # Build unique touch-friendly pill labels (YYYY-MM-DD · <sensor>)
    raw_labels = [format_timelapse_frame_pill_label(fr, idx=i) for i, fr in enumerate(frames)]
    label_counts: dict[str, int] = {}
    pill_labels: list[str] = []
    for lbl in raw_labels:
        cnt = label_counts.get(lbl, 0) + 1
        label_counts[lbl] = cnt
        pill_labels.append(lbl if cnt == 1 else f"{lbl} #{cnt}")
    label_to_idx = {lbl: i for i, lbl in enumerate(pill_labels)}

    # Fragment-scoped versioned selection state (avoids mutating an instantiated widget key!)
    sig_key = f"{key_prefix}__sig"
    ver_key = f"{key_prefix}__ver"
    sel_key = f"{key_prefix}__sel_idx"
    cur_sig = tuple(pill_labels)
    if st.session_state.get(sig_key) != cur_sig:
        st.session_state[sig_key] = cur_sig
        st.session_state[ver_key] = int(st.session_state.get(ver_key, 0)) + 1
        st.session_state[sel_key] = list(all_indices)

    cur_ver = int(st.session_state.get(ver_key, 0))
    cur_sel_idx = [i for i in (st.session_state.get(sel_key) or []) if 0 <= int(i) < n_total]

    # Optional Layer (RGB / Index) & Speed (FPS) controls
    tl_mode = str(fixed_mode or "rgb")
    sel_fps = float(default_fps)
    if show_mode_and_fps:
        tl_modes: list[str] = []
        if any(f.get("rgb_png_bytes") for f in frames):
            tl_modes.append("rgb")
        if any(f.get("index_png_bytes") for f in frames):
            tl_modes.append("index")
        if not tl_modes:
            tl_modes = [fixed_mode]
        tl_c1, tl_c2 = st.columns([1.0, 1.3], gap="small")
        with tl_c1:
            if len(tl_modes) > 1:
                tl_mode = _touch_selector(
                    t("ai_mf_layer_label", lang=lang),
                    options=tl_modes,
                    default=tl_modes[0],
                    format_func=lambda m: (
                        t("ai_mf_tl_rgb", lang=lang) if m == "rgb" else t("ai_mf_tl_idx", lang=lang)
                    ),
                    key=f"{key_prefix}_mode",
                    use_pills=True,
                )
            else:
                tl_mode = tl_modes[0]
        with tl_c2:
            fps_opts = [1.0, 1.5, 2.5]
            fps_lbls = {
                1.0: t("ai_mf_fps_slow", lang=lang),
                1.5: t("ai_mf_fps_norm", lang=lang),
                2.5: t("ai_mf_fps_fast", lang=lang),
            }
            sel_fps = float(
                _touch_selector(
                    t("ai_mf_fps_label", lang=lang),
                    options=fps_opts,
                    default=default_fps if default_fps in fps_opts else 1.5,
                    format_func=lambda v: fps_lbls[v],
                    key=f"{key_prefix}_fps",
                    use_pills=True,
                )
            )

    # Quick-filter action chips (All / Reliable only / Per-sensor exclude when >1 sensor family)
    has_unreliable = any(fr.get("analysis_reliable") is False for fr in frames)
    sensor_groups_order: list[str] = []
    for fr in frames:
        sg = classify_frame_sensor_group(fr)
        if sg not in sensor_groups_order:
            sensor_groups_order.append(sg)
    multi_sensor_groups = [sg for sg in sensor_groups_order if sg != "Other"] if len(sensor_groups_order) > 1 else []

    quick_actions: list[tuple[str, str, list[int]]] = [
        ("all", t("tl_btn_all_frames", lang=lang), list(all_indices)),
    ]
    if has_unreliable:
        rel_idx = [i for i, fr in enumerate(frames) if fr.get("analysis_reliable") is not False]
        quick_actions.append(("rel", t("tl_btn_reliable_only", lang=lang), rel_idx))
    for sg in multi_sensor_groups[:3]:
        kept_idx = [i for i, fr in enumerate(frames) if classify_frame_sensor_group(fr) != sg]
        if kept_idx:
            quick_actions.append((f"no_{sg}", t("tl_btn_exclude_sensor", lang=lang, sensor=sg), kept_idx))

    if len(quick_actions) > 1 or len(cur_sel_idx) < n_total:
        q_cols = st.columns(len(quick_actions), gap="small")
        for qc, (act_id, act_lbl, target_idx) in zip(q_cols, quick_actions):
            with qc:
                if st.button(act_lbl, width="stretch", key=f"{key_prefix}_qf_{act_id}_v{cur_ver}"):
                    st.session_state[sel_key] = list(target_idx)
                    st.session_state[ver_key] = cur_ver + 1
                    st.rerun(scope="fragment")

    # Individual touch-friendly multi-select frame pills
    default_labels = [pill_labels[i] for i in cur_sel_idx]
    selected_labels = st.pills(
        f"{t('tl_filter_header', lang=lang)} **{t('tl_filter_count', lang=lang, sel=len(cur_sel_idx), total=n_total)}**",
        options=pill_labels,
        default=default_labels,
        selection_mode="multi",
        key=f"{key_prefix}_pills_v{cur_ver}",
    )
    if selected_labels is None:
        selected_labels = []
    chosen_indices = sorted(
        {label_to_idx[lbl] for lbl in selected_labels if lbl in label_to_idx}
    )
    st.session_state[sel_key] = chosen_indices

    filtered_frames = filter_timelapse_frames(frames, included_indices=chosen_indices)
    if len(filtered_frames) == 0:
        st.info(t("tl_need_two_frames", lang=lang))
        return

    cache_store = gif_cache if isinstance(gif_cache, dict) else st.session_state.setdefault("_tl_panel_gif_cache", {})
    cache_k = (key_prefix, tl_mode, float(sel_fps), duration_ms_override, tuple(chosen_indices))

    if len(filtered_frames) == 1:
        _, single_png = rebuild_timelapse_gif_from_frames(
            filtered_frames,
            mode=tl_mode,
            fps=sel_fps,
            duration_ms=duration_ms_override,
        )
        if single_png:
            b64_s = base64.b64encode(single_png).decode("ascii")
            st.markdown(
                f'<img src="data:image/png;base64,{b64_s}" alt="Timelapse Frame" '
                f'style="max-height:450px;max-width:100%;width:auto;height:auto;'
                f'display:block;margin:6px auto 10px auto;border-radius:10px;'
                f'box-shadow:0 2px 10px rgba(0,0,0,0.12);" />',
                unsafe_allow_html=True,
            )
        st.caption(f"ℹ️ {t('tl_single_frame_note', lang=lang)}")
        return

    gif_bytes_show = cache_store.get(cache_k)
    if gif_bytes_show is None:
        if st.button(
            "🎞️ Generiraj Timelapse GIF" if lang == "sl" else "🎞️ Generate Timelapse GIF",
            type="primary",
            width="stretch",
            key=f"{key_prefix}_btn_gen_gif_{tl_mode}_{len(filtered_frames)}_{sel_fps}",
        ):
            with st.spinner("Sestavljam Timelapse GIF..." if lang == "sl" else "Building Timelapse GIF..."):
                gif_bytes_show, _ = rebuild_timelapse_gif_from_frames(
                    filtered_frames,
                    mode=tl_mode,
                    fps=sel_fps,
                    duration_ms=duration_ms_override,
                )
                if gif_bytes_show:
                    cache_store[cache_k] = gif_bytes_show
                    if len(cache_store) > 12:
                        cache_store.pop(next(iter(cache_store)), None)
        else:
            st.caption(
                f"ℹ️ Pripravljenih je {len(filtered_frames)} časovnih presekov — kliknite zgornji gumb za takojšnjo izdelavo animiranega GIF-a (< 2 s)."
                if lang == "sl"
                else f"ℹ️ {len(filtered_frames)} chronological frames ready — click above to compile the animated GIF on demand (< 2 s)."
            )

    if gif_bytes_show:
        gif_b64 = base64.b64encode(gif_bytes_show).decode("ascii")
        st.markdown(
            f'<img src="data:image/gif;base64,{gif_b64}" alt="Timelapse GIF" '
            f'style="max-height:450px;max-width:100%;width:auto;height:auto;'
            f'display:block;margin:6px auto 12px auto;border-radius:10px;'
            f'box-shadow:0 2px 10px rgba(0,0,0,0.12);" />',
            unsafe_allow_html=True,
        )
        gif_tag = "RGB" if tl_mode == "rgb" else str(index_label or "INDEX")
        safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", str(place_stem or "AOI")).strip("_")[:40] or "AOI"
        gif_fname = f"timelapse_{gif_tag}_{safe_stem}_{len(filtered_frames)}_frames.gif"
        st.download_button(
            label=t("ai_mf_dl_gif", lang=lang),
            data=gif_bytes_show,
            file_name=gif_fname,
            mime="image/gif",
            width="stretch",
            key=f"{key_prefix}_dl_gif_{tl_mode}_{len(filtered_frames)}_{sel_fps}",
        )


def format_ts_delta_kpi(
    idx_label: str,
    ts_df: pd.DataFrame | None,
    change_summary: dict[str, Any] | None = None,
    *,
    lang: str = "sl",
) -> tuple[str, str, str | None]:
    """Return ``(card_label, main_value_str, sub_delta_str)`` for the 4th time-series KPI card.

    Uses the exact time-series difference ``ts_delta = round(ts_end_val - ts_start_val, 4)``
    over reliable observations first so the KPI card ALWAYS matches the AI narrative summary
    table identically (no conflicting ``Δ`` numbers!), with ``Povp.: <mean>`` / ``Mean: <mean>``
    as a neutral sub-label. If only a single date exists, labels the card ``Povprečje <INDEX>``.
    """
    cs = change_summary if isinstance(change_summary, dict) else {}
    rel_df = ts_df
    if isinstance(ts_df, pd.DataFrame) and not ts_df.empty and "analysis_reliable" in ts_df.columns:
        rel_sub = ts_df.loc[ts_df["analysis_reliable"].astype(bool)].reset_index(drop=True)
        if len(rel_sub) >= 2:
            rel_df = rel_sub

    mean_val: float | None = None
    delta_val: float | None = None
    if isinstance(rel_df, pd.DataFrame) and not rel_df.empty and "mean" in rel_df.columns:
        vals = pd.to_numeric(rel_df["mean"], errors="coerce").dropna()
        if not vals.empty:
            mean_val = float(vals.mean())
        if len(vals) >= 2:
            ts_start = round(float(vals.iloc[0]), 4)
            ts_end = round(float(vals.iloc[-1]), 4)
            delta_val = round(ts_end - ts_start, 4)

    if delta_val is None:
        if cs.get("delta_mean") is not None:
            delta_val = float(cs["delta_mean"])
        elif cs.get("mean") is not None:
            delta_val = float(cs["mean"])

    if delta_val is not None:
        sub_lbl = (
            f"{'Povp.' if lang == 'sl' else 'Mean'}: {mean_val:.3f}"
            if mean_val is not None
            else None
        )
        return f"Δ {idx_label}", f"{delta_val:+.3f}", sub_lbl

    avg_lbl = f"{'Povprečje' if lang == 'sl' else 'Mean'} {idx_label}"
    avg_val = f"{mean_val:.3f}" if mean_val is not None else "—"
    return avg_lbl, avg_val, None


def _build_ground_truthing_folium_map(
    gt_res: dict[str, Any],
    *,
    basemap_mode: str = "satellite",
    lang: str = "sl",
) -> folium.Map:
    """Compact Folium Ground-Truthing map with collapsed 3-basemap LayerControl, S2 RGB, WorldCover, and FOV cone."""
    from folium.plugins import Fullscreen, MousePosition

    lat_v = float(gt_res.get("lat", 46.0569))
    lon_v = float(gt_res.get("lon", 14.5058))
    fmap = _create_base_folium_map(
        center_lat=lat_v,
        center_lon=lon_v,
        zoom_start=16,
        basemap_key=basemap_mode,
    )
    Fullscreen(
        position="topleft",
        title="Celozaslonski način" if lang == "sl" else "Fullscreen",
        title_cancel="Izhod iz celozaslonskega načina" if lang == "sl" else "Exit Fullscreen",
        force_separate_button=True,
    ).add_to(fmap)
    MousePosition(
        position="bottomleft",
        separator=" | ",
        lng_first=False,
        num_digits=5,
        prefix="WGS84:",
    ).add_to(fmap)

    gt_m = gt_res.get("satellite_metrics") or {}
    s2_dt = str(gt_m.get("s2_date") or "").strip()
    s2_uri = gt_res.get("s2_rgb_overlay_uri")
    s2_bnds = gt_res.get("s2_rgb_bounds")
    if s2_uri and s2_bnds:
        s2_lbl = (
            f"🛰️ Sentinel-2 RGB ({s2_dt})" if s2_dt else "🛰️ Sentinel-2 RGB (10 m)"
        )
        folium.raster_layers.ImageOverlay(
            image=s2_uri,
            bounds=s2_bnds,
            name=s2_lbl,
            opacity=0.88,
            interactive=False,
            show=True,
            zindex=12,
        ).add_to(fmap)

    wc_uri = gt_res.get("wc_overlay_uri")
    wc_bnds = gt_res.get("wc_bounds")
    if wc_uri and wc_bnds:
        wc_layer_lbl = (
            "🌍 ESA WorldCover 10 m (raba tal)"
            if lang == "sl"
            else "🌍 ESA WorldCover 10 m (land cover)"
        )
        folium.raster_layers.ImageOverlay(
            image=wc_uri,
            bounds=wc_bnds,
            name=wc_layer_lbl,
            opacity=0.68,
            interactive=False,
            show=False,
            zindex=16,
        ).add_to(fmap)

    gt_ex = gt_res.get("exif") or {}
    heading_deg = gt_res.get("heading_deg")
    if heading_deg is None:
        heading_deg = gt_ex.get("heading_deg")
    if heading_deg is not None:
        try:
            az_f = float(heading_deg) % 360.0
            metric_crs_gt = str(gt_res.get("crs") or (CRS_D96TM if is_in_slovenia(lat_v, lon_v) else get_auto_utm_epsg(lat_v, lon_v)))
            px, py = transform_coords(lon_v, lat_v, 4326, metric_crs_gt)

            def _offset_wgs(dist_m: float, brg_deg: float) -> list[float]:
                rad = math.radians(brg_deg)
                nx = float(px) + dist_m * math.sin(rad)
                ny = float(py) + dist_m * math.cos(rad)
                o_lon, o_lat = transform_coords(nx, ny, metric_crs_gt, 4326)
                return [float(o_lat), float(o_lon)]

            cone_pts: list[list[float]] = [[lat_v, lon_v]]
            for step_a in range(-28, 29, 7):
                cone_pts.append(_offset_wgs(175.0, az_f + float(step_a)))
            cone_pts.append([lat_v, lon_v])

            tip_pt = _offset_wgs(210.0, az_f)
            tip_x, tip_y = transform_coords(tip_pt[1], tip_pt[0], 4326, metric_crs_gt)

            def _wing_wgs(back_brg_deg: float) -> list[float]:
                rad = math.radians(back_brg_deg)
                wx = float(tip_x) + 32.0 * math.sin(rad)
                wy = float(tip_y) + 32.0 * math.cos(rad)
                w_lon, w_lat = transform_coords(wx, wy, metric_crs_gt, 4326)
                return [float(w_lat), float(w_lon)]

            wing_l = _wing_wgs(az_f + 150.0)
            wing_r = _wing_wgs(az_f - 150.0)

            fov_fg = folium.FeatureGroup(
                name=t("ai_gt_map_fov_layer", lang=lang, az=az_f),
                show=True,
            )
            folium.Polygon(
                locations=cone_pts,
                color="#0284C7",
                weight=1.5,
                fill=True,
                fill_color="#38BDF8",
                fill_opacity=0.28,
                interactive=False,
            ).add_to(fov_fg)
            folium.PolyLine(
                locations=[[lat_v, lon_v], tip_pt],
                color="#0284C7",
                weight=3,
                interactive=False,
            ).add_to(fov_fg)
            folium.PolyLine(
                locations=[wing_l, tip_pt, wing_r],
                color="#0284C7",
                weight=3,
                interactive=False,
            ).add_to(fov_fg)
            fov_fg.add_to(fmap)
        except Exception:
            pass

    d96_e = gt_ex.get("d96_e")
    d96_n = gt_ex.get("d96_n")
    if d96_e is None or d96_n is None:
        try:
            te, tn = transform_coords(lon_v, lat_v, 4326, 3794)
            d96_e, d96_n = round(float(te), 1), round(float(tn), 1)
        except Exception:
            d96_e, d96_n = None, None
    d96_line = f"<br/>D96/TM: E {d96_e:,.1f} m, N {d96_n:,.1f} m" if (d96_e is not None and d96_n is not None) else ""
    ndvi_v = gt_m.get("ndvi_pt")
    ndvi_line = f"{float(ndvi_v):+.3f}" if ndvi_v is not None else "—"
    dem_h_v = gt_m.get("dem_elevation_m")
    dem_sl_v = gt_m.get("dem_slope_deg")
    dem_line = f"{float(dem_h_v):.0f} m ({float(dem_sl_v):.1f}°)" if (dem_h_v is not None and dem_sl_v is not None) else "—"
    az_line = f"<br/>Azimut: {float(heading_deg):.0f}°" if heading_deg is not None else ""
    popup_html = (
        f"<div style='font-size:12.5px;line-height:1.45;min-width:210px;'>"
        f"<b>{html.escape(t('ai_gt_map_photo_marker', lang=lang))}</b><br/>"
        f"WGS84: {lat_v:.5f}°, {lon_v:.5f}°{d96_line}{az_line}<br/>"
        f"WorldCover: <b>{html.escape(str(gt_m.get('worldcover_label') or '—'))}</b><br/>"
        f"NDVI: <b>{html.escape(ndvi_line)}</b> · DEM: {html.escape(dem_line)}"
        f"</div>"
    )
    marker_fg = folium.FeatureGroup(name=t("ai_gt_map_photo_marker", lang=lang), show=True)
    folium.Marker(
        location=[lat_v, lon_v],
        popup=folium.Popup(popup_html, max_width=290),
        tooltip=t("ai_gt_map_photo_marker", lang=lang),
        icon=folium.Icon(color="cadetblue", icon="camera", prefix="fa"),
    ).add_to(marker_fg)
    marker_fg.add_to(fmap)

    folium.LayerControl(position="topright", collapsed=True).add_to(fmap)
    return fmap


@st.fragment
def _render_ai_chat_analysis_fragment(
    *,
    result_id: str,
    target_crs: str,
    lang: str,
) -> None:
    """Fragment za prikaz rezultatov satelitske/geodetske analize ali izrisane 300 DPI karte znotraj klepeta AI agenta.

    Podpira vseh 10 zmožnosti aplikacije + neposredno generiranje 300 DPI geodetskih kart (QGIS-slog).
    Zemljevidi se izrišejo prek ``components.html`` brez dvosmernega ``st_folium`` povratnega klica,
    da drsenje strani nikoli ne skače.
    """
    results_store: dict[str, Any] = st.session_state.get("ai_chat_results") or {}
    ai_res_show: dict[str, Any] | None = results_store.get(result_id)
    if not isinstance(ai_res_show, dict):
        return

    # --- Direct AI Chat Cartographic Map Result (Inline 150 DPI Preview + 300 DPI PNG/PDF + WS3 Layout Handoff) ---
    if ai_res_show.get("kind") == "carto_map" and isinstance(ai_res_show.get("map_result"), dict):
        m_res = ai_res_show["map_result"]
        m_cfg = ai_res_show.get("layout_config") or {}
        m_crs = str(ai_res_show.get("crs", target_crs))
        m_stem = str(ai_res_show.get("stem") or "AI_Geodetic_Map")
        fmt_lbl = t(CARTO_FORMAT_I18N.get(str(m_cfg.get("paper_format", "A4_LANDSCAPE")), "carto_fmt_a4_land"))
        theme_lbl = t(CARTO_THEME_I18N.get(str(m_cfg.get("theme", "classic_light")), "carto_theme_classic"))
        frame_lbl = t(CARTO_FRAME_STYLE_I18N.get(str(m_cfg.get("frame_style", "simple_thin")), "carto_fstyle_simple"))
        north_lbl = t(CARTO_NORTH_STYLE_I18N.get(str(m_cfg.get("north_style", "classic_compass")), "carto_nstyle_classic"))
        scale_str = format_metric_number(int(m_res.get("scale_denom", 10000)))

        # Crisp 150 DPI preview image
        st.image(m_res["png_preview_bytes"], width="stretch")

        # Compact metadata pills (cartographic teal & slate, zero purple)
        pills_html = (
            f'<div style="display:flex;flex-wrap:wrap;gap:6px;margin:4px 0 10px 0;">'
            f'<span style="background:#F0FDFA;color:#0F766E;border:1px solid #99F6E4;border-radius:999px;padding:3px 10px;font-size:12px;font-weight:600;">📏 {t("ai_map_pill_scale")}: M ≈ 1 : {scale_str}</span>'
            f'<span style="background:#F8FAFC;color:#0F172A;border:1px solid #CBD5E1;border-radius:999px;padding:3px 10px;font-size:12px;font-weight:600;">📄 {t("ai_map_pill_format")}: {fmt_lbl}</span>'
            f'<span style="background:#F8FAFC;color:#0F172A;border:1px solid #CBD5E1;border-radius:999px;padding:3px 10px;font-size:12px;font-weight:600;">📐 {t("ai_plan_crs")}: {m_crs}</span>'
            f'<span style="background:#F8FAFC;color:#0F172A;border:1px solid #CBD5E1;border-radius:999px;padding:3px 10px;font-size:12px;font-weight:600;">🎨 {t("ai_map_pill_theme")}: {theme_lbl}</span>'
            f'<span style="background:#F8FAFC;color:#0F172A;border:1px solid #CBD5E1;border-radius:999px;padding:3px 10px;font-size:12px;font-weight:600;">🖼️ {frame_lbl}</span>'
            f'<span style="background:#F8FAFC;color:#0F172A;border:1px solid #CBD5E1;border-radius:999px;padding:3px 10px;font-size:12px;font-weight:600;">🧭 {north_lbl}</span>'
            f'</div>'
        )
        st.markdown(pills_html, unsafe_allow_html=True)

        # 3 side-by-side action buttons: 300 DPI PNG, 300 DPI PDF, Open in Cartography Layout Editor
        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            st.download_button(
                label=t("ai_map_btn_png"),
                data=m_res["png_hires_bytes"],
                file_name=f"{m_stem}_300dpi.png",
                mime="image/png",
                width="stretch",
                key=f"ai_map_dl_png_{result_id}",
            )
        with mc2:
            st.download_button(
                label=t("ai_map_btn_pdf"),
                data=m_res["pdf_bytes"],
                file_name=f"{m_stem}_300dpi.pdf",
                mime="application/pdf",
                width="stretch",
                key=f"ai_map_dl_pdf_{result_id}",
            )
        with mc3:
            if st.button(
                t("ai_map_btn_edit_ws4"),
                type="primary",
                width="stretch",
                key=f"ai_map_edit_ws4_{result_id}",
            ):
                src_id = str(ai_res_show.get("layer_source_id") or "tab6_ai")
                st.session_state["tab4_pending_source_select"] = src_id
                st.session_state["tab4_pending_layout_overrides"] = dict(m_cfg)
                st.session_state["tab4_layout_config"] = dict(m_cfg)
                st.session_state["tab4_carto_result"] = m_res
                st.session_state["karto_png_bytes"] = m_res["png_hires_bytes"]
                st.session_state["karto_pdf_bytes"] = m_res["pdf_bytes"]
                st.session_state["tab4_carto_meta"] = {
                    "crs": m_crs,
                    "stem": m_stem,
                    "tif_bytes": ai_res_show.get("tif_bytes"),
                    "tif_filename": ai_res_show.get("tif_filename") or f"{m_stem}.tif",
                }
                st.session_state["pending_workspace"] = "ws_geo"
                st.rerun(scope="app")
        return

    if not ai_res_show.get("plan"):
        return

    pl = ai_res_show["plan"]
    ai_crs_show = str(ai_res_show.get("crs", target_crs))
    ai_kind_show = str(ai_res_show.get("kind", ""))
    eng_lbl = (
        f"Gemini ({pl.get('gemini_model', DEFAULT_GEMINI_MODEL)})"
        if pl.get("parser_engine") == "gemini"
        else t("ai_plan_engine_local")
    )
    fb_note = pl.get("fallback_note_en" if lang == "en" else "fallback_note_sl") or ""
    _actual_s_pills = list(ai_res_show.get("actual_sensors") or [])
    _actual_d1 = str(ai_res_show.get("actual_start_date") or "").strip()
    _actual_d2 = str(ai_res_show.get("actual_end_date") or "").strip()
    _actual_res_m = int(ai_res_show.get("actual_resolution_m") or pl.get("resolution_m", 10))
    if ai_kind_show == "ground_truthing":
        period_txt = str((ai_res_show.get("satellite_metrics") or {}).get("s2_date") or pl.get("event_date") or "Sentinel-2 L2A")
    elif _actual_d1 and _actual_d2 and not (pl["task_type"].startswith("disaster_") or pl["task_type"] in ("gnss_plan", "terrain_dem")):
        period_txt = f"{_actual_d1} → {_actual_d2}"
    else:
        period_txt = (
            pl["event_date"]
            if pl["task_type"].startswith("disaster_") or pl["task_type"] == "gnss_plan"
            else ("Copernicus GLO-30" if pl["task_type"] == "terrain_dem" else f"{pl['start_date']} → {pl['end_date']}")
        )
    f_mode_show = str(pl.get("fusion_mode") or "single")
    fusion_badge_map = {
        "temporal_landsat_s2": t("ai_fusion_badge_temporal", lang=lang),
        "synergy_sar_optical": t("ai_fusion_badge_sar_opt", lang=lang),
        "synergy_optical_thermal": t("ai_fusion_badge_opt_thm", lang=lang),
        "synergy_optical_dem": t("ai_fusion_badge_opt_dem", lang=lang),
    }
    fusion_badge_txt = fusion_badge_map.get(f_mode_show, "")
    if ai_kind_show == "ground_truthing":
        ai_sensor_short = "Sentinel-2 + ESA WorldCover + DEM"
        _gt_src = str(ai_res_show.get("coord_source") or "exif")
        if _gt_src == "exif":
            fusion_badge_txt = "📸 EXIF GPS"
        elif _gt_src == "prompt":
            fusion_badge_txt = "📍 Koordinate iz poziva" if lang == "sl" else "📍 Prompt coordinates"
        else:
            fusion_badge_txt = "🗺️ Aktivna točka z zemljevida" if lang == "sl" else "🗺️ Active map point"
    elif ai_kind_show == "gnss_plan":
        _g_res_card = ai_res_show.get("gnss_result") or {}
        _g_consts_pill = list(_g_res_card.get("constellations") or GNSS_CONSTELLATIONS)
        ai_sensor_short = " + ".join(_g_consts_pill) if _g_consts_pill else "GPS + GLONASS + Galileo + BeiDou"
        _g_os_c = _g_res_card.get("open_sky_info") if isinstance(_g_res_card.get("open_sky_info"), dict) else {}
        _g_s2_c = _g_res_card.get("s2_info") if isinstance(_g_res_card.get("s2_info"), dict) else {}
        _g_cd_c = _g_res_card.get("change_detection") or _g_s2_c.get("change_detection")
        _g_lc_badge = str(
            (_g_cd_c.get("model_caption_sl" if lang == "sl" else "model_caption_en") if isinstance(_g_cd_c, dict) else None)
            or _g_os_c.get("landcover_source")
            or _g_s2_c.get("landcover_source")
            or "OSM stavbe & drevesa (5 m) + ESA WorldCover 10 m + Copernicus DEM"
        ).strip()
        fusion_badge_txt = f"🛰️ {_g_lc_badge}" if _g_lc_badge.lower().startswith(("model ovir", "obstacle model")) else (
            f"🛰️ Ovire: {_g_lc_badge}"
            if lang == "sl"
            else f"🛰️ Obstructions: {_g_lc_badge}"
        )
    elif _actual_s_pills:
        ai_sensor_short = " + ".join(_actual_s_pills)
    elif ai_kind_show == "terrain_dem":
        ai_sensor_short = "Copernicus DEM 30 m"
    elif f_mode_show == "temporal_landsat_s2":
        ai_sensor_short = "Landsat + Sentinel-2"
    elif f_mode_show == "synergy_sar_optical":
        ai_sensor_short = "Sentinel-1 SAR + Sentinel-2"
    elif f_mode_show == "synergy_optical_thermal":
        ai_sensor_short = "Sentinel-2 + Landsat Thermal"
    elif f_mode_show == "synergy_optical_dem":
        ai_sensor_short = f"{SENSOR_META.get(pl['sensor'], SENSOR_META[SENSOR_S2])['short_name']} + DEM"
    else:
        ai_sensor_short = SENSOR_META.get(pl["sensor"], SENSOR_META[SENSOR_S2])["short_name"]

    fusion_pill_html = (
        f'<span style="background:#FFFBEB;color:#B45309;border:1px solid #FCD34D;border-radius:999px;padding:3px 10px;font-size:12px;font-weight:700;">{fusion_badge_txt}</span>'
        if fusion_badge_txt
        else ""
    )

    gee_pill_html = (
        f'<span style="background:#ECFDF5;color:#047857;border:1px solid #6EE7B7;border-radius:999px;padding:3px 10px;font-size:12px;font-weight:700;">{t("gee_ai_badge", lang=lang)}</span>'
        if ai_res_show.get("engine") == "gee"
        else ""
    )

    # 1. Compact Geodetic Plan Pills (cartographic teal & slate, zero purple)
    _place_chip_txt = (
        f'{ai_res_show.get("resolved_place", pl["place_name"])}'
        if ai_kind_show in ("gnss_plan", "ground_truthing")
        else f'{ai_res_show.get("resolved_place", pl["place_name"])} ({pl["radius_m"]} m)'
    )
    _eng_chip_html = (
        ""
        if ai_kind_show == "gnss_plan"
        else f'<span style="background:#FFFFFF;color:#475569;border:1px solid #CBD5E1;border-radius:999px;padding:3px 10px;font-size:11.5px;">{eng_lbl}</span>'
    )
    plan_pills_html = (
        f'<div style="display:flex;flex-wrap:wrap;gap:6px;margin:6px 0 10px 0;">'
        f"{gee_pill_html}"
        f"{fusion_pill_html}"
        f'<span style="background:#F0FDFA;color:#0F766E;border:1px solid #99F6E4;border-radius:999px;padding:3px 10px;font-size:12px;font-weight:600;">📍 {t("ai_plan_place")}: {_place_chip_txt}</span>'
        f'<span style="background:#F8FAFC;color:#0F172A;border:1px solid #CBD5E1;border-radius:999px;padding:3px 10px;font-size:12px;font-weight:600;">🛰️ {t("ai_plan_sensor")}: {ai_sensor_short}</span>'
        f'<span style="background:#F8FAFC;color:#0F172A;border:1px solid #CBD5E1;border-radius:999px;padding:3px 10px;font-size:12px;font-weight:600;">📅 {t("ai_plan_period")}: {period_txt}</span>'
        f'<span style="background:#F8FAFC;color:#0F172A;border:1px solid #CBD5E1;border-radius:999px;padding:3px 10px;font-size:12px;font-weight:600;">📐 {t("ai_plan_crs")}: {ai_crs_show} · {_actual_res_m} m</span>'
        f"{_eng_chip_html}"
        f'</div>'
    )
    st.markdown(plan_pills_html, unsafe_allow_html=True)
    if ai_res_show.get("gee_fallback_note"):
        st.caption(f"🌍 {ai_res_show['gee_fallback_note']}")

    basemap_now = str(st.session_state.get("map_basemap", "satellite"))

    # 2. Task-specific KPI Row + Static-HTML Interactive Leaflet Map (or Plotly Chart)
    if ai_kind_show == "disaster":
        d_obj = ai_res_show["disaster_result"]
        d_sum = d_obj["summary"]
        dt_k = str(d_obj["disaster_type"])
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(t("dis_kpi_dates"), f"{d_obj['date_pre']} → {d_obj['date_event']}")
        m2.metric(
            t("dis_kpi_affected_ha"),
            f"{d_sum['affected_area_ha']:,.2f} ha",
            delta=f"{d_sum['affected_area_km2']:.3f} km²",
            delta_color="off",
        )
        m3.metric(t("dis_kpi_affected_pct"), f"{d_sum['affected_pct']:.2f} %")
        m4.metric(t("ai_plan_crs"), ai_crs_show)

        ai_op_d = st.slider(
            t("opacity_layer_label"),
            0,
            100,
            85,
            5,
            key=f"ai_chat_dis_op_{result_id}",
        )
        lbl_k_ai = "en" if lang == "en" else "sl"
        sw_ai = [
            (str(sp[lbl_k_ai]), str(sp["hex"]))
            for sp in get_class_specs(dt_k)
            if sp["affected"] or (dt_k == DISASTER_FLOOD and sp["code"] == 1)
        ]
        st.markdown(
            build_horizontal_colorbar_html(
                "Greys",
                0.0,
                1.0,
                label=t(DISASTER_TYPE_I18N[dt_k]),
                discrete_items=sw_ai,
            ),
            unsafe_allow_html=True,
        )

        # Ensure BOTH toggleable Satellite Scene layer AND Disaster Mask layer are present
        overlay_layers: list[dict[str, Any]] = []
        sat_uri = ai_res_show.get("sat_overlay_uri") or d_obj.get("overlay_uri_post")
        sat_bnds = ai_res_show.get("sat_overlay_bounds") or d_obj.get("overlay_bounds_post")
        if sat_uri and sat_bnds:
            sat_lbl = (
                t("ai_layer_sat_sar", date=str(d_obj["date_event"]))
                if dt_k == DISASTER_FLOOD
                else f"🛰️ {ai_sensor_short} RGB ({d_obj['date_event']})"
            )
            overlay_layers.append(
                {
                    "name": sat_lbl,
                    "image": sat_uri,
                    "bounds": sat_bnds,
                    "opacity": 1.0,
                    "show": True,
                    "zindex": 12,
                }
            )

        mask_uri = ai_res_show.get("analysis_overlay_uri")
        mask_bnds = ai_res_show.get("analysis_overlay_bounds")
        if not (mask_uri and mask_bnds):
            mask_uri, mask_bnds = raster_to_map_overlay_png(
                d_obj["class_da"],
                src_epsg=ai_crs_show,
                is_rgb=False,
                discrete_rgba_map=build_slippy_rgba_map(dt_k),
            )
            ai_res_show["analysis_overlay_uri"] = mask_uri
            ai_res_show["analysis_overlay_bounds"] = mask_bnds

        mask_lbl_key = (
            "ai_layer_flood_mask"
            if dt_k == DISASTER_FLOOD
            else ("ai_layer_fire_mask" if dt_k == DISASTER_WILDFIRE else "ai_layer_forest_mask")
        )
        overlay_layers.append(
            {
                "name": t(mask_lbl_key),
                "image": mask_uri,
                "bounds": mask_bnds,
                "opacity": float(ai_op_d) / 100.0,
                "show": True,
                "zindex": 18,
            }
        )
        for ex_l in ai_res_show.get("extra_overlay_layers") or []:
            if ex_l.get("image") and ex_l.get("bounds"):
                overlay_layers.append(
                    {
                        "name": str(ex_l.get("name") or ex_l.get("code") or "Synergy"),
                        "image": ex_l["image"],
                        "bounds": ex_l["bounds"],
                        "opacity": 0.9,
                        "show": False,
                        "zindex": 14,
                    }
                )

        slippy_ai = build_satellite_slippy_map(
            center_lat=float(ai_res_show["lat"]),
            center_lon=float(ai_res_show["lon"]),
            zoom=None,
            basemap_mode=basemap_now,
            overlay_layers=overlay_layers,
            aoi_bbox_4326=ai_res_show["bbox_4326"],
            aoi_outline_label=t("slippy_aoi_outline"),
            lang=lang,
        )
        components.html(slippy_ai.get_root().render(), height=475, scrolling=False)
        st.caption(t("ai_layer_toggle_hint"))

    elif ai_kind_show == "spectral_index":
        _g_idx_ai = ai_res_show.get("gee_tile_res")
        if isinstance(_g_idx_ai, dict) and _g_idx_ai.get("tile_url"):
            _render_gee_index_result_view(
                _g_idx_ai,
                center_lat=float(ai_res_show["lat"]),
                center_lon=float(ai_res_show["lon"]),
                aoi_polygon_4326=None,
                key_prefix=f"ai_{result_id}",
                lang=lang,
                embed_html=True,
            )
        else:
            st_ai = ai_res_show["stats"]
            idx_n = str(pl["index_name"])
            is_sar_ai = pl["sensor"] == SENSOR_S1
            spec_ai = (
                SAR_METRICS.get(idx_n, SAR_METRICS["VV"])
                if is_sar_ai
                else SPECTRAL_INDICES.get(idx_n, SPECTRAL_INDICES["NDVI"])
            )
            units_s = str(spec_ai.get("units") or "")
            unit_suf = f" {units_s}" if units_s else ""
            _disp_dt_i = str(ai_res_show.get("latest_scene_date") or ai_res_show["date_str"])
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Zadnji posnetek" if lang == "sl" else "Latest Scene", _disp_dt_i)
            m2.metric("Povprečje" if lang == "sl" else "Mean", f"{st_ai['mean']:.3f}{unit_suf}")
            m3.metric(t("m_valid_ha"), f"{st_ai['valid_area_ha']:,.2f} ha")
            m4.metric(t("ai_plan_crs"), ai_crs_show)

            # Optical + Thermal UHI Cooling KPIs when available
            syn_m = ai_res_show.get("synergy_metrics")
            if isinstance(syn_m, dict) and syn_m.get("uhi_cooling_delta_c") is not None:
                u1, u2, u3, u4 = st.columns(4)
                u1.metric(t("ai_uhi_lst_urban", lang=lang), f"{float(syn_m['lst_urban_mean_c']):.1f} °C")
                u2.metric(t("ai_uhi_lst_veg", lang=lang), f"{float(syn_m['lst_veg_mean_c']):.1f} °C")
                u3.metric(t("ai_uhi_cooling", lang=lang), f"−{abs(float(syn_m['uhi_cooling_delta_c'])):.1f} °C")
                r_uhi = syn_m.get("pearson_r_ndvi_lst")
                u4.metric(t("ai_uhi_corr", lang=lang), f"r = {float(r_uhi):+.3f}" if r_uhi is not None else "—")

            # NDSI Snow / Glacier + DEM Snowline KPIs when available
            snow_st = ai_res_show.get("snow_stats")
            if isinstance(snow_st, dict):
                s1, s2, s3 = st.columns(3)
                s1.metric(
                    "❄️ Površina snega/ledu" if lang == "sl" else "❄️ Snow / Ice Area",
                    f"{float(snow_st.get('snow_area_ha', 0.0)):,.1f} ha",
                    delta=f"{float(snow_st.get('snow_area_km2', 0.0)):.2f} km²",
                    delta_color="off",
                )
                s2.metric(
                    "❄️ Delež AOI" if lang == "sl" else "❄️ Snow Cover %",
                    f"{float(snow_st.get('snow_pct', 0.0)):.1f} %",
                )
                sl_m = snow_st.get("snowline_p10_m")
                s3.metric(
                    "⛰️ Snežna meja (p10 DEM)" if lang == "sl" else "⛰️ Snowline (p10 DEM)",
                    f"{float(sl_m):,.0f} m" if sl_m is not None else "—",
                )

            ai_op_i = st.slider(
                t("opacity_index_label"),
                0,
                100,
                85,
                5,
                key=f"ai_chat_idx_op_{result_id}",
            )
            st.markdown(
                build_horizontal_colorbar_html(
                    spec_ai["cmap"],
                    float(spec_ai["vmin"]),
                    float(spec_ai["vmax"]),
                    label=idx_n,
                    units=units_s,
                ),
                unsafe_allow_html=True,
            )

            # Dual toggleable layers: True Color RGB / SAR scene + Computed Spectral Index
            overlay_layers = []
            sat_uri = ai_res_show.get("sat_overlay_uri")
            sat_bnds = ai_res_show.get("sat_overlay_bounds")
            if sat_uri and sat_bnds:
                sat_lbl = (
                    t("ai_layer_sat_sar", date=_disp_dt_i)
                    if is_sar_ai
                    else t("ai_layer_sat_rgb", date=_disp_dt_i)
                )
                overlay_layers.append(
                    {
                        "name": sat_lbl,
                        "image": sat_uri,
                        "bounds": sat_bnds,
                        "opacity": 1.0,
                        "show": True,
                        "zindex": 12,
                    }
                )

            idx_uri = ai_res_show.get("analysis_overlay_uri")
            idx_bnds = ai_res_show.get("analysis_overlay_bounds")
            if not (idx_uri and idx_bnds):
                idx_uri, idx_bnds = raster_to_map_overlay_png(
                    ai_res_show["index_da"],
                    src_epsg=ai_crs_show,
                    is_rgb=False,
                    cmap_name=spec_ai["cmap"],
                    vmin=float(spec_ai["vmin"]),
                    vmax=float(spec_ai["vmax"]),
                )
                ai_res_show["analysis_overlay_uri"] = idx_uri
                ai_res_show["analysis_overlay_bounds"] = idx_bnds

            overlay_layers.append(
                {
                    "name": f"📊 {idx_n} ({_disp_dt_i})",
                    "image": idx_uri,
                    "bounds": idx_bnds,
                    "opacity": float(ai_op_i) / 100.0,
                    "show": True,
                    "zindex": 18,
                }
            )
            for ex_i, ex_ov in enumerate(ai_res_show.get("extra_overlay_layers") or []):
                if isinstance(ex_ov, dict) and ex_ov.get("image") and ex_ov.get("bounds"):
                    overlay_layers.append(
                        {
                            "name": str(ex_ov.get("name") or ex_ov.get("code") or f"Layer {ex_i + 1}"),
                            "image": ex_ov["image"],
                            "bounds": ex_ov["bounds"],
                            "opacity": float(ai_op_i) / 100.0,
                            "show": False,
                            "zindex": 15 + ex_i,
                        }
                    )

            slippy_ai = build_satellite_slippy_map(
                center_lat=float(ai_res_show["lat"]),
                center_lon=float(ai_res_show["lon"]),
                zoom=None,
                basemap_mode=basemap_now,
                overlay_layers=overlay_layers,
                aoi_bbox_4326=ai_res_show["bbox_4326"],
                aoi_outline_label=t("slippy_aoi_outline"),
                lang=lang,
            )
            components.html(slippy_ai.get_root().render(), height=475, scrolling=False)
            st.caption(t("ai_layer_toggle_hint"))

    elif ai_kind_show == "scene_rgb":
        _g_rgb_ai = ai_res_show.get("gee_tile_res")
        if isinstance(_g_rgb_ai, dict) and _g_rgb_ai.get("tile_url"):
            _render_gee_composite_result_view(
                _g_rgb_ai,
                center_lat=float(ai_res_show["lat"]),
                center_lon=float(ai_res_show["lon"]),
                aoi_polygon_4326=None,
                key_prefix=f"ai_rgb_{result_id}",
                lang=lang,
                embed_html=True,
            )
        else:
            _disp_dt_r = str(ai_res_show.get("latest_scene_date") or ai_res_show["date_str"])
            m1, m2, m3 = st.columns(3)
            m1.metric("Zadnji posnetek" if lang == "sl" else "Latest Scene", _disp_dt_r)
            m2.metric(t("col_tile"), str(ai_res_show.get("tile", "")))
            m3.metric(t("ai_plan_crs"), ai_crs_show)

            ai_op_r = st.slider(
                t("opacity_layer_label"),
                0,
                100,
                100,
                5,
                key=f"ai_chat_rgb_op_{result_id}",
            )
            sat_uri = ai_res_show.get("sat_overlay_uri")
            sat_bnds = ai_res_show.get("sat_overlay_bounds")
            if not (sat_uri and sat_bnds):
                sat_uri, sat_bnds = raster_to_map_overlay_png(
                    ai_res_show["scene_ds"],
                    src_epsg=ai_crs_show,
                    is_rgb=True,
                    bands=ai_res_show.get("bands", ["B04", "B03", "B02"]),
                )
                ai_res_show["sat_overlay_uri"] = sat_uri
                ai_res_show["sat_overlay_bounds"] = sat_bnds

            slippy_ai = build_satellite_slippy_map(
                center_lat=float(ai_res_show["lat"]),
                center_lon=float(ai_res_show["lon"]),
                zoom=None,
                basemap_mode=basemap_now,
                overlay_layers=[
                    {
                        "name": t("ai_layer_sat_rgb", date=_disp_dt_r),
                        "image": sat_uri,
                        "bounds": sat_bnds,
                        "opacity": float(ai_op_r) / 100.0,
                        "show": True,
                        "zindex": 15,
                    }
                ],
                aoi_bbox_4326=ai_res_show["bbox_4326"],
                aoi_outline_label=t("slippy_aoi_outline"),
                lang=lang,
            )
            components.html(slippy_ai.get_root().render(), height=475, scrolling=False)

    elif ai_kind_show == "cloud_free_composite":
        _g_cmp_ai = ai_res_show.get("gee_tile_res")
        if isinstance(_g_cmp_ai, dict) and _g_cmp_ai.get("tile_url"):
            _render_gee_composite_result_view(
                _g_cmp_ai,
                center_lat=float(ai_res_show["lat"]),
                center_lon=float(ai_res_show["lon"]),
                aoi_polygon_4326=None,
                key_prefix=f"ai_comp_{result_id}",
                lang=lang,
                embed_html=True,
            )
        else:
            cm = ai_res_show.get("composite_meta") or {}
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Št. posnetkov" if lang == "sl" else "Scenes Used", f"{int(cm.get('scenes_used', 0))}")
            m2.metric(t("m_valid_ha"), f"{float(cm.get('valid_area_ha', 0.0)):,.1f} ha")
            m3.metric(
                "Mediana opazovanj/px" if lang == "sl" else "Median Obs/px",
                f"{float(cm.get('median_obs_per_px', 0.0)):.1f}",
            )
            m4.metric(t("ai_plan_crs"), ai_crs_show)

            ai_op_c = st.slider(
                t("opacity_layer_label"),
                0,
                100,
                100,
                5,
                key=f"ai_chat_comp_op_{result_id}",
            )
            sat_uri = ai_res_show.get("sat_overlay_uri")
            sat_bnds = ai_res_show.get("sat_overlay_bounds")
            if sat_uri and sat_bnds:
                slippy_ai = build_satellite_slippy_map(
                    center_lat=float(ai_res_show["lat"]),
                    center_lon=float(ai_res_show["lon"]),
                    zoom=None,
                    basemap_mode=basemap_now,
                    overlay_layers=[
                        {
                            "name": t(
                                "ai_layer_comp_rgb",
                                d1=str(cm.get("date_start") or pl.get("start_date") or ""),
                                d2=str(cm.get("date_end") or pl.get("end_date") or ""),
                            ),
                            "image": sat_uri,
                            "bounds": sat_bnds,
                            "opacity": float(ai_op_c) / 100.0,
                            "show": True,
                            "zindex": 15,
                        }
                    ],
                    aoi_bbox_4326=ai_res_show["bbox_4326"],
                    aoi_outline_label=t("slippy_aoi_outline"),
                    lang=lang,
                )
                components.html(slippy_ai.get_root().render(), height=475, scrolling=False)

    elif ai_kind_show == "change_comparison":
        comp_r = ai_res_show.get("comparison_result") or {}
        cs = ai_res_show.get("change_summary") or {}
        c_dates = comp_r.get("dates") or ["t1", "t2"]
        c_uris = comp_r.get("overlay_uris") or []
        c_bnds = comp_r.get("overlay_bounds") or []
        idx_lbl = str(pl.get("index_name", "NDVI"))

        for rep in comp_r.get("replacements") or []:
            st.info(
                t(
                    "comp3_replaced_badge",
                    req=rep.get("requested_date", ""),
                    orig_pct=float(rep.get("original_clear_pct", 0.0)),
                    act=rep.get("actual_date", ""),
                    act_pct=float(rep.get("actual_clear_pct", 0.0)),
                )
            )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Datuma" if lang == "sl" else "Dates", f"{c_dates[0]} ↔ {c_dates[-1]}")
        m2.metric(f"Δ {idx_lbl}", f"{float(cs.get('mean', 0.0)):+.3f}" if cs else "—")
        m3.metric(
            "Porast (+)" if lang == "sl" else "Increase (+)",
            f"{float(cs.get('pos_area_ha', 0.0)):,.1f} ha" if cs else "—",
        )
        m4.metric(
            "Upad (-)" if lang == "sl" else "Decrease (-)",
            f"{float(cs.get('neg_area_ha', 0.0)):,.1f} ha" if cs else "—",
        )

        ai_op_chg = st.slider(
            t("opacity_layer_label"),
            0,
            100,
            95,
            5,
            key=f"ai_chat_chg_op_{result_id}",
        )
        if len(c_uris) >= 2 and len(c_bnds) >= 2:
            swipe_html = build_zoomable_swipe_map(
                overlay_uri_t1=c_uris[0],
                bounds_t1=c_bnds[0],
                overlay_uri_t2=c_uris[-1],
                bounds_t2=c_bnds[-1],
                label_t1=f"t1: {c_dates[0]} ({idx_lbl})",
                label_t2=f"t2: {c_dates[-1]} ({idx_lbl})",
                center_lat=float(ai_res_show["lat"]),
                center_lon=float(ai_res_show["lon"]),
                basemap_mode=basemap_now,
                aoi_bbox_4326=ai_res_show.get("bbox_4326"),
                aoi_bbox_3794=ai_res_show.get("bbox_3794"),
                aoi_outline_label=t("slippy_aoi_outline"),
                height=470,
                opacity=float(ai_op_chg) / 100.0,
                lang=lang,
            )
            components.html(swipe_html, height=480, scrolling=False)

    elif ai_kind_show == "terrain_dem":
        ds_t = ai_res_show.get("dem_stats") or {}
        min_h = float(ds_t.get("min_h", 0.0))
        max_h = float(ds_t.get("max_h", 0.0))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Višina (min–max)" if lang == "sl" else "Elevation (min–max)",
            f"{min_h:,.0f}–{max_h:,.0f} m",
        )
        m2.metric(
            "Povp. naklon" if lang == "sl" else "Mean Slope",
            f"{float(ds_t.get('mean_slope_deg', 0.0)):.1f}°",
        )
        m3.metric(
            "Strmina > 20°" if lang == "sl" else "Steep > 20°",
            f"{float(ds_t.get('steep_20_ha', 0.0)):,.1f} ha",
        )
        m4.metric(t("ai_plan_crs"), ai_crs_show)

        ai_op_dem = st.slider(
            t("opacity_layer_label"),
            0,
            100,
            85,
            5,
            key=f"ai_chat_dem_op_{result_id}",
        )
        st.markdown(
            build_horizontal_colorbar_html(
                "terrain",
                min_h,
                max(max_h, min_h + 10.0),
                label="Nadmorska višina" if lang == "sl" else "Elevation",
                units="m",
            ),
            unsafe_allow_html=True,
        )

        dem_layers: list[dict[str, Any]] = []
        if ai_res_show.get("dem_hill_uri") and ai_res_show.get("dem_hill_bounds"):
            dem_layers.append(
                {
                    "name": t("ai_layer_dem_hillshade"),
                    "image": ai_res_show["dem_hill_uri"],
                    "bounds": ai_res_show["dem_hill_bounds"],
                    "opacity": 0.90,
                    "show": True,
                    "zindex": 11,
                }
            )
        if ai_res_show.get("dem_elev_uri") and ai_res_show.get("dem_elev_bounds"):
            dem_layers.append(
                {
                    "name": t("ai_layer_dem_elev"),
                    "image": ai_res_show["dem_elev_uri"],
                    "bounds": ai_res_show["dem_elev_bounds"],
                    "opacity": float(ai_op_dem) / 100.0,
                    "show": True,
                    "zindex": 16,
                }
            )
        if ai_res_show.get("dem_slope_uri") and ai_res_show.get("dem_slope_bounds"):
            dem_layers.append(
                {
                    "name": t("ai_layer_dem_slope"),
                    "image": ai_res_show["dem_slope_uri"],
                    "bounds": ai_res_show["dem_slope_bounds"],
                    "opacity": float(ai_op_dem) / 100.0,
                    "show": False,
                    "zindex": 20,
                }
            )
        if dem_layers:
            slippy_ai = build_satellite_slippy_map(
                center_lat=float(ai_res_show["lat"]),
                center_lon=float(ai_res_show["lon"]),
                zoom=None,
                basemap_mode=basemap_now,
                overlay_layers=dem_layers,
                aoi_bbox_4326=ai_res_show["bbox_4326"],
                aoi_outline_label=t("slippy_aoi_outline"),
                lang=lang,
            )
            components.html(slippy_ai.get_root().render(), height=475, scrolling=False)
            st.caption(t("ai_layer_toggle_hint"))

        prof_df = ai_res_show.get("profile_df")
        if (
            isinstance(prof_df, pd.DataFrame)
            and not prof_df.empty
            and "distance_m" in prof_df.columns
            and "elevation_m" in prof_df.columns
        ):
            fig_prof = go.Figure()
            fig_prof.add_trace(
                go.Scatter(
                    x=prof_df["distance_m"],
                    y=prof_df["elevation_m"],
                    mode="lines",
                    fill="tozeroy",
                    fillcolor="rgba(15, 118, 110, 0.16)",
                    line=dict(color="#0F766E", width=2.4),
                    name="DEM [m]",
                )
            )
            fig_prof.update_layout(
                title=t("ai_profile_title", place=str(pl.get("place_name", ""))),
                xaxis_title="Razdalja [m]" if lang == "sl" else "Distance [m]",
                yaxis_title="Nadmorska višina [m]" if lang == "sl" else "Elevation [m a.s.l.]",
                height=310,
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                font=dict(color="#0F172A"),
                margin=dict(l=48, r=20, t=42, b=42),
            )
            st.plotly_chart(make_plotly_touch_safe(fig_prof, hovermode="x unified"), width="stretch", config=PLOTLY_TOUCH_SAFE_CONFIG, key=f"ai_chat_dem_prof_{result_id}")

    elif ai_kind_show == "gnss_plan":
        g_res = ai_res_show.get("gnss_result") or {}
        g_sum = g_res.get("summary") or {}
        tl_df = g_res.get("timeline_df")
        kp_i = g_res.get("kp_info") or fetch_noaa_kp_index()
        top_wins = g_sum.get("top_windows") or []
        best_win = (
            f"{top_wins[0]['start_time']}–{top_wins[0]['end_time']}"
            if top_wins
            else (str((g_sum.get("optimal_windows") or ["—"])[0]))
        )
        min_pdop = g_sum.get("min_pdop_real")
        mean_pdop = g_sum.get("mean_pdop_real")
        min_pdop_s = (
            f"{float(min_pdop):.2f}"
            if (min_pdop is not None and np.isfinite(float(min_pdop)))
            else "—"
        )
        mean_pdop_s = (
            f"{float(mean_pdop):.2f}"
            if (mean_pdop is not None and np.isfinite(float(mean_pdop)))
            else "—"
        )
        svf_val = float(g_sum.get("svf_pct", 100.0 - float(g_sum.get("obstacle_blocked_pct", 0.0))))

        # Responsive single-row 5-card KPI strip (desktop & tablet; 2-col only on narrow phones < 520px)
        _k_card_st = (
            "background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:8px 10px;"
            "display:flex;flex-direction:column;gap:2px;min-width:0;"
        )
        _k_lbl_st = "font-size:10.5px;font-weight:600;color:#64748B;text-transform:uppercase;letter-spacing:0.02em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;"
        _k_val_st = "font-size:14.5px;font-weight:700;color:#0F172A;font-variant-numeric:tabular-nums;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;"
        st.markdown(
            f'<style>@media (max-width:520px){{.dz-gnss-kpi-5{{grid-template-columns:repeat(2,minmax(0,1fr))!important;}}}}</style>'
            f'<div class="dz-kpi-grid dz-gnss-kpi-5" style="display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px;margin:6px 0 10px 0;">'
            f'<div class="dz-kpi-card" style="{_k_card_st}"><div class="dz-kpi-lbl" style="{_k_lbl_st}">{"Vidni sateliti" if lang == "sl" else "Visible Sats"}</div>'
            f'<div class="dz-kpi-val" style="{_k_val_st}">{float(g_sum.get("avg_vis_real", 0.0)):.1f} / {float(g_sum.get("avg_vis_open", 0.0)):.1f}</div></div>'
            f'<div class="dz-kpi-card" style="{_k_card_st}"><div class="dz-kpi-lbl" style="{_k_lbl_st}">Min / Povp. PDOP</div>'
            f'<div class="dz-kpi-val" style="{_k_val_st}">{min_pdop_s} / {mean_pdop_s}</div></div>'
            f'<div class="dz-kpi-card" style="{_k_card_st}"><div class="dz-kpi-lbl" style="{_k_lbl_st}">{"Odprto nebo (SVF)" if lang == "sl" else "Open Sky (SVF)"}</div>'
            f'<div class="dz-kpi-val" style="{_k_val_st}">{svf_val:.1f} %</div></div>'
            f'<div class="dz-kpi-card" style="{_k_card_st}"><div class="dz-kpi-lbl" style="{_k_lbl_st}">NOAA Kp</div>'
            f'<div class="dz-kpi-val" style="{_k_val_st}">{kp_i.get("emoji", "🟢")} {kp_i.get("kp", 2.0)}</div></div>'
            f'<div class="dz-kpi-card" style="{_k_card_st}"><div class="dz-kpi-lbl" style="{_k_lbl_st}">{"Optimalno okno" if lang == "sl" else "Best Window"}</div>'
            f'<div class="dz-kpi-val" style="{_k_val_st}font-size:13.5px;">{html.escape(best_win)}</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Geodetic Strategy, Site Score, Multipath & optional Field-Photo Vision Summary
        _render_gnss_strategy_card(g_res, lang=lang)

        if isinstance(tl_df, pd.DataFrame) and not tl_df.empty:
            ai_g_tab_map, ai_g_tab_sky, ai_g_tab_dop = st.tabs(
                [
                    "🛰️ Satelitska karta odprtega neba" if lang == "sl" else "🛰️ Satellite Open-Sky Map",
                    "🌌 Animirani Skyplot (4 sistemi)" if lang == "sl" else "🌌 Animated Skyplot (4 Constellations)",
                    "📈 DOP in vidljivost (24h)" if lang == "sl" else "📈 DOP & Visibility (24h)",
                ]
            )
            with ai_g_tab_map:
                _render_gnss_open_sky_map_fragment(gnss_res=g_res, lang=lang, key_prefix=f"ai_{result_id}")
            with ai_g_tab_sky:
                _render_gnss_skyplot_fragment(gnss_res=g_res, lang=lang, key_prefix=f"ai_{result_id}")
            with ai_g_tab_dop:
                if top_wins:
                    tw_df = pd.DataFrame(
                        [
                            {
                                "#": w["rank"],
                                ("Časovno okno" if lang == "sl" else "Window"): f"{w['start_time']} – {w['end_time']}",
                                ("Povp. PDOP" if lang == "sl" else "Mean PDOP"): round(float(w["mean_pdop"]), 2),
                                "Max PDOP": round(float(w["max_pdop"]), 2),
                                ("Povp. sat." if lang == "sl" else "Mean Sats"): round(float(w["mean_sats"]), 1),
                                ("Ocena" if lang == "sl" else "Rating"): w["quality_en" if lang == "en" else "quality_sl"],
                            }
                            for w in top_wins
                        ]
                    )
                    st.dataframe(tw_df, hide_index=True, width="stretch")

                fig_g = build_gnss_dop_figure(g_res, lang=lang, height=490)
                fig_g.update_layout(
                    legend=dict(orientation="h", yanchor="bottom", y=-0.20, xanchor="center", x=0.5),
                    margin=dict(l=48, r=20, t=42, b=52),
                )
                st.plotly_chart(make_plotly_touch_safe(fig_g, hovermode="x unified"), width="stretch", config=PLOTLY_TOUCH_SAFE_CONFIG, key=f"ai_chat_gnss_plotly_{result_id}")

        # Action buttons: Transfer to Workspace 4 + Download Field Plan (.txt) + Download Mission Plan (.csv)
        csv_dl = ai_res_show.get("csv_bytes") or g_res.get("csv_bytes")
        csv_fn = str(ai_res_show.get("csv_filename") or g_res.get("csv_filename") or f"GNSS_Plan_{g_res.get('plan_date', 'plan')}.csv")
        act_c1, act_c2, act_c3 = st.columns(3)
        with act_c1:
            if st.button(
                t("ai_gnss_open_ws5_btn"),
                type="secondary",
                width="stretch",
                key=f"ai_gnss_send_ws5_{result_id}",
            ):
                st.session_state["gnss_sta_lat"] = round(float(g_res.get("lat", ai_res_show.get("lat", 46.0569))), 6)
                st.session_state["gnss_sta_lon"] = round(float(g_res.get("lon", ai_res_show.get("lon", 14.5058))), 6)
                st.session_state["tab7_gnss_result"] = g_res
                _request_gnss_map_recenter()
                pw_g = dict(st.session_state.get("_pending_widget_state") or {})
                try:
                    pw_g["tab7_plan_date"] = datetime.strptime(str(g_res.get("plan_date", "")), "%Y-%m-%d").date()
                except Exception:
                    pass
                pw_g["tab7_cutoff_deg"] = int(round(float(g_res.get("cutoff_deg", 15.0))))
                pw_g["ws5_gnss_session_hours"] = (
                    int(g_res.get("session_start_hour", 6)),
                    int(g_res.get("session_end_hour", 18)),
                )
                st.session_state["_pending_widget_state"] = pw_g
                st.session_state["pending_workspace"] = "ws_gnss"
                st.rerun()
        with act_c2:
            txt_dl = ai_res_show.get("txt_bytes")
            if not txt_dl and isinstance(tl_df, pd.DataFrame) and not tl_df.empty:
                txt_dl = build_gnss_field_report_txt(
                    g_res,
                    kp_info=kp_i,
                    coords_all=convert_from_wgs84_all(float(g_res["lat"]), float(g_res["lon"])),
                    lang=lang,
                )
            if txt_dl:
                st.download_button(
                    label=t("ai_gnss_dl_txt_btn"),
                    data=txt_dl,
                    file_name=str(ai_res_show.get("txt_filename") or f"GNSS_Terenski_Nacrt_{g_res.get('plan_date', 'plan')}.txt"),
                    mime="text/plain",
                    type="primary",
                    width="stretch",
                    key=f"ai_gnss_dl_txt_{result_id}",
                )
        with act_c3:
            if csv_dl:
                st.download_button(
                    label="💾 Prenesi GNSS načrt izmere (.csv)" if lang == "sl" else "💾 Download GNSS Mission Plan (.csv)",
                    data=csv_dl,
                    file_name=csv_fn,
                    mime="text/csv",
                    width="stretch",
                    key=f"ai_chat_dl_csv_{result_id}",
                )

    elif ai_kind_show == "ground_truthing":
        _gt_note = str(ai_res_show.get("no_exif_note") or "").strip()
        if _gt_note:
            st.info(_gt_note)
        gt_m = ai_res_show.get("satellite_metrics") or {}
        gt_ex = ai_res_show.get("exif") or {}

        _wc_kpi = str(gt_m.get("worldcover_label") or "—")
        _ndvi_p = gt_m.get("ndvi_pt")
        _ndvi_3 = gt_m.get("ndvi_3x3")
        if _ndvi_p is not None and _ndvi_3 is not None:
            _ndvi_kpi = f"{float(_ndvi_p):+.3f} / {float(_ndvi_3):+.3f}"
        elif _ndvi_p is not None:
            _ndvi_kpi = f"{float(_ndvi_p):+.3f}"
        elif _ndvi_3 is not None:
            _ndvi_kpi = f"— / {float(_ndvi_3):+.3f}"
        else:
            _ndvi_kpi = "—"

        _dem_h = gt_m.get("dem_elevation_m")
        _dem_sl = gt_m.get("dem_slope_deg")
        if _dem_h is not None and _dem_sl is not None:
            _dem_kpi = f"{float(_dem_h):.0f} m · {float(_dem_sl):.1f}°"
        elif _dem_h is not None:
            _dem_kpi = f"{float(_dem_h):.0f} m"
        else:
            _dem_kpi = "—"

        _hd_val = ai_res_show.get("heading_deg")
        if _hd_val is None:
            _hd_val = gt_ex.get("heading_deg")
        _cap_val = str(gt_ex.get("captured_at") or "").strip()
        if _hd_val is not None and _cap_val:
            _exif_kpi = f"Az {float(_hd_val):.0f}° · {_cap_val[:10]}"
        elif _hd_val is not None:
            _exif_kpi = f"Az {float(_hd_val):.0f}°"
        elif _cap_val:
            _exif_kpi = _cap_val
        else:
            _exif_kpi = "—"

        _g_card_st = (
            "background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:8px 10px;"
            "display:flex;flex-direction:column;gap:2px;min-width:0;"
        )
        _g_lbl_st = "font-size:10.5px;font-weight:600;color:#64748B;text-transform:uppercase;letter-spacing:0.02em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;"
        _g_val_st = "font-size:13.5px;font-weight:700;color:#0F172A;font-variant-numeric:tabular-nums;line-height:1.25;"
        st.markdown(
            f'<style>@media (max-width:640px){{.dz-gt-kpi-4{{grid-template-columns:repeat(2,minmax(0,1fr))!important;}}}}</style>'
            f'<div class="dz-kpi-grid dz-gt-kpi-4" style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin:6px 0 10px 0;">'
            f'<div class="dz-kpi-card" style="{_g_card_st}"><div class="dz-kpi-lbl" style="{_g_lbl_st}">{html.escape(t("ai_gt_kpi_worldcover", lang=lang))}</div>'
            f'<div class="dz-kpi-val" style="{_g_val_st}">{html.escape(_wc_kpi)}</div></div>'
            f'<div class="dz-kpi-card" style="{_g_card_st}"><div class="dz-kpi-lbl" style="{_g_lbl_st}">{html.escape(t("ai_gt_kpi_ndvi", lang=lang))}</div>'
            f'<div class="dz-kpi-val" style="{_g_val_st}">{html.escape(_ndvi_kpi)}</div></div>'
            f'<div class="dz-kpi-card" style="{_g_card_st}"><div class="dz-kpi-lbl" style="{_g_lbl_st}">{html.escape(t("ai_gt_kpi_dem", lang=lang))}</div>'
            f'<div class="dz-kpi-val" style="{_g_val_st}">{html.escape(_dem_kpi)}</div></div>'
            f'<div class="dz-kpi-card" style="{_g_card_st}"><div class="dz-kpi-lbl" style="{_g_lbl_st}">{html.escape(t("ai_gt_kpi_exif", lang=lang))}</div>'
            f'<div class="dz-kpi-val" style="{_g_val_st}">{html.escape(_exif_kpi)}</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        gt_map = _build_ground_truthing_folium_map(
            ai_res_show,
            basemap_mode=basemap_now,
            lang=lang,
        )
        components.html(gt_map.get_root().render(), height=430, scrolling=False)
        st.caption(t("ai_gt_map_hint", lang=lang))
        st.caption(t("ai_gt_wc_legend", lang=lang))

        _gt_jump_lat = round(float(ai_res_show.get("lat", 46.0569)), 6)
        _gt_jump_lon = round(float(ai_res_show.get("lon", 14.5058)), 6)
        _gt_jump_place = str(
            ai_res_show.get("resolved_place")
            or (ai_res_show.get("plan") or {}).get("place_name")
            or f"{_gt_jump_lat:.4f}°, {_gt_jump_lon:.4f}°"
        ).strip()
        gt_act_c1, gt_act_c2 = st.columns(2)
        with gt_act_c1:
            if st.button(
                "📡 Odpri točko v GNSS planiranju" if lang == "sl" else "📡 Open point in GNSS Planning",
                type="primary",
                width="stretch",
                key=f"ai_gt_jump_gnss_{result_id}",
            ):
                st.session_state["gnss_sta_lat"] = _gt_jump_lat
                st.session_state["gnss_sta_lon"] = _gt_jump_lon
                st.session_state["gnss_lat"] = _gt_jump_lat
                st.session_state["gnss_lon"] = _gt_jump_lon
                st.session_state["gnss_location_name"] = _gt_jump_place
                st.session_state["_map_recenter_needed"] = True
                _request_gnss_map_recenter()
                st.session_state["_pending_nav_ws"] = "ws_gnss"
                st.rerun(scope="app")
        with gt_act_c2:
            if st.button(
                "🛰️ Odpri v Posnetkih" if lang == "sl" else "🛰️ Open in Imagery",
                type="secondary",
                width="stretch",
                key=f"ai_gt_jump_explore_{result_id}",
            ):
                _jump_to_location(_gt_jump_lat, _gt_jump_lon, _gt_jump_place, zoom=14)
                st.session_state["center_lat"] = _gt_jump_lat
                st.session_state["center_lon"] = _gt_jump_lon
                st.session_state["location_name"] = _gt_jump_place
                st.session_state["_pending_nav_ws"] = "ws_explore"
                st.rerun(scope="app")

    elif ai_kind_show == "gnss_ephemeris_download":
        er = ai_res_show.get("ephemeris_result") or {}
        s_d = str(er.get("start_date") or "")
        e_d = str(er.get("end_date") or s_d)
        cal_span = str(er.get("calendar_span") or "")
        n_ok = int(er.get("n_ok", 0))
        n_tot = int(er.get("n_total", 0))
        n_unav = int(er.get("n_unavailable", 0))
        acs_lbl = " · ".join(er.get("analysis_centers") or []) or "—"
        antex_lbl = ("✅ Vključen" if lang == "sl" else "✅ Included") if er.get("include_antex") else "—"
        _has_eom_card = bool(er.get("include_eom") or ("EOM" in (er.get("product_types") or [])))
        _eom_step_cur = int(er.get("eom_step_seconds") or 300)
        _eom_step_txt = {
            150: "150 s (2,5 min)" if lang == "sl" else "150 s (2.5 min)",
            300: "300 s (5 min SP3)",
            900: "900 s (15 min SP3)",
            3600: "3600 s (1 h)",
        }.get(_eom_step_cur, f"{_eom_step_cur} s")
        if n_unav == 0:
            av_badge = "🟢 Na voljo" if lang == "sl" else "🟢 Available"
        elif n_ok > 0 or n_unav < len(er.get("availability_rows") or []):
            av_badge = "🟡 Delno" if lang == "sl" else "🟡 Partial"
        else:
            av_badge = "🔴 Še ni objavljeno" if lang == "sl" else "🔴 Not published"

        period_txt = s_d if s_d == e_d else f"{s_d} .. {e_d}"
        _eom_kpi_html = (
            f'<div class="dz-kpi-card"><div class="dz-kpi-lbl">{t("gnss_ephem_eom_step_lbl")}</div>'
            f'<div class="dz-kpi-val" style="font-size:14px;">{html.escape(_eom_step_txt)}</div></div>'
            if _has_eom_card
            else f'<div class="dz-kpi-card"><div class="dz-kpi-lbl">ANTEX (igs20.atx)</div>'
            f'<div class="dz-kpi-val" style="font-size:14px;">{html.escape(antex_lbl)}</div></div>'
        )
        _antex_extra_kpi = (
            f'<div class="dz-kpi-card"><div class="dz-kpi-lbl">ANTEX (igs20.atx)</div>'
            f'<div class="dz-kpi-val" style="font-size:14px;">{html.escape(antex_lbl)}</div></div>'
            if _has_eom_card
            else ""
        )
        st.markdown(
            f'<div class="dz-kpi-grid" style="margin:6px 0 10px 0;">'
            f'<div class="dz-kpi-card"><div class="dz-kpi-lbl">{"Obdobje" if lang == "sl" else "Period"}</div>'
            f'<div class="dz-kpi-val" style="font-size:13.5px;">{html.escape(period_txt)}</div>'
            f'<div style="font-size:10.5px;color:#475569;">{html.escape(cal_span)}</div></div>'
            f'<div class="dz-kpi-card"><div class="dz-kpi-lbl">{"Prenesene datoteke" if lang == "sl" else "Downloaded Files"}</div>'
            f'<div class="dz-kpi-val">{n_ok} / {n_tot}</div></div>'
            f'<div class="dz-kpi-card"><div class="dz-kpi-lbl">{"Razpoložljivost" if lang == "sl" else "Availability"}</div>'
            f'<div class="dz-kpi-val" style="font-size:14px;">{html.escape(av_badge)}</div></div>'
            f'<div class="dz-kpi-card"><div class="dz-kpi-lbl">{"Analizni centri" if lang == "sl" else "Analysis Centers"}</div>'
            f'<div class="dz-kpi-val" style="font-size:14px;">{html.escape(acs_lbl)}</div></div>'
            f'{_eom_kpi_html}{_antex_extra_kpi}'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Build unified Availability & Download Summary Table
        dl_rows = list(er.get("downloaded_rows") or [])
        av_rows = list(er.get("availability_rows") or [])
        tbl_rows: list[dict[str, Any]] = []
        if dl_rows:
            av_lookup = {(r["date"], r["product_type"]): r for r in av_rows}
            for r in dl_rows:
                av_m = av_lookup.get((r["date"], r["product_type"])) or {}
                lat_txt = (
                    av_m.get("latency_en" if lang == "en" else "latency_sl")
                    or EPHEMERIS_PRODUCT_SPECS.get(r["product_type"], {}).get("latency_label_en" if lang == "en" else "latency_label_sl", "—")
                )
                tbl_rows.append(
                    {
                        ("Datum" if lang == "sl" else "Date"): r["date"],
                        "GPS W / DOY": f"{r['gps_week']} / {r['doy']:03d}" if r.get("gps_week") else "IGS20",
                        ("Produkt" if lang == "sl" else "Product"): r["product_type"],
                        ("Center" if lang == "sl" else "Center"): r["analysis_center"],
                        ("Zakasnitev" if lang == "sl" else "Latency"): lat_txt,
                        ("Razpoložljivost" if lang == "sl" else "Status"): (
                            "🟢 Preneseno" if r["status"] == "ok" else ("🔴 Še ni objavljeno" if r["status"] == "unavailable" else "⚠️ Ni najdeno")
                        )
                        if lang == "sl"
                        else (
                            "🟢 Downloaded" if r["status"] == "ok" else ("🔴 Unavailable" if r["status"] == "unavailable" else "⚠️ Not found")
                        ),
                        ("Datoteka / Predvidena objava" if lang == "sl" else "File / Expected Release"): r.get("filename") or av_m.get("expected_release_date") or "—",
                        ("Vir" if lang == "sl" else "Source"): r.get("source_mirror") or "—",
                    }
                )
        for av_r in av_rows:
            if (not dl_rows) or av_r["status"] == "unavailable":
                tbl_rows.append(
                    {
                        ("Datum" if lang == "sl" else "Date"): av_r["date"],
                        "GPS W / DOY": f"{av_r['gps_week']} / {av_r['doy']:03d}",
                        ("Produkt" if lang == "sl" else "Product"): av_r["product_type"],
                        ("Center" if lang == "sl" else "Center"): "IGS/BKG" if av_r["product_type"] == "BRDC" else acs_lbl,
                        ("Zakasnitev" if lang == "sl" else "Latency"): av_r["latency_en" if lang == "en" else "latency_sl"],
                        ("Razpoložljivost" if lang == "sl" else "Status"): f"{av_r['emoji']} {av_r['status_label_en' if lang == 'en' else 'status_label_sl']}",
                        ("Datoteka / Predvidena objava" if lang == "sl" else "File / Expected Release"): av_r.get("expected_release_date") or "—",
                        ("Vir" if lang == "sl" else "Source"): "—",
                    }
                )
        if tbl_rows:
            st.dataframe(pd.DataFrame(tbl_rows), hide_index=True, width="stretch")

        ep_c1, ep_c2 = st.columns(2)
        with ep_c1:
            zip_b = er.get("zip_bytes")
            if isinstance(zip_b, (bytes, bytearray)) and len(zip_b) > 0:
                st.download_button(
                    label=(
                        f"💾 Prenesi ZIP paket efemerid ({n_ok} datotek)"
                        if lang == "sl"
                        else f"💾 Download Ephemerides ZIP ({n_ok} files)"
                    ),
                    data=bytes(zip_b),
                    file_name=str(er.get("zip_filename") or f"GNSS_Efemeride_{s_d}.zip"),
                    mime="application/zip",
                    type="primary",
                    width="stretch",
                    key=f"ai_ephem_dl_zip_{result_id}",
                )
        with ep_c2:
            if st.button(
                t("ai_ephem_open_ws5_btn"),
                type="secondary",
                width="stretch",
                key=f"ai_ephem_open_ws5_{result_id}",
            ):
                pw_ep = dict(st.session_state.get("_pending_widget_state") or {})
                try:
                    pw_ep["ws5_ephem_start_date"] = datetime.strptime(s_d, "%Y-%m-%d").date()
                    pw_ep["ws5_ephem_end_date"] = datetime.strptime(e_d, "%Y-%m-%d").date()
                except Exception:
                    pass
                st.session_state["ws5_ephem_preset_ver"] = int(st.session_state.get("ws5_ephem_preset_ver", 0)) + 1
                st.session_state["ws5_ephem_def_daily"] = list(er.get("product_types") or ["BRDC", "RAP"])
                st.session_state["ws5_ephem_def_acs"] = list(er.get("analysis_centers") or ["CODE", "ESOC"])
                _def_stat: list[str] = []
                if er.get("include_antex"):
                    _def_stat.append("ANTEX")
                if er.get("include_quasigeoid_slo"):
                    _def_stat.append("SLO_VRP2016")
                if er.get("include_gpt3"):
                    _def_stat.append("GPT3")
                if er.get("include_ngs_antcal"):
                    _def_stat.append("NGS_ANTCAL")
                st.session_state["ws5_ephem_def_static"] = _def_stat
                pw_ep["ws5_ephem_eom_step_s"] = int(_eom_step_cur if _eom_step_cur in (150, 300, 900, 3600) else 300)
                st.session_state["_pending_widget_state"] = pw_ep
                st.session_state["pending_workspace"] = "ws_gnss"
                st.rerun()

    elif ai_kind_show in ("time_series", "time_series_and_comparison"):
        ts_ai: pd.DataFrame = ai_res_show["ts_df"]
        if isinstance(ts_ai, pd.DataFrame) and "date_str" in ts_ai.columns and not ts_ai.empty:
            ts_ai = ts_ai.sort_values("date_str", ascending=True).reset_index(drop=True)
        idx_lbl_ts = str(pl.get("index_name", "NDVI"))
        frames_list: list[dict[str, Any]] = sorted(
            list(ai_res_show.get("frames") or []),
            key=lambda f: str(f.get("date") or ""),
        )
        comp_rgb = ai_res_show.get("comparison_rgb")
        comp_idx = ai_res_show.get("comparison_index")
        cs_ts = ai_res_show.get("change_summary") or {}
        has_multiframe = len(frames_list) >= 2
        has_legacy_swipe = (
            (isinstance(comp_rgb, dict) and len(comp_rgb.get("overlay_uris") or []) >= 2)
            or (isinstance(comp_idx, dict) and len(comp_idx.get("overlay_uris") or []) >= 2)
        )

        # Compute linear trend slope for KPI card
        trend_str = "—"
        if len(ts_ai) >= 3:
            x_ord_k = np.arange(len(ts_ai), dtype=np.float64)
            sl_k, _ = np.polyfit(x_ord_k, ts_ai["mean"].to_numpy(dtype=np.float64), 1)
            trend_str = f"{sl_k:+.4f}/obs"
        elif len(ts_ai) >= 2:
            d_val = float(ts_ai["mean"].iloc[-1]) - float(ts_ai["mean"].iloc[0])
            trend_str = f"{d_val:+.3f}"

        kpi4_lbl, kpi4_val, kpi4_sub = format_ts_delta_kpi(
            idx_lbl_ts, ts_ai, cs_ts, lang=lang
        )

        d_start_s = str(ts_ai["date_str"].iloc[0])
        d_end_s = str(ts_ai["date_str"].iloc[-1])
        period_kpi = (
            f"{d_start_s[:4]} → {d_end_s[:4]}"
            if (len(d_start_s) >= 4 and len(d_end_s) >= 4 and d_start_s[:4] != d_end_s[:4])
            else f"{d_start_s} → {d_end_s}"
        )

        crs_kpi_val = format_crs_label(ai_crs_show, short=True)
        kpi_items = [
            ("Št. datumov" if lang == "sl" else "Valid Dates", f"{len(ts_ai)}", None),
            ("Obdobje" if lang == "sl" else "Period", period_kpi, None),
            ("Trend", trend_str, None),
            (kpi4_lbl, kpi4_val, kpi4_sub),
            (t("ai_plan_crs"), crs_kpi_val, None),
        ]
        kpi_cards_html = "".join(
            (
                '<div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;'
                'padding:10px 12px;min-width:0;display:flex;flex-direction:column;gap:2px;">'
                f'<div style="font-size:11.5px;font-weight:600;color:#64748B;line-height:1.25;">{html.escape(str(lbl))}</div>'
                f'<div style="font-size:18px;font-weight:700;color:#0F172A;line-height:1.25;white-space:nowrap;">{html.escape(str(val))}</div>'
                + (
                    f'<div style="font-size:11.5px;font-weight:600;color:#475569;margin-top:1px;">{html.escape(str(sub))}</div>'
                    if sub
                    else ""
                )
                + "</div>"
            )
            for lbl, val, sub in kpi_items
        )
        st.markdown(
            f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(115px,1fr));gap:8px;margin:6px 0 12px 0;">{kpi_cards_html}</div>',
            unsafe_allow_html=True,
        )

        def _draw_ts_plotly_and_table() -> None:
            fig_ai_ts = go.Figure()
            if "analysis_reliable" in ts_ai.columns:
                _rel_m = ts_ai["analysis_reliable"].astype(bool)
                ts_rel = ts_ai.loc[_rel_m].reset_index(drop=True)
                ts_arch = ts_ai.loc[~_rel_m].reset_index(drop=True)
                if len(ts_rel) < 2:
                    ts_rel = ts_ai
                    ts_arch = ts_ai.iloc[0:0]
            else:
                ts_rel = ts_ai
                ts_arch = ts_ai.iloc[0:0]

            is_temporal_fusion = (
                f_mode_show == "temporal_landsat_s2"
                and "sensor_family" in ts_rel.columns
                and ts_rel["sensor_family"].nunique() >= 2
            )
            if is_temporal_fusion:
                ts_ls_sub = ts_rel[ts_rel["sensor_family"].astype(str).str.contains("Landsat", case=False, na=False)]
                ts_s2_sub = ts_rel[ts_rel["sensor_family"].astype(str).str.contains("Sentinel-2", case=False, na=False)]
                if not ts_ls_sub.empty:
                    fig_ai_ts.add_trace(
                        go.Scatter(
                            x=ts_ls_sub["date_str"],
                            y=ts_ls_sub["mean"],
                            mode="lines+markers",
                            name="Landsat (30 m)",
                            line=dict(color="#D97706", width=2.3),
                            marker=dict(size=7, color="#D97706", symbol="circle"),
                        )
                    )
                if not ts_s2_sub.empty:
                    fig_ai_ts.add_trace(
                        go.Scatter(
                            x=ts_s2_sub["date_str"],
                            y=ts_s2_sub["mean"],
                            mode="lines+markers",
                            name="Sentinel-2 (10–20 m)",
                            line=dict(color="#0F766E", width=2.5),
                            marker=dict(size=7, color="#0F766E", symbol="diamond"),
                        )
                    )
                fig_ai_ts.add_vline(
                    x="2017-01-01",
                    line_width=1.4,
                    line_dash="dot",
                    line_color="#64748B",
                )
                fig_ai_ts.add_annotation(
                    x="2017-01-01",
                    y=1.02,
                    yref="paper",
                    text=t("ai_fusion_transition_2017", lang=lang),
                    showarrow=False,
                    font=dict(size=11, color="#475569"),
                    bgcolor="rgba(255,255,255,0.85)",
                )
            else:
                fig_ai_ts.add_trace(
                    go.Scatter(
                        x=ts_rel["date_str"],
                        y=ts_rel["mean"],
                        mode="lines+markers",
                        name=idx_lbl_ts,
                        line=dict(color="#0F766E", width=2.5),
                        marker=dict(size=7, color="#0F766E"),
                    )
                )
            if not ts_arch.empty:
                fig_ai_ts.add_trace(
                    go.Scatter(
                        x=ts_arch["date_str"],
                        y=ts_arch["mean"],
                        mode="markers",
                        name=t("ai_ts_archive_trace", lang=lang),
                        marker=dict(
                            size=9,
                            color="#94A3B8",
                            symbol="diamond-open",
                            line=dict(width=2, color="#64748B"),
                        ),
                    )
                )
            if len(ts_rel) >= 3:
                x_ord = np.arange(len(ts_rel), dtype=np.float64)
                slope, intercept = np.polyfit(x_ord, ts_rel["mean"].to_numpy(dtype=np.float64), 1)
                fig_ai_ts.add_trace(
                    go.Scatter(
                        x=ts_rel["date_str"],
                        y=slope * x_ord + intercept,
                        mode="lines",
                        name="Trend",
                        line=dict(color="#DC2626", width=1.8, dash="dash"),
                    )
                )
            fig_ai_ts.update_layout(
                title=t(
                    "ai_ts_chart_title",
                    idx=idx_lbl_ts,
                    place=pl["place_name"],
                    sensor=ai_sensor_short,
                    crs=ai_crs_show,
                ),
                xaxis_title=t("col_date"),
                yaxis_title=idx_lbl_ts,
                height=390,
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                font=dict(color="#0F172A"),
            )
            st.plotly_chart(make_plotly_touch_safe(fig_ai_ts, hovermode="x unified"), width="stretch", config=PLOTLY_TOUCH_SAFE_CONFIG, key=f"ai_chat_ts_plotly_{result_id}")
            tbl_cols = [c for c in ("date_str", "sensor_family", "platform", "mean", "median", "std", "valid_pct", "quality_note") if c in ts_ai.columns]
            if tbl_cols:
                st.dataframe(ts_ai[tbl_cols], width="stretch", hide_index=True, height=min(240, 42 + 35 * len(ts_ai)))
            if ai_res_show.get("csv_bytes"):
                st.download_button(
                    label=t("ai_mf_dl_csv", lang=lang),
                    data=ai_res_show["csv_bytes"],
                    file_name=ai_res_show["csv_filename"],
                    mime="text/csv",
                    width="stretch",
                    key=f"ai_chat_dl_csv_tab_{result_id}",
                )

        if has_multiframe:
            t_sw, t_delta, t_tl, t_strip, t_ts = st.tabs(
                [
                    t("ai_mf_tab_swipe", lang=lang),
                    t("ai_mf_tab_delta", lang=lang),
                    t("ai_mf_tab_timelapse", lang=lang),
                    t("ai_mf_tab_strip", lang=lang),
                    t("ai_mf_tab_ts", lang=lang),
                ]
            )

            frame_dates = [str(f["date"]) for f in frames_list]
            n_fr = len(frames_list)
            default_t1_idx = get_default_reliable_t1_index(frames_list)
            if n_fr >= 2 and default_t1_idx >= n_fr - 1:
                default_t1_idx = 0
            has_rgb_frames = any(bool(f.get("rgb_overlay_uri")) for f in frames_list)
            has_idx_frames = any(bool(f.get("index_overlay_uri")) for f in frames_list)
            extra_codes_avail: list[str] = []
            for fr_chk in frames_list:
                for ek in (fr_chk.get("extra_overlays") or {}).keys():
                    if ek not in extra_codes_avail:
                        extra_codes_avail.append(str(ek))

            def _layer_pill_label(code: str) -> str:
                if code == "rgb":
                    return t("ai_mf_layer_rgb", lang=lang)
                if code == "index":
                    ico = "❄️" if idx_lbl_ts == "NDSI" else ("💧" if idx_lbl_ts in ("NDWI", "MNDWI") else "📊")
                    return f"{ico} {idx_lbl_ts}"
                ico_e = "💧" if code in ("NDWI", "MNDWI") else ("🔥" if code == "SWIR" else "🌿")
                return f"{ico_e} {code}"

            def _frame_dropdown_label(i: int) -> str:
                fr_i = frames_list[i]
                plat_s = str(fr_i.get("platform") or "").strip()
                base_s = f"{fr_i['date']} · {plat_s}" if plat_s else str(fr_i["date"])
                arch_s = f" ({t('ai_frame_archive_tag', lang=lang)})" if fr_i.get("analysis_reliable") is False else ""
                if fr_i.get("index_mean") is not None:
                    return f"{base_s}{arch_s} ({idx_lbl_ts}={fr_i['index_mean']:.2f})"
                return f"{base_s}{arch_s}"

            # --- TAB 1: Compare Any Two Dates (t1 ↔ t2) with Multi-Index Switcher ---
            with t_sw:
                dc1, dc2 = st.columns(2, gap="small")
                with dc1:
                    idx_left = st.selectbox(
                        t("ai_mf_date_left", lang=lang),
                        options=list(range(n_fr)),
                        index=default_t1_idx,
                        format_func=_frame_dropdown_label,
                        key=f"ai_mf_left_idx_{result_id}",
                    )
                with dc2:
                    idx_right = st.selectbox(
                        t("ai_mf_date_right", lang=lang),
                        options=list(range(n_fr)),
                        index=n_fr - 1,
                        format_func=_frame_dropdown_label,
                        key=f"ai_mf_right_idx_{result_id}",
                    )

                avail_sw_modes: list[str] = []
                if has_rgb_frames:
                    avail_sw_modes.append("rgb")
                if has_idx_frames:
                    avail_sw_modes.append("index")
                avail_sw_modes.extend(extra_codes_avail)

                ctrl_c1, ctrl_c2 = st.columns([1.35, 0.95], gap="small")
                with ctrl_c1:
                    if len(avail_sw_modes) > 1:
                        sw_mode = _touch_selector(
                            t("ai_mf_layer_label", lang=lang),
                            options=avail_sw_modes,
                            default=avail_sw_modes[0],
                            format_func=_layer_pill_label,
                            key=f"ai_chat_ts_sw_mode_{result_id}",
                            use_pills=True,
                        )
                    else:
                        sw_mode = avail_sw_modes[0]
                with ctrl_c2:
                    ai_op_ts_sw = st.slider(
                        t("opacity_layer_label"),
                        0,
                        100,
                        95,
                        5,
                        key=f"ai_chat_ts_sw_op_{result_id}",
                    )

                fr_l = frames_list[int(idx_left)]
                fr_r = frames_list[int(idx_right)]
                if sw_mode == "rgb":
                    uri_l = fr_l.get("rgb_overlay_uri") or fr_l.get("index_overlay_uri")
                    uri_r = fr_r.get("rgb_overlay_uri") or fr_r.get("index_overlay_uri")
                    sw_tag = "RGB"
                elif sw_mode == "index":
                    uri_l = fr_l.get("index_overlay_uri") or fr_l.get("rgb_overlay_uri")
                    uri_r = fr_r.get("index_overlay_uri") or fr_r.get("rgb_overlay_uri")
                    sw_tag = idx_lbl_ts
                else:
                    uri_l = (fr_l.get("extra_overlays") or {}).get(sw_mode) or fr_l.get("index_overlay_uri")
                    uri_r = (fr_r.get("extra_overlays") or {}).get(sw_mode) or fr_r.get("index_overlay_uri")
                    sw_tag = str(sw_mode)
                bnds_l = fr_l.get("bounds_4326")
                bnds_r = fr_r.get("bounds_4326")

                plat_l = str(fr_l.get("platform") or "").strip()
                plat_r = str(fr_r.get("platform") or "").strip()
                lbl_l = f"t1: {fr_l['date']}" + (f" · {plat_l}" if plat_l else "") + f" ({sw_tag})"
                lbl_r = f"t2: {fr_r['date']}" + (f" · {plat_r}" if plat_r else "") + f" ({sw_tag})"

                if uri_l and uri_r and bnds_l and bnds_r:
                    swipe_html = build_zoomable_swipe_map(
                        overlay_uri_t1=uri_l,
                        bounds_t1=bnds_l,
                        overlay_uri_t2=uri_r,
                        bounds_t2=bnds_r,
                        label_t1=lbl_l,
                        label_t2=lbl_r,
                        center_lat=float(ai_res_show["lat"]),
                        center_lon=float(ai_res_show["lon"]),
                        basemap_mode=basemap_now,
                        aoi_bbox_4326=ai_res_show.get("bbox_4326"),
                        aoi_bbox_3794=ai_res_show.get("bbox_3794"),
                        aoi_outline_label=t("slippy_aoi_outline"),
                        height=470,
                        opacity=float(ai_op_ts_sw) / 100.0,
                        lang=lang,
                    )
                    components.html(swipe_html, height=480, scrolling=False)
                    st.caption(t("swipe_zoom_hint"))

                try:
                    d_span_days = abs(
                        (date.fromisoformat(fr_r["date"][:10]) - date.fromisoformat(fr_l["date"][:10])).days
                    )
                    span_txt = (
                        f"{d_span_days / 365.25:.1f} {'let' if lang == 'sl' else 'yr'} ({d_span_days} {'dni' if lang == 'sl' else 'days'})"
                        if d_span_days >= 365
                        else f"{d_span_days} {'dni' if lang == 'sl' else 'days'}"
                    )
                except Exception:
                    span_txt = "—"

                delta_pair_txt = "—"
                if fr_l.get("index_mean") is not None and fr_r.get("index_mean") is not None:
                    delta_pair_txt = f"{float(fr_r['index_mean']) - float(fr_l['index_mean']):+.3f}"

                st.markdown(
                    f"**Δ {idx_lbl_ts} (t2 − t1):** `{delta_pair_txt}` · "
                    f"**{'Razmik' if lang == 'sl' else 'Span'}:** `{span_txt}` · "
                    f"`{fr_l['date']}` ↔ `{fr_r['date']}`"
                )

            # --- TAB 2: Spatial Change Map (Δ = t2 - t1) & All Toggleable Layers ---
            with t_delta:
                dd1, dd2 = st.columns(2, gap="small")
                with dd1:
                    delta_idx_t1 = st.selectbox(
                        t("ai_mf_delta_t1", lang=lang),
                        options=list(range(n_fr)),
                        index=default_t1_idx,
                        format_func=_frame_dropdown_label,
                        key=f"ai_mf_delta_t1_{result_id}",
                    )
                with dd2:
                    delta_idx_t2 = st.selectbox(
                        t("ai_mf_delta_t2", lang=lang),
                        options=list(range(n_fr)),
                        index=n_fr - 1,
                        format_func=_frame_dropdown_label,
                        key=f"ai_mf_delta_t2_{result_id}",
                    )

                fr_d1 = frames_list[int(delta_idx_t1)]
                fr_d2 = frames_list[int(delta_idx_t2)]
                is_default_pair = int(delta_idx_t1) == default_t1_idx and int(delta_idx_t2) == (n_fr - 1)

                ai_op_delta = st.slider(
                    t("opacity_layer_label"),
                    0,
                    100,
                    90,
                    5,
                    key=f"ai_mf_delta_op_{result_id}",
                )

                # Instant on-the-fly Δ (t2 - t1) & GLIMS glacier retreat classification (0 STAC calls!)
                d_cmap = str(ai_res_show.get("delta_cmap") or ("RdBu" if idx_lbl_ts in ("NDSI", "NDWI", "MNDWI") else "RdYlGn"))
                d_vmin = float(ai_res_show.get("delta_vmin", -0.6))
                d_vmax = float(ai_res_show.get("delta_vmax", 0.6))
                dyn_delta_uri = ai_res_show.get("delta_overlay_uri") if is_default_pair else None
                dyn_delta_bnds = ai_res_show.get("delta_overlay_bounds") if is_default_pair else None
                dyn_g_uri = ai_res_show.get("glacier_class_uri") if is_default_pair else None
                dyn_g_bnds = ai_res_show.get("glacier_class_bounds") if is_default_pair else None
                dyn_g_stats = ai_res_show.get("glacier_change_stats") if is_default_pair else None
                dyn_delta_mean: float | None = None

                if fr_d1.get("index_grid_small") is not None and fr_d2.get("index_grid_small") is not None:
                    try:
                        dyn_out = compute_dynamic_frame_delta(
                            fr_d1,
                            fr_d2,
                            target_epsg=str(ai_res_show.get("crs") or "EPSG:3794"),
                            index_name=idx_lbl_ts,
                        )
                        if dyn_out.get("delta_overlay_uri"):
                            dyn_delta_uri = dyn_out["delta_overlay_uri"]
                            dyn_delta_bnds = dyn_out["delta_overlay_bounds"]
                            d_vmin = float(dyn_out.get("delta_vmin", d_vmin))
                            d_vmax = float(dyn_out.get("delta_vmax", d_vmax))
                            d_cmap = str(dyn_out.get("delta_cmap") or d_cmap)
                            dyn_delta_mean = dyn_out.get("delta_mean")
                        if dyn_out.get("glacier_class_uri"):
                            dyn_g_uri = dyn_out["glacier_class_uri"]
                            dyn_g_bnds = dyn_out["glacier_class_bounds"]
                        if isinstance(dyn_out.get("glacier_change_stats"), dict):
                            dyn_g_stats = dyn_out["glacier_change_stats"]
                    except Exception:
                        pass

                if dyn_delta_mean is None and fr_d1.get("index_mean") is not None and fr_d2.get("index_mean") is not None:
                    dyn_delta_mean = float(fr_d2["index_mean"]) - float(fr_d1["index_mean"])

                # Quantitative KPI row for selected (t1 -> t2) pair
                if isinstance(dyn_g_stats, dict) and idx_lbl_ts == "NDSI":
                    gk1, gk2, gk3, gk4 = st.columns(4, gap="small")
                    gk1.metric(
                        t("ai_mf_glacier_loss_land", lang=lang),
                        f"{float(dyn_g_stats.get('ice_loss_land_ha', 0.0)):.1f} ha",
                    )
                    gk2.metric(
                        t("ai_mf_glacier_new_lake", lang=lang),
                        f"{float(dyn_g_stats.get('new_proglacial_lake_ha', 0.0)):.1f} ha",
                    )
                    gk3.metric(
                        t("ai_mf_glacier_gain", lang=lang),
                        f"{float(dyn_g_stats.get('ice_gain_ha', 0.0)):.1f} ha",
                    )
                    gk4.metric(
                        f"Δ {idx_lbl_ts} (t2 − t1)",
                        f"{dyn_delta_mean:+.3f}" if dyn_delta_mean is not None else "—",
                    )
                elif dyn_delta_mean is not None:
                    st.markdown(
                        f"**Δ {idx_lbl_ts} ({fr_d1['date']} → {fr_d2['date']}):** `{dyn_delta_mean:+.3f}`"
                    )

                st.markdown(
                    build_horizontal_colorbar_html(
                        d_cmap,
                        d_vmin,
                        d_vmax,
                        label=f"Δ {idx_lbl_ts} ({fr_d1['date']} → {fr_d2['date']})",
                        units="°C" if idx_lbl_ts == "LST" else "",
                    ),
                    unsafe_allow_html=True,
                )
                st.caption(
                    t("ai_mf_delta_legend_glacier", lang=lang)
                    if idx_lbl_ts == "NDSI"
                    else t("ai_mf_delta_legend_generic", lang=lang)
                )
                if dyn_g_uri:
                    st.caption(t("ai_mf_glacier_class_legend", lang=lang))

                delta_layers: list[dict[str, Any]] = []
                if fr_d1.get("rgb_overlay_uri") and fr_d1.get("bounds_4326"):
                    delta_layers.append(
                        {
                            "name": f"🛰️ RGB (t1: {fr_d1['date']})",
                            "image": fr_d1["rgb_overlay_uri"],
                            "bounds": fr_d1["bounds_4326"],
                            "opacity": 1.0,
                            "show": False,
                            "zindex": 11,
                        }
                    )
                if fr_d2.get("rgb_overlay_uri") and fr_d2.get("bounds_4326"):
                    delta_layers.append(
                        {
                            "name": f"🛰️ RGB (t2: {fr_d2['date']})",
                            "image": fr_d2["rgb_overlay_uri"],
                            "bounds": fr_d2["bounds_4326"],
                            "opacity": 1.0,
                            "show": True,
                            "zindex": 12,
                        }
                    )
                if fr_d2.get("index_overlay_uri") and fr_d2.get("bounds_4326"):
                    delta_layers.append(
                        {
                            "name": f"📊 {idx_lbl_ts} (t2: {fr_d2['date']})",
                            "image": fr_d2["index_overlay_uri"],
                            "bounds": fr_d2["bounds_4326"],
                            "opacity": float(ai_op_delta) / 100.0,
                            "show": False,
                            "zindex": 14,
                        }
                    )
                for ex_i, ex_c in enumerate(extra_codes_avail):
                    ex_u = (fr_d2.get("extra_overlays") or {}).get(ex_c)
                    if ex_u and fr_d2.get("bounds_4326"):
                        delta_layers.append(
                            {
                                "name": f"{_layer_pill_label(ex_c)} (t2: {fr_d2['date']})",
                                "image": ex_u,
                                "bounds": fr_d2["bounds_4326"],
                                "opacity": float(ai_op_delta) / 100.0,
                                "show": False,
                                "zindex": 15 + ex_i,
                            }
                        )
                if dyn_delta_uri and dyn_delta_bnds:
                    delta_layers.append(
                        {
                            "name": f"🔥 Δ {idx_lbl_ts} ({fr_d1['date']} → {fr_d2['date']})",
                            "image": dyn_delta_uri,
                            "bounds": dyn_delta_bnds,
                            "opacity": float(ai_op_delta) / 100.0,
                            "show": True,
                            "zindex": 20,
                        }
                    )
                if dyn_g_uri and dyn_g_bnds:
                    delta_layers.append(
                        {
                            "name": t("ai_mf_glacier_class_layer", lang=lang),
                            "image": dyn_g_uri,
                            "bounds": dyn_g_bnds,
                            "opacity": float(ai_op_delta) / 100.0,
                            "show": idx_lbl_ts == "NDSI",
                            "zindex": 22,
                        }
                    )

                if delta_layers:
                    slippy_delta = build_satellite_slippy_map(
                        center_lat=float(ai_res_show["lat"]),
                        center_lon=float(ai_res_show["lon"]),
                        zoom=None,
                        basemap_mode=basemap_now,
                        overlay_layers=delta_layers,
                        aoi_bbox_4326=ai_res_show.get("bbox_4326"),
                        aoi_outline_label=t("slippy_aoi_outline"),
                        lang=lang,
                    )
                    components.html(slippy_delta.get_root().render(), height=475, scrolling=False)
                    st.caption(t("ai_layer_toggle_hint"))

            # --- TAB 3: Visual Timelapse (Animated GIF directly in Chat) ---
            with t_tl:
                rgb_pngs_all = [f["rgb_png_bytes"] for f in frames_list if f.get("rgb_png_bytes")]
                idx_pngs_all = [f["index_png_bytes"] for f in frames_list if f.get("index_png_bytes")]
                tl_modes: list[str] = []
                if len(rgb_pngs_all) >= 2:
                    tl_modes.append("rgb")
                if len(idx_pngs_all) >= 2:
                    tl_modes.append("index")

                if tl_modes:
                    render_interactive_timelapse_panel(
                        frames_list,
                        key_prefix=f"ws5_tl_{result_id}",
                        index_label=idx_lbl_ts,
                        place_stem=str(pl.get("place_name") or "AOI"),
                        lang=lang,
                        default_fps=1.5,
                        show_mode_and_fps=True,
                        fixed_mode=tl_modes[0],
                        gif_cache=ai_res_show.setdefault("_gif_cache", {}),
                    )

            # --- TAB 4: All Intermediate Scenes (Visual Strip Gallery with Multi-Index Pills) ---
            with t_strip:
                st.caption(t("ai_mf_strip_caption", lang=lang, n=n_fr))
                strip_modes: list[str] = []
                if any(f.get("rgb_png_bytes") for f in frames_list):
                    strip_modes.append("rgb")
                if any(f.get("index_png_bytes") for f in frames_list):
                    strip_modes.append("index")
                for ek in extra_codes_avail:
                    if any((f.get("extra_pngs") or {}).get(ek) for f in frames_list):
                        strip_modes.append(ek)
                if len(strip_modes) > 1:
                    st_mode = _touch_selector(
                        t("ai_mf_layer_label", lang=lang),
                        options=strip_modes,
                        default=strip_modes[0],
                        format_func=_layer_pill_label,
                        key=f"ai_mf_strip_mode_{result_id}",
                        use_pills=True,
                    )
                else:
                    st_mode = strip_modes[0] if strip_modes else "rgb"

                for row_start in range(0, n_fr, 3):
                    row_frames = frames_list[row_start : row_start + 3]
                    g_cols = st.columns(3, gap="small")
                    for gc_i, fr_item in enumerate(row_frames):
                        with g_cols[gc_i]:
                            if st_mode == "rgb":
                                raw_img = fr_item.get("rgb_png_bytes") or fr_item.get("index_png_bytes")
                                mean_val = fr_item.get("index_mean")
                                mean_lbl = idx_lbl_ts
                            elif st_mode == "index":
                                raw_img = fr_item.get("index_png_bytes") or fr_item.get("rgb_png_bytes")
                                mean_val = fr_item.get("index_mean")
                                mean_lbl = idx_lbl_ts
                            else:
                                raw_img = (fr_item.get("extra_pngs") or {}).get(st_mode) or fr_item.get("rgb_png_bytes")
                                mean_val = (fr_item.get("extra_means") or {}).get(st_mode)
                                mean_lbl = str(st_mode)
                            if raw_img:
                                cap_mean = f" · {mean_lbl}: {mean_val:.3f}" if mean_val is not None else ""
                                cap_arch = (
                                    f" ({t('ai_frame_archive_tag', lang=lang)})"
                                    if fr_item.get("analysis_reliable") is False
                                    else ""
                                )
                                st.image(
                                    raw_img,
                                    caption=f"{fr_item['date']}{cap_arch}{cap_mean}",
                                    width="stretch",
                                )

            # --- TAB 5: Time Series (Chart, Table & Single CSV Button) ---
            with t_ts:
                _draw_ts_plotly_and_table()

        elif has_legacy_swipe:
            t_sw, t_ts = st.tabs(
                [
                    t("ai_mf_tab_swipe", lang=lang),
                    t("ai_mf_tab_ts", lang=lang),
                ]
            )
            with t_sw:
                active_comp = comp_rgb if comp_rgb is not None else comp_idx
                c_dates = (active_comp or {}).get("dates") or [
                    str(ts_ai["date_str"].iloc[0]),
                    str(ts_ai["date_str"].iloc[-1]),
                ]
                c_uris = (active_comp or {}).get("overlay_uris") or []
                c_bnds = (active_comp or {}).get("overlay_bounds") or []
                ai_op_ts_sw = st.slider(
                    t("opacity_layer_label"),
                    0,
                    100,
                    95,
                    5,
                    key=f"ai_chat_ts_sw_op_{result_id}",
                )
                if len(c_uris) >= 2 and len(c_bnds) >= 2:
                    swipe_html = build_zoomable_swipe_map(
                        overlay_uri_t1=c_uris[0],
                        bounds_t1=c_bnds[0],
                        overlay_uri_t2=c_uris[-1],
                        bounds_t2=c_bnds[-1],
                        label_t1=f"t1: {c_dates[0]}",
                        label_t2=f"t2: {c_dates[-1]}",
                        center_lat=float(ai_res_show["lat"]),
                        center_lon=float(ai_res_show["lon"]),
                        basemap_mode=basemap_now,
                        aoi_bbox_4326=ai_res_show.get("bbox_4326"),
                        aoi_bbox_3794=ai_res_show.get("bbox_3794"),
                        aoi_outline_label=t("slippy_aoi_outline"),
                        height=470,
                        opacity=float(ai_op_ts_sw) / 100.0,
                        lang=lang,
                    )
                    components.html(swipe_html, height=480, scrolling=False)
                    st.caption(t("swipe_zoom_hint"))
            with t_ts:
                _draw_ts_plotly_and_table()
        else:
            _draw_ts_plotly_and_table()

    # 3. Export & Cartography Handoff Bar (GNSS buttons are in the 3-column footer above; CSV is inside Tab 5 for time_series)
    if ai_kind_show in ("gnss_plan", "ground_truthing"):
        pass
    elif ai_kind_show in ("time_series", "time_series_and_comparison"):
        _has_frames_ts = bool(ai_res_show.get("frames"))
        _has_diff_ts = bool(ai_res_show.get("diff_da") is not None or ai_res_show.get("delta_overlay_uri"))
        _has_tif_ts = bool(ai_res_show.get("tif_bytes"))
        if _has_frames_ts or _has_diff_ts or _has_tif_ts:
            _crs_btn_lbl = format_crs_label(ai_crs_show, short=True)
            _send_carto_lbl = (
                f"🗺️ Pošlji v izdelavo karte ({_crs_btn_lbl})"
                if lang == "sl"
                else f"🗺️ Send to Map Composer ({_crs_btn_lbl})"
            )
            _export_opts: list[str] = []
            if _has_frames_ts:
                _export_opts.extend(["current", "t1_rgb", "t2_rgb", "t2_index"])
            if _has_diff_ts:
                _export_opts.append("delta")
            if not _export_opts:
                _export_opts = ["delta"]
            _export_lbls = {
                "current": "Trenutni prikaz (t2 RGB / indeks)" if lang == "sl" else "Current view (t2 RGB / index)",
                "t1_rgb": "Začetni posnetek (t1)" if lang == "sl" else "Initial scene (t1)",
                "t2_rgb": "Končni posnetek (t2)" if lang == "sl" else "Latest scene (t2)",
                "t2_index": "Spektralni indeks (t2)" if lang == "sl" else "Spectral index (t2)",
                "delta": "Karta sprememb (Δ)" if lang == "sl" else "Change map (Δ)",
            }
            if _has_tif_ts:
                ac0, ac1, ac2 = st.columns([1.35, 1.0, 1.15], vertical_alignment="bottom")
                with ac0:
                    chosen_carto_export = st.selectbox(
                        "Sloj za izvoz v karto:" if lang == "sl" else "Layer to export to map:",
                        options=_export_opts,
                        index=0,
                        format_func=lambda k: _export_lbls.get(k, k),
                        key=f"ai_chat_carto_layer_pick_{result_id}",
                    )
                with ac1:
                    st.download_button(
                        label=t("ai_btn_dl_tif"),
                        data=ai_res_show["tif_bytes"],
                        file_name=ai_res_show["tif_filename"],
                        mime="image/tiff",
                        width="stretch",
                        key=f"ai_chat_dl_tif_{result_id}",
                    )
                with ac2:
                    if st.button(
                        _send_carto_lbl,
                        type="primary",
                        width="stretch",
                        key=f"ai_chat_send_carto_{result_id}",
                    ):
                        _custom_l = _build_ai_custom_carto_layer(
                            ai_res_show, str(chosen_carto_export), result_id=result_id, lang=lang
                        )
                        st.session_state["tab6_ai_result"] = ai_res_show
                        if _custom_l is not None:
                            st.session_state["karto_custom_ai_layer"] = _custom_l
                            st.session_state["tab4_pending_source_select"] = "karto_custom_ai_layer"
                        else:
                            st.session_state["tab4_pending_source_select"] = "tab6_ai"
                        st.session_state["tab6_sent_to_carto"] = True
                        st.session_state["_pending_nav_ws"] = "ws_geo"
                        st.rerun(scope="app")
            else:
                ac0, ac2 = st.columns([1.5, 1.2], vertical_alignment="bottom")
                with ac0:
                    chosen_carto_export = st.selectbox(
                        "Sloj za izvoz v karto:" if lang == "sl" else "Layer to export to map:",
                        options=_export_opts,
                        index=0,
                        format_func=lambda k: _export_lbls.get(k, k),
                        key=f"ai_chat_carto_layer_pick_{result_id}",
                    )
                with ac2:
                    if st.button(
                        _send_carto_lbl,
                        type="primary",
                        width="stretch",
                        key=f"ai_chat_send_carto_{result_id}",
                    ):
                        _custom_l = _build_ai_custom_carto_layer(
                            ai_res_show, str(chosen_carto_export), result_id=result_id, lang=lang
                        )
                        st.session_state["tab6_ai_result"] = ai_res_show
                        if _custom_l is not None:
                            st.session_state["karto_custom_ai_layer"] = _custom_l
                            st.session_state["tab4_pending_source_select"] = "karto_custom_ai_layer"
                        else:
                            st.session_state["tab4_pending_source_select"] = "tab6_ai"
                        st.session_state["tab6_sent_to_carto"] = True
                        st.session_state["_pending_nav_ws"] = "ws_geo"
                        st.rerun(scope="app")
    else:
        has_tif = bool(ai_res_show.get("tif_bytes"))
        has_gee_carto = bool(isinstance(ai_res_show.get("gee_tile_res"), dict) and ai_res_show["gee_tile_res"].get("tile_url"))
        if has_tif or has_gee_carto:
            _crs_btn_lbl = format_crs_label(ai_crs_show, short=True)
            _send_carto_lbl = (
                f"🗺️ Pošlji v izdelavo karte ({_crs_btn_lbl})"
                if lang == "sl"
                else f"🗺️ Send to Map Composer ({_crs_btn_lbl})"
            )
            if has_tif:
                ac1, ac2 = st.columns(2)
                with ac1:
                    st.download_button(
                        label=t("ai_btn_dl_tif"),
                        data=ai_res_show["tif_bytes"],
                        file_name=ai_res_show["tif_filename"],
                        mime="image/tiff",
                        width="stretch",
                        key=f"ai_chat_dl_tif_{result_id}",
                    )
                with ac2:
                    if st.button(
                        _send_carto_lbl,
                        type="primary",
                        width="stretch",
                        key=f"ai_chat_send_carto_{result_id}",
                    ):
                        st.session_state.pop("karto_custom_ai_layer", None)
                        st.session_state["tab6_ai_result"] = ai_res_show
                        st.session_state["tab4_pending_source_select"] = "tab6_ai"
                        st.session_state["tab6_sent_to_carto"] = True
                        st.session_state["_pending_nav_ws"] = "ws_geo"
                        st.rerun(scope="app")
            else:
                if st.button(
                    _send_carto_lbl,
                    type="primary",
                    width="stretch",
                    key=f"ai_chat_send_carto_{result_id}",
                ):
                    st.session_state.pop("karto_custom_ai_layer", None)
                    st.session_state["tab6_ai_result"] = ai_res_show
                    st.session_state["tab4_pending_source_select"] = "tab6_ai"
                    st.session_state["tab6_sent_to_carto"] = True
                    st.session_state["_pending_nav_ws"] = "ws_geo"
                    st.rerun(scope="app")

    with st.expander(t("ai_copy_expander"), expanded=False):
        st.code(ai_res_show.get("technical_summary", ""), language="text")


def _apply_user_profile_prefs_to_session(profile: dict[str, Any]) -> None:
    """Apply saved user profile preferences into Streamlit session state before widgets instantiate."""
    pref_lang = str(profile.get("preferred_lang") or "").strip().lower()
    if pref_lang in ("sl", "en"):
        st.session_state["lang"] = pref_lang
        st.session_state["lang_selector"] = pref_lang

    pref_crs = str(profile.get("preferred_crs_mode") or "").strip().lower()
    if pref_crs in CRS_MODE_KEYS:
        st.session_state["sidebar_crs_mode"] = pref_crs

    pref_res = profile.get("preferred_resolution")
    if pref_res is not None:
        try:
            res_int = int(pref_res)
            if res_int > 0:
                st.session_state["selected_resolution"] = res_int
                cur_s = str(st.session_state.get("selected_sensor", SENSOR_S2))
                if res_int in SENSOR_META.get(cur_s, {}).get("res_options", []):
                    st.session_state[f"sidebar_res_select_{cur_s}"] = res_int
        except (TypeError, ValueError):
            pass

    pref_model = str(profile.get("preferred_gemini_model") or "").strip()
    if pref_model in ("", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-2.5-flash", "gemini-2.0-flash"):
        pref_model = DEFAULT_GEMINI_MODEL
    if pref_model:
        st.session_state["gemini_model"] = pref_model
        st.session_state["active_gemini_model"] = pref_model

    auto_save = bool(profile.get("auto_save_session", True))
    st.session_state["auth_auto_save_session"] = auto_save

    st.session_state["_auth_last_saved_prefs"] = {
        "preferred_lang": str(st.session_state.get("lang", "sl")),
        "preferred_crs_mode": str(st.session_state.get("sidebar_crs_mode", "auto")),
        "preferred_resolution": int(st.session_state.get("selected_resolution", 10)),
        "preferred_gemini_model": str(st.session_state.get("gemini_model", DEFAULT_GEMINI_MODEL)),
        "auto_save_session": auto_save,
    }


def _sync_logged_in_profile_prefs() -> None:
    """Auto-save preference changes to ``profile.json`` (and GitHub Cloud) for logged-in users."""
    auth_user = st.session_state.get("auth_user")
    if not isinstance(auth_user, dict) or not auth_user.get("username"):
        return

    cur_prefs = {
        "preferred_lang": str(st.session_state.get("lang", "sl")),
        "preferred_crs_mode": str(st.session_state.get("sidebar_crs_mode", "auto")),
        "preferred_resolution": int(st.session_state.get("selected_resolution", 10)),
        "preferred_gemini_model": str(st.session_state.get("gemini_model", DEFAULT_GEMINI_MODEL)),
        "auto_save_session": bool(st.session_state.get("auth_auto_save_session", True)),
    }
    last_saved = st.session_state.get("_auth_last_saved_prefs")
    if last_saved == cur_prefs:
        return

    try:
        updated = save_user_profile(
            str(auth_user["username"]),
            cur_prefs,
            sync=True,
            show_toast=True,
        )
        st.session_state["auth_user"] = updated
        st.session_state["_auth_last_saved_prefs"] = dict(cur_prefs)
    except Exception:
        pass


def _collect_current_workspace_payload(
    *,
    center_lat: float | None = None,
    center_lon: float | None = None,
    bbox_4326: Sequence[float] | None = None,
    aoi_polygon_4326: dict[str, Any] | None = None,
    loc_label: str | None = None,
) -> dict[str, Any]:
    """Build a lightweight, strictly JSON-safe snapshot of the current user workspace."""
    c_lat = float(center_lat if center_lat is not None else st.session_state.get("map_lat", SLOVENIA_CENTER_LAT))
    c_lon = float(center_lon if center_lon is not None else st.session_state.get("map_lon", SLOVENIA_CENTER_LON))
    rad_m = int(st.session_state.get("map_radius_m", 2000))
    l_name = str(loc_label or st.session_state.get("active_location_label") or "Ljubljana")
    poly_geo = aoi_polygon_4326 if aoi_polygon_4326 is not None else (
        st.session_state.get("drawn_polygon_4326") or st.session_state.get("uploaded_geojson_aoi")
    )
    bbox_list = [float(v) for v in bbox_4326] if (bbox_4326 is not None and len(bbox_4326) == 4) else (
        [float(v) for v in st.session_state["search_bbox_4326"]]
        if (isinstance(st.session_state.get("search_bbox_4326"), (list, tuple)) and len(st.session_state["search_bbox_4326"]) == 4)
        else None
    )

    s_date = st.session_state.get("search_start_date")
    e_date = st.session_state.get("search_end_date")
    start_str = s_date.isoformat() if isinstance(s_date, (date, datetime)) else str(s_date or "")
    end_str = e_date.isoformat() if isinstance(e_date, (date, datetime)) else str(e_date or "")

    # Compact analysis summary (scalars/metadata only, zero rasters)
    analysis_summary: dict[str, Any] = {}
    t2_meta = st.session_state.get("tab2_index_meta")
    if isinstance(t2_meta, dict):
        analysis_summary["active_index"] = t2_meta.get("index_code") or t2_meta.get("name")
        analysis_summary["index_date"] = t2_meta.get("date_str")
    t2_stats = st.session_state.get("tab2_index_stats")
    if isinstance(t2_stats, dict):
        analysis_summary["index_mean"] = t2_stats.get("mean")
        analysis_summary["index_median"] = t2_stats.get("median")
    t2_snow = st.session_state.get("tab2_snow_stats")
    if isinstance(t2_snow, dict):
        analysis_summary["snow_area_km2"] = t2_snow.get("snow_area_km2")
        analysis_summary["snowline_m"] = t2_snow.get("snowline_elevation_m")
    t5_dis = st.session_state.get("tab5_disaster_result")
    if isinstance(t5_dis, dict):
        analysis_summary["disaster_type"] = t5_dis.get("disaster_type")
        analysis_summary["affected_area_ha"] = t5_dis.get("affected_area_ha")
        analysis_summary["affected_area_km2"] = t5_dis.get("affected_area_km2")
    t7_gnss = st.session_state.get("tab7_gnss_result")
    if isinstance(t7_gnss, dict):
        analysis_summary["gnss_date"] = t7_gnss.get("date_str")
        analysis_summary["gnss_best_pdop"] = t7_gnss.get("min_pdop")

    return {
        "aoi": {
            "location_name": l_name,
            "center_lat": round(c_lat, 6),
            "center_lon": round(c_lon, 6),
            "radius_m": rad_m,
            "bbox_4326": bbox_list,
            "custom_polygon_geojson": poly_geo if isinstance(poly_geo, dict) else None,
        },
        "settings": {
            "sensor": str(st.session_state.get("selected_sensor", SENSOR_S2)),
            "start_date": start_str,
            "end_date": end_str,
            "interval": str(st.session_state.get("temporal_interval", INTERVAL_ALL)),
            "target_season": str(st.session_state.get("yearly_target_season", SEASON_SUMMER)),
            "max_cloud_pct": int(st.session_state.get("search_max_cloud", 20)),
            "resolution_m": int(st.session_state.get("selected_resolution", 10)),
            "crs_mode": str(st.session_state.get("sidebar_crs_mode", "auto")),
            "basemap": str(st.session_state.get("map_basemap", "satellite")),
            "exclude_l7_slc": bool(st.session_state.get("exclude_l7_slc_off", True)),
            "min_swath_coverage": 95 if bool(st.session_state.get("exclude_partial_swaths", True)) else 0,
        },
        "cartography_layout": dict(st.session_state.get("tab4_layout_config") or DEFAULT_LAYOUT_CONFIG),
        "analysis_summary": analysis_summary,
        "ai_chat_messages": list(st.session_state.get("ai_chat_messages") or []),
    }


def _apply_project_payload_to_session(payload: dict[str, Any]) -> None:
    """Restore a saved project or last-session snapshot into Streamlit session state before widgets render."""
    if not isinstance(payload, dict):
        return

    # 1. Restore AOI
    aoi = payload.get("aoi")
    if isinstance(aoi, dict):
        if aoi.get("location_name"):
            st.session_state["active_location_label"] = str(aoi["location_name"])
        if aoi.get("center_lat") is not None and aoi.get("center_lon") is not None:
            try:
                st.session_state["map_lat"] = float(aoi["center_lat"])
                st.session_state["map_lon"] = float(aoi["center_lon"])
                st.session_state["map_jump_version"] = int(st.session_state.get("map_jump_version", 0)) + 1
            except (TypeError, ValueError):
                pass
        if aoi.get("radius_m") is not None:
            try:
                _max_r = max(LARGE_AOI_MIN_RADIUS_CAP_M, int(get_ram_limits()["max_radius_m"]))
                r_val = _snap_radius_to_step(int(aoi["radius_m"]), max_rad_m=_max_r)
                st.session_state["map_radius_m"] = r_val
                st.session_state["ws1_map_radius_slider"] = r_val
                st.session_state["ws2_aoi_map_radius_slider"] = r_val
            except (TypeError, ValueError):
                pass
        poly = aoi.get("custom_polygon_geojson")
        if isinstance(poly, dict) and poly.get("type"):
            st.session_state["drawn_polygon_4326"] = poly
            st.session_state["sidebar_aoi_mode"] = "draw"
            st.session_state["draw_map_version"] = int(st.session_state.get("draw_map_version", 0)) + 1
        else:
            st.session_state["drawn_polygon_4326"] = None
            st.session_state["uploaded_geojson_aoi"] = None
            st.session_state["sidebar_aoi_mode"] = "map"
        _request_aoi_map_recenter()

    # 2. Restore Settings
    settings = payload.get("settings")
    if isinstance(settings, dict):
        sens = str(settings.get("sensor") or "")
        if sens in SENSOR_META:
            st.session_state["selected_sensor"] = sens
            st.session_state["active_sensor"] = sens
            st.session_state["sidebar_sensor_select"] = sens
            st.session_state["main_bar_sensor_select"] = sens
            st.session_state["tab3_sensor_select"] = sens

        for s_key, targets in (
            ("start_date", ("search_start_date", "sidebar_start_date", "ws1_start_date", "tab3_start_date", "_ws2_saved_start_date")),
            ("end_date", ("search_end_date", "sidebar_end_date", "ws1_end_date", "tab3_end_date", "_ws2_saved_end_date")),
        ):
            raw_d = settings.get(s_key)
            if raw_d:
                try:
                    parsed_d = date.fromisoformat(str(raw_d)[:10])
                    for tk in targets:
                        st.session_state[tk] = parsed_d
                except ValueError:
                    pass

        if settings.get("interval") in INTERVAL_KEYS:
            iv = str(settings["interval"])
            st.session_state["temporal_interval"] = iv
            st.session_state["sidebar_interval_select"] = iv
            st.session_state["tab3_interval_select"] = iv

        if settings.get("target_season") in SEASON_KEYS:
            ts = str(settings["target_season"])
            st.session_state["yearly_target_season"] = ts
            st.session_state["sidebar_yearly_season"] = ts
            st.session_state["tab3_yearly_season"] = ts

        if settings.get("max_cloud_pct") is not None:
            try:
                mc = max(0, min(100, int(settings["max_cloud_pct"])))
                st.session_state["search_max_cloud"] = mc
                st.session_state["sidebar_max_cloud"] = mc
                st.session_state["tab3_max_cloud"] = mc
            except (TypeError, ValueError):
                pass

        if settings.get("resolution_m") is not None:
            try:
                res_m = int(settings["resolution_m"])
                cur_s = str(st.session_state.get("selected_sensor", SENSOR_S2))
                if res_m in SENSOR_META.get(cur_s, {}).get("res_options", []):
                    st.session_state["selected_resolution"] = res_m
                    st.session_state[f"sidebar_res_select_{cur_s}"] = res_m
                    st.session_state["last_rec_res_key"] = f"{cur_s}_{res_m}"
            except (TypeError, ValueError):
                pass

        if settings.get("crs_mode") in CRS_MODE_KEYS:
            st.session_state["sidebar_crs_mode"] = str(settings["crs_mode"])

        if settings.get("basemap") in BASEMAP_KEYS:
            st.session_state["map_basemap"] = str(settings["basemap"])

        if "exclude_l7_slc" in settings:
            v_l7 = bool(settings["exclude_l7_slc"])
            st.session_state["exclude_l7_slc_off"] = v_l7
            st.session_state["sidebar_l7_slc_exclude"] = v_l7
            st.session_state["tab3_l7_slc_exclude"] = v_l7

        if "min_swath_coverage" in settings:
            v_ex = _safe_float(settings.get("min_swath_coverage"), 0.0) >= 50.0
            st.session_state["exclude_partial_swaths"] = v_ex
            st.session_state["sidebar_exclude_partial"] = v_ex
            st.session_state["tab3_exclude_partial"] = v_ex

    # 3. Restore QGIS-style Cartography LayoutConfig
    layout = payload.get("cartography_layout")
    if isinstance(layout, dict) and layout:
        merged_l = merge_layout_config(layout)
        st.session_state["tab4_layout_config"] = merged_l
        st.session_state["tab4_pending_layout_overrides"] = dict(merged_l)

    # 4. Restore text AI chat history into Workspace 5
    chats = payload.get("ai_chat_messages")
    if isinstance(chats, list):
        st.session_state["ai_chat_messages"] = [
            {
                "role": "user" if m.get("role") == "user" else "assistant",
                "content": str(m.get("content") or ""),
                "action": m.get("action"),
                "plan": m.get("plan"),
                "result_id": None,
                "fallback_note": str(m.get("fallback_note") or ""),
            }
            for m in chats
            if isinstance(m, dict) and str(m.get("content") or "").strip()
        ]
        st.session_state["ai_chat_results"] = {}


def _maybe_auto_save_session() -> None:
    """Auto-save lightweight active session to ``last_session.json`` + GitHub Cloud if enabled."""
    auth_user = st.session_state.get("auth_user")
    if not isinstance(auth_user, dict) or not auth_user.get("username"):
        return
    if not bool(st.session_state.get("auth_auto_save_session", True)):
        return
    try:
        payload = _collect_current_workspace_payload()
        save_last_session(str(auth_user["username"]), payload, sync=True, show_toast=False)
    except Exception:
        pass


def _render_sidebar_user_profile_card(lang: str) -> None:
    """Render the compact, strictly optional User Profile card at the top of the Sidebar."""
    auth_user = st.session_state.get("auth_user")
    is_logged_in = isinstance(auth_user, dict) and bool(auth_user.get("username"))
    gh_status = get_github_sync_status(lang=lang)

    with st.container(border=True):
        st.markdown(f"**{t('auth_card_title', lang=lang)}**")

        flash_msg = st.session_state.pop("_auth_flash_msg", None)
        if flash_msg:
            st.success(str(flash_msg))

        if is_logged_in:
            uname = str(auth_user.get("username", ""))
            dname = str(auth_user.get("display_name") or uname)
            safe_dname = dname.replace("<", "&lt;").replace(">", "&gt;")
            safe_uname = uname.replace("<", "&lt;").replace(">", "&gt;")
            badge_cls = "sb-env-badge sb-env-badge-hi" if gh_status["configured"] else "sb-env-badge"
            st.markdown(
                f'<div style="font-size:0.86rem;font-weight:700;color:#0F172A;margin-bottom:4px;">'
                f"👤 {safe_dname} "
                f'<span style="font-weight:500;color:#475569;">(@{safe_uname})</span>'
                f"</div>"
                f'<div class="{badge_cls}" title="{gh_status["detail"]}">{gh_status["badge_text"]}</div>',
                unsafe_allow_html=True,
            )
            st.session_state.setdefault(
                "auth_auto_save_session", bool(auth_user.get("auto_save_session", True))
            )
            st.toggle(
                t("auth_auto_save_toggle", lang=lang),
                key="auth_auto_save_session",
            )
            col_sync, col_out = st.columns([1.25, 0.85], gap="small")
            with col_sync:
                if st.button(
                    t("auth_btn_sync", lang=lang),
                    key="auth_sync_github_btn",
                    width="stretch",
                ):
                    if is_github_sync_configured():
                        ok_sync = sync_user_data_to_github(uname)
                        if ok_sync:
                            st.success(t("auth_sync_done", lang=lang))
                        else:
                            st.info(t("auth_sync_local_only", lang=lang))
                    else:
                        st.info(t("auth_sync_local_only", lang=lang))
            with col_out:
                if st.button(
                    t("auth_btn_logout", lang=lang),
                    key="auth_logout_btn",
                    width="stretch",
                ):
                    st.session_state.pop("auth_user", None)
                    st.session_state.pop("_auth_last_saved_prefs", None)
                    st.session_state.pop("_pending_restore_last_session", None)
                    try:
                        if "auth" in st.query_params:
                            del st.query_params["auth"]
                    except Exception:
                        pass
                    st.session_state["_pending_ls_auth_action"] = ("clear", "")
                    st.session_state["_just_logged_out"] = True
                    st.session_state["_auth_flash_msg"] = t("auth_logout_ok", lang=lang)
                    st.rerun()
        else:
            st.caption(t("auth_guest_badge", lang=lang))
            st.caption(t("auth_guest_cloud_hint", lang=lang))
            with st.expander(t("auth_expander_label", lang=lang), expanded=False):
                tab_login, tab_reg = st.tabs(
                    [t("auth_tab_login", lang=lang), t("auth_tab_register", lang=lang)]
                )
                with tab_login:
                    login_u = st.text_input(
                        t("auth_username_label", lang=lang),
                        key="auth_login_username",
                        placeholder="jan.novak",
                    )
                    login_p = st.text_input(
                        t("auth_password_label", lang=lang),
                        type="password",
                        key="auth_login_password",
                    )
                    if st.button(
                        t("auth_btn_login", lang=lang),
                        type="primary",
                        width="stretch",
                        key="auth_login_submit",
                    ):
                        ok, msg_key, profile = authenticate_user(login_u, login_p)
                        if ok and profile is not None:
                            _uname_ok = str(profile.get("username", ""))
                            st.session_state["auth_user"] = profile
                            st.session_state["_auth_pending_profile"] = profile
                            st.session_state["_ai_threads_loaded_for"] = None
                            st.session_state["_ws5_entered_once"] = False
                            st.session_state.pop("_just_logged_out", None)
                            try:
                                _tok = create_session_token(_uname_ok, ttl_days=30)
                                st.query_params["auth"] = _tok
                                st.session_state["_pending_ls_auth_action"] = ("set", _tok)
                            except Exception:
                                pass
                            last_sess = load_last_session(_uname_ok)
                            if last_sess is not None:
                                st.session_state["_pending_restore_last_session"] = last_sess
                            st.session_state["_auth_flash_msg"] = t(msg_key, lang=lang)
                            st.rerun()
                        else:
                            st.error(t(msg_key, lang=lang))

                with tab_reg:
                    reg_u = st.text_input(
                        t("auth_username_label", lang=lang),
                        key="auth_reg_username",
                        placeholder="jan.novak",
                    )
                    reg_dn = st.text_input(
                        t("auth_display_name_label", lang=lang),
                        key="auth_reg_display_name",
                        placeholder="Jan Novak",
                    )
                    reg_p1 = st.text_input(
                        t("auth_password_label", lang=lang),
                        type="password",
                        key="auth_reg_password",
                    )
                    reg_p2 = st.text_input(
                        t("auth_password_confirm_label", lang=lang),
                        type="password",
                        key="auth_reg_password_confirm",
                    )
                    if st.button(
                        t("auth_btn_register", lang=lang),
                        type="primary",
                        width="stretch",
                        key="auth_reg_submit",
                    ):
                        if reg_p1 != reg_p2:
                            st.error(t("auth_err_password_mismatch", lang=lang))
                        else:
                            init_prefs = {
                                "preferred_lang": str(st.session_state.get("lang", "sl")),
                                "preferred_crs_mode": str(st.session_state.get("sidebar_crs_mode", "auto")),
                                "preferred_resolution": int(st.session_state.get("selected_resolution", 10)),
                                "preferred_gemini_model": str(
                                    st.session_state.get("gemini_model", DEFAULT_GEMINI_MODEL)
                                ),
                                "auto_save_session": True,
                            }
                            ok, msg_key, profile = register_user(
                                reg_u,
                                reg_p1,
                                display_name=reg_dn,
                                initial_prefs=init_prefs,
                                sync=True,
                            )
                            if ok and profile is not None:
                                _uname_reg = str(profile.get("username", ""))
                                st.session_state["auth_user"] = profile
                                st.session_state["_auth_pending_profile"] = profile
                                st.session_state.pop("_just_logged_out", None)
                                try:
                                    _tok_reg = create_session_token(_uname_reg, ttl_days=30)
                                    st.query_params["auth"] = _tok_reg
                                    st.session_state["_pending_ls_auth_action"] = ("set", _tok_reg)
                                except Exception:
                                    pass
                                st.session_state["_auth_flash_msg"] = t(msg_key, lang=lang)
                                st.rerun()
                            else:
                                st.error(t(msg_key, lang=lang))

        gh_last_err = str(st.session_state.get("_gh_last_error") or "").strip()
        if gh_last_err:
            st.warning(
                (
                    f"⚠️ Shranjeno samo lokalno — GitHub sinhronizacija ni uspela: {gh_last_err}"
                    if lang == "sl"
                    else f"⚠️ Saved locally only — GitHub sync failed: {gh_last_err}"
                )
            )


def _render_sidebar_gee_settings(lang: str, *, use_expander: bool = True) -> None:
    """Render compact collapsible '🌍 Google Earth Engine (Opcijsko)' panel in Sidebar."""
    if not st.session_state.get("_gee_secrets_checked"):
        st.session_state["_gee_secrets_checked"] = True
        try:
            ensure_gee_initialized()
        except Exception:
            pass

    st_gee = get_gee_status()
    connected = bool(st_gee.get("connected"))
    raw_proj_cur = str(st_gee.get("project_id") or "").splitlines()[0].strip() if st_gee.get("project_id") else ""
    if "{" in raw_proj_cur or "private_key" in raw_proj_cur.lower():
        raw_proj_cur = ""
    proj_cur = raw_proj_cur[:48]
    mode_cur = str(st_gee.get("mode") or "none")
    err_cur = str(st_gee.get("error") or "")

    _gee_ctx = st.expander(t("gee_sidebar_expander", lang=lang), expanded=False) if use_expander else st.container()
    with _gee_ctx:
        if not use_expander:
            st.markdown(f"**{t('gee_sidebar_expander', lang=lang)}**")
        if connected:
            proj_badge = (
                f"Streamlit Secrets · {proj_cur or 'GEE'}"
                if mode_cur == "secrets_service_account"
                else (proj_cur or "GEE")
            )
            st.markdown(f"**{t('gee_status_connected', lang=lang, project=proj_badge)}**")
        else:
            st.caption(t("gee_status_disconnected", lang=lang))
            if err_cur:
                st.caption(f"⚠️ {err_cur}")
        st.caption(t("gee_tooltip", lang=lang))

        gee_proj_in = st.text_input(
            t("gee_project_label", lang=lang),
            value=proj_cur,
            placeholder=t("gee_project_placeholder", lang=lang),
            key="sidebar_gee_project_id",
        )
        gee_sa_in = st.text_area(
            t("gee_sa_json_label", lang=lang),
            placeholder=t("gee_sa_json_placeholder", lang=lang),
            height=78,
            key="sidebar_gee_sa_json",
        )
        c_gc1, c_gc2 = st.columns(2)
        with c_gc1:
            if st.button(t("gee_btn_connect", lang=lang), width="stretch", key="sb_btn_connect_gee"):
                res_g = init_gee(
                    project_id=gee_proj_in.strip() or None,
                    service_account_json=gee_sa_in.strip() or None,
                    force=True,
                )
                if res_g.get("connected"):
                    st.success(t("gee_connect_ok", lang=lang, project=res_g.get("project_id", "GEE")))
                    st.rerun()
                else:
                    st.error(t("gee_connect_err", lang=lang, err=res_g.get("error") or "No credentials found"))
        with c_gc2:
            if connected and st.button(t("gee_btn_disconnect", lang=lang), width="stretch", key="sb_btn_disconnect_gee"):
                disconnect_gee()
                st.session_state["processing_engine"] = "pc"
                _pw_disc = dict(st.session_state.get("_pending_widget_state") or {})
                _pw_disc["sidebar_processing_engine_pill"] = "pc"
                _pw_disc["ws3_processing_engine_pill"] = "pc"
                st.session_state["_pending_widget_state"] = _pw_disc
                st.rerun()

        if is_gee_ready():
            cur_eng = str(st.session_state.get("processing_engine", "pc"))
            if cur_eng not in ("pc", "gee"):
                cur_eng = "pc"
            st.session_state["sidebar_processing_engine_pill"] = cur_eng
            _touch_selector(
                t("gee_engine_label", lang=lang),
                options=["pc", "gee"],
                default=cur_eng,
                format_func=lambda k: t("gee_engine_gee", lang=lang) if k == "gee" else t("gee_engine_pc", lang=lang),
                key="sidebar_processing_engine_pill",
                on_change=_sync_processing_engine,
                args=("sidebar_processing_engine_pill",),
                use_pills=True,
            )


def _render_sidebar_gemini_settings(lang: str, *, use_expander: bool = True) -> tuple[str | None, str, str]:
    """Render the compact collapsible '⚙️ Gemini API in model' panel inside the Sidebar."""
    preset_ids: list[str] = [m["id"] for m in GEMINI_MODEL_OPTIONS]
    mod_lbl_key = "label_en" if lang == "en" else "label_sl"
    preset_lbl_map = {m["id"]: m[mod_lbl_key] for m in GEMINI_MODEL_OPTIONS}

    if st.session_state.get("gemini_model") not in preset_ids:
        st.session_state["gemini_model"] = DEFAULT_GEMINI_MODEL

    _gemini_ctx = st.expander(t("ai_sidebar_gemini_expander", lang=lang), expanded=False) if use_expander else st.container()
    with _gemini_ctx:
        if not use_expander:
            st.markdown(f"**{t('ai_sidebar_gemini_expander', lang=lang)}**")
        selected_mod_choice = _touch_selector(
            t("ai_model_select_label", lang=lang),
            options=preset_ids,
            default=DEFAULT_GEMINI_MODEL,
            format_func=lambda mid: preset_lbl_map.get(mid, mid),
            key="gemini_model",
            use_pills=True,
        )

        custom_mod_id = ""
        if selected_mod_choice == "custom":
            custom_mod_id = st.text_input(
                t("ai_model_custom_label", lang=lang),
                placeholder=t("ai_model_custom_placeholder", lang=lang),
                key="gemini_custom_model",
            )

        effective_gemini_model = resolve_gemini_model_id(
            str(selected_mod_choice or DEFAULT_GEMINI_MODEL),
            custom_id=custom_mod_id,
        )

        st.text_input(
            t("ai_key_free_label", lang=lang),
            type="password",
            key="gemini_api_key_free",
        )
        st.text_input(
            t("ai_key_paid_label", lang=lang),
            type="password",
            key="gemini_api_key_paid",
        )

        g_keys = get_gemini_api_keys(
            free_key=st.session_state.get("gemini_api_key_free") or st.session_state.get("tab6_gemini_key"),
            paid_key=st.session_state.get("gemini_api_key_paid"),
        )
        st.caption(
            f"{t('ai_key_free_set' if g_keys['has_free'] else 'ai_key_free_unset', lang=lang)}  \n"
            f"{t('ai_key_paid_set' if g_keys['has_paid'] else 'ai_key_paid_unset', lang=lang)}"
        )

        cur_api_key, key_src = get_active_gemini_api_key(
            st.session_state.get("gemini_api_key_free") or st.session_state.get("tab6_gemini_key")
        )

        if cur_api_key:
            st.caption(t("ai_sidebar_status_active", lang=lang, model=effective_gemini_model))
        else:
            st.caption(t("ai_sidebar_status_local", lang=lang))

        if st.button(
            t("ai_btn_verify_short", lang=lang),
            width="stretch",
            key="sb_btn_verify_gemini_key",
        ):
            if not cur_api_key:
                st.session_state["ai_api_verify_result"] = {"status": "need_key"}
            else:
                try:
                    v_res = verify_gemini_api_connection(cur_api_key, model=effective_gemini_model)
                    st.session_state["ai_api_verify_result"] = {"status": "ok", **v_res}
                except Exception as exc:
                    st.session_state["ai_api_verify_result"] = {"status": "err", "error": str(exc)}

        ver_state = st.session_state.get("ai_api_verify_result")
        if isinstance(ver_state, dict):
            v_st = ver_state.get("status")
            if v_st == "need_key":
                st.warning(t("ai_models_need_key", lang=lang))
            elif v_st == "ok":
                if ver_state.get("model_found"):
                    st.success(
                        t(
                            "ai_verify_ok",
                            lang=lang,
                            model=ver_state.get("model", effective_gemini_model),
                            n=int(ver_state.get("total_models", 0)),
                        )
                    )
                else:
                    st.warning(
                        t(
                            "ai_verify_model_missing",
                            lang=lang,
                            model=ver_state.get("model", effective_gemini_model),
                            n=int(ver_state.get("total_models", 0)),
                            fallback=ver_state.get("fallback", DEFAULT_GEMINI_MODEL),
                        )
                    )
            elif v_st == "err":
                st.error(t("ai_verify_err", lang=lang, err=ver_state.get("error", "")))

    return cur_api_key, key_src, effective_gemini_model


def _render_sidebar_projects_manager(
    *,
    lang: str,
    center_lat: float,
    center_lon: float,
    bbox_4326: Sequence[float] | None,
    aoi_polygon_4326: dict[str, Any] | None,
    loc_label: str,
) -> None:
    """Render the collapsible '💾 Moji projekti (N)' manager in the Sidebar for logged-in users."""
    auth_user = st.session_state.get("auth_user")
    if not isinstance(auth_user, dict) or not auth_user.get("username"):
        return
    uname = str(auth_user["username"])
    projects = list_user_projects(uname)

    with st.expander(t("proj_expander_title", lang=lang, n=len(projects)), expanded=False):
        p_name = st.text_input(
            t("proj_name_label", lang=lang),
            placeholder=t("proj_name_placeholder", lang=lang),
            key="sb_proj_name_input",
        )
        p_note = st.text_input(
            t("proj_note_label", lang=lang),
            placeholder=t("proj_note_placeholder", lang=lang),
            key="sb_proj_note_input",
        )
        if st.button(
            t("proj_btn_save", lang=lang),
            type="primary",
            width="stretch",
            key="sb_proj_save_btn",
        ):
            clean_pn = str(p_name or "").strip()
            if not clean_pn:
                st.warning(t("proj_save_err_empty", lang=lang))
            else:
                payload = _collect_current_workspace_payload(
                    center_lat=center_lat,
                    center_lon=center_lon,
                    bbox_4326=bbox_4326,
                    aoi_polygon_4326=aoi_polygon_4326,
                    loc_label=loc_label,
                )
                save_user_project(uname, clean_pn, str(p_note or ""), payload, sync=True)
                _maybe_auto_save_session()
                st.success(t("proj_saved_ok", lang=lang, name=clean_pn))
                st.rerun()

        st.divider()
        if not projects:
            st.caption(t("proj_list_empty", lang=lang))
        else:
            proj_ids = [str(p["id"]) for p in projects]
            proj_map = {str(p["id"]): p for p in projects}

            def _fmt_proj(pid: str) -> str:
                pr = proj_map[pid]
                loc = str((pr.get("aoi") or {}).get("location_name") or "—")
                sens = str((pr.get("settings") or {}).get("sensor") or "S2")
                s_short = SENSOR_META.get(sens, {}).get("short_name", sens)
                upd = str(pr.get("updated_at") or "")[:10]
                return f"{pr['name']} · {loc} · {s_short} · {upd}"

            sel_pid = st.selectbox(
                t("proj_select_label", lang=lang),
                options=proj_ids,
                format_func=_fmt_proj,
                key="sb_proj_selected_id",
            )
            sel_proj = proj_map.get(sel_pid)
            if sel_proj and sel_proj.get("note"):
                st.caption(f"📝 {sel_proj['note']}")

            c_ld, c_up, c_dl = st.columns(3, gap="small")
            with c_ld:
                if st.button(t("proj_btn_load", lang=lang), width="stretch", key="sb_proj_load_btn"):
                    if sel_proj is not None:
                        st.session_state["_pending_project_load"] = sel_proj
                        st.session_state["_pending_toast_msg"] = t(
                            "proj_loaded_toast", lang=lang, name=sel_proj["name"]
                        )
                        st.rerun()
            with c_up:
                if st.button(t("proj_btn_update", lang=lang), width="stretch", key="sb_proj_upd_btn"):
                    if sel_proj is not None:
                        payload = _collect_current_workspace_payload(
                            center_lat=center_lat,
                            center_lon=center_lon,
                            bbox_4326=bbox_4326,
                            aoi_polygon_4326=aoi_polygon_4326,
                            loc_label=loc_label,
                        )
                        save_user_project(
                            uname,
                            str(sel_proj["name"]),
                            str(p_note or sel_proj.get("note") or ""),
                            payload,
                            overwrite_id=str(sel_proj["id"]),
                            sync=True,
                        )
                        st.success(t("proj_updated_ok", lang=lang, name=sel_proj["name"]))
                        st.rerun()
            with c_dl:
                if st.button(t("proj_btn_delete", lang=lang), width="stretch", key="sb_proj_del_btn"):
                    if sel_proj is not None:
                        delete_user_project(uname, str(sel_proj["id"]), sync=True)
                        st.success(t("proj_deleted_ok", lang=lang, name=sel_proj["name"]))
                        st.rerun()

        st.divider()
        st.caption(t("proj_backup_header", lang=lang))
        bundle_bytes = export_user_bundle_json(uname)
        st.download_button(
            t("proj_btn_export_json", lang=lang),
            data=bundle_bytes,
            file_name=f"eo_backup_{uname}_{date.today().isoformat()}.json",
            mime="application/json",
            width="stretch",
            key="sb_proj_export_json_btn",
        )
        up_json = st.file_uploader(
            t("proj_import_label", lang=lang),
            type=["json"],
            key="sb_proj_import_json",
        )
        if up_json is not None:
            import_sig = f"{up_json.name}:{up_json.size}"
            if st.session_state.get("_last_imported_bundle_sig") != import_sig:
                try:
                    counts = import_user_bundle_json(uname, up_json.getvalue(), sync=True)
                    st.session_state["_last_imported_bundle_sig"] = import_sig
                    st.success(
                        t(
                            "proj_import_ok",
                            lang=lang,
                            p=counts["projects"],
                            l=counts["map_layouts"],
                        )
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(t("proj_import_err", lang=lang, err=exc))


def _inject_tablet_readonly_dropdowns() -> None:
    """Prevent tablet virtual keyboard popups & text editing on all Streamlit ``st.selectbox`` dropdowns."""
    components.html(
        """
        <script>
        (function () {
          try {
            const win = window.parent;
            const doc = win && win.document;
            if (!doc || !doc.head) return;
            if (!doc.getElementById('dz-select-readonly-script')) {
              const s = doc.createElement('script');
              s.id = 'dz-select-readonly-script';
              s.textContent = `
                (function () {
                  const SEL = 'div[data-baseweb="select"] input, [data-baseweb="select"] input, [data-testid="stSelectbox"] input, .react-aria-ComboBox input';
                  const NAV_KEYS = new Set(['ArrowUp', 'ArrowDown', 'Enter', 'Escape', 'Tab']);
                  function lockOne(el) {
                    if (!el) return;
                    if (el.getAttribute('readonly') !== 'readonly') el.setAttribute('readonly', 'readonly');
                    if (!el.readOnly) el.readOnly = true;
                    if (el.getAttribute('inputmode') !== 'none') el.setAttribute('inputmode', 'none');
                    if (el.getAttribute('autocomplete') !== 'off') el.setAttribute('autocomplete', 'off');
                    el.style.caretColor = 'transparent';
                    el.style.cursor = 'pointer';
                    el.style.userSelect = 'none';
                    el.style.webkitUserSelect = 'none';
                  }
                  function fixImageUploaders(root) {
                    (root || document)
                      .querySelectorAll('div[data-testid="stFileUploader"] input[type="file"], input[data-testid="stFileUploaderDropzoneInput"]')
                      .forEach(function (inp) {
                        var acc = (inp.getAttribute('accept') || '').toLowerCase();
                        if (
                          acc &&
                          (acc.includes('.jpg') || acc.includes('.jpeg') || acc.includes('.png') || acc.includes('.webp') || acc.includes('.heic') || acc.includes('.heif')) &&
                          !acc.includes('.geojson') &&
                          !acc.includes('.json') &&
                          !acc.includes('.csv') &&
                          !acc.includes('.las') &&
                          !acc.includes('.laz') &&
                          !acc.includes('.tif')
                        ) {
                          if (acc !== '*/*') {
                            inp.setAttribute('accept', '*/*');
                          }
                        }
                      });
                  }
                  function fixAuthInputs(root) {
                    var scope = root || document;
                    scope.querySelectorAll('input[type="password"]').forEach(function (inp) {
                      if (inp.getAttribute('autocapitalize') !== 'off') inp.setAttribute('autocapitalize', 'off');
                      if (inp.getAttribute('autocorrect') !== 'off') inp.setAttribute('autocorrect', 'off');
                      if (inp.getAttribute('spellcheck') !== 'false') inp.setAttribute('spellcheck', 'false');
                    });
                    scope.querySelectorAll('section[data-testid="stSidebar"] input[type="text"]').forEach(function (inp) {
                      if (inp.getAttribute('autocapitalize') !== 'none') inp.setAttribute('autocapitalize', 'none');
                      if (inp.getAttribute('autocorrect') !== 'off') inp.setAttribute('autocorrect', 'off');
                      if (inp.getAttribute('spellcheck') !== 'false') inp.setAttribute('spellcheck', 'false');
                    });
                  }
                  function lockAll(root) {
                    (root || document).querySelectorAll(SEL).forEach(lockOne);
                    fixImageUploaders(root);
                    fixAuthInputs(root);
                  }
                  window.__dzLockSelectInputs = lockAll;
                  lockAll(document);
                  const obs = new MutationObserver(function () { lockAll(document); });
                  obs.observe(document.body, {
                    childList: true,
                    subtree: true,
                    attributes: true,
                    attributeFilter: ['readonly', 'inputmode', 'accept', 'autocapitalize']
                  });
                  document.addEventListener('focusin', function (ev) {
                    const t = ev.target;
                    if (t && t.matches && t.matches(SEL)) lockOne(t);
                  }, true);
                  document.addEventListener('keydown', function (ev) {
                    const t = ev.target;
                    if (t && t.matches && t.matches(SEL)) {
                      lockOne(t);
                      if (!NAV_KEYS.has(ev.key) && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
                        ev.preventDefault();
                      }
                    }
                  }, true);
                })();
              `;
              doc.head.appendChild(s);
            } else if (typeof win.__dzLockSelectInputs === 'function') {
              win.__dzLockSelectInputs(doc);
            }
          } catch (_err) {}
        })();
        </script>
        """,
        height=0,
    )


def _restore_auth_from_query_params() -> None:
    """Restore a logged-in user automatically from signed 30-day ``?auth=`` query param on refresh."""
    if st.session_state.get("auth_user") or st.session_state.get("_just_logged_out"):
        return
    try:
        raw_tok = st.query_params.get("auth")
    except Exception:
        raw_tok = None
    if isinstance(raw_tok, list):
        raw_tok = raw_tok[0] if raw_tok else None
    tok_s = str(raw_tok or "").strip()
    if not tok_s:
        return
    restored_uname = verify_session_token(tok_s)
    if restored_uname:
        try:
            if is_github_sync_configured():
                pull_user_data_from_github(restored_uname)
        except Exception:
            pass
        profile = load_user_profile(restored_uname)
        st.session_state["auth_user"] = profile
        st.session_state["_auth_pending_profile"] = profile
        st.session_state["_ai_threads_loaded_for"] = None
        st.session_state["_ws5_entered_once"] = False
        st.session_state["_pending_ls_auth_action"] = ("set", tok_s)
        try:
            last_sess = load_last_session(restored_uname)
            if last_sess is not None:
                st.session_state["_pending_restore_last_session"] = last_sess
        except Exception:
            pass
    else:
        try:
            if "auth" in st.query_params:
                del st.query_params["auth"]
        except Exception:
            pass
        st.session_state["_pending_ls_auth_action"] = ("clear", "")


def _inject_auth_session_bridge() -> None:
    """Sync signed 30-day auth token with ``localStorage`` and restore bare URLs automatically."""
    action_tuple = st.session_state.pop("_pending_ls_auth_action", None)
    just_logged_out = bool(st.session_state.pop("_just_logged_out", False))
    is_logged_in = bool(isinstance(st.session_state.get("auth_user"), dict) and st.session_state["auth_user"].get("username"))
    try:
        has_qp_auth = bool(st.query_params.get("auth"))
    except Exception:
        has_qp_auth = False

    if isinstance(action_tuple, tuple) and len(action_tuple) == 2:
        act, tok = str(action_tuple[0]), str(action_tuple[1])
        if act == "set" and tok:
            tok_js = json.dumps(tok)
            components.html(
                f"""<script>(function(){{try{{window.parent.localStorage.setItem('dz_auth_token',{tok_js});}}catch(e){{}}}})();</script>""",
                height=0,
            )
            return
        if act == "clear":
            components.html(
                """<script>(function(){try{window.parent.localStorage.removeItem('dz_auth_token');}catch(e){}})();</script>""",
                height=0,
            )
            return

    if (not is_logged_in) and (not just_logged_out) and (not has_qp_auth):
        components.html(
            """<script>(function(){
              try {
                var w = window.parent;
                var d = w && w.document;
                var tok = w && w.localStorage ? w.localStorage.getItem('dz_auth_token') : null;
                if (tok && tok.indexOf('.') > 0 && d && d.head) {
                  var u = new URL(w.location.href);
                  if (!u.searchParams.get('auth')) {
                    u.searchParams.set('auth', tok);
                    var s = d.createElement('script');
                    s.textContent = 'window.location.replace(' + JSON.stringify(u.toString()) + ');';
                    d.head.appendChild(s);
                  }
                }
              } catch (e) {}
            })();</script>""",
            height=0,
        )


def main() -> None:
    _init_session_state()
    _inject_tablet_readonly_dropdowns()
    github_restore_all_on_startup()
    _restore_auth_from_query_params()
    _inject_auth_session_bridge()
    if not st.session_state.get("_gee_secrets_checked"):
        st.session_state["_gee_secrets_checked"] = True
        try:
            ensure_gee_initialized()
        except Exception:
            pass

    # Apply any queued widget-bound state updates strictly BEFORE any sidebar/workspace widgets instantiate
    pending_w_state = st.session_state.pop("_pending_widget_state", None)
    if isinstance(pending_w_state, dict):
        for _wk, _wv in pending_w_state.items():
            st.session_state[_wk] = _wv

    pending_prof = st.session_state.pop("_auth_pending_profile", None)
    if isinstance(pending_prof, dict):
        _apply_user_profile_prefs_to_session(pending_prof)

    pending_proj = st.session_state.pop("_pending_project_load", None)
    if isinstance(pending_proj, dict):
        _apply_project_payload_to_session(pending_proj)

    pending_toast = st.session_state.pop("_pending_toast_msg", None)
    if pending_toast:
        st.toast(str(pending_toast))

    pending_ws = st.session_state.pop("_pending_nav_ws", None) or st.session_state.pop("pending_workspace", None)
    if pending_ws == "ws_analysis":
        pending_ws = "ws_explore"
    if pending_ws in WORKSPACE_KEYS:
        st.session_state["active_workspace"] = pending_ws
        _nav_v = int(st.session_state.get("_top_ws_nav_ver", 0)) + 1
        st.session_state["_top_ws_nav_ver"] = _nav_v
        st.session_state["top_workspace_nav"] = pending_ws
        st.session_state[f"top_workspace_nav_v{_nav_v}"] = pending_ws
    if st.session_state.get("active_workspace") == "ws_analysis":
        st.session_state["active_workspace"] = "ws_explore"
    if st.session_state.get("top_workspace_nav") == "ws_analysis":
        st.session_state["top_workspace_nav"] = "ws_explore"

    pending_mode = st.session_state.pop("pending_aoi_mode", None)
    if pending_mode in WS1_AOI_MODE_KEYS:
        st.session_state["sidebar_aoi_mode"] = pending_mode
    elif pending_mode == "manual":
        st.session_state["sidebar_aoi_mode"] = "map"

    if st.session_state.pop("pending_reset_scene_widgets", False):
        reset_prefixes = (
            "tab1_scene_select_",
            "tab1_scene_table_",
            "tab2_scene_select_",
            "tab2_comp_n_",
            "tab3_max_epochs_",
            "tab3_t1_select_",
            "tab3_t2_select_",
            "tab3_comp_dates_",
            "tab3_tl_frames_",
            "__scene_page_",
            "__scene_last_idx_",
            "__scene_pill_",
            "__scene_sb_",
            "__pg_sel_",
            "__multi_pg_",
            "__multi_pills_",
        )
        for k in list(st.session_state.keys()):
            if k == "tab2_sar_scene_select" or k.startswith(reset_prefixes):
                st.session_state.pop(k, None)

    sensor = str(st.session_state["selected_sensor"])
    sensor_cfg = SENSOR_META[sensor]
    _clamp_dates_for_sensor(sensor)

    cur_lang_pre = str(st.session_state.get("lang", "sl"))
    # Enforce dynamic pixel-budget radius cap & snap to stepped logarithmic options before resolving AOI
    _cur_res_main = float(
        st.session_state.get("selected_resolution", sensor_cfg["default_res"])
    )
    _ram_lims_main = get_dynamic_aoi_limits(sensor, _cur_res_main)
    _max_rad_main = _get_effective_max_radius_m(sensor, _cur_res_main)
    _pending_r_main = st.session_state.pop("_pending_aoi_radius_m", None)
    if _pending_r_main is not None:
        _clamped_pend_r = _snap_radius_to_step(_pending_r_main, max_rad_m=_max_rad_main)
        st.session_state["map_radius_m"] = _clamped_pend_r
        st.session_state["ws1_map_radius_slider"] = _clamped_pend_r
        st.session_state["ws2_aoi_map_radius_slider"] = _clamped_pend_r
    st.session_state["map_radius_m"] = _snap_radius_to_step(
        st.session_state.get("map_radius_m", 2000), max_rad_m=_max_rad_main
    )
    if "ws1_map_radius_slider" in st.session_state:
        st.session_state["ws1_map_radius_slider"] = _snap_radius_to_step(
            st.session_state.get("ws1_map_radius_slider"), max_rad_m=_max_rad_main
        )
    if "ws2_aoi_map_radius_slider" in st.session_state:
        st.session_state["ws2_aoi_map_radius_slider"] = _snap_radius_to_step(
            st.session_state.get("ws2_aoi_map_radius_slider"), max_rad_m=_max_rad_main
        )

    (
        aoi_mode_key,
        bbox_4326,
        bbox_3794,
        aoi_polygon_4326,
        center_lat,
        center_lon,
        aoi_error,
        loc_label,
    ) = _resolve_active_aoi_state(cur_lang_pre)

    area_km2: float = 0.0
    aoi_valid: bool = False
    rec_res: int = sensor_cfg["default_res"]
    if bbox_4326 is not None and aoi_error is None:
        if aoi_polygon_4326 is not None:
            area_km2, aoi_valid, base_rec_res = validate_aoi_geometry(aoi_polygon_4326, sensor=sensor)
            _, bbox_ok, bbox_rec_res = validate_aoi_size(bbox_4326, sensor=sensor, resolution_m=_cur_res_main)
            aoi_valid = aoi_valid and bbox_ok
            base_rec_res = max(base_rec_res, bbox_rec_res)
        else:
            area_km2, aoi_valid, base_rec_res = validate_aoi_size(bbox_4326, sensor=sensor, resolution_m=_cur_res_main)
        rec_res = base_rec_res
        res_key = f"{sensor}_{rec_res}"
        if st.session_state["last_rec_res_key"] != res_key:
            st.session_state["last_rec_res_key"] = res_key
            st.session_state["selected_resolution"] = rec_res
            st.session_state[f"sidebar_res_select_{sensor}"] = rec_res

    # =======================================================================
    # MINIMALNA, PREGLEDNA STRANSKA VRSTICA (SAMO GLOBALNE NASTAVITVE SEJE)
    # =======================================================================
    with st.sidebar:
        lang = st.radio(
            t("lang_label"),
            options=["sl", "en"],
            index=0 if st.session_state["lang"] == "sl" else 1,
            horizontal=True,
            format_func=lambda code: "SL" if code == "sl" else "EN",
            key="lang_selector",
        )
        st.session_state["lang"] = lang

        # --- 0. Opcijski uporabniški profil (Gost / Prijava / GitHub Cloud) ---
        _render_sidebar_user_profile_card(lang)
        _render_sidebar_projects_manager(
            lang=lang,
            center_lat=float(center_lat),
            center_lon=float(center_lon),
            bbox_4326=bbox_4326,
            aoi_polygon_4326=aoi_polygon_4326,
            loc_label=str(loc_label),
        )

        crs_mode_cur = str(st.session_state.get("sidebar_crs_mode", "auto"))
        if crs_mode_cur not in CRS_MODE_KEYS:
            crs_mode_cur = "auto"
        target_crs_pre, _ = get_best_metric_crs(float(center_lat), float(center_lon), mode=crs_mode_cur)
        sel_res_pre = int(st.session_state.get("selected_resolution", sensor_cfg["default_res"]))

        # Tiha enkratna inicializacija Google Earth Engine iz Streamlit Secrets
        if not st.session_state.get("_gee_secrets_checked"):
            st.session_state["_gee_secrets_checked"] = True
            try:
                ensure_gee_initialized()
            except Exception:
                pass
        _sb_preset_ids: list[str] = [m["id"] for m in GEMINI_MODEL_OPTIONS]
        if st.session_state.get("gemini_model") not in _sb_preset_ids:
            st.session_state["gemini_model"] = DEFAULT_GEMINI_MODEL
        _sb_api_key, _ = get_active_gemini_api_key(
            st.session_state.get("gemini_api_key_free") or st.session_state.get("tab6_gemini_key")
        )
        _sb_has_gemini = bool(_sb_api_key)
        _sb_has_gee = bool(is_gee_ready())
        _sb_eff_model = resolve_gemini_model_id(
            str(st.session_state.get("gemini_model") or DEFAULT_GEMINI_MODEL),
            custom_id=str(st.session_state.get("gemini_custom_model") or ""),
        )
        _sb_active_model = str(st.session_state.get("active_gemini_model") or _sb_eff_model).strip() or _sb_eff_model
        _sb_model_names = {
            "gemini-4-hydrogen": "Gemini 4 Hydrogen",
            "gemini-3.8-flash": "Gemini 3.8 Flash",
            "gemini-3.6-flash": "Gemini 3.6 Flash",
        }
        _sb_model_lbl = _sb_model_names.get(_sb_active_model, _sb_active_model)
        if lang == "sl":
            _conn_lbl = "Povezava"
            _conn_val = f"{_sb_model_lbl if _sb_has_gemini else 'Lokalni AI'} · {'GEE aktiven' if _sb_has_gee else 'STAC'}"
        else:
            _conn_lbl = "Connection"
            _conn_val = f"{_sb_model_lbl if _sb_has_gemini else 'Local AI'} · {'GEE active' if _sb_has_gee else 'STAC'}"

        # --- 1. Kompakten Aktivni kontekst (Status Card) ---
        runtime_env = get_runtime_environment()
        env_mode = str(runtime_env["mode"])
        if is_codespaces():
            env_badge_text = t("sb_env_codespaces")
            env_badge_cls = "sb-env-badge sb-env-badge-hi"
        elif env_mode == "hf_spaces":
            env_badge_text = t("sb_env_hf_spaces")
            env_badge_cls = "sb-env-badge sb-env-badge-hi"
        elif env_mode == "streamlit_cloud":
            env_badge_text = t("sb_env_streamlit_cloud")
            env_badge_cls = "sb-env-badge"
        else:
            env_badge_text = t("sb_env_local")
            env_badge_cls = "sb-env-badge"

        area_ha = area_km2 * 100.0
        area_ctx_str = f"{area_km2:,.1f} km² ({area_ha:,.0f} ha)" if bbox_4326 is not None else "—"
        safe_loc = str(loc_label).replace("<", "&lt;").replace(">", "&gt;")
        safe_conn_val = str(_conn_val).replace("<", "&lt;").replace(">", "&gt;")
        st.markdown(
            f'<div class="sb-status-card">'
            f'<div class="sb-status-title">{t("sb_context_title")}</div>'
            f'<div class="sb-status-grid">'
            f'<span class="sb-status-key">{t("sb_ctx_location")}</span>'
            f'<span class="sb-status-val" title="{safe_loc}">{safe_loc}</span>'
            f'<span class="sb-status-key">{t("sb_ctx_area")}</span>'
            f'<span class="sb-status-val">{area_ctx_str}</span>'
            f'<span class="sb-status-key">{t("sb_ctx_sensor")}</span>'
            f'<span class="sb-status-val">{sensor_cfg["short_name"]}</span>'
            f'<span class="sb-status-key">{t("sb_ctx_crs")}</span>'
            f'<span class="sb-status-val">{format_crs_label(target_crs_pre, short=True)}</span>'
            f'<span class="sb-status-key">{t("sb_ctx_res")}</span>'
            f'<span class="sb-status-val">{sel_res_pre} m</span>'
            f'<span class="sb-status-key">{_conn_lbl}</span>'
            f'<span class="sb-status-val" title="{safe_conn_val}">{safe_conn_val}</span>'
            f'</div>'
            f'<div class="{env_badge_cls}">{env_badge_text}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Rezervni nastavitvi API/GEE prikažemo v enem skrčenem razdelku SAMO, če secrets manjkajo
        if not _sb_has_gemini or not _sb_has_gee:
            _fb_exp_lbl = "⚙️ Ročna nastavitev API / GEE" if lang == "sl" else "⚙️ Manual API / GEE Setup"
            with st.expander(_fb_exp_lbl, expanded=False):
                if not _sb_has_gemini:
                    _render_sidebar_gemini_settings(lang, use_expander=False)
                if not _sb_has_gemini and not _sb_has_gee:
                    st.divider()
                if not _sb_has_gee:
                    _render_sidebar_gee_settings(lang, use_expander=False)

    # Automatic processing defaults resolved cleanly from session_state (no duplicate sidebar Global Settings)
    res_options: list[int] = list(sensor_cfg["res_options"])
    cur_sel_res = int(
        st.session_state.get(
            "resolution_m",
            st.session_state.get("selected_resolution", sensor_cfg["default_res"]),
        )
    )
    selected_resolution = cur_sel_res if cur_sel_res in res_options else res_options[0]
    st.session_state["selected_resolution"] = int(selected_resolution)
    st.session_state["resolution_m"] = int(selected_resolution)
    eff_res_safe, res_auto_adj = get_safe_processing_resolution(
        int(selected_resolution), area_km2, sensor=sensor
    )
    if res_auto_adj:
        selected_resolution = int(eff_res_safe)

    crs_mode = str(st.session_state.get("sidebar_crs_mode", "auto"))
    if crs_mode not in CRS_MODE_KEYS:
        crs_mode = "auto"
        st.session_state["sidebar_crs_mode"] = "auto"
    target_crs, target_crs_label = get_best_metric_crs(
        float(center_lat), float(center_lon), mode=str(crs_mode)
    )
    _sync_logged_in_profile_prefs()

    today = date.today()
    start_date = _clamp_date(
        st.session_state.get("search_start_date", today - timedelta(days=60)),
        HISTORICAL_MIN_DATE,
        today,
        fallback=today - timedelta(days=60),
    )
    end_date = _clamp_date(
        st.session_state.get("search_end_date", today),
        HISTORICAL_MIN_DATE,
        today,
        fallback=today,
    )
    dates_valid = start_date <= end_date
    active_interval = str(st.session_state.get("temporal_interval", INTERVAL_ALL))
    if sensor == SENSOR_S1:
        max_cloud_cover = 100
    else:
        max_cloud_cover = max(0, min(100, int(st.session_state.get("search_max_cloud", 20))))
    exclude_l7_slc_off = bool(st.session_state.get("exclude_l7_slc_off", True))
    exclude_partial_swaths = bool(st.session_state.get("exclude_partial_swaths", True))

    ws1_use_gee_auto, ws1_needs_gee_prompt = should_use_gee_for_ws1(sensor, area_km2)
    if ws1_use_gee_auto and bbox_4326 is not None and aoi_error is None:
        aoi_valid = True
    can_search = (bbox_4326 is not None) and aoi_valid and dates_valid and (aoi_error is None)

    # =======================================================================
    # GLAVNI DEL APLIKACIJE: KOMPAKTEN NASLOVNI PAS + 5-DELOVNA NAVIGACIJA
    # =======================================================================
    active_polygon_meta = (
        f'<span class="geo-meta-item"><span class="geo-meta-accent">{t("polygon_clip_badge")}</span></span>'
        if (aoi_polygon_4326 is not None or st.session_state.get("search_polygon_4326") is not None)
        else ""
    )
    area_pill_val = f"{area_km2:,.1f} km²" if bbox_4326 is not None else "—"
    header_html = (
        f'<div class="geo-header">'
        f'<div class="geo-header-left">'
        f'<h1 class="geo-header-title">{t("app_title")}</h1>'
        f'<div class="geo-header-sub">{t("app_subtitle_short")}</div>'
        f"</div>"
        f'<div class="geo-meta-bar">'
        f'<span class="geo-meta-item"><span class="geo-meta-accent">{sensor_cfg["short_name"]}</span></span>'
        f'<span class="geo-meta-item"><span class="geo-meta-strong">{format_crs_label(target_crs, short=True)}</span></span>'
        f'<span class="geo-meta-item">{selected_resolution} m</span>'
        f'<span class="geo-meta-item"><span class="geo-meta-strong">{area_pill_val}</span></span>'
        f"{active_polygon_meta}"
        f"</div>"
        f"</div>"
    )
    st.markdown(header_html, unsafe_allow_html=True)

    _pend_last_sess = st.session_state.get("_pending_restore_last_session")
    if isinstance(_pend_last_sess, dict) and isinstance(st.session_state.get("auth_user"), dict):
        saved_at_str = str(_pend_last_sess.get("saved_at") or "")[:16].replace("T", " ")
        with st.container(border=True):
            rc1, rc2, rc3 = st.columns([3.2, 1.3, 0.7], vertical_alignment="center")
            with rc1:
                st.markdown(t("proj_restore_last_banner", lang=lang, saved_at=saved_at_str))
            with rc2:
                if st.button(
                    t("proj_restore_last_btn", lang=lang),
                    type="primary",
                    width="stretch",
                    key="banner_restore_last_sess_btn",
                ):
                    st.session_state["_pending_project_load"] = st.session_state.pop(
                        "_pending_restore_last_session", None
                    )
                    st.session_state["_pending_toast_msg"] = t("proj_restored_session_toast", lang=lang)
                    st.rerun()
            with rc3:
                if st.button(
                    t("proj_restore_last_dismiss", lang=lang),
                    width="stretch",
                    key="banner_dismiss_last_sess_btn",
                ):
                    st.session_state.pop("_pending_restore_last_session", None)
                    st.rerun()

    # 5-Workspace Top Navigation (izvede se SAMO aktivni delovni prostor -> 3–5× hitrejše delovanje!)
    _nav_ver_now = int(st.session_state.get("_top_ws_nav_ver", 0))
    _nav_key_now = f"top_workspace_nav_v{_nav_ver_now}"
    _cur_ws_def = str(st.session_state.get("active_workspace", "ws_explore"))
    if _cur_ws_def not in WORKSPACE_KEYS:
        _cur_ws_def = "ws_explore"
    active_ws = _touch_selector(
        t("ws_nav_label"),
        options=WORKSPACE_KEYS,
        default=_cur_ws_def,
        format_func=lambda k, _lang=lang: t(k, lang=_lang),
        key=_nav_key_now,
        label_visibility="collapsed",
        use_pills=True,
    )
    st.session_state["active_workspace"] = active_ws
    st.session_state["top_workspace_nav"] = active_ws

    items: list[Any] = st.session_state["stac_items"]
    summary_df: pd.DataFrame = st.session_state["stac_summary_df"]
    search_performed: bool = st.session_state["search_performed"]
    active_sensor: str = st.session_state.get("search_sensor", sensor)
    active_sensor_cfg = SENSOR_META[active_sensor]
    active_bbox = st.session_state["search_bbox_4326"] or bbox_4326
    active_polygon = (
        st.session_state["search_polygon_4326"] if search_performed else aoi_polygon_4326
    )

    # Pripravi oznake posnetkov za vse 3 zavihke (polne + kompaktne za žetone)
    scene_labels: list[str] = []
    scene_pill_labels: list[str] = []
    default_scene_idx: int = 0
    if not summary_df.empty:
        for _, row in summary_df.iterrows():
            tile_lbl = _format_tile_label(str(row["mgrs_tile"]), sensor=active_sensor)
            d_str = str(row["date_str"])
            cov_v = float(row["coverage_pct"]) if ("coverage_pct" in row and pd.notna(row["coverage_pct"])) else 100.0
            cov_suffix = f" · {cov_v:.0f}% AOI" if cov_v < 99.5 else ""
            if active_sensor == SENSOR_S1 or pd.isna(row["cloud_cover"]):
                scene_labels.append(
                    t("scene_option_sar_fmt", date=d_str, tile=tile_lbl) + cov_suffix
                )
                scene_pill_labels.append(f"{d_str} · SAR{cov_suffix}")
            else:
                cld_v = float(row["cloud_cover"])
                scene_labels.append(
                    t(
                        "scene_option_fmt",
                        date=d_str,
                        cloud=cld_v,
                        tile=tile_lbl,
                    )
                    + cov_suffix
                )
                scene_pill_labels.append(f"{d_str} · {cld_v:.0f}%{cov_suffix}")
        if active_sensor != SENSOR_S1 and summary_df["cloud_cover"].notna().any():
            cand_idx = int(summary_df["cloud_cover"].reset_index(drop=True).idxmin())
            if 0 <= cand_idx < len(items):
                default_scene_idx = cand_idx

    # =======================================================================
    # WORKSPACE 1: POSNETKI, ANALIZE IN RELIEF (MERGED WS 1 + WS 2)
    # =======================================================================
    if active_ws == "ws_explore":
        has_scenes = bool(search_performed and items and not summary_df.empty)
        _gee_scene_res = st.session_state.get("ws1_scene_gee_tile_res")
        has_gee_scene = bool(
            ws1_use_gee_auto and isinstance(_gee_scene_res, dict) and _gee_scene_res.get("tile_url")
        )
        has_ws1_output = has_scenes or has_gee_scene
        _ws1_loc_lbl = str(st.session_state.get("active_location_label") or f"{center_lat:.3f}°, {center_lon:.3f}°")
        _ws1_scene_word = "posnetkov" if lang == "sl" else "scenes"
        if has_gee_scene:
            _ws1_exp_lbl = (
                f"{t('ws1_aoi_panel_empty')} · {_ws1_loc_lbl} "
                f"({area_km2:.1f} km²) · {sensor_cfg['short_name']} · GEE ({_gee_scene_res['n_scenes']} {_ws1_scene_word})"
            )
        elif has_scenes:
            _ws1_exp_lbl = (
                f"{t('ws1_aoi_panel_empty')} · {_ws1_loc_lbl} "
                f"({area_km2:.1f} km²) · {active_sensor_cfg['short_name']} · {len(items)} {_ws1_scene_word}"
            )
        else:
            _ws1_exp_lbl = t("ws1_aoi_panel_empty")

        def _run_ws1_scene_search() -> None:
            if bbox_4326 is None:
                st.warning(t("t3_no_aoi_warn"))
                return
            if ws1_use_gee_auto:
                with st.spinner(
                    t("ws1_gee_spinner", lang=lang, sensor=sensor_cfg["short_name"], area=area_km2)
                ):
                    try:
                        _vm_def = "VV" if sensor == SENSOR_S1 else "RGB"
                        _res_g = gee_build_composite_and_tiles(
                            bbox_4326,
                            sensor=sensor,
                            start_date=st.session_state.get("search_start_date", start_date),
                            end_date=st.session_state.get("search_end_date", end_date),
                            max_cloud_pct=float(st.session_state.get("search_max_cloud", max_cloud_cover)),
                            vis_mode=_vm_def,
                            polygon_geojson=aoi_polygon_4326,
                        )
                        st.session_state["ws1_scene_gee_tile_res"] = _res_g
                        st.session_state["_ws1_search_nonce"] = int(st.session_state.get("_ws1_search_nonce", 0)) + 1
                        st.rerun(scope="app")
                    except Exception as exc:
                        st.error(f"GEE: {exc}")
                return
            with st.spinner(t("spinner_search", sensor=sensor_cfg["short_name"])):
                try:
                    _execute_stac_search(
                        sensor=sensor,
                        bbox_4326=bbox_4326,
                        bbox_3794=bbox_3794,
                        aoi_polygon_4326=aoi_polygon_4326,
                        area_km2=area_km2,
                        start_date=st.session_state.get("search_start_date", start_date),
                        end_date=st.session_state.get("search_end_date", end_date),
                        max_cloud_cover=float(st.session_state.get("search_max_cloud", max_cloud_cover)),
                        exclude_l7_slc_off=bool(exclude_l7_slc_off),
                        exclude_partial_swaths=bool(exclude_partial_swaths),
                        interval_mode=active_interval,
                        limit=None,
                    )
                    st.session_state["_ws1_search_nonce"] = int(st.session_state.get("_ws1_search_nonce", 0)) + 1
                    st.rerun(scope="app")
                except Exception as exc:
                    st.error(t("search_error", err=exc))

        with st.expander(_ws1_exp_lbl, expanded=True):
            if not has_ws1_output:
                st.info(t("onboarding_info"))
            _render_interactive_aoi_section(
                aoi_mode_key=aoi_mode_key,
                center_lat=center_lat,
                center_lon=center_lon,
                bbox_3794=bbox_3794,
                bbox_4326=bbox_4326,
                aoi_polygon_4326=aoi_polygon_4326,
                lang=lang,
            )

            # Kompaktna vrstica datumov in oblačnosti neposredno v zgornjem iskalnem oknu
            _ws1_today = date.today()
            _ws1_def_start = _ws1_today - timedelta(days=60)
            _canon_ws1_start = _clamp_date(
                st.session_state.get("search_start_date"),
                HISTORICAL_MIN_DATE,
                _ws1_today,
                fallback=_ws1_def_start,
            )
            _canon_ws1_end = _clamp_date(
                st.session_state.get("search_end_date"),
                HISTORICAL_MIN_DATE,
                _ws1_today,
                fallback=_ws1_today,
            )
            st.session_state["search_start_date"] = _canon_ws1_start
            st.session_state["search_end_date"] = _canon_ws1_end
            if not isinstance(st.session_state.get("ws1_start_date"), date):
                st.session_state["ws1_start_date"] = _canon_ws1_start
            else:
                _clamp_session_date("ws1_start_date", _canon_ws1_start, HISTORICAL_MIN_DATE, _ws1_today)
            if not isinstance(st.session_state.get("ws1_end_date"), date):
                st.session_state["ws1_end_date"] = _canon_ws1_end
            else:
                _clamp_session_date("ws1_end_date", _canon_ws1_end, HISTORICAL_MIN_DATE, _ws1_today)
            if "ws1_max_cloud" not in st.session_state:
                st.session_state["ws1_max_cloud"] = int(st.session_state.get("search_max_cloud", max_cloud_cover))
            else:
                st.session_state["ws1_max_cloud"] = max(0, min(100, int(st.session_state["ws1_max_cloud"])))

            if sensor == SENSOR_S1:
                _wc1, _wc2 = st.columns(2)
            else:
                _wc1, _wc2, _wc3 = st.columns([1.0, 1.0, 1.35])
            with _wc1:
                _ws1_s_ret = st.date_input(
                    t("start_date_label"),
                    min_value=HISTORICAL_MIN_DATE,
                    max_value=_ws1_today,
                    key="ws1_start_date",
                    on_change=_sync_start_date_state,
                    args=("ws1_start_date",),
                )
                if isinstance(_ws1_s_ret, date):
                    st.session_state["search_start_date"] = _ws1_s_ret
                    st.session_state["sidebar_start_date"] = _ws1_s_ret
            with _wc2:
                _ws1_e_ret = st.date_input(
                    t("end_date_label"),
                    min_value=HISTORICAL_MIN_DATE,
                    max_value=_ws1_today,
                    key="ws1_end_date",
                    on_change=_sync_end_date_state,
                    args=("ws1_end_date",),
                )
                if isinstance(_ws1_e_ret, date):
                    st.session_state["search_end_date"] = _ws1_e_ret
                    st.session_state["sidebar_end_date"] = _ws1_e_ret
            if sensor != SENSOR_S1:
                with _wc3:
                    st.slider(
                        t("max_cloud_label"),
                        min_value=0,
                        max_value=100,
                        step=1,
                        key="ws1_max_cloud",
                        on_change=_sync_max_cloud_state,
                        args=("ws1_max_cloud",),
                    )

            if ws1_use_gee_auto:
                st.success(t("ws1_gee_auto_badge", lang=lang))
            elif ws1_needs_gee_prompt:
                st.warning(
                    t(
                        "ws1_gee_required_hint",
                        lang=lang,
                        area=area_km2,
                        sensor=sensor_cfg["short_name"],
                    )
                )

            # 1-klik gumb za iskanje posnetkov (v GEE načinu je enoten gumb neposredno v spodnjem zavihku)
            if not ws1_use_gee_auto:
                search_clicked = st.button(
                    t("btn_search"),
                    type="primary",
                    width="stretch",
                    disabled=(not can_search) or ws1_needs_gee_prompt,
                    key="ws1_search_btn",
                )
                if search_clicked:
                    _run_ws1_scene_search()

        @st.fragment
        def _render_ws1_analysis_tabs() -> None:
            ws1_scene_tab, ws2_idx_tab, ws2_comp_tab, ws2_rel_tab = st.tabs(
                [
                    t("ws1_sub_scene"),
                    t("ws2_sub_indices"),
                    t("ws2_sub_composite"),
                    t("ws2_sub_relief"),
                ]
            )

            # -------------------------------------------------------------------
            # PODZAVIHEK 1.1: POSNETEK (RGB / NIR / SWIR / SAR)
            # -------------------------------------------------------------------
            with ws1_scene_tab:
                if ws1_use_gee_auto:
                    _render_ws1_gee_composite_panel(
                        sensor=sensor,
                        bbox_4326=bbox_4326,
                        aoi_polygon_4326=aoi_polygon_4326,
                        center_lat=center_lat,
                        center_lon=center_lon,
                        area_km2=area_km2,
                        start_date=st.session_state.get("search_start_date", start_date),
                        end_date=st.session_state.get("search_end_date", end_date),
                        max_cloud_cover=float(st.session_state.get("search_max_cloud", max_cloud_cover)),
                        lang=lang,
                        key_prefix="ws1_scene",
                    )
                elif ws1_needs_gee_prompt:
                    st.warning(
                        t(
                            "ws1_gee_required_hint",
                            lang=lang,
                            area=area_km2,
                            sensor=sensor_cfg["short_name"],
                        )
                    )
                elif not has_scenes:
                    if search_performed:
                        st.warning(t("no_scenes_warn"))
                    else:
                        st.info(t("need_search_first"))
                    if st.button(
                        t("ws1_quick_search_btn"),
                        type="primary",
                        width="stretch",
                        disabled=not can_search,
                        key="ws1_scene_quick_search_btn",
                    ):
                        _run_ws1_scene_search()
                else:
                    st.subheader(
                        t("t1_found_header", sensor=active_sensor_cfg["short_name"], n=len(items))
                    )
                    st.caption(_format_interval_summary_caption(summary_df, lang=lang))

                    if active_sensor == SENSOR_S1:
                        cloud_col = pd.Series(["— (SAR)"] * len(summary_df))
                    elif active_sensor in MODIS_SENSORS:
                        cloud_col = pd.Series(["— (8-dnevni)" if lang == "sl" else "— (8-day)"] * len(summary_df))
                    else:
                        cloud_col = summary_df["cloud_cover"].round(2)

                    cov_col = (
                        summary_df["coverage_pct"].round(1)
                        if "coverage_pct" in summary_df.columns
                        else pd.Series([100.0] * len(summary_df))
                    )

                    display_df = pd.DataFrame(
                        {
                            t("col_date"): summary_df["date_str"],
                            t("col_coverage"): cov_col,
                            t("col_cloud"): cloud_col,
                            t("col_tile"): summary_df["mgrs_tile"].apply(
                                lambda v: _format_tile_label(str(v), sensor=active_sensor)
                            ),
                            t("col_platform"): summary_df["platform"],
                            t("col_id"): summary_df["id"],
                        }
                    )
                    st.caption(t("scene_table_tap_hint"))
                    tbl_event = st.dataframe(
                        display_df,
                        width="stretch",
                        hide_index=True,
                        height=min(310, 42 + 35 * len(display_df)),
                        on_select="rerun",
                        selection_mode="single-row",
                        key=f"tab1_scene_table_{active_sensor}",
                    )
                    sel_tbl_rows = (
                        list(tbl_event.selection.rows)
                        if (tbl_event is not None and hasattr(tbl_event, "selection") and tbl_event.selection)
                        else []
                    )
                    tbl_sync_key = f"__tab1_tbl_last_row_{active_sensor}"
                    if sel_tbl_rows:
                        row_idx = int(sel_tbl_rows[0])
                        if 0 <= row_idx < len(items) and st.session_state.get(tbl_sync_key) != row_idx:
                            st.session_state[f"tab1_scene_select_{active_sensor}"] = row_idx
                            st.session_state[tbl_sync_key] = row_idx
                    elif tbl_sync_key in st.session_state:
                        st.session_state[tbl_sync_key] = None

                    st.subheader(t("t1_vis_header"))

                    is_sar_active = active_sensor == SENSOR_S1
                    is_modis_lst_active = active_sensor == SENSOR_MODIS_LST
                    vis_specs = (
                        SAR_VIS_SPECS
                        if is_sar_active
                        else (MODIS_LST_VIS_SPECS if is_modis_lst_active else OPTICAL_COMPOSITE_SPECS)
                    )

                    with st.container(border=True):
                        col_sel, col_vis = st.columns([1.35, 0.9])
                        with col_sel:
                            selected_idx = _scene_touch_picker(
                                t("scene_select_label"),
                                num_scenes=len(items),
                                default_idx=default_scene_idx,
                                scene_labels=scene_labels,
                                pill_labels=scene_pill_labels,
                                key=f"tab1_scene_select_{active_sensor}",
                                lang=lang,
                            )
                        with col_vis:
                            vis_code = _touch_selector(
                                t("composite_select_label"),
                                options=list(vis_specs.keys()),
                                default=list(vis_specs.keys())[0],
                                format_func=lambda code, _lang=lang, _vs=vis_specs: t(
                                    _vs[code]["pill_key"], lang=_lang
                                ),
                                key=f"tab1_vis_select_{active_sensor}",
                            )

                        vis_spec = vis_specs[vis_code]
                        st.caption(t(vis_spec["desc_key"]))

                        if 0 <= selected_idx < len(summary_df) and "coverage_pct" in summary_df.columns:
                            _sel_cov_val = summary_df.iloc[selected_idx]["coverage_pct"]
                            if pd.notna(_sel_cov_val) and float(_sel_cov_val) < 95.0:
                                st.info(t("swath_partial_notice", cov=_safe_float(_sel_cov_val, 0.0)))

                        load_clicked = st.button(
                            t("btn_load_scene"),
                            type="primary",
                            width="stretch",
                            key="tab1_load_btn",
                        )

                    if load_clicked and active_bbox is not None:
                        chosen_item = items[selected_idx]
                        chosen_row = summary_df.iloc[selected_idx]
                        req_bands: list[str] = list(vis_spec["bands"])
                        safe_res_ws1 = _safe_float(
                            selected_resolution,
                            1000.0
                            if is_modis_lst_active
                            else (30.0 if active_sensor == SENSOR_LANDSAT else 10.0),
                        )
                        if is_modis_lst_active:
                            safe_res_ws1 = max(1000.0, float(safe_res_ws1))

                        with st.spinner(
                            t(
                                "spinner_load_scene",
                                bands=", ".join(req_bands),
                                date=chosen_row["date_str"],
                                crs=target_crs,
                                res=int(safe_res_ws1),
                            )
                        ):
                            try:
                                st.session_state["loaded_scene_ds"] = None
                                st.session_state["loaded_scene_display_ds"] = None
                                st.session_state["loaded_scene_overlay_cache"] = None
                                st.session_state["loaded_tif_bytes"] = None
                                gc.collect()

                                use_pan_buf = bool(st.session_state.get("expand_pan_buffer", True))
                                if use_pan_buf:
                                    load_bbox = expand_bbox_for_panning(
                                        active_bbox, buffer_factor=0.35, max_area_km2=None
                                    )
                                    ds_display = load_scene(
                                        sensor=active_sensor,
                                        item=chosen_item,
                                        bbox_4326=load_bbox,
                                        bands=req_bands,
                                        target_epsg=target_crs,
                                        resolution=safe_res_ws1,
                                        aoi_polygon_4326=None,
                                    )
                                    if is_modis_lst_active and vis_code == "LST_DELTA":
                                        if "LST" not in ds_display.data_vars or "LST_Night" not in ds_display.data_vars:
                                            raise ValueError(
                                                "Izbrani posnetek MODIS 11A2 nima obeh slojev (LST_Day_1km in LST_Night_1km) za izračun razlike ΔT."
                                                if lang == "sl"
                                                else "Selected MODIS 11A2 scene is missing LST_Day_1km or LST_Night_1km for ΔT calculation."
                                            )
                                        _delta_disp = (ds_display["LST"] - ds_display["LST_Night"]).astype("float32")
                                        _delta_disp = _delta_disp.rio.write_crs(target_crs, inplace=False).rio.write_nodata(np.nan, inplace=False)
                                        _delta_disp.attrs = {
                                            **(getattr(ds_display["LST"], "attrs", {}) or {}),
                                            "units": "°C",
                                            "long_name": "LST Day - Night (°C)",
                                        }
                                        ds_display["LST_Delta"] = _delta_disp
                                    ds_loaded = _clip_raster_to_exact_aoi(
                                        ds_display, active_bbox, active_polygon
                                    )
                                else:
                                    ds_loaded = load_scene(
                                        sensor=active_sensor,
                                        item=chosen_item,
                                        bbox_4326=active_bbox,
                                        bands=req_bands,
                                        target_epsg=target_crs,
                                        resolution=safe_res_ws1,
                                        aoi_polygon_4326=active_polygon,
                                    )
                                    if is_modis_lst_active and vis_code == "LST_DELTA":
                                        if "LST" not in ds_loaded.data_vars or "LST_Night" not in ds_loaded.data_vars:
                                            raise ValueError(
                                                "Izbrani posnetek MODIS 11A2 nima obeh slojev (LST_Day_1km in LST_Night_1km) za izračun razlike ΔT."
                                                if lang == "sl"
                                                else "Selected MODIS 11A2 scene is missing LST_Day_1km or LST_Night_1km for ΔT calculation."
                                            )
                                        _delta_load = (ds_loaded["LST"] - ds_loaded["LST_Night"]).astype("float32")
                                        _delta_load = _delta_load.rio.write_crs(target_crs, inplace=False).rio.write_nodata(np.nan, inplace=False)
                                        _delta_load.attrs = {
                                            **(getattr(ds_loaded["LST"], "attrs", {}) or {}),
                                            "units": "°C",
                                            "long_name": "LST Day - Night (°C)",
                                        }
                                        ds_loaded["LST_Delta"] = _delta_load
                                    ds_display = ds_loaded

                                var_names = (
                                    list(vis_spec["var_names"])
                                    if (is_sar_active or is_modis_lst_active)
                                    else list(req_bands)
                                )
                                _check_vars = [v for v in var_names if v in ds_loaded.data_vars] or list(
                                    ds_loaded.data_vars
                                )
                                if _check_vars:
                                    _v_mask = np.ones(ds_loaded[_check_vars[0]].shape, dtype=bool)
                                    for _vn in _check_vars:
                                        _arr_v = np.asarray(ds_loaded[_vn].values)
                                        _v_mask &= np.isfinite(_arr_v)
                                    loaded_valid_pct = float(
                                        100.0 * np.count_nonzero(_v_mask) / max(_v_mask.size, 1)
                                    )
                                else:
                                    loaded_valid_pct = 0.0

                                _export_ds = (
                                    ds_loaded[var_names]
                                    if (
                                        is_modis_lst_active
                                        and var_names
                                        and all(v in ds_loaded.data_vars for v in var_names)
                                    )
                                    else ds_loaded
                                )
                                tif_bytes = export_to_geotiff_bytes(_export_ds, target_epsg=target_crs)
                                epsg_num = target_crs.replace("EPSG:", "")
                                prefix = active_sensor_cfg["file_prefix"]
                                tif_filename = (
                                    f"{prefix}_{chosen_row['date_str']}_{vis_code}_"
                                    f"EPSG{epsg_num}_{int(safe_res_ws1)}m.tif"
                                )

                                raw_cc = chosen_row.get("cloud_cover") if hasattr(chosen_row, "get") else chosen_row["cloud_cover"]
                                _lst_stats_val = (
                                    _compute_modis_lst_stats_and_range(ds_loaded[var_names[0]], vis_code)
                                    if (
                                        is_modis_lst_active
                                        and var_names
                                        and var_names[0] in ds_loaded.data_vars
                                    )
                                    else None
                                )
                                st.session_state["loaded_scene_ds"] = ds_loaded
                                st.session_state["loaded_scene_display_ds"] = ds_display
                                st.session_state["loaded_scene_meta"] = {
                                    "sensor": active_sensor,
                                    "sensor_name": active_sensor_cfg["short_name"],
                                    "date_str": str(chosen_row["date_str"]),
                                    "cloud_cover": (
                                        None
                                        if raw_cc is None or pd.isna(raw_cc)
                                        else _safe_float(raw_cc, 0.0)
                                    ),
                                    "mgrs_tile": _format_tile_label(
                                        str(chosen_row["mgrs_tile"]), sensor=active_sensor
                                    ),
                                    "platform": str(chosen_row["platform"]),
                                    "scene_id": str(chosen_row["id"]),
                                    "crs": target_crs,
                                    "resolution_m": int(safe_res_ws1),
                                    "bands": var_names,
                                    "vis_code": vis_code,
                                    "area_km2": _safe_float(st.session_state.get("search_area_km2"), _safe_float(area_km2, 0.0)),
                                    "expanded_pan": use_pan_buf,
                                    "valid_pct": round(loaded_valid_pct, 1),
                                    "lst_stats": _lst_stats_val,
                                }
                                st.session_state["loaded_tif_bytes"] = tif_bytes
                                st.session_state["loaded_tif_filename"] = tif_filename
                                if loaded_valid_pct < 5.0:
                                    st.warning(
                                        t(
                                            "t1_empty_nodata_warn",
                                            date=str(chosen_row["date_str"]),
                                            pct=loaded_valid_pct,
                                        )
                                    )
                                gc.collect()
                            except Exception as exc:
                                st.error(t("load_scene_error", err=exc))

                    _render_tab1_scene_viewer_fragment(
                        active_sensor=active_sensor,
                        active_bbox=active_bbox,
                        active_polygon=active_polygon,
                        bbox_3794=bbox_3794,
                        center_lat=center_lat,
                        center_lon=center_lon,
                        lang=lang,
                    )

            # -------------------------------------------------------------------
            # PODZAVIHEK 1.2: SPEKTRALNI INDEKSI, NDSI SNEG, LST °C, SAR & RABA TAL
            # -------------------------------------------------------------------
            with ws2_idx_tab:
                if ws1_use_gee_auto:
                    _render_ws1_gee_index_panel(
                        sensor=sensor,
                        bbox_4326=bbox_4326,
                        aoi_polygon_4326=aoi_polygon_4326,
                        center_lat=center_lat,
                        center_lon=center_lon,
                        area_km2=area_km2,
                        start_date=st.session_state.get("search_start_date", start_date),
                        end_date=st.session_state.get("search_end_date", end_date),
                        max_cloud_cover=float(st.session_state.get("search_max_cloud", max_cloud_cover)),
                        lang=lang,
                    )
                elif ws1_needs_gee_prompt:
                    st.warning(
                        t(
                            "ws1_gee_required_hint",
                            lang=lang,
                            area=area_km2,
                            sensor=sensor_cfg["short_name"],
                        )
                    )
                elif not search_performed or not items or summary_df.empty:
                    st.subheader(t("t2_sar_header") if active_sensor == SENSOR_S1 else t("t2_header"))
                    st.info(t("need_search_first"))
                    if st.button(
                        t("ws1_quick_search_btn"),
                        type="primary",
                        width="stretch",
                        disabled=not can_search,
                        key="ws1_idx_quick_search_btn",
                    ):
                        _run_ws1_scene_search()
                    with st.container(border=True):
                        st.markdown(f"**{t('snow_presets_header')}**")
                        st.caption(t("snow_presets_hint"))
                        sp_cols = st.columns(3)
                        for sp_col, (sp_key, sp_spec) in zip(sp_cols, SNOW_GLACIER_PRESETS.items()):
                            with sp_col:
                                st.button(
                                    t(sp_spec["label_key"]),
                                    width="stretch",
                                    key=f"tab2_empty_snow_preset_{sp_key}",
                                    on_click=_apply_snow_glacier_preset,
                                    args=(sp_key,),
                                )
                        st.markdown(f"**{t('continental_presets_header')}**")
                        cp2_cols = st.columns(3)
                        for cp2_col, (cp2_key, cp2_spec) in zip(cp2_cols, CONTINENTAL_POLAR_PRESETS.items()):
                            with cp2_col:
                                st.button(
                                    t(cp2_spec["label_key"]),
                                    width="stretch",
                                    key=f"tab2_empty_continental_preset_{cp2_key}",
                                    on_click=_apply_continental_preset,
                                    args=(cp2_key,),
                                )

                # --- Način 2A: Sentinel-1 SAR Water / Flood Mask ---
                elif active_sensor == SENSOR_S1:
                    st.subheader(t("t2_sar_header"))
                    st.caption(t("t2_sar_caption"))

                    with st.container(border=True):
                        col_s1_sc, col_s1_btn = st.columns([1.45, 0.85], vertical_alignment="bottom")
                        with col_s1_sc:
                            t2_sar_idx = _scene_touch_picker(
                                t("scene_select_label"),
                                num_scenes=len(items),
                                default_idx=default_scene_idx,
                                scene_labels=scene_labels,
                                pill_labels=scene_pill_labels,
                                key="tab2_sar_scene_select",
                                lang=lang,
                            )
                        with col_s1_btn:
                            t2_sar_clicked = st.button(
                                t("btn_compute_sar_water"),
                                type="primary",
                                width="stretch",
                                key="tab2_sar_compute_btn",
                            )

                    if t2_sar_clicked and active_bbox is not None:
                        chosen_item = items[t2_sar_idx]
                        chosen_row = summary_df.iloc[t2_sar_idx]
                        with st.spinner(
                            t("spinner_index", bands="VV [dB]", idx="SAR Water Mask", date=chosen_row["date_str"])
                        ):
                            try:
                                st.session_state["tab2_sar_ds"] = None
                                st.session_state["tab2_sar_display_ds"] = None
                                gc.collect()

                                use_pan_buf_s1 = bool(st.session_state.get("expand_pan_buffer", True))
                                if use_pan_buf_s1:
                                    s1_load_bbox = expand_bbox_for_panning(
                                        active_bbox, buffer_factor=0.35, max_area_km2=None
                                    )
                                    ds_vv_disp = load_scene(
                                        sensor=SENSOR_S1,
                                        item=chosen_item,
                                        bbox_4326=s1_load_bbox,
                                        bands=["vv"],
                                        target_epsg=target_crs,
                                        resolution=float(selected_resolution),
                                        aoi_polygon_4326=None,
                                    )
                                    ds_vv = _clip_raster_to_exact_aoi(
                                        ds_vv_disp, active_bbox, active_polygon
                                    )
                                else:
                                    ds_vv = load_scene(
                                        sensor=SENSOR_S1,
                                        item=chosen_item,
                                        bbox_4326=active_bbox,
                                        bands=["vv"],
                                        target_epsg=target_crs,
                                        resolution=float(selected_resolution),
                                        aoi_polygon_4326=active_polygon,
                                    )
                                    ds_vv_disp = ds_vv

                                st.session_state["tab2_sar_ds"] = ds_vv
                                st.session_state["tab2_sar_display_ds"] = ds_vv_disp
                                st.session_state["tab2_sar_meta"] = {
                                    "date_str": str(chosen_row["date_str"]),
                                    "mgrs_tile": _format_tile_label(str(chosen_row["mgrs_tile"]), sensor=SENSOR_S1),
                                    "crs": target_crs,
                                    "resolution_m": int(selected_resolution),
                                    "scene_id": str(chosen_row["id"]),
                                }
                                gc.collect()
                            except Exception as exc:
                                st.error(t("index_error", err=exc))

                    _render_tab2_sar_viewer_fragment(
                        active_bbox=active_bbox,
                        active_polygon=active_polygon,
                        bbox_3794=bbox_3794,
                        center_lat=center_lat,
                        center_lon=center_lon,
                        lang=lang,
                    )

                # --- Način 2B: Optični spektralni indeksi, NDSI sneg, LST °C + Spektralni podpis & Raba tal ---
                else:
                    t2_opt_indices = list(dict.fromkeys(_get_optical_index_keys(active_sensor)))
                    with st.container(border=True):
                        col_s2, col_idx2 = st.columns([1.2, 1.15], gap="small", vertical_alignment="bottom")
                        with col_s2:
                            t2_scene_idx = _scene_touch_picker(
                                t("scene_select_label"),
                                num_scenes=len(items),
                                default_idx=default_scene_idx,
                                scene_labels=scene_labels,
                                pill_labels=scene_pill_labels,
                                key=f"tab2_scene_select_{active_sensor}",
                                lang=lang,
                            )
                        with col_idx2:
                            t2_idx_wkey = f"tab2_index_select_{active_sensor}"
                            _pend_t2_idx = st.session_state.pop("tab2_index_select_pending", None)
                            if _pend_t2_idx in t2_opt_indices:
                                st.session_state[t2_idx_wkey] = _pend_t2_idx
                            elif (
                                t2_idx_wkey in st.session_state
                                and st.session_state[t2_idx_wkey] not in t2_opt_indices
                            ):
                                del st.session_state[t2_idx_wkey]
                            t2_index_key = st.selectbox(
                                t("index_select_label"),
                                options=t2_opt_indices,
                                index=0,
                                format_func=lambda k, _l=lang: _fmt_index_selectbox_opt(k, _l),
                                key=t2_idx_wkey,
                            )

                        _render_index_info_card(t2_index_key, lang=lang, active_sensor=active_sensor)
                        _render_all_indices_guide_expander(lang=lang)

                        # Hitri 1-klik ledeniški / snežni primeri (Triglav/Kanin, Pasterze, Aletsch)
                        with st.expander(t("snow_presets_header"), expanded=(t2_index_key == "NDSI")):
                            st.caption(t("snow_presets_hint"))
                            sp_c1, sp_c2, sp_c3 = st.columns(3)
                            for sp_col, (sp_key, sp_spec) in zip(
                                (sp_c1, sp_c2, sp_c3), SNOW_GLACIER_PRESETS.items()
                            ):
                                with sp_col:
                                    st.button(
                                        t(sp_spec["label_key"]),
                                        width="stretch",
                                        key=f"tab2_idx_snow_preset_{sp_key}",
                                        on_click=_apply_snow_glacier_preset,
                                        args=(sp_key,),
                                    )

                        t2_ndsi_thr = 0.40
                        t2_use_dem_snow = True
                        if t2_index_key == "NDSI":
                            sn_c1, sn_c2 = st.columns([1.15, 1.0], vertical_alignment="center")
                            with sn_c1:
                                t2_ndsi_thr = st.slider(
                                    t("snow_ndsi_thr_label"),
                                    min_value=0.20,
                                    max_value=0.65,
                                    value=0.40,
                                    step=0.05,
                                    help=t("snow_ndsi_thr_help"),
                                    key="tab2_ndsi_thresh",
                                )
                            with sn_c2:
                                t2_use_dem_snow = st.checkbox(
                                    t("snow_use_dem_label"),
                                    value=True,
                                    help=t("snow_use_dem_help"),
                                    key="tab2_ndsi_use_dem",
                                )

                        col_scl2, col_btn2 = st.columns([1.15, 1.0], vertical_alignment="center")
                        with col_scl2:
                            t2_mask_clouds = st.checkbox(
                                t("scl_toggle_label"),
                                value=True,
                                help=t("scl_toggle_help"),
                                key="tab2_scl_mask",
                            )
                        with col_btn2:
                            t2_compute_clicked = st.button(
                                t("btn_compute_index"),
                                type="primary",
                                width="stretch",
                                key="tab2_compute_btn",
                            )

                    if t2_compute_clicked and active_bbox is not None:
                        chosen_item = items[t2_scene_idx]
                        chosen_row = summary_df.iloc[t2_scene_idx]
                        req_bands = get_required_bands_for_sensor(
                            active_sensor, t2_index_key, include_cloud_mask=t2_mask_clouds
                        )
                        if t2_index_key == "NDSI" and "B08" not in req_bands:
                            req_bands.append("B08")
                        # Always fetch RGB bands alongside the index so toggleable RGB is ready on the Slippy Map
                        if active_sensor != SENSOR_MODIS_LST:
                            for rgb_b in ("B04", "B03", "B02"):
                                if rgb_b not in req_bands:
                                    req_bands.append(rgb_b)

                        with st.spinner(
                            t("spinner_index", bands=", ".join(req_bands), idx=t2_index_key, date=chosen_row["date_str"])
                        ):
                            try:
                                st.session_state["tab2_index_da"] = None
                                st.session_state["tab2_index_display_da"] = None
                                st.session_state["tab2_index_overlay_cache"] = None
                                st.session_state["tab2_tif_bytes"] = None
                                st.session_state["tab2_snow_mask_da"] = None
                                st.session_state["tab2_snow_display_da"] = None
                                st.session_state["tab2_snow_stats"] = None
                                st.session_state["tab2_snow_tif_bytes"] = None
                                st.session_state["tab2_snow_tif_filename"] = None
                                gc.collect()

                                use_pan_buf_t2 = bool(st.session_state.get("expand_pan_buffer", True))
                                if use_pan_buf_t2:
                                    t2_load_bbox = expand_bbox_for_panning(
                                        active_bbox, buffer_factor=0.35, max_area_km2=None
                                    )
                                    ds_raw = load_scene(
                                        sensor=active_sensor,
                                        item=chosen_item,
                                        bbox_4326=t2_load_bbox,
                                        bands=req_bands,
                                        target_epsg=target_crs,
                                        resolution=float(selected_resolution),
                                        aoi_polygon_4326=None,
                                    )
                                    ds_masked, _ = apply_cloud_mask(
                                        ds_raw, mask_clouds=t2_mask_clouds, sensor=active_sensor
                                    )
                                    index_display_da = compute_index(ds_masked, t2_index_key)
                                    index_da = _clip_raster_to_exact_aoi(
                                        index_display_da, active_bbox, active_polygon
                                    )
                                else:
                                    ds_raw = load_scene(
                                        sensor=active_sensor,
                                        item=chosen_item,
                                        bbox_4326=active_bbox,
                                        bands=req_bands,
                                        target_epsg=target_crs,
                                        resolution=float(selected_resolution),
                                        aoi_polygon_4326=active_polygon,
                                    )
                                    ds_masked, _ = apply_cloud_mask(
                                        ds_raw, mask_clouds=t2_mask_clouds, sensor=active_sensor
                                    )
                                    index_da = compute_index(ds_masked, t2_index_key)
                                    index_display_da = index_da

                                rgb_overlay_uri_t2: str | None = None
                                rgb_overlay_bnds_t2: list[list[float]] | None = None
                                if all(b in ds_raw.data_vars for b in ("B04", "B03", "B02")):
                                    try:
                                        rgb_overlay_uri_t2, rgb_overlay_bnds_t2 = raster_to_map_overlay_png(
                                            ds_raw,
                                            src_epsg=target_crs,
                                            is_rgb=True,
                                            bands=["B04", "B03", "B02"],
                                            use_percentile_stretch=True,
                                            max_width=1400,
                                        )
                                    except Exception:
                                        pass

                                snow_mask_da_res = None
                                snow_display_da_res = None
                                snow_stats_res = None
                                snow_tif_bytes_res = None
                                snow_tif_fname_res = None
                                if t2_index_key == "NDSI":
                                    dem_da_snow = (
                                        load_copernicus_dem(
                                            bbox_4326=active_bbox,
                                            target_epsg=target_crs,
                                            resolution=30.0,
                                            aoi_polygon_4326=active_polygon,
                                        )
                                        if t2_use_dem_snow
                                        else None
                                    )
                                    if use_pan_buf_t2:
                                        snow_display_da_res, _ = compute_snow_glacier_stats(
                                            ds_masked,
                                            dem_da=None,
                                            ndsi_thresh=float(t2_ndsi_thr),
                                            resolution_m=float(selected_resolution),
                                        )
                                        ds_aoi_snow = _clip_raster_to_exact_aoi(
                                            ds_masked, active_bbox, active_polygon
                                        )
                                        snow_mask_da_res, snow_stats_res = compute_snow_glacier_stats(
                                            ds_aoi_snow,
                                            dem_da=dem_da_snow,
                                            ndsi_thresh=float(t2_ndsi_thr),
                                            resolution_m=float(selected_resolution),
                                        )
                                    else:
                                        snow_mask_da_res, snow_stats_res = compute_snow_glacier_stats(
                                            ds_masked,
                                            dem_da=dem_da_snow,
                                            ndsi_thresh=float(t2_ndsi_thr),
                                            resolution_m=float(selected_resolution),
                                        )
                                        snow_display_da_res = snow_mask_da_res
                                    snow_tif_bytes_res = export_to_geotiff_bytes(
                                        snow_mask_da_res, target_epsg=target_crs
                                    )
                                    epsg_num_sn = target_crs.replace("EPSG:", "")
                                    prefix_sn = active_sensor_cfg["file_prefix"]
                                    snow_tif_fname_res = (
                                        f"{prefix_sn}_{chosen_row['date_str']}_SNOW_MASK_NDSI_"
                                        f"EPSG{epsg_num_sn}_{selected_resolution}m.tif"
                                    )
                                    del dem_da_snow

                                stats = compute_index_stats(index_da, resolution_m=float(selected_resolution))
                                del ds_raw, ds_masked
                                gc.collect()

                                tif_bytes = export_to_geotiff_bytes(index_da, target_epsg=target_crs)
                                epsg_num = target_crs.replace("EPSG:", "")
                                prefix = active_sensor_cfg["file_prefix"]
                                tif_filename = (
                                    f"{prefix}_{chosen_row['date_str']}_{t2_index_key}_"
                                    f"EPSG{epsg_num}_{selected_resolution}m.tif"
                                )

                                st.session_state["tab2_index_da"] = index_da
                                st.session_state["tab2_index_display_da"] = index_display_da
                                st.session_state["tab2_index_stats"] = stats
                                st.session_state["tab2_index_meta"] = {
                                    "sensor": active_sensor,
                                    "sensor_name": active_sensor_cfg["short_name"],
                                    "index_key": t2_index_key,
                                    "date_str": str(chosen_row["date_str"]),
                                    "scene_id": str(chosen_row["id"]),
                                    "mgrs_tile": _format_tile_label(
                                        str(chosen_row["mgrs_tile"]), sensor=active_sensor
                                    ),
                                    "crs": target_crs,
                                    "resolution_m": int(selected_resolution),
                                    "mask_clouds": bool(t2_mask_clouds),
                                    "expanded_pan": use_pan_buf_t2,
                                    "rgb_overlay_uri": rgb_overlay_uri_t2,
                                    "rgb_overlay_bounds": rgb_overlay_bnds_t2,
                                }
                                st.session_state["tab2_tif_bytes"] = tif_bytes
                                st.session_state["tab2_tif_filename"] = tif_filename
                                st.session_state["tab2_snow_mask_da"] = snow_mask_da_res
                                st.session_state["tab2_snow_display_da"] = snow_display_da_res
                                st.session_state["tab2_snow_stats"] = snow_stats_res
                                st.session_state["tab2_snow_tif_bytes"] = snow_tif_bytes_res
                                st.session_state["tab2_snow_tif_filename"] = snow_tif_fname_res
                                gc.collect()
                            except Exception as exc:
                                st.error(t("index_error", err=exc))

                    _render_tab2_index_viewer_fragment(
                        active_sensor=active_sensor,
                        active_bbox=active_bbox,
                        active_polygon=active_polygon,
                        bbox_3794=bbox_3794,
                        center_lat=center_lat,
                        center_lon=center_lon,
                        lang=lang,
                    )

                    # --- Dodatni orodji za posamezen posnetek: Spektralni podpis & Raba tal [ha] ---
                    st.divider()
                    st.subheader(t("ws2_tools_divider"))

                    # 1) Spektralni podpis točke (Spectral Signature Profiler)
                    with st.container(border=True):
                        st.markdown(f"#### {t('sig_expander')}")
                        st.caption(t("sig_caption"))
                        sig_chosen_item = items[t2_scene_idx]
                        sig_chosen_row = summary_df.iloc[t2_scene_idx]

                        if st.button(
                            t("btn_load_sig"),
                            type="primary",
                            width="stretch",
                            key="tab2_load_sig_btn",
                        ):
                            with st.spinner(t("spinner_sig", date=sig_chosen_row["date_str"])):
                                try:
                                    st.session_state["tab2_sig_ds"] = None
                                    gc.collect()
                                    sig_bands = [b for b, _, _ in OPTICAL_SIGNATURE_BANDS]
                                    if t2_mask_clouds:
                                        sig_bands.append("QA_PIXEL" if active_sensor == SENSOR_LANDSAT else "SCL")

                                    ds_sig_raw = load_scene(
                                        sensor=active_sensor,
                                        item=sig_chosen_item,
                                        bbox_4326=active_bbox,
                                        bands=sig_bands,
                                        target_epsg=target_crs,
                                        resolution=float(selected_resolution),
                                        aoi_polygon_4326=active_polygon,
                                    )
                                    ds_sig_clean, _ = apply_cloud_mask(ds_sig_raw, mask_clouds=t2_mask_clouds)
                                    del ds_sig_raw
                                    gc.collect()

                                    st.session_state["tab2_sig_ds"] = ds_sig_clean
                                    st.session_state["tab2_sig_meta"] = {
                                        "sensor": active_sensor,
                                        "sensor_name": active_sensor_cfg["short_name"],
                                        "date_str": str(sig_chosen_row["date_str"]),
                                        "crs": target_crs,
                                        "scene_id": str(sig_chosen_row["id"]),
                                        "resolution_m": int(selected_resolution),
                                    }
                                except Exception as exc:
                                    st.error(t("sig_error", err=exc))

                        sig_ds: xr.Dataset | None = st.session_state["tab2_sig_ds"]
                        sig_meta: dict[str, Any] | None = st.session_state["tab2_sig_meta"]
                        if (
                            sig_ds is not None
                            and sig_meta is not None
                            and sig_meta.get("sensor") == active_sensor
                        ):
                            x_arr = np.asarray(sig_ds.coords["x"].values, dtype=np.float64)
                            y_arr = np.asarray(sig_ds.coords["y"].values, dtype=np.float64)
                            x_min, x_max = float(x_arr.min()), float(x_arr.max())
                            y_min, y_max = float(y_arr.min()), float(y_arr.max())
                            x_mid = 0.5 * (x_min + x_max)
                            y_mid = 0.5 * (y_min + y_max)
                            step_m = max(1.0, float(sig_meta["resolution_m"]))

                            col_sx, col_sy = st.columns(2)
                            with col_sx:
                                sample_x = st.slider(
                                    t("sig_x_label"),
                                    min_value=x_min,
                                    max_value=x_max if x_max > x_min else x_min + step_m,
                                    value=x_mid,
                                    step=step_m,
                                    format="%.0f",
                                    key=f"tab2_sig_x_{sig_meta['scene_id']}",
                                )
                            with col_sy:
                                sample_y = st.slider(
                                    t("sig_y_label"),
                                    min_value=y_min,
                                    max_value=y_max if y_max > y_min else y_min + step_m,
                                    value=y_mid,
                                    step=step_m,
                                    format="%.0f",
                                    key=f"tab2_sig_y_{sig_meta['scene_id']}",
                                )

                            sig_df = extract_spectral_signature(sig_ds, sample_x, sample_y)
                            st.caption(
                                t(
                                    "sig_snapped_caption",
                                    crs=sig_meta["crs"],
                                    x=sig_df.attrs["actual_x"],
                                    y=sig_df.attrs["actual_y"],
                                    date=sig_meta["date_str"],
                                )
                            )
                            if sig_df.empty or sig_df["reflectance"].isna().all():
                                st.warning(t("sig_nodata_warn"))
                            else:
                                sig_fig = _build_spectral_signature_chart(
                                    sig_df=sig_df,
                                    sensor_name=sig_meta["sensor_name"],
                                    date_str=sig_meta["date_str"],
                                )
                                st.plotly_chart(make_plotly_touch_safe(sig_fig, hovermode="x unified"), width="stretch", config=PLOTLY_TOUCH_SAFE_CONFIG, key="tab2_sig_plotly_chart")

                    # 2) Hitro razvrščanje rabe tal in površine v hektarjih (Quick Land-Cover Breakdown)
                    with st.container(border=True):
                        st.markdown(f"#### {t('lc_expander')}")
                        st.caption(t("lc_caption"))
                        lc_chosen_item = items[t2_scene_idx]
                        lc_chosen_row = summary_df.iloc[t2_scene_idx]

                        if st.button(
                            t("btn_compute_lc"),
                            type="primary",
                            width="stretch",
                            key="tab2_compute_lc_btn",
                        ):
                            with st.spinner(t("spinner_lc", date=lc_chosen_row["date_str"])):
                                try:
                                    st.session_state["tab2_lc_df"] = None
                                    st.session_state["tab2_lc_tif_bytes"] = None
                                    gc.collect()

                                    reuse_ds = (
                                        st.session_state["tab2_sig_ds"]
                                        if (
                                            st.session_state["tab2_sig_ds"] is not None
                                            and st.session_state["tab2_sig_meta"] is not None
                                            and st.session_state["tab2_sig_meta"].get("scene_id")
                                            == str(lc_chosen_row["id"])
                                            and st.session_state["tab2_sig_meta"].get("crs") == target_crs
                                            and st.session_state["tab2_sig_meta"].get("resolution_m")
                                            == int(selected_resolution)
                                        )
                                        else None
                                    )
                                    if reuse_ds is not None:
                                        ds_lc_clean = reuse_ds
                                    else:
                                        lc_bands = ["B03", "B04", "B08"]
                                        if t2_mask_clouds:
                                            lc_bands.append(
                                                "QA_PIXEL" if active_sensor == SENSOR_LANDSAT else "SCL"
                                            )
                                        ds_lc_raw = load_scene(
                                            sensor=active_sensor,
                                            item=lc_chosen_item,
                                            bbox_4326=active_bbox,
                                            bands=lc_bands,
                                            target_epsg=target_crs,
                                            resolution=float(selected_resolution),
                                            aoi_polygon_4326=active_polygon,
                                        )
                                        ds_lc_clean, _ = apply_cloud_mask(ds_lc_raw, mask_clouds=t2_mask_clouds)
                                        del ds_lc_raw

                                    lc_da, lc_df = compute_quick_land_cover(
                                        ds_lc_clean, resolution_m=float(selected_resolution)
                                    )
                                    if reuse_ds is None:
                                        del ds_lc_clean
                                    lc_tif = export_to_geotiff_bytes(lc_da, target_epsg=target_crs)
                                    del lc_da
                                    gc.collect()

                                    epsg_num = target_crs.replace("EPSG:", "")
                                    prefix = active_sensor_cfg["file_prefix"]
                                    st.session_state["tab2_lc_df"] = lc_df
                                    st.session_state["tab2_lc_meta"] = {
                                        "sensor": active_sensor,
                                        "date_str": str(lc_chosen_row["date_str"]),
                                        "crs": target_crs,
                                        "resolution_m": int(selected_resolution),
                                        "valid_area_ha": float(lc_df.attrs.get("valid_area_ha", 0.0)),
                                    }
                                    st.session_state["tab2_lc_tif_bytes"] = lc_tif
                                    st.session_state["tab2_lc_tif_filename"] = (
                                        f"{prefix}_{lc_chosen_row['date_str']}_LandCover_"
                                        f"EPSG{epsg_num}_{selected_resolution}m.tif"
                                    )
                                except Exception as exc:
                                    st.error(t("lc_error", err=exc))

                        lc_df_show: pd.DataFrame | None = st.session_state["tab2_lc_df"]
                        lc_meta: dict[str, Any] | None = st.session_state["tab2_lc_meta"]
                        if (
                            lc_df_show is not None
                            and lc_meta is not None
                            and lc_meta.get("sensor") == active_sensor
                        ):
                            if lc_meta["valid_area_ha"] <= 0.0:
                                st.warning(t("t2_no_valid_pixels"))
                            else:
                                lc_table = pd.DataFrame(
                                    {
                                        t("lc_col_class"): [
                                            t(f"lc_{ck}", lang=lang) for ck in lc_df_show["class_key"]
                                        ],
                                        t("lc_col_rule"): lc_df_show["rule"],
                                        t("lc_col_area"): lc_df_show["area_ha"].map(lambda v: f"{v:,.2f}"),
                                        t("lc_col_share"): lc_df_show["share_pct"].map(lambda v: f"{v:.1f} %"),
                                    }
                                )
                                st.dataframe(lc_table, width="stretch", hide_index=True)

                                lc_bar = _build_land_cover_bar_chart(
                                    lc_df=lc_df_show,
                                    date_str=lc_meta["date_str"],
                                    total_valid_ha=lc_meta["valid_area_ha"],
                                    lang=lang,
                                )
                                st.plotly_chart(make_plotly_touch_safe(lc_bar, hovermode="closest"), width="stretch", config=PLOTLY_TOUCH_SAFE_CONFIG, key="tab2_lc_bar_chart")

                                lc_tif_bytes = st.session_state["tab2_lc_tif_bytes"]
                                if lc_tif_bytes:
                                    st.download_button(
                                        label=t("btn_download_lc_tif"),
                                        data=lc_tif_bytes,
                                        file_name=st.session_state["tab2_lc_tif_filename"] or "land_cover.tif",
                                        mime="image/tiff",
                                        width="stretch",
                                    )

            # -------------------------------------------------------------------
            # PODZAVIHEK 2.2: BREZOBLAČNI MEDIANI MOZAIK OBDOBJA
            # -------------------------------------------------------------------
            with ws2_comp_tab:
                st.markdown(f"#### {t('comp_header')}")
                st.caption(t("comp_caption"))

                if ws1_use_gee_auto:
                    _render_ws1_gee_composite_panel(
                        sensor=sensor,
                        bbox_4326=bbox_4326,
                        aoi_polygon_4326=aoi_polygon_4326,
                        center_lat=center_lat,
                        center_lon=center_lon,
                        area_km2=area_km2,
                        start_date=st.session_state.get("search_start_date", start_date),
                        end_date=st.session_state.get("search_end_date", end_date),
                        max_cloud_cover=float(st.session_state.get("search_max_cloud", max_cloud_cover)),
                        lang=lang,
                        key_prefix="ws1_comp",
                    )
                elif ws1_needs_gee_prompt:
                    st.warning(
                        t(
                            "ws1_gee_required_hint",
                            lang=lang,
                            area=area_km2,
                            sensor=sensor_cfg["short_name"],
                        )
                    )
                elif active_sensor == SENSOR_S1:
                    st.info(t("ws2_comp_sar_info"))
                elif not search_performed or not items or summary_df.empty:
                    st.info(t("need_search_first"))
                    if st.button(
                        t("ws1_quick_search_btn"),
                        type="primary",
                        width="stretch",
                        disabled=not can_search,
                        key="ws1_comp_quick_search_btn",
                    ):
                        _run_ws1_scene_search()
                else:
                    comp_mode_options = _get_ws1_composite_layer_options(active_sensor)
                    comp_mode_wkey = f"tab2_comp_mode_{active_sensor}"
                    if (
                        comp_mode_wkey in st.session_state
                        and st.session_state[comp_mode_wkey] not in comp_mode_options
                    ):
                        del st.session_state[comp_mode_wkey]

                    with st.container(border=True):
                        col_cm, col_cn, col_cbtn = st.columns([1.65, 1.0, 0.95], vertical_alignment="bottom")
                        with col_cm:
                            comp_mode = st.selectbox(
                                t("comp_mode_label"),
                                options=comp_mode_options,
                                index=0,
                                format_func=lambda k, _l=lang: _fmt_index_selectbox_opt(k, _l),
                                key=comp_mode_wkey,
                            )
                        with col_cn:
                            avail_comp = len(items)
                            if avail_comp <= 3:
                                comp_n_scenes = avail_comp
                                st.caption(f"{t('comp_scenes_label')} **{avail_comp}**")
                            else:
                                comp_max = min(12, avail_comp)
                                comp_default = min(6, comp_max)
                                comp_n_scenes = st.slider(
                                    t("comp_scenes_label"),
                                    min_value=3,
                                    max_value=comp_max,
                                    value=comp_default,
                                    step=1,
                                    help=t("comp_scenes_help"),
                                    key=f"tab2_comp_n_{active_sensor}",
                                )
                        with col_cbtn:
                            comp_clicked = st.button(
                                t("comp_btn_compute"),
                                type="primary",
                                width="stretch",
                                key="tab2_comp_btn",
                            )
                        if comp_mode in SPECTRAL_INDICES_META:
                            _render_index_info_card(comp_mode, lang=lang, active_sensor=active_sensor)

                    if comp_clicked and active_bbox is not None:
                        comp_prog = st.progress(0.0)
                        comp_status = st.empty()

                        def _on_comp_progress(step: int, total: int, label: str) -> None:
                            frac = min(max(step / max(total, 1), 0.0), 1.0)
                            comp_prog.progress(frac)
                            if step < total:
                                comp_status.caption(t("comp_progress", cur=step + 1, tot=total, date=label))

                        try:
                            st.session_state["tab2_comp_obj"] = None
                            st.session_state["tab2_comp_meta"] = None
                            st.session_state["tab2_comp_tif_bytes"] = None
                            gc.collect()

                            comp_xr, comp_meta = compute_cloud_free_composite(
                                items=items,
                                bbox_4326=active_bbox,
                                mode=comp_mode,
                                target_epsg=target_crs,
                                resolution=float(selected_resolution),
                                sensor=active_sensor,
                                aoi_polygon_4326=active_polygon,
                                max_scenes=int(comp_n_scenes),
                                progress_callback=_on_comp_progress,
                            )
                            comp_prog.empty()
                            comp_status.empty()

                            if comp_xr is None or comp_meta["scenes_used"] == 0:
                                st.warning(t("comp_empty_warn"))
                            else:
                                comp_tif = export_to_geotiff_bytes(comp_xr, target_epsg=target_crs)
                                epsg_num = target_crs.replace("EPSG:", "")
                                prefix = active_sensor_cfg["file_prefix"]
                                comp_fname = (
                                    f"{prefix}_CloudFreeMedian_{comp_meta['mode']}_"
                                    f"{comp_meta['date_start']}_to_{comp_meta['date_end']}_"
                                    f"EPSG{epsg_num}_{selected_resolution}m.tif"
                                )
                                comp_meta["sensor_name"] = active_sensor_cfg["short_name"]
                                comp_meta["crs"] = target_crs
                                comp_meta["resolution_m"] = int(selected_resolution)

                                st.session_state["tab2_comp_obj"] = comp_xr
                                st.session_state["tab2_comp_meta"] = comp_meta
                                st.session_state["tab2_comp_tif_bytes"] = comp_tif
                                st.session_state["tab2_comp_tif_filename"] = comp_fname
                                if comp_mode in ("RGB", "NIR"):
                                    st.session_state["tab2_comp_rgb_nir_toggle"] = comp_mode
                                gc.collect()
                        except Exception as exc:
                            comp_prog.empty()
                            comp_status.empty()
                            st.error(t("comp_error", err=exc))

                    comp_obj = st.session_state["tab2_comp_obj"]
                    comp_meta_show: dict[str, Any] | None = st.session_state["tab2_comp_meta"]
                    if (
                        comp_obj is not None
                        and comp_meta_show is not None
                        and comp_meta_show.get("sensor") == active_sensor
                    ):
                        cm1, cm2, cm3, cm4 = st.columns(4)
                        cm1.metric(
                            t("comp_m_scenes"),
                            f"{comp_meta_show['scenes_used']} / {comp_meta_show['scenes_requested']}",
                        )
                        cm2.metric(t("comp_m_obs"), f"{comp_meta_show['median_obs_per_px']:.1f}")
                        cm3.metric(t("m_valid_pct"), f"{comp_meta_show['valid_pct']:.1f} %")
                        cm4.metric(t("m_valid_ha"), f"{comp_meta_show['valid_area_ha']:,.2f} ha")

                        col_vm_c, col_op_c = st.columns([1.65, 1.0], vertical_alignment="bottom")
                        with col_vm_c:
                            comp_view_mode = _touch_selector(
                                t("viewer_mode_label"),
                                options=VIEWER_MODE_KEYS,
                                default="slippy",
                                format_func=lambda k, _lang=lang: t(VIEWER_MODE_I18N[k], lang=_lang),
                                key="tab2_comp_viewer_mode",
                            )
                        with col_op_c:
                            comp_default_op = 100 if comp_meta_show["mode"] == "RGB_NIR" else 85
                            comp_opacity_pct = st.slider(
                                t("opacity_layer_label") if comp_meta_show["mode"] == "RGB_NIR" else t("opacity_index_label"),
                                min_value=0,
                                max_value=100,
                                value=comp_default_op,
                                step=5,
                                disabled=(comp_view_mode != "slippy"),
                                key=f"tab2_comp_opacity_{comp_meta_show['mode']}",
                            )

                        if comp_meta_show["mode"] == "RGB_NIR" and isinstance(comp_obj, xr.Dataset):
                            col_cd, col_cs, col_cg = st.columns([1.3, 0.85, 0.95], vertical_alignment="center")
                            with col_cd:
                                comp_disp = st.radio(
                                    t("comp_display_toggle"),
                                    options=["RGB", "NIR"],
                                    index=0,
                                    horizontal=True,
                                    format_func=lambda k, _lang=lang: (
                                        t("comp_display_rgb", lang=_lang)
                                        if k == "RGB"
                                        else t("comp_display_nir", lang=_lang)
                                    ),
                                    key="tab2_comp_rgb_nir_toggle",
                                )
                            with col_cs:
                                comp_stretch = st.checkbox(
                                    t("stretch_label"),
                                    value=True,
                                    key="tab2_comp_stretch",
                                )
                            with col_cg:
                                comp_gamma = st.slider(
                                    t("gamma_label"),
                                    min_value=0.5,
                                    max_value=2.2,
                                    value=1.0,
                                    step=0.05,
                                    key="tab2_comp_gamma",
                                )

                            comp_bands = ["B04", "B03", "B02"] if comp_disp == "RGB" else ["B08", "B04", "B03"]
                            if comp_view_mode == "slippy":
                                st.caption(t("slippy_hint"))
                                c_uri, c_bounds = raster_to_map_overlay_png(
                                    comp_obj,
                                    src_epsg=comp_meta_show["crs"],
                                    is_rgb=True,
                                    bands=comp_bands,
                                    use_percentile_stretch=comp_stretch,
                                    gamma=comp_gamma,
                                )
                                c_lat_c = (
                                    0.5 * (active_bbox[1] + active_bbox[3])
                                    if active_bbox is not None
                                    else center_lat
                                )
                                c_lon_c = (
                                    0.5 * (active_bbox[0] + active_bbox[2])
                                    if active_bbox is not None
                                    else center_lon
                                )
                                slippy_comp = build_satellite_slippy_map(
                                    center_lat=c_lat_c,
                                    center_lon=c_lon_c,
                                    zoom=None,
                                    basemap_mode=str(st.session_state.get("map_basemap", "satellite")),
                                    overlay_layers=[
                                        {
                                            "name": f"☁️ {comp_disp} Median ({comp_meta_show['date_start']}–{comp_meta_show['date_end']})",
                                            "image": c_uri,
                                            "bounds": c_bounds,
                                            "opacity": float(comp_opacity_pct) / 100.0,
                                            "show": True,
                                            "zindex": 18,
                                        }
                                    ],
                                    aoi_bbox_4326=active_bbox,
                                    aoi_polygon_geojson=active_polygon,
                                    aoi_bbox_3794=st.session_state.get("search_bbox_3794") or bbox_3794,
                                    aoi_outline_label=t("slippy_aoi_outline"),
                                    lang=lang,
                                )
                                st_folium(
                                    slippy_comp,
                                    height=470,
                                    use_container_width=True,
                                    returned_objects=[],
                                    key=(
                                        f"tab2_comp_rgb_slippy_{comp_disp}_{comp_opacity_pct}_"
                                        f"{comp_stretch}_{comp_gamma:.2f}_{comp_meta_show['date_end']}_"
                                        f"{st.session_state.get('map_basemap', 'satellite')}"
                                    ),
                                )
                                st.caption(t("geodetic_separation_caption", crs=comp_meta_show["crs"]))
                            else:
                                rgb_u8 = _compose_rgb_uint8(
                                    comp_obj, comp_bands, use_percentile_stretch=comp_stretch, gamma=comp_gamma
                                )
                                title_key = "comp_title_rgb" if comp_disp == "RGB" else "comp_title_nir"
                                comp_title = (
                                    f"<b>{comp_meta_show['sensor_name']} — "
                                    f"{t(title_key, d1=comp_meta_show['date_start'], d2=comp_meta_show['date_end'], n=comp_meta_show['scenes_used'])}</b><br>"
                                    f"<span style='font-size:12px;color:#475569'>"
                                    f"{t('fig_res_bands', crs=comp_meta_show['crs'], res=float(comp_meta_show['resolution_m']), bands='-'.join(comp_bands))}</span>"
                                )
                                st.caption(t("viewer_zoom_hint"))
                                fig_comp = render_interactive_raster_plotly(
                                    mode="rgb",
                                    x_coords=comp_obj.coords["x"].values,
                                    y_coords=comp_obj.coords["y"].values,
                                    rgb_uint8=rgb_u8,
                                    title=comp_title,
                                    target_crs=comp_meta_show["crs"],
                                )
                                st.plotly_chart(
                                    make_plotly_touch_safe(fig_comp, hovermode="closest"),
                                    width="stretch",
                                    config=PLOTLY_TOUCH_SAFE_CONFIG,
                                    key="tab2_comp_rgb_plotly_viewer",
                                )
                        elif isinstance(comp_obj, xr.DataArray):
                            c_idx_key = str(comp_meta_show["mode"])
                            c_spec = SPECTRAL_INDICES[c_idx_key]
                            c_stats = compute_index_stats(comp_obj, resolution_m=float(comp_meta_show["resolution_m"]))
                            if comp_view_mode == "slippy":
                                st.caption(t("slippy_hint"))
                                st.markdown(
                                    build_horizontal_colorbar_html(
                                        cmap_name=str(c_spec["cmap"]),
                                        vmin=float(c_spec["vmin"]),
                                        vmax=float(c_spec["vmax"]),
                                        label=f"{comp_meta_show['sensor_name']} — {c_idx_key} Median ({comp_meta_show['date_start']}–{comp_meta_show['date_end']})",
                                    ),
                                    unsafe_allow_html=True,
                                )
                                ci_uri, ci_bounds = raster_to_map_overlay_png(
                                    comp_obj,
                                    src_epsg=comp_meta_show["crs"],
                                    is_rgb=False,
                                    cmap_name=str(c_spec["cmap"]),
                                    vmin=float(c_spec["vmin"]),
                                    vmax=float(c_spec["vmax"]),
                                )
                                c_lat_c = (
                                    0.5 * (active_bbox[1] + active_bbox[3])
                                    if active_bbox is not None
                                    else center_lat
                                )
                                c_lon_c = (
                                    0.5 * (active_bbox[0] + active_bbox[2])
                                    if active_bbox is not None
                                    else center_lon
                                )
                                slippy_ci = build_satellite_slippy_map(
                                    center_lat=c_lat_c,
                                    center_lon=c_lon_c,
                                    zoom=None,
                                    basemap_mode=str(st.session_state.get("map_basemap", "satellite")),
                                    overlay_layers=[
                                        {
                                            "name": f"☁️ {c_idx_key} Median ({comp_meta_show['date_start']}–{comp_meta_show['date_end']})",
                                            "image": ci_uri,
                                            "bounds": ci_bounds,
                                            "opacity": float(comp_opacity_pct) / 100.0,
                                            "show": True,
                                            "zindex": 18,
                                        }
                                    ],
                                    aoi_bbox_4326=active_bbox,
                                    aoi_polygon_geojson=active_polygon,
                                    aoi_bbox_3794=st.session_state.get("search_bbox_3794") or bbox_3794,
                                    aoi_outline_label=t("slippy_aoi_outline"),
                                    lang=lang,
                                )
                                st_folium(
                                    slippy_ci,
                                    height=470,
                                    use_container_width=True,
                                    returned_objects=[],
                                    key=(
                                        f"tab2_comp_idx_slippy_{c_idx_key}_{comp_opacity_pct}_"
                                        f"{comp_meta_show['date_end']}_{st.session_state.get('map_basemap', 'satellite')}"
                                    ),
                                )
                                st.caption(t("geodetic_separation_caption", crs=comp_meta_show["crs"]))
                            else:
                                comp_title = (
                                    f"<b>{comp_meta_show['sensor_name']} — "
                                    f"{t('comp_title_idx', idx=c_idx_key, d1=comp_meta_show['date_start'], d2=comp_meta_show['date_end'], n=comp_meta_show['scenes_used'])}</b><br>"
                                    f"<span style='font-size:12px;color:#475569'>"
                                    f"{comp_meta_show['crs']} | {comp_meta_show['resolution_m']} m | "
                                    f"{t('m_mean')}: {c_stats['mean']:.3f} · {t('m_median')}: {c_stats['median']:.3f}</span>"
                                )
                                st.caption(t("viewer_zoom_hint"))
                                fig_comp = render_interactive_raster_plotly(
                                    mode="heatmap",
                                    x_coords=comp_obj.coords["x"].values,
                                    y_coords=comp_obj.coords["y"].values,
                                    z_data=comp_obj.values,
                                    cmap_name=str(c_spec["cmap"]),
                                    zmin=float(c_spec["vmin"]),
                                    zmax=float(c_spec["vmax"]),
                                    cbar_title=c_idx_key,
                                    title=comp_title,
                                    target_crs=comp_meta_show["crs"],
                                )
                                st.plotly_chart(
                                    make_plotly_touch_safe(fig_comp, hovermode="closest"),
                                    width="stretch",
                                    config=PLOTLY_TOUCH_SAFE_CONFIG,
                                    key="tab2_comp_idx_plotly_viewer",
                                )

                        st.caption(
                            t(
                                "comp_dates_caption",
                                n=comp_meta_show["scenes_used"],
                                dates=", ".join(comp_meta_show["dates_used"]),
                            )
                        )

                        comp_tif_bytes = st.session_state["tab2_comp_tif_bytes"]
                        if comp_tif_bytes:
                            st.download_button(
                                label=t("comp_btn_download_tif"),
                                data=comp_tif_bytes,
                                file_name=st.session_state["tab2_comp_tif_filename"] or "cloud_free_composite.tif",
                                mime="image/tiff",
                                width="stretch",
                            )

            # -------------------------------------------------------------------
            # PODZAVIHEK 2.3: RELIEF (COPERNICUS DEM 30 m) & VZDOLŽNI PREREZ A→B
            # -------------------------------------------------------------------
            with ws2_rel_tab:
                _render_relief_and_profile_section(
                    target_bbox=active_bbox or bbox_4326,
                    target_polygon=active_polygon,
                    target_crs=target_crs,
                    bbox_metric=st.session_state.get("search_bbox_3794") or bbox_3794,
                    center_lat=center_lat,
                    center_lon=center_lon,
                    aoi_valid=aoi_valid or (active_bbox is not None),
                    lang=lang,
                    key_prefix="tab2_rel",
                )

        _render_ws1_analysis_tabs()

    # =======================================================================
    # WORKSPACE 2: ČASOVNE VRSTE, SPREMEMBE, TIMELAPSE & NARAVNE NESREČE
    # =======================================================================
    elif active_ws == "ws_temporal":
        # --- Zložljiv izbirnik območja (AOI), dvosmerno sinhroniziran z Delovnim prostorom 1 ---
        _ws2_loc_lbl = str(
            st.session_state.get("active_location_label") or f"{center_lat:.3f}°, {center_lon:.3f}°"
        )
        _ws2_aoi_exp_lbl = f"{t('ws2_aoi_expander_prefix')} · {_ws2_loc_lbl} ({area_km2:.1f} km²)"
        with st.expander(_ws2_aoi_exp_lbl, expanded=True):
            _render_interactive_aoi_section(
                aoi_mode_key=aoi_mode_key,
                center_lat=center_lat,
                center_lon=center_lon,
                bbox_3794=bbox_3794,
                bbox_4326=bbox_4326,
                aoi_polygon_4326=aoi_polygon_4326,
                lang=lang,
                key_prefix="ws2_aoi",
                show_sensor_row=False,
                show_continental_presets=False,
            )

        # Če je uporabnik spremenil AOI po zadnjem iskanju posnetkov, jasno opozorimo na osvežitev
        _searched_bbox = st.session_state.get("search_bbox_4326")
        _ws2_aoi_stale = False
        if search_performed and bbox_4326 is not None and isinstance(_searched_bbox, (list, tuple)) and len(_searched_bbox) == 4:
            try:
                _ws2_aoi_stale = any(
                    abs(float(a) - float(b)) > 1e-4 for a, b in zip(bbox_4326, _searched_bbox)
                )
            except (TypeError, ValueError):
                _ws2_aoi_stale = False
        if _ws2_aoi_stale:
            st.info(t("ws2_aoi_stale_hint"))

        # --- Vgrajena nadzorna kartica za senzor, datume, hitre gumbe in osvežitev ---
        with st.container(border=True):
            st.markdown(f"**{t('t3_ctrl_header')}**")
            t3_today = date.today()
            t3_sensor_cur = str(st.session_state["selected_sensor"])

            _touch_selector(
                t("sensor_select_label"),
                options=SENSOR_KEYS,
                default=t3_sensor_cur,
                format_func=lambda s, _lang=lang: t(SENSOR_META[s]["pill_key"], lang=_lang),
                key="tab3_sensor_select",
                on_change=_sync_sensor_state,
                args=("tab3_sensor_select",),
            )

            _t3_def_start = _clamp_date(
                st.session_state.get("_ws2_saved_start_date"),
                HISTORICAL_MIN_DATE,
                t3_today,
                fallback=t3_today - timedelta(days=180),
            )
            _t3_def_end = _clamp_date(
                st.session_state.get("_ws2_saved_end_date"),
                HISTORICAL_MIN_DATE,
                t3_today,
                fallback=t3_today,
            )
            if not isinstance(st.session_state.get("tab3_start_date"), date):
                st.session_state["tab3_start_date"] = _t3_def_start
            else:
                _clamp_session_date("tab3_start_date", _t3_def_start, HISTORICAL_MIN_DATE, t3_today)
            if not isinstance(st.session_state.get("tab3_end_date"), date):
                st.session_state["tab3_end_date"] = _t3_def_end
            else:
                _clamp_session_date("tab3_end_date", _t3_def_end, HISTORICAL_MIN_DATE, t3_today)
            c_t3_d1, c_t3_d2, c_t3_cld = st.columns(
                [1.0, 1.0, 1.25], vertical_alignment="bottom"
            )
            with c_t3_d1:
                t3_start = st.date_input(
                    t("start_date_label"),
                    min_value=HISTORICAL_MIN_DATE,
                    max_value=t3_today,
                    key="tab3_start_date",
                    on_change=_sync_start_date_state,
                    args=("tab3_start_date",),
                )
                if isinstance(t3_start, date):
                    st.session_state["_ws2_saved_start_date"] = t3_start
            with c_t3_d2:
                t3_end = st.date_input(
                    t("end_date_label"),
                    min_value=HISTORICAL_MIN_DATE,
                    max_value=t3_today,
                    key="tab3_end_date",
                    on_change=_sync_end_date_state,
                    args=("tab3_end_date",),
                )
                if isinstance(t3_end, date):
                    st.session_state["_ws2_saved_end_date"] = t3_end
            with c_t3_cld:
                if t3_sensor_cur == SENSOR_S1:
                    t3_max_cloud = 100
                    st.caption(f"📡 {t('sar_allweather_note')}")
                else:
                    t3_max_cloud = st.slider(
                        t("max_cloud_label"),
                        min_value=0,
                        max_value=100,
                        step=1,
                        key="tab3_max_cloud",
                        on_change=_sync_max_cloud_state,
                        args=("tab3_max_cloud",),
                    )

            # Hitri prednastavljeni časovni gumbi (6m, 2y, 5y, 10y, 1984–danes Landsat) z jasnim aktivnim stanjem
            active_t3_preset = _detect_active_tab3_date_preset(t3_start, t3_end)
            st.session_state["tab3_date_preset_pills"] = active_t3_preset
            st.pills(
                "Časovno obdobje" if lang == "sl" else "Time range",
                options=list(WS2_DATE_PRESET_KEYS),
                selection_mode="single",
                format_func=lambda code, _l=lang: t(WS2_DATE_PRESET_I18N[code], lang=_l),
                key="tab3_date_preset_pills",
                on_change=_on_tab3_date_preset_pill_change,
                label_visibility="collapsed",
            )

            with st.expander(t("snow_presets_header"), expanded=False):
                st.caption(t("snow_presets_hint"))
                t3_sp1, t3_sp2, t3_sp3 = st.columns(3)
                for sp_col, (sp_key, sp_spec) in zip(
                    (t3_sp1, t3_sp2, t3_sp3), SNOW_GLACIER_PRESETS.items()
                ):
                    with sp_col:
                        st.button(
                            t(sp_spec["label_key"]),
                            width="stretch",
                            key=f"tab3_snow_preset_{sp_key}",
                            on_click=_apply_snow_glacier_preset,
                            args=(sp_key,),
                        )

            # Časovni korak vzorčenja + filter delnih preletov (< 90 % AOI)
            c_t3_int, c_t3_cov = st.columns([1.6, 1.0], vertical_alignment="bottom")
            with c_t3_int:
                _touch_selector(
                    t("interval_label"),
                    options=INTERVAL_KEYS,
                    default=str(st.session_state.get("temporal_interval", INTERVAL_ALL)),
                    format_func=lambda k, _lang=lang: t(INTERVAL_I18N[k], lang=_lang),
                    help=t("interval_help"),
                    key="tab3_interval_select",
                    on_change=_sync_interval_state,
                    args=("tab3_interval_select",),
                    use_pills=True,
                )
            with c_t3_cov:
                t3_exclude_partial = st.checkbox(
                    t("exclude_partial_label"),
                    help=t("exclude_partial_help"),
                    key="tab3_exclude_partial",
                    on_change=_sync_partial_filter_state,
                    args=("tab3_exclude_partial",),
                )
                if t3_sensor_cur == SENSOR_LANDSAT:
                    st.checkbox(
                        t("l7_exclude_label"),
                        help=t("l7_exclude_help"),
                        key="tab3_l7_slc_exclude",
                        on_change=_sync_l7_slc_state,
                        args=("tab3_l7_slc_exclude",),
                    )
            t3_interval_cur = str(st.session_state.get("temporal_interval", INTERVAL_ALL))
            if t3_interval_cur == INTERVAL_YEARLY:
                _touch_selector(
                    t("yearly_season_label"),
                    options=list(YEARLY_SEASON_KEYS),
                    default=str(st.session_state.get("yearly_target_season", SEASON_SUMMER)),
                    format_func=lambda k, _lang=lang: t(YEARLY_SEASON_I18N[k], lang=_lang),
                    help=t("yearly_season_help"),
                    key="tab3_yearly_season",
                    on_change=_sync_yearly_season_state,
                    args=("tab3_yearly_season",),
                    use_pills=True,
                )

            t3_dates_ok = t3_start <= t3_end
            if not t3_dates_ok:
                st.error(t("date_order_error"))
            elif t3_start < SENSOR_META[t3_sensor_cur]["min_date"]:
                st.caption(
                    f"ℹ️ {t('sensor_min_date_hint', sensor=SENSOR_META[t3_sensor_cur]['short_name'], year=SENSOR_META[t3_sensor_cur]['min_date'].year)}"
                )

            t3_target_bbox = bbox_4326 if (bbox_4326 is not None and aoi_valid and aoi_error is None) else active_bbox
            t3_can_refresh = (t3_target_bbox is not None) and aoi_valid and t3_dates_ok and (aoi_error is None)

            col_ref_btn, col_ref_stat = st.columns([1.2, 1.8], vertical_alignment="center")
            with col_ref_btn:
                t3_refresh_clicked = st.button(
                    t("t3_btn_refresh"),
                    type="primary",
                    width="stretch",
                    disabled=not t3_can_refresh,
                    key="tab3_refresh_scenes_btn",
                )
            with col_ref_stat:
                if not aoi_valid or t3_target_bbox is None:
                    st.caption(f"⚠️ {t('t3_no_aoi_warn')}")
                elif search_performed and not summary_df.empty:
                    d_min = str(summary_df["date_str"].min())
                    d_max = str(summary_df["date_str"].max())
                    st.caption(
                        f"{t('t3_loaded_status', sensor=active_sensor_cfg['short_name'], n=len(items), d1=d_min, d2=d_max)}  \n"
                        f"{_format_interval_summary_caption(summary_df, lang=lang)}"
                    )
                    exp_yrs = summary_df.attrs.get("expanded_season_years") or []
                    if exp_yrs:
                        st.caption(
                            t(
                                "yearly_season_expanded_note",
                                years=", ".join(str(y) for y in exp_yrs),
                            )
                        )
                else:
                    st.caption(t("need_search_first"))

        if t3_refresh_clicked and t3_target_bbox is not None:
            t3_sensor_cfg = SENSOR_META[t3_sensor_cur]
            with st.spinner(t("spinner_search", sensor=t3_sensor_cfg["short_name"])):
                try:
                    _execute_stac_search(
                        sensor=t3_sensor_cur,
                        bbox_4326=list(t3_target_bbox),
                        bbox_3794=bbox_3794,
                        aoi_polygon_4326=aoi_polygon_4326,
                        area_km2=area_km2,
                        start_date=t3_start,
                        end_date=t3_end,
                        max_cloud_cover=float(t3_max_cloud),
                        exclude_l7_slc_off=bool(st.session_state.get("exclude_l7_slc_off", True)),
                        exclude_partial_swaths=bool(t3_exclude_partial),
                        interval_mode=t3_interval_cur,
                        target_season=str(
                            st.session_state.get("yearly_target_season", SEASON_SUMMER)
                        ),
                        limit=None,
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(t("search_error", err=exc))

        is_sar_t3 = active_sensor == SENSOR_S1
        min_swath_guard = 85.0 if bool(st.session_state.get("exclude_partial_swaths", True)) else 0.0
        t3_opt_indices = _get_optical_index_keys(active_sensor)
        metric_options = SAR_METRIC_KEYS if is_sar_t3 else t3_opt_indices
        metric_label_title = (
            t("sar_metric_select_label") if is_sar_t3 else t("index_select_label")
        )
        has_t3_scenes = bool(search_performed and items and not summary_df.empty)

        def _fmt_metric_pill(code: str, _lang: str = lang) -> str:
            return _fmt_index_pill(code, _lang)

        if is_gee_ready():
            cur_ws3_eng = str(st.session_state.get("processing_engine", "pc"))
            if cur_ws3_eng not in ("pc", "gee"):
                cur_ws3_eng = "pc"
            st.session_state["ws3_processing_engine_pill"] = cur_ws3_eng
            ws3_eng_pick = _touch_selector(
                t("gee_engine_label", lang=lang),
                options=["pc", "gee"],
                default=cur_ws3_eng,
                format_func=lambda k: t("gee_engine_gee", lang=lang) if k == "gee" else t("gee_engine_pc", lang=lang),
                key="ws3_processing_engine_pill",
                on_change=_sync_processing_engine,
                args=("ws3_processing_engine_pill",),
                use_pills=True,
            )
            if ws3_eng_pick == "gee":
                st.info(t("gee_ws3_active_hint", lang=lang))

        @st.fragment
        def _render_ws2_analysis_tabs() -> None:
            sub_ts, sub_change, sub_tl, sub_dis = st.tabs(
                [
                    t("ws3_sub_ts"),
                    t("ws3_sub_change"),
                    t("ws3_sub_tl"),
                    t("ws3_sub_disasters"),
                ]
            )

            # -------------------------------------------------------------------
            # PODZAVIHEK 3.1: ČASOVNA VRSTA (GRAF)
            # -------------------------------------------------------------------
            with sub_ts:
                if _is_gee_engine_active() and bbox_4326 is not None:
                    with st.container(border=True):
                        g_c1, g_c2, g_c3 = st.columns([1.4, 0.8, 0.9], vertical_alignment="bottom")
                        with g_c1:
                            _gee_idx_opts = list(GEE_SUPPORTED_INDICES)
                            if (
                                "ws3_gee_index_select" in st.session_state
                                and st.session_state["ws3_gee_index_select"] not in _gee_idx_opts
                            ):
                                del st.session_state["ws3_gee_index_select"]
                            gee_ws3_idx = st.selectbox(
                                "Izberite spektralni indeks" if lang == "sl" else "Select spectral index",
                                options=_gee_idx_opts,
                                index=0,
                                format_func=lambda c, _l=lang: _fmt_index_selectbox_opt(c, _l),
                                key="ws3_gee_index_select",
                            )
                        with g_c2:
                            gee_ws3_frames = st.slider(
                                t("t3_epochs_slider"),
                                min_value=3,
                                max_value=12,
                                value=7,
                                key="ws3_gee_max_frames",
                            )
                        with g_c3:
                            gee_ws3_run = st.button(
                                t("gee_ws3_run_btn", lang=lang),
                                type="primary",
                                width="stretch",
                                key="ws3_gee_run_btn",
                            )
                    if gee_ws3_run:
                        gee_prog_bar = st.progress(0.05)
                        try:
                            _g_sy = int(st.session_state.get("search_start_date", date(2000, 1, 1)).year)
                            _g_ey = int(st.session_state.get("search_end_date", date.today()).year)
                            _g_res = gee_run_temporal_analysis(
                                bbox_4326=bbox_4326,
                                start_year=_g_sy,
                                end_year=_g_ey,
                                index_code=str(gee_ws3_idx),
                                sensor_mode="auto_fusion",
                                target_season=str(st.session_state.get("yearly_target_season", SEASON_SUMMER)),
                                max_frames=int(gee_ws3_frames),
                                progress_cb=lambda f, m: gee_prog_bar.progress(min(1.0, max(0.0, f)), text=m),
                                lang=lang,
                            )
                            st.session_state["ws3_gee_last_result"] = _g_res
                            st.session_state["tab3_ts_df"] = _g_res["ts_df"]
                            st.session_state["tab3_ts_meta"] = {
                                "index_name": str(gee_ws3_idx),
                                "sensor": "gee:auto_fusion",
                                "loc_label": loc_label,
                                "engine": "gee",
                            }
                        except Exception as _g_exc:
                            st.error(str(_g_exc))
                        finally:
                            gee_prog_bar.empty()
                    _g_cached = st.session_state.get("ws3_gee_last_result")
                    if isinstance(_g_cached, dict) and isinstance(_g_cached.get("ts_df"), pd.DataFrame) and not _g_cached["ts_df"].empty:
                        _g_df = _g_cached["ts_df"]
                        _g_cs = _g_cached.get("change_summary") or {}
                        if _g_cs.get("decrease_area_km2") is not None:
                            gm1, gm2, gm3 = st.columns(3)
                            gm1.metric("Δ Mean", f"{_g_cs.get('delta_mean', 0.0):+.3f}")
                            gm2.metric("↓ Decrease", f"{_g_cs['decrease_area_km2']:,.1f} km² ({_g_cs['decrease_pct']:.1f}%)")
                            gm3.metric("↑ Increase", f"{_g_cs['increase_area_km2']:,.1f} km² ({_g_cs['increase_pct']:.1f}%)")
                        _g_fig = _build_time_series_chart(
                            ts_df=_g_df,
                            metric_label=str(_g_cached["frames"][0]["index_name"]),
                            target_crs=target_crs,
                            resolution_m=int(_g_cached.get("reduce_scale_m", 120)),
                            unit_suffix="",
                            exclude_archive=True,
                            lang=lang,
                        )
                        st.plotly_chart(make_plotly_touch_safe(_g_fig, hovermode="x unified"), width="stretch", config=PLOTLY_TOUCH_SAFE_CONFIG, key="ws3_gee_ts_chart")
                        if _g_cached.get("frames"):
                            render_interactive_timelapse_panel(
                                _g_cached["frames"],
                                key_prefix="ws3_gee_tl",
                                index_label=str(_g_cached["frames"][0].get("index_name") or "NDVI"),
                                place_stem=str(loc_label or "GEE_AOI"),
                                lang=lang,
                                default_fps=1.5,
                                show_mode_and_fps=True,
                                fixed_mode="index",
                            )
                elif not has_t3_scenes:
                    st.info(t("no_scenes_warn") if search_performed else t("need_search_first"))
                else:
                    st.caption(t("t3_sec_a_caption"))
                    with st.container(border=True):
                        col_ts_idx, col_ts_ep, col_ts_scl = st.columns(
                            [1.35, 0.95, 0.8], vertical_alignment="bottom"
                        )
                        with col_ts_idx:
                            ts_metric_widget_key = f"tab3_ts_metric_{active_sensor}"
                            _ts_metric_opts = list(metric_options)
                            if (
                                ts_metric_widget_key in st.session_state
                                and st.session_state[ts_metric_widget_key] not in _ts_metric_opts
                            ):
                                del st.session_state[ts_metric_widget_key]
                            ts_metric_key = st.selectbox(
                                metric_label_title,
                                options=_ts_metric_opts,
                                index=0,
                                format_func=lambda c, _l=lang: _fmt_index_selectbox_opt(c, _l),
                                key=ts_metric_widget_key,
                            )
                        with col_ts_ep:
                            total_available = len(items)
                            if total_available <= 5:
                                max_epochs = total_available
                                st.caption(f"{t('t3_epochs_slider')} **{total_available}**")
                            else:
                                upper_ep = min(50, total_available)
                                default_ep = (
                                    upper_ep
                                    if (t3_interval_cur != INTERVAL_ALL and upper_ep <= 45)
                                    else min(20, upper_ep)
                                )
                                max_epochs = st.slider(
                                    t("t3_epochs_slider"),
                                    min_value=5,
                                    max_value=upper_ep,
                                    value=default_ep,
                                    step=1,
                                    help=t("t3_epochs_help"),
                                    key=f"tab3_max_epochs_{active_sensor}",
                                )
                        with col_ts_scl:
                            if is_sar_t3:
                                ts_mask_clouds = False
                                ts_clear_thr = 10
                                st.caption(t("sar_allweather_note"))
                            else:
                                ts_mask_clouds = st.checkbox(
                                    t("scl_toggle_label"),
                                    value=True,
                                    help=t("scl_toggle_help"),
                                    key="tab3_ts_scl",
                                )
                                ts_clear_thr = st.slider(
                                    t("aoi_clear_thr_label"),
                                    min_value=20,
                                    max_value=95,
                                    value=75,
                                    step=5,
                                    help=t("aoi_clear_thr_help"),
                                    key=f"tab3_ts_clear_thr_{active_sensor}",
                                )

                        if not is_sar_t3:
                            _render_index_info_card(ts_metric_key, lang=lang, active_sensor=active_sensor)
                            ts_manual_fusion = st.toggle(
                                t("ts_manual_fusion_toggle", lang=lang),
                                value=True,
                                help=t("ts_manual_fusion_help", lang=lang),
                                key="tab3_ts_manual_fusion",
                            )
                        else:
                            ts_manual_fusion = False

                        ts_clicked = st.button(
                            t("btn_compute_ts"),
                            type="primary",
                            width="stretch",
                            key="tab3_ts_btn",
                        )

                    if ts_clicked and active_bbox is not None:
                        prog_bar = st.progress(0.0)
                        status_slot = st.empty()

                        def _on_progress(step: int, total: int, label: str) -> None:
                            frac = min(max(step / max(total, 1), 0.0), 1.0)
                            prog_bar.progress(frac)
                            if step < total:
                                status_slot.caption(t("ts_progress", cur=step + 1, tot=total, date=label))

                        try:
                            # Check if multi-sensor temporal fusion applies (optical + toggle ON + range crosses 2017)
                            d_min_s = str(summary_df["date_str"].min()) if not summary_df.empty else ""
                            d_max_s = str(summary_df["date_str"].max()) if not summary_df.empty else ""
                            do_manual_fusion = (
                                bool(ts_manual_fusion)
                                and (not is_sar_t3)
                                and ts_metric_key not in ("LST", "NDRE")
                                and bool(d_min_s and d_max_s)
                                and d_min_s < "2017-01-01"
                                and d_max_s >= "2017-01-01"
                            )
                            if do_manual_fusion:
                                eff_season = (
                                    SEASON_GLACIER_ABLATION
                                    if ts_metric_key == "NDSI"
                                    else str(st.session_state.get("yearly_season", SEASON_SUMMER))
                                )
                                ls_it, ls_df = search_scenes(
                                    sensor=SENSOR_LANDSAT,
                                    bbox_4326=active_bbox,
                                    start_date=d_min_s,
                                    end_date="2016-12-31",
                                    max_cloud_cover=30.0,
                                    exclude_l7_slc_off=True,
                                    min_coverage_pct=DEFAULT_MIN_AOI_COVERAGE_PCT,
                                    interval_mode=t3_interval_cur if t3_interval_cur != INTERVAL_ALL else INTERVAL_YEARLY,
                                    target_season=eff_season,
                                )
                                s2_it, s2_df = search_scenes(
                                    sensor=SENSOR_S2,
                                    bbox_4326=active_bbox,
                                    start_date="2017-01-01",
                                    end_date=d_max_s,
                                    max_cloud_cover=25.0,
                                    min_coverage_pct=DEFAULT_MIN_AOI_COVERAGE_PCT,
                                    interval_mode=t3_interval_cur if t3_interval_cur != INTERVAL_ALL else INTERVAL_YEARLY,
                                    target_season=eff_season,
                                )
                                parts_df: list[pd.DataFrame] = []
                                if ls_it:
                                    ls_pick = _select_evenly_spaced_items(ls_it, max(3, int(max_epochs) // 2))
                                    df_ls_ts = extract_time_series(
                                        items=ls_pick,
                                        bbox_4326=active_bbox,
                                        index_name=ts_metric_key,
                                        target_epsg=target_crs,
                                        resolution=max(30.0, float(selected_resolution)),
                                        mask_clouds=ts_mask_clouds,
                                        min_valid_pct=float(ts_clear_thr),
                                        progress_callback=_on_progress,
                                        sensor=SENSOR_LANDSAT,
                                        aoi_polygon_4326=active_polygon,
                                        min_swath_coverage_pct=min_swath_guard,
                                        candidates_by_date=ls_df.attrs.get("candidates_by_bucket"),
                                    )
                                    if not df_ls_ts.empty:
                                        df_ls_ts["sensor_family"] = "Landsat (30 m)"
                                        parts_df.append(df_ls_ts)
                                if s2_it:
                                    s2_pick = _select_evenly_spaced_items(s2_it, max(3, int(max_epochs) - int(max_epochs) // 2))
                                    df_s2_ts = extract_time_series(
                                        items=s2_pick,
                                        bbox_4326=active_bbox,
                                        index_name=ts_metric_key,
                                        target_epsg=target_crs,
                                        resolution=float(selected_resolution),
                                        mask_clouds=ts_mask_clouds,
                                        min_valid_pct=float(ts_clear_thr),
                                        progress_callback=_on_progress,
                                        sensor=SENSOR_S2,
                                        aoi_polygon_4326=active_polygon,
                                        min_swath_coverage_pct=min_swath_guard,
                                        candidates_by_date=s2_df.attrs.get("candidates_by_bucket"),
                                    )
                                    if not df_s2_ts.empty:
                                        df_s2_ts["sensor_family"] = "Sentinel-2 (10–20 m)"
                                        parts_df.append(df_s2_ts)
                                if parts_df:
                                    ts_df = (
                                        pd.concat(parts_df, ignore_index=True)
                                        .sort_values("date_str")
                                        .reset_index(drop=True)
                                    )
                                else:
                                    ts_df = pd.DataFrame()
                            else:
                                selected_items = _select_evenly_spaced_items(items, int(max_epochs))
                                ts_df = extract_time_series(
                                    items=selected_items,
                                    bbox_4326=active_bbox,
                                    index_name=ts_metric_key,
                                    target_epsg=target_crs,
                                    resolution=float(selected_resolution),
                                    mask_clouds=ts_mask_clouds,
                                    min_valid_pct=float(ts_clear_thr),
                                    progress_callback=_on_progress,
                                    sensor=active_sensor,
                                    aoi_polygon_4326=active_polygon,
                                    min_swath_coverage_pct=min_swath_guard,
                                    candidates_by_date=summary_df.attrs.get("candidates_by_bucket"),
                                )
                            prog_bar.empty()
                            status_slot.empty()

                            st.session_state["tab3_ts_df"] = ts_df
                            st.session_state["tab3_ts_meta"] = {
                                "sensor": active_sensor,
                                "prefix": active_sensor_cfg["file_prefix"],
                                "index_key": ts_metric_key,
                                "crs": target_crs,
                                "resolution_m": int(selected_resolution),
                                "min_valid_pct": int(ts_clear_thr),
                                "replaced": ts_df.attrs.get("replaced_epochs", []),
                                "skipped": ts_df.attrs.get("skipped_epochs", []),
                                "fusion_active": do_manual_fusion,
                            }
                            gc.collect()
                        except Exception as exc:
                            prog_bar.empty()
                            status_slot.empty()
                            st.error(t("ts_error", err=exc))

                    ts_df_show: pd.DataFrame | None = st.session_state["tab3_ts_df"]
                    ts_meta: dict[str, Any] | None = st.session_state["tab3_ts_meta"]

                    if ts_df_show is not None and ts_meta is not None and ts_meta.get("sensor") == active_sensor:
                        replaced_ts = ts_meta.get("replaced", [])
                        skipped = ts_meta.get("skipped", [])
                        thr_used = int(ts_meta.get("min_valid_pct", 75))
                        if replaced_ts:
                            st.success(t("ts_replaced_info", n=len(replaced_ts)))
                            with st.expander(t("ts_replaced_expander"), expanded=False):
                                st.dataframe(pd.DataFrame(replaced_ts), width="stretch", hide_index=True)
                        if skipped:
                            st.info(t("ts_skipped_info_thr", n=len(skipped), thr=thr_used))
                            with st.expander(t("ts_skipped_expander"), expanded=False):
                                st.dataframe(pd.DataFrame(skipped), width="stretch", hide_index=True)

                        if ts_df_show.empty:
                            st.warning(t("ts_empty_warn"))
                        else:
                            has_arch_rows = (
                                "analysis_reliable" in ts_df_show.columns
                                and bool((~ts_df_show["analysis_reliable"].astype(bool)).any())
                            )
                            ts_exclude_arch = True
                            if has_arch_rows:
                                ts_exclude_arch = st.toggle(
                                    t("ts_reliable_only_toggle", lang=lang),
                                    value=True,
                                    key="tab3_ts_exclude_archive_toggle",
                                )
                            ts_unit = (
                                " dB"
                                if is_sar_t3
                                else (" °C" if ts_meta.get("index_key") == "LST" else "")
                            )
                            ts_fig = _build_time_series_chart(
                                ts_df=ts_df_show,
                                metric_label=ts_meta["index_key"],
                                target_crs=ts_meta["crs"],
                                resolution_m=ts_meta["resolution_m"],
                                unit_suffix=ts_unit,
                                exclude_archive=ts_exclude_arch,
                                lang=lang,
                            )
                            st.plotly_chart(make_plotly_touch_safe(ts_fig, hovermode="x unified"), width="stretch", config=PLOTLY_TOUCH_SAFE_CONFIG, key="tab3_ts_plotly_chart")

                            csv_bytes = ts_df_show.to_csv(index=False).encode("utf-8")
                            st.download_button(
                                label=t("btn_download_ts_csv"),
                                data=csv_bytes,
                                file_name=(
                                    f"{ts_meta['prefix']}_timeseries_{ts_meta['index_key']}_"
                                    f"{ts_meta['resolution_m']}m.csv"
                                ),
                                mime="text/csv",
                                width="stretch",
                            )

            # -------------------------------------------------------------------
            # PODZAVIHEK 3.2: PRIMERJAVA 2 ALI 3 DATUMOV (ZAVESA & Δ SPREMEMBE)
            # -------------------------------------------------------------------
            with sub_change:
                st.markdown(f"#### {t('comp3_header')}")
                st.caption(t("comp3_caption"))

                if not has_t3_scenes:
                    st.info(t("no_scenes_warn") if search_performed else t("need_search_first"))
                elif len(items) < 2:
                    st.info(t("t3_need_two_scenes"))
                else:
                    comp_layer_options = (
                        list(SAR_METRIC_KEYS) if is_sar_t3 else ["RGB", "NIR", *t3_opt_indices]
                    )

                    # Kronološko urejeni indeksi posnetkov (najstarejši -> najnovejši)
                    chrono_idx = sorted(
                        range(len(items)),
                        key=lambda i: str(summary_df.iloc[i]["date_str"]),
                    )
                    _s_short_ws2 = str(active_sensor_cfg.get("short_name", active_sensor))

                    def _fmt_ws2_scene_opt(idx_i: int) -> str:
                        row_s = summary_df.iloc[idx_i]
                        d_s = str(row_s["date_str"])
                        if is_sar_t3 or pd.isna(row_s["cloud_cover"]):
                            return f"{d_s} · {_s_short_ws2}"
                        cc_v = float(row_s["cloud_cover"])
                        cc_lbl = "Oblačnost" if lang == "sl" else "Cloud"
                        return f"{d_s} · {_s_short_ws2} ({cc_lbl}: {cc_v:.0f} %)"

                    def _fmt_ws2_layer_opt(code: str, _lang: str = lang) -> str:
                        return _fmt_index_selectbox_opt(code, _lang)

                    # Sanitize stale date indices when AOI/search results change
                    t1_key = f"ws2_comp_t1_{active_sensor}"
                    t2_key = f"ws2_comp_t2_{active_sensor}"
                    tmid_key = f"ws2_comp_tmid_{active_sensor}"
                    for _dk in (t1_key, t2_key, tmid_key):
                        if _dk in st.session_state and st.session_state[_dk] not in chrono_idx:
                            del st.session_state[_dk]
                    layer_sel_key = f"tab3_ch_metric_{active_sensor}"
                    if layer_sel_key in st.session_state and st.session_state[layer_sel_key] not in comp_layer_options:
                        del st.session_state[layer_sel_key]

                    with st.container(border=True):
                        # 1. Čista izbira datumov (t1 levo, t2 desno) v stilu AI pomočnika
                        col_d1, col_d2 = st.columns(2)
                        with col_d1:
                            t1_idx = st.selectbox(
                                "Datum levo (t1)" if lang == "sl" else "Left date (t1)",
                                options=chrono_idx,
                                index=0,
                                format_func=_fmt_ws2_scene_opt,
                                key=t1_key,
                            )
                        with col_d2:
                            t2_idx = st.selectbox(
                                "Datum desno (t2)" if lang == "sl" else "Right date (t2)",
                                options=chrono_idx,
                                index=len(chrono_idx) - 1,
                                format_func=_fmt_ws2_scene_opt,
                                key=t2_key,
                            )

                        tmid_idx: int | None = None
                        use_mid = False
                        if len(chrono_idx) >= 3:
                            use_mid = st.checkbox(
                                "+ Dodaj 3. vmesni datum (t_mid)" if lang == "sl" else "+ Add 3rd intermediate date (t_mid)",
                                value=False,
                                key=f"ws2_comp_use_mid_{active_sensor}",
                            )
                            if use_mid:
                                tmid_idx = st.selectbox(
                                    "Datum sredina (t_mid)" if lang == "sl" else "Middle date (t_mid)",
                                    options=chrono_idx,
                                    index=len(chrono_idx) // 2,
                                    format_func=_fmt_ws2_scene_opt,
                                    key=tmid_key,
                                )

                        # 2. Čista 2-stolpčna vrstica za sloj primerjave in prosojnost (enako kot AI pomočnik)
                        col_ly, col_op = st.columns([1.45, 1.0], vertical_alignment="bottom")
                        with col_ly:
                            comp_layer_key = st.selectbox(
                                "Sloj primerjave" if lang == "sl" else "Comparison layer",
                                options=comp_layer_options,
                                index=0,
                                format_func=_fmt_ws2_layer_opt,
                                key=layer_sel_key,
                            )
                        with col_op:
                            ws2_sw_opacity = st.slider(
                                "Prosojnost sloja [%]" if lang == "sl" else "Layer opacity [%]",
                                min_value=20,
                                max_value=100,
                                value=95,
                                step=5,
                                format="%d %%",
                                key=f"tab3_comp3_opacity_{active_sensor}",
                            )

                        is_comp_rgb = (not is_sar_t3) and comp_layer_key in ("RGB", "NIR")
                        is_comp_lst = (not is_sar_t3) and comp_layer_key == "LST"

                        picked_raw = [t1_idx, t2_idx] + ([tmid_idx] if (use_mid and tmid_idx is not None) else [])
                        picked_sorted = sorted(
                            set(picked_raw),
                            key=lambda i: str(summary_df.iloc[i]["date_str"]),
                        )
                        valid_pick_count = len(picked_sorted) in (2, 3)

                        col_tog, col_btn = st.columns([1.0, 1.35], vertical_alignment="center")
                        with col_tog:
                            show_delta_map = st.toggle(
                                "Karta sprememb (Δ = t2 - t1)" if lang == "sl" else "Change map (Δ = t2 - t1)",
                                value=True,
                                disabled=is_comp_rgb,
                                key=f"tab3_comp_show_delta_{active_sensor}",
                            )
                        with col_btn:
                            ch_clicked = st.button(
                                t("comp3_btn_run", n=len(picked_sorted)),
                                type="primary",
                                width="stretch",
                                disabled=(not valid_pick_count),
                                key="tab3_ch_btn",
                            )

                        if not valid_pick_count:
                            st.warning(
                                "Izberite vsaj 2 različna datuma."
                                if lang == "sl"
                                else "Please select at least 2 distinct dates."
                            )

                        with st.expander(
                            "⚙️ Napredne možnosti (prag Δ, maska oblakov)"
                            if lang == "sl"
                            else "⚙️ Advanced options (Δ threshold, cloud mask)",
                            expanded=False,
                        ):
                            col_c_thr, col_c_scl = st.columns([1.15, 1.0], vertical_alignment="bottom")
                            with col_c_thr:
                                if is_sar_t3:
                                    ch_threshold = st.slider(
                                        f"{t('t3_threshold_label')} [dB]",
                                        min_value=0.5,
                                        max_value=8.0,
                                        value=2.0,
                                        step=0.25,
                                        key="tab3_ch_threshold_sar",
                                    )
                                elif is_comp_lst:
                                    ch_threshold = st.slider(
                                        f"{t('t3_threshold_label')} [°C]",
                                        min_value=0.5,
                                        max_value=12.0,
                                        value=2.0,
                                        step=0.5,
                                        key="tab3_ch_threshold_lst",
                                    )
                                else:
                                    ch_threshold = st.slider(
                                        t("t3_threshold_label"),
                                        min_value=0.05,
                                        max_value=0.40,
                                        value=0.10,
                                        step=0.01,
                                        disabled=is_comp_rgb,
                                        key="tab3_ch_threshold_opt",
                                    )
                            with col_c_scl:
                                if is_sar_t3:
                                    ch_mask_clouds = False
                                    comp_auto_fallback = False
                                    st.caption(t("sar_allweather_note"))
                                else:
                                    ch_mask_clouds = st.checkbox(
                                        t("scl_toggle_label"),
                                        value=True,
                                        help=t("scl_toggle_help"),
                                        disabled=is_comp_rgb,
                                        key="tab3_ch_scl",
                                    )
                                    comp_auto_fallback = st.checkbox(
                                        t("comp3_auto_fallback_label"),
                                        value=True,
                                        help=t("comp3_auto_fallback_help"),
                                        key="tab3_comp_auto_fallback",
                                    )

                        if (not is_sar_t3) and comp_layer_key in SPECTRAL_INDICES_META:
                            _render_index_info_card(comp_layer_key, lang=lang, active_sensor=active_sensor)

                    if active_bbox is not None and valid_pick_count:
                        chosen_groups = [items[i] for i in picked_sorted]
                        chosen_dates = [str(summary_df.iloc[i]["date_str"]) for i in picked_sorted]
                        comp_cache_key = (
                            str(active_sensor),
                            tuple(round(float(v), 4) for v in active_bbox),
                            str(target_crs),
                            int(selected_resolution),
                            tuple(chosen_dates),
                            bool(comp_auto_fallback),
                        )
                        raw_by_date = st.session_state.get("stac_raw_items_by_date") or {}
                        all_cand_groups = (
                            list(raw_by_date.values())
                            if isinstance(raw_by_date, dict) and raw_by_date
                            else list(items)
                        )
                        cands_by_bucket = summary_df.attrs.get("candidates_by_bucket") or None
                        _cur_season_key = str(
                            st.session_state.get("yearly_target_season", SEASON_SUMMER)
                        )
                        _season_months: tuple[int, ...] | None = None
                        if (
                            str(st.session_state.get("temporal_interval", INTERVAL_ALL))
                            == INTERVAL_YEARLY
                            and _cur_season_key in YEARLY_SEASON_SPECS
                        ):
                            _sm = YEARLY_SEASON_SPECS[_cur_season_key].get("months")
                            if _sm:
                                _season_months = tuple(_sm)

                        cached_bundle = st.session_state.get("ws2_comp_ds_cache")
                        cur_comp_res = st.session_state.get("tab3_comp_result")
                        has_matching_cache = (
                            isinstance(cached_bundle, dict)
                            and cached_bundle.get("key") == comp_cache_key
                        )
                        need_instant_rebuild = (
                            has_matching_cache
                            and (
                                not isinstance(cur_comp_res, dict)
                                or cur_comp_res.get("cache_key") != comp_cache_key
                                or str(cur_comp_res.get("layer_mode", "")).upper() != str(comp_layer_key).upper()
                                or bool(cur_comp_res.get("mask_clouds", True)) != bool(ch_mask_clouds)
                            )
                        )

                        if ch_clicked:
                            with st.spinner(
                                t("comp3_spinner", n=len(chosen_dates), layer=comp_layer_key)
                            ):
                                try:
                                    st.session_state["tab3_comp_result"] = None
                                    st.session_state["tab3_change_t1"] = None
                                    st.session_state["tab3_change_t2"] = None
                                    st.session_state["tab3_change_diff"] = None
                                    st.session_state["tab3_change_tif_bytes"] = None
                                    gc.collect()

                                    bundle = _fetch_ws2_comp_cached_bundle(
                                        cache_key=comp_cache_key,
                                        chosen_groups=chosen_groups,
                                        chosen_dates=chosen_dates,
                                        bbox_4326=active_bbox,
                                        target_epsg=target_crs,
                                        resolution=float(selected_resolution),
                                        sensor=active_sensor,
                                        layer_mode=comp_layer_key,
                                        aoi_polygon_4326=active_polygon,
                                        all_candidates=all_cand_groups,
                                        candidates_by_date=cands_by_bucket,
                                        auto_cloud_fallback=bool(comp_auto_fallback),
                                        same_season_months=_season_months,
                                    )
                                    comp_res = _build_ws2_comp_res_from_bundle(
                                        bundle,
                                        comp_layer_key,
                                        mask_clouds=bool(ch_mask_clouds),
                                    )
                                    comp_res["cache_key"] = comp_cache_key
                                    comp_res["mask_clouds"] = bool(ch_mask_clouds)
                                    st.session_state["tab3_comp_result"] = comp_res
                                    st.session_state["tab3_swipe_png_t1"] = comp_res["swipe_pngs"][0]
                                    st.session_state["tab3_swipe_png_t2"] = comp_res["swipe_pngs"][-1]
                                    gc.collect()
                                except Exception as exc:
                                    st.error(t("change_error", err=exc))
                        elif need_instant_rebuild:
                            try:
                                req_b = _ws2_all_core_bands_for_sensor(active_sensor, comp_layer_key)
                                loaded_b = cached_bundle.get("bands_loaded") or []
                                if all(b in loaded_b for b in req_b):
                                    bundle_use = cached_bundle
                                else:
                                    with st.spinner(
                                        t("comp3_spinner", n=len(chosen_dates), layer=comp_layer_key)
                                    ):
                                        bundle_use = _fetch_ws2_comp_cached_bundle(
                                            cache_key=comp_cache_key,
                                            chosen_groups=chosen_groups,
                                            chosen_dates=chosen_dates,
                                            bbox_4326=active_bbox,
                                            target_epsg=target_crs,
                                            resolution=float(selected_resolution),
                                            sensor=active_sensor,
                                            layer_mode=comp_layer_key,
                                            aoi_polygon_4326=active_polygon,
                                            all_candidates=all_cand_groups,
                                            candidates_by_date=cands_by_bucket,
                                            auto_cloud_fallback=bool(comp_auto_fallback),
                                            same_season_months=_season_months,
                                        )
                                comp_res = _build_ws2_comp_res_from_bundle(
                                    bundle_use,
                                    comp_layer_key,
                                    mask_clouds=bool(ch_mask_clouds),
                                )
                                comp_res["cache_key"] = comp_cache_key
                                comp_res["mask_clouds"] = bool(ch_mask_clouds)
                                st.session_state["tab3_comp_result"] = comp_res
                                st.session_state["tab3_swipe_png_t1"] = comp_res["swipe_pngs"][0]
                                st.session_state["tab3_swipe_png_t2"] = comp_res["swipe_pngs"][-1]
                            except Exception as exc:
                                st.error(t("change_error", err=exc))

                    _render_comp3_swipe_fragment(
                        active_sensor=active_sensor,
                        ch_threshold=float(ch_threshold),
                        lang=lang,
                        active_bbox=active_bbox,
                        active_polygon=active_polygon,
                        bbox_3794=bbox_3794,
                        center_lat=center_lat,
                        center_lon=center_lon,
                        swipe_opacity_pct=int(ws2_sw_opacity),
                        show_delta_map=bool(show_delta_map),
                    )

            # -------------------------------------------------------------------
            # PODZAVIHEK 3.3: VIZUALNI TIMELAPSE (GIF + DRSNIK DATUMOV)
            # -------------------------------------------------------------------
            with sub_tl:
                st.caption(t("t3_sec_c_caption"))

                if not has_t3_scenes:
                    st.info(t("no_scenes_warn") if search_performed else t("need_search_first"))
                elif len(items) < 2:
                    st.info(t("tl_need_two_scenes"))
                else:
                    if is_sar_t3:
                        tl_layer_options = ["VV", "VH", "VV_VH"]
                    else:
                        tl_layer_options = ["RGB", "NIR", *t3_opt_indices]

                    tl_layer_widget_key = f"tab3_tl_layer_{active_sensor}"
                    if (
                        tl_layer_widget_key in st.session_state
                        and st.session_state[tl_layer_widget_key] not in tl_layer_options
                    ):
                        del st.session_state[tl_layer_widget_key]

                    with st.container(border=True):
                        col_tl_layer, col_tl_n, col_tl_spd = st.columns(
                            [1.65, 0.9, 0.9], vertical_alignment="bottom"
                        )
                        with col_tl_layer:
                            tl_layer_code = st.selectbox(
                                "Vizualni sloj za Timelapse" if lang == "sl" else "Visual layer for Timelapse",
                                options=tl_layer_options,
                                index=0,
                                format_func=lambda c, _l=lang: _fmt_index_selectbox_opt(c, _l),
                                key=tl_layer_widget_key,
                            )
                        with col_tl_n:
                            avail_tl = len(items)
                            if avail_tl <= 3:
                                tl_num_frames = avail_tl
                                st.caption(f"{t('tl_frames_label')} **{avail_tl}**")
                            else:
                                tl_max = min(25, avail_tl)
                                tl_default = (
                                    min(12, tl_max)
                                    if t3_interval_cur == INTERVAL_YEARLY
                                    else min(8, tl_max)
                                )
                                tl_num_frames = st.slider(
                                    t("tl_frames_label"),
                                    min_value=3,
                                    max_value=tl_max,
                                    value=tl_default,
                                    step=1,
                                    help=t("tl_frames_help"),
                                    key=f"tab3_tl_frames_{active_sensor}",
                                )
                        with col_tl_spd:
                            tl_speed_sec = _touch_selector(
                                t("tl_speed_label"),
                                options=[0.4, 0.8, 1.2],
                                default=0.8,
                                format_func=lambda s: f"{s:.1f} s",
                                key="tab3_tl_speed",
                            )

                        if is_sar_t3:
                            tl_clear_thr = 10
                        else:
                            tl_clear_thr = st.slider(
                                t("aoi_clear_thr_label"),
                                min_value=20,
                                max_value=95,
                                value=75,
                                step=5,
                                help=t("aoi_clear_thr_help"),
                                key=f"tab3_tl_clear_thr_{active_sensor}",
                            )

                        tl_clicked = st.button(
                            t("btn_generate_tl"),
                            type="primary",
                            width="stretch",
                            key="tab3_tl_btn",
                        )

                    if tl_clicked and active_bbox is not None:
                        tl_items = _select_evenly_spaced_items(items, int(tl_num_frames))
                        tl_prog = st.progress(0.0)
                        tl_status = st.empty()

                        def _on_tl_progress(step: int, total: int, label: str) -> None:
                            frac = min(max(step / max(total, 1), 0.0), 1.0)
                            tl_prog.progress(frac)
                            if step < total:
                                tl_status.caption(t("tl_progress", cur=step + 1, tot=total, date=label))

                        try:
                            st.session_state["tab3_timelapse_data"] = None
                            gc.collect()

                            tl_result = generate_timelapse_frames(
                                items=tl_items,
                                bbox_4326=active_bbox,
                                layer_mode=tl_layer_code,
                                target_epsg=target_crs,
                                resolution=float(selected_resolution),
                                sensor=active_sensor,
                                aoi_polygon_4326=active_polygon,
                                mask_clouds=(not is_sar_t3),
                                min_valid_pct=float(tl_clear_thr),
                                duration_ms=int(round(tl_speed_sec * 1000)),
                                max_width=700,
                                progress_callback=_on_tl_progress,
                                min_swath_coverage_pct=min_swath_guard,
                                candidates_by_date=summary_df.attrs.get("candidates_by_bucket"),
                            )
                            tl_prog.empty()
                            tl_status.empty()

                            tl_result["duration_ms"] = int(round(tl_speed_sec * 1000))
                            tl_result["prefix"] = active_sensor_cfg["file_prefix"]
                            tl_result["resolution_m"] = int(selected_resolution)
                            tl_result["min_valid_pct"] = int(tl_clear_thr)
                            st.session_state["tab3_timelapse_data"] = tl_result
                            gc.collect()
                        except Exception as exc:
                            tl_prog.empty()
                            tl_status.empty()
                            st.error(t("tl_error", err=exc))

                    tl_data: dict[str, Any] | None = st.session_state["tab3_timelapse_data"]
                    if tl_data is not None and tl_data.get("sensor") == active_sensor:
                        tl_frames: list[dict[str, Any]] = tl_data.get("frames", [])
                        tl_replaced = tl_data.get("replaced", [])
                        tl_skipped = tl_data.get("skipped", [])
                        tl_thr_used = int(tl_data.get("min_valid_pct", 75))

                        if tl_replaced:
                            st.success(t("ts_replaced_info", n=len(tl_replaced)))
                            with st.expander(t("ts_replaced_expander"), expanded=False):
                                st.dataframe(pd.DataFrame(tl_replaced), width="stretch", hide_index=True)
                        if tl_skipped:
                            st.info(t("ts_skipped_info_thr", n=len(tl_skipped), thr=tl_thr_used))
                            with st.expander(t("ts_skipped_expander"), expanded=False):
                                st.dataframe(pd.DataFrame(tl_skipped), width="stretch", hide_index=True)

                        if not tl_frames:
                            st.warning(t("tl_empty_warn"))
                        else:
                            desired_ms = int(round(tl_speed_sec * 1000))
                            render_interactive_timelapse_panel(
                                tl_frames,
                                key_prefix=f"ws3_tl_{active_sensor}_{tl_data['layer_mode']}",
                                index_label=str(tl_data.get("layer_mode") or "RGB"),
                                place_stem=str(tl_data.get("prefix") or "AOI"),
                                lang=lang,
                                duration_ms_override=desired_ms,
                                show_mode_and_fps=False,
                                fixed_mode="rgb",
                            )

                            # Interaktivni drsnik po datumih (frame-by-frame scrubber)
                            st.markdown(f"#### {t('tl_scrubber_header')}")
                            if len(tl_frames) == 1:
                                chosen_frame = tl_frames[0]
                            else:
                                frame_indices = list(range(len(tl_frames)))
                                scrub_idx = st.select_slider(
                                    t("tl_scrubber_label"),
                                    options=frame_indices,
                                    value=len(tl_frames) - 1,
                                    format_func=lambda idx: (
                                        f"{tl_frames[idx]['date_str']} ({tl_frames[idx]['platform']})"
                                        + (
                                            f" [{t('ai_frame_archive_tag', lang=lang)}]"
                                            if str(tl_frames[idx].get("date_str", ""))[:4] < "1990"
                                            else ""
                                        )
                                    ),
                                    key=f"tab3_tl_scrubber_{active_sensor}_{tl_data['layer_mode']}",
                                )
                                chosen_frame = tl_frames[int(scrub_idx)]

                            col_sc_l, col_sc_c, col_sc_r = st.columns([0.12, 0.76, 0.12])
                            with col_sc_c:
                                st.image(chosen_frame["png_bytes"], width="stretch")
                                st.caption(
                                    t(
                                        "tl_frame_caption",
                                        date=chosen_frame["date_str"],
                                        platform=chosen_frame["platform"],
                                        valid=chosen_frame["valid_pct"],
                                        scene_id=chosen_frame["scene_id"],
                                    )
                                )

            # -------------------------------------------------------------------
            # PODZAVIHEK 3.4: HITRA OCENA NARAVNIH NESREČ (PRED / MED / PO)
            # -------------------------------------------------------------------
            with sub_dis:
                st.subheader(t("dis_header"))
                st.caption(t("dis_intro"))

                with st.container(border=True):
                    # 1. Hitri primeri resničnih dogodkov v Sloveniji
                    preset_name_key = "name_en" if lang == "en" else "name_sl"
                    dis_preset_id = _touch_selector(
                        t("dis_preset_label"),
                        options=DISASTER_PRESET_KEYS,
                        default="custom",
                        format_func=lambda pid, _nk=preset_name_key: SLOVENIA_CASE_STUDIES[pid][_nk],
                        key="tab5_preset_selector",
                    )
                    preset_cfg = SLOVENIA_CASE_STUDIES[dis_preset_id]

                    # Ob izbiri slovenskega primera samodejno nastavi vrsto nesreče in datum dogodka
                    if st.session_state.get("tab5_last_preset") != dis_preset_id:
                        st.session_state["tab5_last_preset"] = dis_preset_id
                        if dis_preset_id != "custom":
                            st.session_state["tab5_disaster_type_selector"] = preset_cfg["disaster_type"]
                            st.session_state["tab5_event_date_input"] = preset_cfg["event_date"]

                    if "tab5_event_date_input" not in st.session_state:
                        st.session_state["tab5_event_date_input"] = date(2023, 8, 4)

                    if dis_preset_id != "custom":
                        full_t_key = "full_title_en" if lang == "en" else "full_title_sl"
                        desc_key = "desc_en" if lang == "en" else "desc_sl"
                        st.info(
                            t(
                                "dis_active_preset_note",
                                title=preset_cfg[full_t_key],
                                desc=preset_cfg[desc_key],
                                lat=float(preset_cfg["lat"]),
                                lon=float(preset_cfg["lon"]),
                                rad=int(preset_cfg["radius_m"]),
                            )
                        )

                    # 2. Vrsta nesreče (touch pills)
                    dis_type = _touch_selector(
                        t("dis_type_label"),
                        options=DISASTER_TYPE_KEYS,
                        default=DISASTER_FLOOD,
                        format_func=lambda k, _lang=lang: t(DISASTER_TYPE_I18N[k], lang=_lang),
                        key="tab5_disaster_type_selector",
                    )

                    # 3. Datum dogodka, iskalno okno in prag za poplave
                    if dis_type == DISASTER_FLOOD:
                        dc1, dc2, dc3 = st.columns([1.0, 1.0, 1.0])
                    else:
                        dc1, dc2 = st.columns([1.0, 1.0])
                        dc3 = None

                    with dc1:
                        _dis_max_d = date.today()
                        _clamp_session_date("tab5_event_date_input", _dis_max_d, HISTORICAL_MIN_DATE, _dis_max_d)
                        dis_event_date = st.date_input(
                            t("dis_event_date_label"),
                            min_value=HISTORICAL_MIN_DATE,
                            max_value=_dis_max_d,
                            key="tab5_event_date_input",
                        )
                    with dc2:
                        dis_window_days = st.slider(
                            t("dis_window_label"),
                            min_value=30,
                            max_value=120,
                            value=60,
                            step=5,
                            key="tab5_window_days",
                        )
                    dis_flood_thr = -16.0
                    if dc3 is not None:
                        with dc3:
                            dis_flood_thr = st.slider(
                                t("dis_flood_thr_label"),
                                min_value=-22.0,
                                max_value=-10.0,
                                value=-16.0,
                                step=0.5,
                                key="tab5_flood_thr_db",
                            )

                    btn_run_disaster = st.button(
                        t("dis_btn_run"),
                        type="primary",
                        width="stretch",
                        key="tab5_btn_run",
                    )

                if btn_run_disaster:
                    if dis_preset_id != "custom" and preset_cfg["lat"] is not None:
                        dis_bbox_4326, _dis_bbox_3794 = bbox_from_point_wgs84(
                            float(preset_cfg["lat"]),
                            float(preset_cfg["lon"]),
                            float(preset_cfg["radius_m"]),
                        )
                        dis_poly = None
                        dis_res_m = max(int(selected_resolution), 10)
                    else:
                        dis_bbox_4326 = active_bbox or bbox_4326
                        dis_poly = active_polygon
                        dis_res_m = max(int(selected_resolution), 10)

                    dis_prog = st.progress(0.0)
                    dis_status = st.empty()

                    def _on_dis_prog(frac: float, msg: str) -> None:
                        dis_prog.progress(min(max(float(frac), 0.0), 1.0))
                        dis_status.caption(msg)

                    try:
                        dis_out = run_disaster_assessment(
                            disaster_type=str(dis_type),
                            bbox_4326=dis_bbox_4326,
                            event_date=dis_event_date,
                            target_crs=target_crs,
                            resolution=int(dis_res_m),
                            search_window_days=int(dis_window_days),
                            flood_threshold_db=float(dis_flood_thr),
                            aoi_polygon_4326=dis_poly,
                            lang=lang,
                            progress_cb=_on_dis_prog,
                        )
                        st.session_state["tab5_disaster_result"] = dis_out
                        st.session_state["tab5_sent_to_carto"] = False
                        dis_prog.empty()
                        dis_status.empty()
                        gc.collect()
                    except Exception as exc:
                        dis_prog.empty()
                        dis_status.empty()
                        st.error(t("dis_error", err=exc))

                dis_res_show: dict[str, Any] | None = st.session_state.get("tab5_disaster_result")
                if isinstance(dis_res_show, dict) and dis_res_show.get("class_da") is not None:
                    st.divider()
                    d_sum = dis_res_show["summary"]
                    d_type_show = str(dis_res_show["disaster_type"])
                    d_crs_show = str(dis_res_show["crs"])
                    d_sensor_cfg = SENSOR_META.get(dis_res_show["sensor"], SENSOR_META[SENSOR_S1])

                    # 1. KPI Metric Row
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric(
                        t("dis_kpi_dates"),
                        f"{dis_res_show['date_pre']} → {dis_res_show['date_event']}",
                    )
                    k2.metric(
                        t("dis_kpi_affected_ha"),
                        f"{d_sum['affected_area_ha']:,.2f} ha",
                        delta=f"{d_sum['affected_area_km2']:.3f} km²",
                        delta_color="off",
                    )
                    k3.metric(
                        t("dis_kpi_affected_pct"),
                        f"{d_sum['affected_pct']:.2f} %",
                    )
                    k4.metric(
                        t("dis_kpi_crs"),
                        f"{d_crs_show} · {d_sensor_cfg['short_name']}",
                    )

                    if d_type_show == DISASTER_FLOOD:
                        st.caption(
                            t(
                                "dis_perm_water_note",
                                perm=d_sum.get("permanent_water_ha", 0.0),
                                flood=d_sum.get("newly_flooded_ha", d_sum["affected_area_ha"]),
                                km2=d_sum["affected_area_km2"],
                                thr=d_sum.get("threshold_db", -16.0),
                            )
                        )

                    # 2. Interactive Slippy Map Overlay
                    st.markdown(f"#### {t('dis_map_header')}")
                    dis_opacity_pct = st.slider(
                        t("dis_opacity_label"),
                        min_value=0,
                        max_value=100,
                        value=85,
                        step=5,
                        key="tab5_dis_opacity",
                    )
                    specs_show = get_class_specs(d_type_show)
                    lbl_k = "en" if lang == "en" else "sl"
                    swatch_items = [
                        (str(sp[lbl_k]), str(sp["hex"]))
                        for sp in specs_show
                        if sp["affected"] or (d_type_show == DISASTER_FLOOD and sp["code"] == 1)
                    ]
                    st.markdown(
                        build_horizontal_colorbar_html(
                            cmap_name="Greys",
                            vmin=0.0,
                            vmax=1.0,
                            label=t(DISASTER_TYPE_I18N[d_type_show]),
                            discrete_items=swatch_items,
                        ),
                        unsafe_allow_html=True,
                    )
                    dis_uri, dis_bounds = raster_to_map_overlay_png(
                        dis_res_show["class_da"],
                        src_epsg=d_crs_show,
                        is_rgb=False,
                        discrete_rgba_map=build_slippy_rgba_map(d_type_show),
                    )
                    d_bbox = dis_res_show.get("bbox_4326") or active_bbox
                    c_lat_d = 0.5 * (d_bbox[1] + d_bbox[3]) if d_bbox is not None else center_lat
                    c_lon_d = 0.5 * (d_bbox[0] + d_bbox[2]) if d_bbox is not None else center_lon
                    slippy_dis = build_satellite_slippy_map(
                        center_lat=c_lat_d,
                        center_lon=c_lon_d,
                        zoom=None,
                        basemap_mode=str(st.session_state.get("map_basemap", "satellite")),
                        overlay_layers=[
                            {
                                "name": f"🚨 {t(DISASTER_TYPE_I18N[d_type_show])} ({dis_res_show['date_event']})",
                                "image": dis_uri,
                                "bounds": dis_bounds,
                                "opacity": float(dis_opacity_pct) / 100.0,
                                "show": True,
                                "zindex": 18,
                            }
                        ],
                        aoi_bbox_4326=d_bbox,
                        aoi_polygon_geojson=dis_res_show.get("polygon_4326"),
                        aoi_outline_label=t("slippy_aoi_outline"),
                        lang=lang,
                    )
                    st_folium(
                        slippy_dis,
                        height=470,
                        use_container_width=True,
                        returned_objects=[],
                        key=(
                            f"tab5_dis_slippy_{d_type_show}_{dis_res_show['date_pre']}_"
                            f"{dis_res_show['date_event']}_{dis_opacity_pct}_"
                            f"{st.session_state.get('map_basemap', 'satellite')}"
                        ),
                    )
                    st.caption(t("geodetic_separation_caption", crs=d_crs_show))

                    # 3. Before / After Zoomable Leaflet Curtain Swipe Comparison
                    has_dis_zoom_swipe = bool(
                        dis_res_show.get("overlay_uri_pre")
                        and dis_res_show.get("overlay_uri_post")
                        and dis_res_show.get("overlay_bounds_pre")
                        and dis_res_show.get("overlay_bounds_post")
                    )
                    if has_dis_zoom_swipe or (
                        dis_res_show.get("swipe_png_pre") and dis_res_show.get("swipe_png_post")
                    ):
                        st.markdown(f"#### {t('dis_swipe_header')}")
                        if has_dis_zoom_swipe:
                            st.caption(t("swipe_zoom_hint"))
                            dis_swipe_html = build_zoomable_swipe_map(
                                overlay_uri_t1=dis_res_show["overlay_uri_pre"],
                                bounds_t1=dis_res_show["overlay_bounds_pre"],
                                overlay_uri_t2=dis_res_show["overlay_uri_post"],
                                bounds_t2=dis_res_show["overlay_bounds_post"],
                                label_t1=t("dis_swipe_pre_lbl", date=dis_res_show["date_pre"]),
                                label_t2=t("dis_swipe_post_lbl", date=dis_res_show["date_event"]),
                                center_lat=c_lat_d,
                                center_lon=c_lon_d,
                                basemap_mode=str(st.session_state.get("map_basemap", "satellite")),
                                aoi_bbox_4326=d_bbox,
                                aoi_polygon_geojson=dis_res_show.get("polygon_4326"),
                                aoi_outline_label=t("slippy_aoi_outline"),
                                height=470,
                                opacity=1.0,
                                lang=lang,
                            )
                            components.html(dis_swipe_html, height=480, scrolling=False)
                        else:
                            _render_before_after_swipe_html(
                                png_t1_bytes=dis_res_show["swipe_png_pre"],
                                png_t2_bytes=dis_res_show["swipe_png_post"],
                                label_t1=t("dis_swipe_pre_lbl", date=dis_res_show["date_pre"]),
                                label_t2=t("dis_swipe_post_lbl", date=dis_res_show["date_event"]),
                                height=500,
                            )

                    # 4. Severity / Area Breakdown Table + Plotly Bar Chart
                    st.markdown(f"#### {t('dis_breakdown_header')}")
                    bdf: pd.DataFrame = dis_res_show["breakdown_df"]
                    col_tbl, col_bar = st.columns([1.05, 1.15], gap="medium")
                    with col_tbl:
                        show_tbl = pd.DataFrame(
                            {
                                t("dis_col_class"): bdf["class_label"],
                                t("dis_col_ha"): bdf["area_ha"],
                                t("dis_col_km2"): bdf["area_km2"],
                                t("dis_col_pct"): bdf["pct"],
                            }
                        )
                        st.dataframe(show_tbl, width="stretch", hide_index=True)
                    with col_bar:
                        fig_bar = go.Figure(
                            data=[
                                go.Bar(
                                    x=bdf["area_ha"],
                                    y=bdf["class_label"],
                                    orientation="h",
                                    marker=dict(color=bdf["hex"].tolist(), line=dict(color="#334155", width=0.8)),
                                    text=[f"{v:,.1f} ha ({p:.1f}%)" for v, p in zip(bdf["area_ha"], bdf["pct"])],
                                    textposition="auto",
                                )
                            ]
                        )
                        fig_bar.update_layout(
                            title=dict(text=t("dis_chart_title", crs=d_crs_show), font=dict(size=13, color="#0F172A")),
                            xaxis_title=t("dis_col_ha"),
                            yaxis=dict(autorange="reversed"),
                            height=max(240, 56 * len(bdf) + 90),
                            margin=dict(l=12, r=24, t=42, b=36),
                            plot_bgcolor="#FFFFFF",
                            paper_bgcolor="#FFFFFF",
                            font=dict(color="#0F172A", size=11),
                        )
                        st.plotly_chart(make_plotly_touch_safe(fig_bar, hovermode="closest"), width="stretch", config=PLOTLY_TOUCH_SAFE_CONFIG, key="tab5_dis_breakdown_bar")

                    # 5. Export GeoTIFF + 1-Click Send to Cartography (Workspace 4)
                    act_c1, act_c2 = st.columns(2)
                    with act_c1:
                        st.download_button(
                            label=t("dis_btn_dl_tif"),
                            data=dis_res_show["tif_bytes"],
                            file_name=dis_res_show["tif_filename"],
                            mime="image/tiff",
                            width="stretch",
                            key="tab5_dl_tif",
                        )
                    with act_c2:
                        if st.button(
                            t("dis_btn_send_carto"),
                            type="primary",
                            width="stretch",
                            key="tab5_btn_send_carto",
                        ):
                            st.session_state["tab4_pending_source_select"] = "tab5_disaster"
                            st.session_state["tab5_sent_to_carto"] = True
                            st.session_state["pending_workspace"] = "ws_geo"
                            st.rerun(scope="app")

                    if st.session_state.get("tab5_sent_to_carto"):
                        st.success(t("dis_sent_carto_ok"))

        _render_ws2_analysis_tabs()

    # =======================================================================
    # WORKSPACE 5: KONVERZACIJSKI AI AGENT ZA DALJINSKO ZAZNAVANJE (GEMINI)
    # =======================================================================
    elif active_ws == "ws_ai":
        st.session_state["_last_rendered_map_key"] = None
        _auth_u_ws5 = st.session_state.get("auth_user")
        _ws5_logged_in = isinstance(_auth_u_ws5, dict) and bool(_auth_u_ws5.get("username"))
        _ws5_uname: str | None = str(_auth_u_ws5["username"]) if _ws5_logged_in else None

        # Inicializiraj in naloži seznam pogovorov (za prijavljene uporabnike ali goste)
        all_threads = _ensure_ai_chat_threads_loaded(_ws5_uname)
        active_tid = str(st.session_state.get("ai_active_thread_id") or "")
        saved_thread_count = sum(1 for th in all_threads if th.get("messages"))

        # Razreši aktivni Gemini model in ključ iz stranske vrstice (brez podvojenih widgetov)
        effective_gemini_model = resolve_gemini_model_id(
            str(st.session_state.get("gemini_model") or DEFAULT_GEMINI_MODEL),
            custom_id=str(st.session_state.get("gemini_custom_model") or ""),
        )
        _display_gemini_model = str(st.session_state.get("active_gemini_model") or effective_gemini_model).strip() or effective_gemini_model
        cur_api_key, _key_src_ws5 = get_active_gemini_api_key(st.session_state.get("tab6_gemini_key"))
        model_status_pill = (
            t("ai_ws5_pill_model", lang=lang, model=_display_gemini_model)
            if cur_api_key
            else t("ai_ws5_pill_local", lang=lang)
        )

        # --- 1. Kompakten zgornji naslovni pas (☰ Pogovori + naslov + statusne značke) ---
        tog_col, title_col, pills_col = st.columns([1.05, 2.75, 1.8], vertical_alignment="center")
        with tog_col:
            if st.button(
                t("ai_hist_toggle_btn", lang=lang, n=saved_thread_count),
                width="stretch",
                key="ws5_toggle_history_btn",
            ):
                st.session_state["ws5_show_history_panel"] = not bool(
                    st.session_state.get("ws5_show_history_panel", True)
                )
                st.rerun()
        with title_col:
            st.subheader(t("ai_header"))
        with pills_col:
            pills_html_parts = [f'<span class="geo-badge">{model_status_pill}</span>']
            if _ws5_logged_in:
                pills_html_parts.append(
                    f'<span class="geo-badge">{t("ai_chat_cloud_pill", lang=lang)}</span>'
                )
            else:
                pills_html_parts.append(
                    f'<span class="geo-badge">{t("ai_hist_guest_pill", lang=lang)}</span>'
                )
            st.markdown(
                '<div style="display:flex;flex-wrap:wrap;justify-content:flex-end;gap:4px;">'
                + "".join(pills_html_parts)
                + "</div>",
                unsafe_allow_html=True,
            )

        show_hist_panel = bool(st.session_state.get("ws5_show_history_panel", True))
        if show_hist_panel:
            col_hist, col_chat = st.columns([0.28, 0.72], gap="medium")
        else:
            col_hist = None
            col_chat = st.container()

        # --- 2A. Levi panel pogovorov (Gemini-slog) ---
        if col_hist is not None:
            with col_hist:
                with st.container(border=True):
                    st.markdown(f"**{t('ai_hist_panel_title', lang=lang)}**")
                    if st.button(
                        t("ai_hist_new_btn", lang=lang),
                        type="primary",
                        width="stretch",
                        key="ws5_hist_new_chat_btn",
                    ):
                        _start_new_ai_chat_thread(_ws5_uname)
                        gc.collect()
                        st.rerun()

                    display_threads = [
                        th
                        for th in all_threads
                        if th.get("messages")
                    ]
                    search_q_hist = ""
                    if len(display_threads) >= 3:
                        search_q_hist = st.text_input(
                            "Search chats",
                            placeholder=t("ai_hist_search_ph", lang=lang),
                            label_visibility="collapsed",
                            key="ws5_hist_search_input",
                        ).strip().lower()

                    filtered_threads = (
                        [
                            th
                            for th in display_threads
                            if search_q_hist in str(th.get("title") or "").lower()
                            or any(
                                search_q_hist in str(m.get("content") or "").lower()
                                for m in (th.get("messages") or [])
                            )
                        ]
                        if search_q_hist
                        else display_threads
                    )

                    if not filtered_threads:
                        st.caption(
                            t("ai_hist_no_match", lang=lang)
                            if search_q_hist
                            else t("ai_hist_empty", lang=lang)
                        )
                    else:
                        for th in filtered_threads:
                            tid = str(th.get("id") or "")
                            is_active_th = tid == active_tid
                            is_pinned_th = bool(th.get("pinned", False))
                            th_title = str(th.get("title") or "Nov pogovor").strip()
                            if len(th_title) > 34:
                                th_title_short = th_title[:33].rstrip() + "…"
                            else:
                                th_title_short = th_title
                            pin_pref = "📌 " if is_pinned_th else ""
                            n_turns_th = sum(
                                1 for m in (th.get("messages") or []) if m.get("role") == "user"
                            )
                            upd_short = str(th.get("updated_at") or "")[:10]
                            btn_lbl = (
                                f"{pin_pref}{th_title_short}"
                                if n_turns_th == 0
                                else f"{pin_pref}{th_title_short} · {n_turns_th}"
                            )

                            row_main, row_menu = st.columns([0.82, 0.18], gap="small")
                            with row_main:
                                if st.button(
                                    btn_lbl,
                                    type="primary" if is_active_th else "secondary",
                                    width="stretch",
                                    help=f"{th_title} ({upd_short})" if upd_short else th_title,
                                    key=f"ws5_th_open_{tid}",
                                ):
                                    if not is_active_th:
                                        _activate_ai_chat_thread(tid, _ws5_uname)
                                        st.rerun()
                            with row_menu:
                                with st.popover("⋮", width="stretch"):
                                    new_nm = st.text_input(
                                        t("ai_hist_rename_lbl", lang=lang),
                                        value=th_title,
                                        key=f"ws5_th_ren_in_{tid}",
                                    )
                                    if st.button(
                                        t("ai_hist_rename_save", lang=lang),
                                        width="stretch",
                                        key=f"ws5_th_ren_save_{tid}",
                                    ):
                                        if str(new_nm or "").strip():
                                            st.session_state["ai_chat_threads"] = rename_chat_thread(
                                                _ws5_uname,
                                                tid,
                                                str(new_nm).strip(),
                                                threads=list(st.session_state.get("ai_chat_threads") or []),
                                                sync=bool(_ws5_logged_in),
                                            )
                                            st.rerun()

                                    pin_lbl = (
                                        t("ai_hist_unpin_btn", lang=lang)
                                        if is_pinned_th
                                        else t("ai_hist_pin_btn", lang=lang)
                                    )
                                    if st.button(
                                        pin_lbl,
                                        width="stretch",
                                        key=f"ws5_th_pin_{tid}",
                                    ):
                                        st.session_state["ai_chat_threads"] = toggle_pin_chat_thread(
                                            _ws5_uname,
                                            tid,
                                            threads=list(st.session_state.get("ai_chat_threads") or []),
                                            sync=bool(_ws5_logged_in),
                                        )
                                        st.rerun()

                                    if _ws5_logged_in and th.get("messages"):
                                        if st.button(
                                            t("ai_hist_save_proj_btn", lang=lang),
                                            width="stretch",
                                            key=f"ws5_th_save_proj_{tid}",
                                        ):
                                            _proj_auto_name = f"AI · {th_title[:36]} ({date.today().isoformat()})"
                                            _p_pay = _collect_current_workspace_payload(
                                                center_lat=float(center_lat),
                                                center_lon=float(center_lon),
                                                bbox_4326=bbox_4326,
                                                aoi_polygon_4326=aoi_polygon_4326,
                                                loc_label=str(loc_label),
                                            )
                                            _p_pay["ai_chat_messages"] = list(th.get("messages") or [])
                                            save_user_project(
                                                str(_ws5_uname),
                                                _proj_auto_name,
                                                f"AI chat: {th_title}",
                                                _p_pay,
                                                sync=True,
                                            )
                                            _maybe_auto_save_session()
                                            st.toast(t("proj_saved_ok", lang=lang, name=_proj_auto_name))

                                    if st.button(
                                        t("ai_hist_delete_btn", lang=lang),
                                        width="stretch",
                                        key=f"ws5_th_del_{tid}",
                                    ):
                                        remaining = delete_chat_thread(
                                            _ws5_uname,
                                            tid,
                                            threads=list(st.session_state.get("ai_chat_threads") or []),
                                            sync=bool(_ws5_logged_in),
                                        )
                                        rt_c = dict(st.session_state.get("_ai_thread_runtime_cache") or {})
                                        rt_c.pop(tid, None)
                                        st.session_state["_ai_thread_runtime_cache"] = rt_c
                                        st.session_state["ai_chat_threads"] = remaining
                                        if tid == active_tid:
                                            st.session_state["ai_active_thread_id"] = None
                                            st.session_state["ai_chat_messages"] = []
                                            st.session_state["ai_chat_results"] = {}
                                            st.session_state["ai_last_analysis_context"] = None
                                            st.session_state["ai_last_map_layout"] = None
                                            st.session_state["tab6_ai_result"] = None
                                            _ensure_ai_chat_threads_loaded(_ws5_uname)
                                        st.rerun()

        # --- 2B. Desni aktivni pogovor ---
        chat_messages: list[dict[str, Any]] = list(st.session_state.get("ai_chat_messages") or [])
        with col_chat:
            active_thread_obj = next(
                (th for th in (st.session_state.get("ai_chat_threads") or []) if str(th.get("id")) == active_tid),
                None,
            )
            if not chat_messages:
                welcome_html = (
                    f'<div style="background:#F0FDFA;border:1px solid #99F6E4;border-left:4px solid #0F766E;'
                    f'border-radius:10px;padding:16px 18px;margin:4px 0 14px 0;">'
                    f'<div style="font-size:16px;font-weight:700;color:#0F172A;margin-bottom:6px;">'
                    f'🛰️ {t("ai_chat_welcome_title")}</div>'
                    f'<div style="font-size:13.5px;color:#334155;line-height:1.5;">'
                    f'{t("ai_chat_welcome_body")}</div>'
                    f'</div>'
                )
                st.markdown(welcome_html, unsafe_allow_html=True)
                st.caption(t("ai_examples_label"))
                ex_cols = st.columns(2)
                ex_lang_k = "en" if lang == "en" else "sl"
                for ex_idx, ex_item in enumerate(AI_EXAMPLE_PROMPTS):
                    ex_text = ex_item[ex_lang_k]
                    with ex_cols[ex_idx % 2]:
                        if st.button(
                            ex_text,
                            width="stretch",
                            key=f"tab6_ex_{ex_item['id']}",
                        ):
                            clean_ex = ex_text.split(" ", 1)[1] if " " in ex_text else ex_text
                            st.session_state["ai_pending_chat_prompt"] = clean_ex
                            st.rerun()
            else:
                if active_thread_obj and active_thread_obj.get("title"):
                    st.caption(f"💬 **{active_thread_obj['title']}**")

                # Subtle hint when a cloud-restored conversation's interactive maps are not in RAM yet
                chat_results_map = st.session_state.get("ai_chat_results") or {}
                has_cloud_only_analysis = any(
                    m.get("role") == "assistant"
                    and m.get("action") in ("run_analysis", "generate_map", "ground_truthing")
                    and (not m.get("result_id") or str(m.get("result_id")) not in chat_results_map)
                    for m in chat_messages
                )
                if has_cloud_only_analysis:
                    st.info(t("ai_hist_cloud_regen_hint", lang=lang))

                # Prvi vstop v Delovni prostor 5 z obstoječim pogovorom -> enkratni gladek pomik na zadnji odgovor
                if not st.session_state.get("_ws5_entered_once"):
                    st.session_state["_ws5_entered_once"] = True
                    _bump_ws5_scroll_nonce()

                # Izris zgodovine večkrožnega pogovora (vsak krog ima ročni gumb Skrči/Razširi; privzeto: zadnja 2 odprta, starejši skrčeni)
                chat_turns = group_ai_chat_turns(chat_messages)
                total_turns = len(chat_turns)
                if total_turns >= 2:
                    bc1, bc2, _bc_sp = st.columns([1.45, 1.55, 5.0], gap="small")
                    with bc1:
                        if st.button(
                            t("ai_turns_expand_all_btn", lang=lang),
                            key=f"ws5_bulk_exp_all_{active_tid}",
                            width="stretch",
                        ):
                            cur_m = dict(st.session_state.get("ws5_turn_expanded") or {})
                            for _ti in range(total_turns):
                                cur_m[f"{active_tid}_{_ti}"] = True
                            st.session_state["ws5_turn_expanded"] = cur_m
                            st.rerun()
                    with bc2:
                        if st.button(
                            t("ai_turns_collapse_older_btn", lang=lang),
                            key=f"ws5_bulk_col_old_{active_tid}",
                            width="stretch",
                        ):
                            cur_m = dict(st.session_state.get("ws5_turn_expanded") or {})
                            for _ti in range(total_turns):
                                cur_m[f"{active_tid}_{_ti}"] = _ti >= max(0, total_turns - KEEP_EXPANDED_TURNS)
                            st.session_state["ws5_turn_expanded"] = cur_m
                            st.rerun()

                exp_map = st.session_state.get("ws5_turn_expanded") or {}
                editing_turn_idx = st.session_state.get("ai_editing_turn_idx")
                for turn in chat_turns:
                    t_idx = int(turn["turn_idx"])
                    if t_idx == total_turns - 1:
                        st.markdown('<div id="ws5-latest-turn-anchor"></div>', unsafe_allow_html=True)
                    is_turn_exp = bool(
                        editing_turn_idx == t_idx
                        or get_turn_expanded_state(exp_map, active_tid, t_idx, total_turns)
                    )
                    _render_ai_chat_turn(
                        turn,
                        target_crs=target_crs,
                        lang=lang,
                        thread_id=active_tid,
                        total_turns=total_turns,
                        is_expanded=is_turn_exp,
                        chat_results=chat_results_map,
                    )

                # Enkratni samodejni pomik do zadnjega odgovora (samo ob odprtju/preklopu pogovora ali novem odgovoru)
                cur_scroll_nonce = int(st.session_state.get("_ws5_scroll_nonce", 0))
                last_scrolled_nonce = int(st.session_state.get("_ws5_last_scrolled_nonce", -1))
                if cur_scroll_nonce != last_scrolled_nonce:
                    st.session_state["_ws5_last_scrolled_nonce"] = cur_scroll_nonce
                    components.html(
                        f"""<script>
                        // scroll_nonce={cur_scroll_nonce}
                        setTimeout(function() {{
                            try {{
                                var el = window.parent.document.getElementById('ws5-latest-turn-anchor');
                                if (el) {{ el.scrollIntoView({{ behavior: 'smooth', block: 'start' }}); }}
                            }} catch (e) {{}}
                        }}, 180);
                        </script>""",
                        height=0,
                    )

        # --- 3. Opcijska terenska fotografija za GNSS analizo + spodnje vnosno polje (st.chat_input) ---
        photo_nonce = int(st.session_state.get("_ws6_photo_nonce", 0))
        _compass_opts = [
            ("unknown", "Neznana smer" if lang == "sl" else "Unknown heading"),
            ("N", "Pogled proti S (N)" if lang == "sl" else "Facing North (N)"),
            ("E", "Pogled proti V (E)" if lang == "sl" else "Facing East (E)"),
            ("S", "Pogled proti J (S)" if lang == "sl" else "Facing South (S)"),
            ("W", "Pogled proti Z (W)" if lang == "sl" else "Facing West (W)"),
            ("360", "360° / navzgor (nebo)" if lang == "sl" else "360° / upward (sky)"),
        ]
        _compass_codes = [c[0] for c in _compass_opts]
        _compass_labels = {c[0]: c[1] for c in _compass_opts}

        gt_quick_clicked = False
        preview_photo_bytes: bytes | None = None
        preview_exif: dict[str, Any] | None = None
        _compass_key = f"ws6_gnss_photo_compass_{photo_nonce}"
        if _compass_key not in st.session_state:
            st.session_state[_compass_key] = "unknown"

        with st.expander(t("ai_photo_expander"), expanded=False):
            up_photo = st.file_uploader(
                t("ai_photo_upload_label"),
                type=["jpg", "jpeg", "png", "webp", "heic", "heif"],
                accept_multiple_files=False,
                key=f"ws6_gnss_photo_up_{photo_nonce}",
            )
            _raw_prev_photo: bytes | None = None
            if up_photo is not None:
                try:
                    _raw_prev_photo = up_photo.getvalue()
                except Exception:
                    _raw_prev_photo = None
                _cur_photo_sig = (
                    str(up_photo.name or ""),
                    int(getattr(up_photo, "size", len(_raw_prev_photo or b""))),
                )
                _is_new_photo = _cur_photo_sig != st.session_state.get("_last_photo_sig")
                if _is_new_photo:
                    # Immediately clear any stale EXIF/preview/heading state from previous uploads
                    st.session_state.pop("_ws6_photo_heading_deg", None)
                    st.session_state.pop("_ws6_photo_exif_cache", None)
                    st.session_state.pop("_ws6_photo_preview_cache", None)
                    st.session_state["_last_photo_sig"] = _cur_photo_sig
                if _raw_prev_photo:
                    preview_exif = extract_photo_exif(_raw_prev_photo)
                    try:
                        preview_photo_bytes = convert_heif_to_jpeg_bytes(
                            _raw_prev_photo,
                            filename=str(up_photo.name or ""),
                        )
                    except Exception:
                        preview_photo_bytes = _raw_prev_photo
                if _is_new_photo:
                    if (
                        isinstance(preview_exif, dict)
                        and preview_exif.get("has_heading")
                        and preview_exif.get("heading_deg") is not None
                    ):
                        _ex_hd_val = float(preview_exif["heading_deg"])
                        st.session_state["_ws6_photo_heading_deg"] = _ex_hd_val
                        st.session_state[_compass_key] = _deg_to_cardinal_code(_ex_hd_val)
                    else:
                        st.session_state["_ws6_photo_heading_deg"] = None
                        st.session_state[_compass_key] = "unknown"
            else:
                if st.session_state.get("_last_photo_sig") is not None:
                    st.session_state[_compass_key] = "unknown"
                st.session_state.pop("_last_photo_sig", None)
                st.session_state.pop("_ws6_photo_heading_deg", None)
                st.session_state.pop("_ws6_photo_exif_cache", None)
                st.session_state.pop("_ws6_photo_preview_cache", None)

            photo_compass = st.pills(
                t("ai_photo_compass_label"),
                options=_compass_codes,
                format_func=lambda code: _compass_labels.get(code, code),
                key=_compass_key,
            ) or "unknown"

            if up_photo is not None:
                if preview_photo_bytes:
                    c_img, c_info = st.columns([0.85, 2.35], vertical_alignment="center")
                    with c_img:
                        st.image(preview_photo_bytes, width=160)
                    with c_info:
                        _has_gps = bool(isinstance(preview_exif, dict) and preview_exif.get("has_gps"))
                        _has_hd = bool(
                            isinstance(preview_exif, dict)
                            and preview_exif.get("has_heading")
                            and preview_exif.get("heading_deg") is not None
                        )
                        _dt_s = str(preview_exif.get("captured_at") or "").strip() if isinstance(preview_exif, dict) else ""
                        _dt_part = (
                            (f" · Datum: {_dt_s}" if lang == "sl" else f" · Date: {_dt_s}")
                            if _dt_s
                            else ""
                        )
                        _hd_deg_f = float(preview_exif["heading_deg"]) if (_has_hd and preview_exif is not None) else 0.0
                        _hd_short = (
                            _deg_to_cardinal_sl(_hd_deg_f).split()[0]
                            if lang == "sl"
                            else _deg_to_cardinal_code(_hd_deg_f)
                        )
                        if _has_gps and preview_exif is not None:
                            _ex_lat = float(preview_exif["lat"])
                            _ex_lon = float(preview_exif["lon"])
                            _ex_e = preview_exif.get("d96_e")
                            _ex_n = preview_exif.get("d96_n")
                            if _ex_e is not None and _ex_n is not None:
                                _loc_txt = (
                                    f"📍 EXIF lokacija: {_ex_lat:.5f}°, {_ex_lon:.5f}° (D96/TM: E {float(_ex_e):.1f}, N {float(_ex_n):.1f})"
                                    if lang == "sl"
                                    else f"📍 EXIF location: {_ex_lat:.5f}°, {_ex_lon:.5f}° (D96/TM: E {float(_ex_e):.1f}, N {float(_ex_n):.1f})"
                                )
                            else:
                                _loc_txt = (
                                    f"📍 EXIF lokacija: {_ex_lat:.5f}°, {_ex_lon:.5f}°"
                                    if lang == "sl"
                                    else f"📍 EXIF location: {_ex_lat:.5f}°, {_ex_lon:.5f}°"
                                )
                            if _has_hd:
                                _hd_txt = (
                                    f" · 🧭 Smer pogleda: {_hd_deg_f:.0f}° ({_hd_short})"
                                    if lang == "sl"
                                    else f" · 🧭 Camera heading: {_hd_deg_f:.0f}° ({_hd_short})"
                                )
                            else:
                                _hd_txt = (
                                    " · Smer pogleda ni v EXIF"
                                    if lang == "sl"
                                    else " · Camera heading not in EXIF"
                                )
                            st.success(f"{_loc_txt}{_hd_txt}{_dt_part}")
                        elif _has_hd:
                            st.info(
                                (
                                    f"🧭 Smer pogleda zaznana iz EXIF/XMP: {_hd_deg_f:.0f}° ({_hd_short}) · ℹ️ Brez EXIF GPS (fotografije iz e-pošte / Gmaila ali Google Foto imajo iz zasebnosti odstranjeno lokacijo — za samodejni GPS in smer izberite izvirno fotografijo iz Samsung Galerije (DCIM/Camera) ali Mojih datotek, sicer se uporabi aktivna točka z zemljevida).{_dt_part}"
                                    if lang == "sl"
                                    else f"🧭 Camera heading detected from EXIF/XMP: {_hd_deg_f:.0f}° ({_hd_short}) · ℹ️ No EXIF GPS (photos from email attachments / Gmail or Google Photos have location stripped for privacy — pick the original photo from Samsung Gallery (DCIM/Camera) or My Files for automatic GPS & heading, otherwise the active map point is used).{_dt_part}"
                                )
                            )
                        else:
                            st.info(
                                "ℹ️ Brez EXIF GPS (fotografije iz e-pošte / Gmaila ali Google Foto imajo iz zasebnosti odstranjeno lokacijo — za samodejni GPS in smer izberite izvirno fotografijo iz Samsung Galerije (DCIM/Camera) ali Mojih datotek, sicer se uporabi aktivna točka z zemljevida)."
                                if lang == "sl"
                                else "ℹ️ No EXIF GPS (photos from email attachments / Gmail or Google Photos have location stripped for privacy — pick the original photo from Samsung Gallery (DCIM/Camera) or My Files for automatic GPS & heading, otherwise the active map point is used)."
                            )
                        st.caption(
                            f"✅ {t('ai_photo_attached_badge')}: `{up_photo.name}` ({_compass_labels.get(photo_compass, '')})"
                        )
                        gt_quick_clicked = st.button(
                            t("ai_gt_btn_validate", lang=lang),
                            type="primary",
                            width="stretch",
                            key=f"ws6_gt_validate_btn_{photo_nonce}",
                        )
                else:
                    st.caption(f"✅ {t('ai_photo_attached_badge')}: `{up_photo.name}` ({_compass_labels.get(photo_compass, '')})")

        typed_prompt = st.chat_input(
            t("ai_chat_input_placeholder"),
            key="ws5_ai_chat_input",
        )
        pending_rerun = st.session_state.pop("ai_pending_rerun_turn", None)
        pending_starter = st.session_state.pop("ai_pending_chat_prompt", None)

        rerun_is_gt = False
        rerun_gt_spec: dict[str, Any] = {}
        rerun_cached_photo: dict[str, Any] | None = None
        if isinstance(pending_rerun, dict) and str(pending_rerun.get("prompt") or "").strip():
            incoming_prompt = str(pending_rerun["prompt"]).strip()
            cut_idx = max(0, int(pending_rerun.get("user_msg_idx", len(chat_messages))))
            prior_history = list(st.session_state.get("ai_chat_messages") or [])[:cut_idx]
            restored_ctx = None
            res_store_cur = st.session_state.get("ai_chat_results") or {}
            for prev_m in reversed(prior_history):
                p_rid = prev_m.get("result_id")
                if p_rid and p_rid in res_store_cur:
                    p_obj = res_store_cur[p_rid]
                    if isinstance(p_obj, dict) and isinstance(p_obj.get("analysis_context"), dict):
                        restored_ctx = p_obj["analysis_context"]
                        break
            st.session_state["ai_last_analysis_context"] = restored_ctx
            if str(pending_rerun.get("prev_action") or "").strip().lower() == "ground_truthing":
                rerun_is_gt = True
                _gt_cache_cur = st.session_state.get("_gt_photo_cache") or {}
                _prev_rid_r = str(pending_rerun.get("prev_result_id") or "")
                if _prev_rid_r and isinstance(_gt_cache_cur.get(_prev_rid_r), dict):
                    rerun_cached_photo = _gt_cache_cur[_prev_rid_r]
                elif isinstance(_gt_cache_cur.get("__latest__"), dict):
                    rerun_cached_photo = _gt_cache_cur["__latest__"]
                if isinstance(pending_rerun.get("prev_replay_spec"), dict):
                    rerun_gt_spec = dict(pending_rerun["prev_replay_spec"])
        elif gt_quick_clicked and preview_photo_bytes:
            incoming_prompt = t("ai_gt_default_prompt", lang=lang)
            prior_history = list(st.session_state.get("ai_chat_messages") or [])
        else:
            incoming_prompt = str(pending_starter or typed_prompt or "").strip()
            prior_history = list(st.session_state.get("ai_chat_messages") or [])

        if incoming_prompt:
            attached_photo_bytes: bytes | None = preview_photo_bytes
            attached_photo_name: str = ""
            attached_compass: str = str(photo_compass or "unknown")
            attached_photo_exif: dict[str, Any] | None = preview_exif
            if up_photo is not None:
                try:
                    if attached_photo_bytes is None:
                        _raw_sub_photo = up_photo.getvalue()
                        if _raw_sub_photo:
                            attached_photo_exif = extract_photo_exif(_raw_sub_photo)
                            try:
                                attached_photo_bytes = convert_heif_to_jpeg_bytes(
                                    _raw_sub_photo,
                                    filename=str(up_photo.name or "photo.jpg"),
                                )
                            except Exception:
                                attached_photo_bytes = _raw_sub_photo
                    attached_photo_name = str(up_photo.name or "photo.jpg")
                except Exception:
                    attached_photo_bytes = None
                if attached_photo_bytes and attached_photo_exif is None:
                    attached_photo_exif = extract_photo_exif(attached_photo_bytes)
                # Reset uploader cleanly on next rerun via key nonce (never mutating active widget key!)
                st.session_state["_ws6_photo_nonce"] = photo_nonce + 1
                st.session_state.pop("_last_photo_sig", None)
                st.session_state.pop("_ws6_photo_heading_deg", None)
            elif rerun_is_gt and isinstance(rerun_cached_photo, dict):
                attached_photo_bytes = rerun_cached_photo.get("jpeg_bytes")
                attached_photo_name = str(rerun_cached_photo.get("filename") or "photo.jpg")
                attached_photo_exif = (
                    dict(rerun_cached_photo["exif"])
                    if isinstance(rerun_cached_photo.get("exif"), dict)
                    else None
                )
                attached_compass = str(rerun_cached_photo.get("compass") or attached_compass or "unknown")

            # Zapiši uporabnikovo sporočilo v zgodovino (BREZ surovih bajtov fotografije v JSON!)
            user_msg_entry: dict[str, Any] = {"role": "user", "content": incoming_prompt}
            if attached_photo_bytes:
                _sub_has_gps = bool(isinstance(attached_photo_exif, dict) and attached_photo_exif.get("has_gps"))
                _sub_hd = (
                    float(attached_photo_exif["heading_deg"])
                    if isinstance(attached_photo_exif, dict)
                    and attached_photo_exif.get("heading_deg") is not None
                    else None
                )
                _sub_hd_lbl = ""
                if _sub_hd is not None and attached_compass in ("unknown", _deg_to_cardinal_code(_sub_hd)):
                    _sub_c_short = (
                        _deg_to_cardinal_sl(_sub_hd).split()[0]
                        if lang == "sl"
                        else _deg_to_cardinal_code(_sub_hd)
                    )
                    _sub_hd_lbl = f"🧭 {_sub_hd:.0f}° ({_sub_c_short})"
                if _sub_has_gps and attached_photo_exif is not None:
                    _gps_part = f"EXIF {float(attached_photo_exif['lat']):.5f}°, {float(attached_photo_exif['lon']):.5f}°"
                    user_msg_entry["photo_note"] = (
                        f"📷 {attached_photo_name} ({_gps_part} · {_sub_hd_lbl})"
                        if _sub_hd_lbl
                        else f"📷 {attached_photo_name} ({_gps_part})"
                    )
                elif _sub_hd_lbl:
                    user_msg_entry["photo_note"] = f"📷 {attached_photo_name} ({_sub_hd_lbl})"
                else:
                    user_msg_entry["photo_note"] = f"📷 {attached_photo_name} ({_compass_labels.get(attached_compass, attached_compass)})"
            st.session_state["ai_chat_messages"] = prior_history + [user_msg_entry]
            with st.chat_message("user"):
                if attached_photo_bytes:
                    st.image(attached_photo_bytes, width=220, caption=user_msg_entry.get("photo_note", ""))
                st.markdown(incoming_prompt)

            active_key_now, _ = get_active_gemini_api_key(st.session_state.get("tab6_gemini_key"))
            last_ctx = st.session_state.get("ai_last_analysis_context")

            with st.chat_message("assistant"):
                _ai_live_status = st.status(
                    "Obdelujem zahtevo..." if lang == "sl" else "Processing request...",
                    expanded=True,
                )
                ai_prog = _ai_live_status.progress(0.0)
                ai_status = _ai_live_status.empty()

                def _on_ai_prog(frac: float, msg_txt: str) -> None:
                    ai_prog.progress(min(max(float(frac), 0.0), 1.0))
                    ai_status.caption(msg_txt)

                try:
                    _low_in = incoming_prompt.lower()
                    _is_gnss_req = _is_gnss_planning_query(incoming_prompt, has_photo=False)
                    _is_ephem_or_map_req = any(
                        k in _low_in
                        for k in ("efemerid", "ephemeri", "sp3", "rinex", "naredi karto", "izdelaj karto", "create map", "generate map")
                    )
                    should_run_ground_truthing = (
                        bool(attached_photo_bytes)
                        and (gt_quick_clicked or rerun_is_gt or (not _is_gnss_req and not _is_ephem_or_map_req))
                    ) or (rerun_is_gt and bool(rerun_gt_spec.get("lat") is not None))
                    if should_run_ground_truthing:
                        action_now = "ground_truthing"
                        route_res = {}
                    else:
                        _st1_lbl = (
                            "1/3 Načrtovanje analize"
                            if lang == "sl"
                            else "1/3 Planning analysis"
                        )
                        _ai_live_status.update(label=_st1_lbl, state="running", expanded=True)
                        _on_ai_prog(0.05, f"{_st1_lbl} · {t('ai_chat_thinking_route')}")
                        route_res = route_user_message(
                            incoming_prompt,
                            chat_history=prior_history,
                            last_context=last_ctx,
                            last_map_layout=st.session_state.get("ai_last_map_layout"),
                            api_key=active_key_now,
                            model=effective_gemini_model,
                            lang=lang,
                            has_photo=bool(attached_photo_bytes),
                        )
                        action_now = str(route_res.get("action") or route_res.get("intent") or "chat_qa")

                    if action_now == "ground_truthing":
                        _gt_lbl = (
                            "🛰️ Validiram terensko fotografijo s satelitskimi podatki..."
                            if lang == "sl"
                            else "🛰️ Validating field photo with satellite telemetry..."
                        )
                        _ai_live_status.update(label=_gt_lbl, state="running", expanded=True)
                        _on_ai_prog(0.05, _gt_lbl)
                        _gt_fb_lat = float(
                            rerun_gt_spec.get("lat")
                            if (rerun_is_gt and rerun_gt_spec.get("lat") is not None)
                            else st.session_state.get("map_lat", st.session_state.get("gnss_sta_lat", 46.0569))
                        )
                        _gt_fb_lon = float(
                            rerun_gt_spec.get("lon")
                            if (rerun_is_gt and rerun_gt_spec.get("lon") is not None)
                            else st.session_state.get("map_lon", st.session_state.get("gnss_sta_lon", 14.5058))
                        )
                        _gt_fb_place = str(
                            rerun_gt_spec.get("place_name")
                            or st.session_state.get("active_location_label")
                            or st.session_state.get("gnss_location_name")
                            or ""
                        )
                        gt_out = run_photo_ground_truthing(
                            attached_photo_bytes,
                            exif=attached_photo_exif,
                            fallback_lat=_gt_fb_lat,
                            fallback_lon=_gt_fb_lon,
                            fallback_place=_gt_fb_place,
                            user_prompt=incoming_prompt,
                            compass_override=attached_compass,
                            api_key=active_key_now,
                            model=effective_gemini_model,
                            lang=lang,
                            progress_cb=lambda f, m: _on_ai_prog(0.08 + 0.88 * float(f), m),
                        )
                        res_store = dict(st.session_state.get("ai_chat_results") or {})
                        res_key = f"ai_gt_{len(st.session_state['ai_chat_messages'])}_{datetime.now().strftime('%H%M%S')}"
                        res_store[res_key] = gt_out
                        if len(res_store) > 6:
                            oldest_k = next(iter(res_store))
                            res_store.pop(oldest_k, None)
                        st.session_state["ai_chat_results"] = res_store
                        # Cache compact 900px JPEG + EXIF in memory only so Ponovi retry keeps the photo
                        if attached_photo_bytes:
                            try:
                                _compact_gt_jpg = (
                                    convert_heif_to_jpeg_bytes(
                                        attached_photo_bytes,
                                        filename=attached_photo_name or "photo.jpg",
                                        force_jpeg=True,
                                        max_dim=900,
                                        quality=78,
                                    )
                                    or attached_photo_bytes
                                )
                            except Exception:
                                _compact_gt_jpg = attached_photo_bytes
                            _gt_cache = dict(st.session_state.get("_gt_photo_cache") or {})
                            _gt_entry = {
                                "jpeg_bytes": _compact_gt_jpg,
                                "exif": dict(attached_photo_exif) if isinstance(attached_photo_exif, dict) else (dict(gt_out.get("exif") or {})),
                                "filename": attached_photo_name or "photo.jpg",
                                "compass": attached_compass,
                            }
                            _gt_cache[res_key] = _gt_entry
                            _gt_cache["__latest__"] = _gt_entry
                            _gt_keys = [k for k in _gt_cache.keys() if k != "__latest__"]
                            while len(_gt_keys) > 4:
                                _gt_cache.pop(_gt_keys.pop(0), None)
                            st.session_state["_gt_photo_cache"] = _gt_cache
                        st.session_state["ai_last_analysis_context"] = gt_out.get("analysis_context")
                        st.session_state["ai_last_map_layout"] = None
                        st.session_state["tab6_ai_result"] = gt_out
                        st.session_state["tab6_sent_to_carto"] = False
                        replay_spec_payload = build_replay_spec(
                            gt_out["plan"],
                            gt_out,
                            user_prompt=str(incoming_prompt),
                        )
                        fb_gt_str = str(gt_out.get("fallback_note_en" if lang == "en" else "fallback_note_sl") or "")
                        _gt_m = gt_out.get("satellite_metrics") or {}
                        st.session_state["ai_chat_messages"].append(
                            {
                                "role": "assistant",
                                "content": str(gt_out.get("report_text") or ""),
                                "action": "ground_truthing",
                                "plan": None,
                                "replay_spec": replay_spec_payload,
                                "result_meta": {
                                    "is_visual_analysis": True,
                                    "resolved_place": str(gt_out.get("resolved_place") or ""),
                                    "crs": str(gt_out.get("crs") or ""),
                                    "coord_source": str(gt_out.get("coord_source") or "exif"),
                                    "s2_date": _gt_m.get("s2_date"),
                                },
                                "result_id": res_key,
                                "used_model": gt_out.get("used_model"),
                                "api_tier": gt_out.get("api_tier") or "local",
                                "fallback_note": fb_gt_str,
                            }
                        )
                    elif action_now == "generate_map":
                        t_layer_req = str(route_res.get("target_layer") or "latest_ai")
                        target_src = _resolve_ai_target_carto_layer(t_layer_req, lang=lang)
                        fb_note_str = (
                            route_res.get("fallback_note_en" if lang == "en" else "fallback_note_sl")
                            or ""
                        )
                        if target_src is None:
                            st.session_state["ai_chat_messages"].append(
                                {
                                    "role": "assistant",
                                    "content": t("ai_map_no_layer_clarify"),
                                    "action": "ask_clarification",
                                    "plan": None,
                                    "result_id": None,
                                    "fallback_note": fb_note_str,
                                }
                            )
                        else:
                            _on_ai_prog(0.25, t("ai_map_thinking"))
                            prev_layout = st.session_state.get("ai_last_map_layout")
                            merged_cfg = apply_incremental_layout_overrides(
                                prev_layout,
                                route_res.get("layout_overrides"),
                                reset_layout=bool(route_res.get("reset_layout", False)),
                            )
                            if not merged_cfg.get("title"):
                                merged_cfg["title"] = str(target_src.get("default_title") or "")
                            if not merged_cfg.get("subtitle"):
                                merged_cfg["subtitle"] = str(target_src.get("default_subtitle") or "")
                            if not merged_cfg.get("author"):
                                merged_cfg["author"] = t("carto_author_default")
                            if not merged_cfg.get("legend_title"):
                                merged_cfg["legend_title"] = str(target_src.get("legend_title") or "")

                            eff_map_bbox = list(target_src.get("aoi_bbox_4326") or active_bbox or [])
                            eff_map_poly = (
                                target_src["aoi_polygon_4326"]
                                if "aoi_polygon_4326" in target_src
                                else active_polygon
                            )
                            target_src = _materialize_carto_source(
                                target_src,
                                eff_bbox=eff_map_bbox,
                                active_polygon=eff_map_poly,
                                lang=lang,
                            )
                            map_res = render_geodetic_map(
                                target_src,
                                layout_config=merged_cfg,
                                custom_symbol_bytes=st.session_state.get("tab4_custom_symbol_bytes"),
                                dpi=150,
                                aoi_polygon_geojson=eff_map_poly,
                                aoi_bbox_4326=eff_map_bbox or None,
                                aoi_legend_label=t("slippy_aoi_outline"),
                                lang=lang,
                            )
                            st.session_state["ai_last_map_layout"] = merged_cfg
                            _on_ai_prog(0.82, t("ai_chat_thinking_reply"))

                            m_crs = str(target_src.get("crs", target_crs))
                            epsg_tag = m_crs.replace(":", "")
                            m_stem = f"{target_src.get('file_stem', 'AI_Map')}_{epsg_tag}_{str(merged_cfg['paper_format']).lower()}"
                            map_ctx = {
                                "kind": "carto_map",
                                "crs": m_crs,
                                "layer_title": str(target_src.get("default_title") or ""),
                                "scale_denom": int(map_res.get("scale_denom", 10000)),
                                "grid_spacing_m": int(map_res.get("grid_spacing_m", 1000)),
                                "layout_config": merged_cfg,
                            }
                            reply_res = generate_conversational_reply(
                                incoming_prompt,
                                chat_history=prior_history,
                                analysis_context=map_ctx,
                                api_key=active_key_now,
                                model=effective_gemini_model,
                                lang=lang,
                                is_post_analysis=True,
                            )
                            res_store = dict(st.session_state.get("ai_chat_results") or {})
                            res_key = f"ai_map_{len(st.session_state['ai_chat_messages'])}_{datetime.now().strftime('%H%M%S')}"
                            res_store[res_key] = {
                                "kind": "carto_map",
                                "crs": m_crs,
                                "stem": m_stem,
                                "layer_source_id": str(target_src.get("id") or "tab6_ai"),
                                "layout_config": merged_cfg,
                                "map_result": map_res,
                                "tif_bytes": target_src.get("tif_bytes"),
                                "tif_filename": target_src.get("tif_filename") or f"{m_stem}.tif",
                            }
                            if len(res_store) > 6:
                                oldest_k = next(iter(res_store))
                                res_store.pop(oldest_k, None)
                            st.session_state["ai_chat_results"] = res_store

                            fb_map_str = (
                                reply_res.get("fallback_note_en" if lang == "en" else "fallback_note_sl")
                                or fb_note_str
                                or ""
                            )
                            st.session_state["ai_chat_messages"].append(
                                {
                                    "role": "assistant",
                                    "content": str(reply_res.get("text") or ""),
                                    "action": "generate_map",
                                    "plan": None,
                                    "replay_spec": {
                                        "version": 1,
                                        "action": "generate_map",
                                        "target_layer": t_layer_req,
                                        "layer_source_id": str(target_src.get("id") or "tab6_ai"),
                                        "crs": m_crs,
                                        "stem": m_stem,
                                        "layout_config": merged_cfg,
                                        "user_prompt": str(incoming_prompt),
                                    },
                                    "result_meta": {
                                        "is_visual_analysis": True,
                                        "crs": m_crs,
                                    },
                                    "result_id": res_key,
                                    "used_model": reply_res.get("used_model") or reply_res.get("gemini_model"),
                                    "api_tier": reply_res.get("api_tier") or "local",
                                    "fallback_note": fb_map_str,
                                }
                            )
                    elif action_now in ("run_analysis", "gnss_planning", "gnss_ephemeris_download") and isinstance(route_res.get("plan"), dict):
                        parsed_plan = dict(route_res["plan"])
                        is_ephem_exec = action_now == "gnss_ephemeris_download" or str(parsed_plan.get("task_type") or "") == "gnss_ephemeris_download"
                        is_gnss_exec = action_now == "gnss_planning" or str(parsed_plan.get("task_type") or "") in ("gnss_plan", "gnss_planning")
                        if is_ephem_exec:
                            parsed_plan["nasa_token"] = st.session_state.get("sidebar_nasa_earthdata_token") or ""
                        if is_gnss_exec:
                            _pend_g_ctx = st.session_state.pop("pending_ai_gnss_context", None)
                            if isinstance(_pend_g_ctx, dict) and _pend_g_ctx.get("lat") is not None and _pend_g_ctx.get("lon") is not None:
                                parsed_plan["lat"] = round(float(_pend_g_ctx["lat"]), 6)
                                parsed_plan["lon"] = round(float(_pend_g_ctx["lon"]), 6)
                                parsed_plan["coords_locked"] = True
                                if _pend_g_ctx.get("location_name"):
                                    parsed_plan["place_name"] = str(_pend_g_ctx["location_name"])
                                if _pend_g_ctx.get("plan_date"):
                                    parsed_plan["survey_date"] = str(_pend_g_ctx["plan_date"])
                                    parsed_plan["event_date"] = str(_pend_g_ctx["plan_date"])
                                if _pend_g_ctx.get("session_start_hour") is not None:
                                    parsed_plan["start_hour"] = int(_pend_g_ctx["session_start_hour"])
                                if _pend_g_ctx.get("session_end_hour") is not None:
                                    parsed_plan["end_hour"] = int(_pend_g_ctx["session_end_hour"])
                                if _pend_g_ctx.get("ant_height_m") is not None:
                                    parsed_plan["ant_height_m"] = float(_pend_g_ctx["ant_height_m"])
                                if _pend_g_ctx.get("cutoff_deg") is not None:
                                    parsed_plan["cutoff_deg"] = float(_pend_g_ctx["cutoff_deg"])
                                if _pend_g_ctx.get("constellations"):
                                    parsed_plan["constellations"] = list(_pend_g_ctx["constellations"])
                                if isinstance(_pend_g_ctx.get("gnss_result"), dict) and not attached_photo_bytes:
                                    parsed_plan["_precomputed_gnss_result"] = _pend_g_ctx["gnss_result"]
                        if is_gnss_exec and attached_photo_bytes:
                            if (
                                isinstance(attached_photo_exif, dict)
                                and attached_photo_exif.get("has_gps")
                                and not parsed_plan.get("coords_locked")
                                and extract_explicit_prompt_coords(incoming_prompt) is None
                            ):
                                parsed_plan["lat"] = float(attached_photo_exif["lat"])
                                parsed_plan["lon"] = float(attached_photo_exif["lon"])
                                parsed_plan["coords_locked"] = True
                            _gnss_compass_arg = attached_compass
                            if isinstance(attached_photo_exif, dict) and attached_photo_exif.get("heading_deg") is not None:
                                _ex_az_f = float(attached_photo_exif["heading_deg"])
                                _ex_card = _deg_to_cardinal_code(_ex_az_f)
                                if attached_compass in ("unknown", _ex_card):
                                    _gnss_compass_arg = f"{_ex_az_f:.1f}° ({_deg_to_cardinal_sl(_ex_az_f)})"
                            _on_ai_prog(
                                0.07,
                                "Analiziram ovire iz priložene terenske fotografije (Gemini Vision)..."
                                if lang == "sl"
                                else "Analyzing obstructions from attached field photo (Gemini Vision)...",
                            )
                            parsed_plan["photo_obstruction"] = analyze_field_photo_for_gnss(
                                attached_photo_bytes,
                                compass_dir=_gnss_compass_arg,
                                user_prompt=incoming_prompt,
                                api_key=active_key_now,
                                model=effective_gemini_model,
                                lang=lang,
                            )
                        if (not is_ephem_exec) and (not is_gnss_exec):
                            if (
                                not parsed_plan.get("resolution_explicit")
                                and parsed_plan.get("sensor") in (SENSOR_S2, SENSOR_LANDSAT, SENSOR_S1)
                                and parsed_plan.get("task_type") != "terrain_dem"
                            ):
                                _sess_res = st.session_state.get("resolution_m") or st.session_state.get("selected_resolution")
                                try:
                                    _sess_res_i = int(_sess_res) if _sess_res is not None else None
                                except (TypeError, ValueError):
                                    _sess_res_i = None
                                if _sess_res_i in (10, 20, 30, 60):
                                    if parsed_plan.get("sensor") == SENSOR_LANDSAT and _sess_res_i < 30:
                                        _sess_res_i = 30
                                    parsed_plan["resolution_m"] = _sess_res_i
                        _st2_lbl = (
                            "2/3 Prenos in obdelava satelitskih posnetkov (8–10 epoh)"
                            if (lang == "sl" and not is_gnss_exec and not is_ephem_exec)
                            else (
                                "2/3 Downloading & processing satellite scenes (8–10 epochs)"
                                if (not is_gnss_exec and not is_ephem_exec)
                                else (
                                    "2/3 Izračun GNSS analize"
                                    if lang == "sl"
                                    else "2/3 Computing GNSS analysis"
                                )
                            )
                        )
                        _ai_live_status.update(label=_st2_lbl, state="running", expanded=True)
                        ai_out = execute_ai_plan(
                            parsed_plan,
                            target_epsg=None,
                            geocode_fn=lambda name, _l=lang: geocode_place(name, lang=_l),
                            lang=lang,
                            progress_cb=lambda f, m: _on_ai_prog(0.10 + 0.76 * f, m),
                        )
                        new_ctx = ai_out.get("analysis_context") or build_analysis_context_dict(
                            parsed_plan, ai_out
                        )
                        _st3_lbl = (
                            "3/3 Priprava geodetske interpretacije"
                            if lang == "sl"
                            else "3/3 Preparing geodetic interpretation"
                        )
                        _ai_live_status.update(label=_st3_lbl, state="running", expanded=True)
                        _on_ai_prog(0.90, f"{_st3_lbl} · {t('ai_chat_thinking_reply')}")
                        reply_res = generate_conversational_reply(
                            incoming_prompt,
                            chat_history=prior_history,
                            analysis_context=new_ctx,
                            api_key=active_key_now,
                            model=effective_gemini_model,
                            lang=lang,
                            is_post_analysis=True,
                        )

                        # Shrani rezultat v spomin pogovora (največ 6 zadnjih analiz zaradi RAM-a)
                        res_store = dict(st.session_state.get("ai_chat_results") or {})
                        res_key = f"ai_res_{len(st.session_state['ai_chat_messages'])}_{datetime.now().strftime('%H%M%S')}"
                        res_store[res_key] = ai_out
                        if len(res_store) > 6:
                            oldest_k = next(iter(res_store))
                            res_store.pop(oldest_k, None)
                        st.session_state["ai_chat_results"] = res_store
                        st.session_state["ai_last_analysis_context"] = new_ctx
                        st.session_state["ai_last_map_layout"] = None
                        st.session_state["tab6_ai_result"] = ai_out
                        st.session_state["tab6_sent_to_carto"] = False

                        # Sinhroniziraj geokodiran AOI & lokalni auto-UTM CRS (preskoči pri prenosu GNSS efemerid)
                        if (not is_ephem_exec) and ai_out.get("lat") is not None and ai_out.get("lon") is not None:
                            _snapped_ai_r = _snap_radius_to_step(
                                parsed_plan.get("radius_m", 2500),
                                max_rad_m=LARGE_AOI_MIN_RADIUS_CAP_M,
                            )
                            st.session_state["map_lat"] = round(float(ai_out["lat"]), 6)
                            st.session_state["map_lon"] = round(float(ai_out["lon"]), 6)
                            st.session_state["map_radius_m"] = _snapped_ai_r
                            _request_aoi_map_recenter()
                            st.session_state["active_location_label"] = str(
                                ai_out.get("resolved_place") or parsed_plan.get("place_name") or ""
                            )
                            st.session_state["active_epsg"] = str(ai_out.get("crs") or "")
                            st.session_state["active_crs_label"] = format_crs_label(
                                str(ai_out.get("crs") or CRS_D96TM), short=True
                            )
                            pending_w = dict(st.session_state.get("_pending_widget_state") or {})
                            pending_w["ws1_map_radius_slider"] = _snapped_ai_r
                            pending_w["ws2_aoi_map_radius_slider"] = _snapped_ai_r
                            if (
                                not is_in_slovenia(float(ai_out["lat"]), float(ai_out["lon"]))
                                and str(st.session_state.get("sidebar_crs_mode", "auto")) != "auto"
                            ):
                                pending_w["sidebar_crs_mode"] = "auto"
                            st.session_state["_pending_widget_state"] = pending_w

                        fb_note_str = (
                            reply_res.get("fallback_note_en" if lang == "en" else "fallback_note_sl")
                            or route_res.get("fallback_note_en" if lang == "en" else "fallback_note_sl")
                            or ""
                        )
                        replay_plan_payload = {
                            "action": str(parsed_plan.get("task_type") or "spectral_index"),
                            "task_type": str(parsed_plan.get("task_type") or "spectral_index"),
                            "location_name": str(ai_out.get("resolved_place") or parsed_plan.get("place_name") or ""),
                            "place_name": str(ai_out.get("resolved_place") or parsed_plan.get("place_name") or ""),
                            "lat": round(float(ai_out["lat"]), 6),
                            "lon": round(float(ai_out["lon"]), 6),
                            "coords_locked": bool(parsed_plan.get("coords_locked", False)),
                            "radius_m": int(parsed_plan.get("radius_m", 2500)),
                            "bbox_4326": list(ai_out.get("bbox_4326") or []),
                            "target_epsg": str(ai_out.get("crs") or ""),
                            "start_date": str(parsed_plan.get("start_date") or ""),
                            "end_date": str(parsed_plan.get("end_date") or ""),
                            "event_date": str(parsed_plan.get("event_date") or ""),
                            "target_season": str(parsed_plan.get("target_season") or ""),
                            "interval": str(ai_out.get("adaptive_interval") or parsed_plan.get("interval") or ""),
                            "index": str(parsed_plan.get("index_name") or "NDVI"),
                            "index_name": str(parsed_plan.get("index_name") or "NDVI"),
                            "primary_index": str(parsed_plan.get("index_name") or "NDVI"),
                            "complementary_indices": list(ai_out.get("extra_indices") or []),
                            "sensor": str(parsed_plan.get("sensor") or ""),
                            "sensors": [str(parsed_plan.get("sensor") or "")],
                            "fusion_mode": str(parsed_plan.get("fusion_mode") or ""),
                            "resolution_m": int(parsed_plan.get("resolution_m", 10)),
                            "include_comparison": bool(parsed_plan.get("include_comparison", False)),
                            "vis_mode": str(ai_out.get("vis_mode") or parsed_plan.get("vis_mode") or ""),
                            "eom_step_seconds": int(parsed_plan.get("eom_step_seconds") or 300),
                            "engine": str(ai_out.get("engine") or "stac"),
                            "user_prompt": str(incoming_prompt),
                        }
                        replay_spec_payload = build_replay_spec(
                            parsed_plan,
                            ai_out,
                            user_prompt=str(incoming_prompt),
                        )
                        st.session_state["ai_chat_messages"].append(
                            {
                                "role": "assistant",
                                "content": str(reply_res.get("text") or ""),
                                "action": action_now if action_now in ("gnss_planning", "gnss_ephemeris_download") else "run_analysis",
                                "plan": parsed_plan,
                                "replay_spec": replay_spec_payload,
                                "replay_plan": replay_plan_payload,
                                "result_meta": {
                                    "is_visual_analysis": True,
                                    "engine": str(ai_out.get("engine") or "stac"),
                                    "resolved_place": str(ai_out.get("resolved_place") or parsed_plan.get("place_name") or ""),
                                    "crs": str(ai_out.get("crs") or ""),
                                    "used_sensors": list(ai_out.get("actual_sensors") or parsed_plan.get("sensors") or []),
                                    "used_date_start": str(ai_out.get("actual_start_date") or parsed_plan.get("start_date") or ""),
                                    "used_date_end": str(ai_out.get("actual_end_date") or parsed_plan.get("end_date") or ""),
                                    "used_scale_m": int(ai_out.get("actual_resolution_m") or parsed_plan.get("resolution_m", 10)),
                                    "actual_aoi_area_km2": ai_out.get("actual_aoi_area_km2"),
                                },
                                "result_id": res_key,
                                "used_model": reply_res.get("used_model") or reply_res.get("gemini_model"),
                                "api_tier": reply_res.get("api_tier") or "local",
                                "fallback_note": fb_note_str,
                            }
                        )
                    elif action_now == "ask_clarification" and str(route_res.get("clarification_question") or "").strip():
                        fb_note_str = (
                            route_res.get("fallback_note_en" if lang == "en" else "fallback_note_sl")
                            or ""
                        )
                        st.session_state["ai_chat_messages"].append(
                            {
                                "role": "assistant",
                                "content": str(route_res.get("clarification_question") or "").strip(),
                                "action": "ask_clarification",
                                "plan": None,
                                "result_id": None,
                                "fallback_note": fb_note_str,
                            }
                        )
                    else:
                        _on_ai_prog(0.45, t("ai_chat_thinking_reply"))
                        reply_res = generate_conversational_reply(
                            incoming_prompt,
                            chat_history=prior_history,
                            analysis_context=last_ctx,
                            api_key=active_key_now,
                            model=effective_gemini_model,
                            lang=lang,
                            is_post_analysis=False,
                        )
                        fb_note_str = (
                            reply_res.get("fallback_note_en" if lang == "en" else "fallback_note_sl")
                            or route_res.get("fallback_note_en" if lang == "en" else "fallback_note_sl")
                            or ""
                        )
                        st.session_state["ai_chat_messages"].append(
                            {
                                "role": "assistant",
                                "content": str(reply_res.get("text") or ""),
                                "action": "chat_qa",
                                "plan": None,
                                "result_id": None,
                                "used_model": reply_res.get("used_model") or reply_res.get("gemini_model"),
                                "api_tier": reply_res.get("api_tier") or "local",
                                "fallback_note": fb_note_str,
                            }
                        )

                    if st.session_state.get("ai_chat_messages"):
                        _last_asst = st.session_state["ai_chat_messages"][-1]
                        if isinstance(_last_asst, dict):
                            _um_now = str(_last_asst.get("used_model") or "").strip()
                            if _um_now.lower().startswith("gemini"):
                                st.session_state["active_gemini_model"] = _um_now

                    _ai_live_status.update(
                        label="Analiza zaključena" if lang == "sl" else "Analysis complete",
                        state="complete",
                        expanded=False,
                    )
                    ai_prog.empty()
                    ai_status.empty()
                    _snapshot_active_thread_to_store(_ws5_uname, sync_cloud=bool(_ws5_logged_in))
                    _maybe_auto_save_session()
                    _bump_ws5_scroll_nonce()
                    gc.collect()
                    st.rerun()
                except Exception as exc:
                    _ai_live_status.update(
                        label="Napaka pri obdelavi" if lang == "sl" else "Processing error",
                        state="error",
                        expanded=False,
                    )
                    ai_prog.empty()
                    ai_status.empty()
                    err_msg = t("ai_error", err=exc)
                    st.session_state["ai_chat_messages"].append(
                        {
                            "role": "assistant",
                            "content": f"⚠️ {err_msg}",
                            "action": "error",
                            "plan": None,
                            "result_id": None,
                            "fallback_note": "",
                        }
                    )
                    _snapshot_active_thread_to_store(_ws5_uname, sync_cloud=bool(_ws5_logged_in))
                    _bump_ws5_scroll_nonce()
                    st.error(err_msg)
                    st.rerun()

    # =======================================================================
    # WORKSPACE 4: GEODETSKA KARTOGRAFIJA (PDF / PNG 300 DPI)
    # =======================================================================
    elif active_ws == "ws_geo":
        st.session_state["_last_rendered_map_key"] = None
        _render_cartography_fragment(
            active_sensor=active_sensor,
            active_sensor_cfg=active_sensor_cfg,
            active_bbox=active_bbox,
            active_polygon=active_polygon,
            target_crs=target_crs,
            selected_resolution=int(selected_resolution),
            area_km2=float(area_km2),
            search_performed=search_performed,
            items=items,
            summary_df=summary_df,
            default_scene_idx=int(default_scene_idx),
            lang=lang,
            center_lat=float(center_lat),
            center_lon=float(center_lon),
            fallback_bbox=bbox_4326,
        )

    # =======================================================================
    # WORKSPACE 5: GNSS PLANIRANJE (SGP4 4-KONSTELACIJE, MULTI-CRS & SKYPLOT)
    # =======================================================================
    elif active_ws == "ws_gnss":
        st.subheader(t("gnss_header"))
        st.caption(t("gnss_intro"))

        # Inicializiraj GNSS stojišče (samo prvič iz aktivnega AOI, nato popolnoma neodvisno v Delovnem prostoru 4!)
        if "gnss_sta_lat" not in st.session_state or "gnss_sta_lon" not in st.session_state:
            st.session_state["gnss_sta_lat"] = round(float(center_lat), 6)
            st.session_state["gnss_sta_lon"] = round(float(center_lon), 6)
        if "gnss_sta_h_override" not in st.session_state:
            st.session_state["gnss_sta_h_override"] = None
        if "gnss_map_ver" not in st.session_state:
            st.session_state["gnss_map_ver"] = 0

        g_lat_cur = float(st.session_state["gnss_sta_lat"])
        g_lon_cur = float(st.session_state["gnss_sta_lon"])
        g_loc_cur = str(st.session_state.get("gnss_location_name") or "").strip()

        # 1. Instant Non-Blocking Ephemeris & Space Weather Status Strip (ZERO blocking HTTP calls on mount!)
        tle_refresh_clicked = False
        ep_col1, ep_col2 = st.columns([4.4, 1.1], vertical_alignment="center")
        with ep_col2:
            tle_refresh_clicked = st.button(
                "🔄 Osveži tirnice" if lang == "sl" else "🔄 Refresh orbits",
                width="stretch",
                key="ws5_gnss_refresh_tle_btn",
            )
        if tle_refresh_clicked:
            with st.spinner("Posodabljam CelesTrak TLE tirnice in NOAA Kp..." if lang == "sl" else "Refreshing CelesTrak TLE & NOAA Kp..."):
                st.session_state["ws5_tle_catalog_cache"] = fetch_gnss_tle_catalog(
                    GNSS_CONSTELLATIONS, force_refresh=True
                )
                st.session_state["ws5_kp_info_cache"] = fetch_noaa_kp_index()

        tle_cat_cached = st.session_state.get("ws5_tle_catalog_cache")
        kp_cached = st.session_state.get("ws5_kp_info_cache")
        if not isinstance(kp_cached, dict):
            _prev_g_res = st.session_state.get("tab7_gnss_result")
            if isinstance(_prev_g_res, dict) and isinstance(_prev_g_res.get("kp_info"), dict):
                kp_cached = _prev_g_res["kp_info"]

        if isinstance(tle_cat_cached, dict) and tle_cat_cached.get("satellite_counts"):
            sat_cnts = tle_cat_cached.get("satellite_counts") or {}
            ep_src_lbl = (
                tle_cat_cached.get("source_name_en", tle_cat_cached.get("source_name", ""))
                if lang == "en"
                else tle_cat_cached.get("source_name", "")
            )
            ep_utc_lbl = str(tle_cat_cached.get("ephemeris_epoch_utc") or "—")
            sat_summary_txt = ", ".join(
                f"{c} ({int(sat_cnts.get(c, 0))})" for c in GNSS_CONSTELLATIONS
            )
            ep_bg = "#ECFDF5" if tle_cat_cached.get("source_kind") != "nominal_walker" else "#FFFBEB"
            ep_bd = "#A7F3D0" if tle_cat_cached.get("source_kind") != "nominal_walker" else "#FDE68A"
            ep_fg = "#065F46" if tle_cat_cached.get("source_kind") != "nominal_walker" else "#92400E"
            ep_status_body = (
                f'<b>📡 {"Vir efemerid" if lang == "sl" else "Ephemeris Source"}:</b> {html.escape(str(ep_src_lbl))} · '
                f'<b>{"Epoha tirnic" if lang == "sl" else "Orbit Epoch"}:</b> {html.escape(ep_utc_lbl)} · '
                f'<b>{"Aktivni sateliti" if lang == "sl" else "Active Satellites"}:</b> {html.escape(sat_summary_txt)}'
            )
        else:
            ep_bg, ep_bd, ep_fg = "#F8FAFC", "#CBD5E1", "#334155"
            ep_status_body = (
                f'<b>📡 {"Vir efemerid" if lang == "sl" else "Ephemeris Source"}:</b> '
                f'CelesTrak SGP4 (GPS, GLONASS, Galileo, BeiDou) · '
                f'{"Tirnice in NOAA Kp se naložijo ob zagonu izračuna" if lang == "sl" else "Orbits & NOAA Kp load on calculation"}'
            )

        kp_pill_html = ""
        if isinstance(kp_cached, dict):
            kp_lvl = str(kp_cached.get("level", "quiet"))
            kp_lbl = kp_cached.get("label_en" if lang == "en" else "label_sl", "")
            kp_bg_pill = "#DCFCE7" if kp_lvl == "quiet" else ("#FEF3C7" if kp_lvl == "unsettled" else "#FEE2E2")
            kp_fg_pill = "#166534" if kp_lvl == "quiet" else ("#92400E" if kp_lvl == "unsettled" else "#991B1B")
            kp_pill_html = (
                f' · <span style="background:{kp_bg_pill};color:{kp_fg_pill};font-weight:700;'
                f'padding:2px 8px;border-radius:999px;white-space:nowrap;">'
                f'{kp_cached.get("emoji", "🟢")} NOAA Kp = {kp_cached.get("kp", 2.0)} · {html.escape(str(kp_lbl))}</span>'
            )

        with ep_col1:
            st.markdown(
                f'<div style="background:{ep_bg};border:1px solid {ep_bd};border-radius:10px;'
                f'padding:8px 12px;font-size:12.5px;color:{ep_fg};line-height:1.5;">'
                f'{ep_status_body}{kp_pill_html}'
                f'</div>',
                unsafe_allow_html=True,
            )

        def _render_gnss_station_map(map_height: int = 440, key_suffix: str = "map") -> None:
            gnss_map_key = f"ws5_gnss_station_picker_{key_suffix}"
            m_gnss_base = _build_gnss_station_base_map(lang=lang)
            gnss_fg = _build_gnss_station_overlay_fg(g_lat_cur, g_lon_cur)
            eff_center, eff_zoom = _resolve_st_folium_camera(
                gnss_map_key,
                target_lat=g_lat_cur,
                target_lon=g_lon_cur,
                target_zoom=14,
                camera_epoch=int(st.session_state.get("gnss_camera_epoch", 1)),
            )
            gnss_map_evt = st_folium(
                m_gnss_base,
                feature_group_to_add=gnss_fg,
                center=eff_center,
                zoom=eff_zoom,
                height=map_height,
                width=None,
                returned_objects=["last_clicked"],
                key=gnss_map_key,
            )
            if isinstance(gnss_map_evt, dict):
                lc = gnss_map_evt.get("last_clicked")
                if isinstance(lc, dict) and "lat" in lc and "lng" in lc:
                    n_lat = round(float(lc["lat"]), 6)
                    n_lon = round(float(lc["lng"]), 6)
                    click_sig = (n_lat, n_lon)
                    click_sig_key = f"_last_handled_click_sig_{gnss_map_key}"
                    if click_sig != st.session_state.get(click_sig_key):
                        st.session_state[click_sig_key] = click_sig
                        st.session_state["gnss_last_processed_click"] = click_sig
                        if abs(n_lat - g_lat_cur) > 1e-6 or abs(n_lon - g_lon_cur) > 1e-6:
                            st.session_state["gnss_sta_lat"] = n_lat
                            st.session_state["gnss_sta_lon"] = n_lon
                            st.session_state["gnss_location_name"] = ""
                            st.session_state["gnss_sta_h_override"] = None
                            st.session_state["tab7_gnss_result"] = None
                            st.rerun()

        # 2. Direct Map Picker & Multi-CRS Coordinate Input Panel
        with st.container(border=True):
            crs_input_modes = ["map", "search", "d96tm", "d48gk", "wgs84", "utm"]
            crs_mode_labels = {
                "map": "🗺️ Klik na zemljevid" if lang == "sl" else "🗺️ Map Click",
                "search": "🔍 Iskanje kraja" if lang == "sl" else "🔍 Place Search",
                "d96tm": "🇸🇮 D96/TM (EPSG:3794)",
                "d48gk": "🇸🇮 D48/GK (EPSG:3912)",
                "wgs84": "🌐 WGS84 (φ, λ)",
                "utm": "📐 UTM",
            }
            gnss_in_mode = _touch_selector(
                "Način izbire GNSS stojišča" if lang == "sl" else "GNSS Station Input Mode",
                options=crs_input_modes,
                default="map",
                format_func=lambda k: crs_mode_labels[k],
                key="ws5_gnss_input_mode",
                use_pills=True,
            )

            if gnss_in_mode == "map":
                st.caption(
                    "Kliknite poljubno točko na satelitskem zemljevidu za neposredno izbiro GNSS stojišča."
                    if lang == "sl"
                    else "Click any point on the satellite map to set the GNSS station directly."
                )
                _render_gnss_station_map(map_height=450, key_suffix="map")

            elif gnss_in_mode == "search":
                if st_searchbox is not None:
                    st.caption(
                        "Kraj ali vrh (npr. Kranjska Gora, Ravne na Koroškem, Triglav, Ljubljana)"
                        if lang == "sl"
                        else "Place or peak (e.g. Kranjska Gora, Ravne na Koroškem, Triglav, Ljubljana)"
                    )
                    _gnss_loc_cur = str(
                        st.session_state.get("gnss_location_name")
                        or f"{g_lat_cur:.4f}°, {g_lon_cur:.4f}°"
                    ).strip()
                    _gnss_sb_placeholder = (
                        f"Išči nov kraj ali koordinate (trenutno: {_gnss_loc_cur})..."
                        if lang == "sl"
                        else f"Search new place or coordinates (current: {_gnss_loc_cur})..."
                    )
                    _gnss_sb_key = "ws5_gnss_place_searchbox"
                    _gnss_sb_last_key = f"_last_sb_{_gnss_sb_key}"
                    sel_gnss_place = st_searchbox(
                        _search_places_autocomplete,
                        placeholder=_gnss_sb_placeholder,
                        default=None,
                        clear_on_submit=True,
                        rerun_on_update=True,
                        edit_after_submit="disabled",
                        debounce=250,
                        key=_gnss_sb_key,
                    )
                    if isinstance(sel_gnss_place, str) and sel_gnss_place.strip():
                        sel_gnss_place = _resolve_raw_place_text(sel_gnss_place.strip(), lang=lang)
                    if (
                        isinstance(sel_gnss_place, dict)
                        and "lat" in sel_gnss_place
                        and "lon" in sel_gnss_place
                    ):
                        new_lat = round(float(sel_gnss_place["lat"]), 6)
                        new_lon = round(float(sel_gnss_place["lon"]), 6)
                        place_short = (
                            str(sel_gnss_place.get("name", "")).split(",")[0].strip()
                            or f"{new_lat:.4f}, {new_lon:.4f}"
                        )
                        _gnss_sb_sig = (new_lat, new_lon, place_short)
                        if isinstance(st.session_state.get(_gnss_sb_key), dict):
                            st.session_state[_gnss_sb_key]["result"] = None
                        if _gnss_sb_sig != st.session_state.get(_gnss_sb_last_key):
                            st.session_state[_gnss_sb_last_key] = _gnss_sb_sig
                            st.session_state["gnss_sta_lat"] = new_lat
                            st.session_state["gnss_sta_lon"] = new_lon
                            st.session_state["gnss_location_name"] = place_short
                            st.session_state["gnss_sta_h_override"] = None
                            st.session_state["tab7_gnss_result"] = None
                            _request_gnss_map_recenter()
                            st.session_state["_pending_toast_msg"] = (
                                f"📍 Stojišče premaknjeno: {place_short} ({new_lat:.4f}°, {new_lon:.4f}°)"
                                if lang == "sl"
                                else f"📍 Station moved: {place_short} ({new_lat:.4f}°, {new_lon:.4f}°)"
                            )
                            st.rerun()
                    elif sel_gnss_place is None:
                        st.session_state[_gnss_sb_last_key] = None
                else:
                    with st.form("ws5_gnss_search_form", border=False):
                        sc1, sc2 = st.columns([4.0, 1.0], vertical_alignment="bottom")
                        with sc1:
                            gnss_q = st.text_input(
                                "Kraj ali vrh (npr. Kranjska Gora, Ravne na Koroškem, Triglav, Ljubljana)"
                                if lang == "sl"
                                else "Place or peak (e.g. Kranjska Gora, Ravne na Koroškem, Triglav, Ljubljana)",
                                placeholder="Vpišite kraj in pritisnite Enter..." if lang == "sl" else "Enter place name and press Enter...",
                                key="ws5_gnss_place_query",
                            )
                        with sc2:
                            btn_gnss_geo = st.form_submit_button(
                                "🔍 Poišči kraj" if lang == "sl" else "🔍 Find place",
                                type="secondary",
                                use_container_width=True,
                            )
                    if btn_gnss_geo and str(gnss_q or "").strip():
                        geo_hit = geocode_place(str(gnss_q).strip(), lang=lang)
                        if geo_hit:
                            new_lat = round(float(geo_hit[0]), 6)
                            new_lon = round(float(geo_hit[1]), 6)
                            place_short = str(geo_hit[2]).split(",")[0].strip() or str(gnss_q).strip()
                            st.session_state["gnss_sta_lat"] = new_lat
                            st.session_state["gnss_sta_lon"] = new_lon
                            st.session_state["gnss_location_name"] = place_short
                            st.session_state["gnss_sta_h_override"] = None
                            st.session_state["tab7_gnss_result"] = None
                            _request_gnss_map_recenter()
                            st.session_state["_pending_toast_msg"] = (
                                f"📍 Stojišče premaknjeno: {place_short} ({new_lat:.4f}°, {new_lon:.4f}°)"
                                if lang == "sl"
                                else f"📍 Station moved: {place_short} ({new_lat:.4f}°, {new_lon:.4f}°)"
                            )
                            st.rerun()
                        else:
                            st.warning("Kraja ni bilo mogoče najti." if lang == "sl" else "Place not found.")
                _render_gnss_station_map(map_height=410, key_suffix="search")

            elif gnss_in_mode == "d96tm":
                cur_all = convert_from_wgs84_all(g_lat_cur, g_lon_cur)
                def_e = float(cur_all["d96_e"] if cur_all["d96_e"] is not None else 461500.0)
                def_n = float(cur_all["d96_n"] if cur_all["d96_n"] is not None else 100950.0)
                dc1, dc2, dc3, dc4 = st.columns([1.2, 1.2, 0.9, 0.9], vertical_alignment="bottom")
                with dc1:
                    in_e96 = st.number_input("E [m] (D96/TM)", value=def_e, step=10.0, format="%.2f", key="ws5_d96_e")
                with dc2:
                    in_n96 = st.number_input("N [m] (D96/TM)", value=def_n, step=10.0, format="%.2f", key="ws5_d96_n")
                with dc3:
                    in_h96 = st.number_input(
                        "H [m] (0 = DEM)",
                        min_value=0.0,
                        max_value=6000.0,
                        value=float(st.session_state.get("gnss_sta_h_override") or 0.0),
                        step=1.0,
                        format="%.1f",
                        key="ws5_d96_h",
                    )
                with dc4:
                    if st.button("✔ Nastavi" if lang == "sl" else "✔ Apply", width="stretch", key="ws5_d96_apply"):
                        n_lat, n_lon = convert_to_wgs84("d96tm", float(in_e96), float(in_n96))
                        st.session_state["gnss_sta_lat"] = round(n_lat, 6)
                        st.session_state["gnss_sta_lon"] = round(n_lon, 6)
                        st.session_state["gnss_sta_h_override"] = float(in_h96) if float(in_h96) > 0 else None
                        _request_gnss_map_recenter()
                        st.rerun()

            elif gnss_in_mode == "d48gk":
                cur_all = convert_from_wgs84_all(g_lat_cur, g_lon_cur)
                def_y = float(cur_all["d48_y"] if cur_all["d48_y"] is not None else 461880.0)
                def_x = float(cur_all["d48_x"] if cur_all["d48_x"] is not None else 101420.0)
                gc1, gc2, gc3, gc4 = st.columns([1.2, 1.2, 0.9, 0.9], vertical_alignment="bottom")
                with gc1:
                    in_y48 = st.number_input("Y [m] (D48/GK Easting)", value=def_y, step=10.0, format="%.2f", key="ws5_d48_y")
                with gc2:
                    in_x48 = st.number_input("X [m] (D48/GK Northing)", value=def_x, step=10.0, format="%.2f", key="ws5_d48_x")
                with gc3:
                    in_h48 = st.number_input(
                        "H [m] (0 = DEM)",
                        min_value=0.0,
                        max_value=6000.0,
                        value=float(st.session_state.get("gnss_sta_h_override") or 0.0),
                        step=1.0,
                        format="%.1f",
                        key="ws5_d48_h",
                    )
                with gc4:
                    if st.button("✔ Nastavi" if lang == "sl" else "✔ Apply", width="stretch", key="ws5_d48_apply"):
                        n_lat, n_lon = convert_to_wgs84("d48gk", float(in_y48), float(in_x48))
                        st.session_state["gnss_sta_lat"] = round(n_lat, 6)
                        st.session_state["gnss_sta_lon"] = round(n_lon, 6)
                        st.session_state["gnss_sta_h_override"] = float(in_h48) if float(in_h48) > 0 else None
                        _request_gnss_map_recenter()
                        st.rerun()

            elif gnss_in_mode == "wgs84":
                wc1, wc2, wc3 = st.columns([2.4, 0.9, 0.9], vertical_alignment="bottom")
                with wc1:
                    in_wgs_txt = st.text_input(
                        'WGS84 (decimalno ali DMS, npr. 46.54837, 14.97503 ali 46°32\'54.1"N, 14°58\'30.1"E)'
                        if lang == "sl"
                        else 'WGS84 (decimal or DMS, e.g. 46.54837, 14.97503 or 46°32\'54.1"N, 14°58\'30.1"E)',
                        value=f"{g_lat_cur:.6f}, {g_lon_cur:.6f}",
                        key="ws5_wgs_pair_txt",
                    )
                with wc2:
                    in_hw = st.number_input(
                        "H [m] (0 = DEM)",
                        min_value=0.0,
                        max_value=6000.0,
                        value=float(st.session_state.get("gnss_sta_h_override") or 0.0),
                        step=1.0,
                        format="%.1f",
                        key="ws5_wgs_h",
                    )
                with wc3:
                    if st.button("✔ Nastavi" if lang == "sl" else "✔ Apply", width="stretch", key="ws5_wgs_apply"):
                        try:
                            n_lat, n_lon = parse_wgs84_pair(in_wgs_txt)
                            st.session_state["gnss_sta_lat"] = round(n_lat, 6)
                            st.session_state["gnss_sta_lon"] = round(n_lon, 6)
                            st.session_state["gnss_sta_h_override"] = float(in_hw) if float(in_hw) > 0 else None
                            _request_gnss_map_recenter()
                            st.rerun()
                        except Exception as p_exc:
                            st.error(f"Neveljavna WGS84 koordinata: {p_exc}" if lang == "sl" else f"Invalid WGS84 coordinate: {p_exc}")

            elif gnss_in_mode == "utm":
                cur_all = convert_from_wgs84_all(g_lat_cur, g_lon_cur)
                uc1, uc2, uc3, uc4, uc5 = st.columns([0.7, 0.7, 1.1, 1.1, 0.8], vertical_alignment="bottom")
                with uc1:
                    in_uz = st.number_input("Cona" if lang == "sl" else "Zone", min_value=1, max_value=60, value=int(cur_all["utm_zone"]), step=1, key="ws5_utm_z")
                with uc2:
                    in_uh = _touch_selector("Polobla" if lang == "sl" else "Hemi", options=["N", "S"], default=str(cur_all["utm_hemi"]), key="ws5_utm_h")
                with uc3:
                    in_ue = st.number_input("E [m]", value=float(cur_all["utm_e"]), step=10.0, format="%.2f", key="ws5_utm_e")
                with uc4:
                    in_un = st.number_input("N [m]", value=float(cur_all["utm_n"]), step=10.0, format="%.2f", key="ws5_utm_n")
                with uc5:
                    if st.button("✔ Nastavi" if lang == "sl" else "✔ Apply", width="stretch", key="ws5_utm_apply"):
                        n_lat, n_lon = convert_to_wgs84("utm", float(in_ue), float(in_un), utm_zone=int(in_uz), utm_hemi=str(in_uh))
                        st.session_state["gnss_sta_lat"] = round(n_lat, 6)
                        st.session_state["gnss_sta_lon"] = round(n_lon, 6)
                        _request_gnss_map_recenter()
                        st.rerun()

            if gnss_in_mode not in ("map", "search"):
                st.session_state["_last_rendered_map_key"] = None

            # Compact Live Coordinate Readout Strip (WGS84 dec+DMS, D96/TM & D48/GK or Auto-UTM, H [m])
            ro = convert_from_wgs84_all(
                float(st.session_state["gnss_sta_lat"]),
                float(st.session_state["gnss_sta_lon"]),
            )
            metric_ro = (
                f"<b>D96/TM (3794):</b> E={ro['d96_e']:,.2f} m, N={ro['d96_n']:,.2f} m · "
                f"<b>D48/GK (3912):</b> Y={ro['d48_y']:,.2f} m, X={ro['d48_x']:,.2f} m"
                if ro["in_slovenia"] and ro["d96_e"] is not None and ro["d48_y"] is not None
                else f"<b>UTM {ro['utm_zone']}{ro['utm_hemi']} ({ro['utm_epsg']}):</b> E={ro['utm_e']:,.2f} m, N={ro['utm_n']:,.2f} m"
            )

            def _build_gnss_coord_strip_html(res_obj: dict[str, Any] | None) -> str:
                if st.session_state.get("gnss_sta_h_override") is not None:
                    h_txt = f"{float(st.session_state['gnss_sta_h_override']):.1f} m"
                elif (
                    isinstance(res_obj, dict)
                    and isinstance(res_obj.get("summary"), dict)
                    and res_obj["summary"].get("station_elev_m") is not None
                    and abs(float(res_obj.get("lat", 0.0)) - ro["lat"]) < 1e-3
                    and abs(float(res_obj.get("lon", 0.0)) - ro["lon"]) < 1e-3
                ):
                    h_txt = f"{float(res_obj['summary']['station_elev_m']):.1f} m (Copernicus DEM)"
                else:
                    h_txt = "auto (Copernicus DEM)"
                loc_prefix = f"<b>{html.escape(g_loc_cur)}</b> · " if g_loc_cur else ""
                return (
                    f'<div style="background:#F8FAFC;border:1px solid #CBD5E1;border-radius:8px;'
                    f'padding:8px 12px;margin:8px 0 10px 0;font-size:12.5px;color:#0F172A;line-height:1.45;">'
                    f'📍 {loc_prefix}<b>WGS84:</b> {ro["lat"]:.6f}°, {ro["lon"]:.6f}° ({ro["lat_dms"]}, {ro["lon_dms"]}) · '
                    f'{metric_ro} · <b>H:</b> {html.escape(h_txt)}'
                    f'</div>'
                )

            gnss_coord_ro_slot = st.empty()
            gnss_coord_ro_slot.markdown(
                _build_gnss_coord_strip_html(st.session_state.get("tab7_gnss_result")),
                unsafe_allow_html=True,
            )

            # 3. Survey Session Parameters Bar (Date, Start/End Time, TZ, Cutoff Mask, Antenna Height, 4 Constellations)
            sp1, sp2, sp3, sp4 = st.columns([1.15, 1.35, 0.9, 0.85])
            with sp1:
                _gnss_max_d = date.today() + timedelta(days=365)
                _gnss_def_d = _clamp_session_date("tab7_plan_date", date.today(), HISTORICAL_MIN_DATE, _gnss_max_d)
                _gnss_date_kw: dict[str, Any] = {
                    "min_value": HISTORICAL_MIN_DATE,
                    "max_value": _gnss_max_d,
                    "key": "tab7_plan_date",
                }
                if "tab7_plan_date" not in st.session_state:
                    _gnss_date_kw["value"] = _gnss_def_d
                gnss_date = st.date_input(t("gnss_date_label"), **_gnss_date_kw)
            with sp2:
                gnss_sess_hours = st.slider(
                    "Časovno okno izmere (ura)" if lang == "sl" else "Survey Session Window (hour)",
                    min_value=0,
                    max_value=24,
                    value=(6, 18),
                    step=1,
                    format="%02d:00",
                    key="ws5_gnss_session_hours",
                )
            with sp3:
                gnss_tz = _touch_selector(
                    t("gnss_tz_label"),
                    options=["Europe/Ljubljana", "UTC"],
                    default="Europe/Ljubljana",
                    format_func=lambda z: "CET/CEST" if z == "Europe/Ljubljana" else "UTC",
                    key="tab7_tz_select",
                )
            with sp4:
                gnss_ant_h = st.number_input(
                    t("gnss_ant_label"),
                    min_value=0.0,
                    max_value=20.0,
                    value=2.0,
                    step=0.2,
                    format="%.1f",
                    key="tab7_ant_height",
                )

            gp1, gp2 = st.columns([1.6, 1.0], vertical_alignment="center")
            with gp1:
                gnss_consts_sel = st.pills(
                    t("gnss_const_label"),
                    options=list(GNSS_CONSTELLATIONS),
                    default=list(GNSS_CONSTELLATIONS),
                    selection_mode="multi",
                    key="ws5_gnss_const_pills",
                )
                gnss_consts = list(gnss_consts_sel) if gnss_consts_sel else list(GNSS_CONSTELLATIONS)
            with gp2:
                gnss_cutoff = st.slider(
                    t("gnss_cutoff_label"),
                    min_value=5,
                    max_value=30,
                    value=15,
                    step=1,
                    key="tab7_cutoff_deg",
                )

            with st.expander(t("gnss_obs_expander"), expanded=False):
                oe1, oe2 = st.columns(2)
                with oe1:
                    gnss_use_dem = st.checkbox(t("gnss_use_dem_label"), value=True, key="tab7_use_dem")
                    gnss_canopy_h = st.slider(
                        t("gnss_canopy_label"),
                        min_value=5,
                        max_value=35,
                        value=20,
                        step=1,
                        key="tab7_canopy_h",
                    )
                with oe2:
                    gnss_use_s2 = st.checkbox(t("gnss_use_s2_label"), value=True, key="tab7_use_s2")
                    gnss_bldg_h = st.slider(
                        t("gnss_building_label"),
                        min_value=4,
                        max_value=40,
                        value=14,
                        step=1,
                        key="tab7_bldg_h",
                    )

            from lidar_gurs import get_gurs_lidar_tile_info

            _g_lat_tile = float(st.session_state.get("gnss_sta_lat", 46.051))
            _g_lon_tile = float(st.session_state.get("gnss_sta_lon", 14.506))
            _tile_inf = get_gurs_lidar_tile_info(_g_lat_tile, _g_lon_tile, radius_m=350.0)

            _lidar_auto_toggle = st.toggle(
                t("gnss_lidar_auto_toggle", lang=lang),
                value=bool(_tile_inf["in_slovenia"]),
                disabled=not bool(_tile_inf["in_slovenia"]),
                key="ws5_gurs_lidar_auto_toggle",
            )

            with st.expander(t("gnss_lidar_expander", lang=lang), expanded=False):
                if _tile_inf["in_slovenia"]:
                    _blok_str = f" · {'Blok' if lang == 'sl' else 'Block'}: `{_tile_inf['blok']}`" if _tile_inf.get("blok") else ""
                    _adj_str = (
                        f" · {'Sosednji listi' if lang == 'sl' else 'Adjacent'}: `{', '.join(_tile_inf['adjacent_tiles'])}`"
                        if _tile_inf["adjacent_tiles"]
                        else ""
                    )
                    st.markdown(
                        f"**{'List GURS (D96/TM 1×1 km)' if lang == 'sl' else 'GURS Tile (D96/TM 1×1 km)'}:** "
                        f"`{_tile_inf['tile_code']}`{_blok_str}{_adj_str}  \n"
                        f"[ARSO LiDAR portal]({_tile_inf['arso_url']}) · [eProstor]({_tile_inf['eprostor_url']})"
                    )
                else:
                    st.caption(
                        "Izbrana točka je izven Slovenije — uporabljen je globalni model (OSM + Meta/WRI 1 m + WorldCover + DEM); "
                        "vseeno lahko naložite lasten LiDAR (.las/.laz) ali GeoTIFF nDSM (.tif)."
                        if lang == "sl"
                        else "Selected point is outside Slovenia — using global model (OSM + Meta/WRI 1 m + WorldCover + DEM); "
                        "you can still upload a custom LiDAR (.las/.laz) or GeoTIFF nDSM (.tif)."
                    )

                _lidar_files = st.file_uploader(
                    t("gnss_lidar_upload_label", lang=lang),
                    type=["las", "laz", "tif", "tiff"],
                    accept_multiple_files=True,
                    key="ws5_gurs_lidar_upload",
                )
                _lidar_dyn_toggle = st.toggle(
                    t("gnss_lidar_dyn_toggle", lang=lang),
                    value=True,
                    key="ws5_gurs_lidar_dyn_toggle",
                )
                if _lidar_files:
                    st.caption(
                        f"✅ {'Ročni LiDAR (prepiše samodejni prenos)' if lang == 'sl' else 'Manual LiDAR override ready'}: "
                        + ", ".join(f"`{f.name}`" for f in _lidar_files)
                    )

            def _mark_gnss_run_requested() -> None:
                st.session_state["_gnss_run_requested"] = True

            btn_run_gnss = st.button(
                t("gnss_btn_run"),
                type="primary",
                width="stretch",
                key="tab7_btn_run",
                on_click=_mark_gnss_run_requested,
            )

        if btn_run_gnss or st.session_state.pop("_gnss_run_requested", False):
            _gnss_st_title = (
                "Izračun vidnosti GNSS satelitov in modela ovir..."
                if lang == "sl"
                else "Computing GNSS satellite visibility and obstruction model..."
            )
            with st.status(_gnss_st_title, expanded=True) as _gnss_status:
                _shown_steps: set[int] = set()

                def _emit_step(step_no: int) -> None:
                    if step_no in _shown_steps:
                        return
                    _shown_steps.add(step_no)
                    if step_no == 1:
                        _gnss_status.write(
                            "1/3 Prenos satelitskih tirnic (GPS, GLONASS, Galileo, BeiDou)..."
                            if lang == "sl"
                            else "1/3 Fetching satellite orbits (GPS, GLONASS, Galileo, BeiDou)..."
                        )
                    elif step_no == 2:
                        if _lidar_auto_toggle and _tile_inf["in_slovenia"] and not _lidar_files:
                            _b_lbl = f" (blok {_tile_inf['blok']})" if _tile_inf.get("blok") else ""
                            _gnss_status.write(
                                f"2/3 Prenašam GURS/ARSO LiDAR list {_tile_inf['tile_code']}{_b_lbl} in posodabljam z OSM/Sentinel-2..."
                                if lang == "sl"
                                else f"2/3 Fetching GURS/ARSO LiDAR tile {_tile_inf['tile_code']}{_b_lbl} and updating with OSM/Sentinel-2..."
                            )
                        else:
                            _gnss_status.write(
                                "2/3 Pridobivanje reliefa (Copernicus DEM), 3D stavb/dreves (OSM) in krošenj (LiDAR / Meta / WorldCover)..."
                                if lang == "sl"
                                else "2/3 Loading terrain (Copernicus DEM), 3D buildings/trees (OSM) & canopy (LiDAR / Meta / WorldCover)..."
                            )
                    elif step_no == 3:
                        _gnss_status.write(
                            "3/3 Izračun 360° horizonta, Skyplota, DOP oken in ocene večpotnosti..."
                            if lang == "sl"
                            else "3/3 Computing 360° horizon, Skyplot, DOP windows & multipath estimate..."
                        )

                def _on_gnss_prog(frac: float, msg: str) -> None:
                    f_val = float(frac)
                    if f_val < 0.25:
                        _emit_step(1)
                    elif f_val < 0.65:
                        _emit_step(2)
                    else:
                        _emit_step(3)

                try:
                    _emit_step(1)
                    g_lat_run = float(st.session_state["gnss_sta_lat"])
                    g_lon_run = float(st.session_state["gnss_sta_lon"])
                    g_crs_run, _ = get_best_metric_crs(g_lat_run, g_lon_run, mode=str(crs_mode))

                    # Process uploaded GURS LiDAR (.las/.laz/.tif) onto 2 m local grid if provided
                    _lidar_data_run: dict[str, Any] | None = None
                    if _lidar_files:
                        _sig_l = (
                            tuple((str(f.name), int(getattr(f, "size", 0))) for f in _lidar_files),
                            round(g_lat_run, 5),
                            round(g_lon_run, 5),
                            str(g_crs_run),
                        )
                        _cached_l = st.session_state.get("_ws5_lidar_cache")
                        if isinstance(_cached_l, dict) and _cached_l.get("sig") == _sig_l:
                            _lidar_data_run = _cached_l.get("data")
                        else:
                            from lidar_gurs import process_lidar_files

                            _sta_e_l, _sta_n_l = transform_coords(g_lon_run, g_lat_run, EPSG_WGS84, g_crs_run)
                            _lidar_res = process_lidar_files(
                                _lidar_files,
                                _sta_e_l,
                                _sta_n_l,
                                target_epsg=g_crs_run,
                                radius_m=350.0,
                                res_m=2.0,
                            )
                            if _lidar_res.get("ok"):
                                _lidar_data_run = _lidar_res
                                st.session_state["_ws5_lidar_cache"] = {"sig": _sig_l, "data": _lidar_res}
                            else:
                                st.warning(str(_lidar_res.get("error") or "LiDAR obdelava ni uspela."))

                    gnss_out = run_gnss_mission_plan(
                        lat_deg=g_lat_run,
                        lon_deg=g_lon_run,
                        plan_date=gnss_date,
                        constellations=gnss_consts or list(GNSS_CONSTELLATIONS),
                        cutoff_deg=float(gnss_cutoff),
                        ant_height_m=float(gnss_ant_h),
                        station_height_override_m=st.session_state.get("gnss_sta_h_override"),
                        canopy_h_m=float(gnss_canopy_h),
                        building_h_m=float(gnss_bldg_h),
                        use_dem=bool(gnss_use_dem),
                        use_s2_obstacles=bool(gnss_use_s2),
                        force_refresh_tle=bool(tle_refresh_clicked),
                        tz_name=str(gnss_tz),
                        step_minutes=15,
                        session_start_hour=int(gnss_sess_hours[0]),
                        session_end_hour=int(gnss_sess_hours[1]),
                        target_epsg=g_crs_run,
                        lidar_data=_lidar_data_run,
                        lidar_dynamic_update=bool(_lidar_dyn_toggle),
                        auto_fetch_lidar=bool(_lidar_auto_toggle and not _lidar_files),
                        progress_cb=_on_gnss_prog,
                    )
                    _emit_step(3)
                    # Cache TLE catalog & live NOAA Kp for instant status strip on subsequent renders
                    if isinstance(gnss_out.get("tle_catalog"), dict):
                        st.session_state["ws5_tle_catalog_cache"] = gnss_out["tle_catalog"]
                    elif isinstance(gnss_out.get("ephemeris_meta"), dict):
                        st.session_state["ws5_tle_catalog_cache"] = gnss_out["ephemeris_meta"]
                    kp_live = gnss_out.get("kp_info") or fetch_noaa_kp_index()
                    if isinstance(kp_live, dict):
                        gnss_out["kp_info"] = kp_live
                        st.session_state["ws5_kp_info_cache"] = kp_live
                    st.session_state["tab7_gnss_result"] = gnss_out
                    gnss_coord_ro_slot.markdown(
                        _build_gnss_coord_strip_html(gnss_out),
                        unsafe_allow_html=True,
                    )
                    _gnss_status.update(
                        label=(
                            "Izračun GNSS vidnosti in ovir zaključen"
                            if lang == "sl"
                            else "GNSS visibility & obstruction calculation complete"
                        ),
                        state="complete",
                        expanded=False,
                    )
                    gc.collect()
                except Exception as exc:
                    _gnss_status.update(
                        label="Napaka pri izračunu GNSS" if lang == "sl" else "GNSS calculation error",
                        state="error",
                        expanded=False,
                    )
                    st.error(t("gnss_error", err=exc))

        # Cached NOAA Kp-Index Geomagnetic Space Weather Pill (non-blocking on mount!)
        kp_info = st.session_state.get("ws5_kp_info_cache")
        if isinstance(kp_info, dict):
            kp_lvl = str(kp_info.get("level", "quiet"))
            kp_bg = "#ECFDF5" if kp_lvl == "quiet" else ("#FFFBEB" if kp_lvl == "unsettled" else "#FEF2F2")
            kp_bd = "#A7F3D0" if kp_lvl == "quiet" else ("#FDE68A" if kp_lvl == "unsettled" else "#FECACA")
            kp_fg = "#065F46" if kp_lvl == "quiet" else ("#92400E" if kp_lvl == "unsettled" else "#991B1B")
            kp_lbl = kp_info.get("label_en" if lang == "en" else "label_sl", "")
            kp_desc = kp_info.get("desc_en" if lang == "en" else "desc_sl", "")
            st.markdown(
                f'<div style="background:{kp_bg};border:1px solid {kp_bd};border-radius:10px;'
                f'padding:8px 12px;margin:8px 0 6px 0;font-size:12.5px;color:{kp_fg};line-height:1.45;">'
                f'<b>☀️ {"Vesmirske razmere (NOAA Kp-indeks)" if lang == "sl" else "Space Weather (NOAA Kp-index)"}:</b> '
                f'{kp_info.get("emoji", "🟢")} <b>Kp = {kp_info.get("kp", 2.0)}</b> — <b>{html.escape(str(kp_lbl))}</b> · '
                f'{html.escape(str(kp_desc))}'
                f'</div>',
                unsafe_allow_html=True,
            )

        gnss_res: dict[str, Any] | None = st.session_state.get("tab7_gnss_result")
        has_gnss_sim = isinstance(gnss_res, dict) and gnss_res.get("timeline_df") is not None
        st.divider()
        if has_gnss_sim:
            _l_stat = str(gnss_res.get("lidar_status") or "")
            _l_diag = str(
                gnss_res.get("lidar_diagnostic_en" if lang == "en" else "lidar_diagnostic")
                or gnss_res.get("lidar_fallback_note_en" if lang == "en" else "lidar_fallback_note_sl")
                or ""
            ).strip()
            _l_tiles = [str(c).strip() for c in (gnss_res.get("lidar_tiles_loaded") or []) if str(c).strip()]
            if gnss_res.get("lidar_active") and _l_stat in ("ok", "partial", "manual"):
                _tiles_txt = ", ".join(_l_tiles) if _l_tiles else ("ročni uvoz" if lang == "sl" else "manual upload")
                _part_sfx = f" · {html.escape(_l_diag)}" if (_l_stat == "partial" and _l_diag) else ""
                _lbl_l = (
                    f"🏔️ GURS/ARSO LiDAR (2 m nDSM) aktiven — listi: {html.escape(_tiles_txt)}"
                    if lang == "sl"
                    else f"🏔️ GURS/ARSO LiDAR (2 m nDSM) active — tiles: {html.escape(_tiles_txt)}"
                )
                st.markdown(
                    f'<div style="background:#ECFDF5;border:1px solid #A7F3D0;border-radius:10px;'
                    f'padding:7px 12px;margin:4px 0 8px 0;font-size:12.5px;color:#065F46;line-height:1.45;">'
                    f'<b>{_lbl_l}</b>{_part_sfx}</div>',
                    unsafe_allow_html=True,
                )
            elif _l_stat == "failed" and _l_diag:
                st.warning(f"🏔️ {_l_diag}")
            _render_gnss_strategy_card(gnss_res, lang=lang)
            if st.button(
                t("ws5_ask_ai_gnss_btn"),
                type="secondary",
                width="stretch",
                key="ws5_ask_ai_about_gnss_btn",
            ):
                _q_lat = round(float(gnss_res["lat"]), 6)
                _q_lon = round(float(gnss_res["lon"]), 6)
                _q_dt = str(gnss_res.get("plan_date") or date.today().isoformat())
                _q_sh = int(gnss_res.get("session_start_hour", 7))
                _q_eh = int(gnss_res.get("session_end_hour", 18))
                _q_loc = str(st.session_state.get("gnss_location_name") or "").strip()
                st.session_state["pending_ai_gnss_context"] = {
                    "lat": _q_lat,
                    "lon": _q_lon,
                    "plan_date": _q_dt,
                    "session_start_hour": _q_sh,
                    "session_end_hour": _q_eh,
                    "ant_height_m": float(gnss_res.get("ant_height_m", 2.0)),
                    "cutoff_deg": float(gnss_res.get("cutoff_deg", 15.0)),
                    "constellations": list(gnss_res.get("constellations") or list(GNSS_CONSTELLATIONS)),
                    "location_name": _q_loc or f"WGS84 ({_q_lat:.6f}°, {_q_lon:.6f}°)",
                    "gnss_result": gnss_res,
                }
                st.session_state["ai_pending_chat_prompt"] = (
                    f"Pripravi podroben geodetski GNSS načrt izmere za stojišče WGS84 ({_q_lat:.6f}, {_q_lon:.6f}) "
                    f"za datum {_q_dt} med {_q_sh:02d}:00 in {_q_eh:02d}:00 ter oceni tveganje večpotnosti in priporočeno metodo (RTK/SIGNAL vs. Static)."
                    if lang == "sl"
                    else f"Prepare a detailed geodetic GNSS mission plan for station WGS84 ({_q_lat:.6f}, {_q_lon:.6f}) "
                    f"on {_q_dt} between {_q_sh:02d}:00 and {_q_eh:02d}:00, including multipath risk and recommended method (RTK vs. Static)."
                )
                pw_ai = dict(st.session_state.get("_pending_widget_state") or {})
                st.session_state["_pending_widget_state"] = pw_ai
                st.session_state["pending_workspace"] = "ws_ai"
                st.rerun()

        gnss_tab_map, gnss_tab_sky, gnss_tab_dop, gnss_tab_ephem = st.tabs(
            [
                "🛰️ Satelitska karta odprtega neba in vidnosti"
                if lang == "sl"
                else "🛰️ Satellite Open-Sky & Visibility Map",
                "🧭 Animirani Skyplot in gibanje satelitov"
                if lang == "sl"
                else "🧭 Animated Skyplot & Satellite Motion",
                "📈 DOP grafi, optimalna okna in izvoz"
                if lang == "sl"
                else "📈 DOP Charts, Optimal Windows & Export",
                t("gnss_tab_ephem"),
            ]
        )

        if not has_gnss_sim:
            _no_sim_msg = (
                "ℹ️ Kliknite **Izračunaj GNSS načrt izmere** zgoraj za satelitsko karto odprtega neba, animirani Skyplot in DOP grafe. "
                "Zavihek **📥 Prenos efemerid (RINEX v3 & SP3)** deluje takoj tudi brez simulacije."
                if lang == "sl"
                else "ℹ️ Click **Run GNSS Mission Plan** above for the Open-Sky map, animated Skyplot, and DOP charts. "
                "The **📥 Ephemeris Downloader (RINEX v3 & SP3)** tab works immediately."
            )
            with gnss_tab_map:
                st.info(_no_sim_msg)
            with gnss_tab_sky:
                st.info(_no_sim_msg)
            with gnss_tab_dop:
                st.info(_no_sim_msg)
        else:
            g_sum = gnss_res["summary"]
            tl_df: pd.DataFrame = gnss_res["timeline_df"]
            t_labels = tl_df["time_str"].tolist()

            # --- TAB 1: Satellite-Background Open-Sky Map & Live Satellite Projection ---
            with gnss_tab_map:
                try:
                    _render_gnss_open_sky_map_fragment(gnss_res=gnss_res, lang=lang)
                except Exception as exc:
                    st.error(
                        f"Napaka pri prikazu satelitske karte odprtega neba: {exc}"
                        if lang == "sl"
                        else f"Failed to render Open-Sky satellite map: {exc}"
                    )

            # --- TAB 2: Interactive Time Slider, Live KPI Strip & Animated 4-Constellation Skyplot ---
            with gnss_tab_sky:
                try:
                    _render_gnss_skyplot_fragment(gnss_res=gnss_res, lang=lang)
                except Exception as exc:
                    st.error(
                        f"Napaka pri prikazu animiranega Skyplota: {exc}"
                        if lang == "sl"
                        else f"Failed to render animated Skyplot: {exc}"
                    )

            # --- TAB 3: Stacked Constellation Visibility, Multi-Line DOP, Top 3 Windows & Export ---
            with gnss_tab_dop:
                try:
                    # Top 3 Optimal Survey Windows Cards
                    top_wins = g_sum.get("top_windows") or find_optimal_gnss_windows(
                        tl_df,
                        window_minutes=90,
                        step_minutes=15,
                        top_n=3,
                        start_hour=int(gnss_res.get("session_start_hour", 0)),
                        end_hour=int(gnss_res.get("session_end_hour", 24)),
                    )
                    if top_wins:
                        st.markdown(
                            f"#### 🎯 {'Top 3 optimalna časovna okna izmere' if lang == 'sl' else 'Top 3 Optimal Survey Windows'}"
                        )
                        w_cols = st.columns(len(top_wins))
                        for w_c, w_item in zip(w_cols, top_wins):
                            q_txt = w_item["quality_en" if lang == "en" else "quality_sl"]
                            with w_c:
                                st.markdown(
                                    f'<div style="background:#F0FDF4;border:1px solid #BBF7D0;border-radius:10px;'
                                    f'padding:10px 12px;margin-bottom:8px;">'
                                    f'<div style="font-size:11.5px;font-weight:700;color:#15803D;">#{w_item["rank"]} · {html.escape(str(q_txt))}</div>'
                                    f'<div style="font-size:18px;font-weight:700;color:#0F172A;margin:2px 0;">{w_item["start_time"]} – {w_item["end_time"]}</div>'
                                    f'<div style="font-size:11.5px;color:#334155;">'
                                    f'PDOP: <b>{w_item["mean_pdop"]:.2f}</b> (max {w_item["max_pdop"]:.2f}) · '
                                    f'Sat.: <b>{w_item["mean_sats"]:.1f}</b> (min {w_item["min_sats"]})'
                                    f'</div></div>',
                                    unsafe_allow_html=True,
                                )

                    # Stacked Visible Satellites by Constellation + Multi-Line GDOP/PDOP/HDOP/VDOP
                    st.markdown(f"#### {t('gnss_dop_header')}")
                    fig_dop = build_gnss_dop_figure(gnss_res, lang=lang, height=540)
                    st.plotly_chart(make_plotly_touch_safe(fig_dop, hovermode="x unified"), width="stretch", config=PLOTLY_TOUCH_SAFE_CONFIG, key="tab7_dop_plotly")

                    # Field Plan Export (.txt + .csv)
                    coords_exp = convert_from_wgs84_all(float(gnss_res["lat"]), float(gnss_res["lon"]))
                    txt_bytes = build_gnss_field_report_txt(
                        gnss_res,
                        kp_info=kp_info,
                        coords_all=coords_exp,
                        lang=lang,
                    )
                    dl1, dl2 = st.columns(2)
                    with dl1:
                        st.download_button(
                            label="💾 Prenesi terenski GNSS načrt (.txt)"
                            if lang == "sl"
                            else "💾 Download GNSS Field Plan (.txt)",
                            data=txt_bytes,
                            file_name=f"GNSS_Terenski_Nacrt_{gnss_res['plan_date']}.txt",
                            mime="text/plain",
                            type="primary",
                            width="stretch",
                            key="ws5_gnss_dl_txt",
                        )
                    with dl2:
                        st.download_button(
                            label=t("gnss_btn_dl_csv"),
                            data=gnss_res["csv_bytes"],
                            file_name=gnss_res["csv_filename"],
                            mime="text/csv",
                            width="stretch",
                            key="tab7_dl_csv",
                        )
                except Exception as exc:
                    st.error(
                        f"Napaka pri prikazu DOP grafov in izvoza: {exc}"
                        if lang == "sl"
                        else f"Failed to render DOP charts and export: {exc}"
                    )

        # --- TAB 4: Multi-Day Ephemeris Downloader (RINEX v3 BRDC & SP3 ULT/RAP/FIN + ANTEX) ---
        with gnss_tab_ephem:
            try:
                _render_gnss_ephemerides_tab_fragment(default_date=gnss_date, lang=lang)
            except Exception as exc:
                st.error(
                    f"Napaka pri prikazu prenosa GNSS efemerid: {exc}"
                    if lang == "sl"
                    else f"Failed to render GNSS ephemeris downloader: {exc}"
                )

    # Prepreči odpiranje virtualne tipkovnice na preostalih dinamičnih selectboxih (tablice/telefoni)
    _inject_tablet_no_keyboard_js()


if __name__ == "__main__":
    main()
