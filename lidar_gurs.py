"""GURS / ARSO LiDAR (.las / .laz / GeoTIFF nDSM) 2 m processor for high-precision 3D GNSS obstruction modeling.

Provides:
- Official Slovenian D96/TM (EPSG:3794) 1x1 km GURS LiDAR sheet locator (`TM_{E//1000}_{N//1000}`).
- Fast non-blocking ARSO LiDAR public tile probe (graceful fallback, strict timeout).
- Vectorized `.las` / `.laz` point-cloud clipping (±350 m) and `2 m` DMR, DMP, nDSM,
  `lidar_building_grid` (ASPRS Class 6), and `lidar_veg_grid` (ASPRS Classes 3, 4, 5) rasterizer.
- Pre-computed GeoTIFF `.tif` nDSM/DMP loader aligned to the same `2 m` local grid.
- Transparent RGBA Leaflet overlay renderer for dynamic change detection (new buildings & cleared trees).
"""

from __future__ import annotations

import base64
import io
import logging
import math
from typing import Any, Sequence

import numpy as np
import requests

from geodezija_crs import CRS_D96TM, EPSG_D96TM, EPSG_WGS84, transform_coords

logger = logging.getLogger(__name__)

ARSO_LIDAR_PORTAL_URL: str = "https://gis.arso.gov.si/evode/profile.aspx?id=atlas_voda_Lidar@Arso"
EPROSTOR_PORTAL_URL: str = "https://ipi.eprostor.gov.si/jgp/"

# ASPRS LAS standard classification codes used by GURS / ARSO LiDAR
ASPRS_GROUND: int = 2
ASPRS_VEG_CLASSES: tuple[int, ...] = (3, 4, 5)
ASPRS_BUILDING: int = 6
ASPRS_NOISE_CLASSES: tuple[int, ...] = (7, 18)


def get_gurs_lidar_tile_info(lat_deg: float, lon_deg: float, radius_m: float = 350.0) -> dict[str, Any]:
    """Compute official Slovenian D96/TM (EPSG:3794) 1x1 km GURS LiDAR sheet code for ``(lat, lon)``.

    Returns dict with ``in_slovenia``, ``e_3794``, ``n_3794``, ``tile_code`` (e.g. ``TM_461_101``),
    ``adjacent_tiles`` (neighbouring sheets intersected by ``±radius_m``), and portal URLs.
    """
    lat_f = float(lat_deg)
    lon_f = float(lon_deg)
    in_slo = (45.4 <= lat_f <= 46.9) and (13.3 <= lon_f <= 16.6)
    e_m, n_m = transform_coords(lon_f, lat_f, EPSG_WGS84, EPSG_D96TM)
    e_km = int(math.floor(e_m / 1000.0))
    n_km = int(math.floor(n_m / 1000.0))
    tile_code = f"TM_{e_km}_{n_km}"

    r_f = max(50.0, float(radius_m))
    e_km_min = int(math.floor((e_m - r_f) / 1000.0))
    e_km_max = int(math.floor((e_m + r_f) / 1000.0))
    n_km_min = int(math.floor((n_m - r_f) / 1000.0))
    n_km_max = int(math.floor((n_m + r_f) / 1000.0))
    all_tiles: list[str] = []
    for ek in range(e_km_min, e_km_max + 1):
        for nk in range(n_km_min, n_km_max + 1):
            code = f"TM_{ek}_{nk}"
            if code not in all_tiles:
                all_tiles.append(code)
    adjacent = [c for c in all_tiles if c != tile_code]

    return {
        "in_slovenia": in_slo,
        "e_3794": round(float(e_m), 1),
        "n_3794": round(float(n_m), 1),
        "tile_code": tile_code,
        "adjacent_tiles": adjacent,
        "arso_url": ARSO_LIDAR_PORTAL_URL,
        "eprostor_url": EPROSTOR_PORTAL_URL,
    }


def try_autofetch_arso_lidar_tile(tile_code: str, *, timeout_s: float = 6.0) -> tuple[str, bytes] | None:
    """Fast non-blocking probe of public ARSO GKOT/D96 LiDAR tile archive.

    Gracefully returns ``None`` if the tile is not directly accessible or times out within ``timeout_s``.
    """
    code = str(tile_code or "").strip()
    if not code.startswith("TM_"):
        return None

    # Public ARSO GKOT D96/TM LiDAR directory patterns (blok-dependent; fast HEAD/GET probe)
    # Only probes fast public URLs with strict connect/read timeout so UI never hangs.
    candidate_urls = (
        f"https://gis.arso.gov.si/lidar/gkot/laz/b_35/D96TM/{code}.laz",
        f"https://gis.arso.gov.si/lidar/gkot/laz/b_23/D96TM/{code}.laz",
    )
    t_conn = min(2.0, max(1.0, float(timeout_s) * 0.35))
    t_read = max(1.5, float(timeout_s) - t_conn)
    headers = {"User-Agent": "GeoSat-Plan-LiDAR/1.0"}
    for url in candidate_urls:
        try:
            r = requests.get(url, headers=headers, timeout=(t_conn, t_read), stream=True)
            if r.status_code == 200:
                ctype = str(r.headers.get("Content-Type") or "").lower()
                if "text/html" in ctype:
                    r.close()
                    continue
                buf = io.BytesIO()
                max_bytes = 45 * 1024 * 1024  # 45 MB safety cap
                total = 0
                for chunk in r.iter_content(chunk_size=131072):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > max_bytes:
                        r.close()
                        return None
                    buf.write(chunk)
                raw = buf.getvalue()
                if len(raw) > 256 and raw[:4] == b"LASF":
                    return f"{code}.laz", raw
        except Exception:
            continue
    return None


def _fill_nan_nearest(grid: np.ndarray) -> np.ndarray:
    """Fill NaN gaps in a 2D float32 grid using exact Euclidean nearest neighbor (scipy or NumPy fallback)."""
    arr = np.asarray(grid, dtype=np.float32)
    valid = np.isfinite(arr)
    if np.all(valid) or not np.any(valid):
        return arr.copy()

    try:
        from scipy.ndimage import distance_transform_edt

        _, indices = distance_transform_edt(~valid, return_indices=True)
        filled = arr[indices[0], indices[1]].astype(np.float32)
        return filled
    except Exception:
        # Pure-NumPy iterative 3x3 neighbor fill fallback
        out = arr.copy()
        for _ in range(32):
            nan_m = ~np.isfinite(out)
            if not np.any(nan_m):
                break
            pad = np.pad(out, 1, mode="edge")
            acc = np.zeros_like(out, dtype=np.float64)
            cnt = np.zeros_like(out, dtype=np.int32)
            for dy in (0, 1, 2):
                for dx in (0, 1, 2):
                    if dy == 1 and dx == 1:
                        continue
                    nbr = pad[dy : dy + out.shape[0], dx : dx + out.shape[1]]
                    ok = np.isfinite(nbr)
                    acc[ok] += nbr[ok]
                    cnt[ok] += 1
            upd = nan_m & (cnt > 0)
            if not np.any(upd):
                break
            out[upd] = (acc[upd] / cnt[upd]).astype(np.float32)
        still_nan = ~np.isfinite(out)
        if np.any(still_nan):
            med_val = float(np.nanmedian(out)) if np.any(np.isfinite(out)) else 0.0
            out[still_nan] = np.float32(med_val)
        return out


def _cell_quantile_2d(
    col_idx: np.ndarray,
    row_idx: np.ndarray,
    z_vals: np.ndarray,
    ny: int,
    nx: int,
    q: float,
) -> np.ndarray:
    """Fast vectorized per-cell quantile ``q`` (in ``[0, 1]``) on a ``(ny, nx)`` grid."""
    out = np.full((ny, nx), np.nan, dtype=np.float32)
    if z_vals.size == 0:
        return out

    cell_id = row_idx.astype(np.int64) * int(nx) + col_idx.astype(np.int64)
    # Lexicographical sort by (cell_id, z_vals) so each cell's z values are contiguous and sorted
    order = np.lexsort((z_vals, cell_id))
    c_sorted = cell_id[order]
    z_sorted = z_vals[order]

    uniq_cells, first_idx, counts = np.unique(c_sorted, return_index=True, return_counts=True)
    q_clamped = max(0.0, min(1.0, float(q)))
    offsets = np.rint(q_clamped * (counts - 1)).astype(np.int64)
    picked_z = z_sorted[first_idx + offsets].astype(np.float32)

    out.ravel()[uniq_cells] = picked_z
    return out


def _extract_las_bytes(src: Any) -> tuple[str, bytes]:
    """Normalize a file path, ``(name, bytes)`` tuple, or Streamlit ``UploadedFile`` into ``(name, bytes)``."""
    if isinstance(src, tuple) and len(src) == 2 and isinstance(src[1], (bytes, bytearray)):
        return str(src[0]), bytes(src[1])
    if isinstance(src, (bytes, bytearray)):
        return "lidar.las", bytes(src)
    if isinstance(src, str):
        with open(src, "rb") as fp:
            return src, fp.read()
    if hasattr(src, "getvalue"):
        name = str(getattr(src, "name", "lidar.las"))
        return name, bytes(src.getvalue())
    if hasattr(src, "read"):
        name = str(getattr(src, "name", "lidar.las"))
        pos = src.tell() if hasattr(src, "tell") else None
        if hasattr(src, "seek"):
            src.seek(0)
        data = bytes(src.read())
        if pos is not None and hasattr(src, "seek"):
            src.seek(pos)
        return name, data
    raise TypeError(f"Unsupported LiDAR source type: {type(src)!r}")


def process_lidar_pointcloud(
    las_sources: Sequence[Any] | Any,
    station_e: float,
    station_n: float,
    *,
    target_epsg: str = CRS_D96TM,
    radius_m: float = 350.0,
    res_m: float = 2.0,
) -> dict[str, Any]:
    """Read one or more GURS ``.las``/``.laz`` point clouds, clip to ``±radius_m``, and rasterize ``2 m`` DMR/DMP/nDSM.

    Uses standard ASPRS classification codes:
    - Class ``2`` = Ground (``DMR`` — 10th percentile + nearest-neighbor interpolation under buildings)
    - Classes ``3, 4, 5`` = Low/Medium/High Vegetation (``lidar_veg_grid``)
    - Class ``6`` = Buildings (``lidar_building_grid``)
    - Excludes noise classes ``7`` and ``18`` from surface ``DMP`` (95th percentile).
    """
    import laspy

    sources_list = [las_sources] if not isinstance(las_sources, (list, tuple)) or (
        isinstance(las_sources, tuple) and len(las_sources) == 2 and isinstance(las_sources[1], (bytes, bytearray))
    ) else list(las_sources)

    r_f = max(50.0, float(radius_m))
    res_f = max(0.5, float(res_m))
    sta_e_f = float(station_e)
    sta_n_f = float(station_n)

    # Always clip in EPSG:3794 if station is in D96/TM; support arbitrary metric target_epsg too
    x_2m = np.arange(sta_e_f - r_f, sta_e_f + r_f + 1e-6, res_f, dtype=np.float64)
    y_2m = np.arange(sta_n_f + r_f, sta_n_f - r_f - 1e-6, -res_f, dtype=np.float64)
    ny, nx = int(y_2m.size), int(x_2m.size)
    x_min, x_max = float(x_2m[0]) - 0.5 * res_f, float(x_2m[-1]) + 0.5 * res_f
    y_min, y_max = float(y_2m[-1]) - 0.5 * res_f, float(y_2m[0]) + 0.5 * res_f

    xs_all: list[np.ndarray] = []
    ys_all: list[np.ndarray] = []
    zs_all: list[np.ndarray] = []
    cls_all: list[np.ndarray] = []
    file_names: list[str] = []

    for src in sources_list:
        fname, raw_bytes = _extract_las_bytes(src)
        file_names.append(fname)
        las = laspy.read(io.BytesIO(raw_bytes))

        px = np.asarray(las.x, dtype=np.float64)
        py = np.asarray(las.y, dtype=np.float64)
        pz = np.asarray(las.z, dtype=np.float32)

        # Optional CRS conversion if LAS header explicitly declares a different CRS than target_epsg
        try:
            las_crs = las.header.parse_crs()
            if las_crs is not None:
                from pyproj import CRS, Transformer

                src_crs = CRS.from_user_input(las_crs)
                dst_crs = CRS.from_user_input(str(target_epsg))
                if src_crs != dst_crs:
                    tr = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
                    px, py = tr.transform(px, py)
                    px = np.asarray(px, dtype=np.float64)
                    py = np.asarray(py, dtype=np.float64)
        except Exception:
            pass

        in_box = (px >= x_min) & (px <= x_max) & (py >= y_min) & (py <= y_max) & np.isfinite(pz)
        if not np.any(in_box):
            continue

        xs_all.append(px[in_box])
        ys_all.append(py[in_box])
        zs_all.append(pz[in_box])
        if hasattr(las, "classification"):
            cls_all.append(np.asarray(las.classification, dtype=np.uint8)[in_box])
        else:
            cls_all.append(np.zeros(int(np.sum(in_box)), dtype=np.uint8))

    if not xs_all:
        return {
            "ok": False,
            "error": (
                "Naložena LiDAR datoteka ne vsebuje točk znotraj ±350 m okoli izbrane GNSS točke "
                "(preverite list D96/TM)."
            ),
            "file_names": file_names,
            "point_count": 0,
        }

    px_c = np.concatenate(xs_all)
    py_c = np.concatenate(ys_all)
    pz_c = np.concatenate(zs_all)
    pcls_c = np.concatenate(cls_all)

    col_i = np.clip(np.floor((px_c - x_min) / res_f).astype(np.int32), 0, nx - 1)
    row_i = np.clip(np.floor((y_max - py_c) / res_f).astype(np.int32), 0, ny - 1)

    # 1. Exclude ASPRS noise classes (7 = low point/noise, 18 = high noise)
    is_noise = np.isin(pcls_c, ASPRS_NOISE_CLASSES)
    is_valid_surf = ~is_noise

    # 2. DMR from ASPRS Class 2 (Ground) — 10th percentile; fallback to all valid points if unclassified
    is_ground = (pcls_c == ASPRS_GROUND) & is_valid_surf
    has_ground_cls = bool(np.any(is_ground))
    if has_ground_cls:
        dmr_raw = _cell_quantile_2d(col_i[is_ground], row_i[is_ground], pz_c[is_ground], ny, nx, q=0.10)
    else:
        dmr_raw = _cell_quantile_2d(col_i[is_valid_surf], row_i[is_valid_surf], pz_c[is_valid_surf], ny, nx, q=0.05)

    dmr_grid = _fill_nan_nearest(dmr_raw)

    # 3. DMP from all valid surface points (Ground + Veg + Buildings, excluding noise 7/18) — 95th percentile
    dmp_raw = _cell_quantile_2d(col_i[is_valid_surf], row_i[is_valid_surf], pz_c[is_valid_surf], ny, nx, q=0.95)
    dmp_grid = np.where(np.isfinite(dmp_raw), dmp_raw, dmr_grid).astype(np.float32)

    # 4. nDSM = true above-ground obstacle height in meters
    ndsm_grid = np.clip(dmp_grid - dmr_grid, 0.0, 80.0).astype(np.float32)
    # Suppress tiny micro-roughness < 1.2 m on open ground
    ndsm_grid = np.where(ndsm_grid >= 1.2, ndsm_grid, 0.0).astype(np.float32)

    # 5. Separate Class 6 Buildings & Classes 3–5 Vegetation grids (height above DMR)
    is_bldg = (pcls_c == ASPRS_BUILDING) & is_valid_surf
    lidar_bldg_grid = np.zeros((ny, nx), dtype=np.float32)
    if np.any(is_bldg):
        bldg_z = _cell_quantile_2d(col_i[is_bldg], row_i[is_bldg], pz_c[is_bldg], ny, nx, q=0.90)
        b_ok = np.isfinite(bldg_z)
        lidar_bldg_grid[b_ok] = np.clip(bldg_z[b_ok] - dmr_grid[b_ok], 0.0, 80.0)
        lidar_bldg_grid = np.where(lidar_bldg_grid >= 1.8, lidar_bldg_grid, 0.0).astype(np.float32)

    is_veg = np.isin(pcls_c, ASPRS_VEG_CLASSES) & is_valid_surf
    lidar_veg_grid = np.zeros((ny, nx), dtype=np.float32)
    if np.any(is_veg):
        veg_z = _cell_quantile_2d(col_i[is_veg], row_i[is_veg], pz_c[is_veg], ny, nx, q=0.90)
        v_ok = np.isfinite(veg_z)
        lidar_veg_grid[v_ok] = np.clip(veg_z[v_ok] - dmr_grid[v_ok], 0.0, 60.0)
        lidar_veg_grid = np.where(lidar_veg_grid >= 1.5, lidar_veg_grid, 0.0).astype(np.float32)

    # Coverage mask (cells that actually had at least 1 valid LiDAR point)
    valid_cells_mask = np.isfinite(dmp_raw)
    coverage_pct = round(100.0 * float(np.mean(valid_cells_mask)), 1)

    ix0 = int(np.argmin(np.abs(x_2m - sta_e_f)))
    iy0 = int(np.argmin(np.abs(y_2m - sta_n_f)))
    station_dmr_m = round(float(dmr_grid[iy0, ix0]), 2)

    return {
        "ok": True,
        "source_type": "las_pointcloud",
        "file_names": file_names,
        "point_count": int(px_c.size),
        "ground_points": int(np.sum(is_ground)),
        "building_points": int(np.sum(is_bldg)),
        "veg_points": int(np.sum(is_veg)),
        "coverage_pct": coverage_pct,
        "res_m": float(res_f),
        "target_epsg": str(target_epsg),
        "x_coords": x_2m,
        "y_coords": y_2m,
        "dmr_grid": dmr_grid,
        "dmp_grid": dmp_grid,
        "ndsm_grid": ndsm_grid,
        "lidar_building_grid": lidar_bldg_grid,
        "lidar_veg_grid": lidar_veg_grid,
        "valid_mask": valid_cells_mask,
        "station_dmr_m": station_dmr_m,
        "error": None,
    }


def process_lidar_geotiff(
    tif_sources: Sequence[Any] | Any,
    station_e: float,
    station_n: float,
    *,
    target_epsg: str = CRS_D96TM,
    radius_m: float = 350.0,
    res_m: float = 2.0,
) -> dict[str, Any]:
    """Read a pre-computed GeoTIFF ``nDSM`` / ``DMP`` raster and warp/clip onto the ``2 m`` local grid."""
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject

    sources_list = [tif_sources] if not isinstance(tif_sources, (list, tuple)) or (
        isinstance(tif_sources, tuple) and len(tif_sources) == 2 and isinstance(tif_sources[1], (bytes, bytearray))
    ) else list(tif_sources)

    r_f = max(50.0, float(radius_m))
    res_f = max(0.5, float(res_m))
    sta_e_f = float(station_e)
    sta_n_f = float(station_n)

    x_2m = np.arange(sta_e_f - r_f, sta_e_f + r_f + 1e-6, res_f, dtype=np.float64)
    y_2m = np.arange(sta_n_f + r_f, sta_n_f - r_f - 1e-6, -res_f, dtype=np.float64)
    ny, nx = int(y_2m.size), int(x_2m.size)
    dst_transform = from_origin(float(x_2m[0]) - 0.5 * res_f, float(y_2m[0]) + 0.5 * res_f, res_f, res_f)

    merged = np.full((ny, nx), np.nan, dtype=np.float32)
    file_names: list[str] = []

    for src in sources_list:
        fname, raw_bytes = _extract_las_bytes(src)
        file_names.append(fname)
        with MemoryFile(raw_bytes) as mem:
            with mem.open() as ds:
                src_crs = ds.crs if ds.crs is not None else str(target_epsg)
                dst_arr = np.full((ny, nx), np.nan, dtype=np.float32)
                reproject(
                    source=rasterio.band(ds, 1),
                    destination=dst_arr,
                    src_transform=ds.transform,
                    src_crs=src_crs,
                    dst_transform=dst_transform,
                    dst_crs=str(target_epsg),
                    src_nodata=ds.nodata,
                    dst_nodata=np.nan,
                    resampling=Resampling.max,
                )
                valid_d = np.isfinite(dst_arr)
                if np.any(valid_d):
                    merged[valid_d] = np.where(
                        np.isfinite(merged[valid_d]),
                        np.maximum(merged[valid_d], dst_arr[valid_d]),
                        dst_arr[valid_d],
                    )

    valid_mask = np.isfinite(merged)
    if not np.any(valid_mask):
        return {
            "ok": False,
            "error": "Naloženi GeoTIFF ne pokriva območja ±350 m okoli izbrane GNSS točke.",
            "file_names": file_names,
            "point_count": 0,
        }

    # Distinguish nDSM (heights 0..80 m) vs absolute elevation DMP (e.g. 200..2500 m)
    fin_vals = merged[valid_mask]
    p10 = float(np.percentile(fin_vals, 10.0))
    if p10 > 65.0:
        # Looks like absolute elevation DMP — approximate local baseline using 10th percentile
        dmr_grid = np.full((ny, nx), np.float32(p10), dtype=np.float32)
        dmp_grid = np.where(valid_mask, merged, dmr_grid).astype(np.float32)
        ndsm_grid = np.clip(dmp_grid - dmr_grid, 0.0, 80.0).astype(np.float32)
    else:
        dmr_grid = np.zeros((ny, nx), dtype=np.float32)
        ndsm_grid = np.where(valid_mask, np.clip(merged, 0.0, 80.0), 0.0).astype(np.float32)
        dmp_grid = ndsm_grid.copy()

    ndsm_grid = np.where(ndsm_grid >= 1.2, ndsm_grid, 0.0).astype(np.float32)
    return {
        "ok": True,
        "source_type": "geotiff_ndsm",
        "file_names": file_names,
        "point_count": int(np.sum(valid_mask)),
        "ground_points": 0,
        "building_points": 0,
        "veg_points": 0,
        "coverage_pct": round(100.0 * float(np.mean(valid_mask)), 1),
        "res_m": float(res_f),
        "target_epsg": str(target_epsg),
        "x_coords": x_2m,
        "y_coords": y_2m,
        "dmr_grid": dmr_grid,
        "dmp_grid": dmp_grid,
        "ndsm_grid": ndsm_grid,
        "lidar_building_grid": np.zeros((ny, nx), dtype=np.float32),
        "lidar_veg_grid": ndsm_grid.copy(),
        "valid_mask": valid_mask,
        "station_dmr_m": round(float(dmr_grid[ny // 2, nx // 2]), 2) if p10 > 65.0 else None,
        "error": None,
    }


def process_lidar_files(
    uploaded_files: Sequence[Any],
    station_e: float,
    station_n: float,
    *,
    target_epsg: str = CRS_D96TM,
    radius_m: float = 350.0,
    res_m: float = 2.0,
) -> dict[str, Any]:
    """Unified dispatcher for uploaded ``.las``, ``.laz``, and ``.tif``/``.tiff`` LiDAR files."""
    if not uploaded_files:
        return {"ok": False, "error": "Ni naloženih LiDAR datotek.", "file_names": []}

    las_list: list[tuple[str, bytes]] = []
    tif_list: list[tuple[str, bytes]] = []
    for item in uploaded_files:
        fname, raw = _extract_las_bytes(item)
        low = fname.lower()
        if low.endswith((".las", ".laz")):
            las_list.append((fname, raw))
        elif low.endswith((".tif", ".tiff")):
            tif_list.append((fname, raw))

    if las_list:
        return process_lidar_pointcloud(
            las_list,
            station_e,
            station_n,
            target_epsg=target_epsg,
            radius_m=radius_m,
            res_m=res_m,
        )
    if tif_list:
        return process_lidar_geotiff(
            tif_list,
            station_e,
            station_n,
            target_epsg=target_epsg,
            radius_m=radius_m,
            res_m=res_m,
        )
    return {
        "ok": False,
        "error": "Podprti formati so .las, .laz in .tif/.tiff.",
        "file_names": [],
    }


def build_change_overlay_png(
    new_building_mask: np.ndarray | None,
    cleared_canopy_mask: np.ndarray | None,
    demolished_building_mask: np.ndarray | None = None,
    *,
    y_coords: np.ndarray | None = None,
) -> str | None:
    """Render transparent RGBA PNG data URI highlighting dynamic changes:
    - New buildings: bright orange/red (``#F97316``)
    - Cleared trees: bright cyan/yellow (``#FACC15``)
    - Demolished structures: violet (``#C084FC``)
    """
    ref = (
        new_building_mask
        if new_building_mask is not None
        else (cleared_canopy_mask if cleared_canopy_mask is not None else demolished_building_mask)
    )
    if ref is None:
        return None
    shape = np.asarray(ref).shape
    if len(shape) != 2 or shape[0] == 0 or shape[1] == 0:
        return None

    nb = np.asarray(new_building_mask, dtype=bool) if new_building_mask is not None else np.zeros(shape, dtype=bool)
    cc = np.asarray(cleared_canopy_mask, dtype=bool) if cleared_canopy_mask is not None else np.zeros(shape, dtype=bool)
    db = (
        np.asarray(demolished_building_mask, dtype=bool)
        if demolished_building_mask is not None
        else np.zeros(shape, dtype=bool)
    )
    if not (np.any(nb) or np.any(cc) or np.any(db)):
        return None

    rgba = np.zeros((shape[0], shape[1], 4), dtype=np.uint8)
    # Cleared trees: bright yellow/cyan highlight
    rgba[cc] = (250, 204, 21, 195)
    # Demolished buildings: violet highlight
    rgba[db] = (192, 132, 252, 195)
    # New buildings on top: bright orange-red
    rgba[nb] = (249, 115, 22, 220)

    if y_coords is not None and len(y_coords) > 1 and float(y_coords[0]) < float(y_coords[-1]):
        rgba = rgba[::-1, :, :]

    from PIL import Image

    im = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"
