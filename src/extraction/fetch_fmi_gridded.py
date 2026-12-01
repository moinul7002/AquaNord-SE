#!/usr/bin/env python3
"""
FI-STEP-2 — FMI gridded daily 1 km observations at SYKE station locations.

Source:  FMI public S3 bucket  s3://fmi-gridded-obs-daily-1km  (anonymous, eu-west-1)
Grid:    TM35FIN (EPSG:3067), Lon=easting (m), Lat=northing (m), ~1 km resolution
Period:  1961–2026 (we use 2000–2025)

Variables (all daily, all months):
  air_temp_c       — daily mean 2 m temperature (°C)       ← Tday
  air_temp_min_c   — daily min 2 m temperature (°C)        ← Tmin
  air_temp_max_c   — daily max 2 m temperature (°C)        ← Tmax
  precip_24h_mm    — daily precipitation (mm)              ← RRday
  humidity_pct     — relative humidity (%)                 ← Rh
  snow_depth_cm    — snow depth (cm)                       ← Snow   [FMI-unique]
  radiation_wm2    — global radiation (W/m² or MJ/m²/d)   ← Globrad [FMI-unique]
  pressure_hpa     — sea-level pressure (hPa)              ← Psea

Column names match MESAN where variables overlap (air_temp_c, precip_24h_mm,
humidity_pct, pressure_hpa) so build_feature_table can merge both sources.

Output:
  Raw NetCDF cache: data/raw/fmi_gridded/nc/<var>_YYYY.nc  (deleted after extraction)
  Station parquets: data/interim/FI/fmi_gridded/station_fmi_YYYY.parquet
    Columns: station_id, date, <vars...>, fmi_nearest_dist_m, fmi_product

Requires: boto3, botocore, pyproj, xarray, scipy

Usage:
    python -m src.extraction.fetch_fmi_gridded
    python -m src.extraction.fetch_fmi_gridded --start-year 2000 --end-year 2025
    python -m src.extraction.fetch_fmi_gridded --start-year 2020 --end-year 2020
"""

import argparse
import logging
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import RAW_DIR
from common.logging_utils import setup_logger

logger = setup_logger("FMI_GRID")

S3_BUCKET  = "fmi-gridded-obs-daily-1km"
S3_REGION  = "eu-west-1"

NC_CACHE   = RAW_DIR / "fmi_gridded" / "nc"
INTERIM    = Path("data/interim/FI/fmi_gridded")

# S3 path: Netcdf/<DirName>/<prefix>_YYYY.nc
# col_name → (S3 dir, file prefix)
VARIABLES = {
    "air_temp_c":     ("Tday",   "tday"),
    "air_temp_min_c": ("Tmin",   "tmin"),
    "air_temp_max_c": ("Tmax",   "tmax"),
    "precip_24h_mm":  ("RRday",  "rrday"),
    "humidity_pct":   ("Rh",     "rh"),
    "snow_depth_cm":  ("Snow",   "snow"),
    "radiation_wm2":  ("Globrad","globrad"),
    "pressure_hpa":   ("Psea",   "psea"),
}


# ── S3 client ──────────────────────────────────────────────────────────────────

def _s3_client():
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    return boto3.client("s3",
                        config=Config(signature_version=UNSIGNED),
                        region_name=S3_REGION)


# ── station loading + TM35FIN projection ──────────────────────────────────────

def load_stations() -> pd.DataFrame:
    """Load SYKE stations and project WGS84 → TM35FIN (easting/northing in metres)."""
    p = RAW_DIR / "syke" / "syke_stations.csv"
    df = pd.read_csv(p, usecols=["station_id", "latitude", "longitude"])
    df["station_id"] = df["station_id"].astype(str)
    df = df.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)

    t = Transformer.from_crs("EPSG:4326", "EPSG:3067", always_xy=True)
    df["easting"], df["northing"] = t.transform(
        df["longitude"].values, df["latitude"].values
    )
    logger.info(f"Loaded {len(df):,} SYKE stations (projected to TM35FIN)")
    return df


# ── grid-index lookup ──────────────────────────────────────────────────────────

def _nearest_1d(arr: np.ndarray, values: np.ndarray) -> np.ndarray:
    """
    Vectorised nearest-index in a monotonically sorted 1-D array.
    O(n log n) via searchsorted — handles ascending and descending arrays.
    """
    ascending = arr[-1] > arr[0]
    if not ascending:
        arr = arr[::-1]

    idx = np.searchsorted(arr, values, side="left")
    idx = np.clip(idx, 1, len(arr) - 1)
    # Choose the closer of the two bracketing cells
    left  = arr[idx - 1]
    right = arr[idx]
    idx = np.where(np.abs(values - left) <= np.abs(values - right), idx - 1, idx)

    if not ascending:
        idx = len(arr) - 1 - idx
    return idx


def _haversine_m(lat1: np.ndarray, lon1: np.ndarray,
                 lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    R = 6_371_000.0
    phi1, phi2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dphi = np.deg2rad(lat2 - lat1)
    dlam = np.deg2rad(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _compute_indices(ds: xr.Dataset, stations: pd.DataFrame) -> tuple:
    """
    Compute nearest TM35FIN grid cell indices for all stations.
    Returns (lat_idx, lon_idx, dist_m) arrays of length n_stations.
    Grid coordinate names: Lon=easting, Lat=northing (TM35FIN metres).
    """
    lons = ds["Lon"].values   # easting, ascending
    lats = ds["Lat"].values   # northing, typically descending

    lon_idx = _nearest_1d(lons, stations["easting"].values)
    lat_idx = _nearest_1d(lats, stations["northing"].values)

    # Back-project matched cell centres to WGS84 for haversine distance
    t_inv = Transformer.from_crs("EPSG:3067", "EPSG:4326", always_xy=True)
    matched_lon_wgs, matched_lat_wgs = t_inv.transform(
        lons[lon_idx], lats[lat_idx]
    )
    dist_m = _haversine_m(
        stations["latitude"].values, stations["longitude"].values,
        matched_lat_wgs, matched_lon_wgs,
    )
    return lat_idx, lon_idx, dist_m.astype(np.float32)


# ── variable extraction from one NetCDF ───────────────────────────────────────

def _extract_nc(nc_path: Path, col_name: str, dir_name: str,
                stations: pd.DataFrame, indices: tuple | None) -> tuple:
    """
    Extract one variable from a local NetCDF at all station locations.
    Returns (long_df, indices) where indices is computed once and reused.
    """
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = xr.open_dataset(nc_path, engine="scipy")

    # Resolve variable name (dir capitalised, lowercase, uppercase, or first)
    candidates = [dir_name, dir_name.lower(), dir_name.upper(),
                  list(ds.data_vars)[0]]
    var_name = next((c for c in candidates if c in ds.data_vars), None)
    if var_name is None:
        logger.warning(f"  {nc_path.name}: no matching variable for '{dir_name}' — skipping")
        ds.close()
        return pd.DataFrame(), indices

    if indices is None:
        indices = _compute_indices(ds, stations)
        logger.info(f"  Grid indices computed ({ds.sizes.get('Lat',0)} lat x {ds.sizes.get('Lon',0)} lon)")

    lat_idx, lon_idx, dist_m = indices
    times = pd.to_datetime(ds["Time"].values)
    data  = ds[var_name].values[:, lat_idx, lon_idx].astype(np.float32)  # (n_time, n_stations)
    ds.close()

    # Unit conversions
    if col_name == "radiation_wm2":
        # Globrad is stored as kJ/m²/day; convert to W/m² (time-mean)
        # 1 kJ/m²/day = 1000 J / (m² × 86400 s) = 1/86.4 W/m²
        data = data / 86.4

    n_time = len(times)
    n_st   = len(stations)
    df = pd.DataFrame({
        "station_id":         np.tile(stations["station_id"].values, n_time),
        "date":               np.repeat(times, n_st),
        "fmi_nearest_dist_m": np.tile(dist_m, n_time),
        col_name:             data.ravel().astype(np.float32),
    })
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df, indices


# ── main loop ──────────────────────────────────────────────────────────────────

def run(start_year: int = 2000, end_year: int = 2025) -> None:
    NC_CACHE.mkdir(parents=True, exist_ok=True)
    INTERIM.mkdir(parents=True, exist_ok=True)

    stations = load_stations()
    s3 = _s3_client()

    for year in range(start_year, end_year + 1):
        out_path = INTERIM / f"station_fmi_{year}.parquet"
        if out_path.exists():
            logger.info(f"  {year}: already exists, skipping")
            continue

        logger.info(f"\n  {year}: extracting {len(VARIABLES)} variables")
        var_frames: dict[str, pd.DataFrame] = {}
        indices = None   # grid indices computed once from first file, shared across vars

        for col_name, (dir_name, prefix) in VARIABLES.items():
            s3_key  = f"Netcdf/{dir_name}/{prefix}_{year}.nc"
            nc_path = NC_CACHE / f"{prefix}_{year}.nc"

            # Download
            if not (nc_path.exists() and nc_path.stat().st_size > 10_000):
                logger.info(f"    {col_name}: downloading s3://{S3_BUCKET}/{s3_key}")
                try:
                    s3.download_file(S3_BUCKET, s3_key, str(nc_path))
                    logger.info(f"    {col_name}: {nc_path.stat().st_size / 1e6:.1f} MB")
                except Exception as exc:
                    logger.warning(f"    {col_name}: download failed — {exc}")
                    continue

            # Extract
            try:
                df_var, indices = _extract_nc(nc_path, col_name, dir_name, stations, indices)
                if not df_var.empty:
                    var_frames[col_name] = df_var
                    n_valid = df_var[col_name].notna().sum()
                    logger.info(f"    {col_name}: {len(df_var):,} rows, "
                                f"{n_valid:,} non-NaN ({100*n_valid/len(df_var):.0f}%)")
            except Exception as exc:
                logger.error(f"    {col_name}: extraction failed — {exc}")
            finally:
                nc_path.unlink(missing_ok=True)

        if not var_frames:
            logger.warning(f"  {year}: no variables extracted — skipping")
            continue

        # Join all variables on (station_id, date)
        merge_cols = ["station_id", "date"]
        cols = list(var_frames.keys())
        df_year = var_frames[cols[0]]
        for col in cols[1:]:
            df_year = df_year.merge(
                var_frames[col][merge_cols + [col]],
                on=merge_cols, how="outer",
            )

        # Add fmi_nearest_dist_m (from first variable, same for all)
        if "fmi_nearest_dist_m" not in df_year.columns and cols:
            df_year = df_year.merge(
                var_frames[cols[0]][merge_cols + ["fmi_nearest_dist_m"]],
                on=merge_cols, how="left",
            )

        df_year["fmi_product"] = "DAILY_OBS_1KM"
        df_year = df_year.sort_values(["station_id", "date"]).reset_index(drop=True)
        df_year.to_parquet(out_path, index=False)
        logger.info(f"  {year}: {len(df_year):,} rows -> {out_path.name}")


def main():
    p = argparse.ArgumentParser(
        description="FMI gridded daily 1km obs at SYKE stations (FI-STEP-2)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Source: s3://fmi-gridded-obs-daily-1km (public, anonymous)
Period: 1961-2026, daily, 8 variables at ~1 km resolution over Finland

Examples:
  python -m src.extraction.fetch_fmi_gridded
  python -m src.extraction.fetch_fmi_gridded --start-year 2000 --end-year 2025
  python -m src.extraction.fetch_fmi_gridded --start-year 2020 --end-year 2020
        """,
    )
    p.add_argument("--start-year", type=int, default=2000)
    p.add_argument("--end-year",   type=int, default=2025)
    args = p.parse_args()
    run(args.start_year, args.end_year)


if __name__ == "__main__":
    main()
