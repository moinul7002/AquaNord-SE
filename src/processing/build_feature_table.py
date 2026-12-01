#!/usr/bin/env python3
"""
SW-STEP-7 / FI-STEP-7 — Assemble the analysis-ready feature table.

Joins all data sources per (station_id, date) anchored on in-situ chemistry samples
(SLU MVM for SE, SYKE for FI):

  Anchor  : In-situ WQ chemistry     (one row per WQ sample)
  Exact   : ERA5 at stations          (station_id, date)
  Exact   : MESAN at stations         (station_id, date)  ← from station_grid_join.py
  Exact   : FMI gridded at stations   (station_id, date)  ← FI only, from fetch_fmi_gridded.py
  ±7 days : Satellite point values    (5 sensors: modis, landsat, sentinel1, sentinel2, sentinel3)
  Static  : HydroATLAS covariates     (station_id only, no date)

Satellite matchup notes:
  - Default tolerance is ±7 days (captures all sensors; use sat_days_offset_{sensor} to filter).
  - sat_days_offset_{sensor} column records actual days between anchor and matched obs.
  - n_sat_obs_{sensor} records how many satellite obs existed within the window.
  - When multiple obs fall within the window, pd.merge_asof takes the temporally nearest one.

Quality summary:
  quality_summary integer (0–3) aggregates upstream data availability per row:
    0 = ERA5 present + ≥1 satellite match (complete)
    1 = ERA5 present, no satellite match
    2 = ERA5 missing, satellite present
    3 = ERA5 missing, no satellite match

Also adds:
  pre_wfd_method (bool)  — True for samples before 2007-01-01 (MD-8)

Output: data/interim/{COUNTRY}/feature_table/feature_table_{COUNTRY}_YYYY.parquet

Usage:
    python -m src.processing.build_feature_table
    python -m src.processing.build_feature_table --country FI
    python -m src.processing.build_feature_table --start-year 2015 --end-year 2020
"""

import argparse
import logging
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import COUNTRY_CONFIG

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

RAW       = Path("data/raw")
PROCESSED = Path("data/processed")
SENSORS   = ["modis", "landsat", "sentinel1", "sentinel2", "sentinel3"]

# Derived WQ indices joined from derived_wq_timeseries.parquet (annual station aggregates).
# Prefixed with "derived_" to distinguish from raw measurements.
# NOTE: excluded from all ML feature tiers — TSI←TP, Chl-a:TP←Chl-a, etc. create target leakage.
DERIVED_WQ_COLS = [
    "np_molar_ratio", "chla_tp_ratio",
    "tsi", "tsi_chla", "tsi_tp", "tsi_secchi",
    "do_pct_sat", "do_deficit_mg_l",
    "n_samples",   # annual observation count — data density indicator
]
SATELLITE_TOLERANCE_DAYS = 7   # capture ±7d; use sat_days_offset_{sensor} / sat_match_*d_{sensor} flags to filter
MATCH_WINDOWS = [1, 3, 7]      # boolean flag columns added for each window


# ── loaders (all accept a country string) ─────────────────────────────────────

def _load_chemistry(year: int, country: str) -> pd.DataFrame:
    cfg = COUNTRY_CONFIG[country]
    filename = cfg["chemistry_pattern"].format(year=year)
    p = RAW / cfg["source_wq"] / filename
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    # Both SLU MVM and SYKE use sampling_date; normalise to 'date'
    date_col = "sampling_date" if "sampling_date" in df.columns else "date"
    df["date"] = pd.to_datetime(df[date_col]).dt.normalize()
    df["station_id"] = df["station_id"].astype(str)
    df["pre_wfd_method"] = df["date"] < pd.Timestamp("2007-01-01")
    return df


@lru_cache(maxsize=None)
def _station_cell_map(country: str) -> pd.Series:
    """station_id -> ERA5 grid cell id.

    SMHI HydroObs and SLU MVM share an id namespace by accident (524 ids, a
    median 491 km apart), so where a station id appears in both lists the WQ
    source of record wins — that is the coordinate the chemistry anchor uses.
    """
    from processing.era5_station_remap import load_station_cells

    st = load_station_cells(country)
    wq = COUNTRY_CONFIG[country]["source_wq"]
    st["_pri"] = (~st["source"].str.startswith(wq)).astype(int)   # 0 = WQ source
    st = st.sort_values("_pri").drop_duplicates("station_id", keep="first")
    return st.set_index("station_id")["cell_id"]


def _load_era5(year: int, country: str, stations: frozenset = None) -> pd.DataFrame:
    """ERA5 daily covariates per (station_id, date).

    Prefers the grid-cell-keyed files written by `era5_station_remap`, which fix
    two defects of the raw extraction: stations sharing a grid cell with the
    extracted representative were dropped entirely (~2/3 of the anchor), and
    colliding station ids produced a cross product of two distant cells. Values
    are expanded from the cell back to every station inside it. Falls back to
    the legacy station-keyed file when the remap has not been run.
    """
    cfg = COUNTRY_CONFIG[country]
    cells_path = (PROCESSED / "era5" / country / "cells"
                  / f"era5_{cfg['era5_prefix']}_{year}_cells.parquet")

    if cells_path.exists():
        df = pd.read_parquet(cells_path)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()

        cmap = _station_cell_map(country)
        if stations is not None:
            cmap = cmap[cmap.index.isin(stations)]
        xwalk = cmap.rename("cell_id").reset_index()
        df = df.merge(xwalk, on="cell_id", how="inner").drop(columns=["cell_id"])
    else:
        p = PROCESSED / "era5" / country / f"era5_{cfg['era5_prefix']}_{year}.parquet"
        if not p.exists():
            return pd.DataFrame()
        logger.warning(f"  {year}: using legacy station-keyed ERA5 "
                       f"(run src.processing.era5_station_remap for full coverage)")
        df = pd.read_parquet(p)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        if stations is not None:
            df = df[df["station_id"].astype(str).isin(stations)]

    df["station_id"] = df["station_id"].astype(str)
    df = df.drop_duplicates(subset=["station_id", "date"], keep="first")
    rename = {c: f"era5_{c}" for c in df.columns if c not in ("station_id", "date")}
    return df.rename(columns=rename)


def _load_mesan(year: int, country: str) -> pd.DataFrame:
    interim = Path(f"data/interim/{country}")
    p = interim / "mesan" / f"station_mesan_{year}.parquet"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["station_id"] = df["station_id"].astype(str)
    rename = {c: f"mesan_{c}" for c in df.columns
              if c not in ("station_id", "date", "mesan_product")}
    return df.rename(columns=rename)


def _load_fmi_gridded(year: int) -> pd.DataFrame:
    p = Path("data/interim/FI/fmi_gridded") / f"station_fmi_{year}.parquet"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["station_id"] = df["station_id"].astype(str)
    # fmi_product and fmi_nearest_dist_m already carry the fmi_ prefix
    rename = {c: f"fmi_{c}" for c in df.columns
              if c not in ("station_id", "date") and not c.startswith("fmi_")}
    return df.rename(columns=rename)


def _clean_ids(s: pd.Series) -> pd.Series:
    """Normalise an id column to string, dropping any float ".0" tail."""
    return s.astype(str).str.replace(r"\.0$", "", regex=True)


@lru_cache(maxsize=None)
def _lake_station_crosswalk(country: str) -> pd.DataFrame:
    """lake_id (HydroLAKES Hylak_id) -> station_id, from the HydroATLAS covariates.

    Stats-mode satellite files are keyed by lake polygon rather than by station,
    so their rows have to be fanned out to every WQ station inside the polygon
    (one lake can host several stations).
    """
    p = RAW / "hydroatlas" / f"hydroatlas_station_covariates_{country}.parquet"
    if not p.exists():
        return pd.DataFrame(columns=["lake_id", "station_id"])
    df = pd.read_parquet(p, columns=["station_id", "Hylak_id"]).dropna(subset=["Hylak_id"])
    df["lake_id"]    = df["Hylak_id"].astype("int64").astype(str)
    df["station_id"] = _clean_ids(df["station_id"])
    return df[["lake_id", "station_id"]].drop_duplicates()


def _load_satellite_sensor(sensor: str, year: int, country: str,
                           stations: frozenset = None) -> pd.DataFrame:
    """Load satellite data for one sensor/year.

    Merges stats mode and stations mode when both files exist:
      - Stats mode covers stations whose GPS falls inside a HydroLAKES polygon
        (spatial aggregation over the lake area — richer features). These files
        are keyed by lake_id (= HydroLAKES Hylak_id), so they are expanded to
        station level via the HydroATLAS crosswalk before merging.
      - Stations mode covers all stations via point sampling.
      - Any station not matched to a HydroLAKES polygon is absent from the stats
        file and is filled in from the stations file.
    Stats rows take priority for any (station_id, date) that appears in both.

    `stations`, when given, restricts the returned rows to that station set (the
    anchor stations for the year) — this keeps the lake fan-out from inflating
    memory and the downstream per-station matchup loop.
    """
    cfg = COUNTRY_CONFIG[country]
    prefix = cfg["sat_prefix"]

    stats_path    = RAW / "satellite" / country / sensor / "stats"    / f"{prefix}_{sensor}_{year}_stats.parquet"
    stations_path = RAW / "satellite" / country / sensor / "stations" / f"{prefix}_{sensor}_{year}_stations.parquet"

    def _read(p, mode_val: int):
        df = pd.read_parquet(p)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()

        if "station_id" not in df.columns:
            # Stats mode: one row per (lake polygon, date) — fan out to stations.
            if "lake_id" not in df.columns:
                logger.warning(f"  {p.name}: no station_id or lake_id column — skipped")
                return pd.DataFrame()
            xwalk = _lake_station_crosswalk(country)
            if xwalk.empty:
                logger.warning(f"  {p.name}: no HydroATLAS lake-station crosswalk "
                               f"for {country} — stats mode skipped")
                return pd.DataFrame()
            if stations is not None:
                xwalk = xwalk[xwalk["station_id"].isin(stations)]
            df["lake_id"] = _clean_ids(df["lake_id"])
            df = df.merge(xwalk, on="lake_id", how="inner")

        df["station_id"] = _clean_ids(df["station_id"])
        if stations is not None:
            df = df[df["station_id"].isin(stations)]
        df["satellite_mode"] = mode_val   # 1=stats (lake polygon mean), 0=point sample
        return df

    # Read stats first so drop_duplicates keeps stats rows for lake stations;
    # stations rows fill in all river/stream stations not covered by stats.
    frames = []
    if stats_path.exists():
        frames.append(_read(stats_path, 1))
    if stations_path.exists():
        frames.append(_read(stations_path, 0))
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()

    df = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["station_id", "date"], keep="first")

    id_cols = {"station_id", "date"}
    rename  = {c: f"{sensor}_{c}" for c in df.columns if c not in id_cols}
    return df.rename(columns=rename)


def _load_hydroatlas(country: str) -> pd.DataFrame:
    p = RAW / "hydroatlas" / f"hydroatlas_station_covariates_{country}.parquet"
    if not p.exists():
        logger.warning(f"HydroATLAS not found for {country} — static covariates will be absent")
        return pd.DataFrame()
    df = pd.read_parquet(p)
    df["station_id"] = df["station_id"].astype(str)
    return df


def _load_derived_wq(country: str) -> pd.DataFrame:
    """Load annual derived WQ indices (TSI, N:P ratio, etc.) per station × year."""
    interim = Path(f"data/interim/{country}")
    p = interim / "derived_wq_timeseries.parquet"
    if not p.exists():
        logger.warning(f"derived_wq_timeseries.parquet not found for {country} — derived indices will be absent")
        return pd.DataFrame()
    df = pd.read_parquet(p)
    keep = ["station_id", "year"] + [c for c in DERIVED_WQ_COLS if c in df.columns]
    df = df[keep].copy()
    df["station_id"] = df["station_id"].astype(str)
    rename = {c: f"derived_{c}" for c in df.columns if c not in ("station_id", "year")}
    return df.rename(columns=rename)


# ── temporal matchup ──────────────────────────────────────────────────────────

def _merge_satellite(anchor: pd.DataFrame, sat: pd.DataFrame,
                     sensor: str, tol_days: int = SATELLITE_TOLERANCE_DAYS) -> pd.DataFrame:
    """
    Left-join satellite observations to anchor rows within ±tol_days.
    Adds n_sat_obs_{sensor} (count within window) and sat_days_offset_{sensor}
    (days between anchor date and matched observation).
    """
    if sat.empty:
        return anchor

    tol = pd.Timedelta(days=tol_days)
    tol_ns = np.timedelta64(int(tol.total_seconds() * 1e9), "ns")
    result_chunks = []

    sat_by_station = {sid: g.sort_values("date")
                      for sid, g in sat.groupby("station_id", sort=False)}

    for sid, grp in anchor.groupby("station_id", sort=False):
        sat_grp = sat_by_station.get(sid)

        if sat_grp is None or sat_grp.empty:
            grp = grp.copy()
            grp[f"n_sat_obs_{sensor}"]      = 0
            grp[f"sat_days_offset_{sensor}"] = np.nan
            for w in MATCH_WINDOWS:
                grp[f"sat_match_{w}d_{sensor}"] = False
            result_chunks.append(grp)
            continue

        grp_sorted = grp.sort_values("date").copy()

        # Count obs within ±tol_days per anchor date (vectorized broadcast)
        anc_dates = grp_sorted["date"].values.astype("datetime64[ns]")
        sat_dates = sat_grp["date"].values.astype("datetime64[ns]")
        delta = np.abs(anc_dates[:, None] - sat_dates[None, :])
        grp_sorted[f"n_sat_obs_{sensor}"] = (delta <= tol_ns).sum(axis=1)

        # Rename satellite date to a temp column so we can compute the offset after merge
        sat_for_merge = (
            sat_grp
            .rename(columns={"date": f"_sat_date_{sensor}"})
            .drop(columns=["station_id"])
        )

        merged = pd.merge_asof(
            grp_sorted,
            sat_for_merge,
            left_on="date",
            right_on=f"_sat_date_{sensor}",
            direction="nearest",
            tolerance=tol,
        )

        merged[f"sat_days_offset_{sensor}"] = (
            (merged["date"] - merged[f"_sat_date_{sensor}"]).dt.days.abs()
        )
        merged = merged.drop(columns=[f"_sat_date_{sensor}"])
        for w in MATCH_WINDOWS:
            merged[f"sat_match_{w}d_{sensor}"] = merged[f"sat_days_offset_{sensor}"] <= w
        result_chunks.append(merged)

    if not result_chunks:
        return anchor

    return pd.concat(result_chunks, ignore_index=True)


# ── quality summary ───────────────────────────────────────────────────────────

def _compute_quality_summary(df: pd.DataFrame) -> pd.Series:
    """
    Row-level data quality score (0=complete, 1=minor gaps, 2=major gaps, 3=critical).
      0: ERA5 present AND ≥1 satellite match
      1: ERA5 present, no satellite match
      2: ERA5 missing, satellite present
      3: ERA5 missing, no satellite match
    """
    era5_col = next((c for c in df.columns if c.startswith("era5_t2m")), None)
    era5_ok = df[era5_col].notna() if era5_col else pd.Series(False, index=df.index)

    # Any satellite reflectance column present
    sat_rrs_cols = [c for c in df.columns
                    if any(c.startswith(f"{s}_rrs") or c.startswith(f"{s}_Rrs")
                           for s in SENSORS)]
    sat_count_cols = [f"n_sat_obs_{s}" for s in SENSORS if f"n_sat_obs_{s}" in df.columns]

    if sat_count_cols:
        sat_ok = df[sat_count_cols].gt(0).any(axis=1)
    elif sat_rrs_cols:
        sat_ok = df[sat_rrs_cols].notna().any(axis=1)
    else:
        sat_ok = pd.Series(False, index=df.index)

    score = pd.Series(0, index=df.index, dtype=np.int8)
    score[~era5_ok & sat_ok]  = 2
    score[~era5_ok & ~sat_ok] = 3
    score[era5_ok & ~sat_ok]  = 1
    # 0 already set for era5_ok & sat_ok
    return score


# ── year-level assembly ───────────────────────────────────────────────────────

def build_year(year: int, atlas: pd.DataFrame, country: str,
               derived_wq: pd.DataFrame = None) -> pd.DataFrame:
    anchor = _load_chemistry(year, country)
    src = COUNTRY_CONFIG[country]["source_wq"].upper()
    if anchor.empty:
        logger.warning(f"  {year}: no {src} chemistry — skipping")
        return pd.DataFrame()

    logger.info(f"  {year}: {len(anchor):,} WQ samples (anchor)")
    anchor_stations = frozenset(anchor["station_id"].unique())

    era5 = _load_era5(year, country, anchor_stations)
    if not era5.empty:
        anchor = anchor.merge(era5, on=["station_id", "date"], how="left")
        era5_col = next((c for c in anchor.columns if c.startswith("era5_t2m")), None)
        if era5_col:
            n_era5 = anchor[era5_col].notna().sum()
            logger.info(f"  {year}: ERA5 joined — {n_era5:,} matches")

    mesan = _load_mesan(year, country)
    if not mesan.empty:
        anchor = anchor.merge(mesan, on=["station_id", "date"], how="left")
        logger.info(f"  {year}: MESAN joined")

    if country == "FI":
        fmi = _load_fmi_gridded(year)
        if not fmi.empty:
            anchor = anchor.merge(fmi, on=["station_id", "date"], how="left")
            n_fmi = anchor["fmi_air_temp_c"].notna().sum() if "fmi_air_temp_c" in anchor.columns else 0
            logger.info(f"  {year}: FMI gridded joined — {n_fmi:,} matches")

    for sensor in SENSORS:
        sat = _load_satellite_sensor(sensor, year, country, anchor_stations)
        if sat.empty:
            logger.info(f"  {year}: {sensor} — no data available")
            continue
        anchor = _merge_satellite(anchor, sat, sensor, SATELLITE_TOLERANCE_DAYS)
        n_col = f"n_sat_obs_{sensor}"
        if n_col in anchor.columns:
            n_matched = (anchor[n_col] > 0).sum()
            logger.info(f"  {year}: {sensor} — {n_matched:,}/{len(anchor):,} within ±{SATELLITE_TOLERANCE_DAYS}d")

    if not atlas.empty:
        anchor = anchor.merge(atlas, on="station_id", how="left")

    if derived_wq is not None and not derived_wq.empty:
        year_slice = derived_wq[derived_wq["year"] == year].drop(columns="year")
        anchor = anchor.merge(year_slice, on="station_id", how="left")
        n_derived = anchor[[c for c in anchor.columns if c.startswith("derived_")]
                           ].notna().any(axis=1).sum()
        logger.info(f"  {year}: derived WQ indices joined — {n_derived:,} rows with coverage")

    anchor["quality_summary"] = _compute_quality_summary(anchor)
    return anchor


# ── main ──────────────────────────────────────────────────────────────────────

def run(start_year: int = 2000, end_year: int = 2025, country: str = "SE",
        force: bool = False) -> None:
    if country not in COUNTRY_CONFIG:
        raise ValueError(f"Unknown country '{country}'. Choose from: {list(COUNTRY_CONFIG)}")

    interim     = Path(f"data/interim/{country}")
    feature_dir = interim / "feature_table"
    feature_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Building feature table for {country}")
    logger.info("Loading HydroATLAS static covariates")
    atlas = _load_hydroatlas(country)

    logger.info("Loading derived WQ indices (TSI, N:P ratio, etc.)")
    derived_wq = _load_derived_wq(country)

    for year in range(start_year, end_year + 1):
        out_path = feature_dir / f"feature_table_{country}_{year}.parquet"
        if out_path.exists() and not force:
            logger.info(f"  {year}: already exists, skipping (use --force to regenerate)")
            continue

        logger.info(f"\n{'─'*50}")
        logger.info(f"  Year {year}")
        df = build_year(year, atlas, country, derived_wq)
        if df.empty:
            continue

        df.to_parquet(out_path, index=False)
        logger.info(f"  {year}: wrote {len(df):,} rows, {len(df.columns)} cols → {out_path.name}")


def main():
    parser = argparse.ArgumentParser(description="Build analysis-ready WQ feature table")
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--end-year",   type=int, default=2025)
    parser.add_argument("--country",    type=str, default="SE",
                        choices=list(COUNTRY_CONFIG),
                        help="Country code (default: SE)")
    parser.add_argument("--force",      action="store_true",
                        help="Overwrite existing parquets")
    args = parser.parse_args()
    run(args.start_year, args.end_year, args.country, args.force)


if __name__ == "__main__":
    main()
