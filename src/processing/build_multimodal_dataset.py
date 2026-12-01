#!/usr/bin/env python3
"""
SHARED-STEP-2 — Build the multimodal aligned dataset.

For every WQ sample in the Sweden feature table (station_id, date, WQ targets),
locates the corresponding ERA5 12×12×9 spatial patch in the HDF5 archive and
writes everything to a structured ML-ready output.

This is the bridge between:
  - The tabular feature table  (one row per in-situ WQ measurement)
  - The ERA5 patch archive     (12×12 catchment-scale meteorology around each station)

Inputs:
  data/interim/SE/feature_table/feature_table_SE_YYYY.parquet  ← build_feature_table.py
  data/processed/patches_hdf5/era5_wq_{country}.h5     ← consolidate_patches.py
  data/raw/hydroatlas/hydroatlas_station_covariates_SE.parquet
  data/raw/smhi_hydrography/drainage_basins_4258.parquet

Outputs (data/processed/nordic_multimodal_dataset/):
  metadata.parquet      — one row per sample: station_id, date, WQ targets,
                          tabular features, fold_key, split (train/val/test)
  patches.zarr          — (n_samples, 12, 12, 9) float32  ERA5 patch tensors
  masks.zarr            — (n_samples, 12, 12)    uint8    validity masks
  channel_index.json    — ERA5 channel labels [{index, name, description}]
  split_index.parquet   — sample_id → split, temporal_split, lat_split

Spatial split strategy (prevents data leakage):
  Lake stations  (Hylak_id not null): fold key = Hylak_id (HydroLAKES ID)
  River/other stations:               fold key = SMHI drainage basin (111 Swedish basins)
                                       fallback: 1° lat/lon grid cell if spatial join fails
  80 % train / 10 % val / 10 % test — assigned by fold key (not sample)

Additional split indices in split_index.parquet:
  temporal_split — 2000-2020 = "train", 2021-2025 = "test" (tests temporal generalisation)
  lat_split      — <61°N = "south", ≥61°N = "north"        (tests latitudinal generalisation)

Framing note: ERA5 12×12 patches provide catchment-scale meteorological context; they
  capture spatial patterns in precipitation and temperature forcing rather than lake-
  surface optical or SAR signals. Frame as "spatiotemporal dataset with meteorological
  context" rather than "multimodal image fusion"; GEE satellite patches are planned v2.

Usage:
    python -m src.processing.build_multimodal_dataset
    python -m src.processing.build_multimodal_dataset --start-year 2010 --end-year 2020
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import zarr
from numcodecs import Blosc as BloscCompressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import COUNTRY_CONFIG

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

HDF5_DIR    = Path("data/processed/patches_hdf5")


def _write_retry(store, s0: int, s1: int, data, attempts: int = 6):
    """Assign a slice into a zarr store, retrying transient Windows lock errors.

    zarr writes each chunk to a .partial file and os.replace()s it into place.
    On Windows a scanner or indexer holding a brief handle on the new file makes
    that rename fail with PermissionError (WinError 5), which would otherwise
    abandon an hour-long build over a lock that clears in milliseconds.
    """
    for attempt in range(attempts):
        try:
            store[s0:s1] = data
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.25 * (2 ** attempt))


def _hdf5_paths(countries: list) -> dict:
    """{country: patch archive} — one archive per country.

    consolidate_patches.py writes era5_wq_se.h5 / era5_wq_fi.h5; the older
    un-suffixed era5_wq.h5 is accepted as a fallback.

    Resolving per country matters: SE and FI use independent station_id
    namespaces, so a single archive cannot serve both. Picking one archive for
    a multi-country build silently dropped the other country's rows, and any id
    that collided across the two would have taken the wrong country's patches.
    """
    paths, missing = {}, []
    for c in countries:
        for cand in (HDF5_DIR / f"era5_wq_{c.lower()}.h5", HDF5_DIR / "era5_wq.h5"):
            if cand.exists():
                paths[c] = cand
                break
        else:
            missing.append(c)
    if missing:
        raise FileNotFoundError(
            f"No ERA5 patch archive in {HDF5_DIR} for {missing} — expected "
            f"era5_wq_{{country}}.h5. Run: python -m src.patches.consolidate_patches "
            f"--sensor era5_wq --country {missing[0]}")
    return paths
BASINS_PATH = Path("data/raw/smhi_hydrography/drainage_basins_4258.parquet")
_DATASET_BASE = Path("data/processed/nordic_multimodal_dataset")

WQ_TARGETS  = ["tp_ug_l", "tn_ug_l", "chla_ug_l", "colour_mg_pt_l",
               "secchi_m", "turbidity_fnu", "ph", "do_mg_l", "toc_mg_l"]

ERA5_CHANNEL_DESC = {
    "t2m":  "2m air temperature (°C)",
    "tp":   "Total precipitation (mm day⁻¹)",
    "u10":  "10m eastward wind (m s⁻¹)",
    "v10":  "10m northward wind (m s⁻¹)",
    "ssrd": "Surface solar radiation downward (J m⁻²)",
    "d2m":  "2m dewpoint temperature (°C)",
    "sp":   "Surface pressure (Pa)",
    "sro":  "Surface runoff (m)",
    "ro":   "Runoff (m)",
}

# Per-channel normalization applied when writing to zarr.
# (offset, scale) → stored = (raw - offset) / scale  → roughly [-3, 3].
# None = channel overflows float16 (sp ~100 kPa, ssrd ~30 MJ m⁻²) → zeroed out.
ERA5_CHANNEL_NORM = {
    "t2m":  (0.0,    20.0),   # °C,      range ≈ -30..+30
    "tp":   (0.0,    10.0),   # mm day⁻¹, range ≈ 0..100
    "u10":  (0.0,    5.0),    # m s⁻¹
    "v10":  (0.0,    5.0),    # m s⁻¹
    # ssrd and sp were previously None — read as "corrupted" and zeroed. Only
    # ssrd was ever actually damaged, and only by float16 storage (max 1.8e7 vs
    # float16's 65,504); sp peaks at ~1050 and always fitted. Both are usable
    # from a float32 archive.
    "ssrd": (0.0,    5.0e6),  # J m⁻², range ≈ 1e4..1.8e7
    "d2m":  (0.0,    20.0),   # °C
    "sp":   (1000.0, 30.0),   # hPa,     range ≈ 909..1050
    "sro":  (0.0,    0.001),  # m
    "ro":   (0.0,    0.002),  # m
}


# ── SMHI drainage basin spatial join ─────────────────────────────────────────

def _assign_smhi_basins(stations_df: pd.DataFrame) -> dict:
    """
    Return {station_id: basin_idx} by joining station points to 111 SMHI drainage
    basin polygons. Falls back to empty dict if geopandas or basin file unavailable.
    """
    if not BASINS_PATH.exists():
        logger.warning("SMHI basin file not found — river fold keys will use 1° grid")
        return {}
    try:
        import geopandas as gpd
        from shapely.wkb import loads as wkb_loads

        basin_df = pd.read_parquet(BASINS_PATH)
        geoms = [
            wkb_loads(bytes(g)) if isinstance(g, (bytes, bytearray, memoryview)) else None
            for g in basin_df["geometry"]
        ]
        basins = gpd.GeoDataFrame(basin_df, geometry=geoms, crs="EPSG:4258")
        basins["basin_idx"] = range(len(basins))

        pts = gpd.GeoDataFrame(
            stations_df[["station_id"]],
            geometry=gpd.points_from_xy(
                stations_df["longitude"], stations_df["latitude"]
            ),
            crs="EPSG:4258",
        )
        joined = gpd.sjoin(pts, basins[["basin_idx", "geometry"]], how="left", predicate="within")
        result = joined.set_index("station_id")["basin_idx"].dropna().astype(int).to_dict()
        logger.info(f"  SMHI basin join: {len(result):,} / {len(stations_df):,} stations assigned")
        return result
    except Exception as exc:
        logger.warning(f"SMHI basin join failed ({exc}) — river fold keys will use 1° grid")
        return {}


# ── Spatial split ─────────────────────────────────────────────────────────────

def _build_fold_keys(meta: pd.DataFrame, atlas: pd.DataFrame,
                     basin_lookup: dict) -> pd.Series:
    """
    Assign a spatial fold key to each sample.
    - Lake stations: Hylak_id (all obs from same lake stay in same fold)
    - River/other:   SMHI drainage basin index (111 Swedish basins)
                     fallback: 1° lat/lon grid cell
    """
    # lat/lon already in meta (from feature table); pull only fold-key cols from atlas
    df = meta[["station_id", "latitude", "longitude"]].drop_duplicates("station_id").merge(
        atlas[["station_id", "hydro_source", "Hylak_id"]].drop_duplicates("station_id"),
        on="station_id", how="left",
    )

    def _fold(row):
        if pd.notna(row.get("Hylak_id")):
            return f"lake_{int(row['Hylak_id'])}"
        bid = basin_lookup.get(str(row["station_id"]))
        if bid is not None:
            return f"smhi_basin_{int(bid)}"
        # Fallback: 1° lat/lon grid cell (more conservative than 0.5°)
        lat = round(float(row.get("latitude", 0) or 0))
        lon = round(float(row.get("longitude", 0) or 0))
        return f"grid_{lat:.0f}_{lon:.0f}"

    df["fold_key"] = df.apply(_fold, axis=1)
    return meta["station_id"].map(df.set_index("station_id")["fold_key"])


def _assign_splits(fold_keys: pd.Series,
                   train_frac=0.80, val_frac=0.10, seed=42) -> pd.Series:
    """
    Assign train/val/test splits by fold key (not sample) to prevent leakage.
    """
    unique_folds = np.array(sorted(fold_keys.dropna().unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_folds)

    n = len(unique_folds)
    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)

    fold_split = {}
    for i, f in enumerate(unique_folds):
        if i < n_train:
            fold_split[f] = "train"
        elif i < n_train + n_val:
            fold_split[f] = "val"
        else:
            fold_split[f] = "test"

    return fold_keys.map(fold_split).fillna("train")


# ── Loaders ───────────────────────────────────────────────────────────────────

def _load_feature_tables(start_year: int, end_year: int,
                          countries: list) -> pd.DataFrame:
    frames = []
    for country in countries:
        feature_dir = Path(f"data/interim/{country}/feature_table")
        for yr in range(start_year, end_year + 1):
            p = feature_dir / f"feature_table_{country}_{yr}.parquet"
            if p.exists():
                df_yr = pd.read_parquet(p)
                df_yr["country"] = country
                frames.append(df_yr)
            else:
                logger.warning(f"  feature_table_{country}_{yr}.parquet not found — skipping")
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["station_id"] = df["station_id"].astype(str)
    return df


def _load_station_coords(countries: list) -> pd.DataFrame:
    """(country, station_id) -> latitude, longitude, from each country's own
    measured-station list.

    SE's feature table happens to carry latitude/longitude (inherited from SLU
    MVM chemistry rows), but FI's does not (SYKE chemistry has no such
    columns), and HydroATLAS carries coordinates for neither country. This is
    the one source both countries have. SE and FI station_id namespaces
    collide by accident (524 shared ids, a median 491 km apart), so
    coordinates are always merged on (country, station_id) — never on
    station_id alone.
    """
    frames = []
    for country in countries:
        cfg = COUNTRY_CONFIG[country]
        csv_path = Path(f"data/raw/{cfg['source_wq']}/"
                        f"{cfg['source_wq']}_measured_station_ids.csv")
        if not csv_path.exists():
            logger.warning(f"{csv_path} not found — {country} stations will "
                           f"fall back to the grid-cell fold key")
            continue
        df = pd.read_csv(csv_path, usecols=["station_id", "latitude", "longitude"])
        df["station_id"] = df["station_id"].astype(str)
        df["country"] = country
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["country", "station_id", "latitude", "longitude"])
    return pd.concat(frames, ignore_index=True)


def _load_atlas(countries: list) -> pd.DataFrame:
    frames = []
    for country in countries:
        atlas_path = Path(f"data/raw/hydroatlas/hydroatlas_station_covariates_{country}.parquet")
        if not atlas_path.exists():
            logger.warning(f"HydroATLAS not found for {country} — spatial split will use grid cells only")
            continue
        df = pd.read_parquet(atlas_path, columns=["station_id", "hydro_source", "Hylak_id"])
        df["station_id"] = df["station_id"].astype(str)
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["station_id", "hydro_source", "Hylak_id"])
    return pd.concat(frames, ignore_index=True).drop_duplicates("station_id")


# ── Core assembly ─────────────────────────────────────────────────────────────

def build(start_year: int, end_year: int, force: bool = False,
          countries: list = None, out_base: Path = None) -> None:
    if countries is None:
        countries = ["SE"]
    for c in countries:
        if c not in COUNTRY_CONFIG:
            raise ValueError(f"Unknown country '{c}'. Choose from: {list(COUNTRY_CONFIG)}")

    base = Path(out_base) if out_base else _DATASET_BASE
    out_dir = base / "_".join(sorted(countries))
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_path = out_dir / "metadata.parquet"
    if meta_path.exists() and not force:
        logger.info("metadata.parquet already exists — use --force to rebuild")
        return

    # ── 1. Load feature tables ──
    logger.info(f"Loading feature tables {start_year}–{end_year} for countries: {countries}")
    ft = _load_feature_tables(start_year, end_year, countries)
    if ft.empty:
        logger.error("No feature tables found — run build_feature_table.py first")
        return
    logger.info(f"  {len(ft):,} WQ samples across {ft['station_id'].nunique():,} stations")

    # ── 2. Build HDF5 lookup indices (one archive per country) ──
    hdf5_paths = _hdf5_paths(countries)
    logger.info("Building HDF5 lookup indices from "
                + ", ".join(f"{c}:{p.name}" for c, p in hdf5_paths.items()))

    station_to_idx, date_to_idx, channels = {}, None, None
    for c, path in hdf5_paths.items():
        with h5py.File(path, "r") as f:
            h5_stations = f["station_ids"][:].astype(str)
            h5_dates    = f["dates"][:].astype(str)
            ch          = f["channels"][:].astype(str)
        # Keyed on (country, station_id): SE and FI ids overlap by accident and
        # must never resolve into each other's archive.
        station_to_idx.update({(c, s): i for i, s in enumerate(h5_stations)})
        d_idx = {d: i for i, d in enumerate(h5_dates)}
        if date_to_idx is None:
            date_to_idx, channels = d_idx, ch
        elif not np.array_equal(ch, channels):
            raise ValueError(f"{path.name} has different channels than the other archives")
        else:
            date_to_idx = {d: i for i, d in d_idx.items() if date_to_idx.get(d) == i} or d_idx
        logger.info(f"  {c}: {len(h5_stations):,} stations · {len(h5_dates):,} dates")

    n_channels = len(channels)

    # ── 3. Filter samples to those in HDF5 ──
    keys = list(zip(ft["country"], ft["station_id"]))
    ft = ft[[k in station_to_idx for k in keys]].copy()
    ft = ft[ft["date"].isin(date_to_idx)].copy()
    # Sort by (country, station_id) so each station's samples are contiguous —
    # enables slice writes to zarr.
    ft = ft.sort_values(["country", "station_id", "date"]).reset_index(drop=True)
    ft["sample_id"] = ft.index
    logger.info(f"  {len(ft):,} samples have matching ERA5 patches")
    for c in countries:
        logger.info(f"    {c}: {int((ft['country'] == c).sum()):,}")

    if ft.empty:
        logger.error("No samples matched — check station_ids and dates align with HDF5")
        return

    # ── 4. Spatial fold keys + train/val/test split ──
    logger.info("Assigning spatial fold keys and train/val/test splits")
    atlas = _load_atlas(countries)

    # lat/lon: SE's feature table already carries these (from SLU MVM chemistry);
    # FI's does not, so fill in from each country's measured-station list, scoped
    # by (country, station_id) so the two id namespaces can never cross.
    if "latitude" not in ft.columns or "longitude" not in ft.columns:
        coords = _load_station_coords(countries)
        ft_with_coords = ft.merge(coords, on=["country", "station_id"], how="left")
    else:
        needs_coords = ft["latitude"].isna() | ft["longitude"].isna()
        if needs_coords.any():
            fill = _load_station_coords(countries).set_index(["country", "station_id"])
            idx = pd.MultiIndex.from_arrays([ft["country"], ft["station_id"]])
            ft = ft.copy()
            ft.loc[needs_coords, "latitude"] = idx[needs_coords].map(fill["latitude"])
            ft.loc[needs_coords, "longitude"] = idx[needs_coords].map(fill["longitude"])
        ft_with_coords = ft

    # atlas adds Hylak_id + hydro_source
    ft_with_coords = ft_with_coords.merge(
        atlas[["station_id", "Hylak_id", "hydro_source"]].drop_duplicates("station_id"),
        on="station_id", how="left",
    )

    # SMHI drainage basin spatial join for river stations
    stations_for_basin = ft_with_coords[["station_id", "latitude", "longitude"]].dropna().drop_duplicates("station_id")
    basin_lookup = _assign_smhi_basins(stations_for_basin)

    ft["fold_key"] = _build_fold_keys(ft_with_coords, atlas, basin_lookup)
    ft["split"]    = _assign_splits(ft["fold_key"])

    split_counts = ft["split"].value_counts().to_dict()
    logger.info(f"  Spatial split: {split_counts}")

    # ── 5. Temporal and latitudinal split indices ──
    ft["date_dt"] = pd.to_datetime(ft["date"])
    ft["temporal_split"] = ft["date_dt"].dt.year.apply(
        lambda y: "train" if y <= 2020 else "test"
    )

    lat_col = "latitude" if "latitude" in ft_with_coords.columns else None
    if lat_col:
        ft = ft.merge(
            ft_with_coords[["station_id", "latitude"]].drop_duplicates("station_id"),
            on="station_id", how="left", suffixes=("", "_geo"),
        )
        lat_series = ft.get("latitude_geo", ft.get("latitude"))
        ft["lat_split"] = lat_series.apply(
            lambda v: "south" if pd.notna(v) and float(v) < 61.0 else "north"
        )
        # Drop temporary geo lat if added
        ft = ft.drop(columns=["latitude_geo"], errors="ignore")
    else:
        ft["lat_split"] = "unknown"

    ft = ft.drop(columns=["date_dt"])

    logger.info(f"  Temporal split train/test: {ft['temporal_split'].value_counts().to_dict()}")
    logger.info(f"  Lat split south/north:     {ft['lat_split'].value_counts().to_dict()}")

    # ── 6. Write channel index ──
    channel_index = []
    for i, c in enumerate(channels):
        ch = str(c)
        norm = ERA5_CHANNEL_NORM.get(ch)
        entry = {
            "index": i, "name": ch,
            "description": ERA5_CHANNEL_DESC.get(ch, ""),
            "norm_offset": norm[0] if norm else None,
            "norm_scale":  norm[1] if norm else None,
            # Missing norm constants no longer imply damage; a float16 archive
            # is detected below and flagged from the data itself.
            "corrupted":   norm is None,
        }
        channel_index.append(entry)
    (out_dir / "channel_index.json").write_text(
        json.dumps(channel_index, indent=2), encoding="utf-8"
    )

    # ── 7. Create zarr stores ──
    n_samples = len(ft)
    logger.info(f"Creating zarr stores: {n_samples:,} samples × (12, 12, {n_channels})")

    # zarr_format=2 is pinned deliberately: the published stores are v2 (chunk
    # keys "0.0.0"), every reader downstream expects that layout, and zarr 3.x
    # rejects the `compressor=` argument for v3 arrays.
    _blosc = BloscCompressor(cname="zstd", clevel=3)
    patches_store = zarr.open(
        str(out_dir / "patches.zarr"), mode="w",
        shape=(n_samples, 12, 12, n_channels),
        chunks=(512, 12, 12, n_channels),
        dtype="float32",
        compressor=_blosc,
        zarr_format=2,
    )
    masks_store = zarr.open(
        str(out_dir / "masks.zarr"), mode="w",
        shape=(n_samples, 12, 12),
        chunks=(512, 12, 12),
        dtype="uint8",
        compressor=_blosc,
        zarr_format=2,
    )

    # ── 8. Extract patches station by station ──
    logger.info("Extracting ERA5 patches from HDF5")
    n_written = 0

    for _country, _ft_c in ft.groupby("country", sort=False):
      with h5py.File(hdf5_paths[_country], "r") as f:
        h5_patch = f["patch"]   # (n_stations, n_dates, 12, 12, 9)  float16
        h5_mask  = f["mask"]    # (n_stations, n_dates, 12, 12)     uint8

        for station_id, grp in _ft_c.groupby("station_id", sort=False):
            st_idx = station_to_idx.get((_country, station_id))
            if st_idx is None:
                continue

            sample_ids  = grp["sample_id"].values   # contiguous after sort above
            date_strs   = grp["date"].values
            date_idxs   = np.array([date_to_idx[d] for d in date_strs])

            # HDF5 requires strictly increasing unique indices
            unique_idxs, inverse = np.unique(date_idxs, return_inverse=True)
            patch_data = h5_patch[st_idx, unique_idxs, :, :, :].astype("float32")[inverse]
            mask_data  = h5_mask[st_idx,  unique_idxs, :, :][inverse]

            # Per-channel normalization: (raw - offset) / scale → ~[-3, 3].
            # A channel is zeroed only when it has no norm constants; genuine
            # float16 inf (legacy archives) is caught by the isfinite guard
            # below and becomes 0 per element rather than killing the channel.
            for ci, ch_entry in enumerate(channel_index):
                if ch_entry["corrupted"]:
                    patch_data[:, :, :, ci] = 0.0
                else:
                    raw = patch_data[:, :, :, ci]
                    normed = (raw - ch_entry["norm_offset"]) / ch_entry["norm_scale"]
                    patch_data[:, :, :, ci] = np.where(
                        np.isfinite(normed), normed, 0.0
                    ).astype("float32")

            # Use contiguous slice writes — avoids zarr v3 fancy-indexing async bugs
            s0, s1 = int(sample_ids[0]), int(sample_ids[-1]) + 1
            _write_retry(patches_store, s0, s1, patch_data)
            _write_retry(masks_store,   s0, s1, mask_data)
            n_written += len(sample_ids)

        if n_written % 5000 < len(grp):
            logger.info(f"  {n_written:,} / {n_samples:,} patches written")

    logger.info(f"  Done — {n_written:,} patches written")

    # ── 9. Write metadata and split index ──
    # "country" matters once station_ids can collide across countries in a
    # combined build (SE and FI share 524 ids by accident, a median 491 km
    # apart) — without it, downstream joins keyed on station_id alone cannot
    # tell which country's row they matched.
    meta_cols = (["sample_id", "station_id", "country", "date", "fold_key", "split",
                  "temporal_split", "lat_split"]
                 + [c for c in WQ_TARGETS if c in ft.columns]
                 + ["pre_wfd_method", "quality_summary"]
                 + [c for c in ft.columns if c.startswith("era5_")]
                 + [c for c in ft.columns if c.startswith("mesan_")])
    meta_cols = [c for c in meta_cols if c in ft.columns]
    meta_cols = list(dict.fromkeys(meta_cols))  # deduplicate, preserve order

    ft[meta_cols].to_parquet(out_dir / "metadata.parquet", index=False)
    logger.info(f"Saved → {out_dir / 'metadata.parquet'}")

    ft[["sample_id", "fold_key", "split", "temporal_split", "lat_split"]].to_parquet(
        out_dir / "split_index.parquet", index=False
    )
    logger.info(f"Saved → {out_dir / 'split_index.parquet'}")

    logger.info(f"\n{'='*50}")
    logger.info(f"Multimodal dataset complete:")
    logger.info(f"  Samples    : {n_samples:,}")
    logger.info(f"  Patch dim  : (n_samples, 12, 12, {n_channels})  float32")
    logger.info(f"  Channels   : {list(channels)}")
    logger.info(f"  Spatial    : {split_counts}")
    logger.info(f"  Temporal   : {ft['temporal_split'].value_counts().to_dict()}")
    logger.info(f"  Latitudinal: {ft['lat_split'].value_counts().to_dict()}")
    logger.info(f"  Output     : {out_dir}/")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Build multimodal ERA5-patch + WQ dataset (single or multi-country)")
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--end-year",   type=int, default=2025)
    parser.add_argument("--countries",  type=str, default="SE",
                        help="Comma-separated country codes, e.g. 'SE' or 'SE,FI'")
    parser.add_argument("--force",      action="store_true",
                        help="Overwrite existing output")
    parser.add_argument("--out-base",   type=str, default=None,
                        help="Override output base dir (default: "
                             "data/processed/nordic_multimodal_dataset). Use "
                             "e.g. D:/nordic_multimodal_dataset when the "
                             "default drive is low on space.")
    args = parser.parse_args()
    countries = [c.strip().upper() for c in args.countries.split(",")]
    build(args.start_year, args.end_year, force=args.force, countries=countries,
          out_base=args.out_base)


if __name__ == "__main__":
    main()
