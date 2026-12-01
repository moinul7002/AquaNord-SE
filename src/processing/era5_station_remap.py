#!/usr/bin/env python3
"""
SW-STEP-6b / FI-STEP-6b — Rebuild the ERA5 extraction on a grid-cell key.

Why this step exists
--------------------
`fetch_era5.load_stations()` builds its extraction list by concatenating the
station CSVs and then calling `drop_duplicates(subset=["lat_r", "lon_r"])` —
one representative station per ~0.1 deg ERA5-Land grid cell. Two problems follow
from keying the *output* by that representative's station_id:

  1. Coverage loss. Every station that shares a grid cell with the retained
     representative is absent from the ERA5 parquet entirely, so it silently
     gets no ERA5 features at join time. For SE only 5,891 of 34,103 stations
     survive, which drops ~2/3 of the WQ anchor rows.

  2. Cross-network id collisions. SMHI HydroObs and SLU MVM use independent
     station_id namespaces, and 524 ids appear in both files — a median of
     491 km apart. 122 of them survive the dedup twice (once per grid cell),
     so `df_land.merge(df_sl, on=["station_id", "date"])` produces a 2x2
     cross product: 4 rows per station-day carrying two *different* cells'
     weather, hundreds of km apart.

Both are artefacts of the station key. The extraction itself is per grid cell
and is fine, so this module re-keys the existing parquets by cell_id instead of
re-downloading anything from CDS:

  - Unambiguous representatives are relabelled with their cell_id.
  - Collision representatives carry two cells' series interleaved as a cross
     product. The two land tuples (and the two cloud values) are separated per
     date and assigned to their cells by matching against the nearest
     unambiguous cell: for two values and two references, assigning the larger
     value to the larger reference provably minimises total absolute error.
     Cells recovered this way are flagged `cell_ambiguous = True`.

Output: data/processed/era5/{COUNTRY}/cells/era5_{prefix}_{year}_cells.parquet
        columns: cell_id, date, <era5 vars...>, cell_ambiguous

`build_feature_table._load_era5()` prefers these files and expands them to every
station in the cell, which is what restores the coverage.

Usage:
    python -m src.processing.era5_station_remap
    python -m src.processing.era5_station_remap --country FI
    python -m src.processing.era5_station_remap --start-year 2000 --end-year 2010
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

# Must match fetch_era5.NORDIC_BBOX and its rounding, or the replayed cell list
# will not line up with what was actually extracted.
NORDIC_BBOX = [71, 10, 55, 32]   # [N, W, S, E]
CELL_DECIMALS = 1

# Station CSVs, in the same order fetch_era5.load_stations() concatenates them —
# the order decides which station represents a shared cell.
STATION_CSVS = {
    "SE": [RAW / "hydroobs" / "smhi_hydroobs_stations.csv",
           RAW / "slu_mvm"  / "slu_mvm_stations.csv"],
    "FI": [RAW / "syke" / "syke_stations.csv"],
}

LAND_VARS = ["t2m_mean_c", "t2m_min_c", "t2m_max_c", "tp_mm", "sde_m", "lmlt_c"]
SL_VARS   = ["tcc_frac"]


# ── cell geometry ─────────────────────────────────────────────────────────────

def _cell_id(lat: pd.Series, lon: pd.Series) -> pd.Series:
    return (lat.round(CELL_DECIMALS).astype(str) + "_" +
            lon.round(CELL_DECIMALS).astype(str))


def load_station_cells(country: str) -> pd.DataFrame:
    """Every station with its ERA5 grid cell. Columns: station_id, cell_id, source."""
    frames = []
    for p in STATION_CSVS[country]:
        if not p.exists():
            logger.warning(f"Station CSV not found: {p}")
            continue
        df = pd.read_csv(p, usecols=["station_id", "latitude", "longitude"])
        df["source"] = p.stem
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No station CSVs found for {country}")

    st = pd.concat(frames, ignore_index=True).dropna(subset=["latitude", "longitude"])
    st["station_id"] = st["station_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    st["cell_id"]    = _cell_id(st["latitude"], st["longitude"])
    return st


def load_extracted_cells(country: str) -> pd.DataFrame:
    """Replay fetch_era5's dedup to recover which cell each extracted row belongs to.

    Returns one row per extracted cell: cell_id, latitude, longitude, station_id
    (the representative whose id the parquet is keyed by), and `collision` —
    True when that representative id represents more than one cell.
    """
    st = load_station_cells(country)
    reps = st.drop_duplicates(subset=["cell_id"]).copy()

    n, w, s, e = NORDIC_BBOX
    reps = reps[(reps["latitude"] >= s) & (reps["latitude"] <= n) &
                (reps["longitude"] >= w) & (reps["longitude"] <= e)].reset_index(drop=True)

    dup = reps["station_id"].duplicated(keep=False)
    reps["collision"] = dup
    return reps[["cell_id", "latitude", "longitude", "station_id", "collision"]]


def _nearest_clean_cell(targets: pd.DataFrame, clean: pd.DataFrame) -> pd.Series:
    """For each target cell, the cell_id of the nearest unambiguous cell.

    Plate-carree distance with a cos(lat) correction is plenty here — we only
    need the closest cell out of a few thousand, not a geodesic.
    """
    tx = targets["longitude"].values * np.cos(np.radians(targets["latitude"].values))
    ty = targets["latitude"].values
    cx = clean["longitude"].values * np.cos(np.radians(clean["latitude"].values))
    cy = clean["latitude"].values

    idx = np.empty(len(targets), dtype=int)
    for i in range(len(targets)):
        idx[i] = np.argmin((cx - tx[i]) ** 2 + (cy - ty[i]) ** 2)
    return pd.Series(clean["cell_id"].values[idx], index=targets.index)


# ── collision unpicking ───────────────────────────────────────────────────────

def _resolve_collision(cells: pd.DataFrame, rows: pd.DataFrame,
                       clean_lookup: dict, value_cols: list) -> pd.DataFrame:
    """Split one collision id's cross-product rows back into its two cells.

    `rows` holds 4 records per date (2 land tuples x 2 cloud values). For each
    variable group the two distinct values per date are matched to the two
    cells by their nearest unambiguous neighbour: sorted-to-sorted assignment
    minimises the total absolute error for a 2x2 problem.
    """
    if len(cells) != 2:
        # Not the documented 2-cell case — fall back to averaging so the cells
        # at least carry a defined value rather than a silent cross product.
        agg = rows.groupby("date")[value_cols].mean().reset_index()
        out = []
        for cid in cells["cell_id"]:
            o = agg.copy(); o["cell_id"] = cid; out.append(o)
        return pd.concat(out, ignore_index=True)

    cell_a, cell_b = cells["cell_id"].iloc[0], cells["cell_id"].iloc[1]
    ref_a, ref_b   = cells["ref_cell"].iloc[0], cells["ref_cell"].iloc[1]

    frames = {cell_a: [], cell_b: []}

    for group, discriminator in ((LAND_VARS, "t2m_mean_c"), (SL_VARS, "tcc_frac")):
        group = [c for c in group if c in rows.columns]
        if not group:
            continue
        disc = discriminator if discriminator in group else group[0]

        # Two distinct tuples per date, ordered low -> high on the discriminator.
        vals = rows[["date"] + group].drop_duplicates().sort_values(["date", disc])
        rank = vals.groupby("date").cumcount()
        lo   = vals[rank == 0].set_index("date")
        hi   = vals[rank == 1].set_index("date")

        # References: the nearest unambiguous cell's series for each candidate.
        ra = clean_lookup.get(ref_a, {}).get(disc)
        rb = clean_lookup.get(ref_b, {}).get(disc)
        hi = hi.reindex(lo.index)

        if ra is None or rb is None:
            a_gets_hi = pd.Series(True, index=lo.index)
        else:
            # 2x2 assignment minimising |value - reference|. A NaN on either
            # side carries no information — ERA5-Land is land-only, so a cell
            # over water is legitimately all-NaN and must not be allowed to
            # capture the other cell's series — so those pairs cost nothing
            # and the decision falls to the defined one.
            ra, rb = ra.reindex(lo.index), rb.reindex(lo.index)
            cost = lambda x, r: (x - r).abs().fillna(0.0)
            a_gets_hi = (cost(hi[disc], ra) + cost(lo[disc], rb)
                         <= cost(lo[disc], ra) + cost(hi[disc], rb))
        for cell, gets_hi in ((cell_a, a_gets_hi), (cell_b, ~a_gets_hi)):
            picked = pd.DataFrame(
                np.where(gets_hi.values[:, None], hi.values, lo.values),
                index=lo.index, columns=group)
            frames[cell].append(picked)

    out = []
    for cid, parts in frames.items():
        if not parts:
            continue
        d = pd.concat(parts, axis=1).reset_index()
        d["cell_id"] = cid
        out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()



# ── consumer helpers ──────────────────────────────────────────────────────────

@lru_cache(maxsize=None)
def station_cell_map(country: str) -> pd.Series:
    """station_id -> cell_id, for reading cell-keyed ERA5 at station level.

    Where a station id appears in more than one source list the WQ source of
    record wins: that is the coordinate the chemistry anchor is keyed on, and
    the other entry is a different network's station that happens to share the
    id (SE: 524 such ids, a median 491 km apart).
    """
    st = load_station_cells(country)
    wq = COUNTRY_CONFIG[country]["source_wq"]
    st = st.assign(_pri=(~st["source"].str.startswith(wq)).astype(int))
    st = st.sort_values("_pri").drop_duplicates("station_id", keep="first")
    return st.set_index("station_id")["cell_id"]



def cell_coordinates(country: str) -> pd.DataFrame:
    """cell_id -> the grid cell's centre (latitude, longitude).

    Parsed straight from the cell_id, so these are true 0.1 deg grid centres
    rather than the coordinates of whichever station happened to represent the
    cell during extraction.
    """
    cells = load_extracted_cells(country)[["cell_id"]].drop_duplicates().reset_index(drop=True)
    parts = cells["cell_id"].str.rsplit("_", n=1, expand=True)
    cells["latitude"]  = parts[0].astype(float)
    cells["longitude"] = parts[1].astype(float)
    return cells


def add_cell_id(df: pd.DataFrame, country: str, station_col: str = "station_id",
                out_col: str = "cell_id") -> pd.DataFrame:
    """Attach each row's ERA5 grid cell, for joining against cell-keyed ERA5.

    Joining observations to ERA5 on the cell rather than expanding ERA5 out to
    every station keeps the ERA5 side at ~6k cells instead of ~19k stations,
    while still giving every station its cell's values.
    """
    out = df.copy()
    ids = out[station_col].astype(str).str.replace(r"\.0$", "", regex=True)
    out[out_col] = ids.map(station_cell_map(country))
    return out


def load_cell_series(country: str, columns: list = None,
                     years: range = None) -> pd.DataFrame:
    """Cell-keyed ERA5 across years: cell_id, date, <columns>."""
    prefix = COUNTRY_CONFIG[country]["era5_prefix"]
    cells_dir = PROCESSED / "era5" / country / "cells"
    paths = sorted(cells_dir.glob(f"era5_{prefix}_*_cells.parquet"))
    if years is not None:
        keep = {str(y) for y in years}
        paths = [p for p in paths if p.stem.split("_")[2] in keep]
    if not paths:
        return pd.DataFrame()

    cols = None if columns is None else ["cell_id", "date"] + list(columns)
    frames = []
    for p in paths:
        df = pd.read_parquet(p, columns=cols)
        df["date"] = pd.to_datetime(df["date"])
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def era5_station_series(country: str, columns: list,
                        stations=None, years: range = None) -> dict:
    """{station_id: DataFrame(index=date, columns=columns)}.

    Stations in the same ERA5 grid cell share one frame *object* rather than a
    copy, so the cost is one frame per cell (~6k for SE) no matter how many
    stations are asked for.
    """
    cells = load_cell_series(country, columns, years)
    if cells.empty:
        return {}

    by_cell = {cid: g.set_index("date")[list(columns)].astype("float32")
               for cid, g in cells.sort_values(["cell_id", "date"]).groupby("cell_id")}

    cmap = station_cell_map(country)
    if stations is not None:
        cmap = cmap[cmap.index.isin(set(stations))]
    return {sid: by_cell[cid] for sid, cid in cmap.items() if cid in by_cell}


# ── per-year rebuild ──────────────────────────────────────────────────────────

def remap_year(year: int, country: str, cells: pd.DataFrame,
               force: bool = False) -> pd.DataFrame:
    prefix = COUNTRY_CONFIG[country]["era5_prefix"]
    src = PROCESSED / "era5" / country / f"era5_{prefix}_{year}.parquet"
    out_dir = PROCESSED / "era5" / country / "cells"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"era5_{prefix}_{year}_cells.parquet"

    if out.exists() and not force:
        logger.info(f"  {year}: already remapped, skipping")
        return pd.read_parquet(out)
    if not src.exists():
        logger.warning(f"  {year}: no ERA5 parquet at {src} — skipped")
        return pd.DataFrame()

    df = pd.read_parquet(src)
    df["station_id"] = df["station_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    value_cols = [c for c in df.columns if c not in ("station_id", "date")]

    clean_cells = cells[~cells["collision"]]
    coll_cells  = cells[cells["collision"]]

    # ── unambiguous representatives: relabel station_id -> cell_id
    cell_of = clean_cells.set_index("station_id")["cell_id"]
    clean = df[df["station_id"].isin(cell_of.index)].copy()
    clean["cell_id"] = clean["station_id"].map(cell_of)
    clean = clean.drop(columns=["station_id"])
    dups = clean.duplicated(["cell_id", "date"]).sum()
    if dups:
        logger.warning(f"  {year}: {dups:,} unexpected duplicate cell-days averaged")
        clean = clean.groupby(["cell_id", "date"], as_index=False)[value_cols].mean()
    clean["cell_ambiguous"] = False

    # ── collision representatives: unpick the cross product
    resolved = []
    if not coll_cells.empty:
        lookup = {}
        for disc in ("t2m_mean_c", "tcc_frac"):
            if disc in clean.columns:
                for cid, s in clean.set_index("date").groupby("cell_id")[disc]:
                    lookup.setdefault(cid, {})[disc] = s

        coll = coll_cells.copy()
        coll["ref_cell"] = _nearest_clean_cell(coll, clean_cells)

        for sid, grp in coll.groupby("station_id"):
            rows = df[df["station_id"] == sid]
            if rows.empty:
                continue
            r = _resolve_collision(grp, rows, lookup, value_cols)
            if not r.empty:
                resolved.append(r)

    if resolved:
        res = pd.concat(resolved, ignore_index=True)
        res["cell_ambiguous"] = True
        result = pd.concat([clean, res], ignore_index=True)
    else:
        result = clean

    result = result.drop_duplicates(["cell_id", "date"], keep="first")
    result = result.sort_values(["cell_id", "date"]).reset_index(drop=True)
    cols = ["cell_id", "date"] + value_cols + ["cell_ambiguous"]
    result = result[[c for c in cols if c in result.columns]]
    result.to_parquet(out, index=False)

    n_amb = int(result["cell_ambiguous"].sum())
    logger.info(f"  {year}: {len(df):,} station-rows -> {len(result):,} cell-rows "
                f"across {result['cell_id'].nunique():,} cells "
                f"({n_amb:,} recovered from collisions)")
    return result


def run(start_year: int, end_year: int, country: str, force: bool) -> None:
    cells = load_extracted_cells(country)
    n_coll = int(cells["collision"].sum())
    logger.info(f"{country}: {len(cells):,} extracted grid cells "
                f"({n_coll:,} held by colliding station ids)")

    st = load_station_cells(country)
    covered = st["cell_id"].isin(set(cells["cell_id"])).sum()
    logger.info(f"{country}: {covered:,}/{len(st):,} station records fall in an extracted cell")

    for year in range(start_year, end_year + 1):
        remap_year(year, country, cells, force)


def main():
    ap = argparse.ArgumentParser(description="Re-key ERA5 extractions by grid cell")
    ap.add_argument("--country", default="SE", choices=["SE", "FI"])
    ap.add_argument("--start-year", type=int, default=2000)
    ap.add_argument("--end-year", type=int, default=2025)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    run(args.start_year, args.end_year, args.country, args.force)


if __name__ == "__main__":
    main()
