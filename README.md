# AquaNord-SE

AquaNord-SE is a large-scale, analysis-ready benchmark dataset covering **834,662 benchmark samples** from **18,743 monitoring stations** across Sweden over 26 years. It co-registers quality-approved in-situ water quality chemistry with five satellite sensors, ERA5-Land and MESAN reanalysis, and 72 HydroATLAS catchment attributes, and ships a gridded Water Quality Index (WQI) NetCDF at 5 km resolution.

Associated paper: *AquaNord-SE: A Large-Scale Longitudinal Multimodal Benchmark for Swedish Inland Water Quality*, CIKM '26. See [Citation](#citation).

---

## Status of published results

The files in `outputs/` and the model results reported in the CIKM '26 paper were produced with an earlier version of this code, in which spatial cross-validation did not keep each station in a single fold. Stations appeared in both training and test data, so the tabular spatial-CV scores are too high. The other result files come from the same earlier code and have not been re-verified.

The current code assigns every station to exactly one spatial fold. Results with it have not been regenerated yet, so do not compare your numbers with `outputs/` or the paper.

---

## Dataset

This code expects **version 2** of the dataset.

- Version 2 DOI: _to be added when published_
- Version 1: https://doi.org/10.23729/fd-b932bcb9-1705-379e-9f47-0c0af9cbaba9

| Component | License |
| --- | --- |
| Dataset | [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Code (`src/`, scripts) | [MIT License](LICENSE) |

### What is included in version 2

| Path in the dataset | Contents |
| --- | --- |
| `feature_table/feature_table_SE_{YYYY}.parquet` | Analysis-ready feature tables, 2000–2025 |
| `multimodal/metadata.parquet`, `split_index.parquet` | Benchmark samples and evaluation splits |
| `multimodal/patches.zarr`, `masks.zarr`, `channel_index.json` | ERA5-Land patches per sample |
| `mesan/station_mesan_{YYYY}.parquet` | MESAN variables at stations |
| `era5/patches/era5_wq_se.h5` | ERA5-Land patch archive (563 GB) |
| `era5/era5_sweden_{YYYY}_cells.parquet`, `station_cell_map.csv` | ERA5-Land by grid cell, with station lookup |
| `derived_wq_params.parquet`, `derived_wq_timeseries.parquet` | Derived water quality parameters |
| `station_basin_groups.parquet` | Station to SMHI drainage basin |
| `se_wqi_v1.nc` | Gridded Water Quality Index, 5 km, 2000–2025 |

The ERA5-Land patches hold the 12:00 UTC value of each day, not daily aggregates: precipitation, solar radiation and runoff cover 00:00–12:00 UTC only.

### Upstream data sources and attribution

AquaNord-SE is derived from SLU Miljödata MVM, Copernicus ERA5-Land and the
Sentinel missions, SMHI MESAN, NASA/USGS MODIS and Landsat, and HydroATLAS.
Each source retains its own licence; see [`ATTRIBUTION.md`](ATTRIBUTION.md) for
the per-source terms. Neither the European Commission nor ECMWF is responsible
for any use of the modified Copernicus data contained in this dataset.

---

## Repository Structure

```
AquaNord-SE/
├── src/
│   ├── common/             Shared utilities (config, I/O, geo)
│   ├── extraction/         API data fetchers (SLU MVM, ERA5, MESAN, satellite)
│   ├── processing/         Dataset construction pipeline
│   ├── patches/            ERA5 and satellite patch extractors
│   ├── models/             Baseline model implementations
│   │   ├── baseline_models.py          Tabular baselines (all tiers)
│   │   ├── patch_baseline.py           Patch-based baselines
│   │   ├── multimodal_baselines.py     Multimodal baselines
│   │   └── spatiotemporal_baselines.py Spatio-temporal baselines
│   ├── evaluation/         Derived parameters, splits, validation
│   ├── figures/            Figure generation scripts
│   └── tables/             LaTeX and CSV table generation
├── outputs/
│   ├── figures/            Generated paper figures (PNG)
│   ├── results/            Benchmark result CSVs
│   └── tables/             Summary tables
├── run_reproducibility.py  One-command reproducibility runner
├── Dockerfile              Containerised environment
├── requirements.txt        Python dependencies
├── ATTRIBUTION.md          Per-source upstream licences
└── LICENSE                 MIT License (code)
```

---

## Installation

### Option 1 — Local Python environment

```bash
git clone https://github.com/moinul7002/AquaNord-SE.git
cd AquaNord-SE

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Option 2 — Docker (recommended for full reproducibility)

```bash
# Build image
docker build -t aquanord-se .

# Run full pipeline (mount your local data/ directory)
docker run --rm \
  -v $(pwd)/data:/app/data \
  aquanord-se

# GPU-accelerated (for spatiotemporal models)
docker run --rm --gpus all \
  -v $(pwd)/data:/app/data \
  aquanord-se
```

---

## Reproducibility Instructions

### 1. Download the dataset

Download version 2 and place the files where the code reads them (paths relative to the repository root):

| From the dataset | To |
| --- | --- |
| `feature_table/`, `mesan/` | `data/interim/SE/feature_table/`, `data/interim/SE/mesan/` |
| `derived_wq_params.parquet`, `derived_wq_timeseries.parquet`, `station_basin_groups.parquet` | `data/interim/SE/` |
| `multimodal/` | `data/processed/nordic_multimodal_dataset/SE/` |
| `era5/era5_sweden_{YYYY}_cells.parquet` | `data/processed/era5/SE/cells/` |
| `era5/patches/era5_wq_se.h5` (only to rebuild `multimodal/`) | `data/processed/patches_hdf5/` |
| `se_wqi_v1.nc` | `data/outputs/nordic_water_quality_v1.nc` (note the new name) |

Two inputs are not in the dataset and must be fetched from their sources:

- Catchment attributes, `data/raw/hydroatlas/hydroatlas_station_covariates_SE.parquet`: `python -m src.extraction.fetch_lakeatlas`.
- Station list `data/raw/slu_mvm/slu_mvm_stations.csv`, used by the ERA5 grid-cell helpers (spatio-temporal and multimodal models, ERA5 figures): `python -m src.extraction.fetch_slu_mvm`.

### 2. Run the full reproducibility pipeline

```bash
python run_reproducibility.py
```

This runs all steps in order and skips any step whose outputs already exist.

### 3. Run selected steps only

```bash
# Tabular and patch baselines only
python run_reproducibility.py --steps baselines patch

# Baselines + figures + tables (skip heavy ST models)
python run_reproducibility.py --steps baselines patch multimodal figures tables

# Force rerun of a specific step even if outputs exist
python run_reproducibility.py --steps baselines --force
```

### 4. Run individual model scripts directly

```bash
# Tabular baselines (all tiers, all targets)
python -m src.models.baseline_models

# Patch-based baselines
python -m src.models.patch_baseline

# Multimodal baselines
python -m src.models.multimodal_baselines

# Spatio-temporal baselines (GPU recommended)
python -m src.models.spatiotemporal_baselines

# Specific model families only
python -m src.models.spatiotemporal_baselines --models convlstm cnn_transformer
python -m src.models.multimodal_baselines --models mosaiks crossmodal
```

### 5. Regenerate figures and tables

```bash
# Individual figures
python -m src.figures.coverage_map
python -m src.figures.wq_trends
python -m src.figures.wqi_map
python -m src.figures.plot_model_results

# Tables
python -m src.tables.gen_tabular_best
python -m src.tables.gen_patch_table
python -m src.evaluation.validation_tables
```

All outputs are written to `data/outputs/figures/`, `data/outputs/tables/`, and `data/outputs/results/`.

---

## Evaluation Design

| Protocol          | Design                                       | Train     | Validation | Test    |
| ----------------- | -------------------------------------------- | --------- | ---------- | ------- |
| Spatial (primary) | GroupKFold(k=5) by water-body identity       | 619,155   | 53,761     | 161,746 |
| Temporal          | Fixed holdout 2000–2020 → 2021–2025          | 644,818   | —          | 189,844 |
| Latitudinal       | Fixed partition at 61°N                      | 697,141   | —          | 137,521 |
| Rolling-origin    | Expanding windows: 2011–15, 2016–20, 2021–25 | expanding | —          | —       |

Counts are for dataset version 2; the spatial row gives the fixed split in `split_index.parquet`. Join splits to the feature tables on `(station_id, date)` through `metadata.parquet`, not on `sample_id`: the two use that name for different identifiers.

Rolling-origin splits on year only, so a station can appear in both training and test data.

---

## Citation

If you use AquaNord-SE, please cite **both the paper and the dataset**.

> Md Moinul Islam, Getnet Demil, and Mourad Oussalah. 2026.
> AquaNord-SE: A Large-Scale Longitudinal Multimodal Benchmark for Swedish Inland Water Quality.
> In Proceedings of the 35th ACM International Conference on Information and Knowledge Management (CIKM '26).
> Association for Computing Machinery, New York, NY, USA, 1743–1754.
> https://doi.org/10.1145/3799682.3840989

> Md Moinul Islam, Getnet Demil, and Mourad Oussalah (2026).
> AquaNord-SE: A Large-Scale Longitudinal Multimodal Benchmark for Swedish
> Inland Water Quality [Dataset] (Version 1).
> https://doi.org/10.23729/fd-b932bcb9-1705-379e-9f47-0c0af9cbaba9

Please also acknowledge the primary upstream data sources: SLU Miljödata MVM,
ERA5-Land (Copernicus/ECMWF), MESAN (SMHI), Google Earth Engine, Copernicus
Data Space Ecosystem, and HydroATLAS. See [`ATTRIBUTION.md`](ATTRIBUTION.md).

### BibTeX

```bibtex
@inproceedings{islam2026aquadnordse,
  author = {Islam, Md Moinul and Demil, Getnet and Oussalah, Mourad},
  title = {AquaNord-SE: A Large-Scale Longitudinal Multimodal Benchmark for Swedish Inland Water Quality},
  year = {2026},
  isbn = {9798400725395},
  publisher = {Association for Computing Machinery},
  address = {New York, NY, USA},
  url = {https://doi.org/10.1145/3799682.3840989},
  doi = {10.1145/3799682.3840989},
  booktitle = {Proceedings of the 35th ACM International Conference on Information and Knowledge Management},
  pages = {1743–1754},
  numpages = {12},
  location = {Rome, Italy},
  series = {CIKM '26}
}

@misc{islam2026aquanordsedata,
  author       = {Islam, Md Moinul and Demil, Getnet and Oussalah, Mourad},
  title        = {{AquaNord-SE}: A Large-Scale Longitudinal Multimodal Benchmark for {Swedish} Inland Water Quality [Dataset] (Version 1)},
  year         = {2026},
  doi          = {10.23729/fd-b932bcb9-1705-379e-9f47-0c0af9cbaba9}
}
```

---

## Contact

Md Moinul Islam — moinul.islam@oulu.fi
Centre for Machine Vision and Signal Analysis, Faculty of ITEE, University of Oulu, Finland
