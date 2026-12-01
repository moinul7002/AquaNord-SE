import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env if it exists
load_dotenv()

# Root directory of the project
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Data directories
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
RAW_DIR = Path(os.getenv("RAW_DIR", DATA_DIR / "raw"))
INTERIM_DIR = Path(os.getenv("INTERIM_DIR", DATA_DIR / "interim"))
PROCESSED_DIR = Path(os.getenv("PROCESSED_DIR", DATA_DIR / "processed"))

# API Keys
SMHI_API_KEY = os.getenv("SMHI_API_KEY")
FMI_API_KEY = os.getenv("FMI_API_KEY")
SYKE_API_KEY = os.getenv("SYKE_API_KEY")
SYKE_BASE_URL = os.getenv("SYKE_BASE_URL", "https://rajapinnat.ymparisto.fi/api/Vesla/2.0/odata")

# Per-country configuration — CRS, bounding box, WQ data source identifiers.
# CRS bbox_m values are in the native projected CRS (metres).
COUNTRY_CONFIG = {
    "SE": {
        "crs":          "EPSG:3006",
        "crs_name":     "SWEREF99 TM",
        "bbox_m":       {"x_min": 260_000, "x_max": 920_000,
                         "y_min": 6_130_000, "y_max": 7_680_000},
        "source_wq":    "slu_mvm",           # sub-directory under RAW_DIR
        "station_file": "slu_mvm_measured_station_ids.csv",
        "chemistry_pattern": "slu_mvm_chemistry_{year}.parquet",
        "era5_prefix":  "sweden",
        "sat_prefix":   "sweden",
        "wqi_output":   "nordic_water_quality_v1.nc",
    },
    "FI": {
        "crs":          "EPSG:3067",
        "crs_name":     "ETRS89 / TM35FIN",
        "bbox_m":       {"x_min": 60_000,  "x_max": 790_000,
                         "y_min": 6_530_000, "y_max": 7_800_000},
        "source_wq":    "syke",
        "station_file": "syke_measured_station_ids.csv",
        "chemistry_pattern": "syke_chemistry_{year}.parquet",
        "era5_prefix":  "finland",
        "sat_prefix":   "finland",
        "wqi_output":   "nordic_water_quality_FI_v1.nc",
    },
}

# Create directories if they don't exist
for path in [DATA_DIR, RAW_DIR, INTERIM_DIR, PROCESSED_DIR]:
    path.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    print(f"Base Directory: {BASE_DIR}")
    print(f"Data Directory: {DATA_DIR}")
