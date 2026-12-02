"""Project-wide configuration, paths, regional locations, and risk tiers."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

KAGGLE_DADU_CSV = DATA_RAW_DIR / "pakistan_flood_complete_dataset.csv"
MULTI_AREA_RAW_CSV = DATA_RAW_DIR / "pakistan_multi_area_raw.csv"
CLEAN_DATASET_CSV = DATA_PROCESSED_DIR / "pakistan_flood_clean.csv"

XGB_MODEL_PATH = MODELS_DIR / "xgb_flood_model.json"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
FEATURE_LIST_PATH = MODELS_DIR / "feature_columns.json"

# 16 diverse locations across all provinces/territories of Pakistan
PAKISTAN_LOCATIONS = [
    {"name": "Dadu", "province": "Sindh", "lat": 26.7319, "lon": 67.7750, "terrain": "Indus Floodplain"},
    {"name": "Sukkur", "province": "Sindh", "lat": 27.7052, "lon": 68.8574, "terrain": "Indus Barrage"},
    {"name": "Jacobabad", "province": "Sindh", "lat": 28.2810, "lon": 68.4388, "terrain": "Lowland Basin"},
    {"name": "Karachi", "province": "Sindh", "lat": 24.8607, "lon": 67.0011, "terrain": "Coastal Urban"},
    {"name": "Mingora (Swat)", "province": "Khyber Pakhtunkhwa", "lat": 34.7717, "lon": 72.3602, "terrain": "Mountain Valley"},
    {"name": "Nowshera", "province": "Khyber Pakhtunkhwa", "lat": 34.0153, "lon": 71.9747, "terrain": "Kabul River Basin"},
    {"name": "Chitral", "province": "Khyber Pakhtunkhwa", "lat": 35.8518, "lon": 71.7864, "terrain": "Glacial Mountain"},
    {"name": "D.I. Khan", "province": "Khyber Pakhtunkhwa", "lat": 31.8320, "lon": 70.9024, "terrain": "Indus Piedmont"},
    {"name": "Islamabad", "province": "Islamabad Capital Territory", "lat": 33.6844, "lon": 73.0479, "terrain": "Potohar Foothills"},
    {"name": "Lahore", "province": "Punjab", "lat": 31.5204, "lon": 74.3587, "terrain": "Ravi Urban Plain"},
    {"name": "Multan", "province": "Punjab", "lat": 30.1575, "lon": 71.5249, "terrain": "Chenab-Indus Plain"},
    {"name": "D.G. Khan", "province": "Punjab", "lat": 30.0489, "lon": 70.6455, "terrain": "Hill Torrent / Indus"},
    {"name": "Jaffarabad", "province": "Balochistan", "lat": 28.2797, "lon": 68.3822, "terrain": "Kacchi Plain"},
    {"name": "Quetta", "province": "Balochistan", "lat": 30.1798, "lon": 66.9750, "terrain": "Highland Plateau"},
    {"name": "Muzaffarabad", "province": "Azad Kashmir", "lat": 34.3700, "lon": 73.4711, "terrain": "Jhelum Mountain Valley"},
    {"name": "Gilgit", "province": "Gilgit-Baltistan", "lat": 35.9208, "lon": 74.3089, "terrain": "Karakoram Valley"},
]

# Features strictly aligned between historical training data and live Open-Meteo API
MODEL_FEATURES = [
    "latitude",
    "longitude",
    "elevation",
    "precipitation",
    "precip_3day_sum",
    "precip_7day_sum",
    "precip_14day_sum",
    "temperature",
    "temp_3day_avg",
    "humidity",
    "pressure",
    "wind_speed",
    "soil_moisture",
    "soil_3day_avg",
    "evapotranspiration",
    "river_discharge",
    "river_discharge_3day_max",
    "month",
    "day_of_year",
    "is_monsoon",
]

TARGET_COLUMN = "flood_event"

PAKISTAN_BOUNDS = {
    "min_lat": 23.5,
    "max_lat": 37.2,
    "min_lon": 60.8,
    "max_lon": 77.9,
}
