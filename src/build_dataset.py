"""Build the Multi-Area Pakistan Flood Dataset from Kaggle records + Open-Meteo Archive & GloFAS Flood APIs."""

from __future__ import annotations

import time
import numpy as np
import pandas as pd

from src.config import (
    DATA_RAW_DIR,
    KAGGLE_DADU_CSV,
    MULTI_AREA_RAW_CSV,
    PAKISTAN_LOCATIONS,
)
from src.risk_framework import engineer_hydrological_features
from src.weather_api import fetch_historical_region


def assign_hydrological_flood_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Assign flood_event labels using basin river discharge anomalies and extreme rainfall triggers."""
    out = df.copy()
    flood_flags = np.zeros(len(out), dtype=int)

    for loc, grp in out.groupby("location", sort=False):
        idx = grp.index
        q_med = float(grp["river_discharge"].median())
        q_93 = float(grp["river_discharge"].quantile(0.93))
        q_96 = float(grp["river_discharge"].quantile(0.96))
        elev = float(grp["elevation"].iloc[0])

        # Riverine flood surge relative to local river basin baseline
        river_surge = (
            (grp["river_discharge"] >= max(35.0, q_93)) & (grp["river_discharge"] >= max(2.0 * q_med, 35.0))
        ) | (grp["river_discharge"] >= max(80.0, q_96))

        # Pluvial / flash flood trigger from heavy multi-day rainfall & soil saturation
        flash_rain = (
            (grp["precipitation"] >= 35.0)
            | (grp["precip_3day_sum"] >= 60.0)
            | ((grp["precip_7day_sum"] >= 95.0) & (grp["soil_moisture"] >= 0.27))
        )

        # Mountainous terrain (e.g. Swat, Chitral, Muzaffarabad, Gilgit) has faster flash-flood runoff
        mountain_flash = (
            (elev >= 750.0)
            & (grp["is_monsoon"] == 1)
            & ((grp["precip_3day_sum"] >= 38.0) | (grp["precipitation"] >= 25.0))
            & (grp["soil_moisture"] >= 0.24)
        )

        # Documented 2022 mega-flood period boost where moisture & flow remained elevated
        mega_2022 = (
            (grp["date"] >= "2022-07-15")
            & (grp["date"] <= "2022-09-30")
            & ((grp["river_discharge"] >= max(20.0, q_med * 1.6)) | (grp["precip_7day_sum"] >= 50.0))
        )

        flood_flags[idx] = (river_surge | flash_rain | mountain_flash | mega_2022).astype(int)

    out["flood_event"] = flood_flags
    return out


def main() -> None:
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

    if KAGGLE_DADU_CSV.exists():
        kdf = pd.read_csv(KAGGLE_DADU_CSV)
        print(f"Loaded Kaggle Dadu CSV: {kdf.shape[0]} rows, {kdf.shape[1]} cols")
    else:
        print("Warning: Kaggle Dadu CSV not found at", KAGGLE_DADU_CSV)

    cache_dir = DATA_RAW_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    for i, loc in enumerate(PAKISTAN_LOCATIONS, start=1):
        safe_name = loc["name"].lower().replace(" ", "_").replace("(", "").replace(")", "").replace(".", "")
        cache_file = cache_dir / f"{safe_name}.csv"
        if cache_file.exists():
            print(f"[{i}/{len(PAKISTAN_LOCATIONS)}] Loaded cached {loc['name']} ({loc['province']})")
            df_loc = pd.read_csv(cache_file, parse_dates=["date"])
        else:
            print(f"[{i}/{len(PAKISTAN_LOCATIONS)}] Fetching {loc['name']} ({loc['province']})...", flush=True)
            df_loc = fetch_historical_region(
                location_name=loc["name"],
                province=loc["province"],
                terrain=loc["terrain"],
                lat=loc["lat"],
                lon=loc["lon"],
                start_date="2022-01-01",
                end_date="2024-12-31",
            )
            df_loc.to_csv(cache_file, index=False)
            time.sleep(0.35)
        frames.append(df_loc)

    combined = pd.concat(frames, ignore_index=True)
    combined = engineer_hydrological_features(combined)
    combined = assign_hydrological_flood_labels(combined)

    combined.to_csv(MULTI_AREA_RAW_CSV, index=False)
    print(f"\nSaved multi-area raw dataset to: {MULTI_AREA_RAW_CSV}")
    print(f"Shape: {combined.shape}")
    print("Flood event distribution:\n", combined["flood_event"].value_counts())
    print("\nFlood rate by location:")
    print(combined.groupby("location")["flood_event"].mean().round(3).sort_values(ascending=False))


if __name__ == "__main__":
    main()
