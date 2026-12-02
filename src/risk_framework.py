"""Shared rolling feature engineering and Flood Risk Assessment Framework."""

from __future__ import annotations

import numpy as np
import pandas as pd


def engineer_hydrological_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute time-ordered rolling weather/discharge features for one or more locations.

    Shared between historical dataset creation and live API prediction to guarantee
    identical feature semantics at training and inference time.
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])

    group_cols = ["location"] if "location" in out.columns else None
    if group_cols:
        out = out.sort_values(["location", "date"]).reset_index(drop=True)
        grp = out.groupby("location", sort=False)
        out["precip_3day_sum"] = grp["precipitation"].transform(lambda s: s.rolling(3, min_periods=1).sum())
        out["precip_7day_sum"] = grp["precipitation"].transform(lambda s: s.rolling(7, min_periods=1).sum())
        out["precip_14day_sum"] = grp["precipitation"].transform(lambda s: s.rolling(14, min_periods=1).sum())
        out["temp_3day_avg"] = grp["temperature"].transform(lambda s: s.rolling(3, min_periods=1).mean())
        out["soil_3day_avg"] = grp["soil_moisture"].transform(lambda s: s.rolling(3, min_periods=1).mean())
        out["river_discharge_3day_max"] = grp["river_discharge"].transform(
            lambda s: s.rolling(3, min_periods=1).max()
        )
    else:
        out = out.sort_values("date").reset_index(drop=True)
        out["precip_3day_sum"] = out["precipitation"].rolling(3, min_periods=1).sum()
        out["precip_7day_sum"] = out["precipitation"].rolling(7, min_periods=1).sum()
        out["precip_14day_sum"] = out["precipitation"].rolling(14, min_periods=1).sum()
        out["temp_3day_avg"] = out["temperature"].rolling(3, min_periods=1).mean()
        out["soil_3day_avg"] = out["soil_moisture"].rolling(3, min_periods=1).mean()
        out["river_discharge_3day_max"] = out["river_discharge"].rolling(3, min_periods=1).max()

    out["month"] = out["date"].dt.month
    out["day_of_year"] = out["date"].dt.dayofyear
    out["is_monsoon"] = out["month"].isin([6, 7, 8, 9]).astype(int)
    return out


def assess_flood_risk(flood_probability: float, features: dict[str, float]) -> dict[str, object]:
    """Convert ML flood probability and hydrological indicators into an actionable Risk Assessment."""
    prob = float(np.clip(flood_probability, 0.0, 1.0))

    elevation = float(features.get("elevation", 200.0))
    precip_7d = float(features.get("precip_7day_sum", 0.0))
    soil = float(features.get("soil_moisture", 0.15))
    discharge = float(features.get("river_discharge", 0.0))

    # Vulnerability / severity multiplier based on terrain & hydrological load (0.85 to 1.25)
    low_elev_factor = 0.10 if elevation < 150 else (0.04 if elevation < 450 else 0.0)
    saturation_factor = 0.08 if soil >= 0.35 else (0.03 if soil >= 0.25 else 0.0)
    rain_load_factor = 0.07 if precip_7d >= 80 else (0.03 if precip_7d >= 35 else 0.0)
    discharge_factor = 0.08 if discharge >= 1000 else (0.03 if discharge >= 250 else 0.0)

    exposure_multiplier = 0.90 + low_elev_factor + saturation_factor + rain_load_factor + discharge_factor
    risk_score = float(np.clip(prob * exposure_multiplier, 0.0, 1.0))

    if risk_score >= 0.75:
        tier = "Critical"
        color = "#d92d20"
        actions = [
            "Issue immediate emergency flood alert for low-lying settlements and riverbanks.",
            "Activate district rescue teams, boats, and emergency relief camps.",
            "Avoid crossing causeways, nullahs, and river bridges; initiate preventive evacuation.",
        ]
    elif risk_score >= 0.50:
        tier = "High"
        color = "#f79009"
        actions = [
            "Place PDMA/NDMA and local emergency services on high alert.",
            "Clear storm drains, check embankments/bunds, and pre-position sandbags.",
            "Advise residents near streams and floodplains to prepare emergency kits.",
        ]
    elif risk_score >= 0.25:
        tier = "Moderate"
        color = "#eab308"
        actions = [
            "Monitor 24–72 hour rainfall and upstream river gauge updates closely.",
            "Inspect urban drainage choking points and agricultural runoff channels.",
            "Issue public weather advisory for travelers in hilly or low-lying areas.",
        ]
    else:
        tier = "Low"
        color = "#12b76a"
        actions = [
            "Routine meteorological monitoring; no immediate flood threat detected.",
            "Maintain standard drainage and watershed readiness.",
        ]

    return {
        "flood_chance_pct": round(prob * 100.0, 1),
        "risk_score_pct": round(risk_score * 100.0, 1),
        "risk_tier": tier,
        "tier_color": color,
        "actions": actions,
    }
