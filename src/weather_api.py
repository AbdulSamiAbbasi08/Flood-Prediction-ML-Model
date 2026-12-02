"""Open-Meteo Weather, Elevation, River Discharge, and Reverse-Geocoding utilities."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import requests
from geopy.geocoders import Nominatim

from src.config import PAKISTAN_LOCATIONS
from src.risk_framework import engineer_hydrological_features

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
FLOOD_URL = "https://flood-api.open-meteo.com/v1/flood"


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def nearest_known_location(lat: float, lon: float) -> dict[str, Any]:
    """Return the nearest reference Pakistani city from PAKISTAN_LOCATIONS."""
    return min(PAKISTAN_LOCATIONS, key=lambda loc: _haversine_km(lat, lon, loc["lat"], loc["lon"]))


def reverse_geocode_pakistan(lat: float, lon: float) -> dict[str, str]:
    """Detect district/city/province for clicked coordinates with offline fallback."""
    nearest = nearest_known_location(lat, lon)
    dist_km = _haversine_km(lat, lon, nearest["lat"], nearest["lon"])
    try:
        geolocator = Nominatim(user_agent="pakistan_flood_risk_csc487", timeout=4)
        place = geolocator.reverse((lat, lon), language="en", zoom=10)
        if place and place.raw.get("address"):
            addr = place.raw["address"]
            area = (
                addr.get("city")
                or addr.get("town")
                or addr.get("county")
                or addr.get("state_district")
                or addr.get("village")
                or nearest["name"]
            )
            province = addr.get("state") or nearest["province"]
            country = addr.get("country", "Pakistan")
            return {
                "area": str(area),
                "province": str(province),
                "country": str(country),
                "terrain": nearest["terrain"],
                "display": f"{area}, {province}",
            }
    except Exception:
        pass

    return {
        "area": f"Near {nearest['name']} (~{dist_km:.0f} km)",
        "province": nearest["province"],
        "country": "Pakistan",
        "terrain": nearest["terrain"],
        "display": f"Near {nearest['name']}, {nearest['province']}",
    }


def _aggregate_daily_from_hourly(hourly_dict: dict[str, list[Any]], col_map: dict[str, str]) -> pd.DataFrame:
    hdf = pd.DataFrame({"time": pd.to_datetime(hourly_dict["time"])})
    for api_col, out_col in col_map.items():
        if api_col in hourly_dict:
            hdf[out_col] = pd.to_numeric(hourly_dict[api_col], errors="coerce")
    hdf["date"] = hdf["time"].dt.normalize()
    return hdf.drop(columns=["time"]).groupby("date", as_index=False).mean()


def _get_with_retry(url: str, params: dict[str, Any], timeout: int = 90, attempts: int = 3) -> dict[str, Any]:
    """Perform an HTTP GET with simple exponential backoff."""
    last_err: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_err = exc
            if attempt < attempts:
                import time
                time.sleep(2 * attempt)
    raise RuntimeError(f"Request failed after {attempts} attempts for {url}: {last_err}") from last_err


def fetch_historical_region(
    location_name: str,
    province: str,
    terrain: str,
    lat: float,
    lon: float,
    start_date: str = "2022-01-01",
    end_date: str = "2024-12-31",
) -> pd.DataFrame:
    """Fetch aligned historical daily weather, soil moisture, elevation, and river discharge."""
    weather_params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": "precipitation_sum,temperature_2m_mean,et0_fao_evapotranspiration,wind_speed_10m_max",
        "hourly": "relative_humidity_2m,surface_pressure,soil_moisture_0_to_7cm",
        "wind_speed_unit": "ms",
        "timezone": "Asia/Karachi",
    }
    w_json = _get_with_retry(ARCHIVE_URL, weather_params, timeout=90)

    elevation = float(w_json.get("elevation", 150.0))
    daily_w = pd.DataFrame(
        {
            "date": pd.to_datetime(w_json["daily"]["time"]),
            "precipitation": pd.to_numeric(w_json["daily"]["precipitation_sum"], errors="coerce"),
            "temperature": pd.to_numeric(w_json["daily"]["temperature_2m_mean"], errors="coerce"),
            "evapotranspiration": pd.to_numeric(w_json["daily"]["et0_fao_evapotranspiration"], errors="coerce"),
            "wind_speed": pd.to_numeric(w_json["daily"]["wind_speed_10m_max"], errors="coerce"),
        }
    )

    hourly_agg = _aggregate_daily_from_hourly(
        w_json["hourly"],
        {
            "relative_humidity_2m": "humidity",
            "surface_pressure": "pressure",
            "soil_moisture_0_to_7cm": "soil_moisture",
        },
    )

    flood_params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": "river_discharge",
    }
    f_json = _get_with_retry(FLOOD_URL, flood_params, timeout=90)
    flood_df = pd.DataFrame(
        {
            "date": pd.to_datetime(f_json["daily"]["time"]),
            "river_discharge": pd.to_numeric(f_json["daily"]["river_discharge"], errors="coerce"),
        }
    )

    merged = daily_w.merge(hourly_agg, on="date", how="left").merge(flood_df, on="date", how="left")
    merged["location"] = location_name
    merged["province"] = province
    merged["terrain"] = terrain
    merged["latitude"] = lat
    merged["longitude"] = lon
    merged["elevation"] = elevation
    merged["river_discharge"] = merged["river_discharge"].fillna(0.0)
    return merged


def fetch_live_point_forecast(lat: float, lon: float) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch 14 past days + 7 forecast days for any clicked point in Pakistan."""
    weather_params = {
        "latitude": lat,
        "longitude": lon,
        "past_days": 14,
        "forecast_days": 7,
        "daily": "precipitation_sum,temperature_2m_mean,et0_fao_evapotranspiration,wind_speed_10m_max",
        "hourly": "relative_humidity_2m,surface_pressure,soil_moisture_0_to_1cm,soil_moisture_1_to_3cm,soil_moisture_3_to_9cm",
        "wind_speed_unit": "ms",
        "timezone": "Asia/Karachi",
    }
    w_resp = requests.get(FORECAST_URL, params=weather_params, timeout=20)
    w_resp.raise_for_status()
    w_json = w_resp.json()
    elevation = float(w_json.get("elevation", 150.0))

    daily_w = pd.DataFrame(
        {
            "date": pd.to_datetime(w_json["daily"]["time"]),
            "precipitation": pd.to_numeric(w_json["daily"]["precipitation_sum"], errors="coerce"),
            "temperature": pd.to_numeric(w_json["daily"]["temperature_2m_mean"], errors="coerce"),
            "evapotranspiration": pd.to_numeric(w_json["daily"]["et0_fao_evapotranspiration"], errors="coerce"),
            "wind_speed": pd.to_numeric(w_json["daily"]["wind_speed_10m_max"], errors="coerce"),
        }
    )

    hourly_raw = w_json["hourly"]
    hdf = pd.DataFrame({"time": pd.to_datetime(hourly_raw["time"])})
    hdf["humidity"] = pd.to_numeric(hourly_raw.get("relative_humidity_2m"), errors="coerce")
    hdf["pressure"] = pd.to_numeric(hourly_raw.get("surface_pressure"), errors="coerce")

    sm_cols = [
        pd.Series(pd.to_numeric(hourly_raw[c], errors="coerce"))
        for c in ("soil_moisture_0_to_1cm", "soil_moisture_1_to_3cm", "soil_moisture_3_to_9cm")
        if c in hourly_raw
    ]
    hdf["soil_moisture"] = pd.concat(sm_cols, axis=1).mean(axis=1) if sm_cols else 0.15
    hdf["date"] = hdf["time"].dt.normalize()
    hourly_agg = hdf.drop(columns=["time"]).groupby("date", as_index=False).mean()

    river_df = pd.DataFrame({"date": daily_w["date"], "river_discharge": 0.0})
    try:
        flood_params = {
            "latitude": lat,
            "longitude": lon,
            "past_days": 14,
            "forecast_days": 7,
            "daily": "river_discharge",
        }
        f_resp = requests.get(FLOOD_URL, params=flood_params, timeout=20)
        if f_resp.ok:
            f_json = f_resp.json()
            river_df = pd.DataFrame(
                {
                    "date": pd.to_datetime(f_json["daily"]["time"]),
                    "river_discharge": pd.to_numeric(f_json["daily"]["river_discharge"], errors="coerce"),
                }
            )
    except Exception:
        pass

    merged = daily_w.merge(hourly_agg, on="date", how="left").merge(river_df, on="date", how="left")
    merged["latitude"] = lat
    merged["longitude"] = lon
    merged["elevation"] = elevation
    merged = merged.ffill().bfill().fillna(0.0)
    merged = engineer_hydrological_features(merged)

    # Return only today + next 6 days (last 7 rows) for live display, while using past_days for rolling windows
    today_idx = max(0, len(merged) - 7)
    forecast_df = merged.iloc[today_idx:].reset_index(drop=True)
    meta = {
        "elevation": elevation,
        "latitude": lat,
        "longitude": lon,
        "timezone": w_json.get("timezone", "Asia/Karachi"),
    }
    return forecast_df, meta
