"""Interactive Pakistan Clickable Map for Real-Time Flood Prediction & Risk Assessment."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import folium
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
import xgboost as xgb
from streamlit_folium import st_folium

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    FEATURE_LIST_PATH,
    FIGURES_DIR,
    METRICS_PATH,
    MODEL_FEATURES,
    PAKISTAN_BOUNDS,
    PAKISTAN_LOCATIONS,
    SCALER_PATH,
    XGB_MODEL_PATH,
)
from src.risk_framework import assess_flood_risk
from src.weather_api import fetch_live_point_forecast, reverse_geocode_pakistan

st.set_page_config(
    page_title="Pakistan Flood Prediction & Risk Assessment",
    page_icon="🌊",
    layout="wide",
)


@st.cache_resource
def load_model_artifacts():
    model = xgb.XGBClassifier()
    model.load_model(XGB_MODEL_PATH)
    model.set_params(device="cpu")
    scaler = joblib.load(SCALER_PATH)
    with open(FEATURE_LIST_PATH, "r", encoding="utf-8") as f:
        feature_cols = json.load(f)
    explainer = shap.TreeExplainer(model)
    return model, scaler, feature_cols, explainer


@st.cache_data(ttl=600)
def cached_live_forecast(lat: float, lon: float):
    return fetch_live_point_forecast(round(lat, 4), round(lon, 4))


@st.cache_data(ttl=3600)
def cached_reverse_geocode(lat: float, lon: float):
    return reverse_geocode_pakistan(round(lat, 4), round(lon, 4))


def predict_dataframe(
    df: pd.DataFrame, model: xgb.XGBClassifier, scaler, feature_cols: list[str]
) -> np.ndarray:
    X = df[feature_cols].copy()
    X_scaled = scaler.transform(X)
    return model.predict_proba(X_scaled)[:, 1]


def main() -> None:
    st.title("🌊 Pakistan Real-Time Flood Prediction & Risk Assessment")
    st.caption(
        "CSC487 Introduction to Data Science | Click anywhere on the Pakistan map to fetch live Open-Meteo "
        "weather & GloFAS river flow, then predict flood probability (%) with GPU-trained XGBoost."
    )

    if not XGB_MODEL_PATH.exists() or not SCALER_PATH.exists():
        st.error("Trained model artifacts not found. Run `python -m src.train_models` first.")
        return

    model, scaler, feature_cols, explainer = load_model_artifacts()

    if "selected_lat" not in st.session_state:
        st.session_state.selected_lat = 26.7319  # Default: Dadu, Sindh
        st.session_state.selected_lon = 67.7750

    # Sidebar controls
    with st.sidebar:
        st.header("📍 Location & Demo Controls")
        city_names = ["(Click on Map)"] + [f"{c['name']} ({c['province']})" for c in PAKISTAN_LOCATIONS]
        chosen_city = st.selectbox("Quick Jump to City", city_names)
        if chosen_city != "(Click on Map)":
            idx = city_names.index(chosen_city) - 1
            st.session_state.selected_lat = PAKISTAN_LOCATIONS[idx]["lat"]
            st.session_state.selected_lon = PAKISTAN_LOCATIONS[idx]["lon"]

        st.divider()
        st.subheader("🧪 Scenario Simulation (Presentation Demo)")
        simulate_monsoon = st.toggle("Simulate Heavy Monsoon Surge", value=False)
        rain_boost = st.slider("Extra Daily Rainfall (mm)", 0, 120, 65 if simulate_monsoon else 0, disabled=not simulate_monsoon)
        discharge_boost = st.slider(
            "River Discharge Multiplier (x)", 1.0, 6.0, 3.5 if simulate_monsoon else 1.0, 0.25, disabled=not simulate_monsoon
        )

    tab_map, tab_eda = st.tabs(["🗺️ Live Pakistan Flood Map", "📊 Model Performance & EDA Gallery"])

    with tab_map:
        col_map, col_result = st.columns([1.35, 1.0], gap="large")

        with col_map:
            st.subheader("Click Anywhere on the Map of Pakistan")
            lat = st.session_state.selected_lat
            lon = st.session_state.selected_lon

            m = folium.Map(location=[30.3753, 69.3451], zoom_start=5, tiles="OpenStreetMap")
            folium.TileLayer(
                tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
                attr="Esri",
                name="Terrain / Topographic",
                overlay=False,
                control=True,
            ).add_to(m)
            folium.TileLayer(
                tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                attr="Esri",
                name="Satellite Imagery",
                overlay=False,
                control=True,
            ).add_to(m)
            for loc in PAKISTAN_LOCATIONS:
                folium.CircleMarker(
                    location=[loc["lat"], loc["lon"]],
                    radius=4,
                    color="#2563eb",
                    fill=True,
                    fill_opacity=0.6,
                    tooltip=f"{loc['name']} ({loc['province']})",
                ).add_to(m)

            folium.Marker(
                location=[lat, lon],
                tooltip=f"Selected: {lat:.4f}, {lon:.4f}",
                icon=folium.Icon(color="red", icon="tint", prefix="fa"),
            ).add_to(m)
            folium.LayerControl(position="topright").add_to(m)

            map_state = st_folium(m, height=540, width=None, returned_objects=["last_clicked"])
            if map_state and map_state.get("last_clicked"):
                new_lat = float(map_state["last_clicked"]["lat"])
                new_lon = float(map_state["last_clicked"]["lng"])
                if (
                    abs(new_lat - st.session_state.selected_lat) > 1e-4
                    or abs(new_lon - st.session_state.selected_lon) > 1e-4
                ):
                    st.session_state.selected_lat = new_lat
                    st.session_state.selected_lon = new_lon
                    st.rerun()

        with col_result:
            lat = st.session_state.selected_lat
            lon = st.session_state.selected_lon

            in_pk = (
                PAKISTAN_BOUNDS["min_lat"] <= lat <= PAKISTAN_BOUNDS["max_lat"]
                and PAKISTAN_BOUNDS["min_lon"] <= lon <= PAKISTAN_BOUNDS["max_lon"]
            )
            if not in_pk:
                st.warning("Selected point is outside Pakistan's primary bounding box; predictions still run via live Open-Meteo data.")

            with st.spinner("Detecting area and fetching real-time weather & river flow..."):
                loc_info = cached_reverse_geocode(lat, lon)
                try:
                    forecast_df, meta = cached_live_forecast(lat, lon)
                except Exception as exc:
                    st.error(f"Could not fetch live Open-Meteo data: {exc}")
                    return

            if simulate_monsoon:
                forecast_df = forecast_df.copy()
                forecast_df["precipitation"] = forecast_df["precipitation"] + rain_boost
                forecast_df["precip_3day_sum"] = forecast_df["precip_3day_sum"] + rain_boost * 2.0
                forecast_df["precip_7day_sum"] = forecast_df["precip_7day_sum"] + rain_boost * 3.0
                forecast_df["precip_14day_sum"] = forecast_df["precip_14day_sum"] + rain_boost * 3.5
                forecast_df["soil_moisture"] = np.clip(forecast_df["soil_moisture"] + 0.14, 0.0, 0.55)
                forecast_df["soil_3day_avg"] = np.clip(forecast_df["soil_3day_avg"] + 0.12, 0.0, 0.55)
                forecast_df["river_discharge"] = np.maximum(forecast_df["river_discharge"], 40.0) * discharge_boost
                forecast_df["river_discharge_3day_max"] = np.maximum(
                    forecast_df["river_discharge_3day_max"], forecast_df["river_discharge"]
                )
                forecast_df["is_monsoon"] = 1

            probs = predict_dataframe(forecast_df, model, scaler, feature_cols)
            forecast_df["flood_chance_pct"] = np.round(probs * 100.0, 1)

            today_row = forecast_df.iloc[0].to_dict()
            today_prob = float(probs[0])
            risk = assess_flood_risk(today_prob, today_row)

            st.subheader(f"📌 {loc_info['display']}")
            st.caption(
                f"Coordinates: `{lat:.4f}, {lon:.4f}` | Elevation: `{meta['elevation']:.0f} m` | Terrain: `{loc_info['terrain']}`"
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Flood Chance", f"{risk['flood_chance_pct']}%")
            m2.metric("Risk Score", f"{risk['risk_score_pct']}%")
            m3.metric("Risk Tier", risk["risk_tier"])

            st.markdown(
                f"""
                <div style="padding:12px;border-radius:8px;background-color:{risk['tier_color']}22;border-left:6px solid {risk['tier_color']};margin-bottom:12px;">
                    <strong style="color:{risk['tier_color']};font-size:16px;">{risk['risk_tier'].upper()} FLOOD RISK ({risk['flood_chance_pct']}% chance)</strong>
                </div>
                """,
                unsafe_allow_html=True,
            )

            w1, w2 = st.columns(2)
            w1.metric("Today Rain", f"{today_row['precipitation']:.1f} mm")
            w2.metric("7-Day Rain", f"{today_row['precip_7day_sum']:.1f} mm")
            w3, w4 = st.columns(2)
            w3.metric("River Flow", f"{today_row['river_discharge']:.1f} m³/s")
            w4.metric("Soil Moisture", f"{today_row['soil_moisture']:.2f} m³/m³")

            st.markdown("**Recommended Actions**")
            for act in risk["actions"]:
                st.markdown(f"- {act}")

            # SHAP explanation for today's prediction
            st.markdown("**Top Factors Driving This Prediction (SHAP)**")
            today_scaled = scaler.transform(forecast_df.iloc[[0]][feature_cols])
            shap_vals = explainer.shap_values(today_scaled)
            if isinstance(shap_vals, list):
                sv = shap_vals[1][0]
            elif getattr(shap_vals, "ndim", 2) == 3:
                sv = shap_vals[0, :, 1]
            else:
                sv = shap_vals[0]

            shap_df = (
                pd.DataFrame({"Feature": feature_cols, "Impact": sv})
                .assign(abs_imp=lambda d: d["Impact"].abs())
                .sort_values("abs_imp", ascending=False)
                .head(6)
                .sort_values("Impact")
            )
            fig_shap, ax_shap = plt.subplots(figsize=(5.5, 2.7))
            colors = ["#f04438" if v > 0 else "#2e90fa" for v in shap_df["Impact"]]
            ax_shap.barh(shap_df["Feature"], shap_df["Impact"], color=colors)
            ax_shap.axvline(0, color="#666", lw=0.8)
            ax_shap.set_xlabel("SHAP Impact on Flood Log-Odds")
            plt.tight_layout()
            st.pyplot(fig_shap)
            plt.close(fig_shap)

        # Full-width 7-Day Forecast Trend
        st.divider()
        st.subheader("📅 7-Day Real-Time Flood Probability & Rainfall Forecast")
        chart_df = forecast_df[["date", "flood_chance_pct", "precipitation", "river_discharge"]].copy()
        chart_df["date_str"] = pd.to_datetime(chart_df["date"]).dt.strftime("%b %d")

        c1, c2 = st.columns(2)
        with c1:
            fig1, ax1 = plt.subplots(figsize=(6.5, 3.2))
            ax1.plot(chart_df["date_str"], chart_df["flood_chance_pct"], marker="o", color="#d92d20", lw=2.2)
            ax1.fill_between(chart_df["date_str"], chart_df["flood_chance_pct"], color="#d92d20", alpha=0.15)
            ax1.set_ylim(0, 105)
            ax1.set_ylabel("Flood Chance (%)")
            ax1.set_title("7-Day Flood Probability Forecast")
            plt.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)

        with c2:
            fig2, ax2 = plt.subplots(figsize=(6.5, 3.2))
            ax2.bar(chart_df["date_str"], chart_df["precipitation"], color="#2e90fa", label="Rainfall (mm)")
            ax2.set_ylabel("Rainfall (mm)")
            ax2.set_title("7-Day Forecasted Precipitation")
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

    with tab_eda:
        st.subheader("Model Evaluation Comparison (Unseen 20% Test Set)")
        if METRICS_PATH.exists():
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                metrics_data = json.load(f)
            mdf = pd.DataFrame(metrics_data["models"]).drop(columns=["confusion_matrix"])
            st.dataframe(mdf, use_container_width=True, hide_index=True)

        st.subheader("EDA (Before & After Preprocessing) and Model Diagnostics")
        figure_files = sorted(FIGURES_DIR.glob("*.png"))
        for i in range(0, len(figure_files), 2):
            cols = st.columns(2)
            for col, img_path in zip(cols, figure_files[i : i + 2]):
                col.image(str(img_path), caption=img_path.stem.replace("_", " ").title(), use_container_width=True)


if __name__ == "__main__":
    main()
