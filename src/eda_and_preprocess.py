"""Raw EDA, Data Preprocessing, and Clean Data Visualizations for CSC487."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split

from src.config import (
    CLEAN_DATASET_CSV,
    DATA_PROCESSED_DIR,
    FIGURES_DIR,
    KAGGLE_DADU_CSV,
    MODEL_FEATURES,
    MULTI_AREA_RAW_CSV,
    TARGET_COLUMN,
)

sns.set_theme(style="whitegrid", palette="deep")


def plot_raw_kaggle_eda(kdf: pd.DataFrame) -> None:
    """Visualize the raw Kaggle Dadu dataset and highlight leakage/outliers."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    sns.countplot(data=kdf, x="flood_event", hue="flood_event", legend=False, ax=axes[0], palette=["#2e90fa", "#f04438"])
    axes[0].set_title("Raw Kaggle Dadu: Class Distribution")
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["No Flood (0)", "Flood (1)"])

    sns.boxplot(data=kdf, x="flood_event", y="water_area_km2", hue="flood_event", legend=False, ax=axes[1], palette=["#2e90fa", "#f04438"])
    axes[1].set_title("Kaggle Dadu: Satellite Water Area (Leakage Feature)")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["No Flood (0)", "Flood (1)"])

    sns.histplot(data=kdf, x="precipitation", hue="flood_event", bins=30, kde=True, ax=axes[2])
    axes[2].set_title("Raw Kaggle Dadu: Precipitation Distribution")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_raw_kaggle_dadu_eda.png", dpi=160)
    plt.close(fig)


def plot_raw_multi_area_eda(raw_df: pd.DataFrame) -> None:
    """Visualize raw multi-area Pakistan dataset before preprocessing."""
    key_cols = ["precipitation", "precip_7day_sum", "river_discharge", "soil_moisture"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, col in zip(axes.flat, key_cols):
        sns.boxplot(x=raw_df[col], ax=ax, color="#4e79a7")
        ax.set_title(f"Raw Distribution (Before Cleaning): {col}")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_raw_multi_area_distributions.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    city_rates = (
        raw_df.groupby("location", as_index=False)["flood_event"]
        .mean()
        .sort_values("flood_event", ascending=False)
    )
    city_rates["flood_pct"] = city_rates["flood_event"] * 100.0
    sns.barplot(data=city_rates, y="location", x="flood_pct", hue="location", legend=False, ax=axes[0], palette="Reds_r")
    axes[0].set_title("Historical Flood Event Rate (%) by Pakistan City")
    axes[0].set_xlabel("Flood Days (%)")
    axes[0].set_ylabel("")

    prov_rain = (
        raw_df[raw_df["is_monsoon"] == 1]
        .groupby("province", as_index=False)["precipitation"]
        .mean()
        .sort_values("precipitation", ascending=False)
    )
    sns.barplot(data=prov_rain, y="province", x="precipitation", hue="province", legend=False, ax=axes[1], palette="Blues_r")
    axes[1].set_title("Mean Monsoon Daily Precipitation (mm) by Province")
    axes[1].set_xlabel("Mean Daily Rainfall (mm)")
    axes[1].set_ylabel("")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_raw_province_flood_rates.png", dpi=160)
    plt.close(fig)


def preprocess_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean inf/missing values, remove duplicates, and cap extreme outliers."""
    df = raw_df.copy()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Drop duplicate city-date rows if any
    if {"location", "date"}.issubset(df.columns):
        df.drop_duplicates(subset=["location", "date"], inplace=True)

    # Median imputation for numeric model features
    for col in MODEL_FEATURES:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # Gentle quantile capping (0.1% - 99.5%) on continuous weather/discharge spikes
    cap_cols = [
        "precipitation",
        "precip_3day_sum",
        "precip_7day_sum",
        "precip_14day_sum",
        "wind_speed",
        "river_discharge",
        "river_discharge_3day_max",
    ]
    for col in cap_cols:
        upper = float(df[col].quantile(0.995))
        df[col] = df[col].clip(lower=0.0, upper=upper)

    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)
    return df.reset_index(drop=True)


def plot_clean_data_eda(clean_df: pd.DataFrame) -> None:
    """Visualize clean dataset after preprocessing and SMOTE balancing."""
    key_cols = ["precipitation", "precip_7day_sum", "river_discharge", "soil_moisture"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, col in zip(axes.flat, key_cols):
        sns.boxplot(data=clean_df, x=TARGET_COLUMN, y=col, hue=TARGET_COLUMN, legend=False, ax=ax, palette=["#2e90fa", "#f04438"])
        ax.set_title(f"Clean Feature vs Flood Event: {col}")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["No Flood (0)", "Flood (1)"])
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_clean_boxplots_comparison.png", dpi=160)
    plt.close(fig)

    corr_cols = [
        "elevation",
        "precipitation",
        "precip_3day_sum",
        "precip_7day_sum",
        "soil_moisture",
        "temperature",
        "humidity",
        "pressure",
        "river_discharge",
        "river_discharge_3day_max",
        "is_monsoon",
        TARGET_COLUMN,
    ]
    corr = clean_df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(11, 8.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, linewidths=0.4)
    ax.set_title("Clean Dataset Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_clean_correlation_heatmap.png", dpi=160)
    plt.close(fig)

    # Demonstrate class balance before vs after SMOTE on training split
    X = clean_df[MODEL_FEATURES]
    y = clean_df[TARGET_COLUMN]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    smote = SMOTE(random_state=42)
    _, y_res = smote.fit_resample(X_train, y_train)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.countplot(x=y_train, hue=y_train, legend=False, ax=axes[0], palette=["#2e90fa", "#f04438"])
    axes[0].set_title(f"Training Set Before SMOTE (n={len(y_train)})")
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["No Flood (0)", "Flood (1)"])

    sns.countplot(x=y_res, hue=y_res, legend=False, ax=axes[1], palette=["#2e90fa", "#f04438"])
    axes[1].set_title(f"Training Set After SMOTE (n={len(y_res)})")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["No Flood (0)", "Flood (1)"])

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "06_clean_class_balance_smote.png", dpi=160)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if KAGGLE_DADU_CSV.exists():
        kdf = pd.read_csv(KAGGLE_DADU_CSV)
        plot_raw_kaggle_eda(kdf)
        print("Saved raw Kaggle Dadu EDA chart.")

    raw_df = pd.read_csv(MULTI_AREA_RAW_CSV)
    print(f"Loaded multi-area raw dataset: {raw_df.shape}")
    plot_raw_multi_area_eda(raw_df)
    print("Saved raw multi-area EDA charts.")

    clean_df = preprocess_dataset(raw_df)
    clean_df.to_csv(CLEAN_DATASET_CSV, index=False)
    print(f"Saved clean dataset: {CLEAN_DATASET_CSV} ({clean_df.shape})")

    plot_clean_data_eda(clean_df)
    print("Saved clean data EDA charts.")


if __name__ == "__main__":
    main()
