"""Train GPU XGBoost model + Random Forest & Logistic Regression baselines, and evaluate metrics."""

from __future__ import annotations

import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    CLEAN_DATASET_CSV,
    FEATURE_LIST_PATH,
    FIGURES_DIR,
    METRICS_PATH,
    MODEL_FEATURES,
    MODELS_DIR,
    SCALER_PATH,
    TARGET_COLUMN,
    XGB_MODEL_PATH,
)

sns.set_theme(style="whitegrid")


def evaluate_model(name: str, model: object, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, object]:
    """Compute Accuracy, Precision, Recall, F1 (F-measure), ROC-AUC, and Confusion Matrix."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "y_prob": y_prob,
        "y_pred": y_pred,
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_DATASET_CSV)
    X = df[MODEL_FEATURES].copy()
    y = df[TARGET_COLUMN].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Apply SMOTE only on training set to handle flood/non-flood class imbalance cleanly
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)

    print(f"Train samples (raw): {len(y_train)} | (SMOTE): {len(y_train_bal)} | Test samples: {len(y_test)}")

    # 1. Logistic Regression baseline
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train_bal, y_train_bal)

    # 2. Random Forest baseline
    rf_model = RandomForestClassifier(n_estimators=250, max_depth=14, n_jobs=-1, random_state=42)
    rf_model.fit(X_train_bal, y_train_bal)

    # 3. GPU-accelerated XGBoost (RTX 3050 CUDA)
    xgb_model = xgb.XGBClassifier(
        n_estimators=450,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.5,
        tree_method="hist",
        device="cuda",
        eval_metric="logloss",
        random_state=42,
    )
    xgb_model.fit(
        X_train_bal,
        y_train_bal,
        eval_set=[(X_test_scaled, y_test)],
        verbose=False,
    )

    results = [
        evaluate_model("Logistic Regression", lr_model, X_test_scaled, y_test),
        evaluate_model("Random Forest", rf_model, X_test_scaled, y_test),
        evaluate_model("XGBoost (GPU CUDA)", xgb_model, X_test_scaled, y_test),
    ]

    # Print comparison table
    summary_rows = [
        {k: v for k, v in r.items() if k not in ("y_prob", "y_pred", "confusion_matrix")}
        for r in results
    ]
    summary_df = pd.DataFrame(summary_rows)
    print("\n=== Model Evaluation Comparison ===")
    print(summary_df.to_string(index=False))

    xgb_res = results[-1]
    print("\n=== XGBoost Classification Report ===")
    print(classification_report(y_test, xgb_res["y_pred"], target_names=["No Flood", "Flood"]))

    # Save artifacts
    xgb_model.save_model(XGB_MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    with open(FEATURE_LIST_PATH, "w", encoding="utf-8") as f:
        json.dump(MODEL_FEATURES, f, indent=2)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "models": [
                    {k: v for k, v in r.items() if k not in ("y_prob", "y_pred")} for r in results
                ],
                "train_size": int(len(y_train)),
                "train_smote_size": int(len(y_train_bal)),
                "test_size": int(len(y_test)),
            },
            f,
            indent=2,
        )

    # Plot 1: Confusion Matrix for XGBoost
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = np.array(xgb_res["confusion_matrix"])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Flood (0)", "Flood (1)"],
        yticklabels=["No Flood (0)", "Flood (1)"],
        ax=ax,
    )
    ax.set_title("XGBoost (GPU) Confusion Matrix on Unseen Test Set")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_xgboost_confusion_matrix.png", dpi=160)
    plt.close(fig)

    # Plot 2: ROC Curve Comparison
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for r in results:
        fpr, tpr, _ = roc_curve(y_test, r["y_prob"])
        ax.plot(fpr, tpr, lw=2, label=f"{r['model']} (AUC = {r['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("ROC Curve Comparison Across Models")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "08_roc_curve_comparison.png", dpi=160)
    plt.close(fig)

    # Plot 3: Feature Importance
    imp_df = pd.DataFrame(
        {"feature": MODEL_FEATURES, "importance": xgb_model.feature_importances_}
    ).sort_values("importance", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(data=imp_df.head(12), y="feature", x="importance", hue="feature", legend=False, palette="viridis", ax=ax)
    ax.set_title("Top 12 XGBoost Feature Importances")
    ax.set_xlabel("Gain / Importance")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "09_xgboost_feature_importance.png", dpi=160)
    plt.close(fig)

    print(f"\nSaved XGBoost model to: {XGB_MODEL_PATH}")
    print(f"Saved evaluation figures to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
