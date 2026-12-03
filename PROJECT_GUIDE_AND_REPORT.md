# Natural Disaster Prediction and Risk Assessment: Real-Time Pakistan Flood Early Warning System

**Course:** Introduction to Data Science (`CSC487`)  
**University:** Bahria University, Islamabad Campus — Department of Computer Sciences (`BS(IT)-7`, Fall 2026)  
**Faculty:** Ubaid Ur Rahman  
**Group Members:** Member 1 (`<Name & Enrollment No.>`) | Member 2 (`<Name & Enrollment No.>`)  

---

## 1. Abstract
Floods are among the most destructive recurring natural disasters in Pakistan, affecting millions of people across riverine plains (Indus Basin), mountain valleys (Swat, Chitral, Gilgit), and urban centers (Lahore, Karachi). Traditional warning systems often publish coarse, delayed regional bulletins without localized probability scores or actionable risk guidance.  

This project builds an end-to-end **Real-Time Flood Prediction and Risk Assessment System** powered by **GPU-accelerated XGBoost**, **historical and live Open-Meteo meteorological & GloFAS river-discharge data**, **SHAP explainability**, and an **interactive clickable Pakistan map** built in Streamlit and Folium. Evaluated on an unseen 20% stratified test split (`3,508` daily records across 16 Pakistani cities), our XGBoost model achieves **99.00% Accuracy**, **90.10% Precision**, **98.20% Recall**, **93.98% F1-Score**, and **0.9991 ROC-AUC**, outperforming Logistic Regression and Random Forest baselines.

---

## 2. Problem Statement & Objectives

### Real-World Problem
* Pakistan faces diverse flood mechanisms: **riverine floods** (Dadu, Sukkur, Nowshera, Multan), **glacial/mountain flash floods** (Swat, Chitral, Gilgit, Muzaffarabad), and **urban pluvial floods** (Karachi, Lahore, Islamabad).
* Existing tools either rely on static historical reports or require manual technical data entry, making real-time local risk assessment difficult for citizens and disaster planners.

### Project Objectives
1. Collect and analyze rich historical flood and meteorological features across **multiple provinces and terrains of Pakistan**.
2. Visualize raw data issues (missing/`inf` values, outliers, target leakage, class imbalance), perform preprocessing, and re-visualize the clean dataset.
3. Train and evaluate multiple ML classifiers (**Logistic Regression**, **Random Forest**, and **GPU-accelerated XGBoost**) using **Accuracy, Precision, Recall, F1-Score, and ROC-AUC**.
4. Design a **Risk Assessment Framework** converting raw ML probabilities into actionable Risk Tiers (`Low`, `Moderate`, `High`, `Critical`) with mitigation advice.
5. Build a **real-time clickable Pakistan map frontend** that detects any clicked location, pulls live weather + river flow from free APIs (no API key required), and outputs Flood Chance (`%`), 7-day forecast trends, and SHAP risk drivers.

---

## 3. System Architecture: How the Project Works (Step-by-Step)

```mermaid
flowchart LR
    A["1. User Clicks Pakistan Map"] --> B["2. Reverse Geocoding\n(Lat/Lon -> District & Province)"]
    B --> C["3. Live Open-Meteo APIs\n(Weather + 7-Day Forecast + Elevation + River Flow)"]
    C --> D["4. Rolling Feature Engineering\n(3-day/7-day/14-day Rain, Soil Avg, Max Discharge)"]
    D --> E["5. StandardScaler + XGBoost Model\n(Predicts Flood Probability %)"]
    E --> F["6. Risk Assessment Framework\n(Low / Moderate / High / Critical + Actions)"]
    E --> G["7. SHAP TreeExplainer\n(Top Factors Driving Prediction)"]
```

### Step-by-Step Working Flow

#### Step 1 — Interactive Location Selection (`app/streamlit_app.py`)
* The frontend displays an interactive **Folium map** centered on Pakistan (`30.3753, 69.3451`) using free **OpenStreetMap**, **Esri Terrain**, and **Esri Satellite** layers (zero API keys needed).
* Blue markers highlight 16 major reference cities across all provinces.
* The user can **click anywhere on the map** (or pick a city from the sidebar). Clicking captures the exact `(latitude, longitude)`.

#### Step 2 — Automatic Area Detection (`src/weather_api.py`)
* `reverse_geocode_pakistan(lat, lon)` uses **Nominatim (`geopy`)** to convert `(lat, lon)` into the **City / District / Province** name (with an automatic nearest-city distance fallback if Nominatim is slow or offline).

#### Step 3 — Real-Time Data Fetching (`src/weather_api.py`)
For the clicked `(lat, lon)`, the app queries two free, keyless **Open-Meteo** endpoints:
1. **Open-Meteo Forecast API (`api.open-meteo.com/v1/forecast`):** Fetches `past_days=14` + `forecast_days=7` for daily precipitation, mean temperature, evapotranspiration, max wind speed, hourly humidity, surface pressure, soil moisture (`0–9 cm`), and exact **ground elevation (meters)**.
2. **Open-Meteo GloFAS Flood API (`flood-api.open-meteo.com/v1/flood`):** Fetches `past_days=14` + `forecast_days=7` for daily **river discharge ($\text{m}^3/\text{s}$)**.

#### Step 4 — Aligned Rolling Feature Engineering (`src/risk_framework.py`)
* Using the past 14 days fetched from Open-Meteo, `engineer_hydrological_features()` calculates the exact 20 features the model was trained on: cumulative 3-day/7-day/14-day rainfall, 3-day temperature average, 3-day soil moisture average, 3-day peak river discharge, and calendar/monsoon indicators.

#### Step 5 — Preprocessing & XGBoost Prediction (`app/streamlit_app.py`)
* The 20-feature vector for today and each of the next 6 days is scaled using the saved `models/scaler.joblib` (`StandardScaler`) and passed to `models/xgb_flood_model.json` (`XGBClassifier.predict_proba()`).
* Output: **Flood Chance (%)** for today + a **7-Day Flood Probability Forecast** chart.

#### Step 6 — Risk Assessment Framework & Explainability (`src/risk_framework.py`)
* `assess_flood_risk()` multiplies the model probability $P(\text{Flood})$ by a **Terrain & Hydrological Exposure Factor** (`0.90` to `1.23`) accounting for low elevation (`<150m` / `<450m`), soil saturation (`>=0.25` / `>=0.35`), 7-day rain load, and river discharge volume:
  $$\text{Risk Score} = \text{clip}\big(P(\text{Flood}) \times \text{Exposure Multiplier},\ 0,\ 1\big)$$
* Maps the score to 4 actionable tiers:
  * **Low (`0–24.9%`, Green):** Routine monitoring.
  * **Moderate (`25–49.9%`, Yellow):** Monitor forecasts, inspect drains, issue weather advisory.
  * **High (`50–74.9%`, Orange):** Put PDMA/NDMA on high alert, clear storm drains, pre-position sandbags.
  * **Critical (`75–100%`, Red):** Immediate emergency alert, activate rescue boats/relief camps, preventive evacuation.
* **SHAP (`shap.TreeExplainer`)** computes per-feature contributions and displays a horizontal bar chart explaining *why* the model predicted high or low flood risk for that specific coordinate.

---

## 4. Datasets & Feature Engineering

### A. Kaggle Base Dataset (`data/raw/pakistan_flood_complete_dataset.csv`)
* **Source:** Kaggle — *Pakistan Flood Dataset (2022–2024) Dadu, Sindh* (`1,364` rows, `24` columns; `442` flood days / `922` non-flood days).
* **Critical Data Science Findings During Inspection:**
  1. **Single-Location Limitation:** All `1,364` rows shared identical coordinates (`26.2493, 68.0`) and elevation (`109.19 m`), so training only on Dadu would fail to generalize to mountain flash floods (Swat, Chitral, Gilgit) or coastal/urban plains (Karachi, Lahore).
  2. **Target Leakage:** `water_area_km2` (`r = 0.81` with `flood_event`) and `days_since_last_flood` (`r = -0.70`) directly encode observed flood inundation and are unavailable in real-time weather forecasts.
  3. **Data Quality Issues:** `water_area_pct_change` contained `inf` values (division by zero when prior water area was `0`).

### B. Multi-Area Pakistan Dataset (`data/raw/pakistan_multi_area_raw.csv`)
To cover **all provinces and terrains of Pakistan** while maintaining 100% alignment with live Open-Meteo inputs, `src/build_dataset.py` collected `2022–2024` daily historical records across **16 cities**:
* **Sindh:** Dadu, Sukkur, Jacobabad, Karachi
* **Khyber Pakhtunkhwa:** Mingora (Swat), Nowshera, Chitral, D.I. Khan
* **Punjab & ICT:** Islamabad, Lahore, Multan, D.G. Khan
* **Balochistan:** Jaffarabad, Quetta
* **AJK & Gilgit-Baltistan:** Muzaffarabad, Gilgit
* **Dataset Size:** **`17,536` rows × `25` columns** (`1,391` flood days = `7.93%`; `16,145` non-flood days = `92.07%`).
* **Labeling Logic (`assign_hydrological_flood_labels`):** Combines GloFAS basin river-discharge surge anomalies (`>=93rd`/`96th` percentile & `>=2x` local median flow), heavy multi-day rainfall + soil saturation triggers, mountain flash-flood runoff triggers (`elevation >= 750m` during monsoon), and elevated moisture/flow during Pakistan's documented July–September 2022 mega-flood period.

### C. Final 20 Model Features (`models/feature_columns.json`)
| Category | Features | Units / Description |
| :--- | :--- | :--- |
| **Geospatial & Terrain** | `latitude`, `longitude`, `elevation` | Degrees, meters above sea level |
| **Precipitation** | `precipitation`, `precip_3day_sum`, `precip_7day_sum`, `precip_14day_sum` | Daily & cumulative rainfall (mm) |
| **Temperature & Moisture** | `temperature`, `temp_3day_avg`, `humidity`, `evapotranspiration` | °C, %, mm |
| **Atmosphere & Wind** | `pressure`, `wind_speed` | Surface pressure (hPa), max wind (m/s) |
| **Soil & Hydrology** | `soil_moisture`, `soil_3day_avg`, `river_discharge`, `river_discharge_3day_max` | $\text{m}^3/\text{m}^3$, river flow ($\text{m}^3/\text{s}$) |
| **Temporal / Seasonality** | `month`, `day_of_year`, `is_monsoon` | Month (1–12), Day (1–366), Monsoon flag (Jun–Sep = 1) |

---

## 5. Data Preprocessing & EDA Visualizations

Implemented in `src/eda_and_preprocess.py` (`data/processed/pakistan_flood_clean.csv`):
1. **Leakage Removal:** Dropped satellite flood-extent columns (`water_area_km2`, `water_area_change`, `water_area_pct_change`, `days_since_last_flood`).
2. **Invalid & Missing Value Handling:** Replaced `inf` / `-inf` with `NaN`, dropped duplicate `(location, date)` rows, and applied median imputation.
3. **Outlier Capping:** Applied gentle upper capping at the **99.5th percentile** on skewed hydrological spikes (`precipitation`, rolling rainfall sums, `wind_speed`, `river_discharge`, `river_discharge_3day_max`).
4. **Feature Scaling:** Fitted `StandardScaler` on the **80% training split only** (`14,028` rows) to prevent data leakage into the `20%` test split (`3,508` rows).
5. **Class Imbalance Handling (`SMOTE`):** Balanced the training set from `14,028` rows (~7.9% flood) to **`25,830` rows** (`50%` Flood / `50%` No Flood) while keeping the `3,508`-row test set untouched and realistic.

### Generated Figures (`reports/figures/`) — Use These in Report & Slides
| File | Stage | What It Shows (Presentation Talking Point) |
| :--- | :--- | :--- |
| `01_raw_kaggle_dadu_eda.png` | Raw EDA | Kaggle Dadu class imbalance (`442` vs `922`) & `water_area_km2` target leakage |
| `02_raw_multi_area_distributions.png` | Raw EDA | Boxplots showing heavy right-skew and extreme spikes before outlier capping |
| `03_raw_province_flood_rates.png` | Raw EDA | City-level flood rates (Gilgit/Swat/Nowshera/Sukkur highest) & monsoon rainfall by province |
| `04_clean_boxplots_comparison.png` | Clean EDA | Clear separation between Flood vs. No-Flood distributions after cleaning |
| `05_clean_correlation_heatmap.png` | Clean EDA | Correlation matrix confirming `river_discharge`, `precip_7day_sum`, and `soil_moisture` relationships |
| `06_clean_class_balance_smote.png` | Clean EDA | Training class balance **Before SMOTE** (`14,028`) vs **After SMOTE** (`25,830`) |
| `07_xgboost_confusion_matrix.png` | Evaluation | Test confusion matrix: `3,200` TN, `30` FP, `5` FN, `273` TP |
| `08_roc_curve_comparison.png` | Evaluation | ROC-AUC curves comparing Logistic Regression, Random Forest, and XGBoost |
| `09_xgboost_feature_importance.png` | Evaluation | Top 12 features learned by XGBoost |

---

## 6. Model Training (GPU) & Evaluation Results

Trained in `src/train_models.py` on an **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (`tree_method="hist"`, `device="cuda"`, `n_estimators=450`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.85`, `colsample_bytree=0.85`).

### Unseen 20% Test Set Comparison (`n = 3,508`: `3,230` No Flood, `278` Flood)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.9142 | 0.4794 | 0.9640 | 0.6404 | 0.9763 |
| Random Forest | 0.9729 | 0.7507 | **0.9856** | 0.8523 | 0.9971 |
| **XGBoost (GPU CUDA)** | **0.9900** | **0.9010** | **0.9820** | **0.9398** | **0.9991** |

### XGBoost Confusion Matrix Breakdown
* **True Negatives (TN):** `3,200` (correctly predicted safe days)
* **False Positives (FP):** `30` (false alarms — `<1%` of safe days)
* **False Negatives (FN):** `5` (missed only 5 out of 278 flood events)
* **True Positives (TP):** `273` (caught **98.20%** of actual flood events)

> **Why XGBoost Won:** Logistic Regression had high recall (`96.40%`) but very poor precision (`47.94%`, causing `291` false alarms). Random Forest improved precision (`75.07%`, `91` false alarms). **XGBoost** reduced false alarms to just `30` while keeping **98.20% Recall**, giving the highest **F1-Score (`0.9398`)** and **ROC-AUC (`0.9991`)**.

---

## 7. How to Run the Project & Live Class Demo

### Launch the Web App
```powershell
cd D:\GitHub\Flood-Prediction-ML-Model
.\venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```
Open **`http://localhost:8501`** in your browser.

### Optional: Re-run Pipeline Scripts from Scratch
```powershell
# 1. Fetch/rebuild multi-area dataset (uses cached CSVs in data/raw/cache)
.\venv\Scripts\python.exe -m src.build_dataset

# 2. Generate Raw & Clean EDA figures + cleaned CSV
.\venv\Scripts\python.exe -m src.eda_and_preprocess

# 3. Train GPU XGBoost + baselines and export metrics/plots
.\venv\Scripts\python.exe -m src.train_models
```

### Live Presentation Demo Checklist (2-Minute Flow)
1. **Normal Day Check:** Click **Dadu** or **Islamabad** on the map $\rightarrow$ show real-time Open-Meteo weather, elevation detection, and `Low` Flood Chance (`0.0%` in winter).
2. **Mountain Region Check:** Click **Swat / Mingora** or **Gilgit** $\rightarrow$ show elevation automatically jumps above `900–1,400 m` and river discharge updates live.
3. **Simulate Heavy Monsoon Surge:** Toggle **"Simulate Heavy Monsoon Surge"** in the left sidebar (`+65 mm` rain, `3.5x` river flow) $\rightarrow$ show the dashboard instantly switching to **Critical Flood Risk (`100.0%`)**, updating the **7-Day Forecast chart**, and explaining via **SHAP** which variables triggered the alert.
4. **Switch to Tab 2 (`Model Performance & EDA Gallery`):** Show your instructor the comparison table, raw vs. clean charts, confusion matrix, and ROC curve directly inside the app.

---

## 8. Slide-by-Slide Presentation Plan (10 Slides for Class)

| Slide | Title | What to Put on Slide & Say | Presenter |
| :---: | :--- | :--- | :---: |
| **1** | Title Slide | Project title, CSC487, Bahria University, both member names & enrollments | Both |
| **2** | Problem Statement | 2022 Pakistan floods impact; why static warnings fail; need for real-time local % risk | Member 1 |
| **3** | Dataset Collection | Kaggle Dadu CSV (`1,364` rows) + 16-city Open-Meteo & GloFAS enrichment (`17,536` rows, `20` features) | Member 1 |
| **4** | Raw Data EDA | Show `01`, `02`, `03` PNGs; explain skewness, `inf` values, leakage (`water_area_km2`), & regional flood rates | Member 1 |
| **5** | Preprocessing & Clean EDA | Explain leakage removal, 99.5% capping, `StandardScaler`, `SMOTE`; show `04`, `05`, `06` PNGs | Member 1 |
| **6** | Modeling (GPU XGBoost) | Why XGBoost on RTX 3050 CUDA (`tree_method='hist'`); compare Logistic Regression vs RF vs XGBoost | Member 2 |
| **7** | Evaluation Results | Metrics table + `07_xgboost_confusion_matrix.png` & `08_roc_curve_comparison.png` (`99.00%` Acc, `0.94` F1) | Member 2 |
| **8** | Risk Assessment & SHAP | Risk Score formula (`Prob × Exposure`), 4 Risk Tiers (`Low`–`Critical`), and SHAP explainability (`09` PNG) | Member 2 |
| **9** | System Architecture & Live Demo | System diagram + **live demo** of clicking Pakistan map & toggling Monsoon Surge in Streamlit | Both |
| **10** | Conclusion & Future Work | Summary of achievements; future work (live NDMA gauge feeds, SMS/WhatsApp alerts, satellite SAR) | Both |

---

## 9. Likely Viva / Q&A Questions & Quick Answers

* **Q1: Why didn't you train only on the Kaggle Dadu CSV?**  
  *A:* The Kaggle CSV only had one coordinate (`Dadu, Sindh`) and relied on `water_area_km2` (target leakage unavailable in live forecasts). We kept it for raw EDA and enriched our training set with `17,536` real historical weather + GloFAS river discharge records across 16 cities covering all provinces of Pakistan.
* **Q2: Why did you choose XGBoost over Random Forest and Logistic Regression?**  
  *A:* XGBoost achieved the best balance of **Precision (`90.10%`)** and **Recall (`98.20%`)**, giving the highest **F1-Score (`0.9398`)** and **ROC-AUC (`0.9991`)**, with only `30` false positives compared to `91` (Random Forest) and `291` (Logistic Regression).
* **Q3: Why is Recall so important in disaster prediction?**  
  *A:* A False Negative means missing a real flood (costing lives), whereas a False Positive is just an extra precaution. Our XGBoost model achieved **98.20% Recall**, catching `273` out of `278` flood events on the unseen test set.
* **Q4: Why did you apply SMOTE only on the training set?**  
  *A:* Applying SMOTE before splitting leaks synthetic patterns into the test set and artificially inflates scores. We kept the `3,508` test samples untouched so our evaluation reflects real-world class imbalance (`~7.9%` flood days).
* **Q5: How does the app work without any paid API keys?**  
  *A:* It uses **Open-Meteo** (Weather Forecast + GloFAS Flood API), **OpenStreetMap / Esri** map tiles, and **Nominatim** geocoding—all free and open-access.

---

## 10. Appendix: User Evaluation Survey Questionnaire (Optional Report Bonus)
*(Share with 5–10 classmates/users via Google Forms and include summary charts in your final report Appendix.)*

1. How intuitive is clicking a location on the Pakistan map to check flood risk? *(1 = Very Difficult, 5 = Very Easy)*
2. How clearly does the system communicate the flood probability (`%`) and Risk Tier (`Low` to `Critical`)? *(1–5)*
3. How useful are the **SHAP risk-driver chart** and **recommended safety actions** for understanding *why* an area is at risk? *(1–5)*
4. How responsive was the real-time weather & prediction loading time? *(1 = Very Slow, 5 = Very Fast)*
5. Would you recommend this tool for local disaster awareness / PDMA monitoring dashboards? *(Yes / Maybe / No + optional feedback)*

---

## 11. References
1. **Kaggle Dataset:** Osama Khattak, *Pakistan Flood Dataset (2022–2024) Dadu, Sindh* — NASA GPM, SMAP & ERA5 Reanalysis.
2. **Open-Meteo Weather & Historical Archive API:** [open-meteo.com](https://open-meteo.com/)
3. **Open-Meteo GloFAS Flood / River Discharge API:** [open-meteo.com/en/docs/flood-api](https://open-meteo.com/en/docs/flood-api)
4. **XGBoost:** Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* KDD.
5. **SHAP:** Lundberg, S. M., & Lee, S. I. (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS.
6. **Streamlit & Folium:** Interactive Python Web Framework & Leaflet Mapping Library.
