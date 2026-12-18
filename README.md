<div align="center">

# Atmos — Weather Time-Series Forecasting & ML Web Application

**End-to-end weather analytics, time-series forecasting, and multi-city machine learning web platform built on 10 years of Open-Meteo historical data.**

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Django](https://img.shields.io/badge/Django-4.2–5.x-092E20?style=for-the-badge&logo=django&logoColor=white)](https://www.djangoproject.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![statsmodels](https://img.shields.io/badge/statsmodels-ARIMAX%20%2F%20SARIMA-150458?style=for-the-badge)](https://www.statsmodels.org/)
[![Chart.js](https://img.shields.io/badge/Chart.js-4.4-FF6384?style=for-the-badge&logo=chartdotjs&logoColor=white)](https://www.chartjs.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

[Live Demo](https://nouramaherelamin-weather-ts.duckdns.org) · [API Playground](https://nouramaherelamin-weather-ts.duckdns.org/api/) · [Swagger UI](https://nouramaherelamin-weather-ts.duckdns.org/api/swagger/) · [OpenAPI Spec](https://nouramaherelamin-weather-ts.duckdns.org/api/openapi.json)

</div>

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement & Objectives](#problem-statement--objectives)
3. [Key Features](#key-features)
4. [Analytical Outputs & Visual Documentation](#analytical-outputs--visual-documentation)
5. [Technology Stack](#technology-stack)
6. [System Architecture](#system-architecture)
7. [How the System Works](#how-the-system-works)
8. [Core Technical Implementation & Results](#core-technical-implementation--results)
9. [My Role & Contributions](#my-role--contributions)
10. [Project Structure](#project-structure)
11. [Installation & Setup](#installation--setup)
12. [Configuration & Environment Variables](#configuration--environment-variables)
13. [Usage & REST API Reference](#usage--rest-api-reference)
14. [Testing & Verification](#testing--verification)
15. [Deployment](#deployment)
16. [Limitations & Future Improvements](#limitations--future-improvements)
17. [Author & Contact](#author--contact)

---

## Project Overview

**Atmos** is a full-lifecycle data science and machine learning engineering project that transforms **10 years of hourly historical weather observations** (2016-10-16 to 2026-10-15) into a production-ready **Django web application and REST API** for 7-day temperature forecasting across **Cairo**, **Alexandria**, and **Aswan**.

The repository connects three cohesive stages:

| Stage | Scope | Primary Artifacts |
| :--- | :--- | :--- |
| **Stage 1 — Data Ingestion & EDA (Task 4)** | Fetches 10 years of hourly UTC weather data from the Open-Meteo Archive API in cached yearly chunks, cleans anomalies and outliers, aggregates to daily granularity, and analyzes trend, seasonality, decomposition, and stationarity. | `notebooks/Task4_Weather_API_EDA.ipynb`, `scripts/task4_data_eda.py`, `outputs/summary_task4.md` |
| **Stage 2 — Statistical & Deep Time-Series Forecasting (Task 5)** | Applies strict chronological splitting (last 90 days hold-out), ADF/KPSS stationarity diagnostics, ARIMAX with yearly Fourier terms, monthly SARIMA, walk-forward validation, baselines, and optional RNN/LSTM models. | `notebooks/Task5_Time_Series_Forecasting.ipynb`, `scripts/task5_forecasting.py`, `outputs/conclusion_task5.md` |
| **Stage 3 — Production ML Web App & API (Atmos)** | Trains 63 direct multi-horizon scikit-learn models (3 model families × 7 horizons × 3 cities) and serves them via a stateless Django application with interactive forecasting, explainability, climate insights, CSV batch inference, and OpenAPI 3 / Swagger UI documentation. | `scripts/train_app_models.py`, `django_app/` |

---

## Problem Statement & Objectives

Raw meteorological archives are difficult for end users and downstream applications to interpret or operationalize without reliable preprocessing, leakage-free validation, and accessible serving interfaces.

This project addresses four concrete objectives:

1. **Build a reproducible weather data pipeline** that handles API rate limits, enforces strict UTC hourly frequency, preserves data integrity via winsorization rather than deletion, and scales cleanly to new cities.
2. **Establish rigorous time-series baselines and statistical models** using chronological train/test splits, walk-forward validation, and honest comparison against strong persistence and climatology baselines.
3. **Operationalize multi-horizon ML forecasting** in a lightweight, stateless web application with 95% prediction intervals, per-feature explainability, and out-of-range input warnings.
4. **Expose clean developer interfaces** via a rate-limited JSON API, interactive browser playground, OpenAPI 3.0.3 specification, and CSV batch processing.

---

## Key Features

### Forecasting & Explainability
- **7-Day Direct Multi-Horizon Forecasts**: Predicts daily mean temperature for days `+1` through `+7` alongside a **95% prediction interval** and the **smoothed seasonal normal** (climatology).
- **Multi-Model Selection**: Supports **Ridge Regression**, **Gradient Boosting**, **Random Forest**, or **Best (auto)** selection based on day-1 hold-out MAE.
- **"Why This Prediction?" Feature Attribution**: Quantifies how much each input group (temperature, humidity, wind speed, pressure, and time of year) shifts tomorrow's forecast relative to training-set averages.
- **Out-of-Range Guardrails**: Automatically flags any input falling outside the historical training distribution.

### Live Data & Multi-City Support
- **One-Click Real Observations**: The **"Use latest real data"** action queries `/api/latest/` (backed by Open-Meteo's Forecast API with a 30-minute cache) to populate the form with the latest complete UTC day and overlay recent history on the chart.
- **Multi-City Architecture**: Ships with pre-trained bundles for **Cairo**, **Alexandria**, and **Aswan**, with city-specific photographic backdrops (`cairo.jpg`, `alexandria.jpg`, `aswan.jpg`) that update dynamically on city selection. Adding a new city requires a single entry in `config.py`.

### Analytics, Batch Processing & UX
- **Climate Insights Dashboard (`/insights/`)**: Displays 10-year KPIs (mean, hottest/coldest days, decadal warming trend, rainy days/year, wettest day), monthly percentile bands, annual mean bars, last-365-days vs. seasonal normal curves, monthly rainfall, and a year × month temperature heatmap.
- **CSV Batch Predictions (`/batch/` & `/api/batch/`)**: Accepts CSV uploads up to **1,000 rows / 1 MB**, validates every row independently, previews up to 100 rows in the browser, and exports full 7-day forecasts as CSV or JSON.
- **Stateless Prediction History**: Stores the last 8 forecasts in a signed HTTP-only session cookie (no database required) with one-click CSV export and clear actions.
- **Accessible, Bilingual Interface**: Supports **Dark / Light theme** persistence, **English / Arabic (RTL)** switching, responsive Bootstrap 5 layout, and interactive Chart.js visualizations.

### Developer & Operations Tooling
- **REST / JSON API**: Includes `/api/predict/`, `/api/latest/`, `/api/batch/`, `/api/models/`, `/api/health/`, and `/api/openapi.json`, protected by a fixed-window per-IP rate limiter (default 60 req/min).
- **Interactive API Docs**: Built-in API Playground (`/api/`) with live cURL, Python, and JavaScript code generation plus **Swagger UI** (`/api/swagger/`).
- **Parity Verification & CI**: Includes `python manage.py check_model` (verifies serving predictions match training-time snapshots within 0.01 °C), a 38-test suite, and GitHub Actions CI.

---

## Analytical Outputs & Visual Documentation

### Live Application Screenshots

Genuine screenshots captured from the running Atmos Django web application (`http://127.0.0.1:8000`):

![Atmos Home Page and Forecast Input Form](docs/screenshots/home-page.png)

*Main landing page displaying Cairo's 10-year model summary, day-1 hold-out MAE (0.64 °C), weather input form, and city-specific photographic backdrop.*

<table>
  <tr>
    <td align="center" width="50%">
      <strong>7-Day Forecast Outlook</strong><br><br>
      <img src="docs/screenshots/forecast-results.png" width="100%" alt="7-Day Forecast Outlook"><br>
      <sub>7-day temperature forecasts with 95% prediction intervals, seasonal comparisons, feature attribution, and session history.</sub>
    </td>
    <td align="center" width="50%">
      <strong>Climate Insights Dashboard</strong><br><br>
      <img src="docs/screenshots/climate-insights.png" width="100%" alt="Climate Insights Dashboard"><br>
      <sub>10-year climate analytics with KPI cards, monthly temperature percentiles, annual means, and recent-year comparisons.</sub>
    </td>
  </tr>
</table>

<br>

<table>
  <tr>
    <td align="center" width="33%">
      <strong>Developer API Playground</strong><br><br>
      <img src="docs/screenshots/api-playground.png" width="100%" alt="Developer API Playground"><br>
      <sub>Interactive API testing with live parameters, generated code snippets, and JSON responses.</sub>
    </td>
    <td align="center" width="33%">
      <strong>Batch Prediction</strong><br><br>
      <img src="docs/screenshots/batch-prediction.png" width="100%" alt="Batch Prediction Interface"><br>
      <sub>CSV batch predictions supporting up to 1,000 rows per upload with downloadable templates.</sub>
    </td>
    <td align="center" width="33%">
      <strong>About & Model Accuracy</strong><br><br>
      <img src="docs/screenshots/about-accuracy.png" width="100%" alt="About Page and Model Accuracy"><br>
      <sub>Forecasting methodology, hold-out accuracy metrics, and multi-horizon model comparisons.</sub>
    </td>
  </tr>
</table>
---

### Time-Series Analysis & Long-Term Trends
*Task 4 — Cairo, 2016–2026*

<table>
  <tr>
    <td align="center" width="50%">
      <strong>Additive Seasonal Decomposition</strong><br><br>
      <img src="outputs/06_decomposition.png" width="100%" alt="Additive Decomposition"><br>
      <sub>365-day seasonal decomposition of daily mean temperature, revealing a seasonal strength of 0.90.</sub>
    </td>
    <td align="center" width="50%">
      <strong>Long-Term Temperature Trend</strong><br><br>
      <img src="outputs/04_long_term_trend.png" width="100%" alt="Long-Term Temperature Trend"><br>
      <sub>Annual mean temperatures and 30-day deseasonalized anomaly trend (+1.62 °C per decade).</sub>
    </td>
  </tr>
</table>

---

### Statistical Forecasting & Model Benchmarking
*Task 5*

<table>
  <tr>
    <td align="center" width="33%">
      <strong>ARIMAX + Fourier Forecast</strong><br><br>
      <img src="outputs/t5_forecast.png" width="100%" alt="ARIMAX Fourier Forecast"><br>
      <sub>90-day chronological hold-out forecast using ARIMA(2, 1, 1), yearly Fourier terms (K = 3), and 95% confidence intervals.</sub>
    </td>
    <td align="center" width="33%">
      <strong>Monthly SARIMA Forecast</strong><br><br>
      <img src="outputs/t5_monthly_sarima.png" width="100%" alt="Monthly SARIMA Forecast"><br>
      <sub>24-month hold-out evaluation using seasonal SARIMA(1, 0, 1)(1, 1, 1, 12). MAE: 0.873 °C | RMSE: 1.154 °C.</sub>
    </td>
    <td align="center" width="33%">
      <strong>Held-Out Model Comparison</strong><br><br>
      <img src="outputs/t5_model_comparison.png" width="100%" alt="Held-Out Model Comparison"><br>
      <sub>Held-out MAE comparison across statistical, machine learning, and baseline forecasting models.</sub>
    </td>
  </tr>
</table>
---

## Technology Stack

| Layer | Technologies & Libraries | Role in Project |
| :--- | :--- | :--- |
| **Language & Runtime** | Python 3.12+ | Core pipeline, ML training, and backend runtime |
| **Web Framework & Serving** | Django (`>=4.2,<6`), Gunicorn (`>=21.2`), WhiteNoise (`>=6.6`) | HTTP routing, server-rendered templates, REST API, static asset serving |
| **Machine Learning** | scikit-learn (`1.9.0` pinned for app bundles), joblib (`1.5.2`) | Ridge, Gradient Boosting, and Random Forest training & model serialization |
| **Time-Series & Statistics** | statsmodels, SciPy, NumPy, pandas | ADF/KPSS tests, seasonal decomposition, ARIMAX/SARIMA, data wrangling |
| **Data Visualization** | Chart.js 4.4.3 (web), Matplotlib & Seaborn (EDA/notebooks) | Interactive dashboard charts and publication-grade analytical figures |
| **Frontend UI** | Bootstrap 5.3.3, Bootstrap Icons 1.11.3, Vanilla JS, Custom CSS | Responsive glassmorphic UI, EN/AR RTL i18n, theme toggle, API playground |
| **API Documentation** | OpenAPI 3.0.3 (`openapi.py`), Swagger UI 5.17.14 | Machine-readable schema and interactive endpoint explorer |
| **External Data Source** | Open-Meteo Archive & Forecast APIs (`requests`) | 10-year historical archive and live recent daily observations (no API key) |
| **DevOps & CI** | Docker, Docker Compose, Render (`render.yaml`), GitHub Actions | Containerization, cloud blueprint deployment, automated test pipeline |

*Optional dependencies (`pmdarima` for `auto_arima` and `tensorflow` for RNN/LSTM) are supported in Task 5 and skipped gracefully if not installed.*

---

## System Architecture

Atmos separates offline data science workflows from online inference, and keeps all domain logic inside pure-Python modules with zero Django imports.

```mermaid
flowchart LR
    subgraph Offline["Offline Data & Training Pipeline"]
        A[Open-Meteo Archive API<br/>10 yearly chunks] --> B[scripts/task4_data_eda.py<br/>Clean · Aggregate · EDA]
        B --> C[(data/weather_clean.csv<br/>& data/cities/*.csv)]
        C --> D[scripts/task5_forecasting.py<br/>ARIMAX · SARIMA · Walk-Forward]
        D --> O[(outputs/<br/>Plots · Metrics · Summaries)]
        C --> E[scripts/train_app_models.py<br/>3 models × 7 horizons × 3 cities]
        E --> F[(django_app/models/*.joblib)]
    end

    subgraph Online["Online Stateless Django Application"]
        F -->|Loaded once at startup| G[forecast.ml<br/>LRU-cached inference]
        H[Open-Meteo Forecast API<br/>Latest complete UTC day] -->|30-min cache| I[forecast.openmeteo]
        G --> J[forecast.views<br/>Thin Django HTTP layer]
        I --> J
        J --> K[Web UI<br/>Forecast · Insights · Batch · About]
        J --> L[REST API<br/>JSON · CSV · OpenAPI · Swagger]
    end
```

### Key Architectural Decisions

- **Pure-Python Domain Core**: `trainer.py`, `ml.py`, `validation.py`, `batchio.py`, `insights.py`, `openmeteo.py`, and `openapi.py` contain **no Django imports**, enabling fast unit testing (`test_logic.py`) without initializing the web framework.
- **Single Source of Validation Truth**: `validation.py` defines physical bounds (`LIMITS`) shared across the Django web form (`forms.py`), JSON API (`/api/predict/`), CSV batch processor (`batchio.py`), and OpenAPI schema (`openapi.py`).
- **Load-Once Model Registry & Caching**: `ForecastConfig.ready()` loads all `*.joblib` bundles into memory once at process startup. Repeated identical forecasts are served from an `lru_cache(maxsize=1024)` returning deep copies to prevent mutation leaks.
- **Stateless Design**: `DATABASES = {}` in `settings.py`. Recent prediction history is stored in signed HTTP-only cookies, eliminating database overhead for containerized or single-instance deployments.

---

## How the System Works

1. **Data Collection & Cleaning (`scripts/task4_data_eda.py`)**: Pulls hourly UTC readings (`temperature_2m`, `relative_humidity_2m`, `precipitation`, `wind_speed_10m`, `surface_pressure`, `cloud_cover`) in yearly chunks with retry/backoff and on-disk caching. Enforces a strict hourly index, interpolates gaps ≤ 6 h (seasonal-naive for longer gaps), aggregates to daily records (mean for continuous variables, sum for precipitation), and winsorizes rolling 31-day z-score outliers (`|z| > 3.5`).
2. **Model Bundle Training (`scripts/train_app_models.py` + `forecast/trainer.py`)**: For each city in `config.CITIES`, constructs cyclical day-of-year features (`doy_sin`, `doy_cos`) alongside today's weather readings. Trains direct models for horizons `h = 1…7` using a chronological 90-day hold-out split with a strict leakage guard (`df.index < test_start - pd.Timedelta(days=h)`), computes hold-out MAE/RMSE/sMAPE and residual standard deviation, then refits on full data for production and saves `<city>.joblib`.
3. **Inference & Web Serving (`django_app/`)**:
   - **Web Form / API** validates inputs against `LIMITS` and invokes `ml.predict()`.
   - **95% Prediction Range** is computed as `prediction ± 1.96 × resid_std[h]`.
   - **Explainability** replaces each feature group with its training mean one at a time and measures the resulting delta on day-1 prediction.
   - **Version Safety**: `scripts/train_app_models.py` pins `pandas`, `numpy`, `scikit-learn`, and `joblib` inside `django_app/requirements.txt` to match the exact versions used when pickling the bundles.

---

## Core Technical Implementation & Results

### Task 4 — Exploratory Findings (Cairo, 2016-10-16 to 2026-10-15)

| Metric / Diagnostic | Verified Result |
| :--- | :--- |
| **Records** | 87,648 hourly UTC records → 3,652 daily records |
| **Data Quality** | 0 duplicate timestamps, 0 missing hourly timestamps, 0 physically impossible values; 1 temperature & 2 wind-speed outliers winsorized |
| **Daily Mean Temperature** | Mean **23.4 °C**, std **6.5 °C**, range **8.9 – 36.3 °C** |
| **Yearly Seasonality Strength** | **0.90** (additive decomposition, period = 365) |
| **Long-Term Trend (Deseasonalized)** | **+1.62 °C / decade** |
| **Temperature vs. Humidity Correlation** | **−0.57** (Temperature vs. Precipitation: **−0.12**) |
| **Stationarity** | ADF `p = 0.0023`, KPSS `p = 0.1000` (deterministic yearly cycle removed in Task 5 via Fourier terms) |

### Task 5 — Statistical & Time-Series Benchmark (Cairo, 90-Day Chronological Hold-Out)

| Model | Horizon Type | MAE (°C) | RMSE (°C) | MAPE (%) | sMAPE (%) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **ARIMAX(2,1,1) + Fourier (K=3)** | One-step (next day) | **0.659** | **0.870** | 2.266 | 2.253 |
| Persistence baseline | One-step (next day) | 0.690 | 0.939 | 2.351 | 2.337 |
| Feature model (Django baseline) | Next-day | 0.692 | 0.876 | 2.394 | 2.372 |
| **Climatology (day-of-year mean)** | Multi-step (90-day) | **1.010** | **1.218** | 3.496 | 3.473 |
| ARIMAX + yearly Fourier | Multi-step (90-day) | 1.062 | 1.278 | 3.681 | 3.657 |
| Seasonal-naive (same day last year) | Multi-step (90-day) | 1.398 | 1.787 | 4.769 | 4.686 |
| ARIMA(2,1,2) non-seasonal | Multi-step (90-day) | 2.201 | 2.925 | 8.018 | 7.559 |
| Persistence baseline | Multi-step (90-day) | 2.245 | 2.995 | 8.208 | 7.701 |

- **Walk-Forward Validation (5 rolling 30-day folds)**: Mean MAE = **1.195 °C** (fold MAEs: `1.650, 1.022, 1.040, 0.749, 1.512 °C`).
- **Monthly SARIMA(1,0,1)(1,1,1,12)** (24-month hold-out): MAE = **0.873 °C**, RMSE = **1.154 °C**, sMAPE = **4.209%**, AIC = **229.84**.

### Stage 3 — Deployed Multi-Horizon ML Models (Hold-Out MAE, °C)

| City | Model | Day +1 | Day +3 | Day +7 |
| :--- | :--- | ---: | ---: | ---: |
| **Cairo** | Ridge Regression | 0.69 | 0.99 | **0.98** |
| **Cairo** | Gradient Boosting | 0.70 | 0.98 | 1.05 |
| **Cairo** | **Random Forest** | **0.64** | **0.94** | 1.02 |
| **Cairo** | Persistence baseline | 0.69 | 1.16 | 1.50 |
| **Cairo** | Climatology baseline | 1.02 | 0.99 | 0.99 |
| **Alexandria** | **Ridge Regression** | **0.48** | 0.75 | 0.84 |
| **Alexandria** | Gradient Boosting | 0.52 | **0.73** | **0.80** |
| **Alexandria** | Random Forest | 0.50 | 0.75 | 0.86 |
| **Alexandria** | Persistence baseline | 0.48 | 0.87 | 1.05 |
| **Alexandria** | Climatology baseline | 0.84 | 0.86 | 0.86 |

*Full horizon-by-horizon tables (`+1d` to `+7d`) for all trained cities — including **Aswan** — are served dynamically on `/about/?city=<slug>` and `/api/models/`.*

**Key Analytical Insight**: For day +1, the ML models outperform seasonal climatology by ~30–40% and match or beat persistence. Their advantage over persistence widens significantly by day +7, while converging toward seasonal climatology beyond day +4 because single-day surface observations cannot capture synoptic weather fronts a week ahead.

---

## My Role & Contributions

I designed, implemented, and verified this repository as its sole author, combining coursework foundations with independent software engineering:

- **Coursework Foundation (NiCST Machine Learning Training Series — Tasks 4 & 5)**: Implemented the Open-Meteo data ingestion pipeline, hourly-to-daily cleaning and outlier winsorization, exploratory time-series analysis, ADF/KPSS stationarity workflow, ARIMAX + Fourier and monthly SARIMA models, walk-forward validation, and optional LSTM experiments.
- **Independent End-to-End Application Engineering (Atmos Web Platform)**:
  - Architected the pure-Python ML serving and training core (`trainer.py`, `ml.py`, `validation.py`, `batchio.py`, `insights.py`, `openmeteo.py`, `openapi.py`) decoupled from Django.
  - Built the multi-city direct forecasting pipeline (`scripts/train_app_models.py`) with zero-leakage chronological evaluation, 95% residual intervals, and single-feature perturbation explainability.
  - Developed the stateless Django web application (`views.py`, `forms.py`, `context.py`, `ratelimit.py`), bilingual EN/AR (RTL) glassmorphic UI, interactive Chart.js dashboards, and live REST API playground with Swagger UI.
  - Engineered the 38-test automated verification suite (`test_logic.py`, `test_views.py`), model-parity management command (`check_model.py`), GitHub Actions CI workflow, Dockerfile, Docker Compose setup, and Render deployment blueprint.

---

## Project Structure

```text
Weather-Time-Series-main/
├── .github/workflows/ci.yml              # GitHub Actions CI (tests + Django system check)
├── config.py                             # Shared cities, date range, and file paths
├── requirements.txt                      # Full environment dependencies (notebooks + app)
├── Dockerfile                            # Production container image (Python 3.12 + Gunicorn)
├── docker-compose.yml                    # Local containerized deployment
├── render.yaml                           # Render.com Blueprint deployment configuration
├── notebooks/
│   ├── Task4_Weather_API_EDA.ipynb       # Task 4 notebook: API ingestion, cleaning, EDA
│   └── Task5_Time_Series_Forecasting.ipynb  # Task 5 notebook: ARIMAX, SARIMA, walk-forward, LSTM
├── scripts/
│   ├── task4_data_eda.py                 # Script equivalent of Task 4
│   ├── task5_forecasting.py              # Script equivalent of Task 5
│   └── train_app_models.py               # Trains per-city .joblib bundles & pins app requirements
├── data/                                 # Cleaned datasets, raw response, per-city CSVs
│   ├── weather_clean.csv
│   ├── weather_hourly_clean.csv
│   ├── raw_openmeteo_response.json
│   ├── task5_feature_model.joblib
│   └── cities/                           # alexandria.csv, aswan.csv
├── docs/
│   └── screenshots/                      # Genuine screenshots of the running Django web app
├── outputs/                              # EDA & forecasting plots, CSV metrics, markdown reports
└── django_app/
    ├── manage.py
    ├── requirements.txt                  # Pinned runtime dependencies for serving
    ├── models/                           # Trained bundles: cairo.joblib, alexandria.joblib, aswan.joblib
    ├── weather_site/                     # Django project config (settings.py, urls.py, wsgi.py)
    └── forecast/
        ├── trainer.py                    # ┐
        ├── ml.py                         # │
        ├── validation.py                 # │
        ├── batchio.py                    # ├ Pure-Python domain core (no Django imports)
        ├── insights.py                   # │
        ├── openmeteo.py                  # │
        ├── openapi.py                    # ┘
        ├── views.py                      # ┐
        ├── forms.py                      # │
        ├── urls.py                       # ├ Thin Django web/API layer
        ├── context.py                    # │
        ├── ratelimit.py                  # │
        ├── apps.py                       # ┘
        ├── management/commands/
        │   └── check_model.py            # Verifies serving predictions == training snapshots
        ├── static/forecast/              # style.css, app.js, api.js, cairo/alexandria/aswan.jpg
        ├── templates/forecast/           # base, index, insights, batch, api, swagger, about, no_model
        ├── testutils.py                  # Synthetic bundle generator for offline tests
        ├── test_logic.py                 # 15 pure-Python unit tests
        └── test_views.py                 # 23 Django view & API integration tests
```

---

## Installation & Setup

### Prerequisites
- **Python 3.12+**
- **Git**
- Internet access only if re-downloading Open-Meteo archive data or calling `/api/latest/`

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/nouramaherelamin/Weather-Time-Series.git
cd Weather-Time-Series
python -m pip install -r requirements.txt
```

To install only the web application runtime dependencies:

```bash
python -m pip install -r django_app/requirements.txt
```

### 2. Run the Data & Training Pipeline *(Optional — Pre-Trained Bundles Included)*

Pre-trained model bundles (`cairo.joblib`, `alexandria.joblib`, `aswan.joblib`) are already included in `django_app/models/`. To regenerate data, EDA outputs, and models from scratch:

```bash
# Stage 1: Fetch/clean data and generate EDA outputs
python scripts/task4_data_eda.py

# Stage 2: Run statistical forecasting & diagnostics (add --skip-lstm if TensorFlow is not installed)
python scripts/task5_forecasting.py --skip-lstm

# Stage 3: Train multi-city app model bundles
python scripts/train_app_models.py
```

Useful `scripts/train_app_models.py` flags:
- `--cities cairo,aswan` — train only specific cities
- `--fast` — train smaller ensembles for a quick smoke test
- `--refresh` — bypass cached raw chunks and re-download from Open-Meteo

### 3. Run the Django Web Application

```bash
cd django_app
python manage.py check_model
python manage.py runserver
```

Open `http://127.0.0.1:8000` in your browser.

---

## Configuration & Environment Variables

All runtime settings are read in `django_app/weather_site/settings.py`:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DJANGO_DEBUG` | `1` | Set to `0` in production |
| `DJANGO_SECRET_KEY` | `dev-only-change-me` | **Required** when `DJANGO_DEBUG=0` (startup raises `RuntimeError` if left at default) |
| `DJANGO_ALLOWED_HOSTS` | `localhost,127.0.0.1,testserver` | Comma-separated allowed hostnames |
| `DJANGO_CSRF_ORIGINS` | *(empty)* | Comma-separated trusted origins (e.g., `https://example.com`) |
| `DJANGO_HTTPS` | `1` | Enables `SESSION_COOKIE_SECURE` and `CSRF_COOKIE_SECURE` when `DJANGO_DEBUG=0` (set `0` for local HTTP Docker) |
| `API_RATE_LIMIT` | `60` | Maximum `/api/*` requests per minute per client IP |
| `WEATHER_MODELS_DIR` | `django_app/models` | Directory containing per-city `*.joblib` bundles |
| `RENDER_EXTERNAL_HOSTNAME` | *(auto on Render)* | Automatically appended to `ALLOWED_HOSTS` and `CSRF_TRUSTED_ORIGINS` |

---

## Usage & REST API Reference

### Web Pages
- `/` — 7-day temperature predictor, real-data loader, explainability chart, and session history
- `/insights/` — 10-year climate analytics dashboard with city selector
- `/batch/` — CSV batch upload, validation summary, and downloadable predictions
- `/api/` — Interactive API Playground (cURL, Python, JavaScript snippets + live response viewer)
- `/api/swagger/` — Swagger UI backed by `/api/openapi.json`
- `/about/` — Methodology summary and per-horizon model accuracy comparison

### REST Endpoints

Rate limit: **60 requests/minute per IP** (returns HTTP `429` with `Retry-After` header). No API key required.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET`, `POST` | `/api/predict/` | Returns 7-day forecast, 95% range, seasonal normal, and feature attribution |
| `GET` | `/api/latest/?city=cairo` | Returns latest complete UTC day observations + 30-day history from Open-Meteo |
| `POST` | `/api/batch/` | Accepts multipart CSV upload (`file`); returns JSON or CSV with `?format=csv` |
| `GET` | `/api/models/` | Lists loaded cities, available models, and hold-out MAE by horizon |
| `GET` | `/api/health/` | Service readiness check (`ok` or `no_model`) |
| `GET` | `/api/openapi.json` | OpenAPI 3.0.3 JSON specification |

### Example Request (`/api/predict/`)

```bash
curl -G "http://127.0.0.1:8000/api/predict/" \
  --data-urlencode "temperature=24" \
  --data-urlencode "humidity=50" \
  --data-urlencode "wind_speed=12" \
  --data-urlencode "pressure=1012" \
  --data-urlencode "date=2026-04-15" \
  --data-urlencode "city=cairo" \
  --data-urlencode "model=best"
```

**Input Validation Bounds**: `temperature` (`-10` to `55` °C), `humidity` (`0` to `100` %), `wind_speed` (`0` to `150` km/h), `pressure` (`900` to `1100` hPa), `date` (`YYYY-MM-DD`).

**Batch CSV Format** (optional columns: `city`, `model`; max 1,000 rows / 1 MB):

```csv
date,temperature,humidity,wind_speed,pressure
2026-04-14,23.5,48,11.2,1011.8
```

---

## Testing & Verification

The test suite uses synthetic model bundles generated on the fly (`forecast/testutils.py`), requiring **no internet access, no database, and no pre-trained `.joblib` files**.

```bash
cd django_app
python manage.py test -v 2
python manage.py check
python manage.py check_model
```

- **`forecast/test_logic.py` (15 tests)**: Pure-Python unit tests covering input validation, bundle schema, prediction structure, training-to-serving parity, out-of-range detection, cache copy isolation, CSV batch parsing/errors, Open-Meteo response summarization, insights JSON serializability, and OpenAPI schema generation.
- **`forecast/test_views.py` (23 tests)**: Django `SimpleTestCase` integration tests covering HTML pages, dynamic city backgrounds, inline form validation, session history cap/export/clear, batch uploads, REST API endpoints, mocked Open-Meteo caching and `502` handling, rate limiting (`429`), and graceful `503` degradation when no models are loaded.
- **Continuous Integration**: `.github/workflows/ci.yml` executes `manage.py test -v 2` and `manage.py check` on Python 3.12 on every push and pull request.

---

## Deployment

### Docker & Docker Compose

```bash
docker compose up --build
```

The container builds from `python:3.12-slim`, installs `django_app/requirements.txt`, runs `collectstatic`, and serves `weather_site.wsgi:application` via Gunicorn on port `8000` (with WhiteNoise serving static assets).

### Render.com Blueprint

Use the included `render.yaml` (**New + → Blueprint** in Render). It automatically installs `django_app/requirements.txt`, collects static files, generates `DJANGO_SECRET_KEY`, sets `DJANGO_DEBUG=0`, and starts Gunicorn.

### Manual WSGI Deployment

```bash
pip install -r django_app/requirements.txt
cd django_app
python manage.py collectstatic --noinput
DJANGO_DEBUG=0 DJANGO_SECRET_KEY="<strong-random-key>" gunicorn weather_site.wsgi:application
```

---

## Limitations & Future Improvements

- **Single-Day Feature Horizon**: The web app forecasts from today's daily means and calendar seasonality only; accuracy beyond ~4 days converges toward the seasonal normal. Integrating multi-day lag windows or numerical weather prediction (NWP) ensemble features would improve medium-range skill.
- **Empirical Prediction Intervals**: The 95% range assumes stationary hold-out residual variance (`± 1.96 × resid_std`); conformal prediction would provide distribution-free coverage guarantees.
- **Per-Instance Rate Limiting & Caching**: Using Django's `LocMemCache` means rate limits and Open-Meteo response caches are scoped per worker process; Redis would be needed for multi-worker or multi-instance consistency.
- **Data Source Alignment**: Live readings from Open-Meteo's Forecast API can differ slightly from the Historical Archive reanalysis used during training.
- **Planned Enhancements**: Expand city coverage with an interactive map selector, add hourly forecasting, automate periodic model retraining, and introduce optional persistent user history.

---

## Author & Contact

<div align="center">

  **Noura Maher Elamin**

  <a href="https://www.linkedin.com/in/nouramaherelamin/">
    <img src="https://img.shields.io/badge/LinkedIn-Profile-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn"/>
  </a>
  <a href="https://github.com/nouramaherelamin">
    <img src="https://img.shields.io/badge/GitHub-Profile-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"/>
  </a>

</div>

---

### Attribution & Copyright

- Historical and live weather observations are provided by [**Open-Meteo.com**](https://open-meteo.com/) under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license.
- © 2026 Noura Maher Elamin. All rights reserved.
