# Bangkok Airbnb Price Forecasting & Valuation Engine

A full-stack machine learning web application that predicts nightly Airbnb prices in Bangkok (THB) using **LightGBM** served via a **FastAPI** backend and a **Next.js 16** frontend.

## Architecture

```text
Next.js 16 Frontend           ──REST / Multipart──▶  FastAPI Backend (ml/api.py)
  • Single-Listing Estimator                           • 4 LightGBM models (joblib, 1.24 MB total)
  • Batch CSV Upload & Auto-Router                     • Dual-Model Auto-Routing (Forecast / Cold-Start)
  • Benchmarks & Insights Dashboard                    • CQR P10–P90 Intervals & Counterfactual Attribution
```

- **Frontend (`web/`):** Next.js 16, React 19, TypeScript, Tailwind CSS, Recharts
- **Backend (`ml/api.py`):** FastAPI, Uvicorn, LightGBM, joblib, pandas, scikit-learn
- **Dataset (`dataset/`):** `carlendar_train.csv` (523,114 calendar rows, Jul 1–31, 2022) + `listings.csv` (17,073 Bangkok listings across 50 districts)

---

## Models & Statistical Methodology

The system uses **4 trained LightGBM models** (serialized with `joblib`) with automatic dual-model routing:

| Model File | Size | Features | Target | Purpose |
|---|---:|---:|---|---|
| `model_valuation.joblib` | 0.40 MB | 35 | $\ln(1 + y)$ | **Cold-Start Valuation** for brand-new listings without price history |
| `model_valuation_p10.joblib` | 0.17 MB | 35 | $\ln(1 + y)$ | Quantile ($\alpha = 0.10$) lower bound for 80% interval |
| `model_valuation_p90.joblib` | 0.17 MB | 35 | $\ln(1 + y)$ | Quantile ($\alpha = 0.90$) upper bound for 80% interval |
| `model_forecast.joblib` | 0.50 MB | 51 | $y$ (THB) | **Rolling-Origin Forecast** for listings with historical price stats |

### Key Statistical Safeguards
- **Zero-Leakage Rolling-Origin Forecast:** Historical price features (16 features: last price, 7-day mean/median, std, CV, trend ratio, weekend ratio, day-of-week median) are computed strictly from past windows (`Jul 1–10 → 11–17`, `Jul 1–17 → 18–24`, `Jul 1–24 → 25–31`), and `day_of_month` is removed to generalize across months.
- **True Cold-Start GroupSplit Evaluation:** Evaluated on a strict 20% unseen-listing split (`GroupShuffleSplit` by listing `id`, 0% ID overlap) so the model cannot memorize seen listings.
- **Listing-Level Bayesian Target Encoding (`m = 20`):** Smoothed target encoding for `neighbourhood_cleansed` and `property_type` is computed on unique listing counts rather than 31× calendar rows to prevent overfitting small districts.
- **Duan's Smearing Estimator (`S = 1.0664`):** Corrects Jensen's inequality underprediction when transforming $\ln(1 + y)$ predictions back to THB.
- **Conformalized Quantile Regression (CQR, `q = 0.0364`):** Calibrates Cold-Start P10–P90 intervals on unseen listings from 76.2% raw coverage to **80.0% empirical coverage**.

---

## Model Benchmarks

| Model | Eval Split | RMSE (THB) | MAE (THB) | R² |
|---|---|---:|---:|---:|
| **LightGBM Forecast (Raw THB, Rolling-Origin)** | Chronological (Jul 25–31) | **55.99** | **8.87** | **0.9989** |
| LightGBM Forecast (`log1p`, Rolling-Origin) | Chronological (Jul 25–31) | 61.23 | 9.60 | 0.9987 |
| Ridge Regression (Fixed Scale, Leakage-Free) | Chronological (Jul 25–31) | 62.50 | 10.75 | 0.9986 |
| Baseline 3: Naive Last Price (Jul 24) | Chronological (Jul 25–31) | 123.76 | 11.10 | 0.9946 |
| Baseline 2: Per-Listing Median (Jul 1–24) | Chronological (Jul 25–31) | 130.35 | 14.25 | 0.9940 |
| LightGBM Forecast — Dynamic Listings Only (13.5%) | Chronological (Dynamic Subset) | 150.40 | 40.18 | 0.9910 |
| LightGBM Cold-Start Valuation (Unseen Listings) | GroupSplit (20% Unseen IDs) | 1,191.31 | 601.07 | 0.4936 |
| Baseline 1: Global Mean | Chronological (Jul 25–31) | 1,684.54 | 1,059.09 | 0.0000 |

---

## FastAPI Endpoints

Interactive Swagger documentation is available at `http://localhost:8000/docs`.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check & engine status |
| `GET` | `/metadata` | Districts, benchmarks, feature importances, and EDA stats |
| `POST` | `/predict/single` | Predict a single listing with CQR P10–P90 band & counterfactual price drivers |
| `POST` | `/predict/batch` | Upload a `.csv` file (`multipart/form-data`) with automatic Forecast / Cold-Start routing |
| `GET` | `/samples/{name}` | Download demo CSVs (`sample_coldstart.csv`, `sample_mixed_forecast.csv`) |

---

## Project Structure

```text
bangkok-airbnb-pricing/
├── dataset/
│   ├── carlendar_train.csv     # July 2022 Bangkok calendar prices
│   └── listings.csv            # Bangkok listing metadata
├── ml/
│   ├── api.py                  # FastAPI REST backend
│   ├── preprocessing.py        # Leakage-free cleaning & feature engineering
│   ├── train.py                # Training, GroupSplit/Rolling-Origin CV, CQR & joblib export
│   ├── requirements.txt
│   └── artifacts/              # 4 LightGBM .joblib models, metadata.json & sample CSVs
└── web/
    ├── app/                    # Next.js 16 App Router pages & layout
    ├── components/
    │   ├── SingleEstimatorTab.tsx # Interactive estimator, CQR gauge & price drivers
    │   ├── BatchCsvTab.tsx        # CSV upload, routing summary, histogram & export
    │   └── ModelInsightsTab.tsx   # Benchmarks, feature importances & district chart
    ├── lib/
    │   ├── apiClient.ts           # Typed FastAPI client
    │   ├── preprocess.ts          # Shared calendar/holiday helper
    │   └── types.ts
    └── .env.example
```

---

## Quick Start (Local)

### 1. Start FastAPI Backend (`http://localhost:8000`)
```powershell
cd ml
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn api:app --reload --port 8000
```

### 2. Start Next.js Frontend (`http://localhost:3000`)
```powershell
cd web
copy .env.example .env.local
npm install
npm run dev
```
Open `http://localhost:3000`.

### 3. Retrain Models (Optional)
```powershell
cd ml
.\.venv\Scripts\Activate.ps1
python train.py
```

---

## Deployment

### 1. Backend (FastAPI — `ml/`)
- **Root Directory:** `ml`
- **Build Command:**
  ```bash
  pip install -r requirements.txt
  ```
- **Start Command:**
  ```bash
  uvicorn api:app --host 0.0.0.0 --port $PORT
  ```
- **Optional Environment Variable:**
  ```env
  ALLOWED_ORIGINS=https://your-frontend-domain.com
  ```

### 2. Frontend (Next.js — `web/`)
- **Root Directory:** `web`
- **Environment Variable** *(must be set before building)*:
  ```env
  NEXT_PUBLIC_API_URL=https://your-backend-domain.com
  ```
- **Build & Start Commands:**
  ```bash
  npm install
  npm run build
  npm run start
  ```
