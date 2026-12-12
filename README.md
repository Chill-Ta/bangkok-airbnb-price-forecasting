# Bangkok Airbnb Dynamic Pricing Engine (Next.js + FastAPI + LightGBM)

A production-ready machine learning web application that predicts nightly Airbnb prices in Bangkok (THB) using **4 LightGBM models (joblib)** served by a **FastAPI** backend and a **Next.js 15** frontend ready for **Vercel**.

## Architecture

- **Frontend (`web/`):** Next.js 15 + React 19 + Tailwind CSS + Recharts — deployable directly to **Vercel** (set `NEXT_PUBLIC_API_URL` to your FastAPI URL).
- **Backend (`ml/api.py`):** FastAPI + LightGBM — fast REST API with `/health`, `/metadata`, `/predict/single`, `/predict/batch`, `/samples/{name}`, and auto-generated Swagger docs at `/docs`.
- **ML Pipeline (`ml/train.py`, `ml/preprocessing.py`):**
  - **Rolling-Origin Forecast:** Past-only windows (`Jul 1–10 → 11–17`, `Jul 1–17 → 18–24`, `Jul 1–24 → 25–31`) with no `day_of_month` leakage.
  - **True Cold-Start GroupSplit:** Evaluated on 20% unseen listing IDs (0% overlap) with listing-level Bayesian target encoding (`m=20`), Duan's smearing estimator, and Conformalized Quantile Regression (CQR) calibrated to 80.0% unseen coverage.

## Model Benchmarks

| Model | Eval Split | RMSE (THB) | MAE (THB) | R² |
|---|---|---:|---:|---:|
| **LightGBM Forecast (Raw THB, Rolling-Origin)** | Chronological (Jul 25–31) | **55.99** | **8.88** | **0.9989** |
| LightGBM Forecast (`log1p`, Rolling-Origin) | Chronological (Jul 25–31) | 61.23 | 9.57 | 0.9987 |
| Ridge Regression (Fixed Scale, Leakage-Free) | Chronological (Jul 25–31) | 62.50 | 10.75 | 0.9986 |
| Baseline 3: Naive Last Price (Jul 24) | Chronological (Jul 25–31) | 123.76 | 11.10 | 0.9946 |
| Baseline 2: Per-Listing Median (Jul 1–24) | Chronological (Jul 25–31) | 130.35 | 14.25 | 0.9940 |
| LightGBM Forecast — Dynamic Listings Only (13.5%) | Chronological (Dynamic Subset) | 150.40 | 40.18 | 0.9910 |
| LightGBM Cold-Start Valuation (Unseen Listings) | GroupSplit (20% Unseen IDs) | 1,191.31 | 601.07 | 0.4936 |
| Baseline 1: Global Mean | Chronological (Jul 25–31) | 1,684.54 | 1,059.09 | 0.0000 |

## Project Structure

```text
bangkok-airbnb-pricing/
├── dataset/                    # Raw training datasets (carlendar_train.csv, listings.csv)
├── ml/                         # FastAPI Backend & ML Training Pipeline
│   ├── api.py                  # FastAPI server (/health, /metadata, /predict/single, /predict/batch)
│   ├── preprocessing.py        # Leakage-free feature engineering
│   ├── train.py                # Reproducible training, CQR calibration & joblib export
│   ├── requirements.txt
│   └── artifacts/              # Saved .joblib models, metadata.json & sample CSVs
└── web/                        # Next.js 15 Frontend (Vercel)
    ├── app/
    ├── components/
    │   ├── SingleEstimatorTab.tsx # Interactive form, CQR P10–P90 gauge & attribution
    │   ├── BatchCsvTab.tsx        # CSV upload to FastAPI, histogram & export
    │   └── ModelInsightsTab.tsx   # Benchmarks, feature importances & district stats
    └── lib/
        ├── apiClient.ts           # Typed FastAPI REST client
        └── preprocess.ts          # Shared calendar/holiday helper
```

## Quick Start (Local)

### 1. Run FastAPI Backend (`http://localhost:8000`)
```powershell
cd ml
.\.venv\Scripts\Activate.ps1
uvicorn api:app --reload --port 8000
```
- Swagger API Docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

### 2. Run Next.js Frontend (`http://localhost:3000`)
```powershell
cd web
npm install
npm run dev
```
Open `http://localhost:3000` (reads `NEXT_PUBLIC_API_URL=http://localhost:8000` from `web/.env.local`).

### 3. Retrain & Save Models (Optional)
```powershell
cd ml
.\.venv\Scripts\Activate.ps1
python train.py
```

## Deployment

1. **Backend (FastAPI):** Deploy the `ml/` directory to Render, Railway, or Fly.io with start command:
   ```bash
   uvicorn api:app --host 0.0.0.0 --port $PORT
   ```
   Optionally set `ALLOWED_ORIGINS=https://your-app.vercel.app`.
2. **Frontend (Next.js on Vercel):** Import the repo in [Vercel](https://vercel.com/new), set **Root Directory** to `web`, and add environment variable:
   ```env
   NEXT_PUBLIC_API_URL=https://your-fastapi-backend.onrender.com
   ```
