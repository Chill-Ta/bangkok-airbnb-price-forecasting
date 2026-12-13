# Bangkok Airbnb Price Forecasting & Valuation Engine

A web application that predicts nightly Airbnb prices in Bangkok (in THB) using **LightGBM** machine learning models, served through a **FastAPI** backend and a **Next.js 16** frontend.

### What It Does
- **Single-Listing Estimator:** Enter a listing's district, room type, capacity, amenities, and date to get a recommended nightly price, an **80% confidence range**, and a breakdown of what drives the price up or down.
- **Batch CSV Predictor:** Upload a CSV of listings. The backend automatically checks each row:
  - Rows **with past price history** use the **Forecast Model** (high accuracy).
  - Brand-new listings **without price history** use the **Cold-Start Valuation Model** (with calibrated 80% price range).
- **Benchmarks & Insights:** View model accuracy comparisons, top price-driving features, and median prices across Bangkok's 50 districts.

---

## System Architecture

```text
Next.js 16 Frontend (web/)    ──HTTP / CSV──▶    FastAPI Backend (ml/api.py)
  • Interactive Estimator                          • 4 LightGBM models (joblib, 1.24 MB total)
  • Batch CSV Upload & Export                      • Automatic Forecast / Cold-Start routing
  • Charts & Model Insights                        • Price ranges & feature impact breakdown
```

- **Frontend (`web/`):** Next.js 16, React 19, TypeScript, Tailwind CSS, Recharts
- **Backend (`ml/`):** FastAPI, Uvicorn, LightGBM, joblib, pandas, scikit-learn
- **Dataset (`dataset/`):**
  - `carlendar_train.csv` — 523,114 daily price records (July 1–31, 2022)
  - `listings.csv` — 17,073 Bangkok listings across 50 districts

---

## Models Used

The backend loads **4 LightGBM models** saved with `joblib`:

| Model File | Size | Inputs | Predicts | When It Is Used |
|---|---:|---:|---|---|
| `model_valuation.joblib` | 0.40 MB | 35 features | $\ln(1 + y)$ | Brand-new listings with **no price history** (Cold-Start) |
| `model_valuation_p10.joblib` | 0.17 MB | 35 features | 10th percentile | Lower bound of the Cold-Start 80% price range |
| `model_valuation_p90.joblib` | 0.17 MB | 35 features | 90th percentile | Upper bound of the Cold-Start 80% price range |
| `model_forecast.joblib` | 0.50 MB | 51 features | $y$ (THB) | Existing listings **with past price history** (Forecast) |

---

## Data Processing & Formulas

### 1. Preventing Data Leakage
- **Forecast Evaluation (Rolling-Origin Windows):** Historical price features are calculated strictly from **past dates only** (`Jul 1–10 → predict Jul 11–17`, `Jul 1–17 → predict Jul 18–24`, `Jul 1–24 → predict Jul 25–31`). `day_of_month` is removed so the model works on any month.
- **Cold-Start Evaluation (Group Split):** Tested on **20% completely unseen listings** (0% overlap of listing IDs between train and validation) so the model cannot memorize seen listings.

### 2. Listing-Level Bayesian Target Encoding
Converts district (`neighbourhood_cleansed`) and property type (`property_type`) into smoothed average prices using **unique listing counts** ($n_c$) instead of daily calendar rows, preventing districts with very few listings from overfitting:

$$\text{TE}(c) = \frac{n_c \cdot \bar{y}_c + m \cdot \bar{y}_{\text{global}}}{n_c + m}$$

where $\bar{y}_c$ is the average listing price in category $c$, $\bar{y}_{\text{global}} = 1,738.74\text{ THB}$ is the Bangkok-wide average, and $m = 20$ is the smoothing weight.

### 3. Historical Price Features (Forecast Model)
From each listing's past prices, we compute 16 summary features including last price, 7-day mean/median, same day-of-week median, plus volatility and trend ratios:

$$\text{Price Range}_i = P_{\max,i} - P_{\min,i}, \qquad \text{CV}_i = \frac{\sigma_i}{\mu_i}$$

$$\text{Trend Ratio}_i = \operatorname{clip}\!\left(\frac{\bar{P}_{\text{last 7d},i}}{\bar{P}_{\text{first 7d},i}},\; 0.5,\; 2.0\right), \qquad \text{Weekend Ratio}_i = \operatorname{clip}\!\left(\frac{\bar{P}_{\text{weekend},i}}{\bar{P}_{\text{weekday},i}},\; 0.5,\; 2.0\right)$$

### 4. Converting Log Predictions Back to THB (Duan's Smearing)
Because the Cold-Start model predicts $z = \ln(1 + y)$, simply taking $e^{\hat{z}} - 1$ slightly underestimates the average price (Jensen's inequality). We correct this with **Duan's smearing factor** ($S = 1.0664$), computed from training residuals:

$$S = \frac{1}{N_{\text{train}}}\sum_{i=1}^{N_{\text{train}}} \exp\!\big(\ln(1 + y_i) - \hat{z}_i\big)$$

$$\hat{y}_{\text{cold}} = \operatorname{clip}\!\Big(\big(\exp(\hat{z}) - 1\big) \cdot S,\; 100,\; 20000\Big)$$

### 5. Calibrated 80% Price Range (Conformalized Quantile Regression)
Raw P10–P90 quantile predictions covered only 76.2% of unseen listings. Using **Conformalized Quantile Regression (CQR)** on the unseen validation set, we compute the error score for each listing:

$$E_i = \max\!\big(\hat{q}_{0.10}(x_i) - z_i,\; z_i - \hat{q}_{0.90}(x_i)\big)$$

Taking the 80th percentile of $E_i$ gives the calibration margin $q_{\text{CQR}} = 0.03642$, bringing true coverage to **80.0%**:

$$\hat{y}_{\text{low}} = \min\!\Big(\operatorname{clip}\!\big(\exp(\hat{q}_{0.10} - q_{\text{CQR}}) - 1,\; 100,\; 20000\big),\; \hat{y}_{\text{cold}}\Big)$$

$$\hat{y}_{\text{high}} = \max\!\Big(\operatorname{clip}\!\big(\exp(\hat{q}_{0.90} + q_{\text{CQR}}) - 1,\; 100,\; 20000\big),\; \hat{y}_{\text{cold}}\Big)$$

### 6. Price Drivers (Counterfactual Attribution)
To explain how each attribute group $g$ (e.g., District, Capacity, Amenities) affects the price, we compare the predicted price against a baseline 2-guest weekday condo in Huai Khwang:

$$\Delta_g = \hat{y}(x) - \hat{y}\!\big(x_{-g} \cup x^{\text{ref}}_{g}\big)$$

### 7. Evaluation Metrics

$$\text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2}, \qquad \text{MAE} = \frac{1}{N}\sum_{i=1}^{N}|y_i - \hat{y}_i|, \qquad R^2 = 1 - \frac{\sum_{i=1}^{N}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{N}(y_i - \bar{y})^2}$$

---

## Model Benchmarks

| Model | Validation Split | RMSE (THB) | MAE (THB) | $R^2$ |
|---|---|---:|---:|---:|
| **LightGBM Forecast (Raw THB)** | Jul 25–31 (Chronological) | **55.99** | **8.87** | **0.9989** |
| LightGBM Forecast ($\ln(1+y)$) | Jul 25–31 (Chronological) | 61.23 | 9.60 | 0.9987 |
| Ridge Regression (Raw THB) | Jul 25–31 (Chronological) | 62.50 | 10.75 | 0.9986 |
| Baseline 3: Last Observed Price (Jul 24) | Jul 25–31 (Chronological) | 123.76 | 11.10 | 0.9946 |
| Baseline 2: Listing Median (Jul 1–24) | Jul 25–31 (Chronological) | 130.35 | 14.25 | 0.9940 |
| LightGBM Forecast — Dynamic Listings Only (13.5%) | Jul 25–31 (Dynamic Subset) | 150.40 | 40.18 | 0.9910 |
| LightGBM Cold-Start Valuation (New Listings) | 20% Unseen Listings (GroupSplit) | 1,191.31 | 601.07 | 0.4936 |
| Baseline 1: Global Average Price | Jul 25–31 (Chronological) | 1,684.54 | 1,059.09 | 0.0000 |

---

## API Endpoints

Interactive API docs (Swagger UI) are available at `http://localhost:8000/docs`.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Check if the backend and models are ready |
| `GET` | `/metadata` | Get districts, benchmarks, feature importances, and dataset stats |
| `POST` | `/predict/single` | Predict price, 80% CQR range, and price drivers for one listing |
| `POST` | `/predict/batch` | Upload a `.csv` file (`multipart/form-data`) for batch prediction |
| `GET` | `/samples/{name}` | Download sample CSVs (`sample_coldstart.csv`, `sample_mixed_forecast.csv`) |

---

## Project Structure

```text
bangkok-airbnb-pricing/
├── dataset/
│   ├── carlendar_train.csv        # Daily Bangkok calendar prices (July 2022)
│   └── listings.csv               # Listing attributes & locations
├── ml/
│   ├── api.py                     # FastAPI server
│   ├── preprocessing.py           # Data cleaning & feature engineering
│   ├── train.py                   # Model training, evaluation & joblib export
│   ├── requirements.txt
│   └── artifacts/                 # Saved .joblib models, metadata.json & sample CSVs
└── web/
    ├── app/                       # Next.js 16 App Router pages & layout
    ├── components/
    │   ├── SingleEstimatorTab.tsx # Single-listing form, CQR gauge & price drivers
    │   ├── BatchCsvTab.tsx        # CSV upload, histogram, table & export
    │   └── ModelInsightsTab.tsx   # Benchmarks, feature importances & districts
    ├── lib/
    │   ├── apiClient.ts           # FastAPI REST client
    │   ├── preprocess.ts          # Calendar/holiday helper
    │   └── types.ts
    └── .env.example
```

---

## Quick Start (Local)

### 1. Run FastAPI Backend (`http://localhost:8000`)
```powershell
cd ml
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn api:app --reload --port 8000
```

### 2. Run Next.js Frontend (`http://localhost:3000`)
```powershell
cd web
copy .env.example .env.local
npm install
npm run dev
```
Open `http://localhost:3000` in your browser.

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
