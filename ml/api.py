"""
FastAPI Backend for Bangkok Airbnb Dynamic Pricing Engine.

Serves the 4 exported LightGBM ONNX models (Cold-Start Valuation + P10/P90 CQR
+ Rolling-Origin Forecast) via REST API for the Next.js frontend on Vercel.

Run locally:
    uvicorn api:app --reload --port 8000
"""

from contextlib import asynccontextmanager
import io
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import numpy as np
import onnxruntime as ort
import pandas as pd
from pydantic import BaseModel, Field

from preprocessing import (
    RESPONSE_TIME_MAP,
    ROOM_TYPES,
    THAI_HOLIDAY_MONTH_DAYS,
    _has_amenity,
    _parse_amenities_list,
    _parse_bathrooms,
    _parse_bool,
    _parse_percent,
)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"


# ── Pydantic Schemas ──────────────────────────────────────────────────────────

class SingleListingInput(BaseModel):
    neighbourhood_cleansed: str = "Vadhana"
    room_type: str = "Entire home/apt"
    property_type: str = "Entire condo"
    accommodates: int = Field(default=2, ge=1, le=32)
    beds: float = Field(default=1.0, ge=0, le=50)
    bathrooms: float = Field(default=1.0, ge=0, le=20)
    is_shared_bath: bool = False
    latitude: float = 13.73696
    longitude: float = 100.57917
    num_amenities: int = Field(default=24, ge=0, le=200)
    has_pool: bool = True
    has_gym: bool = True
    has_kitchen: bool = True
    has_air_conditioning: bool = True
    has_parking: bool = True
    has_wifi: bool = True
    host_is_superhost: bool = True
    host_identity_verified: bool = True
    instant_bookable: bool = True
    years_as_host: float = Field(default=4.0, ge=0, le=30)
    host_response_rate: float = Field(default=0.98, ge=0.0, le=1.0)
    host_acceptance_rate: float = Field(default=0.92, ge=0.0, le=1.0)
    host_response_time: str = "within an hour"
    review_scores_rating: Optional[float] = Field(default=4.85, ge=0.0, le=5.0)
    minimum_nights: int = Field(default=1, ge=1, le=365)
    maximum_nights: int = Field(default=365, ge=1, le=3650)
    available: bool = True
    date: str = "2022-08-12"


# ── ONNX Model Store ──────────────────────────────────────────────────────────

class ModelStore:
    meta: Dict[str, Any]
    val_session: ort.InferenceSession
    val_p10_session: ort.InferenceSession
    val_p90_session: ort.InferenceSession
    fc_session: ort.InferenceSession

    def load(self) -> None:
        meta_path = ARTIFACTS_DIR / "metadata.json"
        if not meta_path.exists():
            raise RuntimeError(
                f"metadata.json not found at {meta_path}. Run `python train.py` first."
            )
        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        providers = ["CPUExecutionProvider"]
        self.val_session = ort.InferenceSession(
            str(ARTIFACTS_DIR / "model_valuation.onnx"), providers=providers
        )
        self.val_p10_session = ort.InferenceSession(
            str(ARTIFACTS_DIR / "model_valuation_p10.onnx"), providers=providers
        )
        self.val_p90_session = ort.InferenceSession(
            str(ARTIFACTS_DIR / "model_valuation_p90.onnx"), providers=providers
        )
        self.fc_session = ort.InferenceSession(
            str(ARTIFACTS_DIR / "model_forecast.onnx"), providers=providers
        )


store = ModelStore()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    store.load()
    yield


app = FastAPI(
    title="Bangkok Airbnb Pricing API",
    description="FastAPI + ONNX Runtime backend for Dual-Model LightGBM Pricing (Cold-Start CQR + Rolling-Origin Forecast)",
    version="2.0.0",
    lifespan=lifespan,
)

# Configure CORS for Vercel frontend & local dev
raw_origins = os.getenv("ALLOWED_ORIGINS", "*").strip()
allow_origins = ["*"] if raw_origins == "*" else [o.strip() for o in raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Inference Helpers ─────────────────────────────────────────────────────────

def _run_ort(session: ort.InferenceSession, X: np.ndarray) -> np.ndarray:
    if len(X) == 0:
        return np.array([], dtype=np.float32)
    input_name = session.get_inputs()[0].name
    out = session.run(None, {input_name: np.ascontiguousarray(X, dtype=np.float32)})[0]
    return np.asarray(out, dtype=np.float64).reshape(-1)


def _invert_valuation_point(raw: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    clip_min = float(meta.get("clip_min", 100.0))
    clip_max = float(meta.get("clip_max", 20000.0))
    smearing = float(meta.get("valuation_smearing", 1.0))
    val = np.expm1(raw) * smearing if meta.get("valuation_transform") == "log1p" else raw
    return np.clip(val, clip_min, clip_max)


def _invert_valuation_quantile(
    raw: np.ndarray, cqr_offset: float, meta: Dict[str, Any]
) -> np.ndarray:
    clip_min = float(meta.get("clip_min", 100.0))
    clip_max = float(meta.get("clip_max", 20000.0))
    val = (
        np.expm1(raw + cqr_offset)
        if meta.get("valuation_transform") == "log1p"
        else raw + cqr_offset
    )
    return np.clip(val, clip_min, clip_max)


def _invert_forecast(raw: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    clip_min = float(meta.get("clip_min", 100.0))
    clip_max = float(meta.get("clip_max", 20000.0))
    val = np.expm1(raw) if meta.get("forecast_transform") == "log1p" else raw
    return np.clip(val, clip_min, clip_max)


def _calendar_feats(date_str: str) -> Dict[str, int]:
    dt = pd.to_datetime(date_str, errors="coerce")
    if pd.isna(dt):
        return {"day_of_week": 0, "is_weekend": 0, "is_holiday_weekend": 0}
    dow = int(dt.dayofweek)
    is_weekend = 1 if dow in (4, 5) else 0
    is_holiday = 1 if (int(dt.month), int(dt.day)) in THAI_HOLIDAY_MONTH_DAYS else 0
    return {
        "day_of_week": dow,
        "is_weekend": is_weekend,
        "is_holiday_weekend": is_holiday,
    }


def _build_single_vector(inp: SingleListingInput, meta: Dict[str, Any]) -> np.ndarray:
    cal = _calendar_feats(inp.date)
    kept_set = set(meta["kept_property_types"])
    prop_grouped = inp.property_type if inp.property_type in kept_set else "Other"
    gm = float(meta["global_mean"])
    nb_te = float(meta["neighbourhood_te"].get(inp.neighbourhood_cleansed, gm))
    prop_te = float(meta["property_type_te"].get(prop_grouped, gm))

    rt_lower = inp.host_response_time.strip().lower()
    has_rt = rt_lower in RESPONSE_TIME_MAP
    rt_ord = RESPONSE_TIME_MAP.get(rt_lower, 2)

    review_missing = 1 if inp.review_scores_rating is None else 0
    review_val = (
        float(inp.review_scores_rating)
        if inp.review_scores_rating is not None
        else float(meta["medians"].get("review_scores_rating", 4.8))
    )

    fmap: Dict[str, float] = {
        "accommodates": float(inp.accommodates),
        "beds": float(inp.beds),
        "bathrooms": float(inp.bathrooms),
        "is_shared_bath": 1.0 if inp.is_shared_bath else 0.0,
        "latitude": float(inp.latitude),
        "longitude": float(inp.longitude),
        "num_amenities": float(inp.num_amenities),
        "has_pool": 1.0 if inp.has_pool else 0.0,
        "has_gym": 1.0 if inp.has_gym else 0.0,
        "has_kitchen": 1.0 if inp.has_kitchen else 0.0,
        "has_air_conditioning": 1.0 if inp.has_air_conditioning else 0.0,
        "has_parking": 1.0 if inp.has_parking else 0.0,
        "has_wifi": 1.0 if inp.has_wifi else 0.0,
        "host_is_superhost": 1.0 if inp.host_is_superhost else 0.0,
        "host_identity_verified": 1.0 if inp.host_identity_verified else 0.0,
        "instant_bookable": 1.0 if inp.instant_bookable else 0.0,
        "years_as_host": float(inp.years_as_host),
        "host_response_rate": float(inp.host_response_rate),
        "host_acceptance_rate": float(inp.host_acceptance_rate),
        "host_response_time_ordinal": float(rt_ord),
        "host_response_time_missing": 0.0 if has_rt else 1.0,
        "review_scores_rating": review_val,
        "review_missing": float(review_missing),
        "minimum_nights": float(inp.minimum_nights),
        "maximum_nights": float(inp.maximum_nights),
        "available": 1.0 if inp.available else 0.0,
        "day_of_week": float(cal["day_of_week"]),
        "is_weekend": float(cal["is_weekend"]),
        "is_holiday_weekend": float(cal["is_holiday_weekend"]),
        "room_type_Entire home/apt": 1.0 if inp.room_type == "Entire home/apt" else 0.0,
        "room_type_Hotel room": 1.0 if inp.room_type == "Hotel room" else 0.0,
        "room_type_Private room": 1.0 if inp.room_type == "Private room" else 0.0,
        "room_type_Shared room": 1.0 if inp.room_type == "Shared room" else 0.0,
        "neighbourhood_cleansed_te": nb_te,
        "property_type_grouped_te": prop_te,
    }

    return np.array(
        [fmap.get(col, 0.0) for col in meta["valuation_features"]],
        dtype=np.float32,
    )


def _to_float_or_none(val: Any) -> Optional[float]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    s = str(val).strip().replace(",", "")
    if not s or s.lower() in ("nan", "null", "none", "na"):
        return None
    try:
        v = float(s)
        return v if np.isfinite(v) else None
    except ValueError:
        return None


# ── API Routes ────────────────────────────────────────────────────────────────

@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "version": store.meta.get("version", "2.0.0"),
        "engine": "FastAPI + ONNX Runtime",
        "models_loaded": True,
    }


@app.get("/metadata")
def get_metadata() -> Dict[str, Any]:
    return store.meta


@app.get("/samples/{sample_name}")
def get_sample_csv(sample_name: str):
    allowed = {"sample_coldstart.csv", "sample_mixed_forecast.csv"}
    if sample_name not in allowed:
        raise HTTPException(status_code=404, detail="Sample file not found.")
    path = ARTIFACTS_DIR / sample_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample artifact missing.")
    return FileResponse(path, media_type="text/csv", filename=sample_name)


@app.post("/predict/single")
def predict_single(inp: SingleListingInput) -> Dict[str, Any]:
    t0 = time.perf_counter()
    meta = store.meta

    base_vec = _build_single_vector(inp, meta)

    # Reference baseline: Huai Khwang 2-guest weekday condo (with centroid lat/lon)
    ref_dist = next(
        (d for d in meta["districts"] if d["name"] == "Huai Khwang"),
        meta["districts"][0],
    )
    variants = [
        ("__ACTUAL__", base_vec),
        (
            f"District ({inp.neighbourhood_cleansed})",
            _build_single_vector(
                inp.model_copy(
                    update={
                        "neighbourhood_cleansed": ref_dist["name"],
                        "latitude": ref_dist["lat"],
                        "longitude": ref_dist["lon"],
                    }
                ),
                meta,
            ),
        ),
        (
            f"Room Type ({inp.room_type})",
            _build_single_vector(
                inp.model_copy(update={"room_type": "Entire home/apt"}), meta
            ),
        ),
        (
            f"Capacity ({inp.accommodates} guests, {inp.beds:g} beds, {inp.bathrooms:g} baths)",
            _build_single_vector(
                inp.model_copy(
                    update={
                        "accommodates": 2,
                        "beds": 1.0,
                        "bathrooms": 1.0,
                        "is_shared_bath": False,
                    }
                ),
                meta,
            ),
        ),
        (
            "Amenities (Pool / Gym / Kitchen / Parking)",
            _build_single_vector(
                inp.model_copy(
                    update={
                        "has_pool": False,
                        "has_gym": False,
                        "has_kitchen": False,
                        "has_parking": False,
                        "num_amenities": min(inp.num_amenities, 12),
                    }
                ),
                meta,
            ),
        ),
        (
            "Host Profile (Superhost / Rating / Exp)",
            _build_single_vector(
                inp.model_copy(
                    update={
                        "host_is_superhost": False,
                        "review_scores_rating": 4.8,
                        "years_as_host": float(meta["medians"].get("years_as_host", 5.3)),
                    }
                ),
                meta,
            ),
        ),
        (
            "Stay Rules & Date (Min Nights / Weekend)",
            _build_single_vector(
                inp.model_copy(update={"date": "2022-08-10", "minimum_nights": 1}), meta
            ),
        ),
    ]

    X_batch = np.vstack([v[1] for v in variants])
    point_raw = _run_ort(store.val_session, X_batch)
    p10_raw = _run_ort(store.val_p10_session, base_vec.reshape(1, -1))
    p90_raw = _run_ort(store.val_p90_session, base_vec.reshape(1, -1))

    cqr_q = float(meta.get("valuation_cqr_q", 0.0))
    point_prices = _invert_valuation_point(point_raw, meta)
    actual_price = float(point_prices[0])
    low_price = min(float(_invert_valuation_quantile(p10_raw, -cqr_q, meta)[0]), actual_price)
    high_price = max(float(_invert_valuation_quantile(p90_raw, cqr_q, meta)[0]), actual_price)

    contributions = []
    for idx, (label, _) in enumerate(variants[1:], start=1):
        contributions.append(
            {
                "label": label,
                "deltaThb": int(round(actual_price - float(point_prices[idx]))),
            }
        )
    contributions.sort(key=lambda x: abs(x["deltaThb"]), reverse=True)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "price": int(round(actual_price)),
        "priceLow": int(round(low_price)),
        "priceHigh": int(round(high_price)),
        "contributions": contributions,
        "inferenceTimeMs": elapsed_ms,
    }


@app.post("/predict/batch")
async def predict_batch(file: UploadFile = File(...)) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    content = await file.read()
    try:
        df_raw = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"CSV parse error: {exc}") from exc

    if len(df_raw) == 0:
        raise HTTPException(status_code=400, detail="The uploaded CSV contains no data rows.")

    meta = store.meta
    detected_columns = list(df_raw.columns)
    lower_col_map = {c.lower(): c for c in detected_columns}

    recommended_cols = [
        "neighbourhood_cleansed",
        "room_type",
        "accommodates",
        "beds",
        "bathrooms_text",
        "date",
    ]
    missing_optional = [c for c in recommended_cols if c not in lower_col_map]
    warnings: List[str] = []
    if missing_optional:
        warnings.append(
            f"Missing optional columns ({', '.join(missing_optional)}) were safely imputed with Bangkok training medians."
        )

    def col_series(*names: str) -> Optional[pd.Series]:
        for name in names:
            actual = lower_col_map.get(name.lower())
            if actual is not None:
                return df_raw[actual]
        return None

    n = len(df_raw)
    med = meta["medians"]
    gm = float(meta["global_mean"])
    district_by_lower = {d["name"].lower(): d for d in meta["districts"]}
    kept_set = set(meta["kept_property_types"])

    # Vectorized feature construction in Python
    df_feat = pd.DataFrame(index=df_raw.index)

    # Calendar features
    s_date = col_series("date", "stay_date", "checkin_date")
    if s_date is not None:
        parsed_dt = pd.to_datetime(s_date, errors="coerce")
        display_dates = s_date.replace("", "2022-08-10").tolist()
    else:
        parsed_dt = pd.Series(pd.NaT, index=df_raw.index)
        display_dates = ["2022-08-10"] * n

    df_feat["day_of_week"] = parsed_dt.dt.dayofweek.fillna(0).astype(int)
    df_feat["is_weekend"] = df_feat["day_of_week"].isin([4, 5]).astype(int)
    md_pairs = list(zip(parsed_dt.dt.month.fillna(0).astype(int), parsed_dt.dt.day.fillna(0).astype(int)))
    df_feat["is_holiday_weekend"] = [1 if p in THAI_HOLIDAY_MONTH_DAYS else 0 for p in md_pairs]

    # District & lat/lon
    s_nb = col_series("neighbourhood_cleansed", "neighbourhood", "district")
    nb_raw = s_nb.str.strip().tolist() if s_nb is not None else [""] * n
    nb_canonical = [
        district_by_lower[x.lower()]["name"] if x.lower() in district_by_lower else x
        for x in nb_raw
    ]
    dist_lat = [
        district_by_lower[x.lower()]["lat"] if x.lower() in district_by_lower else med["latitude"]
        for x in nb_raw
    ]
    dist_lon = [
        district_by_lower[x.lower()]["lon"] if x.lower() in district_by_lower else med["longitude"]
        for x in nb_raw
    ]

    s_lat = col_series("latitude", "lat")
    s_lon = col_series("longitude", "lon", "lng")
    df_feat["latitude"] = (
        pd.to_numeric(s_lat, errors="coerce").fillna(pd.Series(dist_lat, index=df_raw.index))
        if s_lat is not None
        else dist_lat
    )
    df_feat["longitude"] = (
        pd.to_numeric(s_lon, errors="coerce").fillna(pd.Series(dist_lon, index=df_raw.index))
        if s_lon is not None
        else dist_lon
    )

    # Bathrooms
    s_bath_num = col_series("bathrooms")
    s_bath_txt = col_series("bathrooms_text")
    if s_bath_txt is not None:
        bath_parsed, is_shared = _parse_bathrooms(s_bath_txt)
    else:
        bath_parsed = pd.Series(np.nan, index=df_raw.index)
        is_shared = pd.Series(0, index=df_raw.index)
    if s_bath_num is not None:
        bath_direct = pd.to_numeric(s_bath_num, errors="coerce")
        bath_parsed = bath_direct.fillna(bath_parsed)
    df_feat["bathrooms"] = bath_parsed.fillna(med["bathrooms"])
    df_feat["is_shared_bath"] = is_shared

    # Amenities
    s_amen = col_series("amenities")
    parsed_amen = (
        s_amen.apply(_parse_amenities_list)
        if s_amen is not None
        else pd.Series([[] for _ in range(n)], index=df_raw.index)
    )
    s_num_amen = col_series("num_amenities")
    df_feat["num_amenities"] = (
        pd.to_numeric(s_num_amen, errors="coerce").fillna(parsed_amen.apply(len))
        if s_num_amen is not None
        else parsed_amen.apply(len)
    )
    for col_name, kind in [
        ("has_pool", "pool"),
        ("has_gym", "gym"),
        ("has_kitchen", "kitchen"),
        ("has_air_conditioning", "air_conditioning"),
        ("has_parking", "parking"),
        ("has_wifi", "wifi"),
    ]:
        s_flag = col_series(col_name)
        df_feat[col_name] = (
            _parse_bool(s_flag)
            if s_flag is not None
            else parsed_amen.apply(lambda items, k=kind: _has_amenity(items, k))
        )

    # Host & capacity numerics
    for col_name in ["accommodates", "beds", "minimum_nights", "maximum_nights"]:
        s_num = col_series(col_name)
        df_feat[col_name] = (
            pd.to_numeric(s_num, errors="coerce").fillna(med[col_name])
            if s_num is not None
            else med[col_name]
        )

    for col_name in ["host_is_superhost", "host_identity_verified", "instant_bookable"]:
        s_b = col_series(col_name)
        df_feat[col_name] = _parse_bool(s_b) if s_b is not None else 0

    s_avail = col_series("available")
    df_feat["available"] = _parse_bool(s_avail) if s_avail is not None else 1

    # Years as host
    s_years = col_series("years_as_host")
    if s_years is not None:
        years_ser = pd.to_numeric(s_years, errors="coerce")
    else:
        years_ser = pd.Series(np.nan, index=df_raw.index)
    s_hs = col_series("host_since")
    if s_hs is not None:
        ref_dt = pd.to_datetime(meta.get("reference_date", "2022-08-01"))
        computed_years = (ref_dt - pd.to_datetime(s_hs, errors="coerce")).dt.days / 365.25
        years_ser = years_ser.fillna(computed_years)
    df_feat["years_as_host"] = years_ser.fillna(med["years_as_host"])

    for col_name in ["host_response_rate", "host_acceptance_rate"]:
        s_pct = col_series(col_name)
        df_feat[col_name] = (
            pd.Series(_parse_percent(s_pct), index=df_raw.index).fillna(med[col_name])
            if s_pct is not None
            else med[col_name]
        )

    s_rt = col_series("host_response_time")
    if s_rt is not None:
        rt_clean = s_rt.str.strip().str.lower()
        rt_mapped = rt_clean.map(RESPONSE_TIME_MAP)
        df_feat["host_response_time_missing"] = rt_mapped.isna().astype(int)
        df_feat["host_response_time_ordinal"] = rt_mapped.fillna(2).astype(int)
    else:
        df_feat["host_response_time_missing"] = 1
        df_feat["host_response_time_ordinal"] = 2

    s_rev = col_series("review_scores_rating", "rating")
    if s_rev is not None:
        rev_num = pd.to_numeric(s_rev, errors="coerce")
        df_feat["review_missing"] = rev_num.isna().astype(int)
        df_feat["review_scores_rating"] = rev_num.fillna(med["review_scores_rating"])
    else:
        df_feat["review_missing"] = 1
        df_feat["review_scores_rating"] = med["review_scores_rating"]

    # Room type one-hot
    s_room = col_series("room_type")
    room_list = (
        s_room.replace("", "Entire home/apt").str.strip().tolist()
        if s_room is not None
        else ["Entire home/apt"] * n
    )
    room_ser = pd.Series(room_list, index=df_raw.index)
    for r in ROOM_TYPES:
        df_feat[f"room_type_{r}"] = (room_ser == r).astype(int)

    # Target encodings
    df_feat["neighbourhood_cleansed_te"] = [
        float(meta["neighbourhood_te"].get(x, gm)) for x in nb_canonical
    ]
    s_prop = col_series("property_type")
    prop_raw = s_prop.str.strip().tolist() if s_prop is not None else ["Other"] * n
    df_feat["property_type_grouped_te"] = [
        float(meta["property_type_te"].get(x if x in kept_set else "Other", gm))
        for x in prop_raw
    ]

    val_cols = meta["valuation_features"]
    X_val_all = df_feat[val_cols].to_numpy(dtype=np.float32)

    # Detect historical price columns for Dual-Model Auto-Routing
    def hist_num(*names: str) -> pd.Series:
        s = col_series(*names)
        if s is None:
            return pd.Series(np.nan, index=df_raw.index, dtype=float)
        return pd.to_numeric(s.str.replace(",", "", regex=False), errors="coerce")

    h_last = hist_num("hist_last_price", "july_last_price", "last_price")
    h_med = hist_num("hist_median_price", "july_median_price", "median_price")
    h_mean = hist_num("hist_mean_price", "july_mean_price", "mean_price", "avg_price")
    anchor = h_last.fillna(h_med).fillna(h_mean)
    has_history = anchor.notna() & (anchor > 0)

    fc_idx = np.where(has_history.to_numpy())[0]
    cold_idx = np.where(~has_history.to_numpy())[0]

    # Display metadata (case-insensitive)
    s_id = col_series("id", "listing_id")
    s_name = col_series("name", "listing_name")
    ids = [
        (s_id.iloc[i] if s_id is not None and s_id.iloc[i] != "" else f"row_{i + 1}")
        for i in range(n)
    ]
    names = [
        (s_name.iloc[i] if s_name is not None and s_name.iloc[i] != "" else "Untitled Listing")
        for i in range(n)
    ]
    raw_records = df_raw.to_dict(orient="records")

    predictions: List[Optional[Dict[str, Any]]] = [None] * n
    cqr_q = float(meta.get("valuation_cqr_q", 0.0))
    clip_min = float(meta.get("clip_min", 100.0))
    clip_max = float(meta.get("clip_max", 20000.0))
    fc_dyn_pct = float(meta.get("forecast_dyn_p80_pct", 0.025))
    fc_floor_thb = max(15.0, float(meta.get("forecast_all_p90_thb", 25.0)))

    # Cold-Start inference
    if len(cold_idx) > 0:
        X_cold = X_val_all[cold_idx]
        p_raw = _run_ort(store.val_session, X_cold)
        p10_raw = _run_ort(store.val_p10_session, X_cold)
        p90_raw = _run_ort(store.val_p90_session, X_cold)

        preds = _invert_valuation_point(p_raw, meta)
        lows = np.minimum(_invert_valuation_quantile(p10_raw, -cqr_q, meta), preds)
        highs = np.maximum(_invert_valuation_quantile(p90_raw, cqr_q, meta), preds)

        for k, row_i in enumerate(cold_idx):
            predictions[row_i] = {
                "rowIndex": int(row_i),
                "id": ids[row_i],
                "name": names[row_i],
                "neighbourhood": nb_canonical[row_i] or "Bangkok",
                "room_type": room_list[row_i],
                "date": display_dates[row_i],
                "mode": "Cold-Start",
                "bandLabel": "CQR P10–P90",
                "predicted_price": round(float(preds[k]), 2),
                "price_low": round(float(lows[k]), 2),
                "price_high": round(float(highs[k]), 2),
                "hist_reference_price": None,
                "rawRow": raw_records[row_i],
            }

    # Forecast inference
    if len(fc_idx) > 0:
        df_fc = df_feat.iloc[fc_idx].copy()
        anc = anchor.iloc[fc_idx]
        fm = h_mean.iloc[fc_idx].fillna(anc)
        fmed = h_med.iloc[fc_idx].fillna(anc)
        fmin = hist_num("hist_min_price", "july_min_price").iloc[fc_idx].fillna(np.minimum(anc, fmed))
        fmax = hist_num("hist_max_price", "july_max_price").iloc[fc_idx].fillna(np.maximum(anc, fmed))
        fstd = hist_num("hist_std_price", "july_std_price").iloc[fc_idx].fillna(0.0)
        frange = hist_num("hist_price_range", "july_price_range").iloc[fc_idx].fillna(np.maximum(0.0, fmax - fmin))
        fcv_fallback = pd.Series(np.where(fm > 0, fstd / fm, 0.0), index=df_fc.index)
        fcv = hist_num("hist_price_cv", "july_price_cv").iloc[fc_idx].fillna(fcv_fallback)
        fwe = hist_num("hist_weekend_mean", "july_weekend_mean").iloc[fc_idx].fillna(fm)
        fwd = hist_num("hist_weekday_mean", "july_weekday_mean").iloc[fc_idx].fillna(fm)
        fn_uniq = hist_num("hist_n_unique", "july_n_unique").iloc[fc_idx].fillna(1.0)

        df_fc["hist_last_price"] = h_last.iloc[fc_idx].fillna(anc)
        df_fc["hist_last_7d_mean"] = hist_num("hist_last_7d_mean", "july_last_7d_mean").iloc[fc_idx].fillna(anc)
        df_fc["hist_last_7d_median"] = hist_num("hist_last_7d_median", "july_last_7d_median").iloc[fc_idx].fillna(fmed)
        df_fc["hist_mean_price"] = fm
        df_fc["hist_median_price"] = fmed
        df_fc["hist_std_price"] = fstd
        df_fc["hist_min_price"] = fmin
        df_fc["hist_max_price"] = fmax
        df_fc["hist_price_range"] = frange
        df_fc["hist_price_cv"] = fcv
        df_fc["hist_n_unique"] = fn_uniq
        df_fc["hist_trend_ratio"] = hist_num("hist_trend_ratio", "price_trend_ratio").iloc[fc_idx].fillna(1.0)
        df_fc["hist_weekend_mean"] = fwe
        df_fc["hist_weekday_mean"] = fwd
        we_ratio_fallback = pd.Series(
            np.clip(np.where(fwd > 0, fwe / fwd, 1.0), 0.5, 2.0), index=df_fc.index
        )
        df_fc["hist_weekend_ratio"] = hist_num("hist_weekend_ratio", "listing_weekend_ratio").iloc[fc_idx].fillna(
            we_ratio_fallback
        )
        df_fc["hist_dow_price"] = hist_num("hist_dow_price", "july_dow_price").iloc[fc_idx].fillna(fmed)

        X_fc = df_fc[meta["forecast_features"]].to_numpy(dtype=np.float32)
        fc_raw = _run_ort(store.fc_session, X_fc)
        fc_preds = _invert_forecast(fc_raw, meta)

        fn_uniq_arr = fn_uniq.to_numpy()
        fstd_arr = fstd.to_numpy()
        anc_arr = anc.to_numpy()

        for k, row_i in enumerate(fc_idx):
            pred = float(fc_preds[k])
            is_static = (fn_uniq_arr[k] <= 1.0) and (fstd_arr[k] == 0.0)
            band = fc_floor_thb if is_static else max(fc_floor_thb, pred * fc_dyn_pct)
            predictions[row_i] = {
                "rowIndex": int(row_i),
                "id": ids[row_i],
                "name": names[row_i],
                "neighbourhood": nb_canonical[row_i] or "Bangkok",
                "room_type": room_list[row_i],
                "date": display_dates[row_i],
                "mode": "Forecast",
                "bandLabel": "Empirical ±Err",
                "predicted_price": round(pred, 2),
                "price_low": round(max(clip_min, pred - band), 2),
                "price_high": round(min(clip_max, pred + band), 2),
                "hist_reference_price": round(float(anc_arr[k]), 2),
                "rawRow": raw_records[row_i],
            }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "predictions": predictions,
        "report": {
            "totalRows": n,
            "forecastRows": int(len(fc_idx)),
            "coldStartRows": int(len(cold_idx)),
            "detectedColumns": detected_columns,
            "missingOptionalColumns": missing_optional,
            "warnings": warnings,
            "inferenceTimeMs": elapsed_ms,
        },
    }
