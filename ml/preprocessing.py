"""
Leakage-free preprocessing and feature engineering for Bangkok Airbnb Pricing.
Designed for 100% parity with the browser-side TypeScript preprocessor (web/lib/preprocess.ts).
"""

import ast
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Exact feature order used by ONNX models (must match TypeScript preprocessor)
VALUATION_FEATURES: List[str] = [
    "accommodates",
    "beds",
    "bathrooms",
    "is_shared_bath",
    "latitude",
    "longitude",
    "num_amenities",
    "has_pool",
    "has_gym",
    "has_kitchen",
    "has_air_conditioning",
    "has_parking",
    "has_wifi",
    "host_is_superhost",
    "host_identity_verified",
    "instant_bookable",
    "years_as_host",
    "host_response_rate",
    "host_acceptance_rate",
    "host_response_time_ordinal",
    "host_response_time_missing",
    "review_scores_rating",
    "review_missing",
    "minimum_nights",
    "maximum_nights",
    "available",
    "day_of_week",
    "is_weekend",
    "is_holiday_weekend",
    "room_type_Entire home/apt",
    "room_type_Hotel room",
    "room_type_Private room",
    "room_type_Shared room",
    "neighbourhood_cleansed_te",
    "property_type_grouped_te",
]

HIST_FEATURES: List[str] = [
    "hist_last_price",
    "hist_last_7d_mean",
    "hist_last_7d_median",
    "hist_mean_price",
    "hist_median_price",
    "hist_std_price",
    "hist_min_price",
    "hist_max_price",
    "hist_price_range",
    "hist_price_cv",
    "hist_n_unique",
    "hist_trend_ratio",
    "hist_weekend_mean",
    "hist_weekday_mean",
    "hist_weekend_ratio",
    "hist_dow_price",
]

FORECAST_FEATURES: List[str] = VALUATION_FEATURES + HIST_FEATURES

ROOM_TYPES: List[str] = [
    "Entire home/apt",
    "Hotel room",
    "Private room",
    "Shared room",
]

RESPONSE_TIME_ORDER: List[str] = [
    "within an hour",
    "within a few hours",
    "within a day",
    "a few days or more",
]
RESPONSE_TIME_MAP: Dict[str, int] = {v: i for i, v in enumerate(RESPONSE_TIME_ORDER)}

# Major Thai holiday periods in Jul–Aug 2022 (and reusable month-day patterns)
THAI_HOLIDAY_DATES = {
    "2022-07-13", "2022-07-14", "2022-07-15", "2022-07-16", "2022-07-17",
    "2022-07-28", "2022-07-29", "2022-07-30", "2022-07-31",
    "2022-08-12", "2022-08-13", "2022-08-14",
}

THAI_HOLIDAY_MONTH_DAYS = {
    (1, 1), (4, 13), (4, 14), (4, 15),
    (7, 13), (7, 14), (7, 15), (7, 16), (7, 17),
    (7, 28), (7, 29), (7, 30), (7, 31),
    (8, 12), (8, 13), (8, 14),
    (12, 5), (12, 10), (12, 31),
}


def _parse_amenities_list(val) -> List[str]:
    if pd.isna(val):
        return []
    s = str(val).strip()
    if not s:
        return []
    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, (list, tuple)):
            return [str(item).strip().lower() for item in parsed]
    except Exception:
        pass
    # Fallback for comma-separated strings
    return [x.strip().strip('"').strip("'").lower() for x in s.strip("[]").split(",") if x.strip()]


def _has_amenity(items: List[str], kind: str) -> int:
    """Smart amenity matcher that avoids common false positives like 'whirlpool' or 'no parking'."""
    for item in items:
        if kind == "pool":
            if ("pool" in item) and ("whirlpool" not in item) and ("pool table" not in item):
                return 1
        elif kind == "gym":
            if ("gym" in item) or ("fitness" in item):
                return 1
        elif kind == "kitchen":
            if "kitchen" in item:
                return 1
        elif kind == "air_conditioning":
            if ("air conditioning" in item) or ("ac -" in item) or (item == "ac"):
                return 1
        elif kind == "parking":
            if ("parking" in item) and ("no parking" not in item) and ("paid parking off" not in item):
                return 1
        elif kind == "wifi":
            if "wifi" in item or "wi-fi" in item:
                return 1
    return 0


def _parse_bool(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"t": 1, "true": 1, "1": 1, "yes": 1, "f": 0, "false": 0, "0": 0, "no": 0})
        .fillna(0)
        .astype(int)
    )


def _parse_percent(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        s = series.astype(float)
        return np.where(s > 1.0, s / 100.0, s)
    cleaned = series.astype(str).str.strip().str.rstrip("%")
    nums = pd.to_numeric(cleaned, errors="coerce")
    return np.where(nums > 1.0, nums / 100.0, nums)


def _parse_bathrooms(series: pd.Series) -> Tuple[pd.Series, pd.Series]:
    text = series.fillna("").astype(str)
    extracted = text.str.extract(r"(\d+\.?\d*)")[0]
    nums = pd.to_numeric(extracted, errors="coerce")
    half_mask = text.str.contains("half", case=False, na=False) & nums.isna()
    nums.loc[half_mask] = 0.5
    is_shared = text.str.contains("shared", case=False, na=False).astype(int)
    return nums, is_shared


def clean_listings(df_list: pd.DataFrame, reference_date: str = "2022-08-01") -> pd.DataFrame:
    """Clean raw listings.csv without using any target/price information (leakage-free)."""
    df = df_list.copy()

    df["host_response_rate"] = _parse_percent(df["host_response_rate"])
    df["host_acceptance_rate"] = _parse_percent(df["host_acceptance_rate"])

    df["bathrooms"], df["is_shared_bath"] = _parse_bathrooms(df["bathrooms_text"])

    for col in ["host_is_superhost", "host_identity_verified", "instant_bookable"]:
        df[col] = _parse_bool(df[col]) if col in df.columns else 0

    ref_dt = pd.to_datetime(reference_date)
    df["years_as_host"] = (
        ref_dt - pd.to_datetime(df["host_since"], errors="coerce")
    ).dt.days / 365.25

    # Single-pass amenities parsing
    parsed_amenities = df["amenities"].apply(_parse_amenities_list)
    df["num_amenities"] = parsed_amenities.apply(len)
    df["has_pool"] = parsed_amenities.apply(lambda x: _has_amenity(x, "pool"))
    df["has_gym"] = parsed_amenities.apply(lambda x: _has_amenity(x, "gym"))
    df["has_kitchen"] = parsed_amenities.apply(lambda x: _has_amenity(x, "kitchen"))
    df["has_air_conditioning"] = parsed_amenities.apply(lambda x: _has_amenity(x, "air_conditioning"))
    df["has_parking"] = parsed_amenities.apply(lambda x: _has_amenity(x, "parking"))
    df["has_wifi"] = parsed_amenities.apply(lambda x: _has_amenity(x, "wifi"))

    # Missing flags BEFORE imputation
    df["review_missing"] = df["review_scores_rating"].isna().astype(int)
    df["host_response_time_missing"] = df["host_response_time"].isna().astype(int)
    df["host_response_time_ordinal"] = (
        df["host_response_time"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(RESPONSE_TIME_MAP)
        .fillna(2)
        .astype(int)
    )

    # Numeric coercion
    for col in ["accommodates", "beds", "latitude", "longitude", "review_scores_rating"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add date/calendar features (no day_of_month to prevent leakage)."""
    out = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(out["date"]):
        out["date"] = pd.to_datetime(out["date"], errors="coerce")

    out["day_of_week"] = out["date"].dt.dayofweek.fillna(0).astype(int)
    # Friday (4) and Saturday (5) nights are weekend nights in hospitality
    out["is_weekend"] = out["day_of_week"].isin([4, 5]).astype(int)

    md = list(zip(out["date"].dt.month.fillna(0).astype(int), out["date"].dt.day.fillna(0).astype(int)))
    out["is_holiday_weekend"] = [1 if pair in THAI_HOLIDAY_MONTH_DAYS else 0 for pair in md]

    if "available" in out.columns:
        out["available"] = _parse_bool(out["available"])
    else:
        out["available"] = 1

    if "minimum_nights" in out.columns:
        out["minimum_nights"] = pd.to_numeric(out["minimum_nights"], errors="coerce").fillna(1.0)
    else:
        out["minimum_nights"] = 1.0

    if "maximum_nights" in out.columns:
        out["maximum_nights"] = pd.to_numeric(out["maximum_nights"], errors="coerce").fillna(365.0)
    else:
        out["maximum_nights"] = 365.0
    return out


def fit_encoders_and_imputers(
    df_train_merged: pd.DataFrame,
    smoothing_m: float = 20.0,
) -> Dict:
    """
    Fit all medians, rare property types, and Bayesian-smoothed target encodings
    STRICTLY on training data at the UNIQUE LISTING level (avoiding 31x calendar-row
    overcounting that defeats smoothing on small districts).
    """
    # Aggregate to listing-level mean price so every unique listing has equal weight
    listing_prices = (
        df_train_merged.groupby("id")["price"]
        .agg(listing_mean_price="mean", listing_median_price="median")
        .reset_index()
    )
    listings_train = df_train_merged.drop_duplicates(subset=["id"]).merge(
        listing_prices, on="id", how="left"
    )

    global_mean = float(listings_train["listing_mean_price"].mean())
    global_median = float(listings_train["listing_median_price"].median())

    impute_cols = [
        "accommodates",
        "beds",
        "bathrooms",
        "latitude",
        "longitude",
        "years_as_host",
        "host_response_rate",
        "host_acceptance_rate",
        "review_scores_rating",
        "minimum_nights",
        "maximum_nights",
    ]
    medians = {}
    for col in impute_cols:
        val = float(listings_train[col].median()) if col in listings_train.columns else 0.0
        medians[col] = 0.0 if np.isnan(val) else val

    # Rare property types (< 50 unique listings in training)
    prop_counts = listings_train["property_type"].value_counts()
    kept_property_types = sorted(prop_counts[prop_counts >= 50].index.tolist())

    # Smoothed Target Encoding on UNIQUE LISTING counts:
    # (n_listings * group_mean + m * global_mean) / (n_listings + m)
    def _smoothed_te(series_cat: pd.Series, series_y: pd.Series) -> Dict[str, float]:
        stats = pd.DataFrame({"cat": series_cat.fillna("Other"), "y": series_y}).groupby("cat")["y"].agg(["count", "mean"])
        smoothed = (stats["count"] * stats["mean"] + smoothing_m * global_mean) / (stats["count"] + smoothing_m)
        return {str(k): round(float(v), 4) for k, v in smoothed.items()}

    nb_te = _smoothed_te(listings_train["neighbourhood_cleansed"], listings_train["listing_mean_price"])
    prop_grouped = listings_train["property_type"].where(
        listings_train["property_type"].isin(kept_property_types), "Other"
    )
    prop_te = _smoothed_te(prop_grouped, listings_train["listing_mean_price"])

    # Also compute district summary (median price + lat/lon centroid) for the interactive web UI!
    district_summary = []
    for nb, grp in listings_train.groupby("neighbourhood_cleansed"):
        district_summary.append({
            "name": str(nb),
            "lat": round(float(grp["latitude"].median()), 5),
            "lon": round(float(grp["longitude"].median()), 5),
            "median_price": round(float(grp["listing_median_price"].median()), 1),
            "mean_price": round(float(grp["listing_mean_price"].mean()), 1),
            "listing_count": int(len(grp)),
            "te_value": nb_te.get(str(nb), round(global_mean, 4)),
        })
    district_summary.sort(key=lambda x: x["name"])

    return {
        "global_mean": round(global_mean, 4),
        "global_median": round(global_median, 4),
        "medians": {k: round(v, 5) for k, v in medians.items()},
        "kept_property_types": kept_property_types,
        "neighbourhood_te": nb_te,
        "property_type_te": prop_te,
        "districts": district_summary,
    }


def apply_encoders_and_imputers(df: pd.DataFrame, meta: Dict) -> pd.DataFrame:
    """Transform a merged dataframe using fitted metadata (leakage-free)."""
    out = df.copy()
    medians = meta["medians"]
    for col, val in medians.items():
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(val)
        else:
            out[col] = val

    # Room type one-hot encoding (fixed 4 columns)
    rt = out["room_type"].fillna("").astype(str).str.strip()
    for r in ROOM_TYPES:
        out[f"room_type_{r}"] = (rt == r).astype(int)

    # Target encoding
    gm = meta["global_mean"]
    out["neighbourhood_cleansed_te"] = (
        out["neighbourhood_cleansed"].fillna("Other").astype(str).map(meta["neighbourhood_te"]).fillna(gm)
    )
    kept_set = set(meta["kept_property_types"])
    prop_grouped = out["property_type"].fillna("Other").astype(str).where(
        out["property_type"].fillna("Other").astype(str).isin(kept_set), "Other"
    )
    out["property_type_grouped_te"] = prop_grouped.map(meta["property_type_te"]).fillna(gm)

    # Ensure zero NaNs across all valuation features (e.g. if a calendar id is absent in listings.csv)
    for col in VALUATION_FEATURES:
        if col not in out.columns:
            out[col] = 0.0
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)

    return out


def compute_history_stats(df_history: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute strictly past-only historical price statistics from df_history.
    Returns (listing_stats_df, dow_stats_df).
    """
    src = df_history.sort_values(["id", "date"]).copy()
    if "day_of_week" not in src.columns:
        src["day_of_week"] = src["date"].dt.dayofweek
    if "is_weekend" not in src.columns:
        src["is_weekend"] = src["day_of_week"].isin([4, 5]).astype(int)

    base = (
        src.groupby("id")["price"]
        .agg(
            hist_mean_price="mean",
            hist_median_price="median",
            hist_min_price="min",
            hist_max_price="max",
            hist_std_price="std",
            hist_last_price="last",
            hist_n_unique="nunique",
        )
        .reset_index()
    )
    base["hist_std_price"] = base["hist_std_price"].fillna(0.0)
    base["hist_price_range"] = base["hist_max_price"] - base["hist_min_price"]
    base["hist_price_cv"] = (
        base["hist_std_price"] / base["hist_mean_price"].replace(0, np.nan)
    ).fillna(0.0)

    max_d = src["date"].max()
    min_d = src["date"].min()

    last_7d = (
        src[src["date"] >= (max_d - pd.Timedelta(days=6))]
        .groupby("id")["price"]
        .agg(hist_last_7d_mean="mean", hist_last_7d_median="median")
        .reset_index()
    )
    first_7d = (
        src[src["date"] <= (min_d + pd.Timedelta(days=6))]
        .groupby("id")["price"]
        .agg(hist_first_7d_mean="mean")
        .reset_index()
    )

    stats = base.merge(last_7d, on="id", how="left").merge(first_7d, on="id", how="left")
    stats["hist_last_7d_mean"] = stats["hist_last_7d_mean"].fillna(stats["hist_mean_price"])
    stats["hist_last_7d_median"] = stats["hist_last_7d_median"].fillna(stats["hist_median_price"])
    stats["hist_first_7d_mean"] = stats["hist_first_7d_mean"].fillna(stats["hist_mean_price"])
    stats["hist_trend_ratio"] = (
        stats["hist_last_7d_mean"] / stats["hist_first_7d_mean"].replace(0, np.nan)
    ).fillna(1.0).clip(0.5, 2.0)

    we = src[src["is_weekend"] == 1].groupby("id")["price"].mean().rename("hist_weekend_mean")
    wd = src[src["is_weekend"] == 0].groupby("id")["price"].mean().rename("hist_weekday_mean")
    we_df = pd.concat([we, wd], axis=1).reset_index()
    stats = stats.merge(we_df, on="id", how="left")
    stats["hist_weekend_mean"] = stats["hist_weekend_mean"].fillna(stats["hist_mean_price"])
    stats["hist_weekday_mean"] = stats["hist_weekday_mean"].fillna(stats["hist_mean_price"])
    stats["hist_weekend_ratio"] = (
        stats["hist_weekend_mean"] / stats["hist_weekday_mean"].replace(0, np.nan)
    ).fillna(1.0).clip(0.5, 2.0)

    stats = stats.drop(columns=["hist_first_7d_mean"])

    dow_stats = (
        src.groupby(["id", "day_of_week"])["price"]
        .median()
        .rename("hist_dow_price")
        .reset_index()
    )
    return stats, dow_stats


def attach_history_stats(
    df_target: pd.DataFrame,
    listing_stats: pd.DataFrame,
    dow_stats: pd.DataFrame,
    cold_start_fallback_price: pd.Series,
) -> pd.DataFrame:
    """
    Merge past-only history stats into df_target.
    For cold-start listings (missing from history), fill coherently using
    cold_start_fallback_price (e.g., Valuation Model predictions) with std=0, range=0.
    """
    out = df_target.merge(listing_stats, on="id", how="left")
    out = out.merge(dow_stats, on=["id", "day_of_week"], how="left")

    fb = pd.Series(np.asarray(cold_start_fallback_price, dtype=float), index=out.index)

    price_cols = [
        "hist_last_price",
        "hist_last_7d_mean",
        "hist_last_7d_median",
        "hist_mean_price",
        "hist_median_price",
        "hist_min_price",
        "hist_max_price",
        "hist_weekend_mean",
        "hist_weekday_mean",
    ]
    for col in price_cols:
        out[col] = out[col].fillna(fb)

    out["hist_dow_price"] = out["hist_dow_price"].fillna(out["hist_median_price"]).fillna(fb)
    out["hist_std_price"] = out["hist_std_price"].fillna(0.0)
    out["hist_price_range"] = out["hist_price_range"].fillna(0.0)
    out["hist_price_cv"] = out["hist_price_cv"].fillna(0.0)
    out["hist_n_unique"] = out["hist_n_unique"].fillna(1.0)
    out["hist_trend_ratio"] = out["hist_trend_ratio"].fillna(1.0)
    out["hist_weekend_ratio"] = out["hist_weekend_ratio"].fillna(1.0)

    return out
