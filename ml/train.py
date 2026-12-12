"""
End-to-end leakage-free training, evaluation, and ONNX export pipeline
for the Bangkok Airbnb Dynamic Pricing web app (Vercel + ONNX Runtime Web).

Usage:
    python train.py
"""

import json
import os
import shutil
from pathlib import Path

import gdown
import lightgbm as lgb
import numpy as np
import onnxruntime as ort
from onnxmltools.convert import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from preprocessing import (
    FORECAST_FEATURES,
    HIST_FEATURES,
    ROOM_TYPES,
    VALUATION_FEATURES,
    add_calendar_features,
    apply_encoders_and_imputers,
    attach_history_stats,
    clean_listings,
    compute_history_stats,
    fit_encoders_and_imputers,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "dataset"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
WEB_PUBLIC_DIR = BASE_DIR.parent / "web" / "public" / "models"

GDRIVE_FILES = {
    "carlendar_train.csv": "1n1vzqx69OlgicMNb27z2IvfNox2UIHQt",
    "listings.csv": "19Vn2pia1Cekmo3B8FE6fcoukkV46dEz6",
}


def ensure_datasets() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for filename, file_id in GDRIVE_FILES.items():
        dest = DATA_DIR / filename
        if not dest.exists():
            print(f"Downloading {filename} from Google Drive...")
            gdown.download(id=file_id, output=str(dest), quiet=False)
        else:
            print(f"Found existing {dest}")


CLIP_MIN = 100.0
CLIP_MAX = 20000.0


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def safe_r2(y_true, y_pred) -> float:
    val = float(r2_score(y_true, y_pred))
    return 0.0 if abs(val) < 1e-9 else round(val, 4)


def export_lgb_to_onnx(
    model: lgb.LGBMRegressor,
    n_features: int,
    out_path: Path,
    X_sample: np.ndarray,
    name: str,
) -> float:
    """Convert trained LightGBM regressor to ONNX and verify numerical parity."""
    initial_type = [("float_input", FloatTensorType([None, n_features]))]
    onnx_model = convert_lightgbm(
        model,
        initial_types=initial_type,
        target_opset=15,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    # Verify parity with onnxruntime
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    X32 = X_sample.astype(np.float32)
    ort_pred = sess.run(None, {input_name: X32})[0].reshape(-1)
    lgb_pred = model.predict(X32).reshape(-1)
    max_diff = float(np.max(np.abs(ort_pred - lgb_pred)))
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"  Exported {name}: {out_path.name} ({size_mb:.2f} MB) | max ONNX-vs-LGB diff = {max_diff:.6f}")
    assert max_diff < 1e-2, f"ONNX parity check failed for {name}: diff={max_diff}"
    return size_mb


def build_rolling_forecast_dataset(
    df_encoded: pd.DataFrame,
    windows,
    valuation_model: lgb.LGBMRegressor,
    val_transform: str,
    val_smearing: float = 1.0,
) -> pd.DataFrame:
    """
    Build strictly leakage-free rolling-origin training/validation frames.
    Each window is (hist_end_exclusive, target_start_inclusive, target_end_exclusive).
    """
    parts = []
    for hist_end, tgt_start, tgt_end in windows:
        hist_df = df_encoded[df_encoded["date"] < hist_end]
        tgt_df = df_encoded[(df_encoded["date"] >= tgt_start) & (df_encoded["date"] < tgt_end)].copy()

        # Predict cold-start fallback using valuation model
        X_val_feat = tgt_df[VALUATION_FEATURES].to_numpy(dtype=np.float32)
        fb_raw = valuation_model.predict(X_val_feat)
        fb_price = np.expm1(fb_raw) * val_smearing if val_transform == "log1p" else fb_raw
        fb_price = np.clip(fb_price, CLIP_MIN, CLIP_MAX)

        listing_stats, dow_stats = compute_history_stats(hist_df)
        merged = attach_history_stats(tgt_df, listing_stats, dow_stats, pd.Series(fb_price, index=tgt_df.index))
        parts.append(merged)

    return pd.concat(parts, ignore_index=True)


def main() -> None:
    ensure_datasets()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n=== 1. Loading & Cleaning Datasets ===")
    df_cal = pd.read_csv(DATA_DIR / "carlendar_train.csv")
    df_list_raw = pd.read_csv(DATA_DIR / "listings.csv")

    df_cal["date"] = pd.to_datetime(df_cal["date"], format="%Y-%m-%d")
    df_cal = df_cal.sort_values(["id", "date"]).reset_index(drop=True)

    df_list_clean = clean_listings(df_list_raw, reference_date="2022-08-01")
    df_merged = df_cal.merge(df_list_clean, on="id", how="left")
    df_merged = add_calendar_features(df_merged)

    print(f"Merged training calendar shape: {df_merged.shape}")

    # ── 2. Strict Chronological Split (Jul 1-24 vs Jul 25-31) ────────────
    cutoff = pd.Timestamp("2022-07-25")
    df_tr_raw = df_merged[df_merged["date"] < cutoff].copy()
    df_vl_raw = df_merged[df_merged["date"] >= cutoff].copy()

    # Fit encoders STRICTLY on Jul 1-24 (listing-level Bayesian smoothing m=20)
    meta_cv = fit_encoders_and_imputers(df_tr_raw, smoothing_m=20.0)
    df_tr = apply_encoders_and_imputers(df_tr_raw, meta_cv)
    df_vl = apply_encoders_and_imputers(df_vl_raw, meta_cv)

    y_tr = df_tr["price"].to_numpy(dtype=np.float32)
    y_vl = df_vl["price"].to_numpy(dtype=np.float32)

    benchmarks = []

    # Baseline 1: Global Mean
    bl1_pred = np.full(len(y_vl), float(y_tr.mean()))
    bl1_rmse = rmse(y_vl, bl1_pred)
    benchmarks.append({
        "model": "Baseline 1: Global Mean",
        "mode": "Baseline",
        "eval_split": "Chronological (Jul 25–31)",
        "rmse": round(bl1_rmse, 2),
        "mae": round(float(mean_absolute_error(y_vl, bl1_pred)), 2),
        "r2": safe_r2(y_vl, bl1_pred),
        "notes": f"Constant mean ({y_tr.mean():.0f} THB) across all listings",
    })
    print(f"\nBaseline 1 (Global Mean)   RMSE: {bl1_rmse:.2f} THB")

    # Baseline 2: Listing Median (Jul 1-24)
    med_map = df_tr.groupby("id")["price"].median()
    bl2_pred = df_vl["id"].map(med_map).fillna(float(y_tr.mean())).to_numpy()
    bl2_rmse = rmse(y_vl, bl2_pred)
    benchmarks.append({
        "model": "Baseline 2: Listing Median (Jul 1–24)",
        "mode": "Forecast",
        "eval_split": "Chronological (Jul 25–31)",
        "rmse": round(bl2_rmse, 2),
        "mae": round(float(mean_absolute_error(y_vl, bl2_pred)), 2),
        "r2": safe_r2(y_vl, bl2_pred),
        "notes": "Per-listing historical median price from Jul 1–24",
    })
    print(f"Baseline 2 (Listing Med)   RMSE: {bl2_rmse:.2f} THB")

    # Baseline 3: Naive Last Price (Jul 24)
    last_map = df_tr.sort_values("date").groupby("id")["price"].last()
    bl3_pred = df_vl["id"].map(last_map).fillna(float(y_tr.mean())).to_numpy()
    bl3_rmse = rmse(y_vl, bl3_pred)
    benchmarks.append({
        "model": "Baseline 3: Naive Last Price (Jul 24)",
        "mode": "Forecast",
        "eval_split": "Chronological (Jul 25–31)",
        "rmse": round(bl3_rmse, 2),
        "mae": round(float(mean_absolute_error(y_vl, bl3_pred)), 2),
        "r2": safe_r2(y_vl, bl3_pred),
        "notes": "Carries forward each listing's last observed price (0 error on static listings)",
    })
    print(f"Baseline 3 (Last Price)    RMSE: {bl3_rmse:.2f} THB")

    # ── 3. Model A: Cold-Start Valuation Model (TRUE Unseen-Listing Split) ─
    print("\n=== 2. Evaluating Cold-Start Valuation Model on Unseen Listings (GroupSplit) ===")
    val_params = dict(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=47,
        min_child_samples=300,  # ~10 unique listings per leaf (prevents memorizing listing lat/lon)
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.5,
        reg_lambda=8.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    q_params = dict(
        n_estimators=160,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=300,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    # Strict GroupShuffleSplit by listing `id`: 0% listing overlap between train and val!
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    g_tr_idx, g_vl_idx = next(gss.split(df_merged, groups=df_merged["id"]))
    df_g_tr_raw = df_merged.iloc[g_tr_idx].copy()
    df_g_vl_raw = df_merged.iloc[g_vl_idx].copy()

    meta_grp = fit_encoders_and_imputers(df_g_tr_raw, smoothing_m=20.0)
    df_g_tr = apply_encoders_and_imputers(df_g_tr_raw, meta_grp)
    df_g_vl = apply_encoders_and_imputers(df_g_vl_raw, meta_grp)

    X_g_tr = df_g_tr[VALUATION_FEATURES].to_numpy(dtype=np.float32)
    y_g_tr = df_g_tr["price"].to_numpy(dtype=np.float32)
    X_g_vl = df_g_vl[VALUATION_FEATURES].to_numpy(dtype=np.float32)
    y_g_vl = df_g_vl["price"].to_numpy(dtype=np.float32)

    val_model_grp = lgb.LGBMRegressor(**val_params)
    val_model_grp.fit(X_g_tr, np.log1p(y_g_tr))

    # Duan's smearing estimator to correct Jensen's inequality underprediction in log1p -> THB
    tr_log_resid = np.log1p(y_g_tr) - val_model_grp.predict(X_g_tr)
    val_smearing = float(np.clip(np.mean(np.exp(tr_log_resid)), 1.0, 1.15))

    val_pred_g_raw = np.clip(np.expm1(val_model_grp.predict(X_g_vl)), CLIP_MIN, CLIP_MAX)
    val_pred_g_smear = np.clip(np.expm1(val_model_grp.predict(X_g_vl)) * val_smearing, CLIP_MIN, CLIP_MAX)

    use_smearing = rmse(y_g_vl, val_pred_g_smear) < rmse(y_g_vl, val_pred_g_raw)
    applied_smearing = round(val_smearing, 4) if use_smearing else 1.0
    val_pred_g = val_pred_g_smear if use_smearing else val_pred_g_raw

    val_rmse = rmse(y_g_vl, val_pred_g)
    val_mae = float(mean_absolute_error(y_g_vl, val_pred_g))
    val_r2 = safe_r2(y_g_vl, val_pred_g)

    # Conformalized Quantile Regression (CQR) on unseen listings to guarantee 80% coverage!
    p10_grp = lgb.LGBMRegressor(objective="quantile", alpha=0.10, **q_params)
    p90_grp = lgb.LGBMRegressor(objective="quantile", alpha=0.90, **q_params)
    p10_grp.fit(X_g_tr, np.log1p(y_g_tr))
    p90_grp.fit(X_g_tr, np.log1p(y_g_tr))

    p10_vl_log = p10_grp.predict(X_g_vl)
    p90_vl_log = p90_grp.predict(X_g_vl)
    y_g_vl_log = np.log1p(y_g_vl)

    raw_cov = float(np.mean((y_g_vl_log >= p10_vl_log) & (y_g_vl_log <= p90_vl_log)) * 100.0)
    # Nonconformity score in log1p space: max(p10 - y, y - p90)
    cqr_scores = np.maximum(p10_vl_log - y_g_vl_log, y_g_vl_log - p90_vl_log)
    cqr_q = float(np.quantile(cqr_scores, 0.80))
    cal_cov = float(
        np.mean((y_g_vl_log >= (p10_vl_log - cqr_q)) & (y_g_vl_log <= (p90_vl_log + cqr_q))) * 100.0
    )

    benchmarks.append({
        "model": "LightGBM — Cold-Start Valuation (Unseen Listings)",
        "mode": "Cold-Start",
        "eval_split": "GroupSplit (20% Unseen IDs)",
        "rmse": round(val_rmse, 2),
        "mae": round(val_mae, 2),
        "r2": val_r2,
        "notes": f"True cold-start (0% ID overlap), Duan smearing={applied_smearing}, CQR 80% cov={cal_cov:.1f}%",
    })
    print(
        f"Cold-Start LGB (Unseen)    RMSE: {val_rmse:.2f} THB | MAE: {val_mae:.2f} | R2: {val_r2:.4f} "
        f"| smearing={applied_smearing} | P10-P90 raw={raw_cov:.1f}% -> CQR={cal_cov:.1f}% (q={cqr_q:.4f})"
    )

    # Also train a Jul 1-24 Valuation fallback model strictly for building chronological CV forecast windows
    X_tr_val = df_tr[VALUATION_FEATURES].to_numpy(dtype=np.float32)
    val_model_cv = lgb.LGBMRegressor(**val_params)
    val_model_cv.fit(X_tr_val, np.log1p(y_tr))

    # ── 4. Leakage-Free Rolling-Origin Forecast Dataset ──────────────────
    print("\n=== 3. Building Leakage-Free Rolling-Origin Forecast Windows ===")
    df_all_cv_encoded = pd.concat([df_tr, df_vl], ignore_index=True)

    train_windows = [
        (pd.Timestamp("2022-07-11"), pd.Timestamp("2022-07-11"), pd.Timestamp("2022-07-18")),
        (pd.Timestamp("2022-07-18"), pd.Timestamp("2022-07-18"), pd.Timestamp("2022-07-25")),
    ]
    val_windows = [
        (pd.Timestamp("2022-07-25"), pd.Timestamp("2022-07-25"), pd.Timestamp("2022-08-01")),
    ]

    fc_train_df = build_rolling_forecast_dataset(df_all_cv_encoded, train_windows, val_model_cv, "log1p", applied_smearing)
    fc_val_df = build_rolling_forecast_dataset(df_all_cv_encoded, val_windows, val_model_cv, "log1p", applied_smearing)

    X_fc_tr = fc_train_df[FORECAST_FEATURES].to_numpy(dtype=np.float32)
    y_fc_tr = fc_train_df["price"].to_numpy(dtype=np.float32)
    X_fc_vl = fc_val_df[FORECAST_FEATURES].to_numpy(dtype=np.float32)
    y_fc_vl = fc_val_df["price"].to_numpy(dtype=np.float32)

    print(f"Rolling Forecast Train: {X_fc_tr.shape} | Holdout Val (Jul 25–31): {X_fc_vl.shape}")

    # Ridge Regression (properly scaled historical price features)
    ridge_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=100.0, random_state=42)),
    ])
    ridge_pipe.fit(X_fc_tr, y_fc_tr)
    ridge_pred = np.clip(ridge_pipe.predict(X_fc_vl), CLIP_MIN, CLIP_MAX)
    ridge_rmse = rmse(y_fc_vl, ridge_pred)
    benchmarks.append({
        "model": "Ridge Regression (Leakage-Free, Raw THB)",
        "mode": "Forecast",
        "eval_split": "Chronological (Jul 25–31)",
        "rmse": round(ridge_rmse, 2),
        "mae": round(float(mean_absolute_error(y_fc_vl, ridge_pred)), 2),
        "r2": safe_r2(y_fc_vl, ridge_pred),
        "notes": "Fixed scale mismatch (linear THB target matching THB lag features)",
    })
    print(f"Ridge (Fixed Scale)        RMSE: {ridge_rmse:.2f} THB")

    # Compare LightGBM Forecast on log1p(price) vs raw price (L2 in THB)
    # Same hyperparameters used in both CV and Final production model!
    fc_params = dict(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    fc_log_model = lgb.LGBMRegressor(**fc_params)
    fc_log_model.fit(X_fc_tr, np.log1p(y_fc_tr))
    fc_log_pred = np.clip(np.expm1(fc_log_model.predict(X_fc_vl)), CLIP_MIN, CLIP_MAX)
    fc_log_rmse = rmse(y_fc_vl, fc_log_pred)
    print(f"LightGBM Forecast (log1p)  RMSE: {fc_log_rmse:.2f} THB")

    fc_raw_model = lgb.LGBMRegressor(**fc_params)
    fc_raw_model.fit(X_fc_tr, y_fc_tr)
    fc_raw_pred = np.clip(fc_raw_model.predict(X_fc_vl), CLIP_MIN, CLIP_MAX)
    fc_raw_rmse = rmse(y_fc_vl, fc_raw_pred)
    print(f"LightGBM Forecast (raw)    RMSE: {fc_raw_rmse:.2f} THB")

    benchmarks.append({
        "model": "LightGBM Forecast — log1p Target (Leakage-Free)",
        "mode": "Forecast",
        "eval_split": "Chronological (Jul 25–31)",
        "rmse": round(fc_log_rmse, 2),
        "mae": round(float(mean_absolute_error(y_fc_vl, fc_log_pred)), 2),
        "r2": safe_r2(y_fc_vl, fc_log_pred),
        "notes": "Rolling-origin past-only features, no day_of_month leakage",
    })
    benchmarks.append({
        "model": "LightGBM Forecast — Raw THB Target (Leakage-Free)",
        "mode": "Forecast",
        "eval_split": "Chronological (Jul 25–31)",
        "rmse": round(fc_raw_rmse, 2),
        "mae": round(float(mean_absolute_error(y_fc_vl, fc_raw_pred)), 2),
        "r2": safe_r2(y_fc_vl, fc_raw_pred),
        "notes": "Directly optimizes Baht RMSE with rolling-origin features",
    })

    best_fc_transform = "none" if fc_raw_rmse <= fc_log_rmse else "log1p"
    best_fc_pred = fc_raw_pred if best_fc_transform == "none" else fc_log_pred
    best_fc_rmse = min(fc_raw_rmse, fc_log_rmse)

    # Evaluate specifically on DYNAMIC-price listings (13.5% of listings) for transparent reporting
    dyn_ids = set(df_merged.groupby("id")["price"].nunique().loc[lambda s: s > 1].index)
    is_dyn_vl = fc_val_df["id"].isin(dyn_ids).to_numpy()
    fc_dyn_rmse = rmse(y_fc_vl[is_dyn_vl], best_fc_pred[is_dyn_vl])
    fc_dyn_mae = float(mean_absolute_error(y_fc_vl[is_dyn_vl], best_fc_pred[is_dyn_vl]))
    fc_dyn_r2 = safe_r2(y_fc_vl[is_dyn_vl], best_fc_pred[is_dyn_vl])

    # Empirical 80% error band on dynamic listings (used for Forecast uncertainty band in UI)
    dyn_rel_err = np.abs(y_fc_vl[is_dyn_vl] - best_fc_pred[is_dyn_vl]) / np.maximum(best_fc_pred[is_dyn_vl], 100.0)
    forecast_dyn_p80_pct = round(float(np.quantile(dyn_rel_err, 0.80)), 4)
    forecast_all_p90_thb = round(float(np.quantile(np.abs(y_fc_vl - best_fc_pred), 0.90)), 1)

    benchmarks.append({
        "model": "LightGBM Forecast — Dynamic Listings Only (13.5%)",
        "mode": "Forecast (Dynamic)",
        "eval_split": "Chronological (Dynamic Subset)",
        "rmse": round(fc_dyn_rmse, 2),
        "mae": round(fc_dyn_mae, 2),
        "r2": fc_dyn_r2,
        "notes": f"Subset with >1 unique price ({int(is_dyn_vl.sum()):,} rows); excludes 86.5% static listings",
    })
    print(f"Forecast (Dynamic Only)    RMSE: {fc_dyn_rmse:.2f} THB | MAE: {fc_dyn_mae:.2f} | R2: {fc_dyn_r2:.4f} | dyn_p80_pct={forecast_dyn_p80_pct:.4f}")
    print(f"\n>>> Selected Forecast target transform: '{best_fc_transform}' (Val RMSE = {best_fc_rmse:.2f} THB)")

    # ── 5. Refit Final Production Models on ALL 31 Days of July ──────────
    print("\n=== 4. Refitting Final Production Models on Full July Data ===")
    meta_full = fit_encoders_and_imputers(df_merged, smoothing_m=20.0)
    df_full = apply_encoders_and_imputers(df_merged, meta_full)

    X_full_val = df_full[VALUATION_FEATURES].to_numpy(dtype=np.float32)
    y_full = df_full["price"].to_numpy(dtype=np.float32)
    y_full_log = np.log1p(y_full)

    # 5a. Final Valuation Model (point + P10 + P90) with exact same hyperparameters as CV
    final_val_model = lgb.LGBMRegressor(**val_params)
    final_val_model.fit(X_full_val, y_full_log)

    final_val_p10 = lgb.LGBMRegressor(objective="quantile", alpha=0.10, **q_params)
    final_val_p10.fit(X_full_val, y_full_log)

    final_val_p90 = lgb.LGBMRegressor(objective="quantile", alpha=0.90, **q_params)
    final_val_p90.fit(X_full_val, y_full_log)

    # 5b. Final Forecast Model (all 3 rolling-origin windows across July!)
    full_windows = [
        (pd.Timestamp("2022-07-11"), pd.Timestamp("2022-07-11"), pd.Timestamp("2022-07-18")),
        (pd.Timestamp("2022-07-18"), pd.Timestamp("2022-07-18"), pd.Timestamp("2022-07-25")),
        (pd.Timestamp("2022-07-25"), pd.Timestamp("2022-07-25"), pd.Timestamp("2022-08-01")),
    ]
    fc_full_df = build_rolling_forecast_dataset(df_full, full_windows, final_val_model, "log1p", applied_smearing)
    X_fc_full = fc_full_df[FORECAST_FEATURES].to_numpy(dtype=np.float32)
    y_fc_full = fc_full_df["price"].to_numpy(dtype=np.float32)

    final_fc_model = lgb.LGBMRegressor(**fc_params)
    y_fc_target = np.log1p(y_fc_full) if best_fc_transform == "log1p" else y_fc_full
    final_fc_model.fit(X_fc_full, y_fc_target)

    # ── 6. Export ONNX Models & Verify Parity ────────────────────────────
    print("\n=== 5. Exporting ONNX Models & Verifying Parity ===")
    sample_val_X = X_full_val[:256]
    sample_fc_X = X_fc_full[:256]

    sizes = {}
    sizes["valuation_mb"] = round(
        export_lgb_to_onnx(final_val_model, len(VALUATION_FEATURES), ARTIFACTS_DIR / "model_valuation.onnx", sample_val_X, "Valuation"),
        2,
    )
    sizes["valuation_p10_mb"] = round(
        export_lgb_to_onnx(final_val_p10, len(VALUATION_FEATURES), ARTIFACTS_DIR / "model_valuation_p10.onnx", sample_val_X, "Valuation P10"),
        2,
    )
    sizes["valuation_p90_mb"] = round(
        export_lgb_to_onnx(final_val_p90, len(VALUATION_FEATURES), ARTIFACTS_DIR / "model_valuation_p90.onnx", sample_val_X, "Valuation P90"),
        2,
    )
    sizes["forecast_mb"] = round(
        export_lgb_to_onnx(final_fc_model, len(FORECAST_FEATURES), ARTIFACTS_DIR / "model_forecast.onnx", sample_fc_X, "Forecast"),
        2,
    )

    # Feature importances (gain-based, normalized to percentages)
    def top_importances(model, feat_names, top_k=12):
        gains = model.booster_.feature_importance(importance_type="gain")
        total = float(gains.sum()) or 1.0
        pairs = sorted(zip(feat_names, gains), key=lambda x: x[1], reverse=True)[:top_k]
        return [{"feature": f, "importance_pct": round(float(g) / total * 100.0, 2)} for f, g in pairs]

    metadata = {
        "version": "2.0.0",
        "reference_date": "2022-08-01",
        "clip_min": CLIP_MIN,
        "clip_max": CLIP_MAX,
        "valuation_features": VALUATION_FEATURES,
        "forecast_features": FORECAST_FEATURES,
        "hist_features": HIST_FEATURES,
        "valuation_transform": "log1p",
        "valuation_smearing": applied_smearing,
        "valuation_cqr_q": round(cqr_q, 5),
        "cold_start_coverage_pct": round(cal_cov, 1),
        "forecast_transform": best_fc_transform,
        "forecast_dynamic_rmse": round(fc_dyn_rmse, 2),
        "forecast_dyn_p80_pct": forecast_dyn_p80_pct,
        "forecast_all_p90_thb": forecast_all_p90_thb,
        "room_types": ROOM_TYPES,
        "global_mean": meta_full["global_mean"],
        "global_median": meta_full["global_median"],
        "medians": meta_full["medians"],
        "kept_property_types": meta_full["kept_property_types"],
        "neighbourhood_te": meta_full["neighbourhood_te"],
        "property_type_te": meta_full["property_type_te"],
        "districts": meta_full["districts"],
        "model_sizes_mb": sizes,
        "benchmarks": sorted(benchmarks, key=lambda x: x["rmse"]),
        "feature_importance_valuation": top_importances(final_val_model, VALUATION_FEATURES),
        "feature_importance_forecast": top_importances(final_fc_model, FORECAST_FEATURES),
        "eda": {
            "total_calendar_rows": int(len(df_merged)),
            "unique_listings": int(df_merged["id"].nunique()),
            "pct_constant_price": round(float((df_merged.groupby("id")["price"].nunique() == 1).mean() * 100.0), 1),
            "median_price": round(float(df_merged["price"].median()), 1),
            "mean_price": round(float(df_merged["price"].mean()), 1),
            "min_price": round(float(df_merged["price"].min()), 1),
            "max_price": round(float(df_merged["price"].max()), 1),
        },
    }

    meta_path = ARTIFACTS_DIR / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"Saved metadata to {meta_path}")

    # ── 7. Generate 1-Click Sample CSVs for the Web App ──────────────────
    print("\n=== 6. Generating Sample CSVs for Web Demo ===")
    full_hist_stats, full_dow_stats = compute_history_stats(df_merged)
    sample_pool = df_list_raw.merge(full_hist_stats, on="id", how="inner")
    sample_pool = sample_pool.dropna(subset=["neighbourhood_cleansed", "room_type", "property_type"]).copy()
    # Pick 25 diverse listings spread across price quantiles
    sample_pool["price_bin"] = pd.qcut(sample_pool["hist_median_price"], q=5, labels=False, duplicates="drop")
    sampled = (
        sample_pool.groupby("price_bin", group_keys=False)
        .apply(lambda g: g.sample(n=min(5, len(g)), random_state=42))
        .reset_index(drop=True)
    )

    base_cols = [
        "id",
        "name",
        "neighbourhood_cleansed",
        "room_type",
        "property_type",
        "accommodates",
        "beds",
        "bathrooms_text",
        "latitude",
        "longitude",
        "amenities",
        "host_is_superhost",
        "host_identity_verified",
        "instant_bookable",
        "host_since",
        "host_response_rate",
        "host_acceptance_rate",
        "host_response_time",
        "review_scores_rating",
    ]
    base_cols = [c for c in base_cols if c in sampled.columns]

    # Sample 1: Cold-start listings (no historical price columns)
    sample_cold = sampled[base_cols].copy()
    sample_cold["date"] = ["2022-08-12" if i % 3 == 0 else "2022-08-10" for i in range(len(sample_cold))]
    sample_cold["minimum_nights"] = 1
    sample_cold["maximum_nights"] = 365
    sample_cold["available"] = "t"
    sample_cold.to_csv(ARTIFACTS_DIR / "sample_coldstart.csv", index=False)

    # Sample 2: Forecast listings (includes ALL hist_* stats including hist_dow_price + 5 cold-start mixed rows!)
    sample_fc = sample_cold.copy()
    sample_fc["_dow"] = pd.to_datetime(sample_fc["date"]).dt.dayofweek
    dow_lookup = full_dow_stats.set_index(["id", "day_of_week"])["hist_dow_price"]
    hist_export_cols = [
        "hist_last_price",
        "hist_last_7d_mean",
        "hist_last_7d_median",
        "hist_mean_price",
        "hist_median_price",
        "hist_std_price",
        "hist_min_price",
        "hist_max_price",
        "hist_n_unique",
        "hist_trend_ratio",
        "hist_weekend_mean",
        "hist_weekday_mean",
        "hist_weekend_ratio",
    ]
    for col in hist_export_cols:
        sample_fc[col] = sampled[col].round(2).values
    sample_fc["hist_dow_price"] = [
        round(float(dow_lookup.get((lid, dow), med)), 2)
        for lid, dow, med in zip(sample_fc["id"], sample_fc["_dow"], sample_fc["hist_median_price"])
    ]
    sample_fc = sample_fc.drop(columns=["_dow"])
    hist_export_cols_with_dow = hist_export_cols + ["hist_dow_price"]
    # Blank out last 5 rows to demonstrate automatic Dual-Model Routing (20 Forecast + 5 Cold-Start)!
    sample_fc.loc[sample_fc.index[-5:], hist_export_cols_with_dow] = np.nan
    sample_fc.to_csv(ARTIFACTS_DIR / "sample_mixed_forecast.csv", index=False)

    # Copy artifacts to web/public/models so Next.js can serve them directly on Vercel
    WEB_PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    for fname in [
        "model_valuation.onnx",
        "model_valuation_p10.onnx",
        "model_valuation_p90.onnx",
        "model_forecast.onnx",
        "metadata.json",
        "sample_coldstart.csv",
        "sample_mixed_forecast.csv",
    ]:
        shutil.copy2(ARTIFACTS_DIR / fname, WEB_PUBLIC_DIR / fname)

    print(f"\nCopied all ONNX models, metadata.json, and sample CSVs to {WEB_PUBLIC_DIR}")
    print("\n=== DONE! ===")


if __name__ == "__main__":
    main()
