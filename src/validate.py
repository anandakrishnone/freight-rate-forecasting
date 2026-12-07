"""Leak-free temporal and spatio-temporal mirror validation harness for Spotter Freight Rate ML.

Two complementary evaluation protocols designed specifically to mirror `validation.csv`
(Nov-Dec 2025 future horizon + 8 unseen cities including southern-edge Laredo):

  Protocol A — 3-Fold Expanding-Window Temporal CV:
    - Fold 1: Train Jan-Apr -> Val May-Jun (evaluates Q2 end-of-quarter surge extrapolation)
    - Fold 2: Train Jan-Jun -> Val Jul-Aug (evaluates post-Q2 cliff & Month 8 dead-noise quote_signal)
    - Fold 3: Train Jan-Aug -> Val Sep-Oct (evaluates Q3 end-of-quarter surge & Oct 1 cliff)

  Protocol B — 5-Repeat Spatio-Temporal Unseen-City Mirror CV (Train Jan-Aug -> Val Sep-Oct):
    - In each repeat, 8 cities are held out completely from training (zero rows touching those cities).
    - Repeat 0 specifically holds out the 4 southernmost cities + 4 interior cities to directly
      stress-test spatial boundary extrapolation (mirroring Laredo at lat=25.50 in validation.csv).
    - Reports Overall, Seen-City, and Unseen-City RMSE / MAE / MAPE / Log-RMSE / R^2.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

from .cleaning import FreightDataCleaner
from .features import STAGE2_TREE_FEATURES, add_engineered_features
from .model import HybridFreightEnsemble, StructuralFreightBackbone, compute_metrics

TEMPORAL_FOLDS = [
    ("Fold 1 (May-Jun / Q2-end)", "2025-05-01", "2025-07-01"),
    ("Fold 2 (Jul-Aug / M8 noise)", "2025-07-01", "2025-09-01"),
    ("Fold 3 (Sep-Oct / Q3-end)", "2025-09-01", "2025-11-01"),
]


def _naive_catboost_predict(train_raw: pd.DataFrame, val_raw: pd.DataFrame) -> np.ndarray:
    """Deliberately naive baseline: raw features including quote_signal, raw weight, raw targets."""
    cat_cols = ["pickup", "delivery", "equipment"]
    num_cols = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance", "weight", "market_index", "quote_signal"]

    def prep(df: pd.DataFrame) -> pd.DataFrame:
        d = df[cat_cols + num_cols].copy()
        dt = pd.to_datetime(df["date"])
        d["month"] = dt.dt.month
        d["doy"] = dt.dt.day_of_year
        d["dow"] = dt.dt.day_of_week
        for c in cat_cols:
            d[c] = d[c].astype(str)
        return d

    X_tr, X_va = prep(train_raw), prep(val_raw)
    y_tr = train_raw["posted_rate"].to_numpy(dtype=float)
    model = CatBoostRegressor(
        iterations=600, learning_rate=0.05, depth=6, random_seed=42, verbose=0
    )
    model.fit(X_tr, y_tr, cat_features=cat_cols)
    return np.maximum(model.predict(X_va), 1.0)


def _cleaned_catboost_predict(train_clean: pd.DataFrame, val_clean: pd.DataFrame) -> np.ndarray:
    """Strong standalone GBDT baseline on cleaned features (log-rate target, no quote_signal)."""
    feats = STAGE2_TREE_FEATURES + ["doy_norm", "sin_yr", "cos_yr", "q_lin_30"]
    cat_cols = ["pickup", "delivery", "equipment"]
    X_tr = train_clean[feats + cat_cols].copy()
    X_va = val_clean[feats + cat_cols].copy()
    for c in cat_cols:
        X_tr[c] = X_tr[c].astype(str)
        X_va[c] = X_va[c].astype(str)
    y_tr = np.log(train_clean["posted_rate"].to_numpy(dtype=float))
    model = CatBoostRegressor(
        iterations=900, learning_rate=0.04, depth=6, l2_leaf_reg=5.0, random_seed=42, verbose=0
    )
    model.fit(X_tr, y_tr, cat_features=cat_cols)
    return np.exp(model.predict(X_va))


def _cleaned_histgbr_predict(train_clean: pd.DataFrame, val_clean: pd.DataFrame) -> np.ndarray:
    """Standalone HistGBR baseline on cleaned numeric/spatial/calendar features."""
    feats = STAGE2_TREE_FEATURES + ["doy_norm", "sin_yr", "cos_yr", "q_lin_30"]
    y_tr = np.log(train_clean["posted_rate"].to_numpy(dtype=float))
    model = HistGradientBoostingRegressor(
        max_iter=600, learning_rate=0.04, max_leaf_nodes=63, min_samples_leaf=40, l2_regularization=2.0, random_state=42
    )
    model.fit(train_clean[feats], y_tr)
    return np.exp(model.predict(val_clean[feats]))


def _clean_eval_mask(raw_df: pd.DataFrame) -> np.ndarray:
    """Identify the 1.41% corrupted labels for clean-ground-truth CV reporting.

    Note: training folds run their own independent cleaner inside each fold so zero validation
    information ever enters training. This mask is used strictly to report clean-target metrics
    alongside raw-target MAE.
    """
    cleaner = FreightDataCleaner().fit(raw_df)
    tr_clean = cleaner.transform(raw_df)
    _, keep_mask = cleaner.filter_training_outliers(tr_clean)
    return keep_mask


def run_random_kfold_illusion_check(raw_df: pd.DataFrame, clean_mask: np.ndarray) -> dict[str, float]:
    """Demonstrate why random K-fold with quote_signal produces a dangerously optimistic illusion."""
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    tr_i, va_i = next(kf.split(raw_df))
    preds = _naive_catboost_predict(raw_df.iloc[tr_i], raw_df.iloc[va_i])
    val_clean = clean_mask[va_i]
    return compute_metrics(raw_df.iloc[va_i].loc[val_clean, "posted_rate"].to_numpy(), preds[val_clean])


def run_temporal_cv(raw_df: pd.DataFrame, clean_mask: np.ndarray) -> dict[str, Any]:
    df = raw_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    model_names = [
        "naive_catboost",
        "cleaned_catboost",
        "cleaned_histgbr",
        "structural_backbone",
        "hybrid_ensemble",
    ]
    fold_results: list[dict[str, Any]] = []
    agg: dict[str, dict[str, list[float]]] = {m: {k: [] for k in ("rmse", "mae", "mape", "log_rmse", "r2")} for m in model_names}

    for fold_name, val_start, val_end in TEMPORAL_FOLDS:
        tr_idx = df["date"] < val_start
        va_idx = (df["date"] >= val_start) & (df["date"] < val_end)
        tr_raw = df.loc[tr_idx].reset_index(drop=True)
        va_raw = df.loc[va_idx].reset_index(drop=True)
        va_clean_mask = clean_mask[va_idx.to_numpy()]

        # Strict fold-local cleaning & outlier filtering
        cleaner = FreightDataCleaner().fit(tr_raw)
        tr_transformed = cleaner.transform(tr_raw)
        tr_clean, _ = cleaner.filter_training_outliers(tr_transformed)
        tr_feat = add_engineered_features(tr_clean)
        va_feat = add_engineered_features(cleaner.transform(va_raw))

        preds = {
            "naive_catboost": _naive_catboost_predict(tr_raw, va_raw),
            "cleaned_catboost": _cleaned_catboost_predict(tr_feat, va_feat),
            "cleaned_histgbr": _cleaned_histgbr_predict(tr_feat, va_feat),
            "structural_backbone": StructuralFreightBackbone().fit(tr_feat).predict(va_feat),
        }
        hybrid = HybridFreightEnsemble().fit(tr_feat)
        preds["hybrid_ensemble"] = hybrid.predict(va_feat)

        y_clean = va_raw.loc[va_clean_mask, "posted_rate"].to_numpy(dtype=float)
        y_all = va_raw["posted_rate"].to_numpy(dtype=float)

        entry: dict[str, Any] = {
            "fold": fold_name,
            "train_rows_clean": len(tr_clean),
            "val_rows_total": len(va_raw),
            "val_rows_clean": int(va_clean_mask.sum()),
            "hybrid_weights": {"w_cat": round(hybrid.w_cat_, 4), "w_hgbr": round(hybrid.w_hgbr_, 4)},
            "metrics": {},
        }
        for name, p in preds.items():
            m_clean = compute_metrics(y_clean, p[va_clean_mask])
            m_clean["raw_mae"] = float(np.mean(np.abs(y_all - p)))
            entry["metrics"][name] = m_clean
            for k in ("rmse", "mae", "mape", "log_rmse", "r2"):
                agg[name][k].append(m_clean[k])
        fold_results.append(entry)

    mean_metrics = {
        m: {k: float(np.mean(vals)) for k, vals in metrics_dict.items()} for m, metrics_dict in agg.items()
    }
    return {"folds": fold_results, "mean": mean_metrics}


def run_spatiotemporal_mirror_cv(raw_df: pd.DataFrame, clean_mask: np.ndarray, n_repeats: int = 5) -> dict[str, Any]:
    """Mirror validation.csv: hold out Sep-Oct + 8 completely unseen cities across 5 repeats."""
    df = raw_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    tr_time_mask = df["date"] < "2025-09-01"
    va_time_mask = df["date"] >= "2025-09-01"
    va_raw = df.loc[va_time_mask].reset_index(drop=True)
    va_clean_mask = clean_mask[va_time_mask.to_numpy()]

    city_coords = df.groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
    all_cities = sorted(city_coords.index.tolist())
    southernmost_4 = city_coords.sort_values("pickup_lat").index.tolist()[:4]

    rng = np.random.default_rng(42)
    heldout_sets: list[list[str]] = []
    # Repeat 0: 4 southernmost cities + 4 interior cities (mirrors Laredo southern boundary + 7 interior cities)
    remaining = [c for c in all_cities if c not in southernmost_4]
    heldout_sets.append(southernmost_4 + rng.choice(remaining, size=4, replace=False).tolist())
    for _ in range(1, n_repeats):
        heldout_sets.append(rng.choice(all_cities, size=8, replace=False).tolist())

    model_names = [
        "naive_catboost",
        "cleaned_catboost",
        "cleaned_histgbr",
        "structural_backbone",
        "hybrid_ensemble",
    ]
    buckets = ("overall", "seen_cities", "unseen_cities")
    agg: dict[str, dict[str, dict[str, list[float]]]] = {
        m: {b: {k: [] for k in ("rmse", "mae", "mape", "log_rmse", "r2")} for b in buckets} for m in model_names
    }
    repeat_details: list[dict[str, Any]] = []

    for rep_idx, heldout_cities in enumerate(heldout_sets):
        held_set = set(heldout_cities)
        tr_keep = tr_time_mask & (~df["pickup"].isin(held_set)) & (~df["delivery"].isin(held_set))
        tr_raw = df.loc[tr_keep].reset_index(drop=True)

        cleaner = FreightDataCleaner().fit(tr_raw)
        tr_transformed = cleaner.transform(tr_raw)
        tr_clean, _ = cleaner.filter_training_outliers(tr_transformed)
        tr_feat = add_engineered_features(tr_clean)
        va_feat = add_engineered_features(cleaner.transform(va_raw))

        preds = {
            "naive_catboost": _naive_catboost_predict(tr_raw, va_raw),
            "cleaned_catboost": _cleaned_catboost_predict(tr_feat, va_feat),
            "cleaned_histgbr": _cleaned_histgbr_predict(tr_feat, va_feat),
            "structural_backbone": StructuralFreightBackbone().fit(tr_feat).predict(va_feat),
            "hybrid_ensemble": HybridFreightEnsemble().fit(tr_feat).predict(va_feat),
        }

        unseen_row = (va_raw["pickup"].isin(held_set) | va_raw["delivery"].isin(held_set)).to_numpy()
        masks = {
            "overall": va_clean_mask,
            "seen_cities": va_clean_mask & (~unseen_row),
            "unseen_cities": va_clean_mask & unseen_row,
        }
        y_all = va_raw["posted_rate"].to_numpy(dtype=float)

        rep_entry: dict[str, Any] = {
            "repeat": rep_idx,
            "heldout_cities": heldout_cities,
            "unseen_val_rows": int(masks["unseen_cities"].sum()),
            "metrics": {},
        }
        for name, p in preds.items():
            rep_entry["metrics"][name] = {}
            for b, msk in masks.items():
                m = compute_metrics(y_all[msk], p[msk])
                rep_entry["metrics"][name][b] = m
                for k in ("rmse", "mae", "mape", "log_rmse", "r2"):
                    agg[name][b][k].append(m[k])
        repeat_details.append(rep_entry)

    mean_summary = {
        m: {b: {k: float(np.mean(vals)) for k, vals in kdict.items()} for b, kdict in bdict.items()}
        for m, bdict in agg.items()
    }
    return {"repeats": repeat_details, "mean": mean_summary}


def run_all_validations(train_csv: Path, output_json: Path | None = None) -> dict[str, Any]:
    raw_df = pd.read_csv(train_csv)
    clean_mask = _clean_eval_mask(raw_df)
    results = {
        "random_kfold_illusion_naive": run_random_kfold_illusion_check(raw_df, clean_mask),
        "temporal_cv": run_temporal_cv(raw_df, clean_mask),
        "spatiotemporal_mirror_cv": run_spatiotemporal_mirror_cv(raw_df, clean_mask, n_repeats=5),
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    res = run_all_validations(root / "data" / "train_test.csv", root / "artifacts" / "cv_results.json")
    print("=== RANDOM K-FOLD ILLUSION (NAIVE CATBOOST) ===")
    print(json.dumps(res["random_kfold_illusion_naive"], indent=2))
    print("\n=== PROTOCOL A: 3-FOLD EXPANDING TEMPORAL CV (MEAN) ===")
    print(json.dumps(res["temporal_cv"]["mean"], indent=2))
    print("\n=== PROTOCOL B: 5-REPEAT SPATIO-TEMPORAL UNSEEN-CITY MIRROR CV (MEAN) ===")
    print(json.dumps(res["spatiotemporal_mirror_cv"]["mean"], indent=2))
