"""End-to-end training, prediction, and validation-artifact generation for Spotter Freight Rate ML.

Usage:
    python -m src.train_predict
    python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cleaning import FreightDataCleaner
from .features import add_engineered_features
from .model import HybridFreightEnsemble, StructuralFreightBackbone
from .validate import run_all_validations


def train_and_predict(
    root: Path,
    run_cv: bool = False,
    model_choice: str = "hybrid",
) -> dict:
    data_dir = root / "data"
    artifacts_dir = root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_raw = pd.read_csv(data_dir / "train_test.csv")
    val_raw = pd.read_csv(data_dir / "validation.csv")
    tmpl = pd.read_csv(data_dir / "validation_predictions_template.csv")
    dec_in = pd.read_csv(data_dir / "december_chart_inputs.csv")

    if run_cv:
        run_all_validations(data_dir / "train_test.csv", artifacts_dir / "cv_results.json")

    # 1. Fit cleaner on train_test.csv (validation.csv supplies only deterministic city coords & daily input market_index)
    cleaner = FreightDataCleaner().fit(train_raw, extra_feature_frames=[val_raw])
    train_transformed = cleaner.transform(train_raw)
    train_clean, keep_mask = cleaner.filter_training_outliers(train_transformed)

    train_feat = add_engineered_features(train_clean)
    val_feat = add_engineered_features(cleaner.transform(val_raw))
    dec_feat_obs_mi = add_engineered_features(cleaner.transform(dec_in, use_fourier_mi_only=False))
    dec_feat_fourier_mi = add_engineered_features(cleaner.transform(dec_in, use_fourier_mi_only=True))

    # 2. Train final production model on all clean Jan-Oct 2025 rows
    if model_choice == "structural":
        model = StructuralFreightBackbone().fit(train_feat)
        w_cat, w_hgbr = 0.0, 0.0
    else:
        model = HybridFreightEnsemble().fit(train_feat)
        w_cat, w_hgbr = model.w_cat_, model.w_hgbr_

    val_preds = model.predict(val_feat, jensen_correction=True)
    dec_preds_obs = model.predict(dec_feat_obs_mi, jensen_correction=True)
    dec_preds_fourier = model.predict(dec_feat_fourier_mi, jensen_correction=True)

    # 3. Align predictions strictly to template load_id order and write validation_predictions.csv
    pred_map = dict(zip(val_raw["load_id"].astype(str), np.round(val_preds, 2)))
    out_val = tmpl[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].astype(str).map(pred_map)
    if out_val["predicted_rate"].isna().any() or (out_val["predicted_rate"] <= 0).any():
        raise RuntimeError("Invalid validation predictions produced.")
    out_val.to_csv(root / "validation_predictions.csv", index=False)

    # 4. Populate december_chart_inputs.csv preserving exact 7 columns & order
    out_dec = dec_in[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
    out_dec["predicted_rate"] = np.round(dec_preds_obs, 2)
    out_dec.to_csv(data_dir / "december_chart_inputs.csv", index=False)

    # 5. Save rich summary & December comparison diagnostics for report generation
    seen_cities = set(train_raw["pickup"].astype(str)).union(set(train_raw["delivery"].astype(str)))
    unseen_mask = (~val_raw["pickup"].astype(str).isin(seen_cities)) | (
        ~val_raw["delivery"].astype(str).isin(seen_cities)
    )
    summary = {
        "model_choice": model_choice,
        "train_rows_raw": len(train_raw),
        "train_rows_clean": len(train_clean),
        "train_outliers_removed": int((~keep_mask).sum()),
        "hybrid_weights": {"w_cat": round(w_cat, 4), "w_hgbr": round(w_hgbr, 4)},
        "resid_std_log": round(float(np.sqrt(model.resid_var_)), 5),
        "val_predictions": {
            "count": len(out_val),
            "min": float(out_val["predicted_rate"].min()),
            "p25": float(out_val["predicted_rate"].quantile(0.25)),
            "median": float(out_val["predicted_rate"].median()),
            "mean": float(out_val["predicted_rate"].mean()),
            "p75": float(out_val["predicted_rate"].quantile(0.75)),
            "max": float(out_val["predicted_rate"].max()),
            "unseen_city_rows": int(unseen_mask.sum()),
            "seen_city_mean_rpm": float((val_preds[~unseen_mask] / val_raw.loc[~unseen_mask, "distance"]).mean()),
            "unseen_city_mean_rpm": float((val_preds[unseen_mask] / val_raw.loc[unseen_mask, "distance"]).mean()),
        },
        "december_chart": {
            "min_rate": float(out_dec["predicted_rate"].min()),
            "max_rate": float(out_dec["predicted_rate"].max()),
            "dec01_rate": float(out_dec["predicted_rate"].iloc[0]),
            "dec31_rate": float(out_dec["predicted_rate"].iloc[-1]),
            "pct_change_dec01_to_dec31": round(
                float((out_dec["predicted_rate"].iloc[-1] / out_dec["predicted_rate"].iloc[0] - 1.0) * 100.0), 2
            ),
            "obs_vs_fourier_mi_max_abs_diff_usd": round(
                float(np.max(np.abs(dec_preds_obs - dec_preds_fourier))), 2
            ),
            "obs_vs_fourier_mi_corr": round(float(np.corrcoef(dec_preds_obs, dec_preds_fourier)[0, 1]), 5),
            "daily_obs_mi": [
                {"date": str(d), "obs_mi_pred": round(float(a), 2), "fourier_mi_pred": round(float(b), 2)}
                for d, a, b in zip(out_dec["date"], dec_preds_obs, dec_preds_fourier)
            ],
        },
    }
    (artifacts_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Spotter freight rate model and generate submission files.")
    parser.add_argument("--run-cv", action="store_true", help="Also execute full temporal & mirror CV benchmarks.")
    parser.add_argument("--model", choices=["hybrid", "structural"], default="hybrid")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    summary = train_and_predict(root, run_cv=args.run_cv, model_choice=args.model)
    print(json.dumps({k: v for k, v in summary.items() if k != "december_chart"}, indent=2))
    dec_brief = {k: v for k, v in summary["december_chart"].items() if k != "daily_obs_mi"}
    print("\nDecember Chart Summary:")
    print(json.dumps(dec_brief, indent=2))


if __name__ == "__main__":
    main()
