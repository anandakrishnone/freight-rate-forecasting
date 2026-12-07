"""Unit and integration tests verifying cleaning, zero leakage, spatial extrapolation, and outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.cleaning import FreightDataCleaner
from src.features import add_engineered_features
from src.model import StructuralFreightBackbone

ROOT = Path(__file__).resolve().parent.parent


def test_cleaner_drops_quote_signal_fixes_negative_weights_and_filters_outliers():
    train = pd.read_csv(ROOT / "data" / "train_test.csv")
    val = pd.read_csv(ROOT / "data" / "validation.csv")

    cleaner = FreightDataCleaner().fit(train, extra_feature_frames=[val])
    tr_t = cleaner.transform(train)
    va_t = cleaner.transform(val)

    assert "quote_signal" not in tr_t.columns
    assert "quote_signal" not in va_t.columns
    assert (tr_t["weight_clean"] > 0).all()
    assert (va_t["weight_clean"] > 0).all()
    assert tr_t["mi_clean"].notna().all()
    assert va_t["mi_clean"].notna().all()

    tr_clean, keep_mask = cleaner.filter_training_outliers(tr_t)
    removed = int((~keep_mask).sum())
    assert 650 <= removed <= 710
    assert len(tr_clean) == len(train) - removed


def test_spatial_rbf_generalizes_to_unseen_cities_including_southern_edge():
    train = pd.read_csv(ROOT / "data" / "train_test.csv")
    cleaner = FreightDataCleaner().fit(train)
    tr_clean, _ = cleaner.filter_training_outliers(cleaner.transform(train))
    tr_feat = add_engineered_features(tr_clean)

    # Hold out 4 southernmost cities to mimic Laredo (25.50°N)
    south4 = set(tr_feat.groupby("pickup")["pickup_lat"].first().sort_values().index[:4])
    fit_df = tr_feat[(~tr_feat["pickup"].isin(south4)) & (~tr_feat["delivery"].isin(south4))]
    eval_df = tr_feat[tr_feat["pickup"].isin(south4) | tr_feat["delivery"].isin(south4)]

    model = StructuralFreightBackbone().fit(fit_df)
    preds = model.predict(eval_df)
    y_true = eval_df["posted_rate"].to_numpy()
    mape = float(np.mean(np.abs(preds - y_true) / y_true) * 100.0)
    assert mape < 2.2


def test_december_quarter_end_ramp_is_captured_on_lexington_to_fort_wayne():
    train = pd.read_csv(ROOT / "data" / "train_test.csv")
    val = pd.read_csv(ROOT / "data" / "validation.csv")
    dec = pd.read_csv(ROOT / "data" / "december_chart_inputs.csv")

    cleaner = FreightDataCleaner().fit(train, extra_feature_frames=[val])
    tr_clean, _ = cleaner.filter_training_outliers(cleaner.transform(train))
    tr_feat = add_engineered_features(tr_clean)
    dec_feat = add_engineered_features(cleaner.transform(dec))

    model = StructuralFreightBackbone().fit(tr_feat)
    preds = model.predict(dec_feat)
    assert len(preds) == 31
    assert np.all(np.isfinite(preds)) and np.all(preds > 0)
    # Late December (Dec 25-31) must clearly exceed early December (Dec 1-7) due to Q4 surge + weekly cycle
    assert preds[-7:].mean() > preds[:7].mean() * 1.02
