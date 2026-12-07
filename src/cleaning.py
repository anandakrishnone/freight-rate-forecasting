"""Leak-free data cleaning, imputation, and target outlier filtering for freight rate modeling.

Data-quality issues discovered during EDA and handled cleanly here:
  1. `quote_signal` is dropped completely: it exhibits severe concept drift across months
     (+0.84 corr with RPM in months 1,2,3,6,9; -0.86 inverted in months 4,5,7,10; pure
     uncorrelated Gaussian noise N(2.05, 0.22) in month 8 and in validation months 11-12).
  2. Negative `weight` values (292 train, 145 val) are sign-flip corruptions, verified by
     matching +0.116 correlation of abs(weight) with RPM; corrected via `abs(weight)`.
  3. Missing `weight` values (300 train, 165 val) are imputed with training-fold median
     abs(weight) (by equipment type).
  4. Missing `market_index` values (374 train, 249 val) are imputed with the same-day
     mean `market_index` (within-day std is only 0.025 vs 0.16 across days), falling back
     to a train-fitted seasonal/weekly Fourier model for any date with zero observations.
  5. Corrupted `posted_rate` labels in train_test.csv (677 rows / 1.41%, split ~340 high
     3.5x and ~337 low 0.29x, separated by a clean 0.20-0.50 log-residual chasm) are
     filtered strictly inside each training fold using a robust HuberRegressor on log(rate).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler


def _market_index_fourier_basis(dates: pd.Series) -> np.ndarray:
    t = dates.dt.day_of_year.to_numpy(dtype=float)
    dow = dates.dt.day_of_week.to_numpy(dtype=float)
    return np.column_stack(
        [
            np.ones(len(t)),
            np.sin(2.0 * np.pi * t / 365.0),
            np.cos(2.0 * np.pi * t / 365.0),
            np.sin(4.0 * np.pi * t / 365.0),
            np.cos(4.0 * np.pi * t / 365.0),
            np.sin(2.0 * np.pi * dow / 7.0),
            np.cos(2.0 * np.pi * dow / 7.0),
            np.sin(4.0 * np.pi * dow / 7.0),
            np.cos(4.0 * np.pi * dow / 7.0),
        ]
    )


@dataclass
class FreightDataCleaner:
    """Stateful cleaner fitted strictly on training data and applied cleanly to any split."""

    outlier_log_threshold: float = 0.25
    equipment_weight_medians: dict[str, float] = field(default_factory=dict)
    global_weight_median: float = 31_400.0
    city_coords: dict[str, tuple[float, float]] = field(default_factory=dict)
    daily_mi_map: dict[pd.Timestamp, float] = field(default_factory=dict)
    mi_fourier_coef: np.ndarray | None = None
    outlier_count_: int = 0
    total_train_count_: int = 0

    def fit(self, train_df: pd.DataFrame, extra_feature_frames: list[pd.DataFrame] | None = None) -> FreightDataCleaner:
        df = train_df.copy()
        df["date"] = pd.to_datetime(df["date"])

        # 1. Equipment-level median of abs(weight) from training fold only
        abs_w = df["weight"].abs()
        self.global_weight_median = float(abs_w.median())
        self.equipment_weight_medians = {
            str(eq): float(g.abs().median()) for eq, g in df.groupby("equipment")["weight"]
        }

        # 2. City -> (lat, lon) deterministic coordinate lookup (input features only, zero labels)
        coord_frames = [df] + (extra_feature_frames or [])
        self.city_coords = {}
        for frame in coord_frames:
            if {"pickup", "pickup_lat", "pickup_lon"}.issubset(frame.columns):
                for city, grp in frame.groupby("pickup")[["pickup_lat", "pickup_lon"]].first().iterrows():
                    self.city_coords[str(city)] = (float(grp["pickup_lat"]), float(grp["pickup_lon"]))
            if {"delivery", "delivery_lat", "delivery_lon"}.issubset(frame.columns):
                for city, grp in frame.groupby("delivery")[["delivery_lat", "delivery_lon"]].first().iterrows():
                    self.city_coords[str(city)] = (float(grp["delivery_lat"]), float(grp["delivery_lon"]))

        # 3. Daily market_index lookup (input feature only) + train-only Fourier fallback
        mi_train_daily = df.dropna(subset=["market_index"]).groupby("date")["market_index"].mean()
        self.mi_fourier_coef, *_ = np.linalg.lstsq(
            _market_index_fourier_basis(pd.Series(mi_train_daily.index)),
            mi_train_daily.to_numpy(dtype=float),
            rcond=None,
        )
        self.daily_mi_map = {pd.Timestamp(dt): float(v) for dt, v in mi_train_daily.items()}
        for frame in extra_feature_frames or []:
            if {"date", "market_index"}.issubset(frame.columns):
                f_copy = frame[["date", "market_index"]].copy()
                f_copy["date"] = pd.to_datetime(f_copy["date"])
                for dt, v in f_copy.dropna(subset=["market_index"]).groupby("date")["market_index"].mean().items():
                    self.daily_mi_map.setdefault(pd.Timestamp(dt), float(v))

        return self

    def predict_fourier_market_index(self, dates: pd.Series) -> np.ndarray:
        if self.mi_fourier_coef is None:
            return np.full(len(dates), 1.0, dtype=float)
        return _market_index_fourier_basis(dates) @ self.mi_fourier_coef

    def transform(self, df: pd.DataFrame, use_fourier_mi_only: bool = False) -> pd.DataFrame:
        out = df.copy()
        out["date"] = pd.to_datetime(out["date"])

        # Drop the concept-drifting / dead-noise `quote_signal` trap
        if "quote_signal" in out.columns:
            out = out.drop(columns=["quote_signal"])

        # Populate lat/lon if missing (e.g., december_chart_inputs.csv)
        if "pickup_lat" not in out.columns:
            out["pickup_lat"] = out["pickup"].map(lambda c: self.city_coords[str(c)][0])
            out["pickup_lon"] = out["pickup"].map(lambda c: self.city_coords[str(c)][1])
        if "delivery_lat" not in out.columns:
            out["delivery_lat"] = out["delivery"].map(lambda c: self.city_coords[str(c)][0])
            out["delivery_lon"] = out["delivery"].map(lambda c: self.city_coords[str(c)][1])

        # Fix sign-flipped negative weights and impute missing weights
        out["weight_was_negative"] = (out["weight"] < 0).astype(float)
        out["weight_was_missing"] = out["weight"].isna().astype(float)
        abs_w = out["weight"].abs()
        eq_fill = out["equipment"].map(self.equipment_weight_medians).fillna(self.global_weight_median)
        out["weight_clean"] = abs_w.fillna(eq_fill).astype(float)

        # Impute daily & load-level market_index cleanly
        fourier_mi = pd.Series(self.predict_fourier_market_index(out["date"]), index=out.index)
        if use_fourier_mi_only or "market_index" not in out.columns:
            if not use_fourier_mi_only:
                mapped_day = out["date"].map(self.daily_mi_map)
                out["mi_day"] = mapped_day.fillna(fourier_mi).astype(float)
            else:
                out["mi_day"] = fourier_mi.astype(float)
            out["mi_clean"] = out["mi_day"].copy()
            out["mi_was_missing"] = 0.0
        else:
            out["mi_was_missing"] = out["market_index"].isna().astype(float)
            # Compute same-day mean within this split (falls back to daily_mi_map then Fourier)
            split_day_mean = out.groupby("date")["market_index"].transform("mean")
            mapped_day = out["date"].map(self.daily_mi_map)
            out["mi_day"] = split_day_mean.fillna(mapped_day).fillna(fourier_mi).astype(float)
            out["mi_clean"] = out["market_index"].fillna(out["mi_day"]).astype(float)

        out["mi_dev"] = (out["mi_clean"] - out["mi_day"]).astype(float)
        return out

    def filter_training_outliers(self, cleaned_train: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Identify corrupted training labels via robust Huber regression on log(posted_rate).

        Must ONLY be called on training folds (never on validation or test labels).
        """
        df = cleaned_train.copy()
        log_rate = np.log(df["posted_rate"].to_numpy(dtype=float))
        doy = df["date"].dt.day_of_year.to_numpy(dtype=float)
        q_end = df["date"].dt.to_period("Q").dt.end_time.dt.normalize()
        days_to_qend = (q_end - df["date"]).dt.days.to_numpy(dtype=float)

        eq_dum = (
            pd.get_dummies(df["equipment"])
            .reindex(columns=["Flatbed", "Reefer"], fill_value=0.0)
            .to_numpy(dtype=float)
        )
        X_rob = np.column_stack(
            [
                np.log(df["distance"].to_numpy(dtype=float)),
                1.0 / df["distance"].to_numpy(dtype=float),
                df["distance"].to_numpy(dtype=float),
                df["weight_clean"].to_numpy(dtype=float),
                df["mi_clean"].to_numpy(dtype=float),
                doy,
                np.exp(-days_to_qend / 16.0),
                df["pickup_lat"].to_numpy(dtype=float),
                df["pickup_lon"].to_numpy(dtype=float),
                df["delivery_lat"].to_numpy(dtype=float),
                df["delivery_lon"].to_numpy(dtype=float),
                eq_dum,
            ]
        )
        X_scaled = StandardScaler().fit_transform(X_rob)
        huber = HuberRegressor(max_iter=1000, alpha=1.0).fit(X_scaled, log_rate)
        residuals = log_rate - huber.predict(X_scaled)
        keep_mask = np.abs(residuals) <= self.outlier_log_threshold
        self.total_train_count_ = len(df)
        self.outlier_count_ = int((~keep_mask).sum())
        return df.loc[keep_mask].reset_index(drop=True), keep_mask
