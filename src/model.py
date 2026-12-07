"""Two-stage extrapolation-safe freight rate models & ensembles.

Architecture rationale:
  - Pure GBDTs fail along two critical axes of `validation.csv`:
      1. Temporal extrapolation: linear drift (+7.2%/yr) and the Q4 December end-of-quarter
         surge lie beyond Oct 31 (`doy > 304`), where tree splits clamp flat.
      2. Spatial boundary extrapolation: 8 validation cities (12.1% of loads) never appear
         in training, including Laredo (`lat=25.50`), south of all 64 training cities (`>=28.36`).
  - Stage 1 (`StructuralFreightBackbone`) models log(posted_rate) with:
      * Cubic B-splines on `log(distance)` and `weight_clean` (linear boundary extrapolation)
      * Linear time drift + annual/weekly Fourier harmonics + equipment-specific Q-end surge
      * Causal `market_index` decomposition (`mi_day` + `mi_dev`)
      * Centered city fixed effects projected onto a 2D Multiquadric RBF spatial surface
        (`R^2 = 0.980` on 8-fold unseen-city CV, `RMSE = 0.0018` on southern extrapolation)
        plus Empirical Bayes shrunken per-city residuals (`0.0` for unseen cities)
      * Empirical Bayes shrunken directed-lane residuals (`corr(H1, H2) = +0.804`, `0.0` for unseen lanes)
  - Stage 2 (`HybridFreightEnsemble`) fits CatBoost and HistGradientBoostingRegressor on
    strictly out-of-fold Stage-1 residuals using stationary features only, blending Stage 1
    and Stage-2 models via convex weights tuned on out-of-fold validation loss.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.interpolate import RBFInterpolator
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import SplineTransformer

from .features import EQUIPMENT_LEVELS, STAGE2_TREE_FEATURES


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    mape = float(np.mean(np.abs(err) / np.maximum(y_true, 1e-6)) * 100.0)
    log_rmse = float(np.sqrt(np.mean((np.log(np.maximum(y_pred, 1e-6)) - np.log(np.maximum(y_true, 1e-6))) ** 2)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    return {"rmse": rmse, "mae": mae, "mape": mape, "log_rmse": log_rmse, "r2": r2}


@dataclass
class StructuralFreightBackbone:
    """Stage-1 structural GAM + 2D Multiquadric spatial RBF + EB city & directed-lane effects."""

    dist_knots: int = 10
    weight_knots: int = 10
    ridge_alpha: float = 0.25
    rbf_epsilon: float = 0.15
    rbf_smoothing: float = 1e-3
    city_shrink_k: float = 10.0
    lane_shrink_k: float = 2.0
    use_lane_effects: bool = True

    sp_dist_: SplineTransformer | None = None
    sp_weight_: SplineTransformer | None = None
    seen_cities_: list[str] = field(default_factory=list)
    non_city_coef_: np.ndarray | None = None
    intercept_: float = 0.0
    spatial_rbf_: RBFInterpolator | None = None
    pickup_city_res_: dict[str, float] = field(default_factory=dict)
    delivery_city_res_: dict[str, float] = field(default_factory=dict)
    lane_res_: dict[tuple[str, str], float] = field(default_factory=dict)
    resid_var_: float = 0.0

    def _build_non_city_matrix(self, df: pd.DataFrame, fit_splines: bool = False) -> np.ndarray:
        if fit_splines:
            self.sp_dist_ = SplineTransformer(
                n_knots=self.dist_knots, degree=3, include_bias=False, extrapolation="linear"
            ).fit(df[["log_dist"]])
            self.sp_weight_ = SplineTransformer(
                n_knots=self.weight_knots, degree=3, include_bias=False, extrapolation="linear"
            ).fit(df[["weight_clean"]])

        Xd = self.sp_dist_.transform(df[["log_dist"]])
        Xw = self.sp_weight_.transform(df[["weight_clean"]])

        eq_all = (
            pd.get_dummies(df["equipment"])
            .reindex(columns=list(EQUIPMENT_LEVELS), fill_value=0.0)
            .to_numpy(dtype=float)
        )
        q_exp16 = df["q_exp_16"].to_numpy(dtype=float)
        q_exp10 = df["q_exp_10"].to_numpy(dtype=float)
        q_lin30 = df["q_lin_30"].to_numpy(dtype=float)

        # Equipment-specific quarter-end surge basis (Dry Van ~3%, Reefer ~4.8%, Flatbed ~6.8%)
        q_eq = np.column_stack(
            [eq_all[:, i] * q_exp16 for i in range(3)]
            + [eq_all[:, i] * q_exp10 for i in range(3)]
            + [eq_all[:, i] * q_lin30 for i in range(3)]
        )

        mi_day = df["mi_day"].to_numpy(dtype=float)
        mi_dev = df["mi_dev"].to_numpy(dtype=float)
        return np.column_stack(
            [
                Xd,
                Xw,
                mi_day,
                mi_day**2,
                mi_dev,
                df["doy_norm"].to_numpy(dtype=float),
                df["sin_yr"].to_numpy(dtype=float),
                df["cos_yr"].to_numpy(dtype=float),
                df["sin_wk"].to_numpy(dtype=float),
                df["cos_wk"].to_numpy(dtype=float),
                eq_all[:, 1:],
                q_eq,
            ]
        )

    def fit(self, df: pd.DataFrame) -> StructuralFreightBackbone:
        y = np.log(df["posted_rate"].to_numpy(dtype=float))
        X_nc = self._build_non_city_matrix(df, fit_splines=True)
        n_nc = X_nc.shape[1]

        # Symmetric Ridge estimation of all seen pickup & delivery city fixed effects (sum-to-zero centered)
        cities = sorted(set(df["pickup"].astype(str)).union(set(df["delivery"].astype(str))))
        self.seen_cities_ = cities
        city_idx = {c: i for i, c in enumerate(cities)}
        n_c = len(cities)

        X_p = np.zeros((len(df), n_c), dtype=float)
        X_d = np.zeros((len(df), n_c), dtype=float)
        p_ids = df["pickup"].astype(str).map(city_idx).to_numpy()
        d_ids = df["delivery"].astype(str).map(city_idx).to_numpy()
        row_arange = np.arange(len(df))
        X_p[row_arange, p_ids] = 1.0
        X_d[row_arange, d_ids] = 1.0

        X_full = np.hstack([X_nc, X_p, X_d])
        ridge = Ridge(alpha=self.ridge_alpha, fit_intercept=True, solver="lsqr", tol=1e-7)
        ridge.fit(X_full, y)

        coef = ridge.coef_
        self.non_city_coef_ = coef[:n_nc].copy()
        p_eff = coef[n_nc : n_nc + n_c].copy()
        d_eff = coef[n_nc + n_c :].copy()

        # Re-center pickup & delivery city fixed effects to mean zero and absorb shifts into intercept
        p_shift = float(p_eff.mean())
        d_shift = float(d_eff.mean())
        p_eff -= p_shift
        d_eff -= d_shift
        self.intercept_ = float(ridge.intercept_) + p_shift + d_shift

        # Fit 2D Multiquadric spatial RBF on seen city coordinates for seamless unseen-city generalization
        coord_lookup: dict[str, tuple[float, float]] = {}
        for c, grp in df.groupby("pickup")[["pickup_lat", "pickup_lon"]].first().iterrows():
            coord_lookup[str(c)] = (float(grp["pickup_lat"]), float(grp["pickup_lon"]))
        for c, grp in df.groupby("delivery")[["delivery_lat", "delivery_lon"]].first().iterrows():
            coord_lookup.setdefault(str(c), (float(grp["delivery_lat"]), float(grp["delivery_lon"])))

        coords = np.array([coord_lookup[c] for c in cities], dtype=float)
        avg_eff = 0.5 * (p_eff + d_eff)
        self.spatial_rbf_ = RBFInterpolator(
            coords,
            avg_eff,
            kernel="multiquadric",
            epsilon=self.rbf_epsilon,
            smoothing=self.rbf_smoothing,
        )
        rbf_on_seen = self.spatial_rbf_(coords)

        # Empirical Bayes shrunk per-city residuals beyond smooth 2D spatial surface
        p_counts = df["pickup"].astype(str).value_counts().to_dict()
        d_counts = df["delivery"].astype(str).value_counts().to_dict()
        self.pickup_city_res_ = {}
        self.delivery_city_res_ = {}
        for idx, c in enumerate(cities):
            np_c = p_counts.get(c, 0)
            nd_c = d_counts.get(c, 0)
            self.pickup_city_res_[c] = float((np_c / (np_c + self.city_shrink_k)) * (p_eff[idx] - rbf_on_seen[idx]))
            self.delivery_city_res_[c] = float((nd_c / (nd_c + self.city_shrink_k)) * (d_eff[idx] - rbf_on_seen[idx]))

        # Compute base predictions and estimate Empirical Bayes shrunk directed-lane effects
        base_log_pred = self._predict_log_no_lane(df)
        base_res = y - base_log_pred

        self.lane_res_ = {}
        if self.use_lane_effects:
            tmp = pd.DataFrame(
                {"pickup": df["pickup"].astype(str), "delivery": df["delivery"].astype(str), "res": base_res}
            )
            stats = tmp.groupby(["pickup", "delivery"])["res"].agg(["count", "mean"])
            for (p_city, d_city), row in stats.iterrows():
                cnt = float(row["count"])
                shrunk = (cnt / (cnt + self.lane_shrink_k)) * float(row["mean"])
                self.lane_res_[(str(p_city), str(d_city))] = shrunk

        final_log_pred = self.predict_log(df)
        self.resid_var_ = float(np.var(y - final_log_pred))
        return self

    def _predict_log_no_lane(self, df: pd.DataFrame) -> np.ndarray:
        X_nc = self._build_non_city_matrix(df, fit_splines=False)
        p_coords = df[["pickup_lat", "pickup_lon"]].to_numpy(dtype=float)
        d_coords = df[["delivery_lat", "delivery_lon"]].to_numpy(dtype=float)
        p_spatial = self.spatial_rbf_(p_coords)
        d_spatial = self.spatial_rbf_(d_coords)
        p_res = np.array([self.pickup_city_res_.get(str(c), 0.0) for c in df["pickup"]], dtype=float)
        d_res = np.array([self.delivery_city_res_.get(str(c), 0.0) for c in df["delivery"]], dtype=float)
        return self.intercept_ + X_nc @ self.non_city_coef_ + p_spatial + p_res + d_spatial + d_res

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        pred = self._predict_log_no_lane(df)
        if self.use_lane_effects and self.lane_res_:
            lane_adj = np.array(
                [self.lane_res_.get((str(p), str(d)), 0.0) for p, d in zip(df["pickup"], df["delivery"])],
                dtype=float,
            )
            pred = pred + lane_adj
        return pred

    def predict(self, df: pd.DataFrame, jensen_correction: bool = True) -> np.ndarray:
        log_pred = self.predict_log(df)
        shift = 0.5 * self.resid_var_ if jensen_correction else 0.0
        return np.exp(log_pred + shift)


@dataclass
class HybridFreightEnsemble:
    """Stage-1 Structural Backbone + OOF-trained Stage-2 Residual GBDTs (CatBoost + HistGBR).

    Weights `(w_cat, w_hgbr)` on Stage-2 residual corrections are learned strictly out-of-fold
    to prevent any overfitting onto stationary noise.
    """

    backbone_kwargs: dict = field(default_factory=dict)
    oof_folds: int = 5
    random_state: int = 42

    backbone_: StructuralFreightBackbone | None = None
    catboost_: CatBoostRegressor | None = None
    histgbr_: HistGradientBoostingRegressor | None = None
    w_cat_: float = 0.0
    w_hgbr_: float = 0.0
    resid_var_: float = 0.0

    def _make_catboost(self) -> CatBoostRegressor:
        return CatBoostRegressor(
            iterations=650,
            learning_rate=0.03,
            depth=6,
            l2_leaf_reg=12.0,
            random_strength=1.5,
            subsample=0.8,
            random_seed=self.random_state,
            verbose=0,
        )

    def _make_histgbr(self) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            max_iter=400,
            learning_rate=0.03,
            max_leaf_nodes=31,
            min_samples_leaf=80,
            l2_regularization=5.0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=25,
            random_state=self.random_state,
        )

    def fit(self, df: pd.DataFrame) -> HybridFreightEnsemble:
        df = df.reset_index(drop=True)
        y_log = np.log(df["posted_rate"].to_numpy(dtype=float))
        X_tree = df[STAGE2_TREE_FEATURES].to_numpy(dtype=float)

        # 1. Generate unbiased out-of-fold Stage-1 residuals so Stage 2 never sees overfit lane residuals
        kf = KFold(n_splits=self.oof_folds, shuffle=True, random_state=self.random_state)
        s1_oof = np.zeros(len(df), dtype=float)
        for tr_i, va_i in kf.split(df):
            fold_s1 = StructuralFreightBackbone(**self.backbone_kwargs).fit(df.iloc[tr_i])
            s1_oof[va_i] = fold_s1.predict_log(df.iloc[va_i])
        oof_target_res = y_log - s1_oof

        # 2. Generate OOF Stage-2 predictions on `oof_target_res` to optimize residual blend weights cleanly
        cat_oof = np.zeros(len(df), dtype=float)
        hgbr_oof = np.zeros(len(df), dtype=float)
        for tr_i, va_i in kf.split(df):
            m_cat = self._make_catboost()
            m_cat.fit(X_tree[tr_i], oof_target_res[tr_i], eval_set=(X_tree[va_i], oof_target_res[va_i]), early_stopping_rounds=50, verbose=False)
            cat_oof[va_i] = m_cat.predict(X_tree[va_i])

            m_hgbr = self._make_histgbr()
            m_hgbr.fit(X_tree[tr_i], oof_target_res[tr_i])
            hgbr_oof[va_i] = m_hgbr.predict(X_tree[va_i])

        # Optimize non-negative residual scaling weights w_cat, w_hgbr (bounded in [0, 1], sum <= 1)
        # Scale objective by 1e6 so SLSQP converges tightly even when log-MSE is ~2e-4.
        def loss(w: np.ndarray) -> float:
            pred = s1_oof + w[0] * cat_oof + w[1] * hgbr_oof
            return float(np.mean((y_log - pred) ** 2) * 1e6)

        opt = minimize(
            loss,
            x0=np.array([0.25, 0.25]),
            bounds=[(0.0, 1.0), (0.0, 1.0)],
            constraints={"type": "ineq", "fun": lambda w: 1.0 - w[0] - w[1]},
            options={"ftol": 1e-10},
        )
        self.w_cat_, self.w_hgbr_ = float(opt.x[0]), float(opt.x[1])

        # 3. Refit full Stage 1 on 100% of clean training rows, and full Stage-2 models on unbiased OOF residuals
        self.backbone_ = StructuralFreightBackbone(**self.backbone_kwargs).fit(df)
        self.catboost_ = self._make_catboost().fit(X_tree, oof_target_res, verbose=False)
        self.histgbr_ = self._make_histgbr().fit(X_tree, oof_target_res)

        final_oof_log = s1_oof + self.w_cat_ * cat_oof + self.w_hgbr_ * hgbr_oof
        self.resid_var_ = float(np.var(y_log - final_oof_log))
        return self

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        s1_log = self.backbone_.predict_log(df)
        X_tree = df[STAGE2_TREE_FEATURES].to_numpy(dtype=float)
        adj = 0.0
        if self.w_cat_ > 1e-4:
            adj = adj + self.w_cat_ * self.catboost_.predict(X_tree)
        if self.w_hgbr_ > 1e-4:
            adj = adj + self.w_hgbr_ * self.histgbr_.predict(X_tree)
        return s1_log + adj

    def predict(self, df: pd.DataFrame, jensen_correction: bool = True) -> np.ndarray:
        log_pred = self.predict_log(df)
        shift = 0.5 * self.resid_var_ if jensen_correction else 0.0
        return np.exp(log_pred + shift)
