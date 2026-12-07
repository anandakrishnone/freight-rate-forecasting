"""Domain-informed, extrapolation-safe feature engineering for US truckload freight rates."""

from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT_LEVELS = ("Dry Van", "Flatbed", "Reefer")
EARTH_RADIUS_MILES = 3958.7613


def haversine_miles(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar, quarter-phase, spatial geometry, and equipment-code features.

    Strictly avoids raw monotonic month/timestamp splits in tree features so models
    extrapolate cleanly across quarters (Q1/Q2/Q3 -> Q4 December 2025).
    """
    out = df.copy()
    dates = pd.to_datetime(out["date"])
    out["date"] = dates

    # Temporal features (continuous trend + periodic harmonics + quarter-end surge phase)
    doy = dates.dt.day_of_year.to_numpy(dtype=float)
    dow = dates.dt.day_of_week.to_numpy(dtype=float)
    q_end = dates.dt.to_period("Q").dt.end_time.dt.normalize()
    days_to_qend = (q_end - dates).dt.days.to_numpy(dtype=float)

    out["doy"] = doy
    out["doy_norm"] = doy / 365.0
    out["dow"] = dow
    out["days_to_qend"] = days_to_qend
    out["q_exp_16"] = np.exp(-days_to_qend / 16.0)
    out["q_exp_10"] = np.exp(-days_to_qend / 10.0)
    out["q_lin_30"] = np.clip(30.0 - days_to_qend, 0.0, 30.0) / 30.0
    out["sin_yr"] = np.sin(2.0 * np.pi * doy / 365.0)
    out["cos_yr"] = np.cos(2.0 * np.pi * doy / 365.0)
    out["sin_wk"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["cos_wk"] = np.cos(2.0 * np.pi * dow / 7.0)

    # Distance & route geometry
    dist = out["distance"].to_numpy(dtype=float)
    out["log_dist"] = np.log(dist)
    out["inv_dist"] = 1.0 / dist

    p_lat = out["pickup_lat"].to_numpy(dtype=float)
    p_lon = out["pickup_lon"].to_numpy(dtype=float)
    d_lat = out["delivery_lat"].to_numpy(dtype=float)
    d_lon = out["delivery_lon"].to_numpy(dtype=float)

    hav = np.maximum(haversine_miles(p_lat, p_lon, d_lat, d_lon), 1.0)
    out["haversine_mi"] = hav
    out["detour_ratio"] = dist / hav
    out["dlat"] = d_lat - p_lat
    out["dlon"] = d_lon - p_lon
    out["mid_lat"] = 0.5 * (p_lat + d_lat)
    out["mid_lon"] = 0.5 * (p_lon + d_lon)
    out["bearing_sin"] = np.sin(np.arctan2(out["dlon"].to_numpy(), out["dlat"].to_numpy()))
    out["bearing_cos"] = np.cos(np.arctan2(out["dlon"].to_numpy(), out["dlat"].to_numpy()))

    # Equipment encoding (fixed deterministic order)
    eq_map = {name: idx for idx, name in enumerate(EQUIPMENT_LEVELS)}
    out["eq_code"] = out["equipment"].map(eq_map).fillna(0).astype(int)
    return out


# Stationary residual features passed to Stage-2 tree models (deliberately excludes raw `doy` / `month`
# so trees cannot clamp temporal drift in Nov-Dec 2025).
STAGE2_TREE_FEATURES = [
    "distance",
    "log_dist",
    "weight_clean",
    "mi_clean",
    "mi_day",
    "mi_dev",
    "days_to_qend",
    "q_exp_16",
    "sin_wk",
    "cos_wk",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "mid_lat",
    "mid_lon",
    "dlat",
    "dlon",
    "detour_ratio",
    "bearing_sin",
    "bearing_cos",
    "eq_code",
]
