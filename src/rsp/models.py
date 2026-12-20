"""The three competing models: physics, pure ML, hybrid (physics + ML).

ML model: scikit-learn's HistGradientBoostingRegressor (gradient-boosted
decision trees; Friedman 2001, histogram binning as in LightGBM, Ke et al.
2017). Chosen because it is strong on small tabular data, needs no feature
scaling and trains in seconds on a laptop.

Hybrid ("residual learning"): first predict with physics, then train the
*same* gradient-boosting model on the residual  r = RSRP - RSRP_physics.
Final prediction = physics + ML(residual). The ML part then only has to
learn what physics misses (antenna pattern, buildings, local clutter),
and far from the data the prediction falls back to the physics curve
instead of to an arbitrary tree leaf.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .physics import PhysicsModel

# Features the ML parts may use. Everything here is known *before*
# measuring, so it would be available when predicting a new location.
ML_FEATURES = ["log10_dist", "freq_mhz", "cell_id", "dx_m", "dy_m",
               "bearing_sin", "bearing_cos", "x_m", "y_m"]


def ml_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Build the ML feature matrix from the SQL feature table."""
    X = df.copy()
    # Bearing is an angle: 359 deg and 1 deg are neighbours, so encode it as
    # (sin, cos) instead of a raw number with a jump at 360.
    rad = np.radians(X["bearing_deg"].astype(float))
    X["bearing_sin"], X["bearing_cos"] = np.sin(rad), np.cos(rad)
    return X[ML_FEATURES].astype(float)


def _gbm(seed: int) -> HistGradientBoostingRegressor:
    # Fixed, modest hyper-parameters (not tuned on the test folds).
    # early_stopping=False keeps training deterministic and avoids an
    # internal *random* validation split that would leak spatially.
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=20, l2_regularization=1.0,
        categorical_features=[ML_FEATURES.index("cell_id")],
        early_stopping=False, random_state=seed)


class MLModel:
    """Pure data-driven model: features -> RSRP."""

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, df):
        self.gbm_ = _gbm(self.seed).fit(ml_matrix(df), df["rsrp_dbm"])
        return self

    def predict(self, df):
        return self.gbm_.predict(ml_matrix(df))


class HybridModel:
    """Physics baseline + gradient boosting on the physics residual."""

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, df):
        self.phys_ = PhysicsModel().fit(df)
        residual = df["rsrp_dbm"] - self.phys_.predict(df)
        self.gbm_ = _gbm(self.seed).fit(ml_matrix(df), residual)
        return self

    def predict(self, df):
        return self.phys_.predict(df) + self.gbm_.predict(ml_matrix(df))


def make_models(seed: int = 0) -> dict:
    return {"physics": PhysicsModel(), "ml": MLModel(seed),
            "hybrid": HybridModel(seed)}
