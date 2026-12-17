"""
THE FILE THE RESEARCH AGENT EDITS.

Contract (enforced by run.py, a walk-forward backtest that refits every ~quarter):
    COLUMNS     columns to load (features + targets used in fit)
    ERA_STRIDE  keep every Nth training era (eras are weekdays; targets overlap ~22 eras)
    fit(train)  -> model      train: DataFrame with ID columns (date, ucid, symbol) + COLUMNS;
                              targets are NaN where not yet resolved at the refit date
    predict(model, X) -> 1-D array/Series, one value per row of X (ID cols + feature COLUMNS)

Anything goes inside: feature engineering (per era), multiple targets, ensembles,
neutralization, per-era ranking, etc. Must finish all fits+predicts within the
time budget in prepare.py. Never read the holdout eras.

Baseline: a LightGBM regressor on the 22 provided features, scored target.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

import prepare as P

FEATURES = P.feature_set()
TARGET = P.TARGET  # target_binned_return_20
COLUMNS = FEATURES + [TARGET]
ERA_STRIDE = 5

PARAMS = {
    "n_estimators": 1000,
    "learning_rate": 0.01,
    "max_depth": 5,
    "num_leaves": 2**5 - 1,
    "colsample_bytree": 0.5,
    "min_child_samples": 1000,
    "verbose": -1,
}


LINEAR_WEIGHT = 0.5  # blend with a ridge model on the same features


# trend features: 20d minus 60d bin of the same quantity (is volatility / volume / size rising?)
TRENDS = ["volatility", "volume_avg", "market_cap_avg", "close_avg", "sharpe_ratio", "momentum"]


def _lin_X(df: pd.DataFrame) -> np.ndarray:
    F = df[FEATURES].fillna(0.5)
    tr = [F[f"feature_{t}_20d"] - F[f"feature_{t}_60d"] for t in TRENDS]
    return np.c_[F.to_numpy(dtype=float) - 0.5, np.column_stack(tr), np.ones(len(df))]


HALF_LIFE_ERAS = 520  # ~2 years: exponential recency weighting of training eras


def fit(train: pd.DataFrame):
    train = train[train[TARGET].notna()]
    eras = pd.Series(sorted(train[P.ERA].unique()))
    age = pd.Series(np.arange(len(eras))[::-1], index=eras)  # in sampled eras
    sw = 0.5 ** (train[P.ERA].map(age).to_numpy() * ERA_STRIDE / HALF_LIFE_ERAS)
    gbm = lgb.LGBMRegressor(**PARAMS).fit(train[FEATURES], train[TARGET], sample_weight=sw)
    A, y = _lin_X(train), train[TARGET].to_numpy(dtype=float)
    Aw = A * sw[:, None]
    w = np.linalg.solve(Aw.T @ A + 1e3 * np.eye(A.shape[1]), Aw.T @ y)
    return gbm, w


def predict(model, X: pd.DataFrame) -> np.ndarray:
    gbm, w = model
    era = X[P.ERA].to_numpy()
    g = pd.Series(gbm.predict(X[FEATURES]), index=X.index).groupby(era).rank(pct=True)
    lin = pd.Series(_lin_X(X) @ w, index=X.index).groupby(era).rank(pct=True)
    return ((1 - LINEAR_WEIGHT) * g + LINEAR_WEIGHT * lin).to_numpy()
