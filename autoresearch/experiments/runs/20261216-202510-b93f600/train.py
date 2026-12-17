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
AUX = "target_binned_return_60"
AUX_WEIGHT = 0.3
COLUMNS = FEATURES + [TARGET, AUX]
ERA_STRIDE = 1

PARAMS = {
    "n_estimators": 1000,
    "learning_rate": 0.01,
    "max_depth": 5,
    "num_leaves": 2**5 - 1,
    "colsample_bytree": 0.5,
    "min_child_samples": 1000,
    "verbose": -1,
}


def fit(train: pd.DataFrame):
    models = []
    for t in (TARGET, AUX):
        ok = train[t].notna()
        models.append(lgb.LGBMRegressor(**PARAMS).fit(train.loc[ok, FEATURES], train.loc[ok, t]))
    return models


def predict(models, X: pd.DataFrame) -> np.ndarray:
    era = X[P.ERA].to_numpy()
    main, aux = (pd.Series(m.predict(X[FEATURES]), index=X.index).groupby(era).rank(pct=True) for m in models)
    return ((1 - AUX_WEIGHT) * main + AUX_WEIGHT * aux).to_numpy()
