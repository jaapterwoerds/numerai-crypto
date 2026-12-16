"""
FIXED HARNESS — the research agent must NOT edit this file.

Runs one experiment as a walk-forward backtest over the dev eras: every REFIT_ERAS eras,
train.py's fit() gets everything known at that point (earlier eras, targets only where
already resolved — exactly what the live download contains) and predict() scores the
next block. Prints a metrics block and saves a run record to experiments/runs/<run_id>/
(metrics.json, train.py, diff.patch, per_era.csv) — also on crash. Log the decision
afterwards with record.py.

    ./uvr run.py > run.log 2>&1

train.py must define:
    COLUMNS: list[str]   columns to load (features + any targets used in fit)
    ERA_STRIDE: int      keep every Nth training era (1 = all; targets overlap ~22 eras)
    fit(train: pd.DataFrame) -> model
    predict(model, X: pd.DataFrame) -> pd.Series | np.ndarray   (one value per row of X)
train passed to fit() has ID columns + COLUMNS; targets are NaN where not yet resolved.
X passed to predict() has ID columns + feature COLUMNS of the predicted eras only (no targets).
"""

from __future__ import annotations

import importlib
import json
import shutil
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import prepare as P


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout(f"TIME_BUDGET_EXCEEDED ({P.TIME_BUDGET_S}s)")


def run_experiment(module: str = "train", part: str = "dev") -> tuple[dict, pd.DataFrame]:
    t0 = time.time()
    tr = importlib.import_module(module)
    targets = set(P.all_targets())
    feat_cols = [c for c in tr.COLUMNS if c not in targets]

    data = P.load_all(list(dict.fromkeys([*tr.COLUMNS, P.TARGET])))
    eval_eras = P.split()[part]
    folds = [eval_eras[i : i + P.REFIT_ERAS] for i in range(0, len(eval_eras), P.REFIT_ERAS)]
    t_load = time.time() - t0

    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(P.TIME_BUDGET_S)
    t1 = time.time()
    preds = []
    try:
        for fold in folds:
            train = P.point_in_time(data[[*P.ID_COLS, *tr.COLUMNS]], fold[0], era_stride=tr.ERA_STRIDE)
            model = tr.fit(train)
            del train
            X = data.loc[data[P.ERA].isin(set(fold)), [*P.ID_COLS, *feat_cols]]
            p = np.asarray(tr.predict(model, X), dtype=float).ravel()
            preds.append(pd.Series(p, index=X.index))
    finally:
        signal.alarm(0)
    t_fit = time.time() - t1

    preds = pd.concat(preds)
    val = data.loc[preds.index]
    m, per_era = P.score(preds, val, per_era=True)
    m.update(n_folds=len(folds), load_seconds=round(t_load, 1), fit_predict_seconds=round(t_fit, 1))
    return m, per_era


# ---------------------------------------------------------------- run records
HERE = Path(__file__).parent
RUNS = HERE / "experiments" / "runs"


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=HERE, capture_output=True, check=False, text=True).stdout.strip()


def save_record(metrics: dict, per_era: pd.DataFrame | None, error: str | None) -> Path:
    commit = _git("rev-parse", "--short", "HEAD")
    run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{commit}"
    d = RUNS / run_id
    d.mkdir(parents=True)
    shutil.copy(HERE / "train.py", d / "train.py")
    # change under test: parent commit -> working tree (covers committed + uncommitted edits)
    (d / "diff.patch").write_text(_git("diff", "HEAD~1", "--", "train.py") + "\n")
    if per_era is not None:
        per_era.to_csv(d / "per_era.csv")
    rec = {
        "run_id": run_id,
        "commit": commit,
        "parent": _git("rev-parse", "--short", "HEAD~1"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "--", "train.py")),
        "title": _git("log", "-1", "--format=%s"),
        "message": _git("log", "-1", "--format=%b"),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "status": "crash" if error else "ok",
        "decision": None,  # filled in by record.py
        "metrics": metrics,
        "error": error,
    }
    (d / "metrics.json").write_text(json.dumps(rec, indent=2))
    return d


def main() -> None:
    try:
        m, per_era = run_experiment()
    except BaseException as e:  # includes Timeout / KeyboardInterrupt
        d = save_record({}, None, traceback.format_exc()[-4000:])
        print(f"---\nstatus: crash\nerror: {type(e).__name__}: {e}\nrun_dir: {d}")
        raise
    d = save_record(m, per_era, None)
    print("---\nstatus: ok")
    for k, v in m.items():
        print(f"{k}: {v:.6f}" if isinstance(v, float) else f"{k}: {v}")
    print(f"run_dir: {d.relative_to(HERE)}")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
