"""
FIXED HARNESS — the research agent must NOT edit this file.

Responsibilities:
  * download Numerai Crypto data (once)
  * define the dev / holdout split of the scored eras
  * load data for train.py, point-in-time (targets only where already resolved)
  * score predictions (the single source of truth for metrics)

Usage:  ./uvr prepare.py            # download data (if missing) + write split
        ./uvr prepare.py --refresh  # re-download (changes the data under existing results!)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------- constants
DATA_VERSION = "crypto/v2.0"
DATA_DIR = Path(__file__).parent / "data"
# Scored target: 20 trading-day returns after a 2-day lag (20D2L), binned 5 ways.
TARGET = "target_binned_return_20"
TARGET_LAG_ERAS = 2  # a target_*_N label resolves N + 2 eras after its era
# Crypto payout (2026 season): 0.05 * CORR + 0.5 * MMC, both on the 20D2L target.
PAYOUT_W_CORR, PAYOUT_W_MMC = 0.05, 0.5
ERA = "date"  # one era per weekday, ISO string YYYY-MM-DD
TICKER = "ucid"  # stable coin id (symbols get reused)
SYMBOL = "symbol"  # what submissions are keyed on
ID_COLS = [ERA, TICKER, SYMBOL]

TIME_BUDGET_S = 10 * 60  # wall-clock budget for ALL walk-forward fit()+predict() calls per experiment
REFIT_ERAS = 65  # walk-forward: refit every 65 eras (~quarterly) on everything known at the fold start
EMBARGO_ERAS = 22  # dev -> holdout gap: dev labels must not peek into holdout-period returns
HOLDOUT_FRACTION = 0.30  # last 30% of scored meta-model eras are hidden from the agent

TRAIN_FILE = "train.parquet"
META_FILE = "historical_meta_models.parquet"
FILES = [TRAIN_FILE, "live.parquet", META_FILE]


# ---------------------------------------------------------------- download / split
def download(files=FILES, force: bool = False, data_dir: Path = DATA_DIR) -> None:
    import numerapi

    napi = numerapi.CryptoAPI()
    data_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        dest = data_dir / f
        if dest.exists() and not force:
            continue
        if force:
            dest.unlink(missing_ok=True)  # numerapi skips existing files
        print(f"downloading {DATA_VERSION}/{f}")
        napi.download_dataset(f"{DATA_VERSION}/{f}", str(dest))


def read(path: Path) -> pd.DataFrame:
    """A Numerai Crypto parquet (train/live) with symbol as a column and ISO-string eras."""
    df = pd.read_parquet(path)
    if SYMBOL not in df.columns:
        df = df.reset_index()
    df[ERA] = pd.to_datetime(df[ERA]).dt.strftime("%Y-%m-%d")
    df[TICKER] = df[TICKER].astype(str)
    return df


def _meta() -> pd.DataFrame:
    m = pd.read_parquet(DATA_DIR / META_FILE)
    m[ERA] = pd.to_datetime(m[ERA]).dt.strftime("%Y-%m-%d")
    return m.rename(columns={"id": TICKER, "prediction": "meta"})[[ERA, TICKER, "meta"]].astype({TICKER: str})


def make_split() -> dict:
    """Split scored eras that have a meta model into dev (agent-visible) and holdout (hidden)."""
    df = read(DATA_DIR / TRAIN_FILE)
    meta_eras = set(_meta()[ERA])
    eras = sorted(set(df.loc[df[TARGET].notna(), ERA]) & meta_eras)
    n_hold = int(len(eras) * HOLDOUT_FRACTION)
    holdout = eras[-n_hold:]
    dev = eras[: -(n_hold + EMBARGO_ERAS)]
    split = {"dev": dev, "holdout": holdout}
    (DATA_DIR / "split.json").write_text(json.dumps(split))
    print(f"split: {len(dev)} dev eras ({dev[0]}..{dev[-1]}), "
          f"{len(holdout)} holdout eras ({holdout[0]}..{holdout[-1]})")
    return split


def split() -> dict:
    p = DATA_DIR / "split.json"
    return json.loads(p.read_text()) if p.exists() else make_split()


# ---------------------------------------------------------------- loading
def _train_columns() -> list[str]:
    import pyarrow.parquet as pq

    return pq.read_schema(DATA_DIR / TRAIN_FILE).names


def feature_set() -> list[str]:
    return [c for c in _train_columns() if c.startswith("feature_")]


def all_targets() -> list[str]:
    return [c for c in _train_columns() if c.startswith("target_")]


def horizon(target: str) -> int:
    """Eras until a target label is known: target_*_N -> N + lag."""
    return int(re.search(r"_(\d+)$", target).group(1)) + TARGET_LAG_ERAS


def load_all(columns: list[str], path: Path | None = None) -> pd.DataFrame:
    """All rows of train.parquet: ID columns + `columns` (features and targets)."""
    df = read(path or DATA_DIR / TRAIN_FILE)
    return df[list(dict.fromkeys([*ID_COLS, *columns]))]


def point_in_time(df: pd.DataFrame, asof: str, era_stride: int = 1) -> pd.DataFrame:
    """Training data as it would have been downloaded on era `asof`: rows of earlier eras, with
    each target set to NaN where it had not resolved yet (era more than horizon eras back).
    era_stride keeps every Nth era, counting back from the most recent one."""
    eras = sorted(df[ERA].unique())
    pos = {e: i for i, e in enumerate(eras)}
    cut = sum(e < asof for e in eras)  # position asof has (or would have) in the era list
    past = df[df[ERA] < asof].copy()
    p = past[ERA].map(pos)
    for t in [c for c in past.columns if c.startswith("target_")]:
        past.loc[p > cut - horizon(t), t] = float("nan")
    return stride(past, era_stride)


def stride(df: pd.DataFrame, era_stride: int) -> pd.DataFrame:
    """Keep every Nth era, counting back from the most recent one (which is always kept)."""
    if era_stride <= 1:
        return df
    keep = set(sorted(df[ERA].unique())[::-1][::era_stride])
    return df[df[ERA].isin(keep)]


# ---------------------------------------------------------------- scoring
def _max_drawdown(per_era: pd.Series) -> float:
    cum = per_era.cumsum()
    return float((cum.cummax() - cum).max())


def score(preds: pd.Series, data: pd.DataFrame, per_era: bool = False):
    """preds: Series indexed like `data` (rows with ID_COLS + TARGET).
    CORR and MMC (vs. Numerai's historical Crypto Meta Model) per era on TARGET.
    Returns metrics dict, or (metrics, per-era DataFrame[corr, mmc, payout_proxy]) if per_era."""
    from numerai_tools.scoring import correlation_contribution, numerai_corr

    df = data[[ERA, TICKER, TARGET]].copy()
    df = df[df[TARGET].notna()]
    df["pred"] = preds.reindex(df.index).astype(float)
    if df["pred"].isna().any():
        raise ValueError(f"{df['pred'].isna().sum()} predictions are missing/NaN")
    df = df.reset_index(drop=True).merge(_meta(), on=[ERA, TICKER], how="left")

    rows = {}
    for era, g in df.groupby(ERA, sort=True):
        r = {"corr": numerai_corr(g[["pred"]], g[TARGET]).iloc[0]}
        m = g[g["meta"].notna()]
        if len(m) > 10:
            r["mmc"] = correlation_contribution(m[["pred"]], m["meta"], m[TARGET]).iloc[0]
        rows[era] = r
    eras = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    corr = eras["corr"]
    out = {
        "corr_mean": float(corr.mean()),
        "corr_sharpe": float(corr.mean() / corr.std(ddof=0)),
        "max_drawdown": _max_drawdown(corr),
        "pct_pos_eras": float((corr > 0).mean()),
        "n_eras": len(corr),
    }
    if "mmc" in eras:
        mmc = eras["mmc"].dropna()
        pay = PAYOUT_W_CORR * corr.loc[mmc.index] + PAYOUT_W_MMC * mmc
        eras["payout_proxy"] = pay
        out.update(
            mmc_mean=float(mmc.mean()),
            mmc_sharpe=float(mmc.mean() / mmc.std(ddof=0)),
            payout_proxy_mean=float(pay.mean()),
            payout_proxy_sharpe=float(pay.mean() / pay.std(ddof=0)),
            payout_proxy_max_drawdown=_max_drawdown(pay),
            n_mmc_eras=len(mmc),
        )
    if per_era:
        eras.index.name = ERA
        return out, eras
    return out


if __name__ == "__main__":
    download(force="--refresh" in sys.argv)
    make_split()
