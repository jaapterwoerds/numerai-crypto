# Experiment journal

One entry per experiment, newest last. Code for every run: `experiments/runs/<run_id>/` (train.py, diff.patch, per_era.csv, metrics.json).

---

## 001 · Numerai Crypto: autoresearch harness + nix/uv2nix + CI, from numerai-classic — **KEEP**

`20261216-202248-a05117d` · commit `a05117d` on `autoresearch/dec16` · 2026-12-16T20:22:48

**Hypothesis / rationale.** Walk-forward (quarterly refit) point-in-time backtest on crypto v2.0, scored as 0.05*CORR + 0.5*MMC against the historical Crypto Meta Model. Baseline: LGBM on the 22 features, target_binned_return_20.

**Result.**

| metric | this run | best so far | Δ |
|---|---:|---:|---:|
| payout_proxy_mean | 0.04668 | – | – |
| payout_proxy_sharpe | 1.05651 | – | – |
| corr_mean | 0.16351 | – | – |
| corr_sharpe | 1.56621 | – | – |
| mmc_mean | 0.07701 | – | – |
| mmc_sharpe | 0.96911 | – | – |
| max_drawdown | 0.45421 | – | – |
| payout_proxy_max_drawdown | 0.55481 | – | – |
| pct_pos_eras | 0.94091 | – | – |
| fit_predict_seconds | 57.40000 | – | – |

**Takeaway.** baseline: LGBM 1000x0.01, depth 5, colsample 0.5, leaf floor 1000 on the 22 features, target_20. Dominated by the low-vol/large-cap factor.

<details><summary>Change (diff vs parent)</summary>

```diff
(no change to train.py)
```
</details>
