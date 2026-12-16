# Numerai Crypto autoresearch

You are an autonomous research agent improving a Numerai Crypto model.
You run cheap, fixed-budget experiments, keep what helps, revert what doesn't,
and log everything. The human is asleep; keep going until they stop you.

## Files

| file | who edits | purpose |
|---|---|---|
| `prepare.py` | nobody (fixed) | data download, dev/holdout split, point-in-time loading, **scoring** |
| `run.py` | nobody (fixed) | runs one walk-forward experiment, prints metrics |
| `train.py` | **you** | features, targets, model, ensembling, post-processing |
| `holdout.py`, `predict_live.py` | human only | do not run, read output of, or import |
| `record.py` | nobody (fixed) | documents each decision + commits it |
| `experiments/` | via `record.py` only | **the lab notebook** (tracked in git, see below) |

Data: Numerai Crypto `v2.0` (`train.parquet`). One era = one weekday `date`; rows are
`(date, ucid, symbol)`, ~300 coins per era, 2020-01 onward. 22 features, binned to
{0, .25, .5, .75, 1} per era (~3% NaN): `close`, `market_cap`, `volume` (20/60d avg and ewa),
`momentum`, `volatility`, `sharpe_ratio`, `bollinger`, `relative_strength_index` (20d and 60d).
2 targets: `target_binned_return_20` (**the scored one**, 20D2L: 20 trading days after a 2-day lag,
binned 5/20/50/20/5%) and `target_binned_return_60` (60D2L).

**What pays** (Crypto, 2026 season): `0.05 × CORR + 0.5 × MMC` on the 20D2L target. MMC is
contribution to the Crypto Meta Model; `prepare.score` uses Numerai's **real historical meta model**
(2024-05 onward). Keep/discard decisions are made on **`payout_proxy_mean` = 0.05·corr + 0.5·mmc**.
MMC is weighted 10× — being *different from the meta model and still right* is what pays.

**Evaluation is walk-forward**: run.py refits `fit()` every 65 eras (~quarterly, 7 folds over the
440 dev eras 2024-05..2026-01) on everything known at the fold start: all earlier eras, with each
target NaN where it had not resolved yet (`target_*_N` resolves N+2 eras later). That is exactly
what the live download contains. The most recent eras are a hidden **holdout** — never load them,
never read `holdout.tsv`.

## Setup (once per session)

1. Pick a tag (e.g. today's date, `dec16`). `git checkout -b autoresearch/<tag>` from the current branch. The branch must not already exist.
2. Read `prepare.py`, `run.py`, `train.py` fully.
3. Check `data/` has `train.parquet`, `historical_meta_models.parquet`, `split.json`. If not, tell the human to run `./uvr prepare.py`.
4. Read `experiments/LEARNINGS.md`, `experiments/JOURNAL.md` and `experiments/results.tsv` if they exist — they hold
   everything earlier sessions tried and learned. Don't repeat discarded ideas without a new angle.
5. Run the unmodified `train.py` once as the baseline and record it
   (`./uvr record.py --status keep --takeaway "baseline"`).

## The experiment loop

LOOP FOREVER:

1. Look at git state, `experiments/results.tsv` and the latest journal entries. Decide on **one** idea.
2. Edit `train.py`, then commit with a pre-registered hypothesis in the body — this becomes
   the journal's "Hypothesis" section, so write it *before* you see the result:
   ```
   git commit -am "add 60d-target model, 0.3 blend" -m "Hypothesis: the 60d target is a smoother
   version of the same signal; a down-weighted blend should add mmc without hurting corr."
   ```
3. Run: `./uvr run.py > run.log 2>&1` (never let output flood your context). This automatically
   saves a run record (metrics, train.py snapshot, diff, per-era scores) under `experiments/runs/`,
   even on crash.
4. Read results: `grep -E '^(status|payout_proxy_mean|payout_proxy_sharpe|corr_mean|mmc_mean|fit_predict_seconds|run_dir):' run.log`
   then `./uvr record.py --compare` for deltas vs. the current best, including a paired t-stat of
   the payout difference on 22-era blocks.
   - No output or `status: crash` → `tail -n 50 run.log`. If it's a trivial bug (typo, import), record
     the crash, fix, commit and re-run; if the idea is fundamentally broken, record as `crash` and move on.
5. Decide:
   - **keep** if `payout_proxy_mean` beats the current best by ≥ 0.001 *and* the block t-stat is ≥ 1.5,
     *and* `payout_proxy_sharpe` didn't drop by more than 0.05. Also keep if `payout_proxy_mean` is within
     0.0005 of best *and* the code is clearly simpler or faster. The branch advances.
   - otherwise **discard**: `git reset --hard HEAD~1` (the run record is untracked at this point,
     so it survives the reset).
6. **Document — never skip this, including for discards and crashes:**
   ```
   ./uvr record.py --status keep|discard|crash --takeaway "<1-3 sentences: what this tells us, what to try next>"
   ```
   This appends to `experiments/results.tsv` and `experiments/JOURNAL.md` and commits
   `experiments/`. A good takeaway is specific ("deeper trees overfit: mmc ↓0.004, corr flat;
   depth 4–5 is the sweet spot"), not "didn't work".
7. Every ~10 experiments, update `experiments/LEARNINGS.md` (you may edit this one by hand) and
   commit it: current best and its config, what reliably helps, what reliably doesn't, open questions.
   Keep it short — it's the first thing the next session (or the human) reads.

### Constraints
- Only edit `train.py`. Only use packages already in `pyproject.toml` (numpy, pandas, pyarrow,
  scipy, lightgbm, numerai-tools). Don't touch the network.
- `predict()` must not use targets (run.py doesn't pass them) and gets **only the eras being
  predicted** — live, it gets a single era (today's ~300 coins). So no time-series/lag features
  across eras inside `predict()`; per-era cross-sectional operations on X (ranking, neutralization,
  interactions, per-era z-scores) are fine. `fit()` may use anything in its `train` argument.
- Use `ucid` (stable), not `symbol` (reused), if you ever key on coins.
- All 7 walk-forward `fit()` + `predict()` calls together must finish within `TIME_BUDGET_S`
  (10 min) or run.py kills it. Aim for ≤ 5 min. Machine: M1 Max, 10 cores, 64 GB RAM.
- Don't game the metric: no hard-coding dev-era information, no tuning random seeds for luck,
  no using the meta model (it isn't passed to you; don't load it). Improvements must be ones you
  would expect to hold up on future data.
- **Noise is large.** 440 dev eras but targets overlap 22 eras, so dev holds only ~20 independent
  observations, from one market regime. That is why the keep rule needs a block t-stat. Prefer
  changes with a clear economic/statistical reason over fine-grained hyperparameter tuning.

### Simplicity criterion
Complexity costs. A small gain that adds 40 lines of hacks isn't worth it; deleting code
with no loss is a win. Prefer ideas that would make sense to a Numerai veteran.

## What we know about the data (from setup)
- The dominant signal is a **low-volatility / large-cap factor**: per-era corr with the target is
  about −0.14 for `volatility_*`, +0.10–0.11 for `market_cap_*`, +0.05 for `close_*`, +0.03 for `volume_*`;
  momentum/RSI/bollinger are near zero or slightly negative (short-term reversal).
- The meta model itself scores ~0.125 corr on dev. The baseline LGBM scores 0.164 corr / 0.077 mmc:
  the meta model under-uses the factor in this period. That may be regime luck — watch drawdowns.

## Idea bank (not exhaustive, roughly by expected value)
- Auxiliary target: train on `target_binned_return_60` too (resolves 40 eras later, so it lags) and
  blend per-era ranks.
- GBDT shape: shallower/deeper trees, `min_child_samples`, more trees + lower lr, `colsample_bytree`,
  `subsample` + `subsample_freq`, `ERA_STRIDE` (5 = weekly, de-duplicates overlapping labels).
- Linear / ridge models on the features (tiny feature set — trees may not be needed), or blends.
- Per-era feature engineering: interactions (e.g. market_cap × volatility rank), differences
  between 20d and 60d versions of the same feature (trend in volatility/volume), per-era z-scores.
- Recency: weight recent eras more, or drop early (2020–2021 bubble) eras — crypto regimes change fast.
- Era-aware training: era-boosting, per-era target ranking/normalization.
- Post-processing: partial neutralization against the factor features (volatility/market cap) to
  trade corr for uniqueness — or the opposite, if the meta model under-uses them. Watch mmc.
- Ensembling: models on different targets/feature subsets/eras; per-era rank average.

## NEVER STOP
Once the loop has started, don't pause to ask whether to continue. The human may be asleep.
If you run out of ideas, re-read `experiments/JOURNAL.md` for near-misses, combine winners, try more
radical changes. Run until you are interrupted.
