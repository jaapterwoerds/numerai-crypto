# Learnings (updated 2026-12-16, after exp 019; end of dec16 session)

## Current best: exp 015 (`autoresearch/dec16`)
50/50 per-era rank blend of
- LightGBM on the 22 features, target_binned_return_20: 1000 trees, lr 0.01, depth 3 / 7 leaves,
  colsample 0.5, min_child_samples 1000, ERA_STRIDE 5;
- a quadratic ridge (22 centered features + 253 squares/pairwise products, alpha 1e3);
both with exponential recency weights on training eras (half-life 520 eras ≈ 2 years).
Dev (walk-forward, 7 quarterly refits): payout_proxy 0.0559 (baseline 0.0467, +20%), sharpe 1.17 (1.06),
corr 0.181 (0.164), mmc 0.094 (0.077). ~20 s for all 7 folds.

## The data
- Signal is dominated by a **low-volatility / large-cap factor** (per-era corr −0.14 volatility, +0.11 market cap).
  The meta model gets 0.125 corr on dev; our MMC comes from holding *more* of this factor than the meta model.
- MMC decays for every model in late 2025 / early 2026 (≈0.02–0.03 vs 0.06–0.15 before): the meta model is
  catching up on the factor. Expect lower live MMC than dev.
- Every quarter is positive; drawdowns are intra-quarter.

## What helps (cumulative path)
- Blend with a linear model: +0.0032 (exp 006). Pure ridge = same payout but worse sharpe/DD (exp 007).
- Recency weighting, half-life 2y: +0.0021, better sharpe and DD (exp 008). 1y: payout flat, sharpe +0.04 (near-miss, exp 009).
- Quadratic ridge: +0.0012, mmc +0.0024, DD −14% (exp 015).
- ERA_STRIDE 5 (+0.0022) — but the leaf floor test (exp 004) and offset bagging (exp 011) say this is mostly a
  regularization effect plus some subset luck. Treat ±0.002 from stride/leaf-floor changes as noise.
- Depth 3: same score, 44% faster (exp 012).

## Tried, didn't help (don't repeat without a new angle)
- 60d aux target (0.3 blend, pre-recency): −0.0011, 2x time. Its labels lag 40 more eras.
- Neutralizing 25% vs volatility/market cap: −0.0061 (t −3.4). Never neutralize the factor here.
- Fitting sign(t)|t|^1.5: −0.0009 (t −2.3).
- 20d−60d trend features for the ridge: no-op (they're linear combinations already spanned).
- Leaf floor 200 / 3000, 2000 trees at depth 3, 5-offset LGBM bagging: all flat or worse.
- Ridge alpha 30 / 3e4: −0.0035 / −0.011 (1e3 is a sharp optimum; 30 has lower DD though).
- Ridge blend weight 0.7: +0.0006 (t 1.2), below bar.

## Open ideas
- Holdout check (human) of exp 015 vs baseline before promoting.
- Something orthogonal to the size/vol factor for when the meta model has absorbed it (MMC trend is down).
- Recency half-life 1y combined with the quadratic ridge (sharpe lever).
- Per-era interaction features for the trees (e.g. vol rank within size bucket).
