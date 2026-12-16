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

---

## 002 · aux model on target_60, 0.3 rank blend — **DISCARD**

`20261216-202510-b93f600` · commit `b93f600` on `autoresearch/dec16` · 2026-12-16T20:25:10

**Hypothesis / rationale.** Hypothesis: 60d target is a smoother version of the same factor signal; a 0.3 blend should add a little corr/sharpe, mmc roughly flat.

**Result.**

| metric | this run | best so far | Δ |
|---|---:|---:|---:|
| payout_proxy_mean | 0.04558 | 0.04668 | -0.00110 |
| payout_proxy_sharpe | 1.03834 | 1.05651 | -0.01817 |
| corr_mean | 0.16050 | 0.16351 | -0.00301 |
| corr_sharpe | 1.53749 | 1.56621 | -0.02872 |
| mmc_mean | 0.07511 | 0.07701 | -0.00190 |
| mmc_sharpe | 0.95179 | 0.96911 | -0.01732 |
| max_drawdown | 0.43020 | 0.45421 | -0.02401 |
| payout_proxy_max_drawdown | 0.56657 | 0.55481 | +0.01176 |
| pct_pos_eras | 0.93636 | 0.94091 | -0.00455 |
| fit_predict_seconds | 112.00000 | 57.40000 | +54.60000 |
| Δ payout_proxy t-stat (22-era blocks) | -1.55 | | |

Best so far: `20261216-202248-a05117d` — Numerai Crypto: autoresearch harness + nix/uv2nix + CI, from numerai-classic

**Takeaway.** 60d aux at 0.3 hurts everything slightly (payout -0.0011, t -1.55) and doubles time; the 60d labels lag 40 more eras, so stale in a fast regime. Don't revisit unless with recency.

<details><summary>Change (diff vs parent)</summary>

```diff
diff --git a/autoresearch/train.py b/autoresearch/train.py
index d40f858..5353ec7 100644
--- a/autoresearch/train.py
+++ b/autoresearch/train.py
@@ -23,7 +23,9 @@ import prepare as P
 
 FEATURES = P.feature_set()
 TARGET = P.TARGET  # target_binned_return_20
-COLUMNS = FEATURES + [TARGET]
+AUX = "target_binned_return_60"
+AUX_WEIGHT = 0.3
+COLUMNS = FEATURES + [TARGET, AUX]
 ERA_STRIDE = 1
 
 PARAMS = {
@@ -38,10 +40,14 @@ PARAMS = {
 
 
 def fit(train: pd.DataFrame):
-    ok = train[TARGET].notna()
-    return lgb.LGBMRegressor(**PARAMS).fit(train.loc[ok, FEATURES], train.loc[ok, TARGET])
+    models = []
+    for t in (TARGET, AUX):
+        ok = train[t].notna()
+        models.append(lgb.LGBMRegressor(**PARAMS).fit(train.loc[ok, FEATURES], train.loc[ok, t]))
+    return models
 
 
-def predict(model, X: pd.DataFrame) -> np.ndarray:
-    p = pd.Series(model.predict(X[FEATURES]), index=X.index)
-    return p.groupby(X[P.ERA].to_numpy()).rank(pct=True).to_numpy()
+def predict(models, X: pd.DataFrame) -> np.ndarray:
+    era = X[P.ERA].to_numpy()
+    main, aux = (pd.Series(m.predict(X[FEATURES]), index=X.index).groupby(era).rank(pct=True) for m in models)
+    return ((1 - AUX_WEIGHT) * main + AUX_WEIGHT * aux).to_numpy()
```
</details>

---

## 003 · ERA_STRIDE 5 (weekly eras) — **KEEP**

`20261216-202600-dd17839` · commit `dd17839` on `autoresearch/dec16` · 2026-12-16T20:26:00

**Hypothesis / rationale.** Hypothesis: targets overlap 22 eras so daily rows are near-duplicates; weekly sampling loses little information, ~5x faster, maybe slightly worse corr. Mainly buys budget.

**Result.**

| metric | this run | best so far | Δ |
|---|---:|---:|---:|
| payout_proxy_mean | 0.04889 | 0.04668 | +0.00221 |
| payout_proxy_sharpe | 1.05823 | 1.05651 | +0.00172 |
| corr_mean | 0.16833 | 0.16351 | +0.00481 |
| corr_sharpe | 1.49650 | 1.56621 | -0.06971 |
| mmc_mean | 0.08095 | 0.07701 | +0.00393 |
| mmc_sharpe | 0.97901 | 0.96911 | +0.00990 |
| max_drawdown | 0.91630 | 0.45421 | +0.46210 |
| payout_proxy_max_drawdown | 0.69456 | 0.55481 | +0.13974 |
| pct_pos_eras | 0.92955 | 0.94091 | -0.01136 |
| fit_predict_seconds | 28.50000 | 57.40000 | -28.90000 |
| Δ payout_proxy t-stat (22-era blocks) | +1.71 | | |

Best so far: `20261216-202248-a05117d` — Numerai Crypto: autoresearch harness + nix/uv2nix + CI, from numerai-classic

**Takeaway.** stride 5: payout +0.0022 (t 1.71), 2x faster, but corr max DD doubled (0.45->0.92). Likely partly an effective-regularization change (leaf floor 1000 is 5x stronger on 1/5 rows); test leaf floor next.

<details><summary>Change (diff vs parent)</summary>

```diff
diff --git a/autoresearch/train.py b/autoresearch/train.py
index d40f858..e4afd32 100644
--- a/autoresearch/train.py
+++ b/autoresearch/train.py
@@ -24,7 +24,7 @@ import prepare as P
 FEATURES = P.feature_set()
 TARGET = P.TARGET  # target_binned_return_20
 COLUMNS = FEATURES + [TARGET]
-ERA_STRIDE = 1
+ERA_STRIDE = 5
 
 PARAMS = {
     "n_estimators": 1000,
```
</details>

---

## 004 · leaf floor 200 (same per-era density as 1000 at stride 1) — **DISCARD**

`20261216-202700-06962ac` · commit `06962ac` on `autoresearch/dec16` · 2026-12-16T20:27:00

**Hypothesis / rationale.** Hypothesis: if stride 5's gain came from de-duplication, keeping the old effective leaf floor (200 rows on stride-5 data) should keep the gain; if it came from stronger regularization, this loses it.

**Result.**

| metric | this run | best so far | Δ |
|---|---:|---:|---:|
| payout_proxy_mean | 0.04704 | 0.04889 | -0.00185 |
| payout_proxy_sharpe | 1.07506 | 1.05823 | +0.01683 |
| corr_mean | 0.16415 | 0.16833 | -0.00417 |
| corr_sharpe | 1.56596 | 1.49650 | +0.06946 |
| mmc_mean | 0.07767 | 0.08095 | -0.00328 |
| mmc_sharpe | 0.98866 | 0.97901 | +0.00965 |
| max_drawdown | 0.47844 | 0.91630 | -0.43787 |
| payout_proxy_max_drawdown | 0.48221 | 0.69456 | -0.21235 |
| pct_pos_eras | 0.94091 | 0.92955 | +0.01136 |
| fit_predict_seconds | 38.30000 | 28.50000 | +9.80000 |
| Δ payout_proxy t-stat (22-era blocks) | -1.79 | | |

Best so far: `20261216-202600-dd17839` — ERA_STRIDE 5 (weekly eras)

**Takeaway.** leaf floor 200 at stride 5 reproduces the stride-1 baseline (corr 0.164, DD 0.48): the stride-5 gain was regularization, not de-duplication. Stronger regularization = more corr/mmc but bigger drawdowns (more pure factor bet?).

<details><summary>Change (diff vs parent)</summary>

```diff
diff --git a/autoresearch/train.py b/autoresearch/train.py
index e4afd32..86c7e1d 100644
--- a/autoresearch/train.py
+++ b/autoresearch/train.py
@@ -32,7 +32,7 @@ PARAMS = {
     "max_depth": 5,
     "num_leaves": 2**5 - 1,
     "colsample_bytree": 0.5,
-    "min_child_samples": 1000,
+    "min_child_samples": 200,
     "verbose": -1,
 }
```
</details>

---

## 005 · leaf floor 3000 — **DISCARD**

`20261216-202742-80ac74e` · commit `80ac74e` on `autoresearch/dec16` · 2026-12-16T20:27:43

**Hypothesis / rationale.** Hypothesis: regularization trend continues: simpler trees capture the broad factor better; expect +payout, maybe higher DD.

**Result.**

| metric | this run | best so far | Δ |
|---|---:|---:|---:|
| payout_proxy_mean | 0.04792 | 0.04889 | -0.00097 |
| payout_proxy_sharpe | 1.08571 | 1.05823 | +0.02748 |
| corr_mean | 0.16719 | 0.16833 | -0.00113 |
| corr_sharpe | 1.55272 | 1.49650 | +0.05622 |
| mmc_mean | 0.07912 | 0.08095 | -0.00183 |
| mmc_sharpe | 0.99994 | 0.97901 | +0.02093 |
| max_drawdown | 0.82069 | 0.91630 | -0.09561 |
| payout_proxy_max_drawdown | 0.66266 | 0.69456 | -0.03189 |
| pct_pos_eras | 0.94318 | 0.92955 | +0.01364 |
| fit_predict_seconds | 23.10000 | 28.50000 | -5.40000 |
| Δ payout_proxy t-stat (22-era blocks) | -1.15 | | |

Best so far: `20261216-202600-dd17839` — ERA_STRIDE 5 (weekly eras)

**Takeaway.** leaf floor 3000: payout -0.0010 (t -1.15), sharpe +0.03. Plateau around 1000 at stride 5; leaf floor is not the lever.

<details><summary>Change (diff vs parent)</summary>

```diff
diff --git a/autoresearch/train.py b/autoresearch/train.py
index e4afd32..c594e98 100644
--- a/autoresearch/train.py
+++ b/autoresearch/train.py
@@ -32,7 +32,7 @@ PARAMS = {
     "max_depth": 5,
     "num_leaves": 2**5 - 1,
     "colsample_bytree": 0.5,
-    "min_child_samples": 1000,
+    "min_child_samples": 3000,
     "verbose": -1,
 }
```
</details>

---

## 006 · blend LGBM 50/50 with ridge on the same features — **KEEP**

`20261216-202836-80fcbe2` · commit `80fcbe2` on `autoresearch/dec16` · 2026-12-16T20:28:36

**Hypothesis / rationale.** Hypothesis: the signal is a broad linear factor; a ridge model is a different, lower-variance estimate of it, and the blend should raise sharpe and maybe mmc.

**Result.**

| metric | this run | best so far | Δ |
|---|---:|---:|---:|
| payout_proxy_mean | 0.05209 | 0.04889 | +0.00320 |
| payout_proxy_sharpe | 1.06693 | 1.05823 | +0.00870 |
| corr_mean | 0.17508 | 0.16833 | +0.00675 |
| corr_sharpe | 1.45164 | 1.49650 | -0.04486 |
| mmc_mean | 0.08668 | 0.08095 | +0.00573 |
| mmc_sharpe | 0.99447 | 0.97901 | +0.01546 |
| max_drawdown | 1.48883 | 0.91630 | +0.57253 |
| payout_proxy_max_drawdown | 0.96658 | 0.69456 | +0.27202 |
| pct_pos_eras | 0.92955 | 0.92955 | +0.00000 |
| fit_predict_seconds | 29.40000 | 28.50000 | +0.90000 |
| Δ payout_proxy t-stat (22-era blocks) | +1.95 | | |

Best so far: `20261216-202600-dd17839` — ERA_STRIDE 5 (weekly eras)

**Takeaway.** ridge 50/50 blend: payout +0.0032 (t 1.95), corr +0.007, mmc +0.006; better in every quarter. Corr max DD grows (1.49) but drawdowns are intra-quarter, all quarters positive. MMC decays in late 2025 for all models (meta model catching up on the factor).

<details><summary>Change (diff vs parent)</summary>

```diff
diff --git a/autoresearch/train.py b/autoresearch/train.py
index e4afd32..b54a45d 100644
--- a/autoresearch/train.py
+++ b/autoresearch/train.py
@@ -37,11 +37,24 @@ PARAMS = {
 }
 
 
+LINEAR_WEIGHT = 0.5  # blend with a ridge model on the same features
+
+
+def _lin_X(df: pd.DataFrame) -> np.ndarray:
+    return np.c_[df[FEATURES].fillna(0.5).to_numpy(dtype=float) - 0.5, np.ones(len(df))]
+
+
 def fit(train: pd.DataFrame):
     ok = train[TARGET].notna()
-    return lgb.LGBMRegressor(**PARAMS).fit(train.loc[ok, FEATURES], train.loc[ok, TARGET])
+    gbm = lgb.LGBMRegressor(**PARAMS).fit(train.loc[ok, FEATURES], train.loc[ok, TARGET])
+    A, y = _lin_X(train[ok]), train.loc[ok, TARGET].to_numpy(dtype=float)
+    w = np.linalg.solve(A.T @ A + 1e3 * np.eye(A.shape[1]), A.T @ y)
+    return gbm, w
 
 
 def predict(model, X: pd.DataFrame) -> np.ndarray:
-    p = pd.Series(model.predict(X[FEATURES]), index=X.index)
-    return p.groupby(X[P.ERA].to_numpy()).rank(pct=True).to_numpy()
+    gbm, w = model
+    era = X[P.ERA].to_numpy()
+    g = pd.Series(gbm.predict(X[FEATURES]), index=X.index).groupby(era).rank(pct=True)
+    lin = pd.Series(_lin_X(X) @ w, index=X.index).groupby(era).rank(pct=True)
+    return ((1 - LINEAR_WEIGHT) * g + LINEAR_WEIGHT * lin).to_numpy()
```
</details>

---

## 007 · pure ridge (LINEAR_WEIGHT 1.0) — **DISCARD**

`20261216-202934-ebcdc1c` · commit `ebcdc1c` on `autoresearch/dec16` · 2026-12-16T20:29:34

**Hypothesis / rationale.** Hypothesis: if the gain is the linear factor itself, pure ridge is as good or better and far simpler; if trees add nonlinear signal, it loses corr.

**Result.**

| metric | this run | best so far | Δ |
|---|---:|---:|---:|
| payout_proxy_mean | 0.05228 | 0.05209 | +0.00019 |
| payout_proxy_sharpe | 1.02293 | 1.06693 | -0.04400 |
| corr_mean | 0.17044 | 0.17508 | -0.00464 |
| corr_sharpe | 1.34938 | 1.45164 | -0.10226 |
| mmc_mean | 0.08753 | 0.08668 | +0.00085 |
| mmc_sharpe | 0.96192 | 0.99447 | -0.03255 |
| max_drawdown | 2.12039 | 1.48883 | +0.63156 |
| payout_proxy_max_drawdown | 1.21069 | 0.96658 | +0.24411 |
| pct_pos_eras | 0.91591 | 0.92955 | -0.01364 |
| fit_predict_seconds | 29.50000 | 29.40000 | +0.10000 |
| Δ payout_proxy t-stat (22-era blocks) | +0.13 | | |

Best so far: `20261216-202836-80fcbe2` — blend LGBM 50/50 with ridge on the same features

**Takeaway.** pure ridge: payout equal (+0.0002, t 0.13) but corr -0.005, sharpe -0.04, DD +40%. Trees add corr and stability; the blend is the robust choice.

<details><summary>Change (diff vs parent)</summary>

```diff
diff --git a/autoresearch/train.py b/autoresearch/train.py
index b54a45d..26bb7bd 100644
--- a/autoresearch/train.py
+++ b/autoresearch/train.py
@@ -37,7 +37,7 @@ PARAMS = {
 }
 
 
-LINEAR_WEIGHT = 0.5  # blend with a ridge model on the same features
+LINEAR_WEIGHT = 1.0  # blend with a ridge model on the same features
 
 
 def _lin_X(df: pd.DataFrame) -> np.ndarray:
```
</details>

---

## 008 · recency weighting, half-life ~2y — **KEEP**

`20261216-203031-2f0ef6d` · commit `2f0ef6d` on `autoresearch/dec16` · 2026-12-16T20:30:31

**Hypothesis / rationale.** Hypothesis: crypto regimes change fast (2020-21 bubble vs 2024-26 alt bleed); down-weighting old eras should track the current factor regime better: +corr/+mmc, risk of more variance.

**Result.**

| metric | this run | best so far | Δ |
|---|---:|---:|---:|
| payout_proxy_mean | 0.05418 | 0.05209 | +0.00209 |
| payout_proxy_sharpe | 1.13252 | 1.06693 | +0.06559 |
| corr_mean | 0.17902 | 0.17508 | +0.00394 |
| corr_sharpe | 1.53744 | 1.45164 | +0.08580 |
| mmc_mean | 0.09045 | 0.08668 | +0.00378 |
| mmc_sharpe | 1.05640 | 0.99447 | +0.06193 |
| max_drawdown | 1.29668 | 1.48883 | -0.19215 |
| payout_proxy_max_drawdown | 0.90505 | 0.96658 | -0.06152 |
| pct_pos_eras | 0.93409 | 0.92955 | +0.00455 |
| fit_predict_seconds | 29.60000 | 29.40000 | +0.20000 |
| Δ payout_proxy t-stat (22-era blocks) | +2.10 | | |

Best so far: `20261216-202836-80fcbe2` — blend LGBM 50/50 with ridge on the same features

**Takeaway.** recency half-life 520 eras: payout +0.0021 (t 2.10), better on every metric incl. sharpe (+0.07) and DD. Old regimes hurt; try shorter half-life.

<details><summary>Change (diff vs parent)</summary>

```diff
diff --git a/autoresearch/train.py b/autoresearch/train.py
index b54a45d..c855781 100644
--- a/autoresearch/train.py
+++ b/autoresearch/train.py
@@ -44,11 +44,18 @@ def _lin_X(df: pd.DataFrame) -> np.ndarray:
     return np.c_[df[FEATURES].fillna(0.5).to_numpy(dtype=float) - 0.5, np.ones(len(df))]
 
 
+HALF_LIFE_ERAS = 520  # ~2 years: exponential recency weighting of training eras
+
+
 def fit(train: pd.DataFrame):
-    ok = train[TARGET].notna()
-    gbm = lgb.LGBMRegressor(**PARAMS).fit(train.loc[ok, FEATURES], train.loc[ok, TARGET])
-    A, y = _lin_X(train[ok]), train.loc[ok, TARGET].to_numpy(dtype=float)
-    w = np.linalg.solve(A.T @ A + 1e3 * np.eye(A.shape[1]), A.T @ y)
+    train = train[train[TARGET].notna()]
+    eras = pd.Series(sorted(train[P.ERA].unique()))
+    age = pd.Series(np.arange(len(eras))[::-1], index=eras)  # in sampled eras
+    sw = 0.5 ** (train[P.ERA].map(age).to_numpy() * ERA_STRIDE / HALF_LIFE_ERAS)
+    gbm = lgb.LGBMRegressor(**PARAMS).fit(train[FEATURES], train[TARGET], sample_weight=sw)
+    A, y = _lin_X(train), train[TARGET].to_numpy(dtype=float)
+    Aw = A * sw[:, None]
+    w = np.linalg.solve(Aw.T @ A + 1e3 * np.eye(A.shape[1]), Aw.T @ y)
     return gbm, w
```
</details>

---

## 009 · recency half-life ~1y — **DISCARD**

`20261216-203118-132d8c2` · commit `132d8c2` on `autoresearch/dec16` · 2026-12-16T20:31:18

**Hypothesis / rationale.** Hypothesis: if regime tracking is the mechanism, a shorter half-life helps further until effective sample size bites.

**Result.**

| metric | this run | best so far | Δ |
|---|---:|---:|---:|
| payout_proxy_mean | 0.05438 | 0.05418 | +0.00020 |
| payout_proxy_sharpe | 1.17639 | 1.13252 | +0.04387 |
| corr_mean | 0.17726 | 0.17902 | -0.00177 |
| corr_sharpe | 1.60216 | 1.53744 | +0.06472 |
| mmc_mean | 0.09103 | 0.09045 | +0.00058 |
| mmc_sharpe | 1.09671 | 1.05640 | +0.04032 |
| max_drawdown | 1.12498 | 1.29668 | -0.17169 |
| payout_proxy_max_drawdown | 0.82434 | 0.90505 | -0.08071 |
| pct_pos_eras | 0.95000 | 0.93409 | +0.01591 |
| fit_predict_seconds | 29.20000 | 29.60000 | -0.40000 |
| Δ payout_proxy t-stat (22-era blocks) | +0.21 | | |

Best so far: `20261216-203031-2f0ef6d` — recency weighting, half-life ~2y

**Takeaway.** half-life 260: payout flat (+0.0002), sharpe +0.04, DD -13%, corr -0.002. Near-miss: below the keep bar. Plateau between 1-2y half-life; revisit if sharpe becomes the target.

<details><summary>Change (diff vs parent)</summary>

```diff
diff --git a/autoresearch/train.py b/autoresearch/train.py
index c855781..bd9a5c7 100644
--- a/autoresearch/train.py
+++ b/autoresearch/train.py
@@ -44,7 +44,7 @@ def _lin_X(df: pd.DataFrame) -> np.ndarray:
     return np.c_[df[FEATURES].fillna(0.5).to_numpy(dtype=float) - 0.5, np.ones(len(df))]
 
 
-HALF_LIFE_ERAS = 520  # ~2 years: exponential recency weighting of training eras
+HALF_LIFE_ERAS = 260  # ~1 year: exponential recency weighting of training eras
 
 
 def fit(train: pd.DataFrame):
```
</details>

---

## 010 · ridge: add 20d-60d trend features — **DISCARD**

`20261216-203210-7e87cfd` · commit `7e87cfd` on `autoresearch/dec16` · 2026-12-16T20:32:10

**Hypothesis / rationale.** Hypothesis: ridge can't form differences between bins the way trees can split jointly; explicit trend features (rising volatility, falling volume) give the linear member signal the trees already have, maybe +corr.

**Result.**

| metric | this run | best so far | Δ |
|---|---:|---:|---:|
| payout_proxy_mean | 0.05386 | 0.05418 | -0.00032 |
| payout_proxy_sharpe | 1.13268 | 1.13252 | +0.00016 |
| corr_mean | 0.17833 | 0.17902 | -0.00070 |
| corr_sharpe | 1.54421 | 1.53744 | +0.00677 |
| mmc_mean | 0.08989 | 0.09045 | -0.00056 |
| mmc_sharpe | 1.05555 | 1.05640 | -0.00084 |
| max_drawdown | 1.27683 | 1.29668 | -0.01985 |
| payout_proxy_max_drawdown | 0.89520 | 0.90505 | -0.00986 |
| pct_pos_eras | 0.93636 | 0.93409 | +0.00227 |
| fit_predict_seconds | 29.70000 | 29.60000 | +0.10000 |
| Δ payout_proxy t-stat (22-era blocks) | -1.96 | | |

Best so far: `20261216-203031-2f0ef6d` — recency weighting, half-life ~2y

**Takeaway.** 20d-60d trend features for ridge: no-op (-0.0003), as expected in hindsight: differences are linear combinations ridge already spans. Nonlinear interactions are the only feature-engineering angle for the linear member.

<details><summary>Change (diff vs parent)</summary>

```diff
diff --git a/autoresearch/train.py b/autoresearch/train.py
index c855781..426f48d 100644
--- a/autoresearch/train.py
+++ b/autoresearch/train.py
@@ -40,8 +40,14 @@ PARAMS = {
 LINEAR_WEIGHT = 0.5  # blend with a ridge model on the same features
 
 
+# trend features: 20d minus 60d bin of the same quantity (is volatility / volume / size rising?)
+TRENDS = ["volatility", "volume_avg", "market_cap_avg", "close_avg", "sharpe_ratio", "momentum"]
+
+
 def _lin_X(df: pd.DataFrame) -> np.ndarray:
-    return np.c_[df[FEATURES].fillna(0.5).to_numpy(dtype=float) - 0.5, np.ones(len(df))]
+    F = df[FEATURES].fillna(0.5)
+    tr = [F[f"feature_{t}_20d"] - F[f"feature_{t}_60d"] for t in TRENDS]
+    return np.c_[F.to_numpy(dtype=float) - 0.5, np.column_stack(tr), np.ones(len(df))]
 
 
 HALF_LIFE_ERAS = 520  # ~2 years: exponential recency weighting of training eras
```
</details>

---

## 011 · bag 5 LGBMs over weekday offsets (all eras used) — **DISCARD**

`20261216-203502-8c30381` · commit `8c30381` on `autoresearch/dec16` · 2026-12-16T20:35:02

**Hypothesis / rationale.** Hypothesis: each member keeps stride-5 regularization; averaging 5 members over disjoint eras lowers variance: expect +sharpe, +corr a bit, 5x LGBM time.

**Result.**

| metric | this run | best so far | Δ |
|---|---:|---:|---:|
| payout_proxy_mean | 0.05344 | 0.05418 | -0.00074 |
| payout_proxy_sharpe | 1.07476 | 1.13252 | -0.05776 |
| corr_mean | 0.17732 | 0.17902 | -0.00171 |
| corr_sharpe | 1.47717 | 1.53744 | -0.06027 |
| mmc_mean | 0.08914 | 0.09045 | -0.00131 |
| mmc_sharpe | 1.00234 | 1.05640 | -0.05406 |
| max_drawdown | 1.54371 | 1.29668 | +0.24703 |
| payout_proxy_max_drawdown | 1.02861 | 0.90505 | +0.12356 |
| pct_pos_eras | 0.93182 | 0.93409 | -0.00227 |
| fit_predict_seconds | 138.70000 | 29.60000 | +109.10000 |
| Δ payout_proxy t-stat (22-era blocks) | -0.86 | | |

Best so far: `20261216-203031-2f0ef6d` — recency weighting, half-life ~2y

**Takeaway.** 5-offset LGBM bagging: payout -0.0007, sharpe -0.06, 5x time. Averaging over offsets doesn't help, which suggests part of the stride-5 gain was the particular era subset (noise). Treat leaf-floor/stride effects as ±0.002 noise.

<details><summary>Change (diff vs parent)</summary>

```diff
diff --git a/autoresearch/train.py b/autoresearch/train.py
index c855781..34941b6 100644
--- a/autoresearch/train.py
+++ b/autoresearch/train.py
@@ -24,7 +24,8 @@ import prepare as P
 FEATURES = P.feature_set()
 TARGET = P.TARGET  # target_binned_return_20
 COLUMNS = FEATURES + [TARGET]
-ERA_STRIDE = 5
+ERA_STRIDE = 1
+BAGS = 5  # LGBM per weekday offset: each sees every 5th era (strong regularization), together all eras
 
 PARAMS = {
     "n_estimators": 1000,
@@ -50,18 +51,22 @@ HALF_LIFE_ERAS = 520  # ~2 years: exponential recency weighting of training eras
 def fit(train: pd.DataFrame):
     train = train[train[TARGET].notna()]
     eras = pd.Series(sorted(train[P.ERA].unique()))
-    age = pd.Series(np.arange(len(eras))[::-1], index=eras)  # in sampled eras
-    sw = 0.5 ** (train[P.ERA].map(age).to_numpy() * ERA_STRIDE / HALF_LIFE_ERAS)
-    gbm = lgb.LGBMRegressor(**PARAMS).fit(train[FEATURES], train[TARGET], sample_weight=sw)
+    age = pd.Series(np.arange(len(eras))[::-1], index=eras)
+    a = train[P.ERA].map(age).to_numpy()
+    sw = 0.5 ** (a / HALF_LIFE_ERAS)
+    gbms = []
+    for b in range(BAGS):
+        m = a % BAGS == b
+        gbms.append(lgb.LGBMRegressor(**PARAMS).fit(train.loc[m, FEATURES], train.loc[m, TARGET], sample_weight=sw[m]))
     A, y = _lin_X(train), train[TARGET].to_numpy(dtype=float)
     Aw = A * sw[:, None]
     w = np.linalg.solve(Aw.T @ A + 1e3 * np.eye(A.shape[1]), Aw.T @ y)
-    return gbm, w
+    return gbms, w
 
 
 def predict(model, X: pd.DataFrame) -> np.ndarray:
-    gbm, w = model
+    gbms, w = model
     era = X[P.ERA].to_numpy()
-    g = pd.Series(gbm.predict(X[FEATURES]), index=X.index).groupby(era).rank(pct=True)
+    g = pd.Series(np.mean([m.predict(X[FEATURES]) for m in gbms], axis=0), index=X.index).groupby(era).rank(pct=True)
     lin = pd.Series(_lin_X(X) @ w, index=X.index).groupby(era).rank(pct=True)
     return ((1 - LINEAR_WEIGHT) * g + LINEAR_WEIGHT * lin).to_numpy()
```
</details>

---

## 012 · shallower trees: depth 3 — **KEEP**

`20261216-203541-5e4e2ef` · commit `5e4e2ef` on `autoresearch/dec16` · 2026-12-16T20:35:41

**Hypothesis / rationale.** Hypothesis: the signal is a few broad factors plus simple interactions; depth-3 trees should match it with less overfit to regime-specific splits: +sharpe, corr flat.

**Result.**

| metric | this run | best so far | Δ |
|---|---:|---:|---:|
| payout_proxy_mean | 0.05469 | 0.05418 | +0.00051 |
| payout_proxy_sharpe | 1.15011 | 1.13252 | +0.01759 |
| corr_mean | 0.18060 | 0.17902 | +0.00157 |
| corr_sharpe | 1.55953 | 1.53744 | +0.02209 |
| mmc_mean | 0.09131 | 0.09045 | +0.00086 |
| mmc_sharpe | 1.07256 | 1.05640 | +0.01617 |
| max_drawdown | 1.36785 | 1.29668 | +0.07117 |
| payout_proxy_max_drawdown | 0.92780 | 0.90505 | +0.02275 |
| pct_pos_eras | 0.94091 | 0.93409 | +0.00682 |
| fit_predict_seconds | 16.60000 | 29.60000 | -13.00000 |
| Δ payout_proxy t-stat (22-era blocks) | +1.34 | | |

Best so far: `20261216-203031-2f0ef6d` — recency weighting, half-life ~2y

**Takeaway.** depth 3 / 7 leaves: payout +0.0005 (t 1.34), all metrics slightly up, 44% faster. Kept under the faster-at-equal-score clause. Shallow trees suffice for this factor-driven signal.

<details><summary>Change (diff vs parent)</summary>

```diff
diff --git a/autoresearch/train.py b/autoresearch/train.py
index c855781..f1756ca 100644
--- a/autoresearch/train.py
+++ b/autoresearch/train.py
@@ -29,8 +29,8 @@ ERA_STRIDE = 5
 PARAMS = {
     "n_estimators": 1000,
     "learning_rate": 0.01,
-    "max_depth": 5,
-    "num_leaves": 2**5 - 1,
+    "max_depth": 3,
+    "num_leaves": 2**3 - 1,
     "colsample_bytree": 0.5,
     "min_child_samples": 1000,
     "verbose": -1,
```
</details>

---

## 013 · 25% neutralize vs volatility + market cap — **DISCARD**

`20261216-203620-ed34d0e` · commit `ed34d0e` on `autoresearch/dec16` · 2026-12-16T20:36:20

**Hypothesis / rationale.** Hypothesis: the meta model already holds much of the size/vol factor (its corr is 0.125); removing a quarter of our exposure should cut corr but raise mmc. Uncertain which wins with mmc at 10x weight.

**Result.**

| metric | this run | best so far | Δ |
|---|---:|---:|---:|
| payout_proxy_mean | 0.04857 | 0.05469 | -0.00611 |
| payout_proxy_sharpe | 1.11344 | 1.15011 | -0.03666 |
| corr_mean | 0.16155 | 0.18060 | -0.01905 |
| corr_sharpe | 1.58632 | 1.55953 | +0.02679 |
| mmc_mean | 0.08099 | 0.09131 | -0.01033 |
| mmc_sharpe | 1.02963 | 1.07256 | -0.04294 |
| max_drawdown | 1.19737 | 1.36785 | -0.17048 |
| payout_proxy_max_drawdown | 0.81447 | 0.92780 | -0.11334 |
| pct_pos_eras | 0.94773 | 0.94091 | +0.00682 |
| fit_predict_seconds | 16.80000 | 16.60000 | +0.20000 |
| Δ payout_proxy t-stat (22-era blocks) | -3.39 | | |

Best so far: `20261216-203541-5e4e2ef` — shallower trees: depth 3

**Takeaway.** 25% neutralization vs vol/mcap: payout -0.0061 (t -3.39), mmc -0.010. Our MMC *is* the size/vol factor exposure the meta model under-weights; don't neutralize it. If anything, test more exposure.

<details><summary>Change (diff vs parent)</summary>

```diff
diff --git a/autoresearch/train.py b/autoresearch/train.py
index f1756ca..10b3e3f 100644
--- a/autoresearch/train.py
+++ b/autoresearch/train.py
@@ -18,6 +18,7 @@ Baseline: a LightGBM regressor on the 22 provided features, scored target.
 import lightgbm as lgb
 import numpy as np
 import pandas as pd
+from numerai_tools.scoring import neutralize
 
 import prepare as P
 
@@ -38,6 +39,8 @@ PARAMS = {
 
 
 LINEAR_WEIGHT = 0.5  # blend with a ridge model on the same features
+NEUTRAL = [f"feature_{t}_{h}" for t in ("volatility", "market_cap_avg") for h in ("20d", "60d")]
+NEUTRAL_PROPORTION = 0.25
 
 
 def _lin_X(df: pd.DataFrame) -> np.ndarray:
@@ -64,4 +67,8 @@ def predict(model, X: pd.DataFrame) -> np.ndarray:
     era = X[P.ERA].to_numpy()
     g = pd.Series(gbm.predict(X[FEATURES]), index=X.index).groupby(era).rank(pct=True)
     lin = pd.Series(_lin_X(X) @ w, index=X.index).groupby(era).rank(pct=True)
-    return ((1 - LINEAR_WEIGHT) * g + LINEAR_WEIGHT * lin).to_numpy()
+    blend = ((1 - LINEAR_WEIGHT) * g + LINEAR_WEIGHT * lin).to_frame("p")
+    # partial neutralization against the dominant factor features (size / volatility)
+    N = X[NEUTRAL].fillna(0.5).astype(float)
+    out = [neutralize(blend.loc[i], N.loc[i], NEUTRAL_PROPORTION)["p"] for i in blend.groupby(era).groups.values()]
+    return pd.concat(out).reindex(X.index).to_numpy()
```
</details>

---

## 014 · fit on sign(t)|t|^1.5 of the centered target — **DISCARD**

`20261216-203700-0bdb269` · commit `0bdb269` on `autoresearch/dec16` · 2026-12-16T20:37:00

**Hypothesis / rationale.** Hypothesis: numerai_corr raises the centered target to 1.5, weighting the 5% tail bins more; fitting that transform aligns the loss with the score: small +corr.

**Result.**

| metric | this run | best so far | Δ |
|---|---:|---:|---:|
| payout_proxy_mean | 0.05382 | 0.05469 | -0.00087 |
| payout_proxy_sharpe | 1.15613 | 1.15011 | +0.00602 |
| corr_mean | 0.17839 | 0.18060 | -0.00221 |
| corr_sharpe | 1.57486 | 1.55953 | +0.01532 |
| mmc_mean | 0.08980 | 0.09131 | -0.00151 |
| mmc_sharpe | 1.07674 | 1.07256 | +0.00418 |
| max_drawdown | 1.26427 | 1.36785 | -0.10358 |
| payout_proxy_max_drawdown | 0.87496 | 0.92780 | -0.05284 |
| pct_pos_eras | 0.94773 | 0.94091 | +0.00682 |
| fit_predict_seconds | 16.60000 | 16.60000 | +0.00000 |
| Δ payout_proxy t-stat (22-era blocks) | -2.34 | | |

Best so far: `20261216-203541-5e4e2ef` — shallower trees: depth 3

**Takeaway.** |t|^1.5 target transform: payout -0.0009 (t -2.34). Fitting the raw binned target is better; tails don't need extra weight in the loss.

<details><summary>Change (diff vs parent)</summary>

```diff
diff --git a/autoresearch/train.py b/autoresearch/train.py
index f1756ca..e0a0082 100644
--- a/autoresearch/train.py
+++ b/autoresearch/train.py
@@ -48,7 +48,9 @@ HALF_LIFE_ERAS = 520  # ~2 years: exponential recency weighting of training eras
 
 
 def fit(train: pd.DataFrame):
-    train = train[train[TARGET].notna()]
+    train = train[train[TARGET].notna()].copy()
+    c = train[TARGET] - 0.5  # numerai_corr scores against sign(t)|t|^1.5 of the centered target
+    train[TARGET] = np.sign(c) * np.abs(c) ** 1.5
     eras = pd.Series(sorted(train[P.ERA].unique()))
     age = pd.Series(np.arange(len(eras))[::-1], index=eras)  # in sampled eras
     sw = 0.5 ** (train[P.ERA].map(age).to_numpy() * ERA_STRIDE / HALF_LIFE_ERAS)
```
</details>

---

## 015 · quadratic ridge (squares + pairwise interactions) — **KEEP**

`20261216-203743-d8c14d2` · commit `d8c14d2` on `autoresearch/dec16` · 2026-12-16T20:37:43

**Hypothesis / rationale.** Hypothesis: the linear member can't express e.g. size x volatility; a quadratic ridge captures smooth interactions differently from trees, so the blend gets more diverse: +corr, +mmc.

**Result.**

| metric | this run | best so far | Δ |
|---|---:|---:|---:|
| payout_proxy_mean | 0.05591 | 0.05469 | +0.00123 |
| payout_proxy_sharpe | 1.16653 | 1.15011 | +0.01642 |
| corr_mean | 0.18124 | 0.18060 | +0.00064 |
| corr_sharpe | 1.58340 | 1.55953 | +0.02386 |
| mmc_mean | 0.09371 | 0.09131 | +0.00239 |
| mmc_sharpe | 1.09020 | 1.07256 | +0.01764 |
| max_drawdown | 1.17555 | 1.36785 | -0.19229 |
| payout_proxy_max_drawdown | 0.88432 | 0.92780 | -0.04348 |
| pct_pos_eras | 0.93864 | 0.94091 | -0.00227 |
| fit_predict_seconds | 19.40000 | 16.60000 | +2.80000 |
| Δ payout_proxy t-stat (22-era blocks) | +1.50 | | |

Best so far: `20261216-203541-5e4e2ef` — shallower trees: depth 3

**Takeaway.** quadratic ridge: payout +0.0012 (t 1.50), mmc +0.0024, DD -14%. Smooth interactions add diversity to the tree member. Alpha (1e3) is barely regularizing 275 terms; tune it next.

<details><summary>Change (diff vs parent)</summary>

```diff
diff --git a/autoresearch/train.py b/autoresearch/train.py
index f1756ca..4d52439 100644
--- a/autoresearch/train.py
+++ b/autoresearch/train.py
@@ -41,9 +41,12 @@ LINEAR_WEIGHT = 0.5  # blend with a ridge model on the same features
 
 
 def _lin_X(df: pd.DataFrame) -> np.ndarray:
-    return np.c_[df[FEATURES].fillna(0.5).to_numpy(dtype=float) - 0.5, np.ones(len(df))]
+    F = df[FEATURES].fillna(0.5).to_numpy(dtype=float) - 0.5
+    i, j = np.triu_indices(F.shape[1])  # squares + pairwise interactions: a quadratic ridge
+    return np.c_[F, F[:, i] * F[:, j], np.ones(len(df))]
 
 
+RIDGE_ALPHA = 1e3
 HALF_LIFE_ERAS = 520  # ~2 years: exponential recency weighting of training eras
 
 
@@ -55,7 +58,7 @@ def fit(train: pd.DataFrame):
     gbm = lgb.LGBMRegressor(**PARAMS).fit(train[FEATURES], train[TARGET], sample_weight=sw)
     A, y = _lin_X(train), train[TARGET].to_numpy(dtype=float)
     Aw = A * sw[:, None]
-    w = np.linalg.solve(Aw.T @ A + 1e3 * np.eye(A.shape[1]), Aw.T @ y)
+    w = np.linalg.solve(Aw.T @ A + RIDGE_ALPHA * np.eye(A.shape[1]), Aw.T @ y)
     return gbm, w
```
</details>

---

## 016 · ridge alpha 3e4 — **DISCARD**

`20261216-203824-ef1629b` · commit `ef1629b` on `autoresearch/dec16` · 2026-12-16T20:38:24

**Hypothesis / rationale.** Hypothesis: with 275 quadratic terms and ~100k weighted rows, stronger shrinkage should reduce variance of interaction weights: +sharpe.

**Result.**

| metric | this run | best so far | Δ |
|---|---:|---:|---:|
| payout_proxy_mean | 0.04465 | 0.05591 | -0.01126 |
| payout_proxy_sharpe | 0.78155 | 1.16653 | -0.38498 |
| corr_mean | 0.13106 | 0.18124 | -0.05018 |
| corr_sharpe | 1.03510 | 1.58340 | -0.54829 |
| mmc_mean | 0.07620 | 0.09371 | -0.01750 |
| mmc_sharpe | 0.74409 | 1.09020 | -0.34611 |
| max_drawdown | 3.13305 | 1.17555 | +1.95750 |
| payout_proxy_max_drawdown | 1.92003 | 0.88432 | +1.03570 |
| pct_pos_eras | 0.85227 | 0.93864 | -0.08636 |
| fit_predict_seconds | 20.40000 | 19.40000 | +1.00000 |
| Δ payout_proxy t-stat (22-era blocks) | -2.35 | | |

Best so far: `20261216-203743-d8c14d2` — quadratic ridge (squares + pairwise interactions)

**Takeaway.** ridge alpha 3e4: payout -0.011, corr -0.05. Way over-shrunk: features are ±0.5 (products ±0.25) and recency weights shrink the effective N, so 1e3 was already substantial. Try lower.

<details><summary>Change (diff vs parent)</summary>

```diff
diff --git a/autoresearch/train.py b/autoresearch/train.py
index 4d52439..2f53fbc 100644
--- a/autoresearch/train.py
+++ b/autoresearch/train.py
@@ -46,7 +46,7 @@ def _lin_X(df: pd.DataFrame) -> np.ndarray:
     return np.c_[F, F[:, i] * F[:, j], np.ones(len(df))]
 
 
-RIDGE_ALPHA = 1e3
+RIDGE_ALPHA = 3e4
 HALF_LIFE_ERAS = 520  # ~2 years: exponential recency weighting of training eras
```
</details>

---

## 017 · ridge alpha 30 — **DISCARD**

`20261216-203905-b1715e4` · commit `b1715e4` on `autoresearch/dec16` · 2026-12-16T20:39:05

**Hypothesis / rationale.** Hypothesis: alpha 1e3 may already be shrinking the main factor weights (3e4 was catastrophic); less shrinkage should give a slightly sharper factor estimate.

**Result.**

| metric | this run | best so far | Δ |
|---|---:|---:|---:|
| payout_proxy_mean | 0.05240 | 0.05591 | -0.00351 |
| payout_proxy_sharpe | 1.15844 | 1.16653 | -0.00810 |
| corr_mean | 0.17551 | 0.18124 | -0.00573 |
| corr_sharpe | 1.61859 | 1.58340 | +0.03520 |
| mmc_mean | 0.08725 | 0.09371 | -0.00646 |
| mmc_sharpe | 1.07346 | 1.09020 | -0.01674 |
| max_drawdown | 0.85630 | 1.17555 | -0.31925 |
| payout_proxy_max_drawdown | 0.68419 | 0.88432 | -0.20013 |
| pct_pos_eras | 0.94091 | 0.93864 | +0.00227 |
| fit_predict_seconds | 19.20000 | 19.40000 | -0.20000 |
| Δ payout_proxy t-stat (22-era blocks) | -2.51 | | |

Best so far: `20261216-203743-d8c14d2` — quadratic ridge (squares + pairwise interactions)

**Takeaway.** ridge alpha 30: payout -0.0035 (t -2.51) but DD -27%, sharpe flat. Alpha curve 30/1e3/3e4 -> 0.0524/0.0559/0.0447; 1e3 stays. Shrinkage tilts the ridge toward the main factor terms.

<details><summary>Change (diff vs parent)</summary>

```diff
diff --git a/autoresearch/train.py b/autoresearch/train.py
index 4d52439..4ad3801 100644
--- a/autoresearch/train.py
+++ b/autoresearch/train.py
@@ -46,7 +46,7 @@ def _lin_X(df: pd.DataFrame) -> np.ndarray:
     return np.c_[F, F[:, i] * F[:, j], np.ones(len(df))]
 
 
-RIDGE_ALPHA = 1e3
+RIDGE_ALPHA = 30.0
 HALF_LIFE_ERAS = 520  # ~2 years: exponential recency weighting of training eras
```
</details>

---

## 018 · blend weight 0.7 on the quadratic ridge — **DISCARD**

`20261216-203949-372add9` · commit `372add9` on `autoresearch/dec16` · 2026-12-16T20:39:49

**Hypothesis / rationale.** Hypothesis: the quadratic ridge now carries the interactions too; giving it more weight could add mmc, with corr kept by the trees.

**Result.**

| metric | this run | best so far | Δ |
|---|---:|---:|---:|
| payout_proxy_mean | 0.05652 | 0.05591 | +0.00061 |
| payout_proxy_sharpe | 1.15598 | 1.16653 | -0.01056 |
| corr_mean | 0.18041 | 0.18124 | -0.00082 |
| corr_sharpe | 1.56021 | 1.58340 | -0.02319 |
| mmc_mean | 0.09500 | 0.09371 | +0.00130 |
| mmc_sharpe | 1.08322 | 1.09020 | -0.00698 |
| max_drawdown | 1.21182 | 1.17555 | +0.03627 |
| payout_proxy_max_drawdown | 0.93283 | 0.88432 | +0.04851 |
| pct_pos_eras | 0.93636 | 0.93864 | -0.00227 |
| fit_predict_seconds | 20.20000 | 19.40000 | +0.80000 |
| Δ payout_proxy t-stat (22-era blocks) | +1.18 | | |

Best so far: `20261216-203743-d8c14d2` — quadratic ridge (squares + pairwise interactions)

**Takeaway.** linear weight 0.7: payout +0.0006 (t 1.18), sharpe -0.01. Flat between 0.5 and 0.7; 0.5 stays.

<details><summary>Change (diff vs parent)</summary>

```diff
diff --git a/autoresearch/train.py b/autoresearch/train.py
index 4d52439..f0a461d 100644
--- a/autoresearch/train.py
+++ b/autoresearch/train.py
@@ -37,7 +37,7 @@ PARAMS = {
 }
 
 
-LINEAR_WEIGHT = 0.5  # blend with a ridge model on the same features
+LINEAR_WEIGHT = 0.7  # blend with a ridge model on the same features
 
 
 def _lin_X(df: pd.DataFrame) -> np.ndarray:
```
</details>

---

## 019 · depth-3 LGBM: 2000 trees — **DISCARD**

`20261216-204044-333027a` · commit `333027a` on `autoresearch/dec16` · 2026-12-16T20:40:44

**Hypothesis / rationale.** Hypothesis: shallow trees at lr 0.01 may be underfit at 1000 rounds; doubling should add a little corr.

**Result.**

| metric | this run | best so far | Δ |
|---|---:|---:|---:|
| payout_proxy_mean | 0.05561 | 0.05591 | -0.00030 |
| payout_proxy_sharpe | 1.15940 | 1.16653 | -0.00713 |
| corr_mean | 0.18015 | 0.18124 | -0.00108 |
| corr_sharpe | 1.57582 | 1.58340 | -0.00758 |
| mmc_mean | 0.09321 | 0.09371 | -0.00049 |
| mmc_sharpe | 1.08359 | 1.09020 | -0.00661 |
| max_drawdown | 1.11606 | 1.17555 | -0.05950 |
| payout_proxy_max_drawdown | 0.85972 | 0.88432 | -0.02460 |
| pct_pos_eras | 0.94091 | 0.93864 | +0.00227 |
| fit_predict_seconds | 33.90000 | 19.40000 | +14.50000 |
| Δ payout_proxy t-stat (22-era blocks) | -1.29 | | |

Best so far: `20261216-203743-d8c14d2` — quadratic ridge (squares + pairwise interactions)

**Takeaway.** 2000 trees at depth 3: payout -0.0003, 2x time. 1000 rounds is enough.

<details><summary>Change (diff vs parent)</summary>

```diff
diff --git a/autoresearch/train.py b/autoresearch/train.py
index 4d52439..f8830a5 100644
--- a/autoresearch/train.py
+++ b/autoresearch/train.py
@@ -27,7 +27,7 @@ COLUMNS = FEATURES + [TARGET]
 ERA_STRIDE = 5
 
 PARAMS = {
-    "n_estimators": 1000,
+    "n_estimators": 2000,
     "learning_rate": 0.01,
     "max_depth": 3,
     "num_leaves": 2**3 - 1,
```
</details>
