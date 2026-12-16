# Numerai Crypto autoresearch harness

An autonomous research loop for the Numerai Crypto model, modeled on Karpathy's
[autoresearch](https://github.com/karpathy/autoresearch) (same harness as numerai-classic).
A coding agent edits `train.py`, runs a fixed-budget walk-forward experiment, keeps changes that
improve the payout proxy (0.05·CORR + 0.5·MMC vs. Numerai's historical Crypto Meta Model),
reverts those that don't, and documents every run — including discarded ones — in `experiments/`.

```
prepare.py      fixed   data download, dev/holdout split, point-in-time loading, scoring (numerai-tools)
run.py          fixed   one walk-forward experiment -> metrics block + run record in experiments/runs/
record.py       fixed   log keep/discard decision -> results.tsv + JOURNAL.md, git commit
train.py        agent   the model
program.md      human   instructions for the agent: edit this to steer research
holdout.py      human   score current train.py on hidden recent eras
predict_live.py human   --train: refit on the latest data -> models/live/; else predict live round with it
uvr             wrapper `uv run` + libomp for LightGBM on macOS
```

## How evaluation works
Numerai Crypto ships one `train.parquet` (weekday eras since 2020, ~300 coins, 22 binned features,
targets `target_binned_return_20` (scored) and `_60`). The eras that have a historical meta model
(2024-05 onward) are split into **dev** (first ~70%, minus a 22-era embargo) and **holdout** (last 30%).
Both are scored walk-forward: every 65 eras (~quarterly) `fit()` gets all earlier eras with targets
masked to what had resolved by then (`target_*_N` resolves N+2 eras later), the same as a live download.

## Quick start
```bash
cd autoresearch
./uvr prepare.py                 # downloads ~5 MB of crypto v2.0 data, writes data/split.json
./uvr run.py > run.log 2>&1      # baseline sanity check (~1 min)
claude                           # then: "Read program.md and kick off a new experiment run"
```
`./uvr x.py` and `python x.py` inside `nix develop` (from the repo root's `flake.nix`, built
with uv2nix from the same `uv.lock`) are interchangeable.

## After a session
```bash
git log --oneline autoresearch/<tag>   # the kept improvements
cat experiments/LEARNINGS.md            # agent's distilled findings
less experiments/JOURNAL.md             # every experiment: hypothesis, result, takeaway, diff
column -t -s$'\t' experiments/results.tsv  # one line per experiment
./uvr holdout.py                        # unbiased check on held-out recent eras
./uvr predict_live.py --train           # promote: refit current train.py on fresh data -> models/live/ (commit it)
./uvr predict_live.py                   # live predictions with the saved model -> data/live_predictions.csv
```
Only promote a commit if it also beats the baseline on the holdout. The live submission
(`.github/workflows/submit.yml`, daily, `nix run . -- --upload`) only predicts with the
committed `models/live/` model; it never trains. Each time you look at the holdout you use
some of it up, so check it rarely. (`holdout.tsv` stays untracked and outside `experiments/`.)

`prepare.py` keeps the research data frozen (re-download with `--refresh`, which changes the data
under earlier results). `predict_live.py --train` always fetches fresh data into `data/latest/`.

## Experiment documentation (`experiments/`, tracked in git)
| path | written by | content |
|---|---|---|
| `runs/<run_id>/` | `run.py`, automatically | `metrics.json` (metrics, commit, hypothesis, decision), `train.py` snapshot, `diff.patch`, `per_era.csv` |
| `results.tsv` | `record.py` | one row per experiment |
| `JOURNAL.md` | `record.py` | narrative entry per experiment: hypothesis (from the commit body), metrics vs. best, takeaway, diff |
| `LEARNINGS.md` | agent, every ~10 runs | distilled summary: best config, what works, what doesn't |

Any experiment can be reproduced, even a discarded one:
`cp experiments/runs/<run_id>/train.py train.py && ./uvr run.py`.
