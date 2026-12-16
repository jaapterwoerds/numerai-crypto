"""
FIXED HARNESS — the research agent must NOT edit this file.

Documents the decision for the latest (or a given) run and commits the record.

    ./uvr record.py --status keep|discard|crash --takeaway "what we learned"
    ./uvr record.py --compare          # print deltas vs. current best, record nothing

Writes:
  experiments/runs/<run_id>/metrics.json   decision + takeaway filled in
  experiments/results.tsv                  one row per experiment (machine-readable)
  experiments/JOURNAL.md                   narrative entry: hypothesis, change, results, takeaway
and `git commit`s experiments/ so discarded ideas stay documented after `git reset`.

Order in the loop: run -> decide -> (discard: git reset --hard HEAD~1) -> record.py
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).parent
EXP = HERE / "experiments"
RUNS = EXP / "runs"
TSV = EXP / "results.tsv"
JOURNAL = EXP / "JOURNAL.md"
METRICS = ["payout_proxy_mean", "payout_proxy_sharpe", "corr_mean", "corr_sharpe", "mmc_mean",
           "mmc_sharpe", "max_drawdown", "fit_predict_seconds"]
COLS = ["run_id", "commit", *METRICS, "status", "title"]
SHOW = ["payout_proxy_mean", "payout_proxy_sharpe", "corr_mean", "corr_sharpe", "mmc_mean", "mmc_sharpe",
        "max_drawdown", "payout_proxy_max_drawdown", "pct_pos_eras", "fit_predict_seconds"]
BLOCK = 22  # eras per independent block (20D2L target horizon)
RANK_BY = "payout_proxy_mean"  # 0.05 * CORR + 0.5 * MMC, what Crypto pays (see prepare.score)


def _migrate_tsv() -> None:
    """Rewrite results.tsv under the current COLS header (new metric columns left empty)."""
    if not TSV.exists():
        return
    with TSV.open() as f:
        header = f.readline().rstrip("\n").split("\t")
    if header == COLS:
        return
    rows = _rows()
    with TSV.open("w", newline="") as f:
        w = csv.DictWriter(f, COLS, delimiter="\t", lineterminator="\n", restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _rows() -> list[dict]:
    if not TSV.exists():
        return []
    with TSV.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def best() -> dict | None:
    kept = [r for r in _rows() if r["status"] == "keep"]
    ranked = [r for r in kept if r.get(RANK_BY)]
    if ranked:  # runs scored before the neutral metrics existed can't compete on RANK_BY
        return max(ranked, key=lambda r: float(r[RANK_BY]))
    return max(kept, key=lambda r: float(r["corr_mean"])) if kept else None


def latest_unrecorded() -> Path:
    for d in sorted(RUNS.iterdir(), reverse=True):
        if json.loads((d / "metrics.json").read_text())["decision"] is None:
            return d
    raise SystemExit("no unrecorded run found in experiments/runs/")


def _load(run_id: str) -> dict:
    return json.loads((RUNS / run_id / "metrics.json").read_text())


def compare(rec: dict) -> str:
    b = best()
    m = rec["metrics"]
    bm = _load(b["run_id"])["metrics"] if b else {}
    lines = ["| metric | this run | best so far | Δ |", "|---|---:|---:|---:|"]
    for k in SHOW:
        if k not in m:
            continue
        if k in bm:
            lines.append(f"| {k} | {m[k]:.5f} | {bm[k]:.5f} | {m[k] - bm[k]:+.5f} |")
        else:
            lines.append(f"| {k} | {m[k]:.5f} | – | – |")
    if b:
        t = paired_t(rec["run_id"], b["run_id"])
        if t is not None:
            lines.append(f"| Δ payout_proxy t-stat ({BLOCK}-era blocks) | {t:+.2f} | | |")
        lines.append(f"\nBest so far: `{b['run_id']}` — {b['title']}")
    return "\n".join(lines)


def paired_t(run_id: str, best_id: str) -> float | None:
    """t-stat of the per-era payout_proxy difference vs best, on non-overlapping BLOCK-era means
    (targets overlap ~22 eras, so per-era t-stats would be wildly overconfident)."""
    import pandas as pd

    a, b = (RUNS / r / "per_era.csv" for r in (run_id, best_id))
    if run_id == best_id or not a.exists() or not b.exists():
        return None
    d = (pd.read_csv(a, index_col=0)["payout_proxy"] - pd.read_csv(b, index_col=0)["payout_proxy"]).dropna()
    blocks = d.groupby(pd.RangeIndex(len(d)) // BLOCK).mean()
    if len(blocks) < 3 or blocks.std() == 0:
        return None
    return float(blocks.mean() / (blocks.std() / len(blocks) ** 0.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", help="defaults to the latest unrecorded run")
    ap.add_argument("--status", choices=["keep", "discard", "crash"])
    ap.add_argument("--takeaway", default="", help="1-3 sentences: what did we learn?")
    ap.add_argument("--compare", action="store_true", help="only print comparison vs best")
    ap.add_argument("--no-commit", action="store_true")
    a = ap.parse_args()

    d = RUNS / a.run_id if a.run_id else latest_unrecorded()
    rec = json.loads((d / "metrics.json").read_text())
    if a.compare:
        print(f"run {rec['run_id']}: {rec['title']}\n\n{compare(rec)}")
        return
    if not a.status:
        ap.error("--status is required unless --compare")
    if rec["decision"] is not None:
        raise SystemExit(f"{rec['run_id']} already recorded as {rec['decision']}")

    table = compare(rec) if rec["metrics"] else f"```\n{(rec.get('error') or '')[-1500:]}\n```"
    rec["decision"], rec["takeaway"] = a.status, a.takeaway
    (d / "metrics.json").write_text(json.dumps(rec, indent=2))

    # results.tsv
    _migrate_tsv()
    new = not TSV.exists()
    with TSV.open("a", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        if new:
            w.writerow(COLS)
        m = rec["metrics"]
        w.writerow([rec["run_id"], rec["commit"],
                     *(f"{m[k]:.6f}" if k in m else "" for k in METRICS),
                     a.status, rec["title"].replace("\t", " ")])

    # JOURNAL.md
    n = len(_rows())
    if not JOURNAL.exists():
        JOURNAL.write_text("# Experiment journal\n\nOne entry per experiment, newest last. "
                           "Code for every run: `experiments/runs/<run_id>/` "
                           "(train.py, diff.patch, per_era.csv, metrics.json).\n")
    diff = (d / "diff.patch").read_text().strip()
    diff_lines = diff.splitlines()
    if len(diff_lines) > 80:
        diff = "\n".join(diff_lines[:80]) + f"\n... ({len(diff_lines) - 80} more lines in diff.patch)"
    entry = f"""
---

## {n:03d} · {rec['title']} — **{a.status.upper()}**

`{rec['run_id']}` · commit `{rec['commit']}` on `{rec['branch']}` · {rec['timestamp']}

**Hypothesis / rationale.** {rec['message'] or '_(not given in commit message)_'}

**Result.**

{table}

**Takeaway.** {a.takeaway or '_(none)_'}

<details><summary>Change (diff vs parent)</summary>

```diff
{diff or '(no change to train.py)'}
```
</details>
"""
    with JOURNAL.open("a") as f:
        f.write(entry)
    print(f"recorded {rec['run_id']} as {a.status} (experiment #{n})")

    if not a.no_commit:
        subprocess.run(["git", "add", "experiments"], cwd=HERE, check=True)
        subprocess.run(["git", "commit", "-q", "-m", f"exp {n:03d} [{a.status}]: {rec['title']}",
                        "--", "experiments"], cwd=HERE, check=True)


if __name__ == "__main__":
    main()
