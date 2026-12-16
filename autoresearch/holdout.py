"""
HUMAN-ONLY — the research agent must NOT run or read the output of this file.

Scores the current train.py on the hidden holdout eras (the most recent ~30% of the
scored meta-model eras), with the same walk-forward procedure as run.py. Use it
sparingly — e.g. once per research session on the best commit — so the holdout stays
a trustworthy estimate of live performance.

    ./uvr holdout.py            # appends a row to holdout.tsv
"""

import subprocess
from pathlib import Path

from run import run_experiment

LOG = Path(__file__).parent / "holdout.tsv"
KEYS = ["payout_proxy_mean", "payout_proxy_sharpe", "corr_mean", "corr_sharpe",
        "mmc_mean", "mmc_sharpe", "max_drawdown"]


def main() -> None:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, check=False, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "train.py"],
                           capture_output=True, check=False, text=True).stdout.strip()
    m, _ = run_experiment(part="holdout")
    for k, v in m.items():
        print(f"{k}: {v}")
    header = "commit\t" + "\t".join(KEYS) + "\n"
    if not LOG.exists():
        LOG.write_text(header)
    with LOG.open("a") as f:
        f.write(f"{commit}{'+dirty' if dirty else ''}\t" +
                "\t".join(f"{m.get(k, float('nan')):.6f}" for k in KEYS) + "\n")


if __name__ == "__main__":
    main()
