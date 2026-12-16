# numerai-crypto
[![Build](https://github.com/jaapterwoerds/numerai-crypto/actions/workflows/main.yml/badge.svg)](https://github.com/jaapterwoerds/numerai-crypto/actions/workflows/main.yml)
[![Submit](https://github.com/jaapterwoerds/numerai-crypto/actions/workflows/submit.yml/badge.svg)](https://github.com/jaapterwoerds/numerai-crypto/actions/workflows/submit.yml)

A [Numerai Crypto](https://docs.numer.ai/numerai-crypto) model (data `crypto/v2.0`), built with the
same setup as numerai-classic. The Python project lives in [`autoresearch/`](autoresearch/README.md)
(managed with [uv](https://docs.astral.sh/uv/): `pyproject.toml` + `uv.lock`) and is packaged
with [uv2nix](https://github.com/pyproject-nix/uv2nix) in `flake.nix`. Only nix is needed.

## Live submission
The `Submit` workflow runs daily, skips when no Crypto round is open, and predicts the current
universe with the model committed in `autoresearch/models/live/`. It never trains. Same thing locally:

```bash
nix run .                 # predict with the committed model -> autoresearch/data/live_predictions.csv
nix run . -- --upload     # also upload; needs NUMERAI_PUBLIC_ID, NUMERAI_SECRET_KEY, NUMERAI_MODEL_ID
```

Repository settings used by the workflow: variable `MODEL_ID` (a Crypto model's id), secrets
`NUMERAI_PUBLIC_ID` and `NUMERAI_SECRET_KEY`.

The research backtest refits quarterly, so re-run `predict_live.py --train` and commit
`models/live/` at least every ~3 months to keep live in line with what was measured.

## Development
```bash
nix develop               # python with all dependencies (built by uv2nix) + uv + ruff
cd autoresearch
python prepare.py         # download data, write the dev/holdout split
python run.py             # one research experiment (walk-forward backtest)
python predict_live.py --train   # refit the current train.py on the latest data -> models/live/; commit to go live
ruff check                # lint (config in pyproject.toml; snapshots are excluded)
nix flake check           # what CI runs: build the env, check the binary wheels load, ruff
```

Changing dependencies: edit `autoresearch/pyproject.toml`, run `uv lock` inside `nix develop`,
and commit `uv.lock`. The nix environment follows the lock automatically.
