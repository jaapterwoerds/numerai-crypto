"""
HUMAN-ONLY — live submission with a pretrained model.

Two steps:

    ./uvr predict_live.py --train          # download the latest train.parquet (to data/latest/),
                                           # refit current train.py on ALL of it; save to models/live/
                                           # (commit it to make it the live model)
    ./uvr predict_live.py [--upload]       # download the current live universe, predict with
                                           # the latest committed model,
                                           # write data/live_predictions.csv

The predict step never trains. It uses the latest *committed* models/live/ (read from
git HEAD, not the working copy) and the train.py snapshot saved with it, so neither
research edits to train.py nor an uncommitted --train affect live predictions until
you commit models/live/. Needs only git and the network, so it runs in CI
(.github/workflows/submit.yml).

The research backtest refits every prepare.REFIT_ERAS eras (~quarterly), so refresh the
live model at least that often to match what was measured.

--upload needs NUMERAI_PUBLIC_ID, NUMERAI_SECRET_KEY and NUMERAI_MODEL_ID (a Crypto model).
"""

import argparse
import hashlib
import importlib.util
import json
import os
import pickle
import shutil
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

import prepare as P

HERE = Path(__file__).parent
MODEL_DIR = HERE / "models" / "live"
MODEL_PKL = MODEL_DIR / "model.pkl"
MODEL_SRC = MODEL_DIR / "train.py"
META = MODEL_DIR / "meta.json"
LATEST = P.DATA_DIR / "latest"  # fresh training data for the live model; research data stays frozen


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=HERE, capture_output=True, check=False, text=True).stdout.strip()


def train() -> None:
    import lightgbm

    import train as tr

    P.download([P.TRAIN_FILE], force=True, data_dir=LATEST)
    data = P.load_all(tr.COLUMNS, path=LATEST / P.TRAIN_FILE)
    # the download is already point-in-time: targets only where resolved by the live date
    full = P.stride(data, tr.ERA_STRIDE).reset_index(drop=True)
    last_era = str(data[P.ERA].max())
    print(f"fitting on {full[P.ERA].nunique()} eras, {len(full)} rows (last era {last_era})")
    model = tr.fit(full)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with MODEL_PKL.open("wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    shutil.copyfile(HERE / "train.py", MODEL_SRC)
    dirty = bool(_git("status", "--porcelain", "train.py"))
    meta = {
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": _git("rev-parse", "--short", "HEAD") + ("+dirty" if dirty else ""),
        "train_py_sha256": _sha(MODEL_SRC),
        "model_sha256": _sha(MODEL_PKL),
        "data_version": P.DATA_VERSION,
        "last_train_era": last_era,
        "last_target_era": str(data.loc[data[P.TARGET].notna(), P.ERA].max()),
        "n_eras": int(full[P.ERA].nunique()),
        "n_rows": len(full),
        "lightgbm": lightgbm.__version__,
        "pandas": pd.__version__,
    }
    META.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"saved {MODEL_PKL.relative_to(HERE)} ({MODEL_PKL.stat().st_size / 1e6:.1f} MB)")
    print(json.dumps(meta, indent=2))


def _committed(name: str) -> bytes:
    """Contents of models/live/<name> as of the latest commit (HEAD), ignoring the working copy."""
    rel = MODEL_DIR.relative_to(HERE) / name
    r = subprocess.run(["git", "show", f"HEAD:./{rel.as_posix()}"], cwd=HERE, capture_output=True, check=False)
    if r.returncode != 0:
        raise SystemExit(f"no committed {rel}; run `predict_live.py --train` and commit models/live/")
    return r.stdout


def _load_snapshot():
    """Load the committed live model and import the train.py snapshot that produced it.

    Reads models/live/ from HEAD, not from disk, so an uncommitted `--train` never
    reaches live predictions until it is committed.
    """
    files = {name: _committed(name) for name in ("meta.json", "train.py", "model.pkl")}
    meta = json.loads(files["meta.json"])
    for name, key in [("train.py", "train_py_sha256"), ("model.pkl", "model_sha256")]:
        if hashlib.sha256(files[name]).hexdigest() != meta[key]:
            raise SystemExit(f"committed {name} does not match meta.json; re-run --train and commit")
    if _git("status", "--porcelain", str(MODEL_DIR.relative_to(HERE))):
        print("note: models/live/ has uncommitted changes; using the committed model")

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "train.py"
        src.write_bytes(files["train.py"])
        spec = importlib.util.spec_from_file_location("live_train", src)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    model = pickle.loads(files["model.pkl"])
    meta["model_commit"] = _git("log", "-1", "--format=%h", "--", str(MODEL_DIR.relative_to(HERE)))
    return mod, model, meta


def _open_crypto_round(napi):
    """Return the newest currently-open Crypto round, using the tournament round API."""
    rounds = napi.list_rounds(status="open", limit=10)
    return max(rounds, key=lambda rnd: rnd["number"]) if rounds else None


def _has_submission_for_round(napi, model_id: str, round_number: int) -> bool:
    """Check selected Crypto submissions, retrying reversed API keys if necessary.

    Numerai's API reports swapped public/secret IDs as an invalid session.
    The fallback is safe: it only retries a read-only GraphQL query and keeps
    the working token on this client for the subsequent upload.
    """
    query = """
    query($modelId: String) {
      model(modelId: $modelId) {
        submissions {
          selected
          round {
            tournament
            number
          }
        }
      }
    }
    """
    variables = {"modelId": model_id}
    try:
        result = napi.raw_query(query, variables, authorization=True)
    except ValueError as exc:
        if "session is invalid or has expired" not in str(exc).lower():
            raise
        public_id, secret_key = napi.token or (None, None)
        if not public_id or not secret_key:
            raise
        # A reversed pair is a common cause of Numerai's "invalid session".
        napi.token = (secret_key, public_id)
        try:
            result = napi.raw_query(query, variables, authorization=True)
            print("Numerai authentication succeeded with reversed API-key order.")
        except Exception:
            napi.token = (public_id, secret_key)
            raise
    model = result["data"]["model"]
    if model is None:
        raise ValueError(f"Numerai model {model_id} was not found or is not accessible.")
    return any(
        submission["selected"]
        and submission["round"]["tournament"] == 12
        and submission["round"]["number"] == round_number
        for submission in model["submissions"]
    )

def predict(upload: bool) -> None:
    import numerapi

    napi = numerapi.CryptoAPI(os.environ.get("NUMERAI_PUBLIC_ID"), os.environ.get("NUMERAI_SECRET_KEY"))
    model_id = os.environ.get("NUMERAI_MODEL_ID")
    round_number = None
    if upload:
        if not model_id:
            raise SystemExit("NUMERAI_MODEL_ID is required for uploads")
        open_round = _open_crypto_round(napi)
        if open_round is None:
            print("no Crypto round is open right now; nothing to submit")
            return
        round_number = open_round["number"]
        if _has_submission_for_round(napi, model_id, round_number):
            print(f"Crypto round {round_number} already has a selected submission; skipping duplicate")
            return

    P.download(["live.parquet"], force=True)  # always the current round
    P.download([P.TRAIN_FILE])                # train.py snapshot reads the feature list at import
    mod, model, meta = _load_snapshot()
    print(f"model: committed in {meta['model_commit']} (trained from {meta['commit']}), trained {meta['trained_at']}, "
          f"data through {meta['last_train_era']}")

    targets = set(P.all_targets())
    feat_cols = [c for c in mod.COLUMNS if c not in targets]
    live = P.read(P.DATA_DIR / "live.parquet")[[*P.ID_COLS, *feat_cols]].reset_index(drop=True)
    preds = np.asarray(mod.predict(model, live), dtype=float).ravel()
    if len(preds) != len(live) or not np.isfinite(preds).all():
        raise SystemExit("predictions are missing or non-finite")
    if live[P.SYMBOL].duplicated().any():
        raise SystemExit("duplicate symbols in the live universe")
    out = pd.DataFrame({P.SYMBOL: live[P.SYMBOL], "signal": pd.Series(preds).rank(pct=True)})
    path = P.DATA_DIR / "live_predictions.csv"
    out.to_csv(path, index=False)
    print(f"wrote {len(out)} predictions for {live[P.ERA].iloc[0]} to {path}")

    if upload:
        # Recheck immediately before upload: the round may have closed while predictions ran.
        open_round = _open_crypto_round(napi)
        if open_round is None or open_round["number"] != round_number:
            print(f"Crypto round {round_number} is no longer open; skipping upload")
            return
        if _has_submission_for_round(napi, model_id, round_number):
            print(f"Crypto round {round_number} already has a selected submission; skipping duplicate")
            return
        print("uploaded:", napi.upload_predictions(str(path), model_id=model_id))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true", help="refit on the latest data and save models/live/")
    ap.add_argument("--upload", action="store_true", help="upload predictions to Numerai")
    args = ap.parse_args()
    if args.train:
        train()
    else:
        predict(args.upload)


if __name__ == "__main__":
    main()
