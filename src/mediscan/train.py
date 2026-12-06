"""Cross-validate the baseline models on the deduplicated data.

    PYTHONPATH=src python -m mediscan.train --models all

Protocol (see plan.md, Phase 3): no fixed holdout; RepeatedStratifiedKFold on the unique rows.
Each repeat pools its out-of-fold predictions over all rows; mean/std are across repeats.
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import log_loss, top_k_accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import LabelEncoder

from mediscan import data
from mediscan.models import DEFAULT_MODELS, get_model, xgboost_available

log = logging.getLogger(__name__)
TOP_KS = (1, 3, 5)


def load_xy(path: str | Path) -> tuple[np.ndarray, np.ndarray, list[str], LabelEncoder]:
    df = pd.read_csv(path)
    symptoms = [c for c in df.columns if c != data.LABEL]
    le = LabelEncoder().fit(df[data.LABEL])
    return df[symptoms].to_numpy(np.int8), le.transform(df[data.LABEL]), symptoms, le


def n_splits_for(y: np.ndarray, wanted: int) -> int:
    smallest = int(np.bincount(y).min())
    if smallest < wanted:
        log.warning(
            "smallest class has %d rows; using %d folds instead of %d", smallest, smallest, wanted
        )
    return min(wanted, smallest)


def score(y_true: np.ndarray, proba: np.ndarray, n_classes: int) -> dict:
    labels = np.arange(n_classes)
    out = {
        f"top{k}": float(top_k_accuracy_score(y_true, proba, k=k, labels=labels)) for k in TOP_KS
    }
    out["log_loss"] = float(log_loss(y_true, np.clip(proba, 1e-12, 1), labels=labels))
    return out


def cross_validate(name: str, X, y, n_splits: int, n_repeats: int, seed: int) -> dict:
    n_classes = int(y.max()) + 1
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    oof = np.zeros((n_repeats, len(y), n_classes))
    for i, (tr, te) in enumerate(rskf.split(X, y)):
        model = get_model(name, seed).fit(X[tr], y[tr])
        proba = np.zeros((len(te), n_classes))
        proba[:, model.classes_] = model.predict_proba(X[te])  # tolerate a class missing in train
        oof[i // n_splits, te] = proba
    per_repeat = [score(y, oof[r], n_classes) for r in range(n_repeats)]
    return {
        m: {"mean": float(np.mean([r[m] for r in per_repeat])),
            "std": float(np.std([r[m] for r in per_repeat], ddof=1)) if n_repeats > 1 else 0.0}
        for m in per_repeat[0]
    }  # fmt: skip


def smoke_test(name: str, X, y, symptoms: list[str], le: LabelEncoder, test_csv: str, seed: int):
    """Fit on all rows, predict Testing.csv. Pipeline check only: 41/42 rows are in training."""
    test = data.clean(data.load_raw(test_csv)).reindex(columns=symptoms + [data.LABEL])
    Xt = test[symptoms].fillna(0).to_numpy(np.int8)
    yt = le.transform(test[data.LABEL])
    model = get_model(name, seed).fit(X, y)
    return float((model.predict(Xt) == yt).mean())


def run(args) -> dict:
    cfg = yaml.safe_load(Path(args.config).read_text())
    seed = cfg["seed"]
    X, y, symptoms, le = load_xy(args.data)
    n_splits = n_splits_for(y, args.folds or cfg["cv_folds"])
    names = DEFAULT_MODELS if args.models == ["all"] else args.models
    if "xgboost" in names and not xgboost_available():
        names = [n for n in names if n != "xgboost"]
    results = {}
    for name in names:
        t0 = time.time()
        res = cross_validate(name, X, y, n_splits, args.repeats, seed)
        res["seconds"] = round(time.time() - t0, 1)
        if args.smoke_csv and Path(args.smoke_csv).exists():
            res["smoke_testing_csv_top1_NOT_A_METRIC"] = smoke_test(
                name, X, y, symptoms, le, args.smoke_csv, seed
            )
        results[name] = res
        log.info("%-14s top1 %.3f top3 %.3f top5 %.3f logloss %.3f (%ss)", name,
                 res["top1"]["mean"], res["top3"]["mean"], res["top5"]["mean"],
                 res["log_loss"]["mean"], res["seconds"])  # fmt: skip
    out = {
        "protocol": {"cv": "RepeatedStratifiedKFold", "n_splits": n_splits,
                     "n_repeats": args.repeats, "seed": seed, "n_rows": len(y),
                     "n_classes": int(y.max()) + 1, "holdout": None},
        "note": "Clean-input CV is a ceiling: most unique rows are subsets of same-disease rows. "
                "Robustness (Phase 4) is the main evaluation.",
        "models": results,
    }  # fmt: skip
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    return out


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--models", nargs="+", default=["all"])
    p.add_argument("--data", default="data/processed/clean.csv")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--smoke-csv", default="data/raw/Testing.csv")
    p.add_argument("--out", default="reports/metrics.json")
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--folds", type=int, default=None)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return run(args)


if __name__ == "__main__":
    main()
