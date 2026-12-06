"""Phase 5: pick the model, fit a temperature, derive confidence thresholds, save the artifact.

    PYTHONPATH=src python -m mediscan.select_model

Selection rule (revised after the Phase 4 review, see decision.md D18): mean top-3 over the
sparse/corrupted conditions, compared with a paired bootstrap over rows. Temperature scaling is
fitted on out-of-fold probabilities of *corrupted* rows (never clean ones).
"""

import argparse
import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
import yaml
from scipy.optimize import minimize_scalar

from mediscan.evaluate import aligned_inputs, make_folds, run_model, true_rank
from mediscan.features import SymptomEncoder
from mediscan.models import get_model
from mediscan.train import load_xy, n_splits_for

log = logging.getLogger(__name__)

CANDIDATES = ["bernoulli_nb", "logreg", "random_forest"]
SELECT_CONDS = ["drop3", "keep3", "keep2", "keep1"]
TEMP_CONDS = ["drop2", "drop3", "keep3", "keep2", "keep1"]
N_BOOT = 2000
VERSION = "1"


def apply_temperature(P: np.ndarray, T: float) -> np.ndarray:
    """p_i^(1/T), renormalised. T < 1 sharpens, T > 1 flattens."""
    logp = np.log(np.clip(P, 1e-12, 1)) / T
    logp -= logp.max(-1, keepdims=True)
    e = np.exp(logp)
    return e / e.sum(-1, keepdims=True)


def fit_temperature(P_by_cond: dict, y: np.ndarray) -> float:
    """Minimise NLL of the true class over the pooled corrupted out-of-fold predictions."""
    pooled = np.concatenate([P_by_cond[c].reshape(-1, P_by_cond[c].shape[-1]) for c in TEMP_CONDS])
    labels = np.tile(y, sum(P_by_cond[c].shape[0] for c in TEMP_CONDS))

    def nll(logT):
        Q = apply_temperature(pooled, float(np.exp(logT)))
        return -np.log(np.clip(Q[np.arange(len(labels)), labels], 1e-12, 1)).mean()

    return float(np.exp(minimize_scalar(nll, bounds=(np.log(0.05), np.log(5)), method="bounded").x))


def row_top3(P_by_cond: dict, y: np.ndarray) -> np.ndarray:
    """Per-row top-3 hit rate averaged over repeats and SELECT_CONDS."""
    return np.mean([(true_rank(P_by_cond[c], y) < 3).mean(0) for c in SELECT_CONDS], axis=0)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, seed: int) -> list[float]:
    """95% CI of mean(a - b) over rows."""
    rng = np.random.default_rng(seed)
    d = a - b
    idx = rng.integers(0, len(d), (N_BOOT, len(d)))
    return [float(v) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]


def confidence_flag(p1, margin, n_symptoms, unseen, conf) -> str:
    """The confidence rule used both for threshold reporting and by Predictor."""
    if n_symptoms < 2:
        return "low"
    if p1 >= conf["tau_high"] and margin >= conf["min_margin_high"]:
        level = "high"
    elif p1 < conf["tau_low"]:
        level = "low"
    else:
        level = "medium"
    # with 2 symptoms top-1 accuracy is ~57% (top1_tempered.keep2), so never "high" below 3;
    # a given symptom the predicted disease never shows also caps at medium
    if level == "high" and (n_symptoms < 3 or unseen):
        level = "medium"
    return level


def confidence_thresholds(Q_by_cond, XC_by_cond, y, profile, conds) -> dict:
    """tau_high: accuracy >= 90% with margin >= 0.3. tau_low: low band accuracy <= 40%,
    at least 0.1 below tau_high. Reported accuracies use the final flag, per symptom count."""
    P = np.concatenate([Q_by_cond[c].reshape(-1, Q_by_cond[c].shape[-1]) for c in conds])
    Xin = np.concatenate([XC_by_cond[c].reshape(-1, XC_by_cond[c].shape[-1]) for c in conds])
    lab = np.tile(y, sum(Q_by_cond[c].shape[0] for c in conds))
    top2 = np.sort(P, axis=1)[:, -2:]
    p1, margin = top2[:, 1], top2[:, 1] - top2[:, 0]
    pred = P.argmax(1)
    correct = pred == lab
    grid = np.round(np.arange(0.05, 1.0, 0.05), 2)
    tau_h = next(
        (float(t) for t in grid
         if (m := (p1 >= t) & (margin >= 0.3)).sum() >= 50 and correct[m].mean() >= 0.9),
        0.6,
    )  # fmt: skip
    tau_l = max(
        (float(t) for t in grid
         if t <= tau_h - 0.1 and (m := p1 < t).sum() >= 50 and correct[m].mean() <= 0.4),
        default=round(tau_h - 0.2, 2),
    )  # fmt: skip
    conf = {"tau_high": tau_h, "tau_low": tau_l, "min_margin_high": 0.3}
    n_sym = Xin.sum(1)
    unseen = (Xin.astype(bool) & (profile[pred] == 0)).any(1)
    flags = np.array([confidence_flag(a, b, n, u, conf)
                      for a, b, n, u in zip(p1, margin, n_sym, unseen)])  # fmt: skip

    def table(mask):
        out = {}
        for f in ("high", "medium", "low"):
            m = mask & (flags == f)
            out[f] = {"accuracy": float(correct[m].mean()) if m.any() else None,
                      "share": float(m.sum() / max(mask.sum(), 1))}  # fmt: skip
        return out

    conf["by_symptom_count"] = {
        label: table(sel)
        for label, sel in {
            "1": n_sym == 1,
            "2": n_sym == 2,
            "3": n_sym == 3,
            "4+": n_sym >= 4,
        }.items()
        if sel.any()
    }
    conf["overall"] = table(np.ones(len(flags), dtype=bool))
    return conf


def data_hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def run(args) -> dict:
    cfg = yaml.safe_load(Path(args.config).read_text())
    seed = cfg["seed"]
    X, y, symptoms, le = load_xy(args.data)
    n_classes, names = len(le.classes_), list(le.classes_)
    n_splits = n_splits_for(y, cfg["cv_folds"])
    union = np.array([X[y == d].any(0) for d in range(n_classes)])
    folds = make_folds(X, y, n_splits, args.repeats, seed, union)
    conds = sorted(set(SELECT_CONDS + TEMP_CONDS))

    scores, probs = {}, {}
    for name in CANDIDATES:
        P = run_model(lambda n=name: get_model(n, seed), X, y, folds, n_splits, args.repeats,
                      n_classes)  # fmt: skip
        probs[name] = {c: P[c] for c in conds}
        scores[name] = row_top3(probs[name], y)
        log.info("%-14s mean top-3 over %s: %.3f", name, SELECT_CONDS, scores[name].mean())

    order = sorted(CANDIDATES, key=lambda n: -scores[n].mean())
    best, runner = order[0], order[1]
    ci = paired_bootstrap(scores[best], scores[runner], seed)
    log.info("best %s vs %s: diff CI %s", best, runner, ci)

    T = fit_temperature(probs[best], y)
    Q = {c: apply_temperature(probs[best][c], T) for c in conds}
    ece_raw = {c: _mean_ece(probs[best][c], y) for c in ("drop2", "keep2")}
    ece_cal = {c: _mean_ece(Q[c], y) for c in ("drop2", "keep2")}
    XC = aligned_inputs(folds, args.repeats, n_splits, X.shape)
    profile = np.stack([X[y == d].mean(0) for d in range(n_classes)])  # P(symptom | disease)
    thresholds = confidence_thresholds(
        Q, XC, y, profile, ["drop2", "drop3", "keep3", "keep2", "keep1"]
    )
    log.info("T=%.3f ECE raw %s -> tempered %s; thresholds %s", T, ece_raw, ece_cal, thresholds)

    final = get_model(best, seed).fit(X, y)
    metrics = {
        "selection_metric": f"mean top-3 over {SELECT_CONDS}",
        "candidates": {n: float(scores[n].mean()) for n in CANDIDATES},
        "best_vs_runner_up": {"best": best, "runner_up": runner, "paired_diff_ci95": ci},
        "temperature": T, "ece_raw": ece_raw, "ece_tempered": ece_cal,
        "top3_tempered": {c: float((true_rank(Q[c], y) < 3).mean()) for c in conds},
        "top1_tempered": {c: float((true_rank(Q[c], y) < 1).mean()) for c in conds},
        "confidence": thresholds,
        "protocol": f"{args.repeats}x repeated stratified {n_splits}-fold CV, 304 unique rows; "
                    "temperature fitted in-sample on the pooled out-of-fold corrupted predictions",
    }  # fmt: skip
    artifact = {
        "model": final, "model_name": best, "encoder": SymptomEncoder(symptoms).to_dict(),
        "classes_": names, "temperature": T, "confidence": thresholds,
        "disease_symptom_profile": profile, "version": VERSION,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__, "data_hash": data_hash(args.data),
        "metrics": metrics,
    }  # fmt: skip
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.out, compress=3)
    Path(args.report).write_text(json.dumps(metrics, indent=1) + "\n")
    log.info("saved %s (%.1f MB)", args.out, Path(args.out).stat().st_size / 1e6)
    return metrics


def _mean_ece(P: np.ndarray, y: np.ndarray) -> float:
    from mediscan.evaluate import ece

    conf, pred = P.max(-1), P.argmax(-1)
    return float(np.mean([ece(conf[r], pred[r] == y) for r in range(P.shape[0])]))


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description="Phase 5 model selection and saving")
    p.add_argument("--data", default="data/processed/clean.csv")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", default="models/mediscan_v1.joblib")
    p.add_argument("--report", default="reports/selection.json")
    p.add_argument("--repeats", type=int, default=10)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return run(args)


if __name__ == "__main__":
    main()
