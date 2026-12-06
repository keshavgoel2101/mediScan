"""Phase 4 evaluation: repeated-CV metrics, calibration, and the robustness suite.

    PYTHONPATH=src python -m mediscan.evaluate

Every model sees the *same* corrupted validation rows (corruption is generated once per fold).
Clean-input accuracy is a ceiling here: most unique rows have a same-disease near-copy in the
training fold. The robustness conditions are the main evaluation (plan.md, Phase 4).
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import precision_recall_fscore_support, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text

from mediscan import data
from mediscan.models import DEFAULT_MODELS, get_model, xgboost_available
from mediscan.train import load_xy, n_splits_for

log = logging.getLogger(__name__)

# (name, kind, k): drop k positives / keep only k positives / add k unrelated symptoms
CONDITIONS = [
    ("clean", "clean", 0),
    ("drop1", "drop", 1), ("drop2", "drop", 2), ("drop3", "drop", 3),
    ("keep3", "keep", 3), ("keep2", "keep", 2), ("keep1", "keep", 1),
    ("noise1", "noise", 1), ("noise2", "noise", 2),
]  # fmt: skip
COND_NAMES = [c[0] for c in CONDITIONS]
N_BINS = 10
N_BOOT = 2000


# ---------- corruption ----------
def corrupt(Xv: np.ndarray, yv: np.ndarray, kind: str, k: int, rng, union: np.ndarray):
    """Corrupt validation rows. `union[d]` = every symptom ever seen with disease d."""
    Xc = Xv.copy()
    for i in range(len(Xv)):
        pos = np.flatnonzero(Xv[i])
        if kind == "drop":  # always keep at least one symptom
            gone = rng.choice(pos, size=min(k, len(pos) - 1), replace=False)
            Xc[i, gone] = 0
        elif kind == "keep":
            Xc[i] = 0
            Xc[i, rng.choice(pos, size=min(k, len(pos)), replace=False)] = 1
        elif kind == "noise":  # symptoms outside the true disease's whole symptom set
            cand = np.flatnonzero(~union[yv[i]] & (Xv[i] == 0))
            Xc[i, rng.choice(cand, size=min(k, len(cand)), replace=False)] = 1
    return Xc


def make_folds(X, y, n_splits, n_repeats, seed, union):
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    folds = []
    for i, (tr, te) in enumerate(rskf.split(X, y)):
        rng = np.random.default_rng([seed, i])
        cor = {n: corrupt(X[te], y[te], kind, k, rng, union) for n, kind, k in CONDITIONS}
        folds.append((tr, te, cor))
    return folds


def aligned_inputs(folds, n_repeats, n_splits, shape):
    """Corrupted inputs laid out like the out-of-fold predictions: XC[cond][repeat, row]."""
    XC = {c: np.zeros((n_repeats, *shape), dtype=bool) for c in COND_NAMES}
    for i, (_, te, cor) in enumerate(folds):
        for c in COND_NAMES:
            XC[c][i // n_splits, te] = cor[c].astype(bool)
    return XC


def run_model(factory, X, y, folds, n_splits, n_repeats, n_classes):
    """Out-of-fold probabilities per condition: P[cond][repeat, row, class]."""
    P = {c: np.zeros((n_repeats, len(y), n_classes)) for c in COND_NAMES}
    for i, (tr, te, cor) in enumerate(folds):
        model = factory().fit(X[tr], y[tr])
        for c in COND_NAMES:
            proba = np.zeros((len(te), n_classes))
            proba[:, model.classes_] = model.predict_proba(cor[c])
            P[c][i // n_splits, te] = proba
    return P


# ---------- metrics ----------
def true_rank(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Rank of the true class (0 = top) with ties broken by class index, like a stable argsort."""
    p_true = np.take_along_axis(P, y[None, :, None].repeat(P.shape[0], 0), axis=2)
    idx = np.arange(P.shape[2])[None, None, :]
    return (P > p_true).sum(-1) + ((P == p_true) & (idx < y[None, :, None])).sum(-1)


def ece(conf: np.ndarray, correct: np.ndarray) -> float:
    bins = np.minimum((conf * N_BINS).astype(int), N_BINS - 1)
    total = 0.0
    for b in range(N_BINS):
        m = bins == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def bootstrap_ci(row_mean: np.ndarray, rng) -> list[float]:
    idx = rng.integers(0, len(row_mean), (N_BOOT, len(row_mean)))
    lo, hi = np.percentile(row_mean[idx].mean(1), [2.5, 97.5])
    return [float(lo), float(hi)]


def summarize(P: dict, XC: dict, y: np.ndarray, union: np.ndarray, masks: dict, seed: int):
    """All metrics for one model from its out-of-fold probabilities."""
    rng = np.random.default_rng(seed)
    n_repeats, _, n_classes = P["clean"].shape
    out = {"conditions": {}, "subsets": {}}
    for c in COND_NAMES:
        rank = true_rank(P[c], y)
        pred = P[c].argmax(-1)
        conf = P[c].max(-1)
        onehot = np.eye(n_classes)[y]
        res = {}
        for k in (1, 3, 5):
            hit = rank < k
            per_rep = hit.mean(1)
            res[f"top{k}"] = {
                "mean": float(per_rep.mean()),
                "std": float(per_rep.std(ddof=1)) if n_repeats > 1 else 0.0,
                "ci95": bootstrap_ci(hit.mean(0), rng),
            }
        p_true = np.take_along_axis(P[c], y[None, :, None].repeat(n_repeats, 0), 2)[..., 0]
        for k in (1, 3):  # each disease counts equally, whatever its number of unique rows
            hit = (rank < k).astype(float)
            res[f"top{k}_class_macro"] = float(
                np.mean([hit[:, y == d].mean() for d in range(n_classes)])
            )
        res["log_loss"] = float(-np.log(np.clip(p_true, 1e-12, 1)).mean())
        res["brier"] = float(((P[c] - onehot[None]) ** 2).sum(-1).mean())
        res["ece"] = float(np.mean([ece(conf[r], pred[r] == y) for r in range(n_repeats)]))
        given = XC["clean"] if c.startswith("noise") else XC[c]  # noise is not a user-given symptom
        extra = given & ~union[pred]  # given symptoms the predicted disease never shows
        res["consistent_with_prediction"] = float((extra.sum(-1) == 0).mean())
        out["conditions"][c] = res
        if c in ("clean", "drop2"):
            for name, mask in masks.items():
                if not mask.any():
                    continue
                out["subsets"].setdefault(name, {})[c] = {
                    "n_rows": int(mask.sum()),
                    "top1": float((rank[:, mask] < 1).mean()),
                    "top3": float((rank[:, mask] < 3).mean()),
                }
    pred = P["clean"].argmax(-1)
    prf = np.array([precision_recall_fscore_support(y, p, average="macro", zero_division=0)[:3]
                    for p in pred])  # fmt: skip
    out["clean_macro"] = dict(zip(("precision", "recall", "f1"), map(float, prf.mean(0))))
    labels = np.arange(n_classes)
    out["per_class_recall_clean"] = np.mean(
        [recall_score(y, p, labels=labels, average=None, zero_division=0) for p in pred], axis=0
    ).tolist()
    conf_mat = np.zeros((n_classes, n_classes))
    for p in pred:
        np.add.at(conf_mat, (y, p), 1)
    out["_confusion"] = conf_mat / n_repeats
    return out


def calibration_bins(P: dict, y: np.ndarray, cond: str):
    conf, correct = P[cond].max(-1).ravel(), (P[cond].argmax(-1) == y[None]).ravel()
    bins = np.minimum((conf * N_BINS).astype(int), N_BINS - 1)
    rows = [(float(conf[bins == b].mean()), float(correct[bins == b].mean()), int((bins == b).sum()))
            for b in range(N_BINS) if (bins == b).any()]  # fmt: skip
    return rows


def top_confused(conf_mat: np.ndarray, names: list[str], n: int = 10):
    off = conf_mat.copy()
    np.fill_diagonal(off, 0)
    flat = np.argsort(off, axis=None)[::-1][:n]
    return [{"true": names[i], "predicted": names[j], "avg_count_per_repeat": round(float(off[i, j]), 2)}
            for i, j in (np.unravel_index(f, off.shape) for f in flat) if off[i, j] > 0]  # fmt: skip


# ---------- checks ----------
def too_perfect_checks(X, y, symptoms, names, folds):
    """Leakage checks required by plan.md when clean top-1 >= 99%."""
    assert data.LABEL not in symptoms, "label is among the features"
    for tr, te, _ in folds:
        train_rows = {r.tobytes() for r in X[tr]}
        assert not any(r.tobytes() in train_rows for r in X[te]), "train/validation rows overlap"
    tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    return {
        "no_overlap_in_any_fold": True,
        "label_not_in_features": True,
        "depth3_tree_train_accuracy": float(tree.score(X, y)),
        "depth3_tree_rules": export_text(tree, feature_names=symptoms, class_names=list(names)),
    }


def subset_masks(X, y, names):
    sub = ((X[:, None, :] & ~X[None, :, :]).sum(-1)) == 0  # row i is a subset of row j
    ambiguous = (sub & (y[:, None] != y[None, :])).any(1)
    liver_names = {
        n for n in names if "hepatitis" in n.lower() or n in ("Jaundice", "Chronic cholestasis")
    }
    liver = np.isin(y, [i for i, n in enumerate(names) if n in liver_names])
    return {"ambiguous_subset_of_other_disease": ambiguous, "liver_group": liver}


# ---------- figures ----------
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
HUES = {
    "bernoulli_nb": "#2a78d6",
    "logreg": "#eb6834",
    "random_forest": "#1baf7a",
    "xgboost": "#eda100",
}
NEUTRAL = "#8a8985"


def _style(name: str):
    base = name.split("+")[0]
    return {"color": HUES.get(base, NEUTRAL), "ls": "--" if "+" in name else "-"}


def _axes_style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)


def plot_robustness(results: dict, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("Symptoms removed", [("clean", 0), ("drop1", 1), ("drop2", 2), ("drop3", 3)]),
              ("Symptoms kept (others hidden)", [("keep1", 1), ("keep2", 2), ("keep3", 3), ("clean", "all")]),
              ("Unrelated symptoms added", [("clean", 0), ("noise1", 1), ("noise2", 2)])]  # fmt: skip
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True, facecolor=SURFACE)
    for row, topk in enumerate(("top1", "top3")):
        for col, (title, pts) in enumerate(panels):
            ax = axes[row, col]
            _axes_style(ax)
            xs = np.arange(len(pts))
            for name, r in results.items():
                ys = [r["conditions"][c][topk]["mean"] for c, _ in pts]
                st = _style(name)
                ax.plot(xs, ys, color=st["color"], ls=st["ls"], lw=2, marker="o", ms=6,
                        mfc=SURFACE, mew=2, label=name)  # fmt: skip
            ax.set_xticks(xs, [str(v) for _, v in pts])
            ax.set_ylim(0, 1.03)
            ax.set_title(
                f"{topk.replace('top', 'Top-')} accuracy: {title}",
                fontsize=10,
                color=INK,
                loc="left",
            )
    axes[0, 0].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower left")
    fig.suptitle(
        "Accuracy under degraded input (out-of-fold, mean over repeats)",
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def plot_calibration(bins: dict, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), facecolor=SURFACE)
    for ax, cond, title in zip(axes, ("clean", "drop2"), ("Clean input", "2 symptoms removed")):
        _axes_style(ax)
        ax.plot([0, 1], [0, 1], color=GRID, lw=1.5, ls=":")
        for name, per_cond in bins.items():
            pts = [(c, a) for c, a, n in per_cond[cond] if n >= 5]
            if pts:
                st = _style(name)
                ax.plot(*zip(*pts), color=st["color"], ls=st["ls"], lw=2, marker="o", ms=6,
                        mfc=SURFACE, mew=2, label=name)  # fmt: skip
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Predicted top-1 probability", color=INK2)
        ax.set_ylabel("Observed accuracy", color=INK2)
        ax.set_title(f"Reliability: {title}", fontsize=10, color=INK, loc="left")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def plot_confusion(conf_mat: np.ndarray, names: list[str], title: str, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq", [SURFACE, "#2a78d6"])
    fig, ax = plt.subplots(figsize=(12, 11), facecolor=SURFACE)
    ax.imshow(conf_mat, cmap=cmap)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=6, color=INK2)
    ax.set_yticks(range(len(names)), names, fontsize=6, color=INK2)
    ax.set_xlabel("Predicted", color=INK2)
    ax.set_ylabel("True", color=INK2)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor=SURFACE)
    plt.close(fig)


# ---------- report ----------
def _pct(m):
    return f"{100 * m['mean']:.1f}"


def write_report(path: Path, res: dict, ranking: list, protocol: dict, checks: dict):
    marker = "<!-- INTERPRETATION -->"
    keep = ""
    if path.exists() and marker in path.read_text():
        keep = path.read_text()[path.read_text().index(marker) :]
    L = ["# Model comparison", "",
         (f"Protocol: {protocol['n_repeats']}x repeated stratified {protocol['n_splits']}-fold CV on "
         f"{protocol['n_rows']} unique rows, seed {protocol['seed']}, no fixed holdout. All numbers are "
         "out-of-fold. Corrupted inputs are identical for every model. Generated by "
         "`python -m mediscan.evaluate`; text after the interpretation marker is hand-written and preserved."),
         "", "## Top-3 accuracy (%) by input condition (mean, 95% bootstrap CI in the JSON)", ""]  # fmt: skip
    L += ["| Model | " + " | ".join(COND_NAMES) + " |", "|---|" + "---|" * len(COND_NAMES)]
    for n, r in res.items():
        L.append(
            f"| {n} | " + " | ".join(_pct(r["conditions"][c]["top3"]) for c in COND_NAMES) + " |"
        )
    L += ["", "## Top-1 accuracy (%)", "", "| Model | " + " | ".join(COND_NAMES) + " |",
          "|---|" + "---|" * len(COND_NAMES)]  # fmt: skip
    for n, r in res.items():
        L.append(
            f"| {n} | " + " | ".join(_pct(r["conditions"][c]["top1"]) for c in COND_NAMES) + " |"
        )
    L += ["", "## Calibration and probability quality (lower is better)", "",
          "| Model | log loss (clean) | Brier (clean) | ECE clean | ECE drop2 | ECE keep2 | macro-F1 (clean) |",
          "|---|---|---|---|---|---|---|"]  # fmt: skip
    for n, r in res.items():
        c = r["conditions"]
        L.append(f"| {n} | {c['clean']['log_loss']:.3f} | {c['clean']['brier']:.3f} | {c['clean']['ece']:.3f} | "
                 f"{c['drop2']['ece']:.3f} | {c['keep2']['ece']:.3f} | {r['clean_macro']['f1']:.3f} |")  # fmt: skip
    L += ["", "## Prediction consistent with the symptoms given (%)", "",
          "Share of top-1 predictions whose disease has, somewhere in the data, every symptom the user gave.", "",
          "| Model | " + " | ".join(COND_NAMES) + " |", "|---|" + "---|" * len(COND_NAMES)]  # fmt: skip
    for n, r in res.items():
        L.append(f"| {n} | " + " | ".join(f"{100 * r['conditions'][c]['consistent_with_prediction']:.1f}"
                                          for c in COND_NAMES) + " |")  # fmt: skip
    L += ["", "## Hard subsets (top-1 / top-3 %, clean and drop2)", ""]
    for sub in next(iter(res.values()))["subsets"]:
        n_rows = next(iter(res.values()))["subsets"][sub]["clean"]["n_rows"]
        L += [f"**{sub}** ({n_rows} rows)", "", "| Model | clean top-1 | clean top-3 | drop2 top-1 | drop2 top-3 |",
              "|---|---|---|---|---|"]  # fmt: skip
        for n, r in res.items():
            s = r["subsets"][sub]
            L.append(f"| {n} | {100 * s['clean']['top1']:.1f} | {100 * s['clean']['top3']:.1f} | "
                     f"{100 * s['drop2']['top1']:.1f} | {100 * s['drop2']['top3']:.1f} |")  # fmt: skip
        L.append("")
    L += ["## Ranking (Phase 5 rule: top-3 under 2 symptoms removed, then lower ECE)", ""]
    L += [
        f"{i + 1}. {n}: top-3 drop2 {100 * t:.1f}%, ECE drop2 {e:.3f}"
        for i, (n, t, e) in enumerate(ranking)
    ]
    L += ["", "## Leakage checks", "", f"- No identical rows between train and validation in any fold: {checks['no_overlap_in_any_fold']}",
          f"- Label not among features: {checks['label_not_in_features']}",
          (f"- Depth-3 decision tree train accuracy: {100 * checks['depth3_tree_train_accuracy']:.1f}% "
          "(rules in `reports/shallow_tree.txt`)"), "",
          "## Figures", "", "![robustness](figures/robustness.png)", "![calibration](figures/calibration.png)",
          "", ("Confusion matrices: `figures/confusion_<model>.png`. Most-confused pairs per model are in "
          "`reports/evaluation.json`."), ""]  # fmt: skip
    path.write_text("\n".join(L) + "\n" + (("\n" + keep) if keep else ""))


# ---------- orchestration ----------
def run(args) -> dict:
    cfg = yaml.safe_load(Path(args.config).read_text())
    seed = cfg["seed"]
    X, y, symptoms, le = load_xy(args.data)
    names, n_rows, n_classes = list(le.classes_), len(y), len(le.classes_)
    n_splits = n_splits_for(y, args.folds or cfg["cv_folds"])
    union = np.array([X[y == d].any(0) for d in range(n_classes)])
    folds = make_folds(X, y, n_splits, args.repeats, seed, union)
    XC = aligned_inputs(folds, args.repeats, n_splits, (n_rows, X.shape[1]))
    masks = subset_masks(X.astype(bool), y, names)
    log.info("subset sizes: %s", {k: int(v.sum()) for k, v in masks.items()})
    model_names = DEFAULT_MODELS if args.models == ["all"] else args.models
    if "xgboost" in model_names and not xgboost_available():
        model_names = [n for n in model_names if n != "xgboost"]

    out_dir, fig_dir = Path(args.out_dir), Path(args.out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res, bins, confs = {}, {}, {}

    def evaluate_one(label, factory):
        t0 = time.time()
        P = run_model(factory, X, y, folds, n_splits, args.repeats, n_classes)
        r = summarize(P, XC, y, union, masks, seed)
        confs[label] = r.pop("_confusion")
        r["top_confused_pairs"] = top_confused(confs[label], names)
        r["seconds"] = round(time.time() - t0, 1)
        res[label], bins[label] = r, {c: calibration_bins(P, y, c) for c in ("clean", "drop2")}
        c = r["conditions"]
        log.info("%-22s top1 clean %.3f drop2 %.3f keep2 %.3f | top3 drop2 %.3f | ECE drop2 %.3f (%ss)",
                 label, c["clean"]["top1"]["mean"], c["drop2"]["top1"]["mean"], c["keep2"]["top1"]["mean"],
                 c["drop2"]["top3"]["mean"], c["drop2"]["ece"], r["seconds"])  # fmt: skip

    for n in model_names:
        evaluate_one(n, lambda n=n: get_model(n, seed))

    def rank(pool):
        return sorted(((n, res[n]["conditions"]["drop2"]["top3"]["mean"], res[n]["conditions"]["drop2"]["ece"])
                       for n in pool if n != "dummy"), key=lambda t: (-t[1], t[2]))  # fmt: skip

    for base, _, _ in rank(list(res))[:2]:  # calibrate the two strongest under 2-symptom dropout
        evaluate_one(f"{base}+cal", lambda b=base: CalibratedClassifierCV(
            estimator=get_model(b, seed), method="sigmoid", cv=3))  # fmt: skip

    ranking = rank(list(res))
    perfect = any(r["conditions"]["clean"]["top1"]["mean"] >= 0.99 for r in res.values())
    checks = too_perfect_checks(X, y, symptoms, names, folds) if perfect else {}
    protocol = {"n_splits": n_splits, "n_repeats": args.repeats, "seed": seed, "n_rows": n_rows,
                "n_classes": n_classes, "holdout": None, "conditions": CONDITIONS}  # fmt: skip
    ev = {"protocol": protocol, "models": res, "ranking": [list(t) for t in ranking], "checks": {
        k: v for k, v in checks.items() if k != "depth3_tree_rules"}, "class_names": names}  # fmt: skip
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "evaluation.json").write_text(json.dumps(ev, indent=1) + "\n")
    if checks:
        (out_dir / "shallow_tree.txt").write_text(checks["depth3_tree_rules"])
    plot_robustness(res, fig_dir / "robustness.png")
    plot_calibration(bins, fig_dir / "calibration.png")
    for n in res:
        plot_confusion(confs[n], names, f"{n}: confusion (clean input, avg per repeat)",
                       fig_dir / f"confusion_{n.replace('+', '_')}.png")  # fmt: skip
    if checks:
        write_report(out_dir / "model_comparison.md", res, ranking, protocol, checks)
    return ev


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description="Phase 4 evaluation and robustness suite")
    p.add_argument("--models", nargs="+", default=["all"])
    p.add_argument("--data", default="data/processed/clean.csv")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out-dir", default="reports")
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--folds", type=int, default=None)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return run(args)


if __name__ == "__main__":
    main()
