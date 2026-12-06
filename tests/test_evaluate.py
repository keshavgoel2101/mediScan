import json

import numpy as np
import pytest

from mediscan import evaluate as ev
from mediscan import train


@pytest.fixture
def xy(tiny_csv):
    X, y, symptoms, le = train.load_xy(tiny_csv)
    union = np.array([X[y == d].any(0) for d in range(3)])
    return X, y, symptoms, le, union


def test_dropout_removes_k_but_keeps_one(xy):
    X, y, _, _, union = xy
    rng = np.random.default_rng(0)
    Xc = ev.corrupt(X, y, "drop", 3, rng, union)
    assert (Xc <= X).all()  # only removes
    assert (Xc.sum(1) >= 1).all()
    assert (Xc.sum(1) == np.maximum(X.sum(1) - 3, 1)).all()


def test_keep_leaves_at_most_k_subset_of_original(xy):
    X, y, _, _, union = xy
    Xc = ev.corrupt(X, y, "keep", 2, np.random.default_rng(0), union)
    assert (Xc <= X).all() and (Xc.sum(1) == np.minimum(X.sum(1), 2)).all()


def test_noise_adds_only_symptoms_outside_the_disease(xy):
    X, y, _, _, union = xy
    Xc = ev.corrupt(X, y, "noise", 2, np.random.default_rng(0), union)
    added = Xc & ~X.astype(bool)
    assert (added.sum(1) == 2).all()
    assert not (added & union[y]).any()


def test_corruption_is_identical_for_every_model(xy):
    X, y, _, _, union = xy
    a = ev.make_folds(X, y, 4, 2, 7, union)
    b = ev.make_folds(X, y, 4, 2, 7, union)
    assert all(np.array_equal(fa[2]["drop2"], fb[2]["drop2"]) for fa, fb in zip(a, b))


def test_true_rank_breaks_ties_by_class_index():
    P = np.full((1, 3, 4), 0.25)  # all tied
    assert ev.true_rank(P, np.array([0, 2, 3])).tolist() == [[0, 2, 3]]
    P = np.array([[[0.1, 0.7, 0.2]]])
    assert ev.true_rank(P, np.array([2])).tolist() == [[1]]


def test_ece_perfectly_calibrated_and_overconfident():
    conf = np.array([0.95] * 20)
    assert ev.ece(conf, np.array([True] * 19 + [False])) == pytest.approx(0.0, abs=1e-9)
    assert ev.ece(conf, np.zeros(20, bool)) == pytest.approx(0.95)


def test_subset_masks_flags_cross_disease_subsets():
    X = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]], dtype=bool)
    y = np.array([0, 1, 2])
    m = ev.subset_masks(X, y, ["A", "B", "Hepatitis C"])
    assert m["ambiguous_subset_of_other_disease"].tolist() == [True, False, False]
    assert m["liver_group"].tolist() == [False, False, True]


def test_run_writes_outputs(tiny_csv, tmp_path):
    out = tmp_path / "rep"
    res = ev.main(
        ["--models", "dummy", "bernoulli_nb", "--data", str(tiny_csv), "--repeats", "2",
         "--folds", "4", "--out-dir", str(out)]
    )  # fmt: skip
    assert (out / "evaluation.json").exists() and (out / "figures" / "robustness.png").exists()
    saved = json.loads((out / "evaluation.json").read_text())
    assert set(saved["models"]) >= {"dummy", "bernoulli_nb", "bernoulli_nb+cal"}
    assert set(saved["models"]["dummy"]["conditions"]) == set(ev.COND_NAMES)
    assert res["protocol"]["holdout"] is None
