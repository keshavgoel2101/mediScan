import json

import numpy as np
import pytest

from mediscan import train
from mediscan.models import DEFAULT_MODELS, MODEL_NAMES, get_model, xgboost_available


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_fits_and_gives_probabilities(name, tiny_csv):
    if name == "xgboost" and not xgboost_available():
        pytest.skip("xgboost not importable")
    X, y, _, _ = train.load_xy(tiny_csv)
    proba = get_model(name).fit(X, y).predict_proba(X)
    assert proba.shape == (len(y), 3)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        get_model("nope")


def test_default_set_excludes_slow_opt_in_model():
    assert "hist_gb" not in DEFAULT_MODELS and "hist_gb" in MODEL_NAMES


def test_n_splits_capped_by_smallest_class():
    y = np.array([0] * 5 + [1] * 3)
    assert train.n_splits_for(y, 5) == 3
    assert train.n_splits_for(np.array([0] * 6 + [1] * 6), 5) == 5


def test_cross_validate_structure_and_dummy_floor(tiny_csv):
    X, y, _, _ = train.load_xy(tiny_csv)
    dummy = train.cross_validate("dummy", X, y, n_splits=4, n_repeats=3, seed=0)
    nb = train.cross_validate("bernoulli_nb", X, y, n_splits=4, n_repeats=3, seed=0)
    assert set(nb) == {"top1", "top3", "top5", "log_loss"}
    assert dummy["top1"]["mean"] < 0.5 < nb["top1"]["mean"]
    assert nb["top3"]["mean"] == pytest.approx(1.0)  # only 3 classes


def test_cross_validate_is_reproducible(tiny_csv):
    X, y, _, _ = train.load_xy(tiny_csv)
    a = train.cross_validate("logreg", X, y, 4, 2, seed=1)
    b = train.cross_validate("logreg", X, y, 4, 2, seed=1)
    assert a == b


def test_main_writes_metrics(tiny_csv, tmp_path):
    out = tmp_path / "m.json"
    train.main(
        ["--models", "dummy", "bernoulli_nb", "--data", str(tiny_csv), "--repeats", "2",
         "--folds", "4", "--smoke-csv", "", "--out", str(out)]
    )  # fmt: skip
    m = json.loads(out.read_text())
    assert m["protocol"]["holdout"] is None and m["protocol"]["n_splits"] == 4
    assert set(m["models"]) == {"dummy", "bernoulli_nb"}
