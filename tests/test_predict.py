import numpy as np
import pytest

from mediscan.constants import DISCLAIMER
from mediscan.features import SymptomEncoder
from mediscan.models import get_model
from mediscan.predict import Predictor
from mediscan.select_model import apply_temperature
from mediscan.text_match import SymptomMatcher


@pytest.fixture
def predictor():
    vocab = ["chest_pain", "itching", "skin_rash", "cough", "fever", "headache"]
    X = np.array([[1, 0, 0, 1, 1, 0], [1, 0, 0, 1, 0, 0], [0, 1, 1, 0, 0, 0],
                  [0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 0, 1]])  # fmt: skip
    y = np.array([0, 0, 1, 1, 2, 2])
    art = {
        "model": get_model("random_forest").fit(X, y), "encoder": SymptomEncoder(vocab).to_dict(),
        "classes_": ["A", "B", "C"], "temperature": 1.0,
        "confidence": {"tau_high": 0.6, "tau_low": 0.3, "min_margin_high": 0.3},
        "disease_symptom_profile": np.stack([X[y == d].mean(0) for d in range(3)]),
        "sklearn_version": __import__("sklearn").__version__,
    }  # fmt: skip
    return Predictor(art, matcher=SymptomMatcher(vocab, {"cough": ["tummy ache"]}))


def test_sorted_sum_and_k(predictor):
    r = predictor.predict_topk(["itching", "skin_rash"], k=2)
    ps = [p["probability"] for p in r.predictions]
    assert len(ps) == 2 and ps == sorted(ps, reverse=True) and sum(ps) <= 1 + 1e-9
    assert r.predictions[0]["disease"] == "B" and r.disclaimer == DISCLAIMER


def test_garbage_input_is_guarded(predictor):
    r = predictor.predict_topk("zzzzqq", k=3)
    assert r.predictions == [] and r.message


def test_single_symptom_is_low_confidence(predictor):
    assert predictor.predict_topk(["itching"]).confidence == "low"


def test_red_flag(predictor, monkeypatch):
    monkeypatch.setattr("mediscan.predict.RED_FLAG_SYMPTOMS", frozenset({"chest_pain"}))
    monkeypatch.setattr("mediscan.predict.RED_FLAG_EMERGENCY", frozenset({"chest_pain"}))
    assert predictor.predict_topk(["chest_pain", "cough"]).red_flags == ["chest_pain"]


def test_followups_never_repeat_given(predictor):
    given = ["itching", "skin_rash"]
    assert not set(predictor.suggest_followups(given, ["A", "B", "C"], 5)) & set(given)


def test_text_input(predictor):
    assert predictor.predict_topk("tummy ache").matched_symptoms == ["cough"]


def test_invalid_k(predictor):
    with pytest.raises(ValueError):
        predictor.predict_topk(["itching"], k=0)


def test_temperature_keeps_distribution():
    P = np.array([[0.7, 0.2, 0.1]])
    for T in (0.5, 2.0):
        Q = apply_temperature(P, T)
        assert abs(Q.sum() - 1) < 1e-9 and Q.argmax() == 0


def test_train_save_load_roundtrip(predictor, tmp_path):
    import joblib

    joblib.dump(predictor.a, tmp_path / "m.joblib")
    loaded = Predictor(joblib.load(tmp_path / "m.joblib"), matcher=predictor.matcher)
    a = predictor.predict_topk(["itching", "skin_rash"]).predictions
    assert loaded.predict_topk(["itching", "skin_rash"]).predictions == a


def test_emergency_wording_without_matched_symptoms(predictor):
    r = predictor.predict_topk("I fainted and have severe bleeding")
    assert r.urgency == "emergency" and r.predictions == []


def test_red_flag_combo(predictor, monkeypatch):
    monkeypatch.setattr("mediscan.predict.RED_FLAG_COMBOS", [({"fever", "headache"}, "combo")])
    r = predictor.predict_topk(["fever", "headache"])
    assert "combo" in r.red_flags and r.urgency == "emergency"


def test_confidence_flag_rules():
    from mediscan.select_model import confidence_flag

    c = {"tau_high": 0.6, "tau_low": 0.3, "min_margin_high": 0.3}
    assert confidence_flag(0.9, 0.8, 1, False, c) == "low"
    assert confidence_flag(0.9, 0.8, 2, False, c) == "medium"
    assert confidence_flag(0.9, 0.8, 3, False, c) == "high"
    assert confidence_flag(0.9, 0.8, 3, True, c) == "medium"
    assert confidence_flag(0.2, 0.1, 5, False, c) == "low"


def test_fit_temperature_recovers_sharpening():
    from mediscan.select_model import apply_temperature, fit_temperature

    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 400)
    logits = np.eye(4)[y] * 3 + rng.normal(0, 1.5, (400, 4))
    P = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    flat = apply_temperature(P, 4.0)  # an over-flat model
    T = fit_temperature({c: flat[None] for c in ["drop2", "drop3", "keep3", "keep2", "keep1"]}, y)
    assert T < 1.0  # fitted temperature sharpens it back


def test_paired_bootstrap_ci_orders():
    from mediscan.select_model import paired_bootstrap

    a, b = np.full(100, 0.9), np.full(100, 0.5)
    lo, hi = paired_bootstrap(a, b, seed=0)
    assert lo > 0.39 and hi < 0.41


def test_confidence_thresholds_ordering():
    from mediscan.select_model import confidence_thresholds

    rng = np.random.default_rng(1)
    n, c = 300, 5
    y = rng.integers(0, c, n)
    conds = ["drop2", "keep1"]
    Q, XC = {}, {}
    for k in conds:
        P = rng.dirichlet(np.ones(c), n) * 0.3
        P[np.arange(n), y] += rng.uniform(0, 0.7, n)  # the true class gets more mass
        Q[k] = (P / P.sum(1, keepdims=True))[None]
        XC[k] = (rng.random((1, n, 6)) < 0.6).astype(bool)
    out = confidence_thresholds(Q, XC, y, np.full((c, 6), 0.5), conds)
    assert out["tau_low"] <= out["tau_high"] - 0.1 + 1e-9
    assert set(out["overall"]) == {"high", "medium", "low"}


@pytest.mark.skipif(
    not __import__("mediscan.predict", fromlist=["x"]).DEFAULT_ARTIFACT.exists(),
    reason="no trained artifact",
)
def test_saved_model_reproduces_in_fresh_process():
    import json
    import subprocess
    import sys

    cases = [
        ["itching", "skin_rash", "nodal_skin_eruptions"],
        ["chest_pain", "breathlessness"],
        ["headache", "nausea"],
        "cough and fever",
    ]
    code = (
        "import json,sys\nfrom mediscan.predict import Predictor\np=Predictor.load()\n"
        "print(json.dumps([p.predict_topk(c,5).predictions for c in json.loads(sys.argv[1])]))"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", f"import sys;sys.path.insert(0,'src')\n{code}", json.dumps(cases)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    here = Predictor.load()
    assert json.loads(out.stdout.splitlines()[-1]) == [
        here.predict_topk(c, 5).predictions for c in cases
    ]


def test_extra_text_triggers_emergency_for_list_input(predictor):
    r = predictor.predict_topk(["fever"], extra_text="my father fainted")
    assert r.urgency == "emergency"


def test_find_root_falls_back_to_cwd_when_installed(tmp_path, monkeypatch):
    from mediscan import constants

    fake_pkg = tmp_path / "venv" / "lib" / "site-packages" / "mediscan" / "constants.py"
    fake_pkg.parent.mkdir(parents=True)
    fake_pkg.write_text("")
    repo = tmp_path / "repo"
    (repo / "data" / "vocab").mkdir(parents=True)
    (repo / "data" / "vocab" / "symptoms.json").write_text("[]")
    monkeypatch.setattr(constants, "__file__", str(fake_pkg))
    monkeypatch.chdir(repo)
    assert constants.find_root() == repo.resolve()
