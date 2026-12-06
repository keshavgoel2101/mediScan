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
