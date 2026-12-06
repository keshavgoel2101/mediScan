import json
from pathlib import Path

import numpy as np
import pytest

from mediscan.features import SymptomEncoder

VOCAB = ["cough", "itching", "skin_rash", "vomiting"]


def test_round_trip_indices():
    enc = SymptomEncoder(VOCAB)
    X = enc.transform([["itching", "skin_rash"]])
    assert X.shape == (1, 4) and X.sum() == 2
    assert X[0, 1] == 1 and X[0, 2] == 1
    assert enc.inverse_transform(X) == [["itching", "skin_rash"]]


def test_unknown_dropped_and_reported():
    enc = SymptomEncoder(VOCAB)
    X, unknown = enc.transform([["cough", "flying"]], return_unknown=True)
    assert X.sum() == 1 and unknown == [["flying"]]


def test_name_normalization_on_input():
    assert SymptomEncoder(VOCAB).transform([[" Skin Rash "]]).sum() == 1


def test_column_order_is_vocab_order():
    X = SymptomEncoder(VOCAB).transform([["vomiting"], ["cough"]])
    assert X.argmax(axis=1).tolist() == [3, 0]


def test_serialization_round_trip():
    enc = SymptomEncoder(VOCAB)
    enc2 = SymptomEncoder.from_dict(json.loads(json.dumps(enc.to_dict())))
    assert np.array_equal(enc.transform([VOCAB]), enc2.transform([VOCAB]))


def test_duplicate_vocab_rejected():
    with pytest.raises(ValueError):
        SymptomEncoder(["a", "a"])


def test_matches_real_vocab_file():
    path = Path(__file__).parents[1] / "data" / "vocab" / "symptoms.json"
    if not path.exists():
        pytest.skip("vocab not built")
    enc = SymptomEncoder.from_file(path)
    assert len(enc.vocab) == len(set(enc.vocab))
    assert all(v == v.strip("_") and " " not in v for v in enc.vocab)
