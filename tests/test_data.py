from pathlib import Path

import pandas as pd
import pytest

from mediscan import data


@pytest.fixture
def raw(tmp_path):
    df = pd.DataFrame(
        {
            "itching": [1, 1, 0, 1],
            "spotting_ urination": [0, 0, 1, 0],
            "dischromic _patches": [0, 0, 0, 1],
            "prognosis": ["Fungal infection", "Fungal infection", "Diabetes ", "Allergy"],
            "Unnamed: 4": [None] * 4,
        }
    )
    p = tmp_path / "raw.csv"
    df.to_csv(p, index=False)
    return p


def test_load_drops_empty_unnamed(raw):
    assert "Unnamed: 4" not in data.load_raw(raw).columns


def test_clean_normalizes_names(raw):
    df = data.clean(data.load_raw(raw))
    assert "spotting_urination" in df.columns and "dischromic_patches" in df.columns
    assert all(c == c.strip("_") and " " not in c for c in df.columns)
    assert "Diabetes" in set(df[data.LABEL])


def test_dedupe_counts(raw):
    df = data.clean(data.load_raw(raw))
    unique, stats = data.dedupe(df)
    assert stats["n_raw"] == 4 and stats["n_unique"] == 3
    assert unique[data.LABEL].value_counts()["Fungal infection"] == 1


def test_conflicts_detected():
    df = pd.DataFrame({"a": [1, 1], "prognosis": ["X", "Y"]})
    assert len(data.find_conflicts(df)) == 2


def test_disease_typo_fixed():
    assert data.normalize_disease("(vertigo) Paroymsal  Positional Vertigo").endswith(
        "Paroxysmal Positional Vertigo"
    )


def test_non_binary_rejected():
    df = pd.DataFrame({"a": [0, 2], "prognosis": ["X", "Y"]})
    with pytest.raises(ValueError):
        data.clean(df)


def test_duplicate_header_columns_merged():
    df = pd.DataFrame(
        {"fluid_overload": [0, 0], "fluid_overload.1": [0, 1], "prognosis": ["X", "Y"]}
    )
    out = data.clean(df)
    assert list(out.columns) == ["fluid_overload", "prognosis"]
    assert out["fluid_overload"].tolist() == [0, 1]


def test_missing_values_rejected():
    with pytest.raises(ValueError):
        data.clean(pd.DataFrame({"a": [0, None], "prognosis": ["X", "Y"]}))
    with pytest.raises(ValueError):
        data.clean(pd.DataFrame({"a": [0, 1], "prognosis": ["X", None]}))


@pytest.mark.skipif(not Path("data/processed/clean.csv").exists(), reason="run mediscan.data first")
def test_text_experiment_labels_map_to_known_diseases():
    import pandas as pd

    from mediscan.text_experiment import LABEL_MAP

    known = set(pd.read_csv("data/processed/clean.csv", usecols=["prognosis"])["prognosis"])
    assert set(LABEL_MAP.values()) <= known
