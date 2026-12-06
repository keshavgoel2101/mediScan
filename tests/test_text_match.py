import json
from pathlib import Path

import pytest

from mediscan.text_match import SymptomMatcher, norm_phrase

VOCAB_DIR = Path(__file__).parents[1] / "data" / "vocab"
pytestmark = pytest.mark.skipif(
    not (VOCAB_DIR / "synonyms.json").exists(), reason="vocab files missing"
)


@pytest.fixture(scope="module")
def m():
    return SymptomMatcher.from_files()


CASES = [
    ("headache", ["headache"]),
    ("head ache", ["headache"]),  # synonym with a space
    ("I have a headache and my stomach hurts", ["headache", "stomach_pain"]),
    ("tummy ache", ["stomach_pain"]),
    ("throwing up", ["vomiting"]),
    ("vomitting", ["vomiting"]),  # typo
    ("nausia", ["nausea"]),  # typo
    ("diarrhea", ["diarrhoea"]),
    ("loose motions", ["diarrhoea"]),
    ("shortness of breath", ["breathlessness"]),
    ("cant breathe", ["breathlessness"]),
    ("chest pain", ["chest_pain"]),
    ("tight chest", ["chest_pain"]),
    ("itchy skin, rash", ["itching", "skin_rash"]),
    ("fever headache cough", ["high_fever", "headache", "cough"]),
    ("low grade fever", ["mild_fever"]),
    (
        "cold hands and feet, blurry vision",
        ["cold_hands_and_feets", "blurred_and_distorted_vision"],
    ),
    ("dry lips and tingling lips", ["drying_and_tingling_lips"]),
    ("no appetite and weight loss", ["loss_of_appetite", "weight_loss"]),
    ("burning while peeing", ["burning_micturition"]),
    ("coughing up blood", ["blood_in_sputum"]),
    ("slurring words", ["slurred_speech"]),
    ("weakness on one side", ["weakness_of_one_body_side"]),
    ("severe vomitting", ["vomiting"]),
    ("continous sneezing", ["continuous_sneezing"]),
    ("joint paen", ["joint_pain"]),
    (
        "Sore throat; runny nose\nsneezing",
        ["throat_irritation", "runny_nose", "continuous_sneezing"],
    ),
]


def test_phrase_accuracy_at_least_90_percent(m):
    ok = sum(m.match(t).matched == want for t, want in CASES)
    assert ok / len(CASES) >= 0.9, [
        (t, m.match(t).matched) for t, w in CASES if m.match(t).matched != w
    ]


@pytest.mark.parametrize("text,want", CASES)
def test_each_case(m, text, want):
    assert m.match(text).matched == want


def test_negation_not_matched(m):
    r = m.match("no fever")
    assert r.matched == [] and r.negated == ["high_fever"]
    r = m.match("I dont have a fever, but cough")
    assert r.matched == ["cough"] and r.negated == ["high_fever"]
    assert m.match("no chest pain").matched == []


def test_nodal_skin_eruptions_not_treated_as_negation(m):
    assert m.match("nodal skin eruptions").matched == ["nodal_skin_eruptions"]


def test_vague_or_unknown_is_unmatched_not_guessed(m):
    for text in ["pain", "feeling thirsty", "frequent urination", "couch", "xyzzy"]:
        r = m.match(text)
        assert r.matched == [] and r.unmatched, text


def test_pain_never_silently_becomes_a_specific_symptom(m):
    # token_set_ratio would score "pain" vs "chest pain" at 100; we must not.
    assert m.match("pain").matched == []
    assert m.match("my pain").matched == []


def test_output_deduplicated_and_ordered(m):
    assert m.match("cough, coughing, dry cough, headache").matched == ["cough", "headache"]


def test_empty_input(m):
    r = m.match("  ,, ; ")
    assert r.matched == [] and r.unmatched == []


def test_synonyms_valid_against_vocab():
    vocab = json.loads((VOCAB_DIR / "symptoms.json").read_text())
    syn = json.loads((VOCAB_DIR / "synonyms.json").read_text())
    SymptomMatcher(vocab, syn)  # raises on unknown target or a phrase mapped to two symptoms
    assert all(k in vocab for k in syn)


def test_norm_phrase():
    assert norm_phrase("Can't  breathe!") == "cant breathe"
    assert norm_phrase("toxic_look_(typhos)") == "toxic look typhos"


@pytest.mark.parametrize(
    "text,want",
    [
        ("throwing up blood", ["stomach_bleeding"]),
        ("sputum with blood", ["blood_in_sputum"]),
        ("unconscious", ["coma"]),
        ("cant catch my breath", ["breathlessness"]),
        ("my chest hurts", ["chest_pain"]),
        ("weakness in left arm", ["weakness_of_one_body_side"]),
        ("stiffness in my neck", ["stiff_neck"]),
        ("cant breathe through my nose", ["congestion"]),
        ("no fever. chest pain", ["chest_pain"]),  # a full stop ends the negation
        ("no relief from chest pain", ["chest_pain"]),  # negation does not reach across "relief"
        ("no improvement in cough", ["cough"]),
        ("no fever or cough", []),
    ],
)
def test_review_regressions(m, text, want):
    assert m.match(text).matched == want


def test_negation_phrase_with_no_match_goes_to_unmatched(m):
    r = m.match("not breathing properly")
    assert r.matched == [] and r.negated == [] and r.unmatched == ["not breathing properly"]


def test_fuzzy_does_not_cross_body_parts(m):
    assert m.match("lip pain").matched == []
    assert m.match("knee rain").matched == ["knee_pain"]
