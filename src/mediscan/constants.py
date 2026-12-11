from pathlib import Path

DISCLAIMER = (
    "mediScan is an educational project and is not a medical device. Its output is not a "
    "diagnosis and must not replace advice from a qualified healthcare professional. If you "
    "have severe, worsening, or emergency symptoms (e.g., chest pain, difficulty breathing, "
    "confusion, severe bleeding), contact emergency services immediately."
)

# Two tiers (reviewed by Opus, decision.md D22). Emergency: call emergency services now.
RED_FLAG_EMERGENCY = frozenset(
    {
        "chest_pain",
        "breathlessness",
        "altered_sensorium",
        "coma",
        "slurred_speech",
        "weakness_of_one_body_side",
        "stomach_bleeding",
        "acute_liver_failure",
    }
)
# Urgent: see a doctor today.
RED_FLAG_URGENT = frozenset(
    {"bloody_stool", "blood_in_sputum", "toxic_look_(typhos)", "fluid_overload"}
)
RED_FLAG_SYMPTOMS = RED_FLAG_EMERGENCY | RED_FLAG_URGENT

# Symptom combinations that are worrying together although each alone is not.
RED_FLAG_COMBOS = [
    ({"high_fever", "stiff_neck"}, "fever with stiff neck"),
    ({"high_fever", "altered_sensorium"}, "fever with confusion"),
    ({"chest_pain", "sweating"}, "chest pain with sweating"),
    ({"dehydration", "sunken_eyes"}, "signs of severe dehydration"),
]

# Free-text wording that signals an emergency even when no vocabulary symptom matched.
EMERGENCY_PATTERN = (
    r"\b(faint\w*|pass(ed|ing)? out|unconscious|bleed\w*|can'?t breathe|cannot breathe|"
    r"seizure\w*|suicid\w*|face droop\w*|numb\w*)\b"
)

# Dataset names that read badly as a question; others fall back to underscores -> spaces.
SYMPTOM_LABELS = {
    "scurring": "scarring",
    "toxic_look_(typhos)": "a seriously ill appearance",
    "dischromic_patches": "discoloured skin patches",
}
QUESTION_TEMPLATES = {
    "family_history": "Does a close relative have a similar condition?",
    "history_of_alcohol_consumption": "Do you drink alcohol regularly?",
    "receiving_unsterile_injections": "Have you had injections with possibly unsterile equipment?",
    "receiving_blood_transfusion": "Have you had a blood transfusion?",
}
# Sensitive or risk-factor items are not asked as follow-ups.
FOLLOWUP_EXCLUDED = frozenset({"extra_marital_contacts"})


def find_root(marker: str = "data/vocab/symptoms.json") -> Path:
    """Locate project root whether running from src/ or installed into site-packages."""
    src_root = Path(__file__).resolve().parents[2]
    if (src_root / marker).exists():
        return src_root
    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if (candidate / marker).exists():
            return candidate
    return src_root
