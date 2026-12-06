"""Inference: free text or symptom list -> top-k conditions, confidence, follow-ups, red flags."""

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import sklearn

from mediscan.constants import (
    DISCLAIMER,
    EMERGENCY_PATTERN,
    FOLLOWUP_EXCLUDED,
    QUESTION_TEMPLATES,
    RED_FLAG_COMBOS,
    RED_FLAG_EMERGENCY,
    RED_FLAG_SYMPTOMS,
    SYMPTOM_LABELS,
)
from mediscan.features import SymptomEncoder
from mediscan.select_model import apply_temperature, confidence_flag
from mediscan.text_match import SymptomMatcher

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT = ROOT / "models" / "mediscan_v1.joblib"
MIN_GAIN = 0.02  # nats; below this a follow-up question is noise
NO_MATCH_MESSAGE = "No known symptoms were recognised. Try rephrasing or pick from the list."


@dataclass
class PredictionResult:
    predictions: list[dict] = field(default_factory=list)  # [{disease, probability}], descending
    matched_symptoms: list[str] = field(default_factory=list)
    unmatched_inputs: list[str] = field(default_factory=list)
    confidence: str = "low"  # low | medium | high
    followup_questions: list[str] = field(default_factory=list)
    followups: list[dict] = field(default_factory=list)  # [{symptom, question}]
    urgency: str | None = None  # 'emergency' | 'urgent' | None
    red_flags: list[str] = field(default_factory=list)
    message: str = ""
    disclaimer: str = DISCLAIMER

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def label_for(symptom: str) -> str:
    return SYMPTOM_LABELS.get(symptom, symptom.replace("_", " "))


def question_for(symptom: str) -> str:
    return QUESTION_TEMPLATES.get(symptom, f"Do you also have {label_for(symptom)}?")


class Predictor:
    def __init__(self, artifact: dict, matcher: SymptomMatcher | None = None):
        if artifact["sklearn_version"] != sklearn.__version__:
            warnings.warn(
                f"artifact trained with scikit-learn {artifact['sklearn_version']}, "
                f"running {sklearn.__version__}",
                stacklevel=2,
            )
        self.a = artifact
        self.model = artifact["model"]
        self.encoder = SymptomEncoder.from_dict(artifact["encoder"])
        self.classes = list(artifact["classes_"])
        self.profile = np.asarray(artifact["disease_symptom_profile"])
        self.T = artifact["temperature"]
        self.conf = artifact["confidence"]
        self.matcher = matcher or SymptomMatcher.from_files()

    @classmethod
    def load(cls, path: str | Path = DEFAULT_ARTIFACT) -> "Predictor":
        return cls(joblib.load(path))

    @property
    def symptoms(self) -> list[str]:
        return self.encoder.vocab

    def _proba(self, x: np.ndarray) -> np.ndarray:
        p = np.zeros((1, len(self.classes)))
        p[:, self.model.classes_] = self.model.predict_proba(x)
        return apply_temperature(p, self.T)[0]

    def _confidence(self, p: np.ndarray, n_symptoms: int, top_idx: int, x: np.ndarray) -> str:
        top2 = np.sort(p)[-2:]
        unseen = bool((x[0].astype(bool) & (self.profile[top_idx] == 0)).any())
        return confidence_flag(top2[1], top2[1] - top2[0], n_symptoms, unseen, self.conf)

    def _red_flags(self, names: list[str], raw_text: str | None, unmatched: list[str]):
        """(flags, urgency): vocabulary symptoms, symptom combinations, emergency wording."""
        have = set(names)
        flags = sorted(have & RED_FLAG_SYMPTOMS)
        flags += [label for combo, label in RED_FLAG_COMBOS if combo <= have]
        texts = ([raw_text] if raw_text else []) + list(unmatched)
        for t in texts:
            flags += [f"wording: '{m.group(0)}'" for m in re.finditer(EMERGENCY_PATTERN, t.lower())]
        flags = list(dict.fromkeys(flags))
        emergency = (
            have & RED_FLAG_EMERGENCY
            or any(combo <= have for combo, _ in RED_FLAG_COMBOS)
            or any(f.startswith("wording:") for f in flags)
        )
        urgency = "emergency" if emergency else ("urgent" if flags else None)
        return flags, urgency

    def predict_topk(
        self, symptoms: list[str] | str, k: int = 5, extra_text: str | None = None
    ) -> PredictionResult:
        """`extra_text` (list input only) is scanned for emergency wording, nothing else."""
        if k < 1:
            raise ValueError("k must be >= 1")
        raw = symptoms if isinstance(symptoms, str) else None
        if raw is not None:
            r = self.matcher.match(raw)
            names, unmatched = r.matched, list(r.unmatched)
        else:
            x_, unknown = self.encoder.transform([list(symptoms)], return_unknown=True)
            names, unmatched = self.encoder.inverse_transform(x_)[0], unknown[0]
        res = PredictionResult(matched_symptoms=names, unmatched_inputs=unmatched)
        res.red_flags, res.urgency = self._red_flags(names, raw or extra_text, unmatched)
        if not names:
            res.message = NO_MATCH_MESSAGE
            return res
        x = self.encoder.transform([names])
        p = self._proba(x)
        order = np.argsort(-p, kind="stable")[:k]
        res.predictions = [{"disease": self.classes[i], "probability": float(p[i])} for i in order]
        res.confidence = self._confidence(p, len(names), int(order[0]), x)
        # a settled answer needs no questions
        if res.confidence != "high" and p[order[0]] < 0.95:
            top = [self.classes[i] for i in order[:5]]
            res.followups = [
                {"symptom": s, "question": question_for(s)}
                for s in self.suggest_followups(names, top, n=3)
            ]
            res.followup_questions = [f["question"] for f in res.followups]
        return res

    def suggest_followups(
        self, symptoms: list[str], top_diseases: list[str], n: int = 3
    ) -> list[str]:
        """Unreported symptoms ranked by expected entropy reduction over the top candidates.

        A naive-Bayes heuristic on the stored P(symptom | disease); the model's own next
        prediction comes from the random forest, so the gain is approximate.
        """
        idx = [self.classes.index(d) for d in top_diseases if d in self.classes]
        if not idx:
            return []
        x = self.encoder.transform([list(symptoms)])
        p = self._proba(x)[idx]
        p = p / p.sum()
        prof = np.clip(self.profile[idx], 0.02, 0.98)  # P(s | d), smoothed
        h0 = _entropy(p)
        given = set(self.encoder.inverse_transform(x)[0])
        gains = []
        for j, s in enumerate(self.encoder.vocab):
            if s in given or s in FOLLOWUP_EXCLUDED:
                continue
            p_yes = float((p * prof[:, j]).sum())
            if not 0 < p_yes < 1:
                continue
            post_yes = p * prof[:, j] / p_yes
            post_no = p * (1 - prof[:, j]) / (1 - p_yes)
            gain = h0 - p_yes * _entropy(post_yes) - (1 - p_yes) * _entropy(post_no)
            # a red-flag symptom that a candidate disease shows is worth asking about first
            if s in RED_FLAG_SYMPTOMS and (prof[:, j] > 0.5).any():
                gain += 1.0
            gains.append((gain, s))
        gains.sort(key=lambda t: (-t[0], t[1]))
        return [s for g, s in gains[:n] if g >= MIN_GAIN]
