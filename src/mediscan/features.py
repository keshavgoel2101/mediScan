"""Fixed-vocabulary multi-hot encoding shared by training and inference."""

import json
from pathlib import Path

import numpy as np

from mediscan.data import normalize_symptom


class SymptomEncoder:
    """Maps lists of symptom names to 0/1 vectors with a fixed column order."""

    def __init__(self, vocab: list[str]):
        if len(set(vocab)) != len(vocab):
            raise ValueError("Vocabulary contains duplicates")
        self.vocab = list(vocab)
        self._index = {s: i for i, s in enumerate(self.vocab)}

    @classmethod
    def from_file(cls, path: str | Path) -> "SymptomEncoder":
        return cls(json.loads(Path(path).read_text()))

    def to_dict(self) -> dict:
        return {"vocab": self.vocab}

    @classmethod
    def from_dict(cls, d: dict) -> "SymptomEncoder":
        return cls(d["vocab"])

    def transform(
        self, rows: list[list[str]], return_unknown: bool = False
    ) -> np.ndarray | tuple[np.ndarray, list[list[str]]]:
        """Encode rows of symptom names. Unknown names are dropped (and optionally returned)."""
        X = np.zeros((len(rows), len(self.vocab)), dtype=np.int8)
        unknown: list[list[str]] = []
        for r, symptoms in enumerate(rows):
            bad = []
            for name in symptoms:
                i = self._index.get(normalize_symptom(name))
                if i is None:
                    bad.append(name)
                else:
                    X[r, i] = 1
            unknown.append(bad)
        return (X, unknown) if return_unknown else X

    def inverse_transform(self, X: np.ndarray) -> list[list[str]]:
        return [[self.vocab[i] for i in np.flatnonzero(row)] for row in np.atleast_2d(X)]
