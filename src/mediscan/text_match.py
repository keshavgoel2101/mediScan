"""Map free-text symptom descriptions to canonical symptom names.

Order per phrase: exact phrase lookup (synonyms + canonical names) -> word n-gram scan with
simple negation -> strict typo-tolerant fuzzy match. Anything not matched is returned as
unmatched so the user can correct it; nothing is guessed silently.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from rapidfuzz import fuzz, process

from mediscan.constants import find_root

ROOT = find_root()
DEFAULT_VOCAB = ROOT / "data" / "vocab" / "symptoms.json"
DEFAULT_SYNONYMS = ROOT / "data" / "vocab" / "synonyms.json"

NEGATIONS = {
    "no",
    "not",
    "without",
    "never",
    "dont",
    "doesnt",
    "didnt",
    "havent",
    "hasnt",
    "denies",
}
SEPARATORS = r"[,;.?!\n&]|\band\b|\bbut\b|\bhowever\b|\balthough\b|\bplus\b"
NEG_WINDOW = 4  # a negation word covers a symptom starting at most 3 tokens after it
NEG_RESET = {"relief", "improvement", "longer", "from", "change", "better", "worse"}
# Fuzzy matches must agree on body parts: "lip pain" must not become hip_joint_pain.
ANATOMY = {
    "head", "neck", "back", "chest", "stomach", "belly", "abdomen", "abdominal", "hip", "knee",
    "leg", "legs", "arm", "arms", "foot", "feet", "hand", "hands", "eye", "eyes", "ear", "ears",
    "nose", "nasal", "throat", "lip", "lips", "tongue", "face", "skin", "nail", "nails", "joint",
    "joints", "calf", "anal", "anus", "thyroid", "muscle", "muscles", "bladder", "urine",
}  # fmt: skip
FILLER = {
    "i", "ive", "im", "have", "having", "has", "got", "am", "feel", "feeling", "a", "an", "the",
    "my", "some", "very", "really", "severe", "bad", "terrible", "lot", "lots", "of", "extreme",
    "been", "is", "are", "with", "since", "yesterday", "today",
}  # fmt: skip
FUZZY_CUTOFF = 82  # tuned: all 23 test typos match; couch/tough/rough (80) do not
FUZZY_MARGIN = 3  # best and runner-up (different symptom) closer than this -> ambiguous
FUZZY_MIN_LEN = 5


def norm_phrase(text: str) -> str:
    text = text.lower().replace("'", "").replace("’", "")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text)).strip()


@dataclass
class MatchResult:
    matched: list[str] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)
    negated: list[str] = field(default_factory=list)


class SymptomMatcher:
    def __init__(self, vocab: list[str], synonyms: dict[str, list[str]]):
        self.vocab = list(vocab)
        self.keys: dict[str, str] = {}
        for canon in self.vocab:
            self._add(norm_phrase(canon), canon)
        for canon, phrases in synonyms.items():
            if canon not in self.vocab:
                raise ValueError(f"Synonym target '{canon}' is not in the vocabulary")
            for p in phrases:
                self._add(norm_phrase(p), canon)
        self.max_n = max(len(k.split()) for k in self.keys)
        # keys containing " and " must survive splitting on "and"
        self._protected = sorted(
            (k for k in self.keys if " and " in f" {k} "), key=len, reverse=True
        )
        self._fuzzy_keys = [k for k in self.keys if len(k) >= FUZZY_MIN_LEN]

    def _add(self, key: str, canon: str) -> None:
        if self.keys.setdefault(key, canon) != canon:
            raise ValueError(f"Phrase '{key}' maps to both '{self.keys[key]}' and '{canon}'")

    @classmethod
    def from_files(cls, vocab_path=DEFAULT_VOCAB, synonyms_path=DEFAULT_SYNONYMS):
        return cls(
            json.loads(Path(vocab_path).read_text()), json.loads(Path(synonyms_path).read_text())
        )

    def _split(self, text: str) -> list[str]:
        text = text.lower().replace("’", "'")
        marks = {}
        for i, k in enumerate(self._protected):  # swap protected "x and y" for a placeholder
            tok = f"\x00{i}\x00"
            pat = re.compile(r"\b" + r"[\s_]+".join(map(re.escape, k.split())) + r"\b")
            if pat.search(text):
                marks[tok] = k
                text = pat.sub(tok, text)
        parts = [p for p in re.split(SEPARATORS, text) if p.strip()]
        return [re.sub(r"\x00\d+\x00", lambda m: marks[m.group(0)], p) for p in parts]

    def _fuzzy(self, phrase: str) -> str | None:
        q = " ".join(t for t in phrase.split() if t not in FILLER)
        if len(q) < FUZZY_MIN_LEN:
            return None
        hits = process.extract(
            q, self._fuzzy_keys, scorer=fuzz.ratio, limit=5, score_cutoff=FUZZY_CUTOFF
        )
        if not hits:
            return None
        body = {t for t in q.split() if t in ANATOMY}
        hits = [h for h in hits if {t for t in h[0].split() if t in ANATOMY} == body]
        if not hits:
            return None
        best_key, best, _ = hits[0]
        for key, score, _ in hits[1:]:
            if self.keys[key] != self.keys[best_key] and score >= best - FUZZY_MARGIN:
                return None
        return self.keys[best_key]

    def match(self, text: str) -> MatchResult:
        res = MatchResult()
        for raw in self._split(text):
            phrase = norm_phrase(raw)
            if not phrase:
                continue
            tokens, i, neg_left, found = phrase.split(), 0, 0, False
            while i < len(tokens):
                for n in range(min(self.max_n, len(tokens) - i), 0, -1):
                    key = " ".join(tokens[i : i + n])
                    if key in self.keys:
                        canon = self.keys[key]
                        bucket = res.negated if neg_left > 0 else res.matched
                        if canon not in bucket:
                            bucket.append(canon)
                        found, i = True, i + n
                        neg_left = max(neg_left - n, 0)
                        break
                else:
                    if tokens[i] in NEGATIONS:
                        neg_left = NEG_WINDOW
                    elif tokens[i] in NEG_RESET:
                        neg_left = 0
                    else:
                        neg_left = max(neg_left - 1, 0)
                    i += 1
            if found:
                continue
            if tokens[0] in NEGATIONS:  # e.g. "not breathing properly": show it, don't guess
                res.unmatched.append(phrase)
                continue
            canon = self._fuzzy(phrase)
            if canon:
                if canon not in res.matched:
                    res.matched.append(canon)
            else:
                res.unmatched.append(phrase)
        res.negated = [n for n in res.negated if n not in res.matched]
        return res


_default: SymptomMatcher | None = None


def match_symptoms(text: str) -> tuple[list[str], list[str]]:
    """Convenience wrapper: (matched canonical symptoms, unmatched phrases)."""
    global _default
    if _default is None:
        _default = SymptomMatcher.from_files()
    r = _default.match(text)
    return r.matched, r.unmatched
