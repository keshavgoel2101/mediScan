"""Load, clean and deduplicate the symptom dataset (wide binary format)."""

import json
import logging
import re
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

LABEL = "prognosis"

# Disease names with real typos that normalization alone cannot fix.
DISEASE_FIX_MAP = {
    "(vertigo) Paroymsal Positional Vertigo": "(vertigo) Paroxysmal Positional Vertigo",
    "hepatitis A": "Hepatitis A",
}


def normalize_symptom(name: str) -> str:
    """'dischromic _patches' / 'spotting_ urination' -> snake_case without stray spaces."""
    name = re.sub(r"\.\d+$", "", name.strip())  # pandas suffix for duplicate headers
    name = re.sub(r"\s+", "_", name.strip().lower())
    return re.sub(r"_+", "_", name).strip("_")


def normalize_disease(name: str) -> str:
    name = re.sub(r"\s+", " ", str(name).strip())
    return DISEASE_FIX_MAP.get(name, name)


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read a wide-binary CSV (one 0/1 column per symptom + `prognosis`)."""
    df = pd.read_csv(path)
    unnamed = [c for c in df.columns if c.startswith("Unnamed:")]
    if unnamed:
        if not df[unnamed].isna().all().all():
            raise ValueError(f"Unnamed columns contain data: {unnamed}")
        df = df.drop(columns=unnamed)
    if LABEL not in df.columns:
        raise ValueError(
            f"Expected a '{LABEL}' column; got format with columns {list(df.columns)[:5]}..."
        )
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize names, validate 0/1, merge columns that collide after normalization."""
    symptoms = {}
    for col in df.columns:
        if col == LABEL:
            continue
        key = normalize_symptom(col)
        raw_vals = df[col]
        if raw_vals.isna().any() or not raw_vals.isin([0, 1]).all():
            raise ValueError(f"Column '{col}' must be binary 0/1 with no missing values")
        vals = raw_vals.astype(int)
        symptoms[key] = vals if key not in symptoms else symptoms[key] | vals
    out = pd.DataFrame(symptoms)
    out = out[sorted(out.columns)].astype("int8")
    if df[LABEL].isna().any():
        raise ValueError("Missing values in label column")
    out[LABEL] = df[LABEL].map(normalize_disease)
    return out


def dedupe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop exact duplicate rows; return the unique table and counts."""
    unique = df.drop_duplicates().reset_index(drop=True)
    stats = {
        "n_raw": len(df),
        "n_unique": len(unique),
        "unique_per_class": unique[LABEL].value_counts().sort_index().to_dict(),
    }
    log.info("rows: raw=%d unique=%d", stats["n_raw"], stats["n_unique"])
    return unique, stats


def find_conflicts(df: pd.DataFrame) -> pd.DataFrame:
    """Identical symptom sets labeled with more than one disease."""
    sym = [c for c in df.columns if c != LABEL]
    key = df[sym].astype(str).agg("".join, axis=1)
    n_labels = df.groupby(key)[LABEL].nunique()
    return df[key.map(n_labels) > 1]


def build_clean(raw_path: str | Path, clean_path: str | Path, vocab_path: str | Path) -> dict:
    """Full Phase 1 pipeline. Writes clean CSV + symptoms.json, returns stats."""
    df = clean(load_raw(raw_path))
    unique, stats = dedupe(df)
    stats["n_symptoms"] = len([c for c in unique.columns if c != LABEL])
    stats["n_diseases"] = unique[LABEL].nunique()
    stats["n_conflicting_rows"] = len(find_conflicts(unique))
    Path(clean_path).parent.mkdir(parents=True, exist_ok=True)
    Path(vocab_path).parent.mkdir(parents=True, exist_ok=True)
    unique.to_csv(clean_path, index=False)
    Path(vocab_path).write_text(
        json.dumps([c for c in unique.columns if c != LABEL], indent=1) + "\n"
    )
    return stats


if __name__ == "__main__":
    import sys

    import yaml

    logging.basicConfig(level=logging.INFO)
    paths = yaml.safe_load(Path("config.yaml").read_text())["paths"]
    s = build_clean(paths["raw_train"], paths["clean"], paths["symptoms"])
    print({k: v for k, v in s.items() if k != "unique_per_class"})
    sys.exit(0)
