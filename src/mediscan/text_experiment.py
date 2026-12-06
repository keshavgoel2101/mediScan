"""Phase 10 (stretch): free-text experiments on Symptom2Disease.

    PYTHONPATH=src python -m mediscan.text_experiment

1. Baseline: TF-IDF (1-2 grams) + logistic regression, stratified 5-fold CV on the 24 text classes.
2. Bridge (out-of-distribution test): run each text through the symptom matcher, then the
   structured model, and score top-k against the mapped disease. The structured model never saw
   this text style, and the matcher was never tuned on it.
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from mediscan.predict import Predictor

log = logging.getLogger(__name__)

# Symptom2Disease label -> Option A (Training.csv) label. All 24 classes overlap.
LABEL_MAP = {
    "Psoriasis": "Psoriasis", "Varicose Veins": "Varicose veins", "Typhoid": "Typhoid",
    "Chicken pox": "Chicken pox", "Impetigo": "Impetigo", "Dengue": "Dengue",
    "Fungal infection": "Fungal infection", "Common Cold": "Common Cold",
    "Pneumonia": "Pneumonia", "Dimorphic Hemorrhoids": "Dimorphic hemmorhoids(piles)",
    "Arthritis": "Arthritis", "Acne": "Acne", "Bronchial Asthma": "Bronchial Asthma",
    "Hypertension": "Hypertension", "Migraine": "Migraine",
    "Cervical spondylosis": "Cervical spondylosis", "Jaundice": "Jaundice", "Malaria": "Malaria",
    "urinary tract infection": "Urinary tract infection", "allergy": "Allergy",
    "gastroesophageal reflux disease": "GERD", "drug reaction": "Drug Reaction",
    "peptic ulcer disease": "Peptic ulcer diseae", "diabetes": "Diabetes",
}  # fmt: skip
TOP_KS = (1, 3, 5)


def topk(ranks: np.ndarray) -> dict:
    return {f"top{k}": float((ranks < k).mean()) for k in TOP_KS}


def baseline(df: pd.DataFrame, seed: int) -> dict:
    pipe = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(C=10, max_iter=2000),
    )
    y = df["label"].to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    proba = cross_val_predict(pipe, df["text"], y, cv=cv, method="predict_proba")
    classes = np.array(sorted(set(y)))
    true = np.searchsorted(classes, y)
    ranks = (proba > proba[np.arange(len(y)), true][:, None]).sum(1)
    return topk(ranks)


def bridge(df: pd.DataFrame, pred: Predictor) -> dict:
    ranks, n_matched, n_symptoms = [], 0, []
    for text, label in zip(df["text"], df["label"]):
        res = pred.predict_topk(text, k=len(pred.classes))
        n_symptoms.append(len(res.matched_symptoms))
        if not res.predictions:
            ranks.append(len(pred.classes))  # nothing matched: counts as a miss
            continue
        n_matched += 1
        names = [p["disease"] for p in res.predictions]
        ranks.append(names.index(LABEL_MAP[label]))
    ranks = np.array(ranks)
    has = np.array(n_symptoms) > 0
    return {
        "all_rows": topk(ranks),
        "rows_with_matches": topk(ranks[has]),
        "coverage": n_matched / len(df),
        "mean_matched_symptoms": float(np.mean(n_symptoms)),
        "mean_matched_given_match": float(np.mean(np.array(n_symptoms)[has])),
        "per_disease_top3": {
            d: float((ranks[(df["label"] == d).to_numpy()] < 3).mean()) for d in LABEL_MAP
        },
    }


def run(args) -> dict:
    df = pd.read_csv(args.data)[["label", "text"]].dropna()
    assert set(df["label"]) <= set(LABEL_MAP), "unmapped label"
    out = {
        "n_rows": len(df),
        "n_unique_texts": int(df["text"].nunique()),
        "baseline_tfidf_logreg_cv5": baseline(df, args.seed),
        "bridge_matcher_plus_structured_model": bridge(df, Predictor.load(args.model)),
    }
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    log.info(json.dumps({k: v for k, v in out.items()}, indent=1)[:1500])
    return out


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", default="data/raw/Symptom2Disease.csv")
    p.add_argument("--model", default="models/mediscan_v1.joblib")
    p.add_argument("--out", default="reports/text_experiment.json")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return run(args)


if __name__ == "__main__":
    main()
