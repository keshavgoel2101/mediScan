# mediScan

[![CI](https://github.com/keshavgoel2101/mediScan/actions/workflows/ci.yml/badge.svg)](https://github.com/keshavgoel2101/mediScan/actions/workflows/ci.yml)

**Live Demo:** https://mediscan-4287mveny9ze2thmfemymz.streamlit.app/

Educational ML project: enter symptoms, get the **top-k conditions consistent with them**, a confidence flag, follow-up questions and a red-flag banner (limited keyword list).

> mediScan is an educational project and is not a medical device. Its output is not a diagnosis and must not replace advice from a qualified healthcare professional. If you have severe, worsening, or emergency symptoms (e.g., chest pain, difficulty breathing, confusion, severe bleeding), contact emergency services immediately.

## Quickstart
`models/mediscan_v1.joblib` is included in the repo, so you can run the app immediately after installing:
```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev,app]"
PYTHONPATH=src streamlit run app/streamlit_app.py   # UI
PYTHONPATH=src uvicorn mediscan.api:app --reload    # optional REST API (/predict, /symptoms, /health)
pytest -q --cov=mediscan && ruff check .
```

To retrain from scratch (requires raw data; see `data/raw/README.md`):
```bash
PYTHONPATH=src python -m mediscan.data              # clean + dedupe -> data/processed/clean.csv
PYTHONPATH=src python -m mediscan.train             # baseline CV  -> reports/metrics.json
PYTHONPATH=src python -m mediscan.evaluate          # robustness   -> reports/model_comparison.md (~4 min)
PYTHONPATH=src python -m mediscan.select_model      # select, calibrate, save models/mediscan_v1.joblib
PYTHONPATH=src python -m mediscan.text_experiment   # optional: needs data/raw/Symptom2Disease.csv
```

## Results
Random forest + temperature scaling, cross-validated on 304 unique rows (see `models/model_card.md`). Clean-input accuracy (~100%) is a ceiling caused by near-duplicate synthetic rows; the meaningful numbers are with fewer symptoms:

| Symptoms given | top-1 | top-3 |
|---|---|---|
| all but 2 | 95.6% | 100% |
| 3 | 69.9% | 85.7% |
| 2 | 57.1% | 76.0% |
| 1 | 39.6% | 54.3% |

## Free text (stretch)
Symptom2Disease experiment: matcher + structured model reaches 60% top-3 on 1,200 unseen texts (68% where a symptom was recognised); see `reports/text_experiment.md`.

## Limitations
No external validation: numbers come from randomly dropping symptoms from synthetic rows (`models/model_card.md`); real-world accuracy is unknown and expected to be much lower.
Synthetic, balanced data with 41 diseases; probabilities are not real-world likelihoods; few symptoms give weak rankings; XGBoost needs `brew install libomp`. See `reports/data_findings.md` and `reports/model_comparison.md`.

## Privacy
Symptom inputs are not logged or stored by mediScan, and `.streamlit/config.toml` turns off Streamlit's usage statistics.

## Layout
`src/mediscan/` (data, features, text_match, models, train, evaluate, select_model, predict, api), `app/streamlit_app.py`, `data/vocab/`, `reports/`, `models/`, `tests/`.
