# mediScan: Project Plan

> **mediScan** is an educational ML project. It takes a user's reported symptoms and returns the **top-k most likely diseases with probabilities**, plus suggested follow-up symptoms to ask about.
> It is **not** a medical device and does **not** give a diagnosis.

- **Working dir:** `/Users/keshavgoyal/Desktop/mediScan`
- **Executor:** Sonnet 5.5 by default. Steps that need Opus 5.5 are marked **[OPUS]** (see §5).
- **Note:** dataset names and file layouts below come from memory. Verify them against Kaggle when downloading.

---

## 1. Scope and Assumptions

### 1.1 In scope
- Input is a set of symptoms. Users pick them from a fixed list or type free text that gets matched to that list.
- Output is the **top-3 to top-5 conditions** with calibrated probabilities, a confidence flag, and 1 to 3 suggested follow-up symptoms.
- Pieces: a reproducible training pipeline, a saved model artifact, a Python inference module, a Streamlit UI and an optional FastAPI REST API.
- Honest evaluation that shows the dataset's limits.

### 1.2 Out of scope
- Real clinical use, triage, treatment advice, or prescriptions.
- Patient data, accounts, or data persistence. Nothing is stored.
- Demographics, vitals, lab results, imaging.
- Deep NLP or LLM-based diagnosis. A small text baseline is a stretch goal only.

### 1.3 Assumptions
- Solo developer on a laptop. Everything trains on CPU in seconds or minutes.
- Datasets are public Kaggle datasets downloaded by hand into `data/raw/`. Raw data is never committed.
- The model is a **ranking aid**: its output is "conditions consistent with these symptoms", not "you have X".

### 1.4 Disclaimer (required in the README, the UI, and every API response)
> "mediScan is an educational project and is not a medical device. Its output is not a diagnosis and must not replace advice from a qualified healthcare professional. If you have severe, worsening, or emergency symptoms (e.g., chest pain, difficulty breathing, confusion, severe bleeding), contact emergency services immediately."

Store this text **once** in `src/mediscan/constants.py` as `DISCLAIMER`. Do not duplicate it anywhere.

---

## 2. Dataset Options

### 2.1 Option A (PRIMARY): Kaggle "Disease Symptom Prediction"
- Found as *"Disease Prediction Using Machine Learning"* (`Training.csv` / `Testing.csv`, 132 binary symptom columns plus `prognosis`) or *"Disease Symptom Prediction"* by itachi9604 (`dataset.csv` with `Symptom_1..Symptom_17`, plus `Symptom-severity.csv`, `symptom_Description.csv`, `symptom_precaution.csv`).
- About **41 diseases** and about **131 to 132 symptoms**. Roughly 4,920 rows, balanced at about 120 per class.
- **Recommendation:** use the itachi9604 version. It ships severity weights, descriptions and precautions, which are useful for the UI. Convert it to the multi-hot form. If only `Training.csv` is available, use that; the loader handles both.

**Caveats. Read these before trusting any metric.**

| Issue | What happens | Mitigation |
|---|---|---|
| Synthetic / templated | Rows are generated from a disease-to-symptom template, so they are near-deterministic | Expect ~100% accuracy. Treat it as a **signal of leakage or triviality, not success** |
| Massive duplication | Most of the ~4,920 rows are exact duplicates (often only a few hundred unique symptom sets) | **Deduplicate before splitting**. Report both raw and unique row counts |
| Train/test leakage | The provided `Testing.csv` rows also appear in train | Ignore the provided split. Make your own split on **deduplicated** data |
| Perfect separability | Many diseases have a unique "signature" symptom | Run robustness tests: symptom dropout and noise injection (Phase 4) |
| Balanced classes | Uniform priors do not reflect real prevalence | Document it. Never present the probabilities as real-world likelihood |
| Dirty strings | Leading spaces, underscores, typos (`dischromic _patches`, `spotting_ urination`) | Normalize names into a single canonical vocabulary |
| Near-identical diseases | E.g., hepatitis variants share most symptoms | Look at the confusion matrix. Top-3 is the meaningful metric |

### 2.2 Option B (STRETCH): Symptom2Disease (Kaggle, free text)
- About 1,200 natural-language symptom descriptions across 24 diseases (~50 per class).
- Good for testing **free-text input**: TF-IDF plus Logistic Regression baseline, or mapping text to the Option A vocabulary.
- Caveats: small, one text style, and the labels only partly overlap with Option A. Build an explicit label mapping table and evaluate only on overlapping classes.

### 2.3 Other datasets (mention only, do not use for now)
- Columbia "Disease-Symptom Knowledge Base": more realistic co-occurrence weights, but noisier and needs scraping.
- DDXPlus (synthetic, ~1.3M patients, 49 pathologies, includes demographics and evidence questions): a good later upgrade for follow-up questions, but much bigger.

**Decision:** Option A is primary. Option B is an optional stretch (Phase 10).

---

## 3. Repo Structure, Tech Stack, Environment

### 3.1 Tech stack
- **Python 3.11 or 3.12**, pinned with `uv` or `pyenv`. Check the system Python version first; very new versions may lack wheels for scikit-learn or XGBoost.
- Core: `pandas`, `numpy`, `scikit-learn`, `joblib`
- Optional model: `xgboost` (`lightgbm` only if XGBoost causes problems)
- Fuzzy matching: `rapidfuzz`
- UI: **Streamlit** (primary). API: **FastAPI** + `uvicorn` + `pydantic` (optional).
- Plots: `matplotlib`
- Dev tools: `pytest`, `ruff`, `pre-commit` (optional)
- Config: one `config.yaml` read with `pyyaml`. No Hydra.

### 3.2 Repo layout
```
mediScan/
├── README.md
├── plan.md
├── pyproject.toml            # deps + ruff + pytest config
├── .gitignore                # data/raw, data/processed, models/*.joblib, .venv, __pycache__, reports/figures
├── config.yaml               # paths, seed, cv folds, top_k, model params
├── data/
│   ├── raw/                  # user-downloaded CSVs (gitignored), + README.md with download instructions
│   ├── processed/            # cleaned parquet/csv (gitignored)
│   └── vocab/
│       ├── symptoms.json     # canonical symptom list (committed)
│       └── synonyms.json     # synonym -> canonical map (committed, hand-curated)
├── notebooks/
│   └── 01_eda.ipynb          # exploration only; no logic the pipeline depends on
├── src/mediscan/
│   ├── __init__.py
│   ├── constants.py          # DISCLAIMER, RED_FLAG_SYMPTOMS, paths
│   ├── config.py             # load config.yaml
│   ├── data.py               # load_raw(), clean(), dedupe(), to_multihot()
│   ├── features.py           # SymptomEncoder (fit/transform), vocab handling
│   ├── text_match.py         # free text -> canonical symptoms (synonyms + rapidfuzz)
│   ├── models.py             # model factory: get_model(name, params)
│   ├── evaluate.py           # CV, top-k accuracy, per-class report, calibration, robustness
│   ├── train.py              # CLI: python -m mediscan.train
│   ├── predict.py            # Predictor: load artifact, predict_topk(), suggest_followups()
│   └── api.py                # FastAPI app (optional)
├── app/
│   └── streamlit_app.py
├── models/                   # saved artifacts (gitignored except model_card.md)
│   └── model_card.md
├── reports/
│   ├── metrics.json
│   ├── model_comparison.md
│   └── figures/
└── tests/
    ├── conftest.py           # tiny synthetic fixture dataset
    ├── test_data.py
    ├── test_features.py
    ├── test_text_match.py
    ├── test_predict.py
    └── test_api.py
```

### 3.3 Environment setup (Phase 0)
```bash
cd /Users/keshavgoyal/Desktop/mediScan
git init
uv venv --python 3.12 && source .venv/bin/activate     # or: pyenv install 3.12 && python -m venv .venv
uv pip install -e ".[dev,app]"
```
`pyproject.toml` extras: `dev` (pytest, ruff), `app` (streamlit, fastapi, uvicorn), `boost` (xgboost).

---

## 4. Phases

Each phase lists **Goal, Tasks, Deliverables, Acceptance**. Do them in order. Commit after each phase with a message like `phase N: <summary>`.

### Phase 0: Bootstrap (Sonnet)
**Goal:** an empty project that installs, lints, and runs tests.
**Tasks**
1. `git init`. Create the folder tree, `.gitignore`, `pyproject.toml` (package `mediscan` under `src/`), and `config.yaml` with `seed: 42`, `cv_folds: 5`, `top_k: 5`, and paths.
2. Add `constants.py` with `DISCLAIMER` and a placeholder `RED_FLAG_SYMPTOMS`.
3. Add `data/raw/README.md` with exact Kaggle download steps, expected filenames, and the license note.
4. Add one trivial test (`test_import`).

**Acceptance:** `pip install -e .` succeeds. `pytest` passes. `ruff check .` is clean. `python -c "import mediscan"` works.

### Phase 1: Data Exploration and Cleaning (Sonnet; Opus reviews findings)
**Goal:** understand the dataset and produce one clean, deduplicated canonical table.
**Tasks**
1. `data.load_raw(path)` detects the format (wide-binary `Training.csv` or list-format `dataset.csv`) and returns a long `(row_id, disease, symptom)` table.
2. `data.clean()`: strip whitespace, lowercase, collapse spaces and double underscores to a single `_`, fix known typos via an explicit `FIX_MAP`, strip disease names, drop empty symptoms.
3. `data.to_multihot()` produces one 0/1 column per canonical symptom plus `disease`.
4. `data.dedupe()` drops exact duplicate rows and logs `n_raw`, `n_unique`, and unique count per class.
5. Check for **conflicting rows** (same symptom set, different diseases). Log them and keep them; they are real ambiguity.
6. Write `data/vocab/symptoms.json` (sorted) and `data/processed/clean.csv` (CSV, not parquet, to avoid a pyarrow dependency for 304 rows). Done: 131 symptoms, 41 diseases, 304 unique rows.
7. EDA notebook: class counts (raw vs unique), symptoms-per-row histogram, symptom frequency, disease × symptom heatmap, list of "signature" symptoms.
8. Write `reports/data_findings.md` with counts and caveats.

**Acceptance:**
- Re-running is deterministic.
- No symptom name contains spaces or a leading/trailing `_`.
- The unique-row count is reported.
- `tests/test_data.py` covers cleaning on a small fixture, including a typo and a duplicate.
- **[OPUS]** reviews `data_findings.md` and confirms the leakage, duplication and conflict analysis before Phase 3.

### Phase 2: Feature Encoding and Free-Text Matching (Sonnet; synonyms reviewed by Opus)
**Goal:** turn any user input into the exact model input vector.
**Tasks**
1. `features.SymptomEncoder`: `fit(vocab)`, `transform(list[list[str]]) -> np.ndarray` with fixed column order from `symptoms.json`. Unknown symptoms are dropped but returned in a separate `unknown` list. Serialize it with the model.
2. Optional `severity_sum` feature from `Symptom-severity.csv`, behind a config flag, default off. Ablation only.
3. `text_match.match_symptoms(text) -> (matched, unmatched)`:
   - split on commas, "and", semicolons, newlines
   - lowercase, strip punctuation
   - exact lookup in `synonyms.json` (e.g. `"tummy ache" -> "stomach_pain"`)
   - exact match against canonical names with `_` replaced by spaces
   - otherwise `rapidfuzz.process.extractOne` with `token_set_ratio`, cutoff starting at 85 (tune on a small hand-written list)
   - return deduplicated canonical names
4. Write `synonyms.json` with ~50 to 100 common lay terms, starting with the most frequent symptoms.
5. Minimal negation handling: skip a phrase starting with `no `, `not `, or `without `. Document as a known limitation.

**Acceptance:**
- The encoder round-trips: `transform([["itching","skin_rash"]])` has exactly 2 ones at the right indices.
- At least 20 test phrases in `test_text_match.py` reach at least 90% correct mapping, including typos (`"head ache"`) and synonyms.
- `"no fever"` does not map to fever.
- **[OPUS]** reviews `synonyms.json` once for medically wrong mappings.

### Phase 3: Modeling Baselines (Sonnet)
**Goal:** train and compare simple models under a leakage-safe protocol.
**Tasks**
1. `models.get_model(name)` for:
   - `bernoulli_nb`: `BernoulliNB(alpha=1.0)`
   - `logreg`: `LogisticRegression(C=1.0, max_iter=2000)`
   - `random_forest`: `RandomForestClassifier(n_estimators=300, random_state=seed)`
   - `xgboost`: `XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, eval_metric="mlogloss")` with labels via `LabelEncoder`
   - `dummy`: `DummyClassifier(strategy="prior")` as a sanity floor
2. `train.py` CLI: `python -m mediscan.train --models all --data data/processed/clean.csv`
   - uses the **deduplicated** 304 rows (5-10 unique rows per disease; see `reports/data_findings.md`)
   - **no fixed holdout** (it would be about 60 rows, often 1 per class, and mostly adds noise). All evaluation is cross-validation on the 304 rows.
   - `RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=42)`. Five folds is the most the smallest class (5 unique rows) allows; if the data changes, use `min(5, min_class_count)` and log it.
   - the main alternative is leave-one-out on all 304 rows; use whichever runs fast enough, and report which one
   - any hyperparameter choice uses **nested CV** (inner loop selects, outer loop scores)
   - `Testing.csv` is only a pipeline smoke test, never a reported metric: 41 of its 42 rows are also in training
3. Save per-model CV results to `reports/metrics.json`.

**Acceptance:** one command trains all models in under 2 minutes, reproducibly. `dummy` scores about 1/41 top-1; if not, there is a bug.

### Phase 4: Evaluation and Robustness (Opus designs/interprets; Sonnet implements)
**Goal:** metrics that mean something even though the data is near-deterministic.
**Tasks (`evaluate.py`)**
1. Per model (repeated-CV mean ± std, with **bootstrap 95% confidence intervals** over the 304 rows): top-1/3/5 accuracy, macro precision/recall/F1 with a per-disease report, log loss, multi-class Brier score.
2. Confusion matrix from pooled out-of-fold predictions, saved to `reports/figures/confusion_<model>.png`, plus the 10 most-confused pairs.
3. Calibration: reliability diagram, expected calibration error (ECE), and `CalibratedClassifierCV(method="sigmoid", cv=3)` on the best one or two models.
4. **Robustness suite** on the held-out fold rows (corrupt only the validation rows, never the training rows). This is the **main evaluation**; clean-input CV accuracy is a ceiling, because 263 of the 304 unique rows are a subset of another row of the same disease, so even a deduplicated split leaves a near-copy of each test row in training:
   - symptom dropout: remove k = 1, 2, 3, ... positive symptoms per row, and plot accuracy against the number of symptoms given
   - noise injection (add 1 or 2 unrelated symptoms)
   - partial input (keep only 2 or 3 random symptoms)
   - report how often the predicted disease's symptom set contains the given symptoms
   - report separately: the 17 rows that are a subset of a row from a *different* disease (inherently ambiguous), and the liver group (Hepatitis A to E, Jaundice, Chronic cholestasis)
   - plot accuracy vs. corruption level for every model
5. **"Too perfect" checklist** if clean CV top-1 ≥ 99%:
   - assert train and validation rows share no identical rows in every fold
   - confirm the label or a proxy is not among the features
   - fit a depth-3 decision tree and print the rules
   - rank models by robustness and calibration, not clean accuracy
   - state in the model card that clean accuracy reflects synthetic data
6. Write `reports/model_comparison.md`: one table, robustness plots, a 5 to 10 line interpretation.

**Acceptance:** the no-overlap assertion is in code and passes. Every model has top-1, top-3, macro-F1, log loss, ECE and robustness curves. **[OPUS]** writes or reviews the interpretation.

### Phase 5: Model Selection and Saving (Opus decides; Sonnet implements)
**Selection rule, in order:**
1. Highest top-3 accuracy under 2-symptom dropout.
2. Lowest ECE.
3. Simplicity and interpretability.

BernoulliNB or calibrated LogReg are the likely winners; RF and XGB tend to be overconfident here.

**Tasks**
1. Retrain the chosen model (calibrated if that helped) on all 304 rows; its reported metrics are the nested-CV and robustness numbers from Phase 4 (there is no separate holdout).
2. Save `models/mediscan_v1.joblib`, a dict with: `model`, `encoder`, `classes_`, `version`, `trained_at`, `sklearn_version`, `data_hash`, `metrics`, and `disease_symptom_profile` (P(symptom | disease), used for follow-ups).
3. Write `models/model_card.md`: intended use, data, metrics (clean and robust), limitations, ethics, disclaimer.

**Acceptance:** loading in a fresh process reproduces the saved predictions on a fixed set of test inputs exactly. The model card states the rationale. Artifact under 50 MB.

### Phase 6: Inference Module (Sonnet; Opus designs follow-up logic)
**Goal:** one clean API used by both the UI and the REST layer.
```python
class Predictor:
    @classmethod
    def load(cls, path="models/mediscan_v1.joblib") -> "Predictor": ...
    def predict_topk(self, symptoms: list[str] | str, k: int = 5) -> PredictionResult: ...
    def suggest_followups(
        self, symptoms: list[str], top_diseases: list[str], n: int = 3
    ) -> list[str]: ...
```
`PredictionResult` holds: `predictions` (`[{disease, probability}]`, descending), `matched_symptoms`, `unmatched_inputs`, `confidence` (`low|medium|high`), `followup_questions`, `red_flags`, `disclaimer`.

Logic:
1. A string input goes through `text_match`; a list is normalized and validated against the vocabulary.
2. **Guardrails:** 0 matched symptoms returns no predictions and asks the user to rephrase. 1 matched symptom still predicts but forces `confidence="low"`.
3. Confidence rules (tune on calibration results): `high` if top-1 p ≥ 0.6 and margin to top-2 ≥ 0.3; `low` if top-1 p < 0.3 or fewer than 3 symptoms; else `medium`.
4. **Follow-ups (information gain, [OPUS] reviews):** over the top-5 candidates weighted by probability, score each unreported symptom by expected entropy reduction using the stored `P(s|disease)`. Return the top-n as `"Do you also have <symptom>?"`. Simpler fallback: symptoms whose `P(s|d)` varies most across the top-3 diseases.
5. **Red flags:** if any matched symptom is in `RED_FLAG_SYMPTOMS` (e.g. `chest_pain`, `breathlessness`, `altered_sensorium`, `coma`, `stomach_bleeding`, `blood_in_sputum`, `slurred_speech`), set `red_flags`. The UI shows an urgent-care banner above predictions.

**Acceptance:** probabilities sum to ≤ 1 and are sorted; k is respected; garbage input returns the guardrail message without crashing; red-flag input sets `red_flags`; follow-ups never repeat reported symptoms; 1-symptom input is low confidence; inference under 50 ms per call.

### Phase 7: App / UI (Sonnet)
**Tasks**
1. `app/streamlit_app.py`:
   - persistent disclaimer at the top in `st.warning`
   - input mode A: `st.multiselect` over canonical symptoms (spaces instead of underscores)
   - input mode B: free-text box, matched symptoms as chips, unmatched phrases listed
   - results: red-flag banner first (`st.error`), top-k bar chart and table, confidence badge, follow-up checkboxes that add the symptom and re-run, optional description/precautions labeled "general information"
   - label results "Conditions consistent with your symptoms" and note probabilities are a relative ranking within this dataset
   - `@st.cache_resource` on `Predictor.load`
2. Optional `api.py` (FastAPI): `POST /predict` (`{symptoms | text, k}`), `GET /symptoms`, `GET /health`. Responses include the disclaimer.
3. README run commands: `streamlit run app/streamlit_app.py`, `uvicorn mediscan.api:app --reload`.

**Acceptance:** app launches cleanly; disclaimer always visible; red-flag input shows the banner; follow-up loop works; `test_api.py` (FastAPI `TestClient`) passes for valid, empty and invalid-k requests.

### Phase 8: Testing and Quality (Sonnet)
1. `conftest.py` with a tiny synthetic dataset (3 diseases × 6 symptoms) and a fixture that trains in under 1 second.
2. Unit tests for cleaning, encoder, text matching, predictor guardrails, API.
3. One integration test: train end to end on the fixture, save, load, predict.
4. Regression test (skip if no artifact): `["itching","skin_rash","nodal_skin_eruptions"]` has `Fungal infection` in its top-3.
5. `ruff check` and `ruff format --check` clean.
6. Optional GitHub Actions workflow running ruff and pytest on the fixture.

**Acceptance:** `pytest -q` green in under 30 s. Optional ≥ 70% coverage on `src/mediscan`.

### Phase 9: Documentation (Sonnet; Opus reviews ethics section)
1. `README.md`: what it is and is not (with disclaimer), quickstart (setup, download data, train, run app), dataset caveats and link, results table (clean and robust), limitations, project structure.
2. Finalize `models/model_card.md`.
3. Brief docstrings on public functions.

**Acceptance:** a fresh clone can follow the README to a running app.

### Phase 10 (STRETCH): Free-Text Model with Symptom2Disease (Opus scopes; Sonnet implements)
- Baseline: `TfidfVectorizer(ngram_range=(1,2))` + `LogisticRegression`, stratified 5-fold, top-k metrics.
- Bridge experiment: run each Symptom2Disease text through `text_match`, then the Option A model, and measure top-3 on overlapping diseases. This is a real out-of-distribution test.
- Report in `model_comparison.md`. Optionally add a UI toggle.

---

## 5. Model-Usage Guidance (Opus 5.5 vs Sonnet 5.5)

| Task | Model | Why |
|---|---|---|
| Scaffolding, pyproject, gitignore | Sonnet | Routine |
| Data loader, cleaning, multihot, dedupe | Sonnet | Well specified |
| **Reviewing data findings (leakage, duplicates, conflicts)** | **Opus** | Judgment about validity |
| Encoder, text_match implementation | Sonnet | Well specified |
| **Reviewing synonyms.json and red-flag list for medical correctness** | **Opus** | Safety-relevant |
| Model factory, training CLI, CV loop | Sonnet | Standard sklearn |
| Metric helpers, plots, robustness code | Sonnet | Implement from Phase 4 spec |
| **Interpreting results, "too perfect" diagnosis, model selection** | **Opus** | Trade-off reasoning |
| **Follow-up info-gain design** | **Opus** (design) / Sonnet (code) | Algorithmic subtlety |
| Streamlit and FastAPI | Sonnet | Boilerplate |
| Tests | Sonnet | Routine |
| **Model card limitations and ethics wording** | **Opus** review | Safety-relevant communication |
| Debugging after 2 failed Sonnet attempts | Escalate to Opus | Avoid token-burning loops |

**Token-saving rules:**
- Read only files relevant to the current phase.
- Keep notebooks small; put logic in `src/`.
- Never print whole DataFrames; use `.shape`, `.head()`, value counts.
- Escalate to Opus only at **[OPUS]** checkpoints or after repeated failure.

---

## 6. Risks, Ethics and Safety, Milestones

### 6.1 Technical risks
| Risk | Impact | Mitigation |
|---|---|---|
| Synthetic data gives ~100% accuracy | False confidence | Dedup before split, robustness suite, honest model card |
| Only 304 unique rows (5-10 per disease), mostly subsets of same-disease rows | Noisy and optimistic CV scores | No fixed holdout, `RepeatedStratifiedKFold` (5 folds × 20), nested CV, bootstrap CIs, robustness suite as the main metric |
| Overconfident probabilities | Misleading UI | Calibration, ECE in selection, confidence flag |
| Free-text mismatches | Wrong inputs reach the model silently | Show matched/unmatched symptoms, conservative fuzzy cutoff, negation skip |
| Python version wheel gaps | Install failures | Pin 3.11 or 3.12 in a venv |
| sklearn version drift breaks the artifact | Load errors | Store `sklearn_version`, warn on mismatch, pin versions |
| Scope creep (LLMs, auth, DB) | Never finishing | Stick to phases; Phase 10 only after M7 |

### 6.2 Ethics and safety
- **No diagnosis framing.** "Conditions consistent with your symptoms", never "You have".
- **Disclaimer everywhere:** README, UI header, API responses, model card.
- **Red-flag escalation** above any prediction.
- **Priors are not real:** balanced classes mean probabilities are not population likelihoods; say so in the UI.
- **Dataset bias:** no demographics, narrow disease list, likely regional skew. Document it.
- **Privacy:** no logging of inputs, no storage, no analytics. State it in the README.
- **No treatment advice:** dataset "precautions" are labeled general information; drop any that read as medical instruction (Opus reviews).
- **Licensing:** check each Kaggle dataset's license and cite it.

### 6.3 Milestone checklist
- [x] **M0:** Repo bootstrapped; install, ruff, pytest green *(Phase 0)*
- [x] **M1:** Clean deduplicated data, vocab, `data_findings.md`; **Opus review** *(Phase 1)*
- [x] **M2:** Encoder and free-text matcher with tests; synonyms **Opus-reviewed** *(Phase 2)*
- [x] **M3:** Baselines trained under leakage-safe CV; `metrics.json` written *(Phase 3)*
- [x] **M4:** Full evaluation, robustness suite, `model_comparison.md`; **Opus interpretation** *(Phase 4)*
- [x] **M5:** Model selected, calibrated, saved, model card drafted *(Phase 5)*
- [x] **M6:** `Predictor` with top-k, confidence, follow-ups, red flags, tested *(Phase 6)*
- [x] **M7:** Streamlit app working, optional FastAPI *(Phase 7)*
- [x] **M8:** Test suite and integration test green *(Phase 8)*
- [x] **M9:** README and model card final; ethics section **Opus-reviewed** *(Phase 9)*
- [x] **M10 (stretch):** Symptom2Disease text baseline and OOD bridge experiment *(Phase 10)*

**Rough effort for one person:** M0 to M2 about 1 day; M3 to M5 about 1 to 2 days; M6 to M7 about 1 day; M8 to M9 about half a day; stretch about 1 day.
