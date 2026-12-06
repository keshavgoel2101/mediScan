# Decision log

Format: **what** was done, **why**. Newest phase last.

## Phase 0 (bootstrap, done only as far as Phase 1 needed)
The plan's Phase 0 had not been run, so I did the minimum.

- **Python 3.12 venv via `uv`** (`.venv/`). *Why:* the system Python is 3.15.0 and has no pandas;
  the plan warns that very new versions lack wheels for the ML stack. 3.12 is already installed.
- **Minimal deps** (`pandas`, `numpy`, `pyyaml`; dev: `pytest`, `ruff`). *Why:* only add scikit-learn,
  streamlit etc. when the phase that uses them starts.
- **`pyproject.toml`, `config.yaml`, `.gitignore`, `src/mediscan/{__init__,constants,data}.py`**, tests dir.
  `constants.py` holds the disclaimer once, as the plan requires.
- **No `git init` yet.** *Why:* you did not ask for version control or commits; do it when you want.
- **Deferred:** `README.md`, `RED_FLAG_SYMPTOMS`, ruff pre-commit, GitHub Actions.

## Phase 1 (data exploration and cleaning)

### D1. Where the data came from (revised 2026-11-21)
- First version: the Kaggle dataset was not on this machine (`~/Downloads/Rawdataset.csv` is an unrelated
  Netflix file), so I used the public GitHub mirror `anujdutt9/Disease-Prediction-from-Symptoms`.
- **You asked for the original Kaggle file.** Kaggle's download endpoint for this dataset
  (`kaushil268/disease-prediction-using-machine-learning`) worked without credentials, so I downloaded the
  zip into a scratch directory, listed it (only `Training.csv` and `Testing.csv`), extracted it, and
  replaced `data/raw/` with those files. Checksums are in `data/raw/README.md`.
- **Verification:** raw files differ from the mirror only in line endings (CRLF vs LF). Re-running the pipeline
  gives a `clean.csv` and `symptoms.json` identical to the mirror run (304 x 132, 131 symptoms), so no numbers
  in the findings changed. `Testing.csv` overlap is again 41 of 42.
- The itachi9604 variant (severity/description/precaution CSVs) is still not used; revisit in Phase 7.

### D2. Loader supports only the wide-binary format
The plan said to auto-detect the `Symptom_1..17` list format too. I did not: we have no file in that format
(YAGNI). `load_raw` raises a clear error if `prognosis` is missing.

### D3. Cleaning rules (`src/mediscan/data.py`)
| Change | Why |
|---|---|
| Drop the empty `Unnamed: 133` column | Trailing commas in the CSV; asserted all-NaN before dropping, errors otherwise |
| Normalize symptom names generically (strip, lowercase, whitespace to `_`, collapse `__`) | Fixes `spotting_ urination`, `foul_smell_of urine`, `dischromic _patches` without a per-name map |
| Strip pandas `.N` suffix, merge duplicate columns with OR | Raw header has `fluid_overload` twice (see D6) |
| Strip/collapse disease names, `DISEASE_FIX_MAP` for `Paroymsal`->`Paroxysmal` and `hepatitis A`->`Hepatitis A` | Trailing spaces, a typo, and inconsistent casing would otherwise create bogus classes |
| Validate 0/1 and no missing values *before* converting; raise on missing labels | Original version coerced silently (found in review, D6) |
| Left `cold_hands_and_feets`, `Dimorphic hemmorhoids(piles)` as is | Cosmetic; renaming adds risk and the UI can prettify names later |
| Sort symptom columns alphabetically | Deterministic column order for the saved vocabulary |

### D4. Deduplicate on whole rows, keep conflicts
- **4,920 raw rows -> 304 unique** (94% duplicates). All later work uses the 304.
- Conflict check (same symptom set, different disease) found **0**, so nothing to resolve. The function stays
  so it runs on future data.
- *Why dedupe first:* duplicates would put identical rows in both train and test and make any score meaningless.

### D5. Output format: CSV, not Parquet
The plan said `clean.parquet`. I wrote `data/processed/clean.csv`. *Why:* 304 rows x 132 columns is tiny,
and CSV avoids a pyarrow dependency. Easy to switch later.

### D6. Opus 5.5 review ([OPUS] checkpoint from the plan) and what changed
I delegated a read-only review of the findings and code to Opus 5.5. It confirmed the counts (304 unique, 5-10
per class, 0 conflicts, label alignment safe) and found:
1. **Real bug (fixed):** duplicate `fluid_overload` header. The cleaning had not merged it, so the vocabulary
   had a dead column and a misnamed real one, and my report wrongly said the symptom never occurs. I verified
   the claim myself (second column has 114 positive raw rows), fixed it, added a test, and corrected the
   report. Now **131 symptoms**; `fluid_overload` is present in 7 unique rows.
2. **Silent coercion (fixed):** `fillna(0).astype(int)` ran before validation. Now raises on NaN, non-binary
   values, or missing labels. Tests added.
3. **Leakage I had missed:** 263 of 304 unique rows are subsets of another row of the same disease, so even a
   deduplicated random split gives optimistic scores. 17 rows are subsets of rows from other diseases.
   I verified both numbers.
4. **`Testing.csv` overlap:** I had already found 41/42 sets in training; the review confirms it. It will only
   be a pipeline smoke test.

### D7. Change to the evaluation plan for Phases 3-4 (applied to `plan.md` on 2026-11-21 at your request)
Because of the tiny, templated data, I recommend these changes. Edits in `plan.md`: Phase 1 item 6 (CSV, counts),
Phase 3 item 2 (no holdout, repeated 5x20 CV, nested CV, `Testing.csv` smoke test only), Phase 4 items 1, 2, 4, 5
(CIs, pooled out-of-fold confusion matrix, robustness on validation rows only, the 17 ambiguous rows and the liver
group reported separately), Phase 5 task 1 and acceptance (no holdout, reproduce saved predictions), and the
risk-table row for the small dataset. I read the current file first and changed only those spots, so your
other edits to it are untouched.
- Drop the fixed 20% holdout (~60 rows). Use repeated stratified 5-fold CV (20+ repeats) or leave-one-out.
- Nested CV for any hyperparameter choice. Bootstrap confidence intervals.
- Treat clean-input CV accuracy as a ceiling. The robustness suite (drop 1-3 symptoms, add noise) is the
  main evaluation; also report the 17 ambiguous rows and the liver-disease group separately.

### D8. Skipped: EDA notebook
Plan item 7 asked for `01_eda.ipynb`. I put the same analysis in `reports/data_findings.md`, produced by
scripted checks. *Why:* no Jupyter installed and the findings are numbers, not interactive plots. Can add a
notebook with the heatmap if you want one.

### Results
| Item | Value |
|---|---|
| Raw / unique rows | 4,920 / 304 |
| Diseases / symptoms | 41 / 131 |
| Unique rows per disease | 5-10 |
| Conflicts | 0 |
| Tests | 8 passing, `ruff` clean |
| Files | `src/mediscan/data.py`, `tests/test_data.py`, `data/processed/clean.csv`, `data/vocab/symptoms.json`, `reports/data_findings.md`, `data/raw/README.md` |

## Environment note (2026-11-21)
macOS kept setting the `hidden` flag on the editable-install `.pth` file in `.venv`, and Python ignores
hidden `.pth` files, which made `import mediscan` fail intermittently. *Decision:* stop depending on it. Pytest
now has `pythonpath = ["src"]` in `pyproject.toml`; run scripts as `PYTHONPATH=src .venv/bin/python -m mediscan.data`.
(`chflags nohidden` on the `.pth` also fixes it temporarily.)

## Phase 2 (feature encoding and free-text matching)

### D9. `SymptomEncoder` (`features.py`)
Fixed column order from `symptoms.json`; unknown names are dropped and can be returned separately
(`return_unknown=True`); input names go through the same `normalize_symptom` as the data; `to_dict/from_dict`
for saving it with the model. Skipped the optional `severity_sum` feature: the severity CSV is not part of the
dataset we use (D1).

### D10. Matcher design (`text_match.py`, `data/vocab/synonyms.json`)
- **Order per phrase:** n-gram scan against synonym + canonical keys (longest key first) -> strict fuzzy fallback.
  Anything unmatched is returned to the user, never guessed.
- **`fuzz.ratio`, not the plan's `token_set_ratio`.** `token_set_ratio("pain", "chest pain")` is 100, so vague
  input would silently become a specific symptom. Test `test_pain_never_silently_becomes_a_specific_symptom`.
- **Fuzzy cutoff 82 (plan said start at 85).** Tuned on 23 typos and 26 non-symptom words: 82 matches all typos
  ("nausia" scores 83) and rejects look-alikes ("couch/tough/rough" score 80 against "cough"); 85 missed "nausia".
  Also: min length 5, runner-up for a different symptom within 3 points = ambiguous -> unmatched.
- **"and" protection:** canonical names containing "and" (`cold_hands_and_feets`, `blurred_and_distorted_vision`...)
  survive splitting on "and".
- **Negation:** a negation word covers matches starting within 3 tokens after it, reset by "relief/improvement/
  from/longer/better/worse". Negated symptoms go to a separate `negated` list, not to `matched`. Phrases like
  "no appetite" are explicit synonyms, so they match before negation applies.
- **Synonyms:** 647 127 (phrases, symptoms with entries). Built by hand. Four vocabulary symptoms have none
  (`acute_liver_failure`, `bladder_discomfort`, `inflammatory_nails`, `internal_itching`): clinical terms users
  rarely type; the canonical name still matches. Chose to leave out vague or diagnostic terms: "pink eye",
  "frequent urination", "feverish", "temperature", "drinks a lot", "heart attack", "stroke", "migraine".

### D11. Opus 5.5 review ([OPUS] checkpoint) and what changed
Opus reviewed `synonyms.json` and the matcher. I fixed everything it flagged, with regression tests:
| Finding | Fix |
|---|---|
| "no fever. chest pain" put `chest_pain` in negated | Added `. ? !` as clause separators |
| "no relief from chest pain" negated chest pain (negation had no range) | 3-token window + reset words |
| Negation-led phrase with no match went to `negated` as raw text | Now goes to `unmatched` |
| Fuzzy crossed body parts ("lip pain" -> hip_joint_pain) | Body-part words must agree between query and key |
| Over-broad keys: "pain in back", "mucus", "difficulty walking", "feeling/feel sick", "being sick", "belly hurts"->stomach_pain, "chest congestion"->congestion | Removed or retargeted |
| Red flags missed in ordinary wording ("throwing up blood", "sputum with blood", "unconscious", "cant catch my breath", "my chest hurts", one-sided weakness...) | Added ~60 phrases; `coma`, `rusty_sputum`, `bruising`, `fluid_overload` now have synonyms |
Judgment calls Opus **kept**: fever->high_fever, chest tightness/pressure->chest_pain, bloating->distention_of_abdomen,
vomiting blood->stomach_bleeding, vertigo->spinning_movements, heart pounding->palpitations.
**Known limitations, accepted:** "hay fever" -> high_fever; "itchy eyes" -> itching; "no rash and fever" treats
fever as present; leftover words in a matched phrase are ignored; "puffy face and eyes red" drops "red".

## Phase 3 (modeling baselines)

### D12. Protocol (as revised in D7)
304 deduplicated rows, **no fixed holdout**, `RepeatedStratifiedKFold` 5 folds x 20 repeats (5 = smallest class).
Each repeat pools its out-of-fold predictions; reported mean/std are across the 20 repeats. Metrics: top-1/3/5
accuracy and log loss. Per-class reports, calibration and robustness belong to Phase 4. **No nested CV yet**:
nothing is tuned, hyperparameters are the plan's fixed values; nested CV starts when Phase 4/5 tunes anything.
`Testing.csv` is scored only as a labeled smoke test (key `smoke_testing_csv_top1_NOT_A_METRIC`).

### D13. Models: XGBoost is not running here
- `xgboost` is installed but needs the system library `libomp` (`brew install libomp`), which I did not install:
  it changes your system and you did not ask for it. The code skips it with a warning and runs automatically
  once libomp exists.
- Added scikit-learn's `HistGradientBoostingClassifier` as a stand-in, but **opt-in only**: 185 s for the CV
  (the plan wants the whole run under 2 minutes) and 80.5% top-1, far below the others at 5-10 rows per class.
  `--models all` = dummy, bernoulli_nb, logreg, random_forest, (xgboost if available). Run it with
  `--models hist_gb` if you want it.

### D14. Results (`reports/metrics.json`, 19 s for the default set, reproducible with the fixed seed)
| Model | top-1 | top-3 | top-5 | log loss |
|---|---|---|---|---|
| dummy (prior) | 0.023 | 0.079 | 0.135 | 3.705 |
| bernoulli_nb | 0.977 | 1.000 | 1.000 | 0.076 |
| logreg | 1.000 | 1.000 | 1.000 | 0.318 |
| random_forest | 1.000 | 1.000 | 1.000 | 0.282 |
| hist_gb (opt-in) | 0.805 | 0.894 | 0.927 | 0.926 |
- Dummy scores 2.3% top-1 = about 1/41, so the pipeline is sound (the plan's sanity check).
- Three models at about 100% is the expected ceiling from D6, **not evidence they are good**: most unique rows
  have a near-copy of the same disease in training. These numbers cannot rank the models; Phase 4's robustness
  suite has to. Do not report them as accuracy.
- Interesting for Phase 4/5: BernoulliNB has the lowest log loss (0.076) despite slightly lower top-1; logreg and
  RF are near-perfect but less confident.

### D15. Tests
76 pass, 1 skipped (xgboost), `ruff` clean. New: `tests/conftest.py` (tiny synthetic dataset),
`tests/test_models.py`, `tests/test_features.py`, `tests/test_text_match.py`.

### Open items for you
1. Want XGBoost? Run `brew install libomp` (or tell me to) and it is picked up automatically.
2. Run `git init`?

## Phase 4 (evaluation and robustness)

### D16. What was built (`src/mediscan/evaluate.py`, `python -m mediscan.evaluate`, about 4 minutes)
- **Same protocol as D12**: 20x repeated stratified 5-fold CV on the 304 unique rows, no holdout. Reported mean/std
  across repeats plus **bootstrap 95% CIs** (2,000 resamples of the 304 rows) for top-1/3/5.
- **Robustness conditions** (applied to validation rows only; generated once per fold, so every model sees
  identical corrupted inputs): drop 1/2/3 symptoms (never the last one), keep only 1/2/3, add 1/2 unrelated symptoms
  (drawn from outside the true disease's whole symptom set).
- **Other metrics:** top-1/3/5, macro precision/recall/F1, per-disease recall, log loss, Brier, ECE (10 bins),
  pooled confusion matrix and its 10 most-confused pairs, "prediction consistent with the symptoms given", and the
  two hard subsets from D6 (the 17 cross-disease-subset rows; the 69-row liver group).
- **Calibration:** `CalibratedClassifierCV(method="sigmoid", cv=3)` on the two strongest non-dummy models, as planned.
- **"Too perfect" checklist** (clean top-1 >= 99%): asserts no identical rows between train and validation in
  every fold, label not among features, and fits a depth-3 tree. All pass. The tree reaches only 12.8% training
  accuracy, so no handful of symptoms explains the perfect scores; they come from the near-copies (D6).
- **Tie-breaking:** a tie in predicted probability is resolved by class index (a stable sort), so the dummy scores
  about 1/41 rather than 100% or 0%.
- **Skipped:** nested CV (still nothing tuned) and xgboost (D13).
- Outputs: `reports/evaluation.json`, `reports/model_comparison.md`, `reports/shallow_tree.txt`, `reports/figures/`
  (robustness, calibration, one confusion matrix per model). Charts follow the dataviz skill's palette and rules
  (fixed hue order, no dual axis, legend, quiet grid); the tables are the accessible equivalent.
- 8 new tests (`tests/test_evaluate.py`); suite: 84 pass, 1 skipped, `ruff` clean.

### D17. Results (full tables in `reports/model_comparison.md`)
| Model | clean top-3 | drop2 top-3 | drop3 top-3 | keep2 top-3 | keep1 top-3 | ECE drop2 |
|---|---|---|---|---|---|---|
| dummy | 8.9 | 8.9 | 8.9 | 8.9 | 8.9 | 0.000 |
| bernoulli_nb | 100.0 | 88.7 | 84.9 | 61.0 | 37.1 | 0.040 |
| logreg | 100.0 | 100.0 | 99.5 | 63.9 | 44.4 | 0.519 |
| random_forest | 100.0 | 100.0 | 99.3 | 76.4 | 54.6 | 0.424 |
- Clean input is a ceiling; the separation comes from keep-k and drop3. **Random forest beats logreg on sparse
  input** (keep2 top-3 76.4% vs 63.9%, CIs do not overlap) and both beat Bernoulli NB when symptoms are removed.
- Adding unrelated symptoms barely matters (top-3 stays 100%), so that condition is a weak test.
- With 1 or 2 symptoms given, even the best model is right in its top-3 only 55% / 76% of the time. This is a
  data limit, and the UI has to say so.
- **Calibration:** logreg and RF are **under-confident** (e.g. logreg 0.45 mean confidence at 97% accuracy on drop2);
  Bernoulli NB is over-confident under keep-k. Sigmoid calibration made ECE **worse** (logreg 0.519 -> 0.624), so
  "calibrated if that helped" resolves to: it did not.

### D18. Opus 5.5 review ([OPUS] checkpoint): interpretation and what I did with it
Opus interpreted the results (text is in `model_comparison.md`, under the interpretation marker) and checked my
suspicions. All three were right. What I changed now:
- **Fixed:** "consistent with symptoms" was 0% for the noise conditions by construction; it is now measured against
  the original symptoms. Added class-macro top-1/top-3 (each disease counts equally).
- **Left for Phase 5:** tie-break bias (small: 57.8% vs 57.4% top-1 on keep2), unpaired CIs, `union` built on all
  rows, realistic noise from related diseases.
- **Proposed changes to the Phase 5 plan, not yet applied to `plan.md`** (they change a rule you approved):
  1. Selection metric: mean class-macro top-3 over drop3, keep3, keep2, keep1 (drop2 top-3 is saturated at 100%),
     compared with a **paired bootstrap**; ties broken by log loss after calibration, then simplicity.
     On current numbers this picks **random forest**.
  2. Calibration: **temperature scaling** fitted by NLL in nested CV on *corrupted* inner-validation rows, not
     sigmoid. In-sample estimates show the right temperature depends on how many symptoms are given, so also try
     T that varies with that count. Skip Dirichlet/vector scaling (too many parameters for about 240 rows).
  3. Confidence flag (Phase 6): thresholds on the calibrated out-of-fold p1 chosen by observed precision
     (high needs about 90% accuracy and p1-p2 >= 0.3); cap at medium with fewer than 3 symptoms; report each
     flag's actual accuracy.

## Phases 5-9 (selection, inference, app, tests, docs)

### D19. Model selection (`select_model.py`, `reports/selection.json`)
Applied the Opus proposal from D18: mean top-3 over drop3/keep3/keep2/keep1, paired bootstrap on rows. **Random forest**
wins (78.8% vs logreg 72.3% vs NB 64.6%); RF - logreg 95% CI [+5.3, +7.8] points. Sigmoid calibration dropped; **one global
temperature T = 0.535** fitted on pooled corrupted out-of-fold predictions (ECE drop2 0.42 -> 0.13, keep2 0.28 -> 0.06).
Not done: temperature that depends on symptom count, nested CV for T (it is in-sample, one parameter; said so in the card).
Confidence thresholds from OOF: tau_high 0.5 with margin >= 0.3 (91% accurate), tau_low 0.5 (43%); the medium band is
therefore thin (3% of pooled cases) but the flags are honest about accuracy. Artifact: `models/mediscan_v1.joblib` (1.6 MB).

### D20. Predictor, API, UI
`predict.py` (guardrails, confidence caps for <3 symptoms and for a symptom the top disease never shows, information-gain
follow-ups with smoothed P(s|d), red flags from `RED_FLAG_SYMPTOMS`), `api.py`, `app/streamlit_app.py` (checked with
Streamlit's AppTest: red-flag banner appears). ~30 ms per call. The info-gain follow-ups were **not** Opus-reviewed, and
follow-ups for a near-certain top disease are weak (the gain comes from low-probability alternatives).
`RED_FLAG_SYMPTOMS` is my list; no medical review yet.

### D21. Tests, docs
97 pass, 1 skipped, ruff clean. Added test_predict.py (incl. save/load roundtrip) and test_api.py (needs the artifact).
README and model card written. Not done: EDA notebook, git init, GitHub Actions, optional coverage, Phase 10 (stretch),
item 4 of the Phase 5 acceptance as a separate fresh-process test (roundtrip test covers it in-process), Opus review of
the model card's ethics wording and the red-flag list.

### D22. Opus review of red flags, ethics wording and follow-ups (all applied)
Findings and what changed:
| Finding | Change |
|---|---|
| Fever + stiff neck etc. gave no banner | `RED_FLAG_COMBOS` (4 combinations) checked in `Predictor._red_flags` |
| Missing red flags; over-escalation of bloody stool | Two tiers: `RED_FLAG_EMERGENCY` (+`acute_liver_failure`) and `RED_FLAG_URGENT` (bloody stool, blood in sputum, toxic look, fluid overload). Banner: "call emergency services" vs "see a doctor today". Not added: `visual_disturbances`, `loss_of_balance` (too common; would over-trigger) |
| Typed "fainted" / "severe bleeding" gave no banner | `EMERGENCY_PATTERN` scans raw text and unmatched phrases, also when nothing matched. No negation handling ("no bleeding" also triggers): over-escalation chosen on purpose |
| Published flag accuracies described a different rule than the deployed one | One shared `confidence_flag()` used by `select_model` and `Predictor`; accuracies recomputed per symptom count, including keep1 (high 97-100% at 3+ symptoms; medium 57-78%; low 38-50%; order holds per count except 1 symptom) |
| `tau_high == tau_low`, medium band empty | tau_low must be >= 0.1 below tau_high and low-band accuracy <= 40%: now 0.65 / 0.5 |
| Noise follow-ups, sensitive/awkward wording, dataset typos, double computation | Min gain 0.02 nats; none when confidence is high or p1 >= 0.95; `QUESTION_TEMPLATES`, `SYMPTOM_LABELS`, `FOLLOWUP_EXCLUDED`; `followups` returned by `predict_topk` and used by the UI; deterministic tie-break; unseen red-flag symptoms of candidates asked first |
| UI/doc wording | "relative score" column, 41-conditions caption, no-validation caveat, Streamlit telemetry off, model card numbers re-sourced |
Caveat: the "unseen symptom" cap uses a profile built from all rows, so it is slightly in-sample in the reported accuracies. The red-flag list and wording are still not clinically validated.

### D23. Phase 10 (free-text stretch, `text_experiment.py`, `reports/text_experiment.md`)
Downloaded Symptom2Disease from Kaggle (no credentials needed, checksum in `data/raw/README.md`). All 24 labels map to
main-dataset diseases. TF-IDF+logreg: 97.8% top-1 (in-distribution, optimistic: templated text, 47 duplicate texts).
Bridge (matcher -> structured RF): **60% top-3 over all 1,200 texts, 68% where a symptom matched**, with per-disease
results from 100% (acne, malaria) to 2% (diabetes). The matcher's vocabulary coverage is the bottleneck. I did **not**
tune the matcher or synonyms on this text: that would turn the OOD test into a training set.
Still not done: UI toggle for the text model, EDA notebook, `git init`, GitHub Actions, coverage measurement.

### D24. EDA notebook (`notebooks/01_eda.ipynb`, closes D8)
Built with nbformat and executed with nbclient (ipykernel, nbformat, nbclient installed into the venv; not added to
pyproject, since the notebook is exploration only). Imports `mediscan.data`, no logic of its own. Contents: class counts raw vs unique,
symptoms-per-row histogram, symptom frequency, disease x symptom heatmap, signature symptoms, subset/ambiguity check,
top similar disease pairs. Every number matches `reports/data_findings.md` (304 unique, mean 7.65 symptoms, 80
signature symptoms in 32 diseases, 263 same-disease subsets, 17 cross-disease, 0 conflicts). Outputs are stored in the file.

### D25. CI workflow (`.github/workflows/ci.yml`, Phase 8 optional item)
ruff check, ruff format --check, pytest on Python 3.12. A fresh clone (no data, no artifact) exposed one failing test
(the label-map test read the gitignored `clean.csv`); it now skips when the file is absent. Fresh-clone result: 96 passed,
6 skipped; locally 101 passed, 1 skipped. The workflow itself has **not run on GitHub** (no remote configured), only its
steps were reproduced locally.

### D26. Coverage and fresh-process test (last open Phase 8/5 items)
Coverage on `src/mediscan` was 82% before and is **86%** now (target 70%): `pytest --cov=mediscan`; `pytest-cov` is in the `dev`
extra. New tests: temperature fitting, paired bootstrap, confidence thresholds, and a fresh-process test (`python -I`, new
interpreter) that the saved artifact gives exactly the same predictions as the current process (skips without the artifact).
Lowest coverage: `select_model.run` and `text_experiment` (end-to-end scripts, verified by running them) and `data` CLI.
**Only open item: XGBoost** (needs `brew install libomp`, a system change I did not make).

### D27. UI redesign (`app/streamlit_app.py`)
Wide two-column layout: input on the left, results on the right. Symptom picker and free text now **combine** (tabs, not an
either/or radio); quick-example buttons; the symptoms in use shown as chips; unrecognised phrases listed. Results: top condition
as a card, the rest as labelled bars, colour confidence badge, a hint when confidence is low, one-click follow-up buttons that
add the symptom, sidebar with settings, Clear, and an About note. The disclaimer and the tiered emergency banner stay at the
top/above results. `predict_topk` got an `extra_text` argument so emergency wording in typed text is still scanned when
symptoms are passed as a list. Checked with Streamlit's AppTest (examples, red flags, emergency wording, follow-up click: no
exceptions) and a headless launch; I have **not** looked at it in a browser.

### D28. Professional look and artwork (`app/theme.py`, `.streamlit/config.toml`)
Teal medical palette (light theme set in `config.toml`), hero banner, numbered section headers, bordered cards, highlighted
best-match card, styled disclaimer, footer. Background artwork (a hospital with a red cross, capsules, pills, plus marks as a
faint page pattern and large soft capsules in a corner) is **original SVG drawn in code and inlined as data URIs**. *Why not
photos:* stock images need licences, and loading them from a third party would contradict "nothing is sent anywhere" and break
offline. Verified by rendering the same CSS/hero in headless Chrome (screenshot read, layout fixed: art no longer crops or
overlaps the text, pattern made faint). A screenshot of the *live* Streamlit page could not be captured (headless Chrome
returned a blank page while the websocket app loaded), so widget layout is checked with AppTest only.

### D29. Redesign: from playful to clinical (replaces D28's look)
Feedback: the cartoon artwork looked childish. Removed capsules, pills, sun, trees, emojis and the pattern of pills.
Now: navy/slate palette with one blue accent, system font stack, small radii and 1px borders, uppercase section labels,
a top bar with a logo mark, a navy hero with **monochrome thin-line art** (hospital facade, cross, ECG trace at low opacity),
a faint plus-mark grid as page background, and a flat result card with a left accent border. Confidence badge for "low" is
grey, not red. Still all inline SVG, no external requests. Verified by screenshot of the same CSS/hero in headless Chrome and
AppTest; the live page was not screenshotted (see D28).
