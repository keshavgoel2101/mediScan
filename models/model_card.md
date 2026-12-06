# mediScan model card (v1)

> mediScan is an educational project and is not a medical device. Its output is not a diagnosis and must not replace advice from a qualified healthcare professional. If you have severe, worsening, or emergency symptoms (e.g., chest pain, difficulty breathing, confusion, severe bleeding), contact emergency services immediately.

## Intended use
Teaching and demonstration: rank the diseases in one public dataset that are consistent with a set of reported symptoms. Not for triage, diagnosis, treatment, or any decision about a real person's health.

## Data
Kaggle "Disease Prediction Using Machine Learning" (`Training.csv`): 4,920 rows, **304 unique** after deduplication, 41 diseases (5-10 unique rows each), 131 symptoms. The rows are synthetic/templated, classes are balanced by construction, and there are no demographics. Probabilities are therefore a relative ranking inside this dataset, **not** real-world likelihoods. See `reports/data_findings.md`.

## Model
Random forest (300 trees) on multi-hot symptoms, trained on all 304 unique rows, with probabilities sharpened by temperature scaling (T = 0.535). Chosen by mean top-3 accuracy over sparse/corrupted inputs (drop 3 symptoms, keep 3/2/1), compared with a paired bootstrap: RF beat logistic regression by 5.3 to 7.8 points (95% CI), and Bernoulli NB by more. Details: `reports/selection.json`, `reports/model_comparison.md`.

## Metrics (cross-validated, 304 rows, no holdout)
| Input | top-1 | top-3 |
|---|---|---|
| All symptoms (clean) | ~100% | 100% |
| 2 symptoms removed | 95.6% | 100% |
| 3 symptoms removed | 89.6% | 99.2% |
| only 3 symptoms given | 69.9% | 85.7% |
| only 2 symptoms given | 57.1% | 76.0% |
| only 1 symptom given | 39.6% | 54.3% |

**Clean accuracy reflects the synthetic data**: 263 of 304 rows are subsets of another row of the same disease, so a near-copy of every test row is in training. Use the sparse-input rows. Temperature scaling lowered ECE from 0.42 to 0.13 (2 removed) and 0.28 to 0.06 (2 given); T was fitted on the same out-of-fold predictions it is scored on (one parameter, mild optimism).

Confidence flag (`high`/`medium`/`low`): thresholds from out-of-fold predictions (p1 >= 0.65 with margin >= 0.3 for high, p1 < 0.5 for low); fewer than 3 symptoms never gives "high", 1 symptom is always "low", and a given symptom the predicted disease never shows caps at "medium". Observed top-1 accuracy of the flag as deployed, by number of symptoms given (`reports/selection.json`):

| Symptoms | high | medium | low |
|---|---|---|---|
| 1 | - | - | 50% |
| 2 | - | 78% | 40% |
| 3 | 97% | 57% | 38% |
| 4+ | 100% | 74% | 64% |

These come from randomly dropping symptoms from synthetic rows; there is **no external validation**, and real-world accuracy is unknown and expected to be much lower. The scoring table above comes from `reports/selection.json` (10x repeated 5-fold CV); `reports/metrics.json` uses 20 repeats.

## Limitations
- 41 diseases only; anything else is silently mapped to the nearest of them.
- Few symptoms means unreliable output (see table). 17 rows are subsets of a different disease's row and are inherently ambiguous.
- Free-text matching is conservative: negation is handled simply, and lay terms outside the synonym list go back as "unmatched".
- Follow-up questions are a naive-Bayes heuristic on the stored P(symptom | disease) profile (the next prediction comes from the random forest), and inherit the dataset's artifacts. Risk-factor items such as `extra_marital_contacts` are never asked.
- No XGBoost (needs `libomp`), no tuning beyond the temperature.

## Ethics
Results are worded "conditions consistent with your symptoms", never "you have". A two-tier banner (emergency: call emergency services; urgent: see a doctor today) appears when a listed symptom, a worrying combination (e.g. fever with stiff neck) or emergency wording in free text is recognised. The list is limited and keyword-based, so emergencies phrased differently can be missed. No inputs are logged or stored. The dataset has no demographic information and likely reflects a regional, narrow disease list. Dataset licence: check the Kaggle page before redistributing.
