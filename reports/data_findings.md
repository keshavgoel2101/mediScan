# Phase 1 data findings

Source: the original Kaggle files `Training.csv` (sha256 `4ec0d80a...a43f58`) and
`Testing.csv`, "Disease Prediction Using Machine Learning" by kaushil268 (see `data/raw/README.md`).
Wide binary format. Produced by `PYTHONPATH=src python -m mediscan.data`. An earlier run on an unofficial GitHub
mirror gave an identical cleaned table and vocabulary (only line endings differed in the raw files).

## Size and duplication
| | count |
|---|---|
| raw rows | 4,920 |
| **unique rows** | **304** (94% of raw rows are exact duplicates) |
| diseases | 41 |
| symptoms (after cleaning) | 131 (raw header lists `fluid_overload` twice; merged) |
| raw rows per disease | exactly 120 each |
| unique rows per disease | min 5, max 10, mean 7.4 (Gastroenteritis, Heart attack, Acne, UTI, Paralysis = 5) |
| symptoms per unique row | min 3, mean 7.65, max 17 |
| conflicting rows (same symptom set, different disease) | 0 |

Each disease appears to be a template of 4-17 symptoms from which rows are sampled with
random subsets (mean row has ~83% of the disease's symptom union), then repeated to 120.

## Leakage
- `Testing.csv` has 42 rows; **41 of 42 symptom sets also appear in the training file**, with the
  same label. The provided train/test split cannot measure generalization.
- Any split must be made on the 304 deduplicated rows.

## Separability and confusability
- 80 symptoms occur in exactly one disease ("signature" symptoms); 32 of 41 diseases have at least
  one. The 9 without: Chicken pox, Chronic cholestasis, Heart attack, Hepatitis C, Hepatitis D,
  Hyperthyroidism, Jaundice, Malaria, Hepatitis A.
- **Template structure:** 263 of 304 unique rows are a subset of another unique row of the same
  disease, so a random split still leaves a near-copy of every test row in training. Clean CV scores
  will be optimistic even after dedup. 17 rows are a subset of a row from a *different* disease and
  are inherently ambiguous when given alone.
- Most similar disease pairs by Jaccard overlap of symptom sets: Hepatitis D/E 0.69, D/A 0.67,
  Chronic cholestasis/Hepatitis D 0.60, Pneumonia/Tuberculosis 0.50. Expect top-3 to matter more
  than top-1 for the liver group.

## Cleaning applied
- Merged the duplicated `fluid_overload` header (pandas reads it as `fluid_overload.1`, which holds all
  the real data; the first copy is all zeros). Found in Opus review; the first version of the pipeline
  missed it and reported 132 symptoms.
- Dropped a fully empty trailing column (`Unnamed: 133`, caused by trailing commas).
- Symptom names normalized: `spotting_ urination`, `foul_smell_of urine`, `dischromic _patches`.
- Disease names: trailing spaces (`Diabetes `, `Hypertension `), double space + typo
  (`Paroymsal  Positional` -> `Paroxysmal Positional`), `hepatitis A` -> `Hepatitis A`.
- Not changed (cosmetic, left as in source): `cold_hands_and_feets`, `Dimorphic hemmorhoids(piles)`.

## Consequences for later phases
1. With 5-10 unique rows per class, a 20% holdout leaves ~1-2 test rows per disease (~60 total).
   Recommended protocol (Opus review): drop the fixed holdout; use repeated stratified 5-fold CV
   (5 is the max the smallest class allows, 20+ repeats) or leave-one-out on all 304 rows; nested CV
   for hyperparameters; bootstrap CIs; `Testing.csv` only as a pipeline smoke test.
2. Clean top-1 accuracy will be inflated by template structure. The robustness suite (symptom
   dropout, noise, partial input) in Phase 4 is the real evaluation.
3. Class balance (120 each) is an artifact of generation, not prevalence. Probabilities must not be
   presented as real-world likelihoods.
