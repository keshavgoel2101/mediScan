# Free-text experiment (Phase 10, stretch)

Data: Symptom2Disease (Kaggle, `niyarrbarman/symptom2disease`), 1,200 texts, 24 diseases x 50, 1,153 unique texts. All 24 labels map to a disease in the main dataset (`LABEL_MAP` in `text_experiment.py`). Numbers: `reports/text_experiment.json`. Reproduce: `PYTHONPATH=src python -m mediscan.text_experiment`.

| Approach | top-1 | top-3 | top-5 | Notes |
|---|---|---|---|---|
| TF-IDF + logistic regression, 5-fold CV, 24 classes | 97.8% | 99.8% | 99.9% | In-distribution; see caveat |
| Bridge: matcher + structured model, all 1,200 texts | 48.0% | 59.8% | 65.7% | Out-of-distribution; ranks among 41 diseases |
| Bridge, only the 88% of texts where at least one symptom matched | 54.5% | 67.9% | 74.6% | 3.1 symptoms matched per text on average |

**Reading it**
- The TF-IDF score is close to a ceiling: the texts come from one generator, 47 are exact duplicates, and near-paraphrases land in different folds. It shows the text is easy to separate, not that free text is solved. It also only knows these 24 diseases.
- The bridge is the honest end-to-end number: neither the matcher nor the structured model was tuned on this text. It must choose among 41 diseases (not 24), so it is harder than the baseline, and 12% of texts match no vocabulary symptom at all.
- Per-disease top-3 is very uneven: Acne, Asthma, Hypertension, Jaundice and Malaria 100%, but diabetes 2%, urinary tract infection 8%, allergy 24%, dengue 26%. The text describes these with words the 131-symptom vocabulary does not cover (e.g. thirst, frequent urination), which the matcher deliberately leaves unmatched.
- The matcher is the bottleneck, not the classifier. Adding vocabulary-covered synonyms would help, but guessing vague terms into specific symptoms was rejected earlier for safety (decision.md D10).
- Labels only partly share meaning across the two datasets (different disease definitions and symptom emphasis), so even a perfect pipeline would not reach 100%.
