"""Model factory. All models take multi-hot symptom vectors and integer-encoded labels."""

import logging

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB

log = logging.getLogger(__name__)

# `--models all` runs DEFAULT_MODELS. hist_gb is opt-in: ~3 minutes for 20x5-fold CV and weaker
# than the others on 5-10 rows per class (80% top-1), so it is no substitute for xgboost.
DEFAULT_MODELS = ["dummy", "bernoulli_nb", "logreg", "random_forest", "xgboost"]
MODEL_NAMES = DEFAULT_MODELS + ["hist_gb"]


def xgboost_available() -> bool:
    try:
        import xgboost  # noqa: F401
    except Exception as e:  # noqa: BLE001  (XGBoostError when system libomp is missing)
        reason = next((ln for ln in str(e).splitlines() if ln.strip()), "import failed")
        log.warning(
            "xgboost unavailable (%s); skipping. On macOS try: brew install libomp", reason[:80]
        )
        return False
    return True


def get_model(name: str, seed: int = 42):
    if name == "dummy":
        return DummyClassifier(strategy="prior")
    if name == "bernoulli_nb":
        return BernoulliNB(alpha=1.0)
    if name == "logreg":
        return LogisticRegression(C=1.0, max_iter=2000)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
    if name == "hist_gb":
        # stand-in for xgboost: boosted trees without a system OpenMP dependency
        return HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.1, max_depth=4, min_samples_leaf=3, random_state=seed
        )
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.1, eval_metric="mlogloss",
            random_state=seed, n_jobs=-1,
        )  # fmt: skip
    raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}")
