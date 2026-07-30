"""
model_def.py

⚠️ DEPRECATED as of the grid-level rewrite. The actual notebook
(Breaker_Trip_Prediction_v10_Roster_Integrated_MAPPING_FIXED.ipynb) does NOT use a
weighted ensemble anywhere -- its final model is a single model class (whichever wins
the CV PR-AUC bake-off in the notebook's own run; empirically BalancedRandomForestClassifier),
optionally wrapped in sklearn's CalibratedClassifierCV if the validation-set calibration
gate passes. `retrain_pipeline.py` has been rewritten to match this exactly and no longer
produces or expects a WeightedEnsemble.

This class is kept ONLY so that `inspect_bundle.py` (or anything else) can still
`joblib.load()` an OLD bundle that happens to contain a pickled WeightedEnsemble instance,
without crashing on an unknown class. Do not use this class for anything new.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class WeightedEnsemble(BaseEstimator, ClassifierMixin):
    """DEPRECATED -- not used by the notebook or the current retrain_pipeline.py.
    Present only for unpickling legacy bundles."""
    def __init__(self, estimators, weights):
        self.estimators = estimators
        self.weights = weights

    def fit(self, X, y):
        for name, est in self.estimators:
            est.fit(X, y)
        self.classes_ = self.estimators[0][1].classes_
        return self

    def predict_proba(self, X):
        p = np.zeros(len(X))
        for (name, est), w in zip(self.estimators, self.weights):
            p += w * est.predict_proba(X)[:, 1]
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
