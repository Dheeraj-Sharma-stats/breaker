import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

class WeightedEnsemble(BaseEstimator, ClassifierMixin):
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
