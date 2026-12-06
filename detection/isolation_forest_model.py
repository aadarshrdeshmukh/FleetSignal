"""Isolation Forest with validation-based contamination selection."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score

from config import SEED


class IsolationForestModel:
    """Learn a forest once and compare candidate contamination offsets on validation."""

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray, y_val: np.ndarray) -> IsolationForestModel:
        """Fit trees on training inputs and calibrate the operating point by validation F1."""
        self.forest = IsolationForest(n_estimators=96, max_samples=min(512, len(X_train)),
                                      contamination="auto", random_state=SEED, n_jobs=1)
        self.forest.fit(X_train)
        train_scores = self.score(X_train)
        val_scores = self.score(X_val)
        candidates = [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04]
        cutoffs = np.quantile(train_scores, 1 - np.array(candidates))
        qualities = [f1_score(y_val, val_scores > cutoff, zero_division=0) for cutoff in cutoffs]
        chosen = int(np.argmax(qualities))
        self.contamination_ = candidates[chosen]
        self.threshold_ = float(cutoffs[chosen])
        self.forest.set_params(contamination=self.contamination_)
        # sklearn subtracts its negative score offset when making predictions.
        self.forest.offset_ = -self.threshold_
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Return isolation scores with larger values denoting rarer observations."""
        return -self.forest.score_samples(X)
