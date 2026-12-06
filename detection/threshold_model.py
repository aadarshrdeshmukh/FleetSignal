"""Per-server three-standard-deviation threshold detector."""
import numpy as np

from config import METRICS


class ThresholdModel:
    """Flag a reading when any of its six metrics crosses a fitted three-sigma limit."""

    threshold_ = 3.0

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray, y_val: np.ndarray) -> "ThresholdModel":
        """The per-server limits are already represented by the fitted z-score features."""
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Return the greatest absolute metric z-score at each timestamp."""
        return np.abs(X[:, :len(METRICS)]).max(axis=1)
