"""CPU autoencoder trained on normal telemetry with validation calibration."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from config import SEED


class AutoencoderModel:
    """Compress normal observations into eight values and score their reconstruction MSE."""

    def __init__(self, epochs: int = 12, batch_size: int = 512) -> None:
        self.epochs = epochs
        self.batch_size = batch_size

    @staticmethod
    def _inputs(values: np.ndarray) -> torch.Tensor:
        """Weight the current sample most heavily for a point-in-time alert.

        The 24 overlapping historical summaries can remain elevated after recovery.
        Scale these context coordinates by one quarter before both training and scoring.
        """
        conditioned = np.array(values, dtype=np.float32, copy=True)
        conditioned[:, 6:30] *= 0.25
        return torch.from_numpy(conditioned)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray, y_val: np.ndarray) -> AutoencoderModel:
        """Train on normal rows only and choose an error percentile using validation labels."""
        torch.manual_seed(SEED)
        torch.set_num_threads(1)
        width = X_train.shape[1]
        self.network = nn.Sequential(
            nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 16), nn.ReLU(),
            nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, width),
        )
        normal = X_train[~np.asarray(y_train, dtype=bool)]
        if not len(normal):
            raise ValueError("Training requires normal readings")
        inputs = self._inputs(normal)
        optimizer = torch.optim.Adam(self.network.parameters(), lr=0.001)
        self.network.train()
        # Sequential batches preserve chronological ordering throughout model fitting.
        for _ in range(self.epochs):
            for batch in inputs.split(self.batch_size):
                optimizer.zero_grad()
                loss = nn.functional.mse_loss(self.network(batch), batch)
                loss.backward()
                optimizer.step()
        self.network.eval()
        scores = self.score(X_val)
        percentiles = (96.0, 97.0, 98.0, 98.25, 98.5, 98.75, 99.0, 99.5, 99.75)
        cutoffs = np.percentile(scores, percentiles)
        qualities = [f1_score(y_val, scores > cutoff, zero_division=0) for cutoff in cutoffs]
        chosen = int(np.argmax(qualities))
        self.percentile_ = percentiles[chosen]
        self.threshold_ = float(cutoffs[chosen])
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Calculate each row's mean squared reconstruction error without gradients."""
        with torch.inference_mode():
            blocks = self._inputs(X).split(8192)
            return torch.cat([(self.network(b) - b).square().mean(dim=1) for b in blocks]).numpy()
