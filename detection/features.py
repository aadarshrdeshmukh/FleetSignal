"""Train-only per-server standardization and causal temporal features."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import METRICS


class Features:
    """Construct 32 features per reading, aligned with the input row order."""

    def fit(self, train_frame: pd.DataFrame) -> Features:
        """Estimate each server's level and dispersion on the fitting period."""
        if train_frame.empty:
            raise ValueError("Training data is empty")
        groups = train_frame.groupby("server_id")[METRICS]
        self.means_ = groups.mean()
        self.stds_ = groups.std(ddof=0).replace(0.0, 1.0)
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Scale and roll each server separately, using only its current and earlier rows.

        Supply up to eleven preceding readings per server for an inference window.
        At startup, partial windows use the available samples.
        """
        result = np.empty((len(frame), 32), dtype=np.float32)
        timestamps = pd.to_datetime(frame["timestamp"], utc=True)
        for server, positions in frame.groupby("server_id", sort=False).indices.items():
            if server not in self.means_.index:
                raise ValueError(f"Unknown server {server}")
            order = positions[np.argsort(timestamps.iloc[positions].to_numpy(), kind="stable")]
            values = frame.iloc[order][METRICS].to_numpy(dtype=np.float32)
            scaled = (values - self.means_.loc[server].to_numpy()) / self.stds_.loc[server].to_numpy()
            standardized = pd.DataFrame(scaled)
            blocks = [scaled]
            for size in (3, 12):
                rolling = standardized.rolling(size, min_periods=1)
                blocks.extend([rolling.mean().to_numpy(), rolling.std(ddof=0).to_numpy()])
            result[order, :30] = np.column_stack(blocks)
        angle = 2 * np.pi * (timestamps.dt.hour * 60 + timestamps.dt.minute) / 1440
        result[:, 30] = np.sin(angle)
        result[:, 31] = np.cos(angle)
        if not np.isfinite(result).all():
            raise ValueError("Features require finite measurements")
        return result
