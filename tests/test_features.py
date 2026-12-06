"""Feature isolation between future readings and neighboring servers."""
import numpy as np

from config import METRICS
from data.generate_data import generate_data
from detection.features import Features


def test_feature_order_and_causal_history():
    frame = generate_data(2, 1)
    transformer = Features().fit(frame.iloc[:220])
    before = transformer.transform(frame)
    changed = frame.copy()
    changed.loc[changed.index[300:], METRICS] += 300
    np.testing.assert_allclose(transformer.transform(changed)[:300], before[:300])
    reversed_rows = frame.iloc[::-1]
    np.testing.assert_allclose(transformer.transform(reversed_rows)[::-1], before)
    first = frame.server_id == "srv-001"
    np.testing.assert_allclose(transformer.transform(frame[first]), before[first])
