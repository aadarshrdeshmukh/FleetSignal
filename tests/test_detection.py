"""Model regression on a deterministic fleet separate in size from the panel demo."""
import json

import joblib
import numpy as np
import pandas as pd

from data.generate_data import generate_data
from detection.evaluate import evaluate, score_window, split_masks


def test_end_to_end(tmp_path):
    frame = generate_data(8, 10)
    table = evaluate(frame, tmp_path)
    scores = table.set_index("Model")
    assert scores[["Precision", "Recall", "F1"]].apply(lambda col: col.between(0, 1).all()).all()
    assert scores.loc["Autoencoder", "F1"] > scores.loc["Statistical Thresholds", "F1"]
    train, val, test = split_masks(frame)
    assert frame[train].timestamp.max() < frame[val].timestamp.min() < frame[test].timestamp.min()
    matrices = json.loads((tmp_path / "confusion_matrices.json").read_text())["models"]
    assert all(np.sum(matrix) == test.sum() for matrix in matrices.values())
    bundle = joblib.load(tmp_path / "detectors.joblib")
    history = frame[frame.server_id == "srv-001"]
    predicted = score_window(bundle, history)
    saved = pd.read_parquet(tmp_path / "predictions.parquet")
    last = saved[saved.server_id == "srv-001"].iloc[-1]
    for key, result in predicted.items():
        assert np.isclose(result["event"]["anomaly_score"], last[key + "_score"], rtol=1e-4, atol=1e-5)
        assert result["detected"] == last[key + "_detected"]
        assert len(result["event"]["recent_window"]) == 12
