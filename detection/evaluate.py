"""Train on chronological partitions, evaluate once on held-out timestamps and plot results."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from config import DATA_PATH, METRICS, OUTPUT_DIR, TRAIN_FRACTION, configure_logging
from detection.autoencoder_model import AutoencoderModel
from detection.events import build_event
from detection.features import Features
from detection.isolation_forest_model import IsolationForestModel
from detection.threshold_model import ThresholdModel

REFERENCE = {"Statistical Thresholds": (0.75, 0.68), "Isolation Forest": (0.87, 0.84),
             "Autoencoder": (0.93, 0.91)}
MODEL_KEYS = {"Statistical Thresholds": "threshold", "Isolation Forest": "isolation_forest",
              "Autoencoder": "autoencoder"}
LOGGER = logging.getLogger(__name__)


def split_masks(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reserve the final 30% for test and the last fifth of development time for tuning."""
    times = np.sort(frame.timestamp.unique())
    test_at = int(len(times) * TRAIN_FRACTION)
    validation_at = int(test_at * 0.8)
    if not 0 < validation_at < test_at < len(times):
        raise ValueError("At least four distinct timestamps are required")
    t = frame.timestamp.to_numpy()
    return t < times[validation_at], (t >= times[validation_at]) & (t < times[test_at]), t >= times[test_at]


def score_window(bundle: dict, history: pd.DataFrame) -> dict:
    """Score the last reading with all fitted models, using only its server history."""
    if history.empty or history.server_id.nunique() != 1:
        raise ValueError("Provide a nonempty window for exactly one server")
    history = history.sort_values("timestamp").tail(12)
    x = bundle["features"].transform(history)[-1:]
    deviations = dict(zip(METRICS, map(float, x[0, :len(METRICS)])))
    result = {}
    for name, model in bundle["models"].items():
        score = float(model.score(x)[0])
        result[MODEL_KEYS[name]] = {
            "detected": score > model.threshold_, "threshold": float(model.threshold_),
            "event": build_event(history, name, score, deviations),
        }
    return result


def _plots(frame: pd.DataFrame, scored: pd.DataFrame, table: pd.DataFrame,
           threshold: float, out: Path) -> None:
    """Draw comparison, aligned detection timelines and the calibrated MSE distribution."""
    axes = table.set_index("Model")[["Precision", "Recall", "F1"]].plot.bar(
        rot=0, ylim=(0, 1.08), color=["#17645d", "#4285ae", "#d49040"], figsize=(8, 4))
    axes.set(ylabel="Score", title="Our reproduction on held-out timestamps", xlabel="")
    axes.figure.tight_layout()
    axes.figure.savefig(out / "detection_comparison.png", dpi=150)
    plt.close(axes.figure)

    counts = frame.groupby("server_id").is_anomaly.sum()
    sid = counts.idxmax()
    server = frame.loc[frame.server_id == sid]
    data = scored.loc[scored.server_id == sid]
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True, constrained_layout=True)
    for ax, (name, key) in zip(axes, MODEL_KEYS.items()):
        ax.plot(server.timestamp, server.cpu_util, color="#547483", lw=0.8)
        mask = data[key + "_detected"].to_numpy()
        ax.scatter(server.timestamp[mask], server.cpu_util[mask], s=9, color="#ba4931",
                   label="Any-metric detection", zorder=3)
        ax.set(ylabel="CPU (%)", title=name, ylim=(0, 100))
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel(f"{sid} • test interval (UTC)")
    fig.savefig(out / "detection_timeline.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    errors = scored["autoencoder_score"].to_numpy()
    bins = np.geomspace(max(float(errors.min()), 1e-10), max(float(errors.max()), 1e-8), 70)
    for flag, name in ((False, "Normal"), (True, "Injected anomaly")):
        ax.hist(errors[frame.is_anomaly.to_numpy() == flag], bins=bins, alpha=0.65, label=name)
    ax.axvline(threshold, color="black", ls="--", label="Validation threshold")
    ax.set(xscale="log", yscale="log", xlabel="Reconstruction MSE", ylabel="Test rows",
           title="Autoencoder reconstruction errors")
    ax.legend()
    fig.savefig(out / "reconstruction_error.png", dpi=150)
    plt.close(fig)


def evaluate(frame: pd.DataFrame, out: Path = OUTPUT_DIR) -> pd.DataFrame:
    """Fit at the start of the timeline, tune on validation labels, measure on future rows."""
    out.mkdir(parents=True, exist_ok=True)
    frame = frame.sort_values(["timestamp", "server_id"], ignore_index=True)
    train, validation, test = split_masks(frame)
    transformer = Features().fit(frame.loc[train])
    # Rolling operations are causal. Passing one timeline preserves boundary history.
    x = transformer.transform(frame)
    y = frame.is_anomaly.to_numpy(dtype=bool)
    models = dict(zip(MODEL_KEYS, [ThresholdModel(), IsolationForestModel(), AutoencoderModel()]))
    scored = frame.loc[test, ["timestamp", "server_id"]].reset_index(drop=True)
    records, matrices = [], {}
    xtrain, xval, xtest = x[train], x[validation], x[test]
    for name, detector in models.items():
        LOGGER.info("Fitting %s", name)
        detector.fit(xtrain, y[train], xval, y[validation])
        scores = detector.score(xtest)
        predicted = scores > detector.threshold_
        key = MODEL_KEYS[name]
        scored[key + "_score"] = scores
        scored[key + "_detected"] = predicted
        p, r, f1, _ = precision_recall_fscore_support(y[test], predicted, average="binary", zero_division=0)
        matrices[name] = confusion_matrix(y[test], predicted, labels=[False, True]).tolist()
        records.append({"Model": name, "Precision": p, "Recall": r, "F1": f1,
                        "Reference benchmark P": REFERENCE[name][0],
                        "Reference benchmark R": REFERENCE[name][1]})
    table = pd.DataFrame(records)
    table.to_csv(out / "detection_comparison.csv", index=False)
    (out / "detection_comparison.md").write_text(
        "# Our reproduction and reference benchmark\n\n"
        "Precision, recall and F1 are computed on the held-out interval.\n\n" +
        table.to_markdown(index=False, floatfmt=".4f") + "\n")
    (out / "confusion_matrices.json").write_text(json.dumps(
        {"axes": "rows=true, columns=predicted; order [normal, anomaly]", "models": matrices}, indent=2))
    scored.to_parquet(out / "predictions.parquet", index=False)
    joblib.dump({"features": transformer, "models": models}, out / "detectors.joblib", compress=2)
    torch.save(models["Autoencoder"].network.state_dict(), out / "autoencoder.pt")
    _plots(frame.loc[test], scored, table, float(models["Autoencoder"].threshold_), out)
    return table


if __name__ == "__main__":
    configure_logging()
    LOGGER.info("Our reproduction alongside reference benchmark\n%s",
                evaluate(pd.read_parquet(DATA_PATH)).to_string(index=False, float_format="%.4f"))
