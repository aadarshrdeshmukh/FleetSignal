"""Select reproducible dashboard scenarios from measured held-out detector alarms."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config import DATA_PATH, METRICS, OUTPUT_DIR, configure_logging
from detection.evaluate import score_window

SCENARIOS = {
    "cpu_spike": "CPU spike",
    "memory_leak": "Memory leak",
    "disk_filling": "Disk filling",
    "network_surge": "Network surge",
    "false_positive": "False positive",
}
_PRIMARY = {"cpu_spike": "cpu_util", "memory_leak": "memory_util",
            "disk_filling": "storage_util", "network_surge": "network_mbps"}
_MODELS = ("autoencoder", "isolation_forest", "threshold")
_KEYS = ["server_id", "timestamp"]


def scenario_event(name: str, *, data_path: Path = DATA_PATH,
                   out: Path = OUTPUT_DIR) -> dict[str, Any]:
    """Pick a representative alarm and rebuild its event from the preceding 12 readings.

    Simulator labels curate the demonstration. The agent receives only the standard event.
    """
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario {name}")
    predictions = pd.read_parquet(out / "predictions.parquet")
    alarms = predictions.loc[predictions[[f"{m}_detected" for m in _MODELS]].any(axis=1)]
    frame = pd.read_parquet(data_path)
    label = "normal" if name == "false_positive" else name
    candidates = frame[frame.anomaly_type == label].merge(alarms, on=_KEYS, validate="one_to_one")
    if candidates.empty:
        raise ValueError(f"No held-out detector alarm is available for {name} in this dataset")
    bundle = joblib.load(out / "detectors.joblib")
    scaler = bundle["features"]
    raw = candidates[METRICS].to_numpy()
    z = ((raw - scaler.means_.loc[candidates.server_id, METRICS].to_numpy())
         / scaler.stds_.loc[candidates.server_id, METRICS].to_numpy())
    if name == "false_positive":
        selected = int(np.argmin(np.abs(z).max(axis=1)))
    else:
        selected = int(np.argmax(z[:, METRICS.index(_PRIMARY[name])]))
    row = candidates.iloc[selected]
    history = frame.loc[(frame.server_id == row.server_id) & (frame.timestamp <= row.timestamp)]
    model = next(m for m in _MODELS if row[f"{m}_detected"])
    alarm = score_window(bundle, history)[model]
    if not alarm["detected"]:
        raise ValueError("Detector artifacts disagree with the scenario data. Run make train.")
    return alarm["event"]


def main() -> None:
    """Run all five scenarios or print one selected operational trace."""
    from agent.graph import run_agent

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=tuple(SCENARIOS))
    args = parser.parse_args()
    configure_logging()
    logger = logging.getLogger(__name__)
    for key in ([args.scenario] if args.scenario else SCENARIOS):
        event = scenario_event(key)
        outcome = run_agent(event, approved=False)
        logger.info("%s | %s at %s", SCENARIOS[key], event["server_id"], event["timestamp"])
        for step in outcome["trace"]:
            logger.info("  %s", step)
        logger.info("Final action: %s (%s)", outcome["action"], outcome["status"])


if __name__ == "__main__":
    main()
