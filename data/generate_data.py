"""Generate deterministic five-minute infrastructure telemetry and injected fault labels."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_PATH, METRICS, SEED

LOGGER = logging.getLogger(__name__)
SAMPLES_PER_DAY = 288
FAULT_TYPES = (
    "cpu_spike", "memory_leak", "disk_filling", "network_surge",
    "latency_degradation", "multi_metric_failure",
)


def _normal_metrics(
    steps: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Model a server with a local daily peak, weekly traffic and correlated load."""
    day = steps / SAMPLES_PER_DAY
    phase = rng.normal(0.0, 0.08)
    daily = np.sin(2 * np.pi * (day - 0.34 + phase))
    weekly = np.cos(2 * np.pi * (day - 2.0) / 7)
    demand = daily + 0.24 * weekly + rng.normal(0.0, 0.10, len(day))
    # Each metric responds differently to shared demand. Storage has a slow
    # retention cycle in addition to the short-lived working set.
    baseline = rng.uniform([32, 43, 130, 44, 95, 36], [54, 63, 230, 64, 165, 69])
    amplitude = rng.uniform(0.88, 1.12, 6) * [14, 8, 66, 2.1, 30, 14]
    noise = rng.normal(size=(len(steps), 6)) * [1.7, 0.75, 6.0, 0.18, 3.2, 1.6]
    values = baseline + demand[:, None] * amplitude + noise
    values[:, 3] += 1.1 * np.sin(2 * np.pi * day / 7 + phase)
    return values


def _inject_fault(
    values: np.ndarray, fault: str, rng: np.random.Generator
) -> None:
    """Modify a contiguous episode in place while preserving its baseline signal."""
    level = rng.uniform(0.85, 1.20)
    ramp = np.linspace(0.25, 1, len(values))
    if fault == "cpu_spike":
        values[:, 0] += 27 * level
    elif fault == "memory_leak":
        values[:, 1] += 23 * level * ramp
    elif fault == "disk_filling":
        values[:, 3] += 10 * level * ramp
        values[:, 5] += 9 * level
    elif fault == "network_surge":
        values[:, 2] += 140 * level
    elif fault == "latency_degradation":
        values[:, 4] += 70 * level
    else:
        values[:, 0] += 20 * level
        values[:, 1] += 13 * level
        values[:, 2] -= 43 * level
        values[:, 4] += 62 * level


def _server_frame(
    index: int, timestamps: pd.DatetimeIndex, steps: np.ndarray,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Place non-overlapping incident episodes in disjoint temporal strata."""
    count = len(steps)
    values = _normal_metrics(steps, rng)
    labels = np.full(count, "normal", dtype=object)
    fault_rows = max(1, round(count * 0.015))
    episodes = max(1, round(fault_rows / 16))
    boundaries = np.linspace(0, count, episodes + 1, dtype=int)
    quotient, remainder = divmod(fault_rows, episodes)
    offset = int(rng.integers(len(FAULT_TYPES)))
    for episode, (left, right) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        length = quotient + int(episode < remainder)
        start = int(rng.integers(left, right - length + 1))
        interval = slice(start, start + length)
        fault = FAULT_TYPES[(offset + episode) % len(FAULT_TYPES)]
        _inject_fault(values[interval], fault, rng)
        labels[interval] = fault

    values[:, [0, 1, 3]] = values[:, [0, 1, 3]].clip(0.0, 100.0)
    frame = pd.DataFrame(values.clip(0.0).round(3).astype("float32"), columns=METRICS)
    frame.insert(0, "timestamp", timestamps)
    frame.insert(1, "server_id", f"srv-{index + 1:03d}")
    frame.insert(2, "customer_id", f"cust-{index // 10 + 1:03d}")
    frame["is_anomaly"] = labels != "normal"
    frame["anomaly_type"] = labels
    return frame


def generate_data(n_servers: int = 50, days: int = 30, seed: int = SEED) -> pd.DataFrame:
    """Return UTC telemetry ordered by timestamp and server for a configurable fleet."""
    if n_servers < 1 or days < 1:
        raise ValueError("n_servers and days must both be positive")
    timestamps = pd.date_range("2025-01-06", periods=days * SAMPLES_PER_DAY, freq="5min")
    steps = np.arange(len(timestamps))
    rng = np.random.default_rng(seed)
    frames = [_server_frame(i, timestamps, steps, rng) for i in range(n_servers)]
    return pd.concat(frames, ignore_index=True).sort_values(
        ["timestamp", "server_id"], ignore_index=True,
    )


def main() -> None:
    """Write the fleet dataset and report its size, metric statistics and anomaly rate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--servers", "--n-servers", type=int, default=50)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--output", type=Path, default=DATA_PATH)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    frame = generate_data(args.servers, args.days)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix == ".csv":
        frame.to_csv(args.output, index=False)
    else:
        frame.to_parquet(args.output, index=False)
    LOGGER.info("Wrote %s rows to %s (%d servers, %d customers)", f"{len(frame):,}",
                args.output, frame.server_id.nunique(), frame.customer_id.nunique())
    LOGGER.info("Injected anomaly rate: %.3f%%\n%s", frame.is_anomaly.mean() * 100,
                frame.anomaly_type.value_counts().to_string())
    LOGGER.info("Metric statistics:\n%s", frame[METRICS].describe().round(2).to_string())


if __name__ == "__main__":
    main()
