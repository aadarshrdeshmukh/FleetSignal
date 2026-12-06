"""Shared fleet assumptions and project paths. All timestamps represent UTC."""
from __future__ import annotations

import logging
import os
from pathlib import Path

PROJECT_NAME = "FleetSignal"
SEED = 42
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_PATH = Path(os.getenv("FLEETSIGNAL_DATA_PATH", os.getenv("CLOUDWATCH_DATA_PATH", DATA_DIR / "metrics.parquet")))
OUTPUT_DIR = Path(os.getenv("FLEETSIGNAL_OUTPUT_DIR", os.getenv("CLOUDWATCH_OUTPUT_DIR", ROOT / "outputs")))
METRICS = ["cpu_util", "memory_util", "network_mbps", "storage_util",
           "response_time_ms", "disk_io_mbps"]
INTERVAL_MINUTES = 5
SERVERS = 5000
CUSTOMERS = 200
TRAIN_FRACTION = 0.7
MAX_SCALE_DELTA = 3
MEMORY_SIZE = 5


def fleet_calculations(servers: int = SERVERS, customers: int = CUSTOMERS) -> dict[str, int | float]:
    """Compute individual scalar readings for a fleet with 365-day retention."""
    if servers < 1 or customers < 1:
        raise ValueError("Fleet and customer counts must be positive")
    cycles = 24 * 60 // INTERVAL_MINUTES
    per_cycle = servers * len(METRICS)
    return {
        "metrics_per_cycle": per_cycle,
        "cycles_per_server_per_day": cycles,
        "readings_per_day": per_cycle * cycles,
        "readings_per_server_per_day": len(METRICS) * cycles,
        "readings_per_year": per_cycle * cycles * 365,
        "servers_per_customer": servers / customers,
    }


def print_calculations() -> None:
    """Print the deployment assumptions and computed results for the panel."""
    for name, value in fleet_calculations().items():
        print(f"{name.replace('_', ' ')} = {value:,.0f}")


def configure_logging() -> None:
    """Use compact human-readable logging for CLI entry points."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s | %(message)s")


if __name__ == "__main__":
    print_calculations()
