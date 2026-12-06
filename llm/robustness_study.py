"""Run a fixed CPU incident through the eight requested sampling configurations."""
from __future__ import annotations

import logging
from pathlib import Path
from time import perf_counter

import pandas as pd

from config import METRICS, OUTPUT_DIR, configure_logging
from detection.events import build_event
from llm.client import GroqClient
from llm.summarizer import summarize


def fixed_event() -> dict:
    """Return one explicitly constructed incident for a controlled prompt comparison."""
    row = dict(zip(METRICS, [91., 58., 235., 48., 188., 41.]))
    row.update(timestamp="2025-01-10T15:00:00Z", server_id="srv-001", customer_id="cust-001")
    return build_event(pd.DataFrame([row]), "Statistical Thresholds", 4.1,
                       dict(zip(METRICS, [4.1, 0.2, 0.7, 0.1, 1.8, 0.3])))


def run_study(out: Path = OUTPUT_DIR, client: GroqClient | None = None) -> pd.DataFrame:
    """Measure end-to-end report latency and save every generated report for inspection."""
    client = client or GroqClient(component="robustness")
    event = fixed_event()
    records = []
    for temperature in (0.0, 0.4, 0.8, 1.2):
        for top_p in (0.5, 0.95):
            start = perf_counter()
            report = summarize(event, client=client, temperature=temperature, top_p=top_p)
            records.append({"event_id": event["event_id"], "mode": client.mode, "model": client.model,
                            "variation": "synthetic mock" if client.mode == "mock" else "Groq generation",
                            "temperature": temperature, "top_p": top_p, "latency_ms": (perf_counter()-start)*1000,
                            **report.model_dump()})
    results = pd.DataFrame(records)
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "robustness.csv", index=False)
    return results


if __name__ == "__main__":
    configure_logging()
    logging.getLogger(__name__).info("\n%s", run_study()[["mode", "temperature", "top_p", "severity", "summary"]].to_string(index=False))
