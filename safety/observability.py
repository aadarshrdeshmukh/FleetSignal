"""Persist bounded call metadata in JSON Lines and aggregate measured usage."""
from __future__ import annotations

import json
import logging
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from filelock import FileLock

import config
from llm.prompts import PROMPT_VERSION

LOGGER = logging.getLogger(__name__)


def _append(name: str, row: dict[str, Any]) -> None:
    path = config.OUTPUT_DIR / name
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock", timeout=5), path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, allow_nan=False) + "\n")
    except (OSError, TimeoutError):
        LOGGER.warning("Could not write %s", name)


def _price(key: str) -> float:
    try:
        price = float(os.environ.get(key, 0))
        return price if math.isfinite(price) and price >= 0 else 0
    except ValueError:
        return 0


def record_call(call: dict[str, Any]) -> None:
    """Log one LLM invocation, including retries, estimates and guardrail flags."""
    dollars = (call["input_tokens"] * _price("INPUT_PRICE_PER_MILLION")
               + call["output_tokens"] * _price("OUTPUT_PRICE_PER_MILLION")) / 1e6
    _append("llm_calls.jsonl", {**call, "prompt_version": PROMPT_VERSION,
                               "estimated_cost": dollars if call["mode"] == "groq" else 0})


def record_guardrail(flags: list[str]) -> None:
    """Persist only policy labels and time for blocked input or actions."""
    _append("guardrail_hits.jsonl", {"timestamp": datetime.now(timezone.utc).isoformat(),
                                    "guardrail_flags": flags})


def read_records(name: str, directory: Path | None = None) -> list[dict]:
    """Read complete records, tolerating an in-progress trailing write."""
    path = (directory or config.OUTPUT_DIR) / name
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def metrics_summary(directory: Path | None = None) -> dict:
    """Calculate latency percentiles, errors, usage, cost and recorded policy hits."""
    calls = read_records("llm_calls.jsonl", directory)
    latencies = [row["latency_ms"] for row in calls]
    return {"calls": len(calls), "p50_ms": float(np.percentile(latencies, 50)) if calls else None,
            "p95_ms": float(np.percentile(latencies, 95)) if calls else None,
            "error_rate": sum(not row["success"] for row in calls)/len(calls) if calls else None,
            "total_tokens": sum(r["input_tokens"] + r["output_tokens"] for r in calls),
            "estimated_cost": sum(r["estimated_cost"] for r in calls),
            "guardrail_hits": len(read_records("guardrail_hits.jsonl", directory))}
