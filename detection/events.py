"""Canonical events shared by detectors, Groq prompts, the agent and FastAPI."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any
from uuid import NAMESPACE_URL, uuid5

import pandas as pd
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from config import INTERVAL_MINUTES, METRICS


def _utc_reading_time(value: datetime) -> datetime:
    """Normalize one five-minute sampling timestamp to UTC."""
    utc = (value.replace(tzinfo=timezone.utc) if value.tzinfo is None
           else value.astimezone(timezone.utc))
    if utc.minute % INTERVAL_MINUTES or utc.second or utc.microsecond:
        raise ValueError("Timestamp must be aligned to a five-minute sampling interval")
    return utc


def _metric_keys(values: dict[str, float]) -> dict[str, float]:
    """Validate a complete map and keep a stable presentation order."""
    if set(values) != set(METRICS):
        raise ValueError(f"Expected exactly these metric names: {', '.join(METRICS)}")
    return {name: values[name] for name in METRICS}


ReadingTime = Annotated[datetime, AfterValidator(_utc_reading_time)]
MetricMap = Annotated[dict[str, FiniteFloat], AfterValidator(_metric_keys)]
Identifier = Annotated[str, Field(min_length=1, max_length=160)]


class RecentReading(BaseModel):
    """One UTC sample in a server's incident history."""

    model_config = ConfigDict(extra="forbid")
    timestamp: ReadingTime
    cpu_util: FiniteFloat
    memory_util: FiniteFloat
    network_mbps: FiniteFloat
    storage_util: FiniteFloat
    response_time_ms: FiniteFloat
    disk_io_mbps: FiniteFloat


class AnomalyEvent(BaseModel):
    """A detector score, raw metrics, train-relative z-scores and causal history."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    event_id: Identifier
    server_id: Identifier
    customer_id: Identifier
    timestamp: ReadingTime
    anomaly_score: FiniteFloat
    model: Identifier
    metrics: MetricMap
    deviations: MetricMap
    recent_window: Annotated[list[RecentReading], Field(max_length=12)]

    @model_validator(mode="after")
    def check_history(self) -> AnomalyEvent:
        """Allow telemetry gaps but require ordered history ending at this event."""
        if not self.recent_window:
            return self
        samples = self.recent_window
        if any(a.timestamp >= b.timestamp for a, b in zip(samples, samples[1:])):
            raise ValueError("Incident history timestamps must be strictly increasing")
        last = samples[-1]
        if last.timestamp != self.timestamp or last.model_dump(exclude={"timestamp"}) != self.metrics:
            raise ValueError("The final history sample must match the event timestamp and metrics")
        return self


def build_event(
    history: pd.DataFrame, model: str, score: float, deviations: dict[str, float]
) -> dict[str, Any]:
    """Build JSON for the most recent sample of a single server and tenant."""
    required = {"server_id", "customer_id", "timestamp", *METRICS}
    if history.empty or not required.issubset(history.columns):
        raise ValueError("Incident history requires at least one complete telemetry row")
    scope = history[["server_id", "customer_id"]].drop_duplicates()
    if len(scope) != 1 or scope.isna().any().any():
        raise ValueError("Incident history must belong to one identified server and customer")
    ordered = history.assign(timestamp=pd.to_datetime(history["timestamp"], utc=True)).sort_values(
        "timestamp"
    )
    window = ordered.tail(12)
    records = window[["timestamp", *METRICS]].to_dict(orient="records")
    row = window.iloc[-1]
    timestamp = row["timestamp"].isoformat()
    # Keep the original namespace so saved incidents retain their deterministic IDs.
    identity = f"cloudwatch/{row['customer_id']}/{row['server_id']}/{timestamp}/{model}"
    event = AnomalyEvent(
        event_id=str(uuid5(NAMESPACE_URL, identity)),
        server_id=row["server_id"], customer_id=row["customer_id"],
        timestamp=row["timestamp"], anomaly_score=score, model=model,
        metrics={name: float(row[name]) for name in METRICS},
        deviations=deviations, recent_window=records,
    )
    return event.model_dump(mode="json")
