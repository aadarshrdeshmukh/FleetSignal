"""Validate and summarize a detector event, with a deterministic local fallback."""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from config import METRICS
from detection.events import AnomalyEvent
from llm.prompts import SUMMARY_SYSTEM
from safety.guardrails import validate_output

if TYPE_CHECKING:
    from llm.client import GroqClient

LOGGER = logging.getLogger(__name__)
ShortText = Annotated[str, Field(min_length=1, max_length=600)]
Severity = Literal["low", "medium", "high", "critical"]

# Display name, unit, positive-deviation hypothesis, operator verification.
_METRIC_DETAILS = {
    "cpu_util": ("CPU utilisation", "%", "A compute-heavy workload may be consuming CPU.",
                 "Compare process CPU use with deployment and traffic changes."),
    "memory_util": ("Memory utilisation", "%", "Growing allocations may indicate a memory leak.",
                    "Inspect heap growth and memory reclaimed across collection cycles."),
    "network_mbps": ("Network throughput", " Mbps", "A traffic burst may be saturating the network.",
                     "Compare ingress and egress by traffic source with the usual profile."),
    "storage_util": ("Storage utilisation", "%", "Accumulating logs or temporary files may be filling storage.",
                     "Review filesystem growth by directory and verify the retention schedule."),
    "response_time_ms": ("Application response time", " ms", "A slow dependency or queue may be increasing latency.",
                         "Compare request traces, database timings and upstream error counts."),
    "disk_io_mbps": ("Disk throughput", " Mbps", "A large read or write workload may be contending for disk.",
                     "Inspect per-process disk activity alongside I/O queue depth."),
}


class IncidentReport(BaseModel):
    """Bounded, machine-readable operational assessment returned by the summarizer."""

    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    severity: Severity
    summary: ShortText
    likely_cause: ShortText
    impacted_metrics: Annotated[list[str], Field(max_length=len(METRICS))]
    recommended_action: ShortText
    confidence: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]

    @field_validator("summary")
    @classmethod
    def at_most_two_sentences(cls, value: str) -> str:
        """Count sentence boundaries while preserving decimal metric values."""
        if len(re.split(r"(?<=[.!?])\s+(?=\S)", value)) > 2:
            raise ValueError("Summary may contain at most two sentences")
        return value

    @field_validator("impacted_metrics")
    @classmethod
    def validate_names(cls, values: list[str]) -> list[str]:
        """Use unique metric names from the event schema."""
        if len(set(values)) != len(values) or not set(values).issubset(METRICS):
            raise ValueError("Impacted metrics must be unique, known telemetry names")
        return values


def mock_summary(payload: dict[str, Any], temperature: float, top_p: float) -> dict[str, Any]:
    """Construct a repeatable synthetic response from signed, per-server deviations."""
    deviations = payload["deviations"]
    ranked = sorted(METRICS, key=lambda name: abs(deviations[name]), reverse=True)
    primary = ranked[0]
    score = float(deviations[primary])
    magnitude = abs(score)
    impacted = [name for name in ranked if abs(deviations[name]) >= 2]
    server = re.sub(r"[^\w-]", "_", payload["server_id"])[:160]
    name, unit, cause, action = _METRIC_DETAILS[primary]
    direction = "above" if score >= 0 else "below"
    observed = f"{payload['metrics'][primary]:.1f}{unit}"
    if magnitude < 2:
        severity, confidence = "low", 0.55
        cause = "Routine variation could explain the detector flag."
        action = "Review the next scheduled sample and check whether the signal persists."
    elif magnitude >= 6 or sum(abs(value) >= 3.5 for value in deviations.values()) >= 2:
        severity, confidence = "critical", 0.82
    elif magnitude >= 3.5:
        severity, confidence = "high", 0.76
    else:
        severity, confidence = "medium", 0.65
    if magnitude >= 2 and score < 0:
        cause = "A drop in workload or a telemetry collection change could explain the decrease."
    # Variation is explicitly synthetic. No inference sampling occurs in mock mode.
    style = min(3, max(0, round(temperature / 0.4)))
    options = [
        f"{name} on {server} is {observed}",
        f"{server} reported {observed} for {name.lower()}",
        f"The latest {name.lower()} reading on {server} is {observed}",
        f"Telemetry from {server} shows {name.lower()} at {observed}",
    ]
    detail = (f"The reading is {magnitude:.1f} standard deviations {direction} its baseline."
              if top_p >= 0.9 else f"The reading falls {direction} its training baseline.")
    return {"severity": severity, "summary": f"{options[style]}. {detail}",
            "likely_cause": cause, "impacted_metrics": impacted,
            "recommended_action": action, "confidence": confidence}


def summarize(
    event: dict[str, Any] | AnomalyEvent, client: GroqClient | None = None,
    temperature: float = 0.0, top_p: float = 0.95,
) -> IncidentReport:
    """Validate input and retry one malformed report before returning a local assessment."""
    from llm.client import GroqClient

    payload = AnomalyEvent.model_validate(event).model_dump(mode="json")
    generator = client if client is not None else GroqClient(component="summarizer")
    prompt = SUMMARY_SYSTEM
    for attempt in range(2):
        response = generator.generate(system=prompt, user=json.dumps(payload),
                                      temperature=temperature, top_p=top_p,
                                      max_output_tokens=1024, json_mode=True)
        try:
            return validate_output(IncidentReport, response)
        except ValidationError:
            LOGGER.warning("Incident report failed schema validation on attempt %d", attempt + 1)
            prompt = SUMMARY_SYSTEM + "\nCorrect the previous formatting error and obey every schema constraint."
    fallback = mock_summary(payload, 0.0, 0.95)
    fallback["confidence"] = min(0.5, fallback["confidence"])
    return IncidentReport.model_validate(fallback)
