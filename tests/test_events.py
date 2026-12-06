"""Ensure incident JSON contains only finite, causally scoped telemetry."""

import pandas as pd
import pytest
from pydantic import ValidationError

from config import METRICS
from data.generate_data import generate_data
from detection.events import AnomalyEvent, build_event


def test_event_history_roundtrip_and_identity() -> None:
    history = generate_data(1, 1).head(20)
    z = dict.fromkeys(METRICS, 0.5)
    event = build_event(history.iloc[::-1], "Isolation Forest", 0.42, z)
    assert event == build_event(history, "Isolation Forest", 0.42, z)
    assert len(event["recent_window"]) == 12
    assert event["recent_window"][0]["timestamp"].endswith("00:40:00Z")
    assert event["recent_window"][-1]["timestamp"] == event["timestamp"]
    assert AnomalyEvent.model_validate(event).model_dump(mode="json") == event
    assert build_event(history.tail(1), "Autoencoder", 0.42, z)["event_id"] != event["event_id"]


def test_event_rejects_cross_server_history() -> None:
    with pytest.raises(ValueError, match="one identified server"):
        build_event(generate_data(2, 1), "test", 0.1, dict.fromkeys(METRICS, 0.0))


def test_event_rejects_nonfinite_missing_and_misaligned_input() -> None:
    data = generate_data(1, 1).head(3)
    z = dict.fromkeys(METRICS, 0.1)
    with pytest.raises(ValidationError):
        build_event(data, "test", float("inf"), z)
    with pytest.raises(ValidationError):
        build_event(data, "test", 0.1, {})
    event = build_event(data, "test", 0.1, z)
    with pytest.raises(ValidationError):
        AnomalyEvent.model_validate({**event, "timestamp": "2025-01-06T00:11:00Z"})
    with pytest.raises(ValidationError, match="strictly increasing"):
        AnomalyEvent.model_validate({**event, "recent_window": event["recent_window"][::-1]})
    with pytest.raises(ValidationError):
        build_event(pd.concat([data, data.tail(1)]), "test", 0.1, z)
