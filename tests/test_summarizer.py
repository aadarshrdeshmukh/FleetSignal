"""Verify incident reports and fallback behaviour with no provider network call."""
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from llm.robustness_study import fixed_event
from llm.summarizer import IncidentReport, mock_summary, summarize


def test_offline_incident_report(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "mock")
    report = summarize(fixed_event())
    assert isinstance(report, IncidentReport) and report.severity == "high"
    assert "cpu_util" in report.impacted_metrics


def test_sampling_examples_are_deterministic():
    event = fixed_event()
    variants = [mock_summary(event, temperature, top_p)["summary"]
                for temperature in (0.0, 0.4, 0.8, 1.2) for top_p in (0.5, 0.95)]
    assert len(set(variants)) == 8
    assert variants[0] == mock_summary(event, 0, .5)["summary"]


def test_report_retries_invalid_response():
    event = fixed_event()
    valid = IncidentReport.model_validate(mock_summary(event, 0, 0.95))
    client = Mock()
    client.generate.side_effect = ["bad JSON", valid.model_dump_json()]
    assert summarize(event, client) == valid and client.generate.call_count == 2


def test_report_has_rule_based_fallback():
    client = Mock()
    client.generate.return_value = "bad JSON"
    assert summarize(fixed_event(), client).confidence <= 0.5
    assert client.generate.call_count == 2


@pytest.mark.parametrize("bad_field", [
    {"severity": "unknown"}, {"confidence": 1.1},
    {"summary": "First sentence. Second sentence. Third sentence."},
])
def test_report_schema_rejects_invalid_values(bad_field):
    valid = mock_summary(fixed_event(), 0, .95)
    with pytest.raises(ValidationError):
        IncidentReport.model_validate({**valid, **bad_field})
