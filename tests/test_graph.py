"""Verify the approval transition and idempotency without a remote service."""
import pytest

import config
from agent import graph
from data.generate_data import generate_data
from detection.events import build_event


def test_exact_proposal_waits_for_approval_and_scales_once(tmp_path, monkeypatch):
    frame = generate_data(2, 1)
    path = tmp_path / "metrics.parquet"
    frame.to_parquet(path, index=False)
    monkeypatch.setattr(config, "DATA_PATH", path)
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(graph, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(graph.tools, "search_runbook", lambda query: [])
    history = frame.loc[frame.server_id == "srv-001"].head(12)
    z = dict.fromkeys(config.METRICS, 0.0)
    z["cpu_util"] = 4.5
    event = build_event(history, "Test detector", 1.0, z)

    pending = graph.run_agent(event)
    assert (pending["action"], pending["status"]) == ("scale", "pending_approval")
    assert not (tmp_path / "fleet_state.json").exists()
    completed = graph.run_agent(event, approved=True)
    assert completed["status"] == "executed"
    assert completed["delta"] == pending["delta"] == 1
    assert completed["result"]["new_size"] == completed["result"]["previous"] + 1
    assert graph.run_agent(event, approved=True) == completed


def test_reject_mismatched_tenant(tmp_path, monkeypatch):
    frame = generate_data(1, 1)
    path = tmp_path / "metrics.parquet"
    frame.to_parquet(path, index=False)
    monkeypatch.setattr(config, "DATA_PATH", path)
    monkeypatch.setattr(graph, "OUTPUT_DIR", tmp_path)
    event = build_event(frame.head(12), "Test detector", 1.0, dict.fromkeys(config.METRICS, 0.0))
    with pytest.raises(ValueError, match="known customer"):
        graph.run_agent({**event, "customer_id": "cust-wrong"}, approved=True)
