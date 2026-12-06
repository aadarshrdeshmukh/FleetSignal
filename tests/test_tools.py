"""Validate local monitoring tools, their public schemas, and retry-safe side effects."""
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import ValidationError

import config
from agent.tools import TOOLS, create_ticket, export_schemas, get_server_metrics, scale_servers, send_alert
from data.generate_data import generate_data


@pytest.fixture()
def fleet(tmp_path, monkeypatch):
    path = tmp_path / "metrics.parquet"
    generate_data(3, 1).to_parquet(path, index=False)
    monkeypatch.setattr(config, "DATA_PATH", path)
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    return tmp_path


def test_metrics_window_excludes_future_and_other_servers(fleet):
    rows = TOOLS["get_server_metrics"].invoke({"server_id": "srv-001", "window": 3,
                                               "as_of": "2025-01-06T01:00:00Z"})
    assert len(rows) == 3
    assert [r["timestamp"][-9:] for r in rows] == ["00:50:00Z", "00:55:00Z", "01:00:00Z"]
    assert all(r["server_id"] == "srv-001" and set(config.METRICS) <= r.keys() for r in rows)
    with pytest.raises(ValueError):
        get_server_metrics("missing", 3)


def test_scale_policy_and_retries(fleet):
    with pytest.raises(PermissionError):
        scale_servers("cust-001", 2, "Observed sustained pressure")
    with pytest.raises(ValidationError):
        scale_servers("cust-001", 2, "Needs human approval", approved="true")
    with pytest.raises(ValidationError):
        scale_servers("cust-001", config.MAX_SCALE_DELTA + 1, "Too large", approved=True)
    assert not (fleet / "fleet_state.json").exists()
    def approved_scale(_):
        return scale_servers("cust-001", 2, "Queue growth", approved=True, request_id="event-1")
    with ThreadPoolExecutor(max_workers=3) as threads:
        results = list(threads.map(approved_scale, range(3)))
    assert all(result["previous"] == 3 and result["new_size"] == 5 for result in results)
    assert json.loads((fleet / "fleet_state.json").read_text())["customers"] == {"cust-001": 5}
    with pytest.raises(ValueError, match="Unknown"):
        scale_servers("unknown", 1, "Queue growth", approved=True)


def test_schema_export_and_action_files(fleet):
    path = fleet / "schemas.json"
    export_schemas(path)
    assert path.read_text() == (config.ROOT / "docs" / "tool_schemas.json").read_text()
    entries = json.loads(path.read_text())["tools"]
    assert len(entries) == 5
    assert all(len(e["examples"]) == 3 for e in entries)
    for _ in range(2):
        alert = send_alert("compute-oncall", "high", "Check process CPU.", request_id="event-1")
        ticket = create_ticket("Investigate leak", "Heap remains elevated.", "high", request_id="event-1")
    assert json.loads((fleet / "alerts.log").read_text()) == alert
    assert json.loads((fleet / "tickets.json").read_text()) == [ticket]
