"""Exercise five real detector alarms through the offline graph in an isolated workspace."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from agent.scenarios import SCENARIOS, scenario_event
from config import ROOT
from data.generate_data import generate_data
from detection.evaluate import evaluate
from rag.ingest import ingest


def test_unknown_scenario_is_rejected_before_loading_data() -> None:
    with pytest.raises(ValueError, match="Unknown scenario"):
        scenario_event("unknown")


def test_all_five_mock_scenarios(tmp_path: Path) -> None:
    data_path = tmp_path / "metrics.parquet"
    fleet = generate_data(12, 14)
    fleet.to_parquet(data_path, index=False)
    evaluate(fleet, tmp_path)
    ingest(db_dir=tmp_path / "chroma")
    false_alarm = scenario_event("false_positive", data_path=data_path, out=tmp_path)
    assert max(abs(z) for z in false_alarm["deviations"].values()) < 2
    env = {**os.environ, "LLM_MODE": "mock", "FLEETSIGNAL_DATA_PATH": str(data_path),
           "FLEETSIGNAL_OUTPUT_DIR": str(tmp_path)}
    run = subprocess.run([sys.executable, "-m", "agent.scenarios"], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=180)
    assert run.returncode == 0, run.stderr
    for name in SCENARIOS.values():
        assert f"{name} |" in run.stderr
    assert run.stderr.count("Final action: ") == len(SCENARIOS)
    assert "Final action: ignore" in run.stderr
    assert "pending_approval" in run.stderr
