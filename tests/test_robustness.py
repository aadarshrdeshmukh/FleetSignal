from llm.robustness_study import run_study


def test_robustness_records_fixed_input_and_eight_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_MODE", "mock")
    data = run_study(tmp_path)
    assert len(data) == 8 and data.event_id.nunique() == 1
    assert data[["temperature", "top_p"]].drop_duplicates().shape[0] == 8
    assert set(data.variation) == {"synthetic mock"}
    assert data.latency_ms.ge(0).all()
    assert (tmp_path / "robustness.csv").is_file()
