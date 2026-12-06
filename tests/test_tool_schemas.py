"""Keep panel examples executable against the same schemas used by LangChain."""
import json

from config import ROOT
from agent.tools import TOOLS


def test_export_covers_five_tools_with_three_valid_examples():
    saved = json.loads((ROOT / "docs" / "tool_schemas.json").read_text())
    entries = saved.get("tools", saved) if isinstance(saved, dict) else saved
    if isinstance(entries, dict):
        entries = list(entries.values())
    assert len(entries) == len(TOOLS) == 5
    for entry in entries:
        assert len(entry["examples"]) == 3
        assert entry["name"] in TOOLS
        tool = TOOLS[entry["name"]]
        assert entry["parameters"] == tool.args_schema.model_json_schema()
        for example in entry["examples"]:
            call = example["expected_tool_call"]
            assert call["name"] == entry["name"] and example["prompt"]
            tool.args_schema.model_validate(call["args"])
