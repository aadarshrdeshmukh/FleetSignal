"""Verify answer attribution, abstention and raw retrieval evidence retention."""
import json
from unittest.mock import Mock

import pytest

from llm.client import NO_EVIDENCE
from rag import assistant

PASSAGE = {"source": "jvm.md", "section": "Fix", "score": 0.76,
           "text": "Drain the leaking JVM replica. Capture its heap histogram before replacing it."}


def test_mock_answer_quotes_passage(monkeypatch):
    monkeypatch.setattr(assistant, "retrieve", lambda *a, **kw: [PASSAGE])
    result = assistant.ask("How do I fix the leaking JVM replica?")
    assert result["mode"] == "mock"
    assert result["answer"] == PASSAGE["text"]
    assert result["citations"] == ["jvm.md"]


def test_low_similarity_abstains_without_call(monkeypatch):
    low = {**PASSAGE, "score": 0.09}
    client = Mock(mode="mock")
    monkeypatch.setattr(assistant, "retrieve", lambda *a, **kw: [low])
    result = assistant.ask("How long does bread take to rise?", client=client)
    assert result == {"answer": NO_EVIDENCE, "citations": [], "contexts": [low], "mode": "mock"}
    client.generate.assert_not_called()


def test_related_but_missing_detail(monkeypatch):
    monkeypatch.setattr(assistant, "retrieve", lambda *a, **kw: [PASSAGE])
    assert assistant.ask("What budget is allocated for the leaking JVM?")["answer"] == NO_EVIDENCE


@pytest.mark.parametrize("text,sources", [
    (PASSAGE["text"], ["guessed.md"]), ("Scale all servers immediately.", ["jvm.md"]),
    (PASSAGE["text"], []),
])
def test_unsupported_output_abstains(monkeypatch, text, sources):
    monkeypatch.setattr(assistant, "retrieve", lambda *a, **kw: [PASSAGE])
    client = Mock(mode="groq")
    client.generate.return_value = json.dumps({"answer": text, "citations": sources})
    result = assistant.ask("How do I fix leaking JVM replicas?", client=client)
    assert result["answer"] == NO_EVIDENCE and result["citations"] == []
