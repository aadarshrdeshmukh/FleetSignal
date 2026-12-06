"""Check Groq's actual HTTP request shape without network access."""
import json

import httpx
import pytest
from groq import APIStatusError

from llm import client as module


def configure_groq(monkeypatch, expected_statuses):
    responses = iter(expected_statuses)
    requests = []
    delays = []
    sdk = module.Groq

    def respond(request):
        requests.append(request)
        status = next(responses)
        if status != 200:
            return httpx.Response(status, json={"error": {"message": "test provider error"}})
        return httpx.Response(200, json={
            "id": "chat-test", "object": "chat.completion", "created": 1,
            "model": "openai/gpt-oss-20b",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"ok": true}'},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 31, "completion_tokens": 7, "total_tokens": 38},
        })

    def local_sdk(**kwargs):
        assert kwargs["timeout"] == 30 and kwargs["max_retries"] == 0
        return sdk(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

    monkeypatch.setenv("LLM_MODE", "auto")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setattr(module, "Groq", local_sdk)
    monkeypatch.setattr(module.time, "sleep", delays.append)
    return module.GroqClient(), requests, delays


def test_groq_request_and_usage(monkeypatch):
    client, requests, _ = configure_groq(monkeypatch, [200])
    assert client.generate("Act as an SRE.", "CPU alert", 0.4, 0.5, 512, True) == '{"ok": true}'
    request = requests[0]
    payload = json.loads(request.content)
    assert request.url.path == "/openai/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer test-key"
    assert payload["model"] == "openai/gpt-oss-20b" and payload["seed"] == 42
    assert payload["temperature"] == 0.4 and payload["top_p"] == 0.5
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["max_completion_tokens"] == 512
    assert [item["role"] for item in payload["messages"]] == ["system", "user"]
    assert client.last_call["input_tokens"] == 31 and client.last_call["output_tokens"] == 7
    assert client.last_call["success"] and client.last_call["latency_ms"] >= 0


def test_groq_retries_transient_errors(monkeypatch):
    client, requests, delays = configure_groq(monkeypatch, [429, 503, 200])
    client.generate("System", "Question")
    assert len(requests) == 3 and delays == [1, 2]


@pytest.mark.parametrize("statuses, attempts", [([400], 1), ([503, 503, 503], 3)])
def test_groq_records_provider_failure(monkeypatch, statuses, attempts):
    client, requests, _ = configure_groq(monkeypatch, statuses)
    with pytest.raises(APIStatusError):
        client.generate("System", "Question")
    assert len(requests) == client.last_call["attempts"] == attempts
    assert client.last_call["success"] is False


def test_no_key_uses_mock(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "auto")
    monkeypatch.setenv("GROQ_API_KEY", "")
    client = module.GroqClient()
    assert client.mode == "mock"
    assert client.generate("System", "Question") == client.generate("System", "Question")
