"""Groq SDK integration and deterministic local demonstration responses."""
from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv
from groq import APIConnectionError, APIStatusError, Groq

from config import ROOT, SEED
from safety.guardrails import BlockedText, guard_input, guard_text, inspect_text, output_flags
from safety.observability import record_call, record_guardrail


LOGGER = logging.getLogger(__name__)
NO_EVIDENCE = "not found in runbooks"
STOP_WORDS = set(
    "a an and are as at be by can do does for from how i in is it of on or our "
    "should that the their this to we what when which why with you your "
    "steps step service server runbooks runbook incident get my would could".split()
)


def _keywords(text: str) -> set[str]:
    """Extract content words to select an excerpt from retrieved evidence."""
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOP_WORDS


def _mock_rag(payload: dict[str, Any]) -> dict[str, Any]:
    """Return traceable sentences from the supplied chunks or abstain."""
    query = _keywords(payload["question"])
    candidates: list[tuple[int, int, str, str]] = []
    intents = [
        ({"own", "owns", "owner", "responsible", "team"}, ("owner",)),
        ({"rollback", "undo", "revert"}, ("rollback",)),
        ({"fix", "resolve", "mitigate", "remediate", "repair", "recover", "install", "reclaim",
          "change", "handle"}, ("fix", "mitigat", "remediat")),
        ({"diagnose", "diagnosis", "verify", "check", "confirm", "distinguish",
          "measurement", "compare"}, ("diagnos", "investigat")),
        ({"symptoms", "signals", "indicates"}, ("symptom",)),
    ]
    # In an alert followed by a question, the final clause conveys what the operator needs.
    request = _keywords(re.split(r"(?<=[.!?])\s+", payload["question"])[-1])
    desired = next((sections for words, sections in intents if request & words), ())
    for rank, context in enumerate(payload["contexts"]):
        source = context["source"]
        text = context["text"]
        vocabulary = _keywords(source + " " + text)
        overlap = query & vocabulary
        if not overlap:
            continue
        # A runbook about a JVM leak can describe the fault without specifying its budget.
        specific = {"budget", "price", "pricing", "cost", "salary", "manufacturer", "password"}
        if (query & specific) - vocabulary:
            continue
        section = context.get("section", "").lower()
        for index, line in enumerate(text.splitlines()):
            if line.startswith("#"):
                section = line.strip("# ").lower()
                continue
            paragraph = line.strip(" *-")
            if not paragraph:
                continue
            sentences = re.split(r"(?<=[.!?])\s+", paragraph)
            # Skip partial sentences at fixed-size chunk boundaries.
            full = [s for s in sentences if s[:1].isupper() and s.endswith((".", "!", "?"))]
            if not full and section.startswith("owner") and len(paragraph) < 100:
                full = [paragraph]
            if not full:
                continue
            section_match = any(key in section for key in desired)
            evidence_words = _keywords(" ".join(full))
            score = (len(query & evidence_words) + 2 * len(request & evidence_words)
                     + len(overlap) + 10 * int(section_match))
            candidates.append((score, -(100 * rank + index), " ".join(full[:3]), source))
    if not candidates:
        return {"answer": NO_EVIDENCE, "citations": []}
    _, _, sentence, source = max(candidates)
    return {"answer": sentence, "citations": [source]}


def _mock_answer(system: str, user: str, temperature: float, top_p: float) -> str:
    """Dispatch the explicit prompt task to a reproducible offline response."""
    if "[SUMMARY]" in system:
        from llm.summarizer import mock_summary

        return json.dumps(mock_summary(json.loads(user), temperature, top_p))
    if "[RAG]" in system:
        return json.dumps(_mock_rag(json.loads(user)))
    if "[DECIDE]" in system:
        return json.dumps({"action": "alert_only", "reason": "Verify the abnormal readings."})
    return ("Review recent changes and compare the affected server's metrics with "
            "its baseline. Confirm the cause with the service owner before acting.")


def _estimate_tokens(text: str) -> int:
    """Approximate tokens at four characters each when provider usage is unavailable."""
    return math.ceil(len(text) / 4)


class GroqClient:
    """Generate responses using an environment-selected Groq or mock backend."""

    def __init__(self, component: str = "llm") -> None:
        load_dotenv(ROOT / ".env", override=False)
        key = os.getenv("GROQ_API_KEY", "").strip()
        requested = os.getenv("LLM_MODE", "auto").strip().lower() or "auto"
        if requested not in {"auto", "groq", "mock"}:
            raise ValueError("LLM_MODE must be auto, groq, or mock")
        self.mode = "groq" if key and requested != "mock" else "mock"
        self.model = os.getenv("GROQ_MODEL", "").strip() or "openai/gpt-oss-20b"
        self.component = component
        self.last_call: dict[str, Any] = {}
        self._api_key = key
        if self.mode == "mock":
            reason = "LLM_MODE=mock" if requested == "mock" else "GROQ_API_KEY is missing"
            LOGGER.warning("Offline MOCK mode active (%s). Responses are simulated.", reason)

    def _live(self, system: str, user: str, temperature: float, top_p: float,
              max_output_tokens: int, json_mode: bool, call: dict[str, Any]) -> str:
        """Retry transient service and timeout errors with bounded exponential backoff."""
        if json_mode and "json" not in system.lower():
            system += "\nReturn a JSON object."
        options: dict[str, Any] = {}
        if json_mode:
            options["response_format"] = {"type": "json_object"}
        if self.model.startswith("openai/gpt-oss-"):
            options["reasoning_effort"] = "low"
        with Groq(api_key=self._api_key, timeout=30.0, max_retries=0) as client:
            for attempt in range(1, 4):
                call["attempts"] = attempt
                try:
                    response = client.chat.completions.create(
                        model=self.model, messages=[
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                        seed=SEED, temperature=temperature, top_p=top_p,
                        max_completion_tokens=max_output_tokens, **options,
                    )
                    break
                except (APIConnectionError, APIStatusError) as exc:
                    if isinstance(exc, APIStatusError) and not (
                        exc.status_code == 429 or 500 <= exc.status_code < 600
                    ):
                        raise
                    if attempt == 3:
                        raise
                    LOGGER.warning("Transient Groq error, retrying after attempt %d", attempt)
                    time.sleep(2 ** (attempt - 1))
        text = (response.choices[0].message.content or "") if response.choices else ""
        if not text and not json_mode:
            raise ValueError("Groq returned no text")
        if response.usage is not None:
            call["input_tokens"] = response.usage.prompt_tokens
            call["output_tokens"] = response.usage.completion_tokens
            call["input_tokens_estimated"] = False
            call["output_tokens_estimated"] = False
        return text

    def generate(self, system: str, user: str, temperature: float = 0.0, top_p: float = 0.95,
                 max_output_tokens: int = 1024, json_mode: bool = False) -> str:
        """Return generated text and record timing and usage, including failed requests."""
        start = time.perf_counter()
        call = {
            "timestamp": datetime.now(timezone.utc).isoformat(), "component": self.component,
            "mode": self.mode, "model": self.model, "attempts": 1, "success": False,
            "input_tokens": _estimate_tokens(system + user), "input_tokens_estimated": True,
            "output_tokens": 0, "output_tokens_estimated": True, "guardrail_flags": [],
        }
        try:
            if json_mode:
                user = json.dumps(guard_input(json.loads(user))) if user.lstrip().startswith(("{", "[")) else guard_text(user)
            else:
                user = guard_text(user)
            if self.mode == "mock":
                text = _mock_answer(system, user, temperature, top_p)
            else:
                text = self._live(system, user, temperature, top_p, max_output_tokens, json_mode, call)
            if call["output_tokens_estimated"]:
                call["output_tokens"] = _estimate_tokens(text)
            flags = inspect_text(text, output=True)
            if json_mode and not flags:
                try:
                    flags = output_flags(json.loads(text))
                except json.JSONDecodeError:
                    pass  # The caller's schema validation handles malformed output.
            if flags:
                record_guardrail(flags)
                raise BlockedText(flags)
            call["success"] = True
            return text
        except BlockedText as exc:
            call["guardrail_flags"] = exc.flags
            raise
        finally:
            call["latency_ms"] = (time.perf_counter() - start) * 1000
            self.last_call = call
            record_call(call)
