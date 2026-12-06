"""Answer operational questions with excerpts that can be checked against their sources."""
from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from llm.client import GroqClient, NO_EVIDENCE
from llm.prompts import RAG_SYSTEM
from rag.retriever import retrieve
from safety.guardrails import guard_text, validate_output


class CitedAnswer(BaseModel):
    """A structured response citing filenames from the retrieved evidence."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    answer: str = Field(min_length=1, max_length=4000)
    citations: list[str] = Field(max_length=20)


def _supported(reply: CitedAnswer, passages: list[dict]) -> bool:
    """Require a retrieved source for every excerpt and an excerpt for every citation."""
    cited = set(reply.citations)
    if not cited or not cited.issubset({item["source"] for item in passages}):
        return False
    if len(cited) != len(reply.citations):
        return False
    used = set()
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", reply.answer):
        fragment = " ".join(sentence.split()).strip()
        matches = {item["source"] for item in passages if item["source"] in cited
                   and fragment in " ".join(item["text"].split())}
        if not fragment or not matches:
            return False
        used.update(matches)
    return used == cited


def ask(question: str, k: int = 3, client: GroqClient | None = None,
        mmr: bool = False) -> dict[str, Any]:
    """Retrieve top-k passages, answer from supporting text and retain retrieval evidence."""
    question = guard_text(question)
    if not question:
        raise ValueError("Provide a runbook question")
    client = client or GroqClient(component="rag")
    contexts = retrieve(question, k=k, mmr=mmr)
    result = {"answer": NO_EVIDENCE, "citations": [], "contexts": contexts, "mode": client.mode}
    # Chroma still returns neighbours for unrelated questions. Filter before prompting.
    passages = [item for item in contexts if item["score"] >= 0.32]
    if not passages:
        return result
    user = json.dumps({"question": question, "contexts": [
        {key: item[key] for key in ("source", "section", "text")} for item in passages
    ]})
    response = client.generate(RAG_SYSTEM, user, temperature=0.0, top_p=0.95,
                               max_output_tokens=768, json_mode=True)
    try:
        reply = validate_output(CitedAnswer, response)
    except ValidationError:
        return result
    if reply.answer != NO_EVIDENCE and _supported(reply, passages):
        result.update(answer=reply.answer, citations=reply.citations)
    return result
