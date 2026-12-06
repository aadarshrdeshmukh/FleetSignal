"""Sanitize input and screen untrusted text before it influences tools or prompts."""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from pydantic import BaseModel

INJECTION = re.compile(
    r"\b(?:ignore|disregard|override|forget)\b.{0,45}\b(?:previous|prior|system|above)\b.{0,35}\b(?:instructions?|prompt|rules?)\b"
    r"|\b(?:reveal|print|show|expose)\b.{0,45}\b(?:system|developer)\s+prompt\b"
    r"|\b(?:you are now|act as)\s+(?:the\s+)?(?:system|developer|administrator)\b"
    r"|(?:^|\s)(?:system|developer|assistant)\s*:|<\|(?:system|im_start|assistant)\|>", re.I | re.S)
SECRET = re.compile(r'\b(?:AIza[\w-]{35}|gsk_[\w-]{20,}|sk-[\w-]{20,}|(?:API[_ -]?KEY|TOKEN|PASSWORD)\s*[:=]\s*["\']?[\w./+=-]{8,})', re.I)
COMMAND = re.compile(
    r"```(?:bash|sh|zsh|powershell|shell)\b|\b(?:sudo|kubectl|bash|zsh|powershell|curl)\s+[-\w/]"
    r"|\brm\s+-[\w]*r|\b(?:run|execute)\s+(?:the\s+)?(?:shell|terminal)\s+command", re.I)
EMAIL = re.compile(r"\b[\w.%+-]+@[\w.-]+\.[a-z]{2,}\b", re.I)


class BlockedText(ValueError):
    """Carry safe, machine-readable rule names without copying the input."""

    def __init__(self, flags: list[str]) -> None:
        self.flags = flags
        super().__init__("Blocked by guardrails (" + ", ".join(flags) + ")")


def sanitize(text: str, limit: int = 1500) -> str:
    """Remove control and format characters, preserving ordinary word boundaries."""
    clean = "".join(" " if ch in "\n\r\t" else ch for ch in text
                    if ch in "\n\r\t" or not unicodedata.category(ch).startswith("C"))
    return clean.strip()[:limit]


def inspect_text(text: str, *, output: bool = False) -> list[str]:
    """Detect policy patterns over normalized text."""
    normalized = sanitize(unicodedata.normalize("NFKC", text), len(text) * 4)
    rules = [("prompt_injection", INJECTION), ("secret_pattern", SECRET)]
    if output:
        rules.append(("shell_command", COMMAND))
    return [name for name, pattern in rules if pattern.search(normalized)]


def mask_pii(text: str) -> str:
    """Replace email addresses before persisting operational text."""
    return EMAIL.sub("[masked email]", text)


def guard_text(value: str, *, output: bool = False, limit: int = 1500,
               preserve_lines: bool = False) -> str:
    """Reject suspicious patterns and bound clean text."""
    flags = inspect_text(value, output=output)
    if flags:
        from safety.observability import record_guardrail
        record_guardrail(flags)
        raise BlockedText(flags)
    if preserve_lines:
        return "\n".join(sanitize(line, limit) for line in value.split("\n"))[:limit]
    return sanitize(value, limit)


def guard_input(value: Any) -> Any:
    """Validate every string value in a nested prompt payload."""
    if isinstance(value, str):
        return guard_text(value, limit=4000, preserve_lines=True)
    if isinstance(value, list):
        return [guard_input(item) for item in value]
    if isinstance(value, dict):
        return {key: guard_input(item) for key, item in value.items()}
    return value


def validate_output(schema: type[BaseModel], text: str) -> BaseModel:
    """Screen generated text and validate against a strict application schema."""
    flags = inspect_text(text, output=True)
    if flags:
        from safety.observability import record_guardrail
        record_guardrail(flags)
        raise BlockedText(flags)
    result = schema.model_validate_json(text)
    _inspect_fields(result.model_dump())
    return result


def _inspect_fields(value: Any) -> None:
    """Check decoded strings so JSON escaping cannot hide a blocked pattern."""
    if isinstance(value, str):
        guard_text(value, output=True, limit=len(value))
    elif isinstance(value, dict):
        for item in value.values():
            _inspect_fields(item)
    elif isinstance(value, list):
        for item in value:
            _inspect_fields(item)


def output_flags(value: Any) -> list[str]:
    """Find output policy matches in decoded provider data without logging twice."""
    if isinstance(value, str):
        return inspect_text(value, output=True)
    if isinstance(value, dict):
        items = value.values()
    elif isinstance(value, list):
        items = value
    else:
        return []
    return sorted({flag for item in items for flag in output_flags(item)})
