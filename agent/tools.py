"""Validated monitoring tools with local-only, locked side effects."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal

import pandas as pd
from filelock import FileLock
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field, StrictBool

import config
from safety.guardrails import BlockedText, guard_text, mask_pii
from safety.observability import record_guardrail

Severity = Literal["low", "medium", "high", "critical"]
Identifier = Annotated[str, Field(min_length=1, max_length=160)]
Message = Annotated[str, Field(min_length=1, max_length=1500)]


class Arguments(BaseModel):
    """Forbid unknown arguments and trim free-text fields."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class MetricsArgs(Arguments):
    """Read a bounded window of five-minute samples for one server."""

    server_id: Identifier
    window: Annotated[int, Field(strict=True, ge=1, le=288)]
    as_of: datetime | None = None


class SearchArgs(Arguments):
    """Search the local runbooks using a natural-language question."""

    query: Message


class AlertArgs(Arguments):
    """Append an alert to the local incident channel."""

    channel: Identifier
    severity: Severity
    message: Message


class ScaleArgs(Arguments):
    """Change the simulated customer fleet by a small approved increment."""

    customer_id: Identifier
    delta: Annotated[int, Field(strict=True, ge=1, le=config.MAX_SCALE_DELTA)]
    reason: Message
    approved: StrictBool = False


class TicketArgs(Arguments):
    """Open a local ticket for an operator to review."""

    title: Identifier
    description: Message
    priority: Severity


def _utc_now() -> str:
    """Return a UTC audit timestamp."""
    return datetime.now(timezone.utc).isoformat()


def _output(name: str) -> Path:
    """Create the parent for an action log in the configured demo directory."""
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return config.OUTPUT_DIR / name


def _read_json(path: Path, default: Any) -> Any:
    """Read state under the caller's lock, preserving errors in existing files."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _replace_json(path: Path, value: Any) -> None:
    """Publish one complete state revision on the same filesystem."""
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8",
                                     delete=False) as target:
        temporary = Path(target.name)
        try:
            json.dump(value, target, indent=2)
            target.write("\n")
            target.flush()
            os.fsync(target.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def get_server_metrics(server_id: str, window: int, as_of: datetime | str | None = None
                       ) -> list[dict[str, Any]]:
    """Read the last window samples at or before as_of for one server, oldest first."""
    args = MetricsArgs(server_id=server_id, window=window, as_of=as_of)
    filters = [("server_id", "=", args.server_id)]
    if args.as_of is not None:
        # Simulator parquet uses UTC wall time without a timezone annotation.
        cutoff = pd.to_datetime(args.as_of, utc=True).tz_localize(None)
        filters.append(("timestamp", "<=", cutoff))
    frame = pd.read_parquet(config.DATA_PATH, columns=["timestamp", "server_id", "customer_id", *config.METRICS],
                            filters=filters)
    if frame.empty:
        raise ValueError("No recorded samples match this server and time window")
    rows = frame.sort_values("timestamp").tail(args.window).copy()
    rows["timestamp"] = pd.to_datetime(rows["timestamp"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return rows.to_dict(orient="records")


def search_runbook(query: str) -> list[dict[str, Any]]:
    """Retrieve three locally indexed runbook passages with source filenames."""
    from rag.retriever import retrieve

    args = SearchArgs(query=query)
    return retrieve(guard_text(args.query), k=3)


def send_alert(channel: str, severity: Severity, message: str, *,
               request_id: str | None = None) -> dict[str, Any]:
    """Append a severity-labelled alert to the local JSON-lines alert log."""
    args = AlertArgs(channel=guard_text(channel), severity=severity,
                     message=mask_pii(guard_text(message, output=True)))
    path = _output("alerts.log")
    record = {"timestamp": _utc_now(), **args.model_dump()}
    with FileLock(str(path) + ".lock"):
        if request_id:
            record["request_id"] = request_id
            if path.exists():
                with path.open(encoding="utf-8") as existing:
                    for line in existing:
                        previous = json.loads(line)
                        if previous.get("request_id") == request_id:
                            return previous
        if path.exists():
            now = datetime.now(timezone.utc)
            with path.open(encoding="utf-8") as existing:
                rows = [json.loads(line) for line in existing]
            if sum(row["channel"] == args.channel and
                   (now - datetime.fromisoformat(row["timestamp"])).total_seconds() < 60
                   for row in rows) >= 5:
                record_guardrail(["alert_rate_limit"])
                raise BlockedText(["alert_rate_limit"])
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
    return record


def scale_servers(customer_id: str, delta: int, reason: str, approved: bool = False, *,
                  request_id: str | None = None) -> dict[str, Any]:
    """Apply a human-approved simulated scale-up and return the previous and new sizes."""
    args = ScaleArgs(customer_id=guard_text(customer_id), delta=delta,
                     reason=mask_pii(guard_text(reason, output=True)), approved=approved)
    if not args.approved:
        record_guardrail(["approval_required"])
        raise PermissionError("Human approval is required for simulated scaling")
    path = _output("fleet_state.json")
    with FileLock(str(path) + ".lock"):
        if path.exists():
            state = _read_json(path, {})
        else:
            data = pd.read_parquet(config.DATA_PATH, columns=["customer_id", "server_id"])
            state = {"customers": data.groupby("customer_id").server_id.nunique().to_dict(),
                     "requests": {}}
        previous_result = state["requests"].get(request_id)
        if previous_result:
            if (previous_result["customer_id"], previous_result["delta"]) != (args.customer_id, args.delta):
                raise ValueError("Request identifier was already used for a different scale action")
            return previous_result
        fleet = state["customers"]
        if args.customer_id not in fleet:
            raise ValueError("Unknown simulated customer")
        previous = int(fleet[args.customer_id])
        fleet[args.customer_id] = previous + args.delta
        result = {"simulated": True, "customer_id": args.customer_id, "previous": previous,
                  "new_size": fleet[args.customer_id], "delta": args.delta, "reason": args.reason}
        if request_id:
            state["requests"][request_id] = result
        _replace_json(path, state)
    return result


def create_ticket(title: str, description: str, priority: Severity, *,
                  request_id: str | None = None) -> dict[str, Any]:
    """Create a local incident ticket and return its assigned ticket identifier."""
    args = TicketArgs(title=mask_pii(guard_text(title, output=True)),
                      description=mask_pii(guard_text(description, output=True)), priority=priority)
    path = _output("tickets.json")
    with FileLock(str(path) + ".lock"):
        tickets = _read_json(path, [])
        if request_id:
            for ticket in tickets:
                if ticket.get("request_id") == request_id:
                    return ticket
        record = {"ticket_id": f"CW-{len(tickets) + 1:05d}", "timestamp": _utc_now(),
                  **args.model_dump()}
        if request_id:
            record["request_id"] = request_id
        tickets.append(record)
        _replace_json(path, tickets)
    return record


TOOLS = {
    func.__name__: StructuredTool.from_function(func=func, args_schema=schema)
    for func, schema in [(get_server_metrics, MetricsArgs), (search_runbook, SearchArgs),
                         (send_alert, AlertArgs), (scale_servers, ScaleArgs),
                         (create_ticket, TicketArgs)]
}

_EXAMPLES = {
    "get_server_metrics": [
        ("Show the last hour on srv-001.", {"server_id": "srv-001", "window": 12}),
        ("Show the latest reading on srv-008.", {"server_id": "srv-008", "window": 1}),
        ("Show the last three samples on srv-015 up to noon UTC on January 8, 2025.",
         {"server_id": "srv-015", "window": 3, "as_of": "2025-01-08T12:00:00Z"}),
    ],
    "search_runbook": [
        ("Find the runbook for rising JVM heap after garbage collection.",
         {"query": "JVM heap rising after garbage collection"}),
        ("Look up recovery for a disk filled by logs.", {"query": "disk filling from application logs"}),
        ("Check how to diagnose a failed health probe.", {"query": "load balancer health probe diagnosis"}),
    ],
    "send_alert": [
        ("Tell compute-oncall about a high CPU alert.",
         {"channel": "compute-oncall", "severity": "high", "message": "CPU utilisation is elevated."}),
        ("Notify storage-oncall about medium disk pressure.",
         {"channel": "storage-oncall", "severity": "medium", "message": "Free disk space is falling."}),
        ("Page the network channel about critical ingress saturation.",
         {"channel": "network-oncall", "severity": "critical", "message": "Ingress is saturated."}),
    ],
    "scale_servers": [
        ("Human approval recorded. Add one simulated server for cust-001 to serve the growing queue.",
         {"customer_id": "cust-001", "delta": 1, "reason": "Growing request queue", "approved": True}),
        ("Human approval recorded. Add two simulated servers for cust-003 for sustained compute pressure.",
         {"customer_id": "cust-003", "delta": 2, "reason": "Sustained compute pressure", "approved": True}),
        ("Human approval recorded. Add three simulated servers for cust-002 during its demand surge.",
         {"customer_id": "cust-002", "delta": 3, "reason": "Confirmed demand surge", "approved": True}),
    ],
    "create_ticket": [
        ("Open a high-priority investigation for a JVM leak.",
         {"title": "JVM leak", "description": "Heap remains elevated after collection.", "priority": "high"}),
        ("Create a medium-priority ticket for a delayed backup.",
         {"title": "Delayed backup", "description": "Scheduled backup exceeded its window.", "priority": "medium"}),
        ("Create a critical ticket for a listener outage.",
         {"title": "Listener outage", "description": "Repeated TLS handshakes failed.", "priority": "critical"}),
    ],
}


def export_schemas(path: Path = config.ROOT / "docs" / "tool_schemas.json") -> None:
    """Export exactly the argument schemas used by LangChain plus validated sample calls."""
    entries = []
    for name, tool in TOOLS.items():
        examples = []
        for prompt, args in _EXAMPLES[name]:
            tool.args_schema.model_validate(args)
            examples.append({"prompt": prompt, "expected_tool_call": {"name": name, "args": args}})
        entries.append({"name": name, "description": tool.description,
                        "parameters": tool.args_schema.model_json_schema(), "examples": examples})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"tools": entries}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-schemas", action="store_true", required=True)
    parser.parse_args()
    export_schemas()
