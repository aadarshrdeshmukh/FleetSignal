"""LangGraph incident triage, bounded server memory and human-approved simulated actions."""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from typing import Any, Literal, TypedDict

import httpx
from groq import APIError
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from agent import tools
from config import MAX_SCALE_DELTA, MEMORY_SIZE, OUTPUT_DIR
from detection.events import AnomalyEvent
from llm.client import GroqClient
from llm.prompts import DECIDE_SYSTEM
from llm.summarizer import mock_summary, summarize
from safety.guardrails import guard_input, validate_output
from safety.observability import record_guardrail

LOGGER = logging.getLogger(__name__)
TOPICS = {"cpu_util": "high CPU runaway batch worker", "memory_util": "JVM memory leak",
          "storage_util": "disk filling log rotation", "network_mbps": "network traffic surge saturation",
          "response_time_ms": "slow application response time database query",
          "disk_io_mbps": "disk I/O contention backup"}


class Decision(BaseModel):
    """A proposed action. Human approval is external to the model response."""

    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    action: Literal["ignore", "alert", "ticket", "scale"]
    reason: str = Field(min_length=1, max_length=500)
    delta: int = Field(ge=0, le=MAX_SCALE_DELTA)

    @model_validator(mode="after")
    def consistent_delta(self) -> Decision:
        if (self.action == "scale") != (self.delta > 0):
            raise ValueError("Only scaling proposals can specify a positive delta")
        return self


class IncidentState(TypedDict, total=False):
    """Data passed between graph nodes for one incident."""

    event: dict
    approved: bool
    recent_incidents: list[dict]
    proposal: dict
    summary: dict
    primary_metric: str
    metrics_window: list[dict]
    passages: list[dict]
    decision: dict
    status: str
    result: dict
    trace: list[str]
    report: dict


def _triage(state: IncidentState) -> dict:
    """Classify severity from the canonical event."""
    event = state["event"]
    try:
        summary = summarize(event).model_dump()
    except (APIError, httpx.TransportError):
        LOGGER.warning("Using the local triage rule after a Groq transport failure")
        summary = mock_summary(event, 0.0, 0.95)
    primary = max(event["deviations"], key=lambda key: abs(event["deviations"][key]))
    return {"summary": summary, "primary_metric": primary,
            "trace": [f"Triage • {summary['severity']} severity; {primary} "
                      f"{event['deviations'][primary]:+.1f} standard deviations."]}


def _gather_context(state: IncidentState) -> dict:
    """Get telemetry and runbook passages for the affected server at incident time."""
    event = state["event"]
    rows = tools.get_server_metrics(event["server_id"], 12, as_of=event["timestamp"])
    if not rows or any(row["customer_id"] != event["customer_id"] for row in rows):
        raise ValueError("The incident must match a known customer and server at its timestamp")
    passages = tools.search_runbook(TOPICS[state["primary_metric"]])
    sources = ", ".join(dict.fromkeys(item["source"] for item in passages)) or "no sources"
    return {"metrics_window": rows, "passages": passages, "trace": state["trace"] + [
        f"get_server_metrics • {len(rows)} readings through {event['timestamp']}.",
        f"search_runbook • {sources}.",
    ]}


def _rule_decision(state: IncidentState) -> Decision:
    """Choose a conservative action using deviations and prior episodes of this fault."""
    primary = state["primary_metric"]
    z = state["event"]["deviations"][primary]
    repeats = sum(item["primary_metric"] == primary and item["action"] != "ignore"
                  for item in state["recent_incidents"])
    if state["summary"]["severity"] == "low":
        return Decision(action="ignore", reason="The current deviations are within normal variation.", delta=0)
    if primary == "cpu_util" and z >= 3.5:
        return Decision(action="scale", reason="High positive CPU deviation warrants a reviewed capacity increase.", delta=1)
    if primary in {"memory_util", "storage_util", "response_time_ms", "disk_io_mbps"}:
        return Decision(action="ticket", reason=f"The {primary} deviation needs owner diagnosis.", delta=0)
    if repeats:
        return Decision(action="ticket", reason=f"This server has {repeats} prior {primary} incident(s) in memory.", delta=0)
    return Decision(action="alert", reason=f"The {primary} deviation warrants on-call review.", delta=0)


def _decide(state: IncidentState) -> dict:
    """Use the saved proposal for approval, otherwise use Groq or the local policy."""
    if state.get("proposal"):
        decision = Decision.model_validate(state["proposal"])
        strategy = "saved proposal"
    else:
        decision = _rule_decision(state)
        client = GroqClient(component="agent_decide")
        strategy = "local policy"
        if client.mode == "groq":
            payload = {key: state[key] for key in ("event", "summary", "metrics_window",
                                                    "passages", "recent_incidents")}
            try:
                output = client.generate(DECIDE_SYSTEM, json.dumps(payload), max_output_tokens=768,
                                         json_mode=True)
                decision = validate_output(Decision, output)
                strategy = "Groq decision"
            except (APIError, httpx.TransportError, ValidationError):
                LOGGER.warning("Using the local decision policy after a failed Groq decision")
    return {"decision": decision.model_dump(), "trace": state["trace"] + [
        f"Decide ({strategy}) • {decision.action}. {decision.reason}"]}


def _approval(state: IncidentState) -> dict:
    """Route unapproved scaling directly to the report."""
    scaling = state["decision"]["action"] == "scale"
    status = "pending_approval" if scaling and not state["approved"] else "permitted"
    if status == "pending_approval":
        record_guardrail(["approval_required"])
    note = {"pending_approval": "Awaiting human approval for simulated scaling.",
            "permitted": "Human approved simulated scaling." if scaling else "Action permitted."}
    return {"status": status, "trace": state["trace"] + ["Approval • " + note[status]]}


def _act(state: IncidentState) -> dict:
    """Execute only the typed tool associated with the validated decision."""
    event, decision = state["event"], state["decision"]
    action, severity = decision["action"], state["summary"]["severity"]
    message = f"{event['server_id']} • {state['summary']['summary']} {decision['reason']}"
    request_id = hashlib.sha256(json.dumps(
        [event["customer_id"], event["server_id"], event["event_id"]]).encode()).hexdigest()
    status, result = "executed", {}
    if action == "scale":
        label = "scale_servers"
        result = tools.scale_servers(event["customer_id"], decision["delta"], decision["reason"],
                                     approved=state["approved"], request_id=request_id)
    elif action == "ticket":
        label = "create_ticket"
        result = tools.create_ticket(f"{severity.title()} incident on {event['server_id']}",
                                     message, severity, request_id=request_id)
    elif action == "alert":
        label = "send_alert"
        result = tools.send_alert("on-call", severity, message, request_id=request_id)
    else:
        label, status = "No external action", "ignored"
    return {"result": result, "status": status, "trace": state["trace"] + [f"Act • {label}."]}


def _report(state: IncidentState) -> dict:
    """Expose operational evidence, tool calls and the final action."""
    event = state["event"]
    result = {**state["decision"], "status": state["status"], "event_id": event["event_id"],
              "server_id": event["server_id"], "customer_id": event["customer_id"],
              "timestamp": event["timestamp"], "primary_metric": state["primary_metric"],
              "summary": state["summary"], "recent_incidents": state["recent_incidents"],
              "result": state.get("result", {}), "citations": list(dict.fromkeys(
                  item["source"] for item in state["passages"])),
              "trace": state["trace"] + [f"Report • {state['status']}."]}
    return {"report": result}


def _workflow():
    """Compile the graph once for the synchronous API and dashboard."""
    builder = StateGraph(IncidentState)
    for name, node in (("triage", _triage), ("gather_context", _gather_context), ("decide", _decide),
                       ("approval", _approval), ("act", _act), ("report_incident", _report)):
        builder.add_node(name, node)
    builder.add_edge(START, "triage")
    builder.add_edge("triage", "gather_context")
    builder.add_edge("gather_context", "decide")
    builder.add_edge("decide", "approval")
    builder.add_conditional_edges("approval", lambda s: (
        "report_incident" if s["status"] == "pending_approval" else "act"),
        ["report_incident", "act"])
    builder.add_edge("act", "report_incident")
    builder.add_edge("report_incident", END)
    return builder.compile()


GRAPH = _workflow()


def run_agent(event: dict[str, Any], approved: bool = False) -> dict[str, Any]:
    """Run an incident and persist its report. Replays use its prior result or proposal."""
    payload = guard_input(AnomalyEvent.model_validate(event).model_dump(mode="json"))
    if type(approved) is not bool:
        raise ValueError("Approval must be a boolean")
    identity = (payload["customer_id"], payload["server_id"], payload["event_id"])
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(OUTPUT_DIR / "incidents.sqlite3", timeout=120)
    try:
        with db:
            db.execute("""CREATE TABLE IF NOT EXISTS episodes
                (id INTEGER PRIMARY KEY, customer TEXT, server TEXT, event TEXT,
                 observed TEXT, digest TEXT, report TEXT)""")
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("""SELECT digest, report FROM episodes WHERE
                customer=? AND server=? AND event=? ORDER BY id DESC LIMIT 1""", identity).fetchone()
            proposal = {}
            if prior:
                if prior[0] != digest:
                    raise ValueError("This event ID already identifies different telemetry")
                saved = json.loads(prior[1])
                if saved["status"] != "pending_approval" or not approved:
                    return saved
                proposal = {key: saved[key] for key in ("action", "delta", "reason")}
            history = db.execute("""SELECT report FROM episodes WHERE id IN (
                SELECT MAX(id) FROM episodes WHERE customer=? AND server=? AND event<>?
                AND observed<=? GROUP BY event) ORDER BY observed DESC, id DESC LIMIT ?""",
                (*identity, payload["timestamp"], MEMORY_SIZE))
            recent = [{key: report[key] for key in ("event_id", "timestamp", "primary_metric", "action")}
                      for report in (json.loads(row[0]) for row in history)]
            result = GRAPH.invoke({"event": payload, "approved": approved, "proposal": proposal,
                                   "recent_incidents": recent})["report"]
            db.execute("""INSERT INTO episodes(customer,server,event,observed,digest,report)
                VALUES(?,?,?,?,?,?)""", (*identity, payload["timestamp"], digest, json.dumps(result)))
            return result
    finally:
        db.close()
