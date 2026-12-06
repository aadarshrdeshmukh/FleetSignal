"""HTTP entry points for the local monitoring demo."""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Literal

import httpx
import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from groq import APIError
from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

import config
from agent.graph import run_agent
from agent.scenarios import scenario_event
from agent.tools import MetricsArgs, get_server_metrics
from detection.evaluate import score_window
from detection.events import AnomalyEvent
from llm.client import GroqClient
from llm.summarizer import IncidentReport, summarize
from rag.assistant import ask
from safety.guardrails import BlockedText, guard_input
from safety.observability import metrics_summary

app = FastAPI(title=config.PROJECT_NAME, version="1.0")
LOGGER = logging.getLogger(__name__)


class DetectRequest(BaseModel):
    """Provide canonical telemetry or request a recorded server window."""
    model_config = ConfigDict(extra="forbid")
    event: AnomalyEvent | None = None
    server_id: str | None = Field(default=None, min_length=1, max_length=160)
    window: int = Field(default=12, strict=True, ge=1, le=288)

    @model_validator(mode="after")
    def check_source(self) -> DetectRequest:
        if (self.event is None) == (self.server_id is None):
            raise ValueError("Provide exactly one event or server_id")
        return self


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=1500)
    k: int = Field(default=3, strict=True, ge=1, le=10)
    mmr: StrictBool = False


class AgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenario: Literal["cpu_spike", "memory_leak", "disk_filling", "network_surge", "false_positive"] | None = None
    event: AnomalyEvent | None = None
    approved: StrictBool = False

    @model_validator(mode="after")
    def check_source(self) -> AgentRequest:
        if (self.event is None) == (self.scenario is None):
            raise ValueError("Provide exactly one scenario or event")
        return self


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, error: RequestValidationError) -> JSONResponse:
    details = [{"location": issue["loc"], "message": issue["msg"]} for issue in error.errors()]
    return JSONResponse(status_code=422, content={"detail": details})


@app.exception_handler(BlockedText)
async def blocked(_request: Request, exc: BlockedText) -> JSONResponse:
    status = 429 if "alert_rate_limit" in exc.flags else 400
    return JSONResponse(status_code=status, content={"detail": str(exc), "flags": exc.flags})


@app.exception_handler(ValueError)
async def bad_value(_request: Request, _exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": "Invalid event, server, or input value."})


@app.exception_handler(FileNotFoundError)
async def not_ready(_request: Request, _exc: FileNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": "Prepare demo artifacts with make data and make train."})


@app.exception_handler(APIError)
@app.exception_handler(httpx.TransportError)
async def provider_error(_request: Request, _exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=502, content={"detail": "Groq request failed."})


@app.exception_handler(Exception)
async def unexpected(_request: Request, exc: Exception) -> JSONResponse:
    LOGGER.error("API failed with %s", type(exc).__name__)
    return JSONResponse(status_code=500, content={"detail": "Internal processing error."})


@lru_cache(maxsize=2)
def load_bundle(path: str, modified: int) -> dict:
    """Load local trusted artifacts and refresh the cache after retraining."""
    return joblib.load(path)


@app.get("/health")
def health() -> dict:
    client = GroqClient(component="health")
    paths = (config.DATA_PATH, config.OUTPUT_DIR / "detectors.joblib",
             config.OUTPUT_DIR / "chroma" / "active.json")
    return {"status": "ok", "artifacts_ready": all(path.is_file() for path in paths),
            "mode": client.mode, "model": client.model}


@app.get("/metrics-summary")
def usage() -> dict:
    return metrics_summary()


@app.post("/detect")
def detect(request: DetectRequest) -> dict:
    if request.event:
        event = guard_input(request.event.model_dump(mode="json"))
        rows = [{**r, "server_id": event["server_id"], "customer_id": event["customer_id"]}
                for r in event["recent_window"]]
        if not rows:
            rows = [{"server_id": event["server_id"], "customer_id": event["customer_id"],
                     "timestamp": event["timestamp"], **event["metrics"]}]
    else:
        args = MetricsArgs(server_id=guard_input(request.server_id), window=request.window)
        rows = get_server_metrics(args.server_id, args.window)
    path = config.OUTPUT_DIR / "detectors.joblib"
    return score_window(load_bundle(str(path), path.stat().st_mtime_ns), pd.DataFrame(rows))


@app.post("/summarize", response_model=IncidentReport)
def incident_report(event: AnomalyEvent) -> IncidentReport:
    return summarize(event)


@app.post("/ask")
def runbook(request: AskRequest) -> dict:
    return ask(request.question, k=request.k, mmr=request.mmr)


@app.post("/agent/run")
def agent_run(request: AgentRequest) -> dict:
    event = request.event.model_dump(mode="json") if request.event else scenario_event(request.scenario)
    return run_agent(event, approved=request.approved)
