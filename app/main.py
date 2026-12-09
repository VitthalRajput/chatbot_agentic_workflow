from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agent.agent_runner import AgentRunnerError, ask_agent

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"


def _load_project_env() -> None:
    load_dotenv(dotenv_path=ENV_FILE, override=True)


_load_project_env()

logger = logging.getLogger("pg_mcp_agent.api")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)
logger.propagate = False

HF_TOKEN_PATTERN = re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")
BEARER_PATTERN = re.compile(r"Bearer\s+\S+", re.IGNORECASE)
URI_SECRET_PATTERN = re.compile(r"postgres(?:ql)?://\S+", re.IGNORECASE)


class HealthResponse(BaseModel):
    status: str
    service: str
    timestamp: str


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Natural language query for the read-only PostgreSQL MCP agent.",
    )

    @field_validator("message")
    @classmethod
    def validate_non_empty_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("message must not be empty or whitespace only.")
        return cleaned


class ChatResponse(BaseModel):
    question: str
    answer: str
    trace: list[dict[str, Any]]


def _collect_sensitive_values() -> list[str]:
    secrets: list[str] = []
    for key in ("HUGGINGFACEHUB_API_TOKEN", "DATABASE_URL", "PG_ADMIN_URL"):
        raw = os.getenv(key, "").strip()
        if not raw:
            continue
        secrets.append(raw)
        if key in {"DATABASE_URL", "PG_ADMIN_URL"}:
            parsed = urlparse(raw)
            if parsed.password:
                secrets.append(parsed.password)
            if parsed.username:
                secrets.append(parsed.username)
    return secrets


def _scrub_secrets(text: str) -> str:
    scrubbed = HF_TOKEN_PATTERN.sub("[REDACTED_HF_TOKEN]", text)
    scrubbed = BEARER_PATTERN.sub("Bearer [REDACTED]", scrubbed)
    scrubbed = URI_SECRET_PATTERN.sub("[REDACTED_URI]", scrubbed)
    for secret in _collect_sensitive_values():
        if secret:
            scrubbed = scrubbed.replace(secret, "[REDACTED]")
    return scrubbed


def _classify_error_category(raw_message: str) -> str:
    lowered = raw_message.lower()
    if "is not configured" in lowered:
        return "configuration_missing"
    if "timed out" in lowered or "timeout" in lowered:
        return "timeout"
    if "403" in lowered or "401" in lowered or "insufficient permissions" in lowered:
        return "hf_auth_or_permission"
    if "402" in lowered or "credit" in lowered or "rate limit" in lowered or "429" in lowered:
        return "hf_quota_or_rate_limit"
    if "mcp" in lowered:
        return "mcp_server_error"
    return "agent_execution_error"


def _log_chat_event(
    request_id: str,
    outcome: str,
    duration_ms: float,
    message_length: int,
    trace_steps: int | None = None,
    error_type: str | None = None,
    error_category: str | None = None,
) -> None:
    payload: dict[str, Any] = {
        "event": "chat_request",
        "request_id": request_id,
        "status": outcome,
        "duration_ms": round(duration_ms, 2),
        "message_length": message_length,
    }
    if trace_steps is not None:
        payload["trace_steps"] = trace_steps
    if error_type is not None:
        payload["error_type"] = error_type
    if error_category is not None:
        payload["error_category"] = error_category
    logger.info(json.dumps(payload))


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    _load_project_env()
    application.state.started_at = datetime.now(timezone.utc).isoformat()
    logger.info(json.dumps({"event": "service_startup", "service": "pg-mcp-agent"}))
    try:
        yield
    finally:
        logger.info(json.dumps({"event": "service_shutdown", "service": "pg-mcp-agent"}))


app = FastAPI(
    title="PostgreSQL MCP Agent API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, status_code=status.HTTP_200_OK)
async def health_check() -> HealthResponse:
    """Return service health status."""
    return HealthResponse(
        status="ok",
        service="pg-mcp-agent",
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.post("/chat", response_model=ChatResponse, status_code=status.HTTP_200_OK)
async def chat(payload: ChatRequest) -> ChatResponse:
    """Execute a natural-language read-only database query through the MCP agent."""
    request_id = str(uuid.uuid4())
    start_time = time.perf_counter()
    message_length = len(payload.message)
    _load_project_env()

    try:
        result = await ask_agent(payload.message)
        duration_ms = (time.perf_counter() - start_time) * 1000
        trace = result.get("trace", [])
        if not isinstance(trace, list):
            trace = []

        _log_chat_event(
            request_id=request_id,
            outcome="success",
            duration_ms=duration_ms,
            message_length=message_length,
            trace_steps=len(trace),
        )
        return ChatResponse(
            question=str(result["question"]),
            answer=str(result["answer"]),
            trace=trace,
        )
    except ValueError as exc:
        duration_ms = (time.perf_counter() - start_time) * 1000
        _log_chat_event(
            request_id=request_id,
            outcome="validation_error",
            duration_ms=duration_ms,
            message_length=message_length,
            error_type=type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_scrub_secrets(str(exc)) or "Invalid request payload.",
        ) from None
    except AgentRunnerError as exc:
        duration_ms = (time.perf_counter() - start_time) * 1000
        raw_message = _scrub_secrets(str(exc))
        error_category = _classify_error_category(raw_message)
        _log_chat_event(
            request_id=request_id,
            outcome="agent_error",
            duration_ms=duration_ms,
            message_length=message_length,
            error_type=type(exc).__name__,
            error_category=error_category,
        )
        if error_category == "configuration_missing":
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Service configuration is incomplete.",
            ) from None
        if error_category == "timeout":
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Agent timed out while completing the database query.",
            ) from None
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Agent failed to complete the database query safely.",
        ) from None
    except Exception as exc:
        duration_ms = (time.perf_counter() - start_time) * 1000
        _log_chat_event(
            request_id=request_id,
            outcome="internal_error",
            duration_ms=duration_ms,
            message_length=message_length,
            error_type=type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while processing the request.",
        ) from None
