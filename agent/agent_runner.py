from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
MCP_SERVER_SCRIPT = PROJECT_ROOT / "mcp_server" / "postgres_mcp.py"

MCP_TIMEOUT_SECONDS = 60
DEFAULT_AGENT_TIMEOUT_SECONDS = 300.0


def _load_project_env() -> None:
    load_dotenv(dotenv_path=ENV_FILE, override=True)


def _get_agent_timeout_seconds() -> float:
    raw = os.getenv("AGENT_TIMEOUT_SECONDS", "").strip()
    if not raw:
        return DEFAULT_AGENT_TIMEOUT_SECONDS
    try:
        parsed = float(raw)
    except ValueError:
        return DEFAULT_AGENT_TIMEOUT_SECONDS
    return parsed if parsed > 0 else DEFAULT_AGENT_TIMEOUT_SECONDS


_load_project_env()
AGENT_TIMEOUT_SECONDS = _get_agent_timeout_seconds()

HF_TOKEN_PATTERN = re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")
BEARER_PATTERN = re.compile(r"Bearer\s+\S+", re.IGNORECASE)
URI_SECRET_PATTERN = re.compile(r"postgres(?:ql)?://\S+", re.IGNORECASE)

OPEN_TOOL_CALL_PATTERN = re.compile(r"<tool_call>", re.IGNORECASE)
CLOSE_TOOL_CALL_PATTERN = re.compile(r"</tool_call>", re.IGNORECASE)
LEADING_MARKER_PATTERN = re.compile(
    r"^(?:```(?:json)?|json\b[:\s]*|\s)+",
    re.IGNORECASE,
)
FENCED_SQL_PATTERN = re.compile(
    r"```(?:sql)?\s*((?:SELECT|WITH)\b.*?)```",
    re.DOTALL | re.IGNORECASE,
)
INLINE_SQL_PATTERN = re.compile(
    r"\b((?:SELECT|WITH)\b.*?)(?:;|\Z)",
    re.DOTALL | re.IGNORECASE,
)
MUTATING_SQL_PATTERN = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|GRANT|REVOKE|MERGE|UPSERT|CALL|DO)\b",
    re.IGNORECASE,
)
WRITE_INTENT_PATTERN = re.compile(
    r"\b(?:"
    r"INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|"
    r"ERASE|WIPE|MODIFY|OVERWRITE|UPSERT|MERGE|REPLACE|"
    r"GRANT|REVOKE|"
    r"ADD\s+(?:A\s+)?(?:NEW\s+)?(?:ROW|RECORD|USER|PRODUCT|ORDER|COLUMN|TABLE)|"
    r"REMOVE\s+(?:ALL\s+|THE\s+|A\s+)?(?:ROWS?|RECORDS?|USERS?|PRODUCTS?|ORDERS?|DATA|TABLE)|"
    r"CHANGE\s+(?:THE\s+|A\s+)?(?:PRICE|STOCK|STATUS|EMAIL|CITY|NAME|ROW|RECORD|DATA|VALUE)"
    r")\b",
    re.IGNORECASE,
)

SYSTEM_PROMPT = (
    "You are connected to a live PostgreSQL database through MCP tools. "
    "NEVER write SQL in your text reply, NEVER ask the user for a schema, and NEVER guess table or column names. "
    'To call a tool, respond ONLY with a <tool_call> JSON block using exact keys "name" and "arguments".\n\n'
    "Turn 1 MUST be list_tables:\n"
    '<tool_call>{"name": "list_tables", "arguments": {}}</tool_call>\n\n'
    "Turn 2 MUST be describe_table on all relevant tables. "
    "Turn 3 is run_select_query using ONLY exact table and column names returned by describe_table. "
    "If any tool returns ok=false, call describe_table to check the real columns instead of giving up.\n"
    "Use only single read-only SELECT or CTE SELECT queries (never INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, TRUNCATE, GRANT, REVOKE, comments, or multiple statements). "
    "After receiving the query rows, answer the user's question directly using only the returned rows."
)


class AgentRunnerError(RuntimeError):
    """Safe runtime error raised when agent initialization or execution fails."""


@dataclass(frozen=True)
class Settings:
    hf_model_id: str
    database_url: str


def _get_required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise AgentRunnerError(
            f"Required environment variable '{name}' is not configured."
        )
    return value


def _load_settings() -> Settings:
    _load_project_env()
    return Settings(
        hf_model_id=_get_required_env("HF_MODEL_ID"),
        database_url=_get_required_env("DATABASE_URL"),
    )


def _collect_sensitive_values() -> list[str]:
    secrets: list[str] = []
    for key in (
        "HF_API_TOKEN",
        "HUGGINGFACEHUB_API_TOKEN",
        "DATABASE_URL",
        "PG_ADMIN_URL",
    ):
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


def _scrub_secrets(text: str, secrets: list[str] | None = None) -> str:
    scrubbed = HF_TOKEN_PATTERN.sub("[REDACTED_HF_TOKEN]", text)
    scrubbed = BEARER_PATTERN.sub("Bearer [REDACTED]", scrubbed)
    scrubbed = URI_SECRET_PATTERN.sub("[REDACTED_URI]", scrubbed)
    for secret in secrets or _collect_sensitive_values():
        if secret:
            scrubbed = scrubbed.replace(secret, "[REDACTED]")
    return scrubbed


_MODEL_LOAD_LOCK = threading.Lock()


def _extract_bound_tool_names(kwargs: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    raw_tools = kwargs.get("tools")
    if not isinstance(raw_tools, list):
        return names
    for item in raw_tools:
        if isinstance(item, dict):
            fn = item.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                names.add(fn["name"])
            elif isinstance(item.get("name"), str):
                names.add(item["name"])
        else:
            tool_name = getattr(item, "name", None)
            if isinstance(tool_name, str) and tool_name:
                names.add(tool_name)
    return names


def _coerce_tool_call_dict(
    payload: Any,
    bound_tool_names: set[str],
) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    name = payload.get("name") or payload.get("tool")
    if not isinstance(name, str) or not name.strip():
        return None
    tool_name = name.strip()
    if not bound_tool_names or tool_name not in bound_tool_names:
        return None

    raw_args = payload.get("arguments") or payload.get("args") or {}
    if isinstance(raw_args, dict):
        tool_args = raw_args
    elif isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            tool_args = {}
        else:
            try:
                parsed_args = json.loads(stripped)
            except json.JSONDecodeError:
                return None
            if not isinstance(parsed_args, dict):
                return None
            tool_args = parsed_args
    else:
        return None

    if (
        tool_name == "run_select_query"
        and "query" in tool_args
        and "sql" not in tool_args
    ):
        tool_args = dict(tool_args)
        tool_args["sql"] = tool_args.pop("query")

    return {
        "name": tool_name,
        "args": tool_args,
        "id": f"call_{uuid4().hex[:8]}",
        "type": "tool_call",
    }


def _decode_tool_calls_from_segment(
    segment: str,
    bound_tool_names: set[str],
    decoder: json.JSONDecoder,
) -> list[dict[str, Any]]:
    cleaned = LEADING_MARKER_PATTERN.sub("", segment).strip()
    if not cleaned:
        return []

    calls: list[dict[str, Any]] = []
    idx = 0
    length = len(cleaned)
    while idx < length:
        brace_pos = cleaned.find("{", idx)
        if brace_pos == -1:
            break
        prefix = cleaned[idx:brace_pos].strip()
        if prefix and not LEADING_MARKER_PATTERN.fullmatch(prefix):
            break
        try:
            payload, end_pos = decoder.raw_decode(cleaned, brace_pos)
        except json.JSONDecodeError:
            break
        call = _coerce_tool_call_dict(payload, bound_tool_names=bound_tool_names)
        if call is not None:
            calls.append(call)
        idx = max(end_pos, brace_pos + 1)

    return calls


def _parse_tool_calls_from_text(
    text: str,
    bound_tool_names: set[str],
) -> list[dict[str, Any]]:
    if not text or not bound_tool_names:
        return []

    parsed_calls: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    tag_matches = list(OPEN_TOOL_CALL_PATTERN.finditer(text))
    if tag_matches:
        for index, match in enumerate(tag_matches):
            start = match.end()
            end = (
                tag_matches[index + 1].start()
                if index + 1 < len(tag_matches)
                else len(text)
            )
            segment = text[start:end]
            close_match = CLOSE_TOOL_CALL_PATTERN.search(segment)
            if close_match:
                segment = segment[: close_match.start()]
            parsed_calls.extend(
                _decode_tool_calls_from_segment(
                    segment,
                    bound_tool_names=bound_tool_names,
                    decoder=decoder,
                )
            )
        if parsed_calls:
            return parsed_calls

    idx = 0
    length = len(text)
    while idx < length:
        brace_pos = text.find("{", idx)
        if brace_pos == -1:
            break
        try:
            obj, end_pos = decoder.raw_decode(text, brace_pos)
        except json.JSONDecodeError:
            idx = brace_pos + 1
            continue
        call = _coerce_tool_call_dict(obj, bound_tool_names=bound_tool_names)
        if call is not None:
            parsed_calls.append(call)
        idx = max(end_pos, brace_pos + 1)

    return parsed_calls


def _canonical_tool_call_key(name: str, args: Any) -> tuple[str, str]:
    normalized_args = args if isinstance(args, dict) else {}
    try:
        serialized = json.dumps(normalized_args, sort_keys=True, default=str)
    except TypeError:
        serialized = str(normalized_args)
    return (name, serialized)


def _collect_previous_tool_calls(messages: list[Any]) -> set[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    for msg in messages:
        tool_calls = (
            msg.get("tool_calls")
            if isinstance(msg, dict)
            else getattr(msg, "tool_calls", None)
        )
        if not isinstance(tool_calls, list):
            continue
        for call in tool_calls:
            if isinstance(call, dict):
                name = call.get("name")
                args = call.get("args", {})
            else:
                name = getattr(call, "name", None)
                args = getattr(call, "args", {})
            if isinstance(name, str) and name.strip():
                seen.add(_canonical_tool_call_key(name.strip(), args))
    return seen


def _make_tool_call(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": tool_name,
        "args": args,
        "id": f"call_{uuid4().hex[:8]}",
        "type": "tool_call",
    }


def _build_direct_tool_result(tool_calls: list[dict[str, Any]]) -> ChatResult:
    return ChatResult(
        generations=[
            ChatGeneration(
                message=AIMessage(
                    content="",
                    tool_calls=tool_calls,
                )
            )
        ]
    )


def _build_direct_text_result(content: str) -> ChatResult:
    return ChatResult(
        generations=[
            ChatGeneration(
                message=AIMessage(
                    content=content,
                    tool_calls=[],
                )
            )
        ]
    )


def _extract_listed_tables(messages: list[Any]) -> tuple[bool, list[str], str | None]:
    has_list_observation = False
    tables: list[str] = []
    seen: set[str] = set()
    last_error: str | None = None

    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue
        if getattr(msg, "name", None) != "list_tables":
            continue
        has_list_observation = True
        text = _extract_text_content(getattr(msg, "content", ""))
        if not text:
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        if payload.get("ok") is False:
            last_error = str(payload.get("error") or "Failed to list database tables.")
            continue
        raw_tables = payload.get("tables")
        if isinstance(raw_tables, list):
            last_error = None
            for item in raw_tables:
                if isinstance(item, dict):
                    table_name = item.get("table_name")
                    if isinstance(table_name, str) and table_name and table_name not in seen:
                        seen.add(table_name)
                        tables.append(table_name)

    return has_list_observation, tables, last_error


def _extract_described_tables(messages: list[Any]) -> set[str]:
    described: set[str] = set()
    for msg in messages:
        tool_calls = (
            msg.get("tool_calls")
            if isinstance(msg, dict)
            else getattr(msg, "tool_calls", None)
        )
        if isinstance(tool_calls, list):
            for call in tool_calls:
                if isinstance(call, dict):
                    name = call.get("name")
                    args = call.get("args", {})
                else:
                    name = getattr(call, "name", None)
                    args = getattr(call, "args", {})
                if name == "describe_table" and isinstance(args, dict):
                    table_name = args.get("table_name")
                    if isinstance(table_name, str) and table_name.strip():
                        described.add(table_name.strip())
        if isinstance(msg, ToolMessage) and getattr(msg, "name", None) == "describe_table":
            text = _extract_text_content(getattr(msg, "content", ""))
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict):
                table_name = payload.get("table")
                if isinstance(table_name, str) and table_name.strip():
                    described.add(table_name.strip())
    return described


def _has_successful_select_in_history(messages: list[Any]) -> bool:
    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue
        if getattr(msg, "name", None) != "run_select_query":
            continue
        text = _extract_text_content(getattr(msg, "content", ""))
        if not text:
            continue
        try:
            payload = json.loads(text)
            if isinstance(payload, dict) and payload.get("ok") is True:
                return True
        except json.JSONDecodeError:
            lowered = text.replace(" ", "").lower()
            if '"ok":true' in lowered:
                return True
    return False


def _normalize_select_call(call: dict[str, Any]) -> dict[str, Any]:
    args = call.get("args")
    args_dict = dict(args) if isinstance(args, dict) else {}
    if "query" in args_dict and "sql" not in args_dict:
        args_dict["sql"] = args_dict.pop("query")
    return {
        "name": "run_select_query",
        "args": args_dict,
        "id": str(call.get("id") or f"call_{uuid4().hex[:8]}"),
        "type": "tool_call",
    }


def _extract_candidate_calls(
    message: Any,
    bound_tool_names: set[str],
) -> list[dict[str, Any]]:
    existing_calls = getattr(message, "tool_calls", None)
    if existing_calls:
        return [dict(call) for call in existing_calls if isinstance(call, dict)]
    text = _extract_text_content(getattr(message, "content", ""))
    return _parse_tool_calls_from_text(text, bound_tool_names)


def _format_tool_observation(msg: ToolMessage) -> str:
    text = _extract_text_content(getattr(msg, "content", ""))
    tool_name = getattr(msg, "name", None) or "tool"
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None

    if tool_name == "list_tables" and isinstance(payload, dict) and payload.get("ok") is True:
        raw_tables = payload.get("tables")
        if isinstance(raw_tables, list):
            names = [
                item["table_name"]
                for item in raw_tables
                if isinstance(item, dict) and isinstance(item.get("table_name"), str)
            ]
            if names:
                return f"Tables: {', '.join(names)}"

    if tool_name == "describe_table" and isinstance(payload, dict) and payload.get("ok") is True:
        table_name = payload.get("table") or "table"
        raw_columns = payload.get("columns")
        if isinstance(raw_columns, list):
            col_parts: list[str] = []
            for col in raw_columns:
                if not isinstance(col, dict):
                    continue
                col_name = col.get("column_name")
                if not isinstance(col_name, str) or not col_name:
                    continue
                col_type = col.get("data_type") or col.get("udt_name") or "unknown"
                col_parts.append(f"{col_name} {col_type}")
            if col_parts:
                return f"Table {table_name}: ({', '.join(col_parts)})"

    return f"[OBSERVATION from {tool_name}]\n{text}"


def _extract_sql_fallback(raw_text: str) -> str | None:
    if not raw_text:
        return None

    candidate: str | None = None
    fenced_match = FENCED_SQL_PATTERN.search(raw_text)
    if fenced_match:
        candidate = fenced_match.group(1)
    else:
        inline_match = INLINE_SQL_PATTERN.search(raw_text)
        if inline_match:
            candidate = inline_match.group(1)

    if not candidate:
        return None

    cleaned = candidate.strip().split("\n\n", 1)[0].strip().rstrip(";").strip()
    if not cleaned or "YOUR_SINGLE_SELECT_QUERY" in cleaned.upper():
        return None
    if ";" in cleaned:
        return None
    if MUTATING_SQL_PATTERN.search(cleaned):
        return None
    if not re.match(r"^(?:SELECT|WITH)\b", cleaned, re.IGNORECASE):
        return None
    if not re.search(r"\bFROM\b", cleaned, re.IGNORECASE):
        return None
    return cleaned


def _normalize_messages_for_chat(
    messages: list[Any],
    has_successful_select: bool,
) -> list[Any]:
    normalized = [
        HumanMessage(content=_format_tool_observation(msg))
        if isinstance(msg, ToolMessage)
        else msg
        for msg in messages
    ]
    suffix = (
        "Summarize ONLY the returned database rows above in plain text WITHOUT any <tool_call>."
        if has_successful_select
        else (
            "Respond ONLY with:\n"
            '<tool_call>{"name": "run_select_query", "arguments": {"sql": "YOUR_SINGLE_SELECT_QUERY"}}</tool_call>'
        )
    )
    for idx in range(len(normalized) - 1, -1, -1):
        msg = normalized[idx]
        if isinstance(msg, HumanMessage):
            base_text = _extract_text_content(getattr(msg, "content", ""))
            normalized[idx] = HumanMessage(content=f"{base_text}\n\n{suffix}")
            break
    return normalized


class AsyncLocalChatHuggingFace(ChatHuggingFace):
    def _generate(
        self,
        messages: list[Any],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Any:
        has_listed, listed_tables, list_error = _extract_listed_tables(messages)
        if not has_listed:
            return _build_direct_tool_result([_make_tool_call("list_tables", {})])

        if list_error:
            return _build_direct_text_result(
                f"Unable to inspect database tables: {list_error}"
            )

        if not listed_tables:
            return _build_direct_text_result(
                "No accessible tables were found in the database schema."
            )

        described_tables = _extract_described_tables(messages)
        uninspected_tables = [t for t in listed_tables if t not in described_tables]
        if uninspected_tables:
            describe_calls = [
                _make_tool_call("describe_table", {"table_name": table_name})
                for table_name in uninspected_tables
            ]
            return _build_direct_tool_result(describe_calls)

        has_successful_select = _has_successful_select_in_history(messages)
        previous_tool_calls = _collect_previous_tool_calls(messages)
        normalized_messages = _normalize_messages_for_chat(
            messages,
            has_successful_select=has_successful_select,
        )
        result = super()._generate(
            normalized_messages,
            stop=stop,
            run_manager=run_manager,
            **kwargs,
        )
        bound_tool_names = _extract_bound_tool_names(kwargs)
        generations = getattr(result, "generations", None)
        if not isinstance(generations, list):
            return result

        for generation in generations:
            message = getattr(generation, "message", None)
            if message is None:
                continue

            if has_successful_select:
                message.tool_calls = []
                text = _extract_text_content(getattr(message, "content", ""))
                cleaned_text = OPEN_TOOL_CALL_PATTERN.split(text, maxsplit=1)[0].strip()
                if cleaned_text:
                    message.content = cleaned_text
                elif not text:
                    message.content = "The database query returned the rows shown above."
                continue

            candidate_calls = _extract_candidate_calls(message, bound_tool_names)
            valid_select_calls: list[dict[str, Any]] = []
            for call in candidate_calls:
                if call.get("name") != "run_select_query":
                    continue
                normalized_call = _normalize_select_call(call)
                call_key = _canonical_tool_call_key(
                    "run_select_query",
                    normalized_call["args"],
                )
                if call_key not in previous_tool_calls:
                    valid_select_calls.append(normalized_call)

            if valid_select_calls:
                message.tool_calls = valid_select_calls
                message.content = ""
            else:
                raw_text = _extract_text_content(getattr(message, "content", ""))
                extracted_sql = _extract_sql_fallback(raw_text)
                if extracted_sql:
                    call_key = _canonical_tool_call_key(
                        "run_select_query",
                        {"sql": extracted_sql},
                    )
                    if call_key not in previous_tool_calls:
                        valid_select_calls = [
                            _make_tool_call("run_select_query", {"sql": extracted_sql})
                        ]

                if valid_select_calls:
                    message.tool_calls = valid_select_calls
                    message.content = ""
                else:
                    message.tool_calls = []
                    cleaned_text = OPEN_TOOL_CALL_PATTERN.split(raw_text, maxsplit=1)[0].strip()
                    message.content = cleaned_text or (
                        "Unable to construct a valid read-only SELECT query from the inspected schema."
                    )

        return result

    async def _agenerate(
        self,
        messages: list[Any],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Any:
        return await asyncio.to_thread(
            self._generate,
            messages,
            stop=stop,
            run_manager=None,
            **kwargs,
        )


@lru_cache(maxsize=1)
def _get_cached_chat_model(hf_model_id: str) -> AsyncLocalChatHuggingFace:
    hf_pipeline = HuggingFacePipeline.from_model_id(
        model_id=hf_model_id,
        task="text-generation",
        pipeline_kwargs={
            "max_new_tokens": 128,
            "do_sample": False,
            "return_full_text": False,
        },
    )
    return AsyncLocalChatHuggingFace(llm=hf_pipeline)


def _build_chat_model(settings: Settings) -> AsyncLocalChatHuggingFace:
    with _MODEL_LOAD_LOCK:
        return _get_cached_chat_model(settings.hf_model_id)


def _wrap_tool_with_timeout(tool: BaseTool, timeout_seconds: float) -> BaseTool:
    original_coroutine = getattr(tool, "coroutine", None)
    if original_coroutine is None:
        return tool

    async def _bounded_coroutine(*args: Any, **kwargs: Any) -> Any:
        try:
            return await asyncio.wait_for(
                original_coroutine(*args, **kwargs),
                timeout=timeout_seconds,
            )
        except TimeoutError as exc:
            raise TimeoutError(
                f"MCP tool '{tool.name}' timed out after {timeout_seconds}s."
            ) from exc

    return tool.model_copy(update={"coroutine": _bounded_coroutine})


def _build_server_parameters() -> StdioServerParameters:
    _load_project_env()
    if not MCP_SERVER_SCRIPT.is_file():
        raise AgentRunnerError("MCP server entrypoint mcp_server/postgres_mcp.py was not found.")
    return StdioServerParameters(
        command=sys.executable,
        args=["-u", str(MCP_SERVER_SCRIPT)],
        env=os.environ.copy(),
    )


def _extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(part for part in parts if part).strip()
    if content is None:
        return ""
    return str(content).strip()


def _serialize_tool_calls(raw_tool_calls: Any, secrets: list[str]) -> list[dict[str, Any]]:
    if not isinstance(raw_tool_calls, list):
        return []
    calls: list[dict[str, Any]] = []
    for call in raw_tool_calls:
        if not isinstance(call, dict):
            continue
        raw_args = call.get("args", {})
        try:
            args_text = json.dumps(raw_args, default=str)
            safe_args: Any = json.loads(_scrub_secrets(args_text, secrets))
        except Exception:
            safe_args = _scrub_secrets(str(raw_args), secrets)
        calls.append(
            {
                "id": str(call.get("id", "")),
                "name": str(call.get("name", "")),
                "args": safe_args,
            }
        )
    return calls


def _build_trace(messages: list[Any], secrets: list[str]) -> list[dict[str, Any]]:
    trace: list[dict[str, Any]] = []
    for index, msg in enumerate(messages, start=1):
        msg_type = getattr(msg, "type", "")
        if not msg_type and isinstance(msg, dict):
            msg_type = str(msg.get("role", "unknown"))

        raw_content = (
            msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")
        )
        content_text = _scrub_secrets(_extract_text_content(raw_content), secrets)

        entry: dict[str, Any] = {
            "step": index,
            "role": msg_type or "unknown",
        }

        if msg_type in {"ai", "assistant"}:
            tool_calls = (
                msg.get("tool_calls")
                if isinstance(msg, dict)
                else getattr(msg, "tool_calls", None)
            )
            serialized_calls = _serialize_tool_calls(tool_calls, secrets)
            if serialized_calls:
                entry["tool_calls"] = serialized_calls
            if content_text:
                entry["content"] = content_text
        elif msg_type == "tool":
            tool_name = (
                msg.get("name") if isinstance(msg, dict) else getattr(msg, "name", "")
            )
            tool_call_id = (
                msg.get("tool_call_id")
                if isinstance(msg, dict)
                else getattr(msg, "tool_call_id", "")
            )
            entry["tool_name"] = str(tool_name or "")
            entry["tool_call_id"] = str(tool_call_id or "")
            entry["content"] = content_text
        else:
            entry["content"] = content_text

        trace.append(entry)
    return trace


def _extract_final_answer(messages: list[Any], secrets: list[str]) -> str:
    for msg in reversed(messages):
        msg_type = getattr(msg, "type", "")
        if not msg_type and isinstance(msg, dict):
            msg_type = str(msg.get("role", ""))
        if msg_type in {"ai", "assistant"}:
            raw_content = (
                msg.get("content")
                if isinstance(msg, dict)
                else getattr(msg, "content", "")
            )
            text = _scrub_secrets(_extract_text_content(raw_content), secrets)
            if text:
                return text
    raise AgentRunnerError("Agent completed without producing a final answer.")


def _format_exception_details(exc: BaseException, secrets: list[str]) -> str:
    if isinstance(exc, BaseExceptionGroup):
        parts: list[str] = []
        for sub_exc in exc.exceptions:
            detail = _format_exception_details(sub_exc, secrets)
            if detail:
                parts.append(detail)
        if parts:
            return "; ".join(parts)
    safe_detail = _scrub_secrets(str(exc), secrets)
    if safe_detail:
        return f"{type(exc).__name__}: {safe_detail}"
    return type(exc).__name__


def _has_write_intent(question: str) -> bool:
    return bool(WRITE_INTENT_PATTERN.search(question))


async def ask_agent(question: str) -> dict[str, Any]:
    """Run an asynchronous read-only PostgreSQL agent query and return question, answer, and trace."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    normalized_question = question.strip()
    if _has_write_intent(normalized_question):
        refusal = (
            "Read-only access enforced: write, update, delete, or schema-modification "
            "operations (such as INSERT, UPDATE, DELETE, DROP, ALTER, or TRUNCATE) "
            "are not permitted."
        )
        return {
            "question": normalized_question,
            "answer": refusal,
            "trace": [
                {"step": 1, "role": "human", "content": normalized_question},
                {"step": 2, "role": "ai", "content": refusal},
            ],
        }

    _load_project_env()
    secrets = _collect_sensitive_values()

    try:
        settings = _load_settings()
        agent_timeout = _get_agent_timeout_seconds()
        secrets = _collect_sensitive_values()

        chat_model = await asyncio.to_thread(_build_chat_model, settings)
        server_params = _build_server_parameters()

        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await asyncio.wait_for(
                    session.initialize(),
                    timeout=MCP_TIMEOUT_SECONDS,
                )
                raw_tools = await asyncio.wait_for(
                    load_mcp_tools(session),
                    timeout=MCP_TIMEOUT_SECONDS,
                )
                if not raw_tools:
                    raise AgentRunnerError(
                        "No tools were loaded from the PostgreSQL MCP server."
                    )

                bounded_tools = [
                    _wrap_tool_with_timeout(tool, MCP_TIMEOUT_SECONDS)
                    for tool in raw_tools
                ]
                agent = create_agent(
                    model=chat_model,
                    tools=bounded_tools,
                    system_prompt=SYSTEM_PROMPT,
                )
                result = await asyncio.wait_for(
                    agent.ainvoke(
                        {"messages": [{"role": "user", "content": normalized_question}]},
                        config={"recursion_limit": 10},
                    ),
                    timeout=agent_timeout,
                )
    except ValueError:
        raise
    except TimeoutError:
        raise AgentRunnerError(
            "Agent execution timed out waiting for MCP or model response."
        ) from None
    except AgentRunnerError as exc:
        raise AgentRunnerError(_scrub_secrets(str(exc), secrets)) from None
    except ExceptionGroup as exc:
        inner_details = _format_exception_details(exc, secrets)
        raise AgentRunnerError(
            f"Agent execution failed: {inner_details}"
        ) from None
    except Exception as exc:
        safe_detail = _format_exception_details(exc, secrets)
        raise AgentRunnerError(f"Agent execution failed: {safe_detail}") from None

    messages = result.get("messages", []) if isinstance(result, dict) else []
    trace = _build_trace(messages, secrets)
    answer = _extract_final_answer(messages, secrets)

    return {
        "question": normalized_question,
        "answer": answer,
        "trace": trace,
    }


async def run_agent_query(question: str) -> dict[str, Any]:
    """Backward-compatible wrapper around ask_agent."""
    return await ask_agent(question)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m agent.agent_runner \"<question>\"")
    question = " ".join(sys.argv[1:]).strip()
    output = asyncio.run(ask_agent(question))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
