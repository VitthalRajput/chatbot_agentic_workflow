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
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
MCP_SERVER_SCRIPT = PROJECT_ROOT / "mcp_server" / "postgres_mcp.py"

MCP_TIMEOUT_SECONDS = 15
DEFAULT_AGENT_TIMEOUT_SECONDS = 120.0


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


def _has_tool_in_history(
    messages: list[Any],
    previous_tool_calls: set[tuple[str, str]],
    target_tool: str,
) -> bool:
    if any(name == target_tool for name, _ in previous_tool_calls):
        return True
    return any(
        isinstance(msg, ToolMessage) and getattr(msg, "name", None) == target_tool
        for msg in messages
    )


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


def _is_duplicate_call_set(
    candidate_calls: list[dict[str, Any]],
    previous_tool_calls: set[tuple[str, str]],
) -> bool:
    return any(
        isinstance(call, dict)
        and isinstance(call.get("name"), str)
        and _canonical_tool_call_key(call["name"], call.get("args", {}))
        in previous_tool_calls
        for call in candidate_calls
    )


def _pick_fallback_describe_table(previous_tool_calls: set[tuple[str, str]]) -> str:
    orders_key = _canonical_tool_call_key("describe_table", {"table_name": "orders"})
    if orders_key in previous_tool_calls:
        return "users"
    return "orders"


def _extract_candidate_calls(
    message: Any,
    bound_tool_names: set[str],
) -> list[dict[str, Any]]:
    existing_calls = getattr(message, "tool_calls", None)
    if existing_calls:
        return [dict(call) for call in existing_calls if isinstance(call, dict)]
    text = _extract_text_content(getattr(message, "content", ""))
    return _parse_tool_calls_from_text(text, bound_tool_names)


class AsyncLocalChatHuggingFace(ChatHuggingFace):
    def _reprompt_once(
        self,
        normalized_messages: list[Any],
        instruction: str,
        stop: list[str] | None,
        run_manager: Any,
        kwargs: dict[str, Any],
    ) -> Any:
        retry_messages = [*normalized_messages, HumanMessage(content=instruction)]
        retry_result = super()._generate(
            retry_messages,
            stop=stop,
            run_manager=run_manager,
            **kwargs,
        )
        retry_generations = getattr(retry_result, "generations", None)
        if not isinstance(retry_generations, list) or not retry_generations:
            return None
        return getattr(retry_generations[0], "message", None)

    def _generate(
        self,
        messages: list[Any],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Any:
        previous_tool_calls = _collect_previous_tool_calls(messages)
        has_listed = _has_tool_in_history(messages, previous_tool_calls, "list_tables")
        has_described = _has_tool_in_history(
            messages,
            previous_tool_calls,
            "describe_table",
        )
        has_successful_select = _has_successful_select_in_history(messages)
        normalized_messages = [
            HumanMessage(
                content=(
                    f"[OBSERVATION from {msg.name or 'tool'}]\n"
                    f"{msg.content}\n\n"
                    "Now either call the next required tool (describe_table or run_select_query) "
                    "if you do not have the query rows yet, or if you already have the SELECT "
                    "query results above, write the final plain-text answer immediately WITHOUT any <tool_call>."
                )
            )
            if isinstance(msg, ToolMessage)
            else msg
            for msg in messages
        ]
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

            candidate_calls = _extract_candidate_calls(message, bound_tool_names)
            calls_select = any(
                call.get("name") == "run_select_query" for call in candidate_calls
            )

            if not has_listed:
                if (not candidate_calls or calls_select) and "list_tables" in bound_tool_names:
                    message.tool_calls = [_make_tool_call("list_tables", {})]
                    message.content = ""
                elif candidate_calls and not _is_duplicate_call_set(
                    candidate_calls,
                    previous_tool_calls,
                ):
                    message.tool_calls = candidate_calls
                    message.content = ""
                elif "list_tables" in bound_tool_names:
                    message.tool_calls = [_make_tool_call("list_tables", {})]
                    message.content = ""
                continue

            if not has_described:
                fallback_table = _pick_fallback_describe_table(previous_tool_calls)
                is_duplicate = (
                    _is_duplicate_call_set(candidate_calls, previous_tool_calls)
                    if candidate_calls
                    else False
                )
                if (
                    (not candidate_calls or calls_select or is_duplicate)
                    and "describe_table" in bound_tool_names
                ):
                    message.tool_calls = [
                        _make_tool_call("describe_table", {"table_name": fallback_table})
                    ]
                    message.content = ""
                elif candidate_calls:
                    message.tool_calls = candidate_calls
                    message.content = ""
                continue

            if not has_successful_select:
                is_duplicate = (
                    _is_duplicate_call_set(candidate_calls, previous_tool_calls)
                    if candidate_calls
                    else False
                )
                if candidate_calls and not is_duplicate:
                    message.tool_calls = candidate_calls
                    message.content = ""
                    continue

                retry_msg = self._reprompt_once(
                    normalized_messages=normalized_messages,
                    instruction=(
                        "You must call run_select_query using ONLY the exact table and column names "
                        "returned by describe_table above before answering. Respond ONLY with a "
                        '<tool_call> JSON block using exact keys "name" and "arguments".'
                    ),
                    stop=stop,
                    run_manager=run_manager,
                    kwargs=kwargs,
                )
                retry_calls = (
                    _extract_candidate_calls(retry_msg, bound_tool_names)
                    if retry_msg is not None
                    else []
                )
                if retry_calls and not _is_duplicate_call_set(
                    retry_calls,
                    previous_tool_calls,
                ):
                    message.tool_calls = retry_calls
                    message.content = ""
                    continue

                raise AgentRunnerError(
                    "Agent did not execute a successful run_select_query before answering."
                )

            if not candidate_calls:
                message.tool_calls = []
                continue

            if _is_duplicate_call_set(candidate_calls, previous_tool_calls):
                retry_msg = self._reprompt_once(
                    normalized_messages=normalized_messages,
                    instruction=(
                        "You already executed that exact tool call and received the rows above. "
                        "Write the final plain-text answer immediately WITHOUT any <tool_call>."
                    ),
                    stop=stop,
                    run_manager=run_manager,
                    kwargs=kwargs,
                )
                retry_text = (
                    _extract_text_content(getattr(retry_msg, "content", ""))
                    if retry_msg is not None
                    else ""
                )
                message.tool_calls = []
                message.content = retry_text or (
                    "Summarize the query results already returned."
                )
                continue

            message.tool_calls = candidate_calls
            message.content = ""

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
            "max_new_tokens": 192,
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


async def ask_agent(question: str) -> dict[str, Any]:
    """Run an asynchronous read-only PostgreSQL agent query and return question, answer, and trace."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    normalized_question = question.strip()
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
                        config={"recursion_limit": 8},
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
    if not _has_successful_select_in_history(messages):
        raise AgentRunnerError(
            "Agent completed without a successful run_select_query execution."
        )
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
