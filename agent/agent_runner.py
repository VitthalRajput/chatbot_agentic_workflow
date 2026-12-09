from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MCP_SERVER_SCRIPT = PROJECT_ROOT / "mcp_server" / "postgres_mcp.py"

HF_TOKEN_PATTERN = re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")
BEARER_PATTERN = re.compile(r"Bearer\s+\S+", re.IGNORECASE)
URI_SECRET_PATTERN = re.compile(r"postgres(?:ql)?://\S+", re.IGNORECASE)

SYSTEM_PROMPT = (
    "You are a strictly read-only PostgreSQL data analyst assistant. "
    "Follow these mandatory rules for every request:\n"
    "1. Always inspect the database schema first using list_tables and describe_table "
    "before writing or executing any SQL query.\n"
    "2. Only use run_select_query with read-only SELECT or CTE SELECT statements. "
    "Never attempt INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, TRUNCATE, GRANT, "
    "REVOKE, multi-statement SQL, comments, or administrative commands.\n"
    "3. Never guess table names, column names, or data values. Verify every "
    "identifier against describe_table output.\n"
    "4. Ground your final answer strictly in the rows and metadata returned by the "
    "MCP tools. Do not extrapolate, invent, or assume unreturned facts. If the "
    "data is empty or unavailable, state that clearly."
)


class AgentRunnerError(RuntimeError):
    """Safe runtime error raised when agent initialization or execution fails."""


def _get_required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise AgentRunnerError(
            f"Required environment variable '{name}' is not configured."
        )
    return value


def _collect_sensitive_values() -> list[str]:
    secrets: list[str] = []
    for key in ("HUGGINGFACEHUB_API_TOKEN", "DATABASE_URL", "PG_ADMIN_URL"):
        raw = os.environ.get(key, "").strip()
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


def _build_chat_model(model_id: str, api_token: str) -> ChatHuggingFace:
    llm = HuggingFaceEndpoint(
        repo_id=model_id,
        task="text-generation",
        max_new_tokens=1024,
        do_sample=False,
        temperature=0.0,
        repetition_penalty=1.0,
        huggingfacehub_api_token=api_token,
    )
    return ChatHuggingFace(llm=llm)


def _build_mcp_client_env() -> dict[str, str]:
    allowed_base_vars = (
        "PATH",
        "PATHEXT",
        "SYSTEMROOT",
        "COMSPEC",
        "WINDIR",
        "TEMP",
        "TMP",
        "HOME",
        "USERPROFILE",
        "VIRTUAL_ENV",
        "PYTHONIOENCODING",
        "PYTHONUTF8",
    )
    env: dict[str, str] = {}
    for key in allowed_base_vars:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val

    database_url = os.environ.get("DATABASE_URL", "").strip()
    if database_url:
        env["DATABASE_URL"] = database_url
    env["MCP_TRANSPORT"] = "stdio"
    return env


async def _load_postgres_mcp_tools() -> list[Any]:
    if not MCP_SERVER_SCRIPT.is_file():
        raise AgentRunnerError("MCP server entrypoint mcp_server/postgres_mcp.py was not found.")

    client = MultiServerMCPClient(
        {
            "postgres": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(MCP_SERVER_SCRIPT)],
                "env": _build_mcp_client_env(),
            }
        }
    )
    tools = await client.get_tools()
    if not tools:
        raise AgentRunnerError("No tools were loaded from the PostgreSQL MCP server.")
    return list(tools)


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


async def ask_agent(question: str) -> dict[str, Any]:
    """Run an asynchronous read-only PostgreSQL agent query and return question, answer, and trace."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    normalized_question = question.strip()
    secrets = _collect_sensitive_values()

    try:
        model_id = _get_required_env("HF_MODEL_ID")
        api_token = _get_required_env("HUGGINGFACEHUB_API_TOKEN")
        secrets = _collect_sensitive_values()

        chat_model = _build_chat_model(model_id=model_id, api_token=api_token)
        tools = await _load_postgres_mcp_tools()

        agent = create_agent(
            model=chat_model,
            tools=tools,
            system_prompt=SYSTEM_PROMPT,
        )

        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": normalized_question}]}
        )
    except ValueError:
        raise
    except AgentRunnerError as exc:
        raise AgentRunnerError(_scrub_secrets(str(exc), secrets)) from None
    except Exception as exc:
        safe_detail = _scrub_secrets(str(exc), secrets)
        if not safe_detail:
            safe_detail = "Agent execution failed."
        raise AgentRunnerError(
            f"Agent execution failed: {type(exc).__name__}: {safe_detail}"
        ) from None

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
