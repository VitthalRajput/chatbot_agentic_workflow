from __future__ import annotations

import asyncio
import os
import re
import sys
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import UUID

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import psycopg
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from psycopg.rows import dict_row

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"


def _load_project_env() -> None:
    load_dotenv(dotenv_path=ENV_FILE, override=True)


_load_project_env()

DEFAULT_ROW_LIMIT = 25
MAX_ROW_LIMIT = 100
STATEMENT_TIMEOUT_MS = "5s"
CONNECT_TIMEOUT_SECONDS = 5

IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")
DOLLAR_QUOTE_PATTERN = re.compile(r"\$[A-Za-z_0-9]*\$")
FIRST_KEYWORD_PATTERN = re.compile(r"^\s*([A-Za-z_]+)\b")
SELECT_KEYWORD_PATTERN = re.compile(r"\bSELECT\b", re.IGNORECASE)
FOR_LOCKING_PATTERN = re.compile(
    r"\bFOR\s+(?:UPDATE|SHARE|NO\s+KEY\s+UPDATE|KEY\s+SHARE)\b",
    re.IGNORECASE,
)
FORBIDDEN_KEYWORDS_PATTERN = re.compile(
    r"\b(?:"
    r"INSERT|UPDATE|DELETE|MERGE|UPSERT|TRUNCATE|REPLACE|"
    r"CREATE|ALTER|DROP|RENAME|COMMENT|"
    r"GRANT|REVOKE|REASSIGN|"
    r"BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE|"
    r"SET|RESET|DISCARD|LISTEN|NOTIFY|UNLISTEN|LOCK|"
    r"PREPARE|EXECUTE|DEALLOCATE|CALL|DO|COPY|IMPORT|EXPORT|"
    r"VACUUM|ANALYZE|CLUSTER|REINDEX|CHECKPOINT|EXPLAIN|SHOW|LOAD|"
    r"INTO|"
    r"PG_SLEEP|PG_TERMINATE_BACKEND|PG_CANCEL_BACKEND|PG_RELOAD_CONF|"
    r"PG_ROTATE_LOGFILE|PG_READ_FILE|PG_READ_BINARY_FILE|PG_LS_DIR|PG_STAT_FILE|"
    r"LO_IMPORT|LO_EXPORT|LO_CREATE|LO_UNLINK|DBLINK|DBLINK_EXEC|SET_CONFIG"
    r")\b",
    re.IGNORECASE,
)
URI_SECRET_PATTERN = re.compile(r"postgres(?:ql)?://\S+", re.IGNORECASE)

mcp = FastMCP("postgres-readonly-mcp")


def _get_database_url() -> str:
    _load_project_env()
    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        raise RuntimeError("DATABASE_URL environment variable is not configured.")
    return database_url


def _validate_identifier(value: str, label: str) -> str:
    if not isinstance(value, str) or not IDENTIFIER_PATTERN.fullmatch(value):
        raise ValueError(f"Invalid {label}: must match ^[A-Za-z_][A-Za-z0-9_]{{0,62}}$.")
    return value


def _serialize_value(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).hex()
    if isinstance(value, list):
        return [_serialize_value(item) for item in value]
    if isinstance(value, tuple):
        return [_serialize_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _serialize_value(v) for k, v in value.items()}
    return value


def _serialize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{str(k): _serialize_value(v) for k, v in row.items()} for row in rows]


def _extract_unquoted_sql(sql: str) -> str:
    out: list[str] = []
    i = 0
    n = len(sql)

    while i < n:
        ch = sql[i]

        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            raise ValueError("SQL comments are not permitted.")

        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            raise ValueError("SQL block comments are not permitted.")

        if ch == "$":
            match = DOLLAR_QUOTE_PATTERN.match(sql, i)
            if match:
                raise ValueError("Dollar-quoted strings are not permitted.")

        if ch == "'":
            i += 1
            closed = False
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                raise ValueError("Unterminated string literal in SQL query.")
            out.append(" ")
            continue

        if ch == '"':
            i += 1
            closed = False
            while i < n:
                if sql[i] == '"':
                    if i + 1 < n and sql[i + 1] == '"':
                        i += 2
                        continue
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                raise ValueError("Unterminated quoted identifier in SQL query.")
            out.append(" _ident_ ")
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def _validate_and_normalize_select_sql(sql: str) -> str:
    if not isinstance(sql, str):
        raise ValueError("SQL query must be a string.")

    cleaned_sql = sql.strip()
    if not cleaned_sql:
        raise ValueError("SQL query must not be empty.")

    unquoted_sql = _extract_unquoted_sql(cleaned_sql)

    if cleaned_sql.endswith(";"):
        cleaned_sql = cleaned_sql[:-1].rstrip()
        unquoted_sql = unquoted_sql.rstrip()
        if unquoted_sql.endswith(";"):
            unquoted_sql = unquoted_sql[:-1].rstrip()

    if not cleaned_sql:
        raise ValueError("SQL query must not be empty.")

    if ";" in unquoted_sql:
        raise ValueError("Multi-statement SQL queries are not permitted.")

    first_match = FIRST_KEYWORD_PATTERN.match(unquoted_sql)
    if not first_match:
        raise ValueError("SQL query must start with SELECT or WITH.")

    first_keyword = first_match.group(1).upper()
    if first_keyword not in {"SELECT", "WITH"}:
        raise ValueError("Only read-only SELECT or CTE SELECT queries are permitted.")

    if first_keyword == "WITH" and not SELECT_KEYWORD_PATTERN.search(unquoted_sql):
        raise ValueError("CTE queries must contain a SELECT statement.")

    forbidden_match = FORBIDDEN_KEYWORDS_PATTERN.search(unquoted_sql)
    if forbidden_match:
        raise ValueError(
            f"Forbidden SQL keyword detected: {forbidden_match.group(0).upper()}."
        )

    if FOR_LOCKING_PATTERN.search(unquoted_sql):
        raise ValueError("Row-locking clauses (FOR UPDATE/SHARE) are not permitted.")

    return cleaned_sql


def _scrub_secret_text(message: str, database_url: str | None) -> str:
    scrubbed = URI_SECRET_PATTERN.sub("[REDACTED_URI]", message)
    if database_url:
        scrubbed = scrubbed.replace(database_url, "[REDACTED_DSN]")
        parsed = urlparse(database_url)
        if parsed.password:
            scrubbed = scrubbed.replace(parsed.password, "[REDACTED]")
        if parsed.username:
            scrubbed = scrubbed.replace(parsed.username, "[REDACTED_USER]")
    return scrubbed


def _safe_error_message(exc: Exception, database_url: str | None = None) -> str:
    if isinstance(exc, ValueError):
        return str(exc)
    if isinstance(exc, RuntimeError):
        return _scrub_secret_text(str(exc), database_url)
    if isinstance(exc, psycopg.errors.QueryCanceled):
        return "Query cancelled: execution exceeded the 5-second statement timeout."
    if isinstance(exc, psycopg.errors.ReadOnlySqlTransaction):
        return "Query rejected: database session is strictly read-only."
    if isinstance(exc, psycopg.errors.InsufficientPrivilege):
        return "Access denied: insufficient privileges for the requested database object."
    if isinstance(exc, psycopg.OperationalError):
        return "Database connection failed. Check database availability and configuration."
    if isinstance(exc, psycopg.Error):
        primary = getattr(getattr(exc, "diag", None), "message_primary", None)
        if primary:
            return _scrub_secret_text(primary, database_url)
        return "Database query failed."
    return "An unexpected error occurred while processing the request."


async def _open_readonly_connection(database_url: str) -> psycopg.AsyncConnection[dict[str, Any]]:
    conn = await psycopg.AsyncConnection.connect(
        database_url,
        row_factory=dict_row,
        connect_timeout=CONNECT_TIMEOUT_SECONDS,
    )
    await conn.set_read_only(True)
    return conn


async def _prepare_readonly_transaction(cur: psycopg.AsyncCursor[dict[str, Any]]) -> None:
    await cur.execute("SET TRANSACTION READ ONLY")
    await cur.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT_MS}'")


@mcp.tool()
async def list_tables(schema_name: str = "public") -> dict[str, Any]:
    """List accessible base tables and views in the specified PostgreSQL schema."""
    database_url: str | None = None
    try:
        validated_schema = _validate_identifier(schema_name, "schema_name")
        database_url = _get_database_url()
        query = """
            SELECT
                t.table_schema,
                t.table_name,
                t.table_type
            FROM information_schema.tables AS t
            WHERE t.table_schema = %s
              AND t.table_type IN ('BASE TABLE', 'VIEW')
            ORDER BY t.table_name ASC
        """
        async with await _open_readonly_connection(database_url) as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await _prepare_readonly_transaction(cur)
                    await cur.execute(query, (validated_schema,))
                    rows = _serialize_rows(await cur.fetchall())
        return {
            "ok": True,
            "schema": validated_schema,
            "tables": rows,
            "table_count": len(rows),
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": _safe_error_message(exc, database_url),
        }


@mcp.tool()
async def describe_table(table_name: str, schema_name: str = "public") -> dict[str, Any]:
    """Return column definitions and key constraints for a table or view in a schema."""
    database_url: str | None = None
    try:
        validated_schema = _validate_identifier(schema_name, "schema_name")
        validated_table = _validate_identifier(table_name, "table_name")
        database_url = _get_database_url()

        columns_query = """
            SELECT
                c.column_name,
                c.ordinal_position,
                c.data_type,
                c.udt_name,
                c.is_nullable,
                c.column_default,
                c.character_maximum_length,
                c.numeric_precision,
                c.numeric_scale
            FROM information_schema.columns AS c
            WHERE c.table_schema = %s
              AND c.table_name = %s
            ORDER BY c.ordinal_position ASC
        """

        constraints_query = """
            SELECT
                tc.constraint_name,
                tc.constraint_type,
                kcu.column_name,
                ccu.table_schema AS referenced_table_schema,
                ccu.table_name AS referenced_table_name,
                ccu.column_name AS referenced_column_name
            FROM information_schema.table_constraints AS tc
            LEFT JOIN information_schema.key_column_usage AS kcu
                ON tc.constraint_schema = kcu.constraint_schema
                AND tc.constraint_name = kcu.constraint_name
                AND tc.table_name = kcu.table_name
            LEFT JOIN information_schema.constraint_column_usage AS ccu
                ON tc.constraint_schema = ccu.constraint_schema
                AND tc.constraint_name = ccu.constraint_name
            WHERE tc.table_schema = %s
              AND tc.table_name = %s
              AND tc.constraint_type IN ('PRIMARY KEY', 'FOREIGN KEY', 'UNIQUE')
            ORDER BY tc.constraint_type, tc.constraint_name, kcu.ordinal_position
        """

        async with await _open_readonly_connection(database_url) as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await _prepare_readonly_transaction(cur)
                    await cur.execute(columns_query, (validated_schema, validated_table))
                    columns = _serialize_rows(await cur.fetchall())
                    if not columns:
                        return {
                            "ok": False,
                            "error": (
                                f"Table '{validated_schema}.{validated_table}' "
                                "was not found or is not accessible."
                            ),
                        }
                    await cur.execute(
                        constraints_query,
                        (validated_schema, validated_table),
                    )
                    constraints = _serialize_rows(await cur.fetchall())

        return {
            "ok": True,
            "schema": validated_schema,
            "table": validated_table,
            "columns": columns,
            "constraints": constraints,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": _safe_error_message(exc, database_url),
        }


@mcp.tool()
async def run_select_query(sql: str, limit: int = DEFAULT_ROW_LIMIT) -> dict[str, Any]:
    """Execute a validated read-only SELECT or CTE SELECT query with a bounded row limit."""
    database_url: str | None = None
    try:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer between 1 and 100.")
        if limit < 1:
            raise ValueError("limit must be at least 1.")
        bounded_limit = min(limit, MAX_ROW_LIMIT)

        cleaned_sql = _validate_and_normalize_select_sql(sql)
        safe_inner_sql = cleaned_sql.replace("%", "%%")
        wrapped_sql = f"SELECT * FROM ({safe_inner_sql}) AS _mcp_subquery LIMIT %s"

        database_url = _get_database_url()
        async with await _open_readonly_connection(database_url) as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await _prepare_readonly_transaction(cur)
                    await cur.execute(wrapped_sql, (bounded_limit,))
                    rows = _serialize_rows(await cur.fetchall())

        return {
            "ok": True,
            "row_count": len(rows),
            "applied_limit": bounded_limit,
            "rows": rows,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": _safe_error_message(exc, database_url),
        }


def main() -> None:
    _load_project_env()
    transport = os.getenv("MCP_TRANSPORT", "stdio").strip().lower()
    if transport not in {"stdio", "streamable-http", "sse"}:
        transport = "stdio"
    mcp.run(transport=transport)


if __name__ == "__main__":
    main()
