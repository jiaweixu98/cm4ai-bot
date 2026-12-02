import base64
import hashlib
import hmac
import json
import os
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

_SESSION_STORE_LOCK = threading.Lock()
_SESSION_STORE_READY = False
# This tool-generated query was also stored as the title of older coauthor chats.
_COAUTHOR_QUERY_TITLE = "recorded coauthors matching the publication filters"


def _get_database_url() -> str:
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError("DATABASE_URL is not configured")
    return url


@contextmanager
def get_db_conn():
    conn = psycopg.connect(_get_database_url(), row_factory=dict_row)
    try:
        yield conn
    finally:
        conn.close()


def ensure_session_store() -> None:
    global _SESSION_STORE_READY
    if _SESSION_STORE_READY:
        return

    with _SESSION_STORE_LOCK:
        if _SESSION_STORE_READY:
            return

        with get_db_conn() as conn:
            with conn.cursor() as cur:
                # Other service processes may be initializing the same table.
                cur.execute("SELECT pg_advisory_xact_lock(hashtext('bridge2ai.matrix_chat_sessions'), 1)")
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS matrix_chat_sessions (
                        id UUID PRIMARY KEY,
                        owner_orcid TEXT NOT NULL,
                        owner_name TEXT NOT NULL DEFAULT '',
                        focal_author_id TEXT NOT NULL,
                        focal_author_name TEXT NOT NULL DEFAULT '',
                        title TEXT NOT NULL DEFAULT '',
                        last_message_preview TEXT NOT NULL DEFAULT '',
                        messages JSONB NOT NULL DEFAULT '[]'::jsonb,
                        state JSONB NOT NULL DEFAULT '{}'::jsonb,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        last_message_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_matrix_chat_sessions_owner_last
                    ON matrix_chat_sessions (owner_orcid, last_message_at DESC)
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_matrix_chat_sessions_owner_focal_last
                    ON matrix_chat_sessions (owner_orcid, focal_author_id, last_message_at DESC)
                    """
                )
                cur.execute("ALTER TABLE matrix_chat_sessions ADD COLUMN IF NOT EXISTS hidden_at TIMESTAMPTZ")
                cur.execute("ALTER TABLE matrix_chat_sessions ADD COLUMN IF NOT EXISTS revision BIGINT NOT NULL DEFAULT 1")
            conn.commit()

        _SESSION_STORE_READY = True


def _to_base64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("utf-8")


def _from_base64url(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(f"{value}{padding}")


def validate_matrix_user_token(token: str) -> dict[str, str] | None:
    secret = os.environ.get("BRIDGE_INTERNAL_API_TOKEN", "").strip()
    if not token or not secret:
        return None

    try:
        encoded_payload, provided_signature = token.split(".", 1)
    except ValueError:
        return None

    expected_signature = _to_base64url(
        hmac.new(secret.encode("utf-8"), encoded_payload.encode("utf-8"), hashlib.sha256).digest()
    )
    if not hmac.compare_digest(expected_signature, provided_signature):
        return None

    try:
        payload = json.loads(_from_base64url(encoded_payload).decode("utf-8"))
    except Exception:
        return None

    if payload.get("v") != 1:
        return None

    exp = int(payload.get("exp") or 0)
    now_seconds = int(datetime.now(tz=timezone.utc).timestamp())
    if exp <= now_seconds:
        return None

    orcid = str(payload.get("orcid") or "").strip()
    name = str(payload.get("name") or orcid).strip()
    if not orcid:
        return None

    identity = {
        "orcid": orcid,
        "name": name,
        "account_id": "",
        "session_ref": "",
    }
    account_id = str(payload.get("acct") or "").strip()
    session_ref = str(payload.get("sref") or "").strip()
    if account_id:
        identity["account_id"] = account_id
    if session_ref:
        identity["session_ref"] = session_ref
    return identity


def _truncate(value: str, max_len: int) -> str:
    normalized = " ".join(str(value or "").split()).strip()
    if len(normalized) <= max_len:
        return normalized
    return normalized[: max_len - 1].rstrip() + "…"


def _derive_session_title(messages: list[dict[str, Any]], state: dict[str, Any], focal_author_name: str) -> str:
    query = str((state or {}).get("currentQuery") or "").strip()
    if query and query != _COAUTHOR_QUERY_TITLE:
        return _truncate(query, 72)

    for message in messages:
        if str(message.get("role") or "") != "user":
            continue
        content = str(message.get("content") or "").strip()
        if content:
            return _truncate(content, 48)

    if query == _COAUTHOR_QUERY_TITLE:
        return "Coauthor search"
    if focal_author_name:
        return _truncate(f"Draft session for {focal_author_name}", 72)

    return "Draft session"


def _last_message_preview(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        content = str(message.get("content") or "").strip()
        if content:
            return _truncate(content, 160)
    return ""


def _serialize_session_row(row: dict[str, Any], include_full: bool = False) -> dict[str, Any]:
    state_value = row.get("state")
    state_intent = str(state_value.get("intent") or "") if isinstance(state_value, dict) else ""
    title = row["title"]
    if title == _COAUTHOR_QUERY_TITLE:
        messages = row.get("messages") or [row.get("opening_message") or {}]
        title = _derive_session_title(messages, {"currentQuery": title}, "")
    session = {
        "id": str(row["id"]),
        "revision": int(row.get("revision", 1)),
        "owner_orcid": row["owner_orcid"],
        "owner_name": row["owner_name"],
        "focal_author_id": row["focal_author_id"],
        "focal_author_name": row["focal_author_name"],
        "title": title,
        "intent": str(row.get("intent") or state_intent or ""),
        "last_message_preview": row["last_message_preview"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "last_message_at": row["last_message_at"],
    }
    if include_full:
        session["messages"] = row.get("messages") or []
        session["state"] = row.get("state") or {}
    return session


def list_chat_sessions(
    owner_orcid: str,
    focal_author_id: str | None = None,
    intent: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    ensure_session_store()
    intent_key = str(intent or "").strip().lower()
    focal_key = str(focal_author_id or "").strip()
    conditions = ["owner_orcid = %s", "hidden_at IS NULL", "jsonb_array_length(messages) > 0"]
    params: list[Any] = [owner_orcid]
    if focal_key:
        conditions.append("focal_author_id = %s")
        params.append(focal_key)
    if intent_key:
        conditions.append("COALESCE(state->>'intent', '') = %s")
        params.append(intent_key)
    params.append(max(1, min(limit, 100)))
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT
                    id,
                    owner_orcid,
                    owner_name,
                    focal_author_id,
                    focal_author_name,
                    title,
                    CASE WHEN title = %s THEN jsonb_path_query_first(
                        messages, '$[*] ? (@.role == "user" && @.content like_regex "[^[:space:]]")'
                    ) END AS opening_message,
                    COALESCE(state->>'intent', '') AS intent,
                    last_message_preview,
                    created_at,
                    updated_at,
                    last_message_at,
                    revision
                FROM matrix_chat_sessions
                WHERE {' AND '.join(conditions)}
                ORDER BY last_message_at DESC, created_at DESC
                LIMIT %s
                """,
                (_COAUTHOR_QUERY_TITLE, *params),
            )
            rows = cur.fetchall()
    return [_serialize_session_row(row) for row in rows]


def get_chat_session(session_id: str, owner_orcid: str) -> dict[str, Any] | None:
    ensure_session_store()
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    id,
                    owner_orcid,
                    owner_name,
                    focal_author_id,
                    focal_author_name,
                    title,
                    last_message_preview,
                    messages,
                    state,
                    created_at,
                    updated_at,
                    last_message_at,
                    revision
                FROM matrix_chat_sessions
                WHERE id = %s AND owner_orcid = %s AND hidden_at IS NULL
                """,
                (session_id, owner_orcid),
            )
            row = cur.fetchone()
    if not row:
        return None
    return _serialize_session_row(row, include_full=True)


def create_chat_session(
    owner_orcid: str,
    owner_name: str,
    focal_author_id: str,
    focal_author_name: str,
    messages: list[dict[str, Any]] | None = None,
    state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ensure_session_store()
    session_id = str(uuid.uuid4())
    normalized_messages = list(messages or [])
    normalized_state = dict(state or {})
    title = _derive_session_title(normalized_messages, normalized_state, focal_author_name)
    preview = _last_message_preview(normalized_messages)

    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO matrix_chat_sessions (
                    id,
                    owner_orcid,
                    owner_name,
                    focal_author_id,
                    focal_author_name,
                    title,
                    last_message_preview,
                    messages,
                    state
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING
                    id,
                    owner_orcid,
                    owner_name,
                    focal_author_id,
                    focal_author_name,
                    title,
                    last_message_preview,
                    messages,
                    state,
                    created_at,
                    updated_at,
                    last_message_at,
                    revision
                """,
                (
                    session_id,
                    owner_orcid,
                    owner_name,
                    str(focal_author_id),
                    str(focal_author_name or ""),
                    title,
                    preview,
                    Jsonb(normalized_messages),
                    Jsonb(normalized_state),
                ),
            )
            row = cur.fetchone()
        conn.commit()
    return _serialize_session_row(row, include_full=True)


class SessionConflictError(Exception):
    """The caller must preserve its draft and explicitly resolve a newer revision."""


def save_chat_session(
    session_id: str,
    owner_orcid: str,
    owner_name: str,
    focal_author_id: str,
    focal_author_name: str,
    messages: list[dict[str, Any]],
    state: dict[str, Any],
    expected_revision: int | None = None,
) -> dict[str, Any]:
    ensure_session_store()
    normalized_messages = list(messages or [])
    normalized_state = dict(state or {})
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM matrix_chat_sessions WHERE id=%s AND owner_orcid=%s AND hidden_at IS NULL FOR UPDATE",
                (session_id, owner_orcid),
            )
            current = cur.fetchone()
            if not current:
                raise PermissionError("Session does not belong to the authenticated user")
            identical = (current["messages"] == normalized_messages and current["state"] == normalized_state
                         and str(current["focal_author_id"]) == str(focal_author_id)
                         and current["focal_author_name"] == str(focal_author_name or ""))
            # A response may be lost after commit. Retrying the exact snapshot is safe.
            if identical:
                return _serialize_session_row(current, include_full=True)
            if expected_revision is None or expected_revision != current["revision"]:
                raise SessionConflictError("This chat changed in another tab or device. Your local conversation is still open; save a separate copy to keep both versions.")
            cur.execute(
                """UPDATE matrix_chat_sessions SET owner_name=%s, focal_author_id=%s,
                    focal_author_name=%s, title=%s, last_message_preview=%s, messages=%s, state=%s,
                    revision=revision+1, updated_at=NOW(),
                    last_message_at=CASE WHEN messages IS DISTINCT FROM %s THEN NOW() ELSE last_message_at END
                    WHERE id=%s AND owner_orcid=%s RETURNING *""",
                (owner_name, str(focal_author_id), str(focal_author_name or ""),
                 _derive_session_title(normalized_messages, normalized_state, focal_author_name),
                 _last_message_preview(normalized_messages), Jsonb(normalized_messages), Jsonb(normalized_state),
                 Jsonb(normalized_messages), session_id, owner_orcid),
            )
            row = cur.fetchone()
        conn.commit()
    return _serialize_session_row(row, include_full=True)


def hide_chat_session(session_id: str, owner_orcid: str) -> bool:
    """Remove from owner-facing history while retaining messages for analysis.

    The timestamp is a tombstone: late autosaves cannot unhide or overwrite it.
    """
    ensure_session_store()
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("""UPDATE matrix_chat_sessions
                SET hidden_at = COALESCE(hidden_at, NOW())
                WHERE id = %s AND owner_orcid = %s RETURNING id""", (session_id, owner_orcid))
            found = cur.fetchone() is not None
        conn.commit()
    return found
