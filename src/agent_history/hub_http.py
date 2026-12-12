"""Read a hub over http: ``POST /v1/search`` and ``POST /v1/show`` through a
local manager (``shull serve`` from SessionHull, CONTRACT.md "M1 Hub").

The connection rules are ``ship_http``'s, reused as they are: loopback-only
plain http (``https://`` anywhere, with certificate checks), an exact
``Host``, no ``Origin``, no proxy, and a bearer token read at call time from
an owner-only file. The read token is its own file
(``AGENT_HISTORY_HUB_READ_TOKEN_FILE``): the hub refuses the ingest token on
read routes.

The query and the session id travel only in the JSON body. The route is a
constant, so nothing a user typed reaches a URL, argv or a log line.

Every failure is a ``remote.RemoteError`` with a short message that never
carries the token, so callers keep the ssh path's fall-back behaviour.
"""
from __future__ import annotations

import json
import sys
import uuid

from . import config, remote, ship_http

SEARCH_K_MAX = 20            # the gateway answers 400 outside 1..20
QUERY_MAX = 1000             # likewise for a longer query or filter value
TIMEOUT = 90                 # the manager itself waits up to 90 s
MAX_READ_REPLY = 64 * 1024 * 1024   # a whole session's records for show


def search(query: str, *, k: int, machine: str | None = None,
           agent: str | None = None, project: str | None = None) -> list[dict]:
    """The hub's rows for ``query``: agent-history ``search_rows`` dicts,
    in the hub's rank order. ``project`` is the hub's name for ``--cwd`` (a
    substring of the directory). Raises remote.RemoteError."""
    if not 1 <= len(query) <= QUERY_MAX:
        raise remote.RemoteError(
            f"the http hub takes queries of 1 to {QUERY_MAX} characters")
    payload: dict = {"query": query, "k": max(1, min(int(k), SEARCH_K_MAX))}
    for name, value in (("machine", machine), ("agent", agent),
                        ("project", project)):
        if value:
            if len(value) > QUERY_MAX:
                raise remote.RemoteError(f"the http hub's {name} filter is too long")
            payload[name] = value
    return _rows(_call("/v1/search", payload))


def show(target: str) -> list[dict]:
    """The records of the session ``target`` names, oldest first. A UUID is
    sent as ``session_uid``, anything else as ``session_id`` (the hub
    resolves either the same way). Raises remote.RemoteError."""
    target = target.strip()
    if not 1 <= len(target) <= QUERY_MAX:
        raise remote.RemoteError("the http hub takes session ids of 1 to "
                                 f"{QUERY_MAX} characters")
    key = "session_uid" if _is_uuid(target) else "session_id"
    return _rows(_call("/v1/show", {key: target}))


def _is_uuid(text: str) -> bool:
    try:
        return str(uuid.UUID(text)) == text.lower()
    except ValueError:
        return False


def _call(route: str, payload: dict):
    hub = config.read_hub()
    if hub is None:
        raise remote.RemoteError(
            "AGENT_HISTORY_HUB_URL and AGENT_HISTORY_HUB_READ_TOKEN_FILE are not set")
    try:
        ep = ship_http.endpoint(hub.url, hub.host)
        token = ship_http.read_token(hub.token_file)
    except ship_http.TransportError as exc:
        raise remote.RemoteError(str(exc)) from exc
    body = json.dumps(payload).encode("utf-8")
    status, raw, error = ship_http.request(
        ep, token, route, body, {"Content-Type": "application/json"},
        timeout=TIMEOUT, max_reply=MAX_READ_REPLY)
    if status is None:
        raise remote.RemoteError(f"cannot connect ({error})")
    try:
        data = json.loads(raw.decode("utf-8")) if raw else None
    except (UnicodeError, ValueError):
        data = None
    if status != 200:
        code = ship_http.error_code(data if isinstance(data, dict) else None)
        detail = f"HTTP {status}" + (f" {code}" if code else "")
        if status == 503 and code == "vault_locked":
            raise remote.RemoteError(f"hub is locked ({detail})")
        if status in (401, 403):
            raise remote.RemoteError(f"hub refused the read token ({detail})")
        raise remote.RemoteError(error or detail)
    return data


def _rows(data) -> list[dict]:
    if isinstance(data, dict) and isinstance(data.get("rows"), list):
        if data.get("index_stale"):
            print("note: the hub is still indexing; the newest batches may be "
                  "missing", file=sys.stderr)
        data = data["rows"]
    if not isinstance(data, list):
        raise remote.RemoteError("unexpected answer")
    return [row for row in data if isinstance(row, dict) and "text" in row]
