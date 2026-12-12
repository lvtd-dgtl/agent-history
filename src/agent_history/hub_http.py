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
import re
import math
import sys
import uuid

from . import config, remote, ship_http

SEARCH_K_MAX = 20            # the gateway answers 400 outside 1..20
QUERY_MAX = 1000             # likewise for a longer query or filter value
TIMEOUT = 90                 # the manager itself waits up to 90 s
MAX_READ_REPLY = 64 * 1024 * 1024   # a whole session's records for show
TEXT_MAX = 1024 * 1024       # characters kept of one row's text
SHOW_ROWS_MAX = 100_000      # records kept of one session

# Row fields the CLI formats, hashes or sorts, and the types it can handle.
# A field may be missing; None means "not known" and takes the default.
_STR_FIELDS = ("agent", "file", "session_id", "cwd", "timestamp", "role",
               "machine", "session_uid", "agent_id", "agent_type", "profile",
               "tenant")
_NUM_FIELDS = ("score", "distance", "recency")
# Fields the callers fill with a non-None default (search._HUB_DEFAULTS).
_DEFAULTED = ("agent", "file", "session_id", "cwd", "timestamp", "role",
              "machine")

_said: set[str] = set()


def reset_notes() -> None:
    """Start a new command: each note may be printed once again."""
    _said.clear()


def note(message: str) -> None:
    """Print ``note: message`` on stderr, once per command."""
    if message not in _said:
        _said.add(message)
        print(f"note: {message}", file=sys.stderr)


def _blank(value: str) -> bool:
    """The gateway's test for an empty value: nothing left once stripped."""
    return not value.strip()


# SessionHull's machine id rule (gateway/records.py ``machine_id``). An
# exclusion the hub would refuse with 400 is not sent; the caller still
# filters it out of the rows.
_HUB_MACHINE = re.compile(r"[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,62}[A-Za-z0-9_])?")
EXCLUDE_MAX = 16


def search(query: str, *, k: int, machine: str | None = None,
           agent: str | None = None, project: str | None = None,
           exclude_machine: list[str] | tuple[str, ...] | set[str] | None = None,
           ) -> list[dict]:
    """The hub's rows for ``query``: agent-history ``search_rows`` dicts,
    in the hub's rank order. ``project`` is the hub's name for ``--cwd`` (a
    substring of the directory). ``exclude_machine`` asks the hub to leave
    those machines out before it picks k (the first 16 that pass its id
    rule are sent, in the order given; a hub older than the field ignores it, so callers still filter
    the rows). Raises remote.RemoteError."""
    if _blank(query) or len(query) > QUERY_MAX:
        raise remote.RemoteError(
            f"the http hub takes queries of 1 to {QUERY_MAX} characters "
            "(not only spaces)")
    payload: dict = {"query": query, "k": max(1, min(int(k), SEARCH_K_MAX))}
    for name, value in (("machine", machine), ("agent", agent),
                        ("project", project)):
        if value is None or value == "":
            continue
        if _blank(value):
            raise remote.RemoteError(f"the http hub's {name} filter is blank")
        if len(value) > QUERY_MAX:
            raise remote.RemoteError(f"the http hub's {name} filter is too long")
        payload[name] = value
    excluded = [m for m in dict.fromkeys(exclude_machine or ())
                if isinstance(m, str) and _HUB_MACHINE.fullmatch(m)]
    if excluded:
        payload["exclude_machine"] = excluded[:EXCLUDE_MAX]
    return _rows(_call("/v1/search", payload), max_rows=SEARCH_K_MAX)


def show(target: str) -> list[dict]:
    """The records of the session ``target`` names, oldest first. A UUID is
    sent as ``session_uid``, anything else as ``session_id`` (the hub
    resolves either the same way). Raises remote.RemoteError."""
    target = target.strip()
    if not target or len(target) > QUERY_MAX:
        raise remote.RemoteError("the http hub takes session ids of 1 to "
                                 f"{QUERY_MAX} characters")
    key = "session_uid" if _is_uuid(target) else "session_id"
    return _rows(_call("/v1/show", {key: target}), max_rows=SHOW_ROWS_MAX)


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


def _rows(data, *, max_rows: int) -> list[dict]:
    """The rows of a 200 answer, each checked field by field.

    A row the CLI could not format, hash or sort (a non-string text, a
    number for a timestamp, a list for a machine, a non-finite score...)
    is dropped, and one note says how many. If every row is bad the answer
    is unusable: RemoteError, so callers fall back as for an offline hub.
    Text is cut at ``TEXT_MAX`` characters and at most ``max_rows`` rows
    are kept."""
    if isinstance(data, dict) and isinstance(data.get("rows"), list):
        if data.get("index_stale"):
            note("the hub is still indexing; the newest batches may be missing")
        data = data["rows"]
    if not isinstance(data, list):
        raise remote.RemoteError("unexpected answer")
    rows, bad, cut = [], 0, 0
    for item in data[:max_rows]:
        row = _checked(item)
        if row is None:
            bad += 1
            continue
        if len(row["text"]) > TEXT_MAX:
            row["text"] = row["text"][:TEXT_MAX]
            cut += 1
        rows.append(row)
    if data and not rows:
        raise remote.RemoteError(f"the hub sent {len(data[:max_rows])} malformed "
                                 "row(s) and nothing usable")
    if bad:
        note(f"left out {bad} malformed row(s) from the hub")
    if cut:
        note(f"cut {cut} hub row(s) to {TEXT_MAX} characters")
    if len(data) > max_rows:
        note(f"kept the first {max_rows} of {len(data)} rows from the hub")
    return rows


def _checked(item) -> dict | None:
    """``item`` as a row, with None removed from the fields that have a
    default (``_DEFAULTED``) so the caller's default applies, or None when a field has a type the CLI cannot use."""
    if not isinstance(item, dict) or not isinstance(item.get("text"), str):
        return None
    row = dict(item)
    for name in _STR_FIELDS:
        if name in row and row[name] is not None and not isinstance(row[name], str):
            return None
    for name in _NUM_FIELDS:
        value = row.get(name)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            number = float(value)   # an int past float range overflows
        except OverflowError:
            return None
        if not math.isfinite(number):
            return None
        row[name] = number
    if "sidechain" in row and row["sidechain"] is not None \
            and not isinstance(row["sidechain"], bool):
        return None
    if row.get("fact") is not None and not (
            isinstance(row["fact"], dict)
            and isinstance(row["fact"].get("subject"), str)):
        return None
    for name in _DEFAULTED:
        if name in row and row[name] is None:
            del row[name]
    return row
