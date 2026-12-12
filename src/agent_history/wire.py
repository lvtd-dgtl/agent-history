"""The ship wire format (FORMAT 1): one strict validator for uploaded batches.

A batch is JSONL, one transcript record per line, as `ship` writes it. Two
readers use this module:

- **Upload** (``validate_batch``): a hub gateway calls it on the raw body of
  a batch that arrived from a client *before writing anything*. Every line
  must pass or the whole batch is refused (`BatchError`, HTTP 422;
  `BatchTooLarge`, 413). The machine comes from the caller's identity (the
  token's ``machine_id``): a record that claims any other machine refuses
  the batch. Only transcript records pass: a legacy ``summary`` line (which
  the local inbox reader turns into a note), job headers and results, and
  records filed under the notes/facts/jobs agents are refused, so an upload
  can never create a note, a fact or a job.

  The rules are SessionHull's gateway rules (``gateway/records.py`` at
  111b055) exactly, so the gateway can import this module instead of
  keeping its own; ``tests/test_wire.py`` runs both on the same cases.

- **Legacy local** (``to_record``): the hub's inbox reader
  (``adapters/inbox.py``) keeps reading batches that are already in the
  inbox, from today's rsync shippers, exactly as before: lenient per line,
  machine from the directory name, a claimed machine ignored.

``origin``, ``cwd`` and ``session_id`` in an uploaded line are opaque strings
from the shipper (absolute, relative or with ``..``): they name places on
that machine. Ingest, the index and MCP only store, compare and print them;
nothing opens, stats or joins them as paths here (`store.orphaned_counts`
counts another machine's chunks without looking their origin up).
"""
from __future__ import annotations

import json
import re
import uuid

from . import sessions
from .adapters import Record, clean_agent_id, clean_agent_type, clean_session_ref

FORMAT = 1
MAX_BATCH_BYTES = 1024 * 1024
ROLES = frozenset({"user", "assistant", "system", "tool"})
DENIED_AGENTS = frozenset({"fact", "note", "job", "facts", "notes", "jobs"})
REQUIRED = ("agent", "session_id", "timestamp", "origin", "cwd", "text")
# agent-history's machine_id() output, also a safe directory name: no path
# separators, no leading/trailing dot or dash, so never "." or "..".
MACHINE = re.compile(r"[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,62}[A-Za-z0-9_])?")
# Link-alias kinds a shipper may send; `source` and `uid` are the hub's own.
SHIPPABLE_KINDS = frozenset(sessions.ALIAS_KINDS) - {"source", "uid"}


class BatchError(ValueError):
    """A batch (or one line of it) is not acceptable. ``line`` is 1-based;
    ``code`` is a short stable name for the rule a line broke (``role``,
    ``not_transcript``, ...), which ``ship`` records as ``invalid:<code>``."""

    status = 422

    def __init__(self, reason: str, line: int | None = None,
                 code: str | None = None) -> None:
        self.reason = reason
        self.line = line
        self.code = code
        super().__init__(f"line {line}: {reason}" if line else reason)


class BatchTooLarge(BatchError):
    status = 413


def check_machine(name: object) -> str:
    """``name`` if it is a valid machine id (and so a safe directory name)."""
    if not isinstance(name, str) or not MACHINE.fullmatch(name):
        raise BatchError(f"invalid machine id {name!r}", code="machine")
    return name


def _distinct(pairs: list) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise BatchError("duplicate JSON key", code="json")
    return fields


def _no_constant(value: str):
    raise BatchError(f"non-finite number {value}", code="json")


def check_line(line: str | bytes, machine: str, *, number: int | None = None) -> dict:
    """One strictly valid upload line as a dict, or BatchError."""
    try:
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        row = json.loads(line, object_pairs_hook=_distinct, parse_constant=_no_constant)
    except BatchError as exc:
        raise BatchError(exc.reason, number, exc.code) from None
    except (ValueError, RecursionError) as exc:
        raise BatchError(f"not JSON ({type(exc).__name__})", number, "json") from None
    return check_row(row, machine, number=number)


def check_row(row: object, machine: str | None, *, number: int | None = None) -> dict:
    """The rules for one parsed line: ``row`` if it is valid, else BatchError
    with a ``code``. ``machine`` None skips the machine check, and only the
    shipper may pass it: at queue time the machine is its own, and the hub
    checks the claim against the token anyway. A hub always passes one."""
    def bad(reason: str, code: str) -> BatchError:
        return BatchError(reason, number, code)

    if not isinstance(row, dict):
        raise bad("not a JSON object", "not_object")
    if type(row.get("v")) is not int or row["v"] != FORMAT:
        raise bad("v must be the integer 1", "v")
    if machine is not None and row.get("machine") != machine:
        raise bad("machine does not match the uploader's identity", "machine")
    if row.get("role") not in ROLES:
        raise bad("role must be user, assistant, system or tool", "role")
    for key in REQUIRED:
        if not isinstance(row.get(key), str):
            raise bad(f"{key} must be a string", key)
    for key in ("agent", "text"):
        if not row[key].strip():
            raise bad("agent and text must not be blank", key)
    if row["agent"] in DENIED_AGENTS:
        raise bad(f"agent {row['agent']!r} is not a transcript", "not_transcript")
    if any("\x1f" in row[k] for k in ("agent", "session_id", "origin")):
        raise bad("control character \\x1f in an id field", "separator")
    for key in ("agent_id", "agent_type", "fork_of"):
        if key in row and not isinstance(row[key], str):
            raise bad(f"{key} must be a string", key)
    if type(row.get("sidechain", False)) is not bool:
        raise bad("sidechain must be a boolean", "sidechain")
    if "session_uid" in row and not sessions.valid_uid(row["session_uid"]):
        raise bad("session_uid must be a canonical lowercase UUID", "session_uid")
    aliases = row.get("aliases", [])
    if not isinstance(aliases, list) or not all(
            isinstance(pair, list) and len(pair) == 2
            and all(isinstance(x, str) for x in pair) for pair in aliases):
        raise bad("aliases must be a list of [kind, value] string pairs", "aliases")
    try:  # lone surrogates and numbers JSON cannot carry back out
        json.dumps(row, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, RecursionError):
        raise bad("not encodable as strict UTF-8 JSON", "encoding") from None
    return row


def validate_batch(body: bytes, machine: str) -> list[dict]:
    """Every line of an uploaded batch, validated; BatchError (or
    BatchTooLarge) for the first line that is not, and then nothing of the
    batch may be written. ``machine`` is the uploader's authenticated id."""
    if len(body) > MAX_BATCH_BYTES:
        raise BatchTooLarge(f"batch is {len(body)} bytes; the limit is {MAX_BATCH_BYTES}",
                            code="too_big")
    check_machine(machine)
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        raise BatchError("batch is not UTF-8", code="json") from None
    # At most one trailing newline: a blank line anywhere is refused.
    lines = text.removesuffix("\n").split("\n")
    return [check_line(line, machine, number=n) for n, line in enumerate(lines, 1)]


def parse_batch(body: bytes, machine: str) -> list[Record]:
    """``validate_batch`` and then the Records the indexer would read."""
    return [to_record(row, machine) for row in validate_batch(body, machine)]


def aliases(raw: object) -> tuple[tuple[str, str], ...]:
    """Well-formed link aliases only. ``source`` and ``uid`` are never taken
    from a shipper: the hub derives the first and decides the second."""
    if not isinstance(raw, list):
        return ()
    out = []
    for item in raw[:16]:
        if (isinstance(item, list) and len(item) == 2
                and item[0] in SHIPPABLE_KINDS
                and isinstance(item[1], str) and 0 < len(item[1]) <= 200):
            out.append((item[0], item[1]))
    return tuple(out)


def to_record(data: dict, machine: str) -> Record | None:
    """The Record a FORMAT 1 line yields for ``machine`` (the directory's or
    the token's, never the line's own claim), or None when the line carries
    no transcript text. Lenient: odd optional fields are dropped, not fatal
    (legacy batches already in an inbox are read this way)."""
    if not isinstance(data, dict) or data.get("v") != FORMAT:
        return None
    text = data.get("text")
    if not isinstance(text, str) or not text.strip():
        return None

    def field(name: str) -> str:
        value = data.get(name)
        return value if isinstance(value, str) else ""

    # Session identity is optional: older shippers send neither field, and
    # the indexer derives the uid itself.
    uid = data.get("session_uid")
    fork_of = clean_session_ref(data.get("fork_of"))
    if fork_of == field("session_id"):
        fork_of = None  # a session cannot be a fork of itself
    return Record(
        agent=field("agent") or "unknown",
        origin=field("origin"),
        session_id=field("session_id"),
        cwd=field("cwd"),
        timestamp=field("timestamp"),
        role=field("role") or "unknown",
        text=text,
        machine=machine,
        session_uid=uid if sessions.valid_uid(uid) else None,
        aliases=aliases(data.get("aliases")),
        agent_id=clean_agent_id(data.get("agent_id")),
        agent_type=clean_agent_type(data.get("agent_type")),
        sidechain=data.get("sidechain") is True,
        fork_of=fork_of,
    )
