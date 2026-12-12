"""`agent-history mcp` — the hub's history as MCP tools.

Three tools, for MCP clients such as claude.ai (through an MCP router):

- ``history_recall`` (read): ranked search, the same ``search.search_rows`` the
  CLI uses, with bounded output.
- ``history_show`` (read): the conversation around a hit, the same
  ``show.rows_for`` the CLI uses.
- ``history_record`` (write, append-only): a structured summary of a chat
  (title, decisions, findings, links). It is redacted with ``redact.redact``
  and written into the hub inbox as a normal shipped batch, so it is indexed
  and embedded exactly like every other Record. There is no update or delete
  tool, and the write path only ever creates new files.

Every call is authorised by a bearer token (``mcp_auth``): a token carries
``read`` and/or ``write`` scope and names exactly one tenant index. The tenant
comes from the token, never from the request.

The SDK (``pip install 'agent-history[mcp]'``) is imported only by
``build_server`` and ``serve``; the tool logic below does not need it.
"""
from __future__ import annotations

import contextlib
import datetime
import ipaddress
import json
import os
import re
import sys
import threading
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from . import config, embed, facts, redact, search, sessions, show, store, supersede
from . import notes as notes_store
from . import timeaxis
from .mcp_auth import Identity, RateLimiter, TokenStore, bearer

SURFACE = "claude-ai-chat"
RECORD_ROLE = "summary"
INBOX_FORMAT = 1

DEFAULT_K = 8
MAX_K = 20
MAX_QUERY_CHARS = 1000
EXCERPT_CHARS = 700
DEFAULT_SHOW_LIMIT = 20
MAX_SHOW_LIMIT = 50
SHOW_TEXT_CHARS = 1500

MAX_TITLE = 200
MAX_SUMMARY = 8000
MAX_ITEMS = 30
MAX_ITEM_CHARS = 1000
MAX_URL = 500
MAX_PROJECT = 200

TOOL_SCOPE = {"history_recall": "read", "history_show": "read",
              "history_record": "write", "history_note": "write",
              "history_fact": "write", "history_fact_get": "read"}
NOTES_OPTIONS = ("exclude", "include", "only")

# What `initialize` tells a client. A caller that holds write scope gets the
# full text, exactly as before scopes shaped it; a read-only caller is told
# nothing about tools it cannot use.
INSTRUCTIONS = (
    "Search and add to the user's history of AI conversations (Claude Code, "
    "claude.ai, other agents, every machine). Use history_recall when past "
    "context would help, history_show to read around a hit, and history_record "
    "to save decisions, findings and links at milestones and when a chat wraps "
    "up. history_note adds a session note (a summary with a link to its "
    "source), kept apart from transcripts. Records and notes are append-only "
    "and secrets are redacted before storage. history_fact keeps the current "
    "value of a thing (a host, a default, where something lives) with its "
    "history; history_fact_get reads it, and history_recall shows matching "
    "facts first. Hits a newer hit appears to replace carry a warning."
)
READ_INSTRUCTIONS = (
    "Search the user's history of AI conversations (Claude Code, claude.ai, "
    "other agents, every machine). This connection is read-only. Use "
    "history_recall when past context would help and history_show to read "
    "around a hit. history_fact_get reads curated facts (the current value of "
    "a host, a default, where something lives), and history_recall shows "
    "matching facts first. Hits a newer hit appears to replace carry a warning."
)
NO_TOOLS_INSTRUCTIONS = "This token opens no history tools."


def instructions_for(identity: Identity | None) -> str:
    scopes = identity.scopes if identity else frozenset()
    if "write" in scopes:
        return INSTRUCTIONS
    if "read" in scopes:
        return READ_INSTRUCTIONS
    return NO_TOOLS_INSTRUCTIONS

_CHAT_URL = re.compile(
    r"^https://claude\.ai/(?:chat|project/[0-9a-f-]+/chat)/([0-9a-f]{8}-[0-9a-f]{4}-"
    r"[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})(?:[/?#].*)?$")
_INBOX_MACHINE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# config.tenant_home() points the process environment at one tenant's index,
# and tools run in worker threads, so index access is serialised. One person's
# chat traffic does not need more.
_INDEX_LOCK = threading.Lock()


class ToolFailure(Exception):
    """A refusal or bad input, reported to the caller as a tool error."""


# ------------------------------------------------------------------ helpers

@contextlib.contextmanager
def _tenant_index(tenant: str | None):
    """Hold the index lock with the data home pointed at ``tenant``. stdout
    is diverted so nothing a library prints can corrupt a stdio session."""
    with _INDEX_LOCK, contextlib.redirect_stdout(sys.stderr):
        if tenant is None:
            yield
        else:
            with config.tenant_home(tenant):
                yield


def _clip(text: str, limit: int) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit].rstrip() + " …"


def _session_of(row: dict) -> str:
    """The id to hand back for ``history_show``: the immutable session uid
    where the index has one, else the agent's session id."""
    return row.get("session_uid") or row.get("session_id") or ""


def _resolve(session: str) -> str | None:
    """Map any session id or alias to the immutable uid, when the store
    supports it (``store.resolve_session``); None otherwise."""
    resolver = getattr(store, "resolve_session", None)
    if resolver is None:
        return None
    db = store.open_for_read(check_model=False)
    try:
        return resolver(db, session)
    finally:
        db.close()


def _claude_ids(uids: set[str]) -> dict[str, list[str]]:
    """uid -> the real Claude Code session uuids linked to it (``claude``
    aliases, set by job shippers). Empty when the index has none."""
    out: dict[str, list[str]] = {}
    uids = {u for u in uids if u}
    if not uids or not config.db_path().exists():
        return out
    try:
        db = store.open_for_read(check_model=False)
    except store.StoreError:
        return out
    try:
        for uid in uids:
            found = [v for k, v in sessions.links_of(db, uid) if k == "claude"]
            if found:
                out[uid] = found
    except Exception:  # noqa: BLE001 - an index without session tables
        return {}
    finally:
        db.close()
    return out


def _record_as_hit(note: dict) -> dict:
    """A history_record note in the result shape records had in the
    transcript index."""
    return {"timestamp": note.get("created_at") or "", "agent": SURFACE,
            "machine": note.get("machine") or "", "project": note.get("project") or "",
            "session": note.get("record_session") or "",
            "session_id": note.get("record_session") or "", "role": RECORD_ROLE,
            "score": note.get("score"), "distance": None,
            "excerpt": _clip(note.get("text") or note.get("excerpt") or "", EXCERPT_CHARS)}


def _merge_records(results: list[dict], records: list[dict]) -> list[dict]:
    """Interleave transcript hits and record notes by rank (each list scores
    1/(60+rank), transcripts first on a tie), dropping a record that is still
    in the transcript index too. The caller keeps facts out of it (they
    lead, above the k others, as in search), cuts to k and numbers the ranks."""
    if not records:
        return results
    seen = {(r["session_id"], r["excerpt"][:120]) for r in results}
    scored = [(1.0 / (60 + i), 0, i, r) for i, r in enumerate(results)]
    for i, note in enumerate(records):
        hit = _record_as_hit(note)
        if (hit["session_id"], hit["excerpt"][:120]) in seen:
            continue
        scored.append((1.0 / (60 + i), 1, i, hit))
    scored.sort(key=lambda t: (-t[0], t[1], t[2]))
    return [hit for _, _, _, hit in scored]


def _record_hits(query: str, *, k: int, mode: str, cwd: str | None,
                 machine: str | None, window, per_session: int | None,
                 min_chars: int) -> list[dict]:
    """history_record notes for a recall: the best k that pass ``min_chars``
    and the per-session cap. Those two drop records after the search, so
    when they remove some, ask again deeper — as transcripts are — until k
    pass or the records run out."""
    want = k
    while True:
        found = notes_store.search(query, k=want, mode=mode, records=True, cwd=cwd,
                                   machine=machine, window=window)
        kept = found
        if min_chars:
            kept = [note for note in kept
                    if len(note.get("text") or note.get("excerpt") or "") >= min_chars]
        if per_session:
            kept = _cap_sessions(kept, per_session, lambda note: note.get("record_session"))
        if len(kept) >= k or len(found) < want or want >= _RECORDS_MAX:
            return kept[:k]
        want = min(want * 4, _RECORDS_MAX)


_RECORDS_MAX = 1024  # records asked for at most, however narrow the filters


def _cap_sessions(hits: list[dict], n: int, session) -> list[dict]:
    """At most ``n`` hits per conversation, in order. A hit with no session
    of its own counts alone rather than sharing one empty key."""
    seen: Counter = Counter()
    kept = []
    for index, hit in enumerate(hits):
        key = session(hit) or ("", index)
        if seen[key] < n:
            seen[key] += 1
            kept.append(hit)
    return kept


def _require(identity: Identity | None, scope: str) -> Identity:
    if identity is None:
        raise ToolFailure("unauthorized")
    if not identity.can(scope):
        raise ToolFailure(f"this token does not have {scope} scope")
    return identity


# --------------------------------------------------------------------- read

def recall(identity: Identity | None, query: str, *, k: int = DEFAULT_K,
           agent: str | None = None, surface: str | None = None,
           cwd: str | None = None, machine: str | None = None,
           mode: str = "hybrid", sort: str = "relevance",
           notes: str = "exclude", since: str | None = None,
           until: str | None = None, recency: str | None = None,
           role: list[str] | None = None, exclude_agent: list[str] | None = None,
           subagents: str = "include", min_chars: int = 0,
           per_session: int | None = None) -> dict:
    identity = _require(identity, "read")
    if subagents not in store.SUBAGENT_MODES:
        raise ToolFailure(f"subagents must be one of {', '.join(store.SUBAGENT_MODES)}")
    if per_session is not None and int(per_session) < 1:
        raise ToolFailure("per_session must be at least 1")
    narrowing = dict(roles=role or None, exclude_agent=exclude_agent or None,
                     subagents=subagents, min_chars=max(0, int(min_chars or 0)),
                     per_session=int(per_session) if per_session else None)
    try:
        window, half_life = search.time_options(since or None, until or None,
                                                None, recency or None)
    except timeaxis.TimeError as exc:
        raise ToolFailure(str(exc)) from None
    if notes not in NOTES_OPTIONS:
        raise ToolFailure(f"notes must be one of {', '.join(NOTES_OPTIONS)}")
    query = (query or "").strip()
    if not query:
        raise ToolFailure("query is empty")
    if len(query) > MAX_QUERY_CHARS:
        raise ToolFailure(f"query is longer than {MAX_QUERY_CHARS} characters")
    if mode not in search.MODES:
        raise ToolFailure(f"mode must be one of {', '.join(search.MODES)}")
    if sort not in search.SORTS:
        raise ToolFailure(f"sort must be one of {', '.join(search.SORTS)}")
    if surface and agent and surface != agent:
        raise ToolFailure("agent and surface name the same field; pass one")
    k = max(1, min(int(k), MAX_K))

    note_hits: list[dict] = []
    record_hits: list[dict] = []
    # "a,b" is a list; "," or " " names no agent and narrows nothing.
    wanted = store.agent_set(agent or surface)
    with _tenant_index(identity.tenant):
        # history_record entries live in the notes store now (piece D). The
        # default recall still returns them, in the shape they always had —
        # unless a role or subagent filter rules a record out.
        records_fit = ((not role or RECORD_ROLE in search.make_filters(roles=role).roles)
                       and subagents != "only"
                       and SURFACE not in search.make_filters(
                           exclude_agent=exclude_agent).exclude_agents)
        if (notes == "exclude" and records_fit
                and (not wanted or SURFACE in wanted)):
            try:
                record_hits = _record_hits(query, k=k, mode=mode, cwd=cwd or None,
                                           machine=machine or None, window=window,
                                           per_session=narrowing["per_session"],
                                           min_chars=narrowing["min_chars"])
            except embed.EmbedError as exc:
                raise ToolFailure(f"embedding unavailable ({exc}); "
                                  "retry with mode='text'") from None
        if notes != "exclude":
            try:
                note_hits = notes_store.search(query, k=k, mode=mode, window=window)
            except embed.EmbedError as exc:
                raise ToolFailure(f"embedding unavailable ({exc}); "
                                  "retry with mode='text'") from None
        if notes == "only":
            rows: list[dict] = []
        elif not config.db_path().exists():
            # No transcript index for this tenant yet; curated facts still answer.
            rows = (search.search_rows(query, k=k, agent=facts.AGENT, window=window,
                                       cwd=cwd or None, machine=machine or None,
                                       **narrowing)
                    if (not wanted or facts.AGENT in wanted)
                    and sort == "relevance" else [])
        else:
            try:
                rows = search.search_rows(
                    query, k=k, cwd=cwd or None, agent=",".join(sorted(wanted)) or None,
                    machine=machine or None, mode=mode, sort=sort,
                    window=window, recency=half_life, **narrowing)
            except store.StoreError as exc:
                raise ToolFailure(str(exc)) from None
            except embed.EmbedError as exc:
                raise ToolFailure(f"embedding unavailable ({exc}); "
                                  "retry with mode='text'") from None
        # Facts ride above the k transcript hits (search_rows puts them first).
        shown = len([r for r in rows if r.get("role") == facts.ROLE]) + k
        rows = supersede.annotate(rows[:shown])
        claude = _claude_ids({row.get("session_uid") or "" for row in rows})

    results = []
    for rank, row in enumerate(rows, 1):
        extra = ({"claude_session_ids": claude[row["session_uid"]]}
                 if row.get("session_uid") in claude else {})
        results.append({
            "rank": rank,
            "timestamp": row.get("timestamp") or "",
            "agent": row.get("agent") or "",
            "machine": row.get("machine") or "",
            # Which Claude Code or Codex profile (account), e.g. "claude-org"
            # or "codex-boat"; a name read from the origin, never the path.
            "profile": row.get("profile") or "",
            "project": row.get("cwd") or "",
            "session": _session_of(row),
            "session_id": row.get("session_id") or "",
            "role": row.get("role") or "",
            "score": row.get("score"),
            "distance": row.get("distance"),
            "excerpt": _clip(row.get("text") or "", EXCERPT_CHARS),
            **({"sidechain": True, "agent_id": row.get("agent_id"),
                "agent_type": row.get("agent_type")}
               if row.get("sidechain") or row.get("agent_id") else {}),
            **({"recency": row["recency"]} if row.get("recency") is not None else {}),
            **({"fact": row["fact"]} if row.get("fact") else {}),
            **({"superseded_hint": row["superseded_hint"],
                "warning": supersede.describe(row["superseded_hint"])}
               if row.get("superseded_hint") else {}),
            **extra,
        })
    if notes == "exclude":
        # Facts lead, above the k other hits, as in search; records of a chat
        # share its session, so a per-session cap covers them too. Records are
        # capped before merging and the merged list after, then cut to k:
        # capping a cut list would leave it short with nothing to refill it.
        per = narrowing["per_session"]
        leading = [hit for hit in results if hit["role"] == facts.ROLE]
        merged = _merge_records([hit for hit in results if hit["role"] != facts.ROLE],
                                record_hits)
        if per:
            merged = _cap_sessions(merged, per,
                                   lambda hit: hit.get("session") or hit.get("session_id"))
        merged = [{**hit, "rank": rank}
                  for rank, hit in enumerate(leading + merged[:k], 1)]
        return {"query": query, "mode": mode, "count": len(merged),
                "results": merged}
    # Notes first (a note is a pointer to read), then transcript hits.
    for hit in results:
        hit["type"] = "transcript"
    merged = []
    for rank, hit in enumerate(note_hits + results, 1):
        merged.append({**hit, "rank": rank})
    return {"query": query, "mode": mode, "notes": notes, "count": len(merged),
            "results": merged}


def show_session(identity: Identity | None, session: str, *,
                 around: str | None = None, limit: int = DEFAULT_SHOW_LIMIT) -> dict:
    identity = _require(identity, "read")
    session = (session or "").strip()
    if not session or len(session) > 500:
        raise ToolFailure("session must be a session id as returned by history_recall")
    limit = max(1, min(int(limit), MAX_SHOW_LIMIT))

    with _tenant_index(identity.tenant):
        rows: list[dict] = []
        if config.db_path().exists():
            try:
                rows = show.rows_for(session, around=around, limit=limit)
                if not rows:
                    uid = _resolve(session)
                    if uid and uid != session:
                        rows = show.rows_for(uid, around=around, limit=limit)
            except store.StoreError as exc:
                raise ToolFailure(str(exc)) from None
        if not rows and session.startswith(f"{SURFACE}-"):
            # A chat's record trail, from the notes store (piece D).
            records = notes_store.records_for_session(session, limit=limit)
            if records:
                first = records[0]
                return {"session": session, "session_id": session, "agent": SURFACE,
                        "machine": first.get("machine") or "",
                        "project": first.get("project") or "",
                        "messages": [{"timestamp": r.get("created_at") or "",
                                      "role": RECORD_ROLE,
                                      "text": _clip(r.get("text") or "", SHOW_TEXT_CHARS)}
                                     for r in records]}
        claude = _claude_ids({rows[0].get("session_uid") or ""}) if rows else {}
    if not rows:
        raise ToolFailure(f"nothing indexed for session {session!r}")

    first = rows[0]
    extra = ({"claude_session_ids": claude[first["session_uid"]]}
             if first.get("session_uid") in claude else {})
    return {
        **extra,
        "session": _session_of(first) or session,
        "session_id": first.get("session_id") or "",
        "agent": first.get("agent") or "",
        "machine": first.get("machine") or "",
        "project": first.get("cwd") or "",
        "messages": [{"timestamp": r.get("timestamp") or "",
                      "role": r.get("role") or "",
                      "text": _clip(r.get("text") or "", SHOW_TEXT_CHARS)}
                     for r in rows],
    }


# -------------------------------------------------------------------- write

def _items(name: str, values: list[str] | None) -> list[str]:
    values = values or []
    if not isinstance(values, list):
        raise ToolFailure(f"{name} must be a list of strings")
    if len(values) > MAX_ITEMS:
        raise ToolFailure(f"{name}: at most {MAX_ITEMS} items")
    out = []
    for value in values:
        if not isinstance(value, str):
            raise ToolFailure(f"{name} must be a list of strings")
        value = value.strip()
        if len(value) > MAX_ITEM_CHARS:
            raise ToolFailure(f"{name}: each item at most {MAX_ITEM_CHARS} characters")
        if value:
            out.append(value)
    return out


def record_text(title: str, summary: str, decisions: list[str],
                findings: list[str], links: list[str], chat_url: str | None,
                project: str | None, record_id: str) -> str:
    """The searchable body of a chat record (before redaction)."""
    lines = [f"[claude.ai chat record] {title}"]
    if chat_url:
        lines.append(f"Chat: {chat_url}")
    if project:
        lines.append(f"Project: {project}")
    lines.append(f"Record: {record_id}")
    lines += ["", "Summary:", summary]
    for heading, items in (("Decisions", decisions), ("Findings", findings),
                           ("Links", links)):
        if items:
            lines += ["", f"{heading}:"] + [f"- {item}" for item in items]
    return "\n".join(lines)


def _inbox_dir(identity: Identity) -> Path:
    root = config.inbox_dir()
    if root is None:
        raise ToolFailure("this server has no inbox (AGENT_HISTORY_INBOX is not set)")
    if not _INBOX_MACHINE.match(identity.machine):
        raise ToolFailure("this token's machine name is not usable as an inbox directory")
    base = root
    if identity.tenant is not None:
        if not config.valid_tenant(identity.tenant):
            raise ToolFailure("invalid tenant")
        base = root / identity.tenant
    if not base.is_dir():
        # The hub's operator creates tenant inboxes; a missing one is a
        # configuration error, not something a client may create.
        raise ToolFailure("the inbox for this token's tenant does not exist on the hub")
    target = base / identity.machine
    if target.is_symlink():
        raise ToolFailure("refusing a symlinked inbox directory")
    target.mkdir(exist_ok=True)
    if not config.WINDOWS:
        target.chmod(0o700)
    return target


def _write_batch(directory: Path, line: str, record_id: str) -> Path:
    """Write one immutable batch file, the way ``ship`` does: a hidden
    ``.part`` file (the inbox reader skips dot-files) renamed into place.
    O_EXCL on a fresh name means an existing batch is never touched."""
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"{stamp}-{record_id}.jsonl"
    final = directory / name
    part = directory / f".{name}.part"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    with os.fdopen(os.open(part, flags, 0o600), "w", encoding="utf-8",
                   newline="\n") as fh:
        fh.write(line + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    if final.exists():  # a uuid collision; never overwrite
        part.unlink(missing_ok=True)
        raise ToolFailure("record id collision; retry")
    os.replace(part, final)
    return final


def record(identity: Identity | None, *, title: str, summary: str,
           decisions: list[str] | None = None, findings: list[str] | None = None,
           links: list[str] | None = None, chat_url: str | None = None,
           project: str | None = None, duet_channel_id: str | None = None,
           duet_message_id: str | None = None, session_id: str | None = None,
           session_machine: str | None = None, job_id: str | None = None) -> dict:
    """Save a chat record. Same name, arguments and answer as before, but the
    record is a note now (piece D): it goes to the notes inbox, never the
    transcript index. The optional Duet / Claude Code ids give it a real
    source link; without one its source is the record's own chat session."""
    identity = _require(identity, "write")
    title = (title or "").strip()
    summary = (summary or "").strip()
    if not title or len(title) > MAX_TITLE:
        raise ToolFailure(f"title is required, at most {MAX_TITLE} characters")
    if not summary or len(summary) > MAX_SUMMARY:
        raise ToolFailure(f"summary is required, at most {MAX_SUMMARY} characters")
    decisions = _items("decisions", decisions)
    findings = _items("findings", findings)
    links = _items("links", links)
    chat_url = (chat_url or "").strip() or None
    if chat_url and (len(chat_url) > MAX_URL or not chat_url.startswith("https://")):
        raise ToolFailure(f"chat_url must be an https URL of at most {MAX_URL} characters")
    project = (project or "").strip() or None
    if project and (len(project) > MAX_PROJECT or "\n" in project):
        raise ToolFailure(f"project must be one line of at most {MAX_PROJECT} characters")

    record_id = "rec-" + uuid.uuid4().hex[:20]
    match = _CHAT_URL.match(chat_url or "")
    # Every milestone of one chat shares a session, so history_show on it
    # returns the chat's whole record trail.
    legacy_session = f"{SURFACE}-{match.group(1) if match else record_id}"
    source = _record_source(identity, legacy_session, chat_url=chat_url,
                            duet_channel_id=duet_channel_id,
                            duet_message_id=duet_message_id, session_id=session_id,
                            session_machine=session_machine, job_id=job_id)
    counter: Counter = Counter()
    try:
        written = notes_store.build(
            title=title, summary=summary, decisions=decisions, findings=findings,
            links=links, source=source, author=f"mcp:{identity.name}",
            note_id=notes_store.record_note_id(record_id), counter=counter,
            record={"record_id": record_id, "session": legacy_session, "project": project,
                    "text": record_text(title, summary, decisions, findings, links,
                                        chat_url, project, record_id)})
    except notes_store.NoteError as exc:
        raise ToolFailure(str(exc)) from None
    directory = _inbox_dir(identity) / notes_store.NOTES_DIR
    if directory.is_symlink():
        raise ToolFailure("refusing a symlinked notes directory")
    try:
        notes_store.write_file(directory, written)
    except notes_store.NoteError as exc:
        raise ToolFailure(str(exc)) from None
    # Counted as before: what was redacted in the record's text and project.
    _, found = redact.redact(record_text(title, summary, decisions, findings, links,
                                         chat_url, project, record_id))
    found.update(redact.redact(project or "")[1])
    return {
        "record_id": record_id,
        "session": legacy_session,
        "timestamp": written["created_at"],
        "machine": identity.machine,
        "note_id": written["note_id"],
        "status": "queued: indexed on the hub's next run (about a minute)",
        "redacted": dict(Counter(found)),
    }


def _record_source(identity: Identity, legacy_session: str, *, chat_url, duet_channel_id,
                   duet_message_id, session_id, session_machine, job_id) -> dict:
    """The best source a history_record call gave: a claude.ai URL, the Duet
    channel + message ids, a Claude Code session, else the record's own chat
    session (which history_show serves from the notes store)."""
    for kwargs in ({"chat_url": chat_url},
                   {"duet_channel_id": duet_channel_id, "duet_message_id": duet_message_id},
                   {"session_id": session_id, "machine": session_machine, "job_id": job_id}):
        if not any(kwargs.values()):
            continue
        try:
            return notes_store.make_source(**kwargs)
        except notes_store.NoteError as exc:
            if "chat_url" not in kwargs:   # a bad Duet/Claude Code id is the caller's to fix
                raise ToolFailure(str(exc)) from None
    return notes_store.record_source(identity.machine, legacy_session)


def note(identity: Identity | None, *, title: str, summary: str,
         decisions: list[str] | None = None, findings: list[str] | None = None,
         links: list[str] | None = None, chat_url: str | None = None,
         duet_channel_id: str | None = None, duet_message_id: str | None = None,
         session_id: str | None = None, session_machine: str | None = None,
         job_id: str | None = None, span_start: str | None = None,
         span_end: str | None = None, corrects: str | None = None) -> dict:
    """Append a session note. It goes to the tenant's notes inbox (never the
    transcript inbox) and is indexed into notes.db, apart from transcripts."""
    identity = _require(identity, "write")
    counter: Counter = Counter()
    try:
        source = notes_store.make_source(
            chat_url=chat_url, duet_channel_id=duet_channel_id,
            duet_message_id=duet_message_id, session_id=session_id,
            machine=session_machine, job_id=job_id)
        written = notes_store.build(
            title=title, summary=summary, source=source, decisions=decisions,
            findings=findings, links=links, span_start=span_start,
            span_end=span_end, corrects=corrects, author=f"mcp:{identity.name}",
            counter=counter)
    except notes_store.NoteError as exc:
        raise ToolFailure(str(exc)) from None
    directory = _inbox_dir(identity) / notes_store.NOTES_DIR
    if directory.is_symlink():
        raise ToolFailure("refusing a symlinked notes directory")
    try:
        notes_store.write_file(directory, written)
    except notes_store.NoteError as exc:
        raise ToolFailure(str(exc)) from None
    return {
        "note_id": written["note_id"],
        "created_at": written["created_at"],
        "source": written["source"],
        "show": notes_store.show_target(written["source"], written["span"]),
        "status": "queued: indexed into the notes store on the hub's next run",
        "redacted": dict(counter),
    }


# -------------------------------------------------------------------- facts

def fact(identity: Identity | None, *, subject: str, predicate: str,
         value: str | None = None, retire: bool = False, since: str | None = None,
         source: str | None = None, scope: str | None = None) -> dict:
    """Record a curated fact (or retire one). Redacted, written to the
    tenant's facts inbox, and stored on the hub's next indexing run."""
    identity = _require(identity, "write")
    if retire and value is not None:
        raise ToolFailure("pass a value to set a fact, or retire=true, not both")
    if not retire and (value is None or not str(value).strip()):
        raise ToolFailure("value is required (or retire=true)")
    counter: Counter = Counter()
    try:
        built = facts.build(subject, predicate, None if retire else value, since=since,
                            source=source, scope=scope, author=f"mcp:{identity.name}")
    except facts.FactError as exc:
        raise ToolFailure(str(exc)) from None
    written = facts.redacted(built, counter)
    directory = _inbox_dir(identity) / facts.FACTS_DIR
    if directory.is_symlink():
        raise ToolFailure("refusing a symlinked facts directory")
    try:
        facts.write_file(directory, written)
    except facts.FactError as exc:
        raise ToolFailure(str(exc)) from None
    return {"fact_id": written["fact_id"], "subject": written["subject"],
            "predicate": written["predicate"], "value": written["value"],
            "valid_from": written["valid_from"],
            "status": "queued: stored on the hub's next indexing run",
            "redacted": dict(counter)}


def fact_get(identity: Identity | None, *, subject: str | None = None,
             predicate: str | None = None, as_of: str | None = None,
             history: bool = False) -> dict:
    """The value in force for a subject (or every fact in force), as of now
    or ``as_of``; ``history`` lists every value with the current one marked."""
    identity = _require(identity, "read")
    try:
        moment = timeaxis.parse_bound(as_of, end=True) if as_of else None
    except timeaxis.TimeError as exc:
        raise ToolFailure(str(exc)) from None
    with _tenant_index(identity.tenant):
        found = facts.rows(subject or None, predicate or None)
    def shape(row: dict) -> dict:
        return {k: row.get(k) for k in ("fact_id", "subject", "predicate", "value",
                                        "valid_from", "valid_to", "previous", "source",
                                        "scope", "machine", "current") if k in row}
    if history:
        rows = [shape(r) for r in facts.history(found, moment)]
    else:
        rows = [shape({**r, "current": True}) for r in facts.current(found, moment)]
    return {"count": len(rows), "as_of": timeaxis.iso(moment) if moment else None,
            "facts": rows}


# ---------------------------------------------------------------- MCP layer

def _dump(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False, indent=1)


class Gate:
    """Who is calling, and may they? Authentication, scope and rate limits in
    one place, shared by the HTTP front door, the tool listing and every
    tool call."""

    def __init__(self, tokens: TokenStore | None, fixed: Identity | None = None,
                 limiter: RateLimiter | None = None) -> None:
        self.tokens = tokens
        self.fixed = fixed  # stdio / in-process only: no headers to read
        self.limiter = limiter or RateLimiter()

    def from_headers(self, headers) -> Identity | None:
        if self.tokens is None or headers is None:
            return None
        value = headers.get("authorization") if hasattr(headers, "get") else None
        return self.tokens.authenticate(bearer(value))

    def identity(self, headers) -> Identity | None:
        """HTTP requests are judged by their header alone; the fixed identity
        applies only where the transport has no headers at all."""
        if headers is not None:
            return self.from_headers(headers)
        return self.fixed

    def authorize(self, identity: Identity | None, tool: str) -> Identity:
        """Raise ToolFailure unless ``identity`` may call ``tool`` now."""
        scope = TOOL_SCOPE.get(tool)
        if identity is None:
            raise ToolFailure("unauthorized")
        if scope is None or not identity.can(scope):
            raise ToolFailure(f"this token may not call {tool}")
        if not self.limiter.allow(identity.name, scope):
            raise ToolFailure("rate limit reached; try again in a minute")
        return identity

    async def middleware(self, ctx, call_next):
        """List only the tools this caller's token may use, and describe only
        those in the instructions. Calls are checked again inside each tool,
        so knowing a hidden name gets nothing."""
        method = getattr(ctx, "method", None)
        if method not in ("tools/list", "initialize", "server/discover"):
            return await call_next(ctx)
        identity = self.identity(_headers_of(ctx))
        result = await call_next(ctx)
        if method != "tools/list":
            if isinstance(result, dict) and "instructions" in result:
                result = {**result, "instructions": instructions_for(identity)}
            return result
        if isinstance(result, dict) and isinstance(result.get("tools"), list):
            allowed = identity.scopes if identity else frozenset()
            result = {**result, "tools": [
                t for t in result["tools"]
                if TOOL_SCOPE.get(t.get("name")) in allowed]}
        return result


def _headers_of(ctx) -> Any:
    request = getattr(ctx, "request", None)
    return getattr(request, "headers", None) if request is not None else None


# ------------------------------------------------------------------ serving

def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


_HOST_VALUE = re.compile(r"^[A-Za-z0-9.-]+(?::[0-9]{1,5})?$|^\[[0-9A-Fa-f:.]+\](?::[0-9]{1,5})?$")


def expected_host_setting(value: str | None = None) -> str | None:
    """The one public Host the server answers to behind a proxy
    (``--expected-host`` or ``AGENT_HISTORY_MCP_EXPECTED_HOST``), lowercased;
    None when unset. A value that is not a bare host[:port] is refused."""
    raw = value if value is not None else (config._env("AGENT_HISTORY_MCP_EXPECTED_HOST", "") or "")
    raw = raw.strip()
    if not raw:
        return None
    if not _HOST_VALUE.match(raw):
        raise ValueError(f"expected host {raw!r} must be a bare host or host:port")
    return raw.lower()


class HostGuard:
    """ASGI wrapper for a server reached through a proxy under one public name.

    The MCP SDK's DNS-rebinding check accepts only loopback Host values (it
    answers 421 to anything else). With an expected Host configured, a request
    must carry exactly one Host header equal to it and no Origin header at
    all (browsers send Origin; the router does not); it is then passed on
    with the loopback Host the SDK expects. Everything else is refused here,
    before the SDK or the token check sees it. ``/healthz`` is exempt.
    """

    def __init__(self, app, expected: str, *, loopback: str) -> None:
        self.app = app
        self.expected = expected.lower()
        self.loopback = loopback.encode("latin-1")

    async def __call__(self, scope, receive, send):
        if scope["type"] == "websocket":
            # No websocket route exists behind this guard; refuse rather
            # than pass an unchecked Host through if one is ever added.
            return await send({"type": "websocket.close", "code": 1008})
        if scope["type"] != "http" or scope.get("path") == "/healthz":
            return await self.app(scope, receive, send)
        headers = scope.get("headers", [])
        hosts = [v for k, v in headers if k.lower() == b"host"]
        if any(k.lower() == b"origin" for k, _ in headers):
            return await _plain(send, 403, b'{"error":"origin not allowed"}\n',
                                content_type=b"application/json")
        if len(hosts) != 1:
            return await _plain(send, 400, b'{"error":"exactly one Host header"}\n',
                                content_type=b"application/json")
        if hosts[0].decode("latin-1").strip().lower() != self.expected:
            return await _plain(send, 421, b'{"error":"misdirected request"}\n',
                                content_type=b"application/json")
        rewritten = [(k, v) for k, v in headers if k.lower() != b"host"]
        rewritten.append((b"host", self.loopback))
        await self.app({**scope, "headers": rewritten}, receive, send)


class BearerFrontDoor:
    """ASGI wrapper: no valid token, no MCP. ``/healthz`` answers without a
    token and says nothing but "ok"."""

    def __init__(self, app, gate: Gate) -> None:
        self.app = app
        self.gate = gate

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            if scope.get("path") == "/healthz":
                return await _plain(send, 200, b"ok\n")
            headers = {k.decode("latin-1").lower(): v.decode("latin-1")
                       for k, v in scope.get("headers", [])}
            identity = self.gate.from_headers(headers)
            if identity is None:
                return await _plain(send, 401, b'{"error":"unauthorized"}\n',
                                    content_type=b"application/json",
                                    extra=[(b"www-authenticate", b"Bearer")])
            if not identity.uses_mcp:
                # An ingest-only token is a real identity, but MCP is not its
                # route: refused here, before the SDK sees the request.
                return await _plain(send, 403, b'{"error":"forbidden"}\n',
                                    content_type=b"application/json")
        await self.app(scope, receive, send)


async def _plain(send, status: int, body: bytes, *,
                 content_type: bytes = b"text/plain",
                 extra: list | None = None) -> None:
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", content_type),
                            (b"content-length", str(len(body)).encode()),
                            *(extra or [])]})
    await send({"type": "http.response.body", "body": body})


def http_app(gate: Gate, *, host: str = "127.0.0.1", path: str = "/mcp",
             port: int = 8765, expected_host: str | None = None):
    """The ASGI app: bearer front door around a stateless, JSON-response
    Streamable HTTP endpoint (one request, one answer — simple to proxy).
    With ``expected_host``, a HostGuard sits in front of everything."""
    from .mcp_app import build_server

    server = build_server(gate)
    inner = server.streamable_http_app(streamable_http_path=path,
                                       stateless_http=True, json_response=True,
                                       host=host)
    app = BearerFrontDoor(inner, gate)
    if expected_host:
        app = HostGuard(app, expected_host, loopback=f"127.0.0.1:{port}")
    app.server = server  # tests drive its session manager directly
    return app


def _sdk_missing() -> int:
    print("error: the MCP server needs the optional dependency: "
          "uv tool install 'agent-history[mcp]' (or pip install "
          "'agent-history[mcp]')", file=sys.stderr)
    return 1


def serve(*, transport: str = "http", host: str = "127.0.0.1", port: int = 8765,
          allow_non_loopback: bool = False, expected_host: str | None = None) -> int:
    from .mcp_auth import TokenConfigError

    try:
        import mcp  # noqa: F401
    except ImportError:
        return _sdk_missing()
    try:
        tokens = TokenStore()
    except TokenConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    from .backup import pairing_blockers

    # A restore revives old pairings, so a hub (or anything serving over
    # HTTP) waits for an operator to re-pair. Local stdio use on a laptop is
    # one user's own data, so it only warns.
    blocked = pairing_blockers()
    if blocked:
        why = ("restored from a backup, so tokens and machine pairings must be "
               "re-issued or checked: " + "; ".join(blocked) + ". Then run "
               "`agent-history backup confirm-pairing` (with --tenant for a tenant).")
        if transport != "stdio" or config.hub_mode():
            print(f"error: {why}", file=sys.stderr)
            return 1
        print(f"warning: {why}", file=sys.stderr)

    if transport == "stdio":
        # No headers on stdio: the caller proves itself once, with a token in
        # the environment (never argv), checked against the same store.
        token = os.environ.get("AGENT_HISTORY_MCP_TOKEN", "").strip()
        identity = tokens.authenticate(token)
        if identity is None:
            print("error: stdio needs AGENT_HISTORY_MCP_TOKEN set to a valid token",
                  file=sys.stderr)
            return 1
        if not identity.uses_mcp:
            print("error: this token has no read or write scope, so no MCP tools",
                  file=sys.stderr)
            return 1
        from .mcp_app import build_server

        build_server(Gate(tokens, fixed=identity)).run("stdio")
        return 0

    if len(tokens) == 0:
        print(f"error: no tokens configured. Create one with "
              f"`agent-history mcp token add` (stored in {tokens.path})",
              file=sys.stderr)
        return 1
    if not _is_loopback(host) and not allow_non_loopback:
        print(f"error: refusing to bind {host}: this server is meant to sit on "
              "loopback behind the MCP router. Pass --allow-non-loopback only "
              "behind an authenticating, TLS-terminating proxy.", file=sys.stderr)
        return 1

    try:
        expected = expected_host_setting(expected_host)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    import uvicorn

    app = http_app(Gate(tokens), host=host, port=port, expected_host=expected)
    print(f"agent-history mcp: http://{host}:{port}/mcp "
          f"({len(tokens)} token(s) from {tokens.path})", file=sys.stderr)
    # No access log: request lines carry nothing secret, but there is no need
    # to keep a trail of every query on disk either.
    uvicorn.run(app, host=host, port=port, log_level="warning", access_log=False)
    return 0
