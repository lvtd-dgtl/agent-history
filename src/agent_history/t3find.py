"""`t3-find`: search all history from a T3 Code terminal.

Two searches run side by side and are merged:

- agent-history's own hybrid search, in-process (local index, the hub, or
  both, exactly as `search` decides), over every agent and machine;
- a keyword match over T3 Code's thread store (``statev2.sqlite``): thread
  titles and finished user and assistant messages.

A semantic hit is a T3 thread when it is one: a T3-adapter chunk carries the
thread id as its session (origin ``db:...#t3code:...``), and a Claude Code
chunk's session id is what T3 recorded for the thread (the ``resume`` value in
``provider_session_runtime.resume_cursor_json``, or the provider thread's
``nativeThreadRef.nativeId``). Everything else is "other history".

The lists are fused by reciprocal rank, one row per thread or session, and
printed in two groups, each row with the command that opens it.

T3 is live and its SQLite store has one writer, so the store is opened
read-only (``mode=ro``, with a busy timeout), only named columns of the thread
tables are read, and no transaction is held: each query is one statement.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import config, embed, profiles, remote, search, store, timeaxis
from .adapters._sqlite import open_readonly

RRF_K = 60  # the same constant search.fuse uses
SNIPPET_CHARS = 220
KEYWORD_SCAN = 2000  # newest candidate messages read per query
BUSY_TIMEOUT_MS = 2000
PROMPT = "search history> "


@dataclass
class T3Store:
    """What t3-find needs from T3's store, read in one short pass."""
    threads: dict[str, dict] = field(default_factory=dict)   # id -> info
    sessions: dict[str, str] = field(default_factory=dict)   # native id -> thread


# ---------------------------------------------------------------- T3 store

def t3_dbs() -> list[Path]:
    """T3's thread stores, found the way the T3 adapter finds them."""
    return [p for p in config.t3_state_dbs() if p.is_file()]


def _tables(db: sqlite3.Connection) -> set[str]:
    return {name for (name,) in db.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'")}


def load_store(db: sqlite3.Connection) -> T3Store:
    """Threads (title, project, last activity) and the session-to-thread map."""
    tables = _tables(db)
    out = T3Store()
    projects: dict[str, tuple[str, str]] = {}
    if "projection_projects" in tables:
        for pid, title, root in db.execute(
                "SELECT project_id, title, workspace_root FROM projection_projects"):
            projects[pid] = (title or "", root or "")
    if "orchestration_v2_projection_threads" in tables:
        for tid, pid, title, updated, archived in db.execute(
                "SELECT thread_id, project_id, title, updated_at, archived_at "
                "FROM orchestration_v2_projection_threads WHERE deleted_at IS NULL"):
            ptitle, root = projects.get(pid, ("", ""))
            out.threads[tid] = {"thread_id": tid, "title": title or "",
                                "project": ptitle, "cwd": root,
                                "last_activity": updated or "",
                                "archived": bool(archived)}
    if "orchestration_v2_projection_provider_threads" in tables:
        for tid, payload in db.execute(
                "SELECT thread_id, payload_json FROM "
                "orchestration_v2_projection_provider_threads"):
            native = _json_path(payload, "nativeThreadRef", "nativeId")
            if native:
                out.sessions.setdefault(native, tid)
    if "provider_session_runtime" in tables:
        for tid, cursor in db.execute(
                "SELECT thread_id, resume_cursor_json FROM provider_session_runtime"):
            resume = _json_path(cursor, "resume")
            if resume:
                out.sessions[resume] = tid
    return out


def _json_path(raw, *keys) -> str | None:
    try:
        value = json.loads(raw) if raw else None
    except (TypeError, ValueError):
        return None
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value if isinstance(value, str) and value else None


def _terms(query: str) -> list[str]:
    return [t for t in query.lower().split() if t]


def _snippet(text: str, query: str, width: int = SNIPPET_CHARS) -> str:
    """A one-line excerpt around the first place the query (or a term) appears."""
    flat = " ".join(text.split())
    low = flat.lower()
    at = low.find(query.lower().strip())
    if at < 0:
        hits = [low.find(t) for t in _terms(query) if low.find(t) >= 0]
        at = min(hits) if hits else 0
    start = max(0, at - width // 3)
    piece = flat[start:start + width]
    return ("..." if start else "") + piece + ("..." if start + width < len(flat) else "")


def keyword_threads(db: sqlite3.Connection, t3: T3Store, query: str,
                    *, limit: int = 20) -> list[dict]:
    """T3 threads whose title or messages contain every query term.

    Ranked by: phrase in the title, every term in the title, messages with
    the phrase, messages with every term, then the newest match.
    """
    terms = _terms(query)
    if not terms:
        return []
    phrase = " ".join(terms)
    scores: dict[str, dict] = {}

    def entry(tid: str) -> dict:
        return scores.setdefault(tid, {"thread_id": tid, "title_phrase": 0,
                                       "title_terms": 0, "phrase": 0, "terms": 0,
                                       "latest": "", "snippet": ""})

    for tid, info in t3.threads.items():
        title = info["title"].lower()
        if all(t in title for t in terms):
            e = entry(tid)
            e["title_terms"] = 1
            e["title_phrase"] = int(phrase in title)

    if "orchestration_v2_projection_messages" in _tables(db):
        # LIKE narrows in SQLite (ASCII case-insensitive); the real check is
        # on the message text, so JSON keys never count as a match.
        where = " AND ".join("payload_json LIKE ? ESCAPE '\\'" for _ in terms)
        rows = db.execute(
            "SELECT thread_id, created_at, payload_json FROM "
            "orchestration_v2_projection_messages WHERE streaming = 0 AND "
            f"role IN ('user', 'assistant') AND {where} "
            "ORDER BY created_at DESC LIMIT ?",
            (*(f"%{_like(t)}%" for t in terms), KEYWORD_SCAN))
        for tid, created, payload in rows:
            if tid not in t3.threads:
                continue  # deleted thread
            text = _json_path(payload, "text") or ""
            low = " ".join(text.lower().split())
            if not all(t in low for t in terms):
                continue
            e = entry(tid)
            e["terms"] += 1
            e["phrase"] += int(phrase in low)
            if not e["latest"] or (phrase in low and not e.get("_snip_phrase")):
                e["snippet"] = _snippet(text, query)
                e["_snip_phrase"] = phrase in low
            e["latest"] = max(e["latest"], created or "")

    ranked = sorted(scores.values(), key=lambda e: (
        e["latest"] or t3.threads[e["thread_id"]]["last_activity"]), reverse=True)
    ranked.sort(key=lambda e: (e["title_phrase"], e["title_terms"],
                               e["phrase"] > 0, e["phrase"], e["terms"]),
                reverse=True)
    out = []
    for e in ranked[:limit]:
        e.pop("_snip_phrase", None)
        if not e["snippet"]:
            e["snippet"] = t3.threads[e["thread_id"]]["title"]
        out.append(e)
    return out


def _like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def read_t3(query: str, *, limit: int = 20) -> tuple[T3Store, list[dict]]:
    """Read every T3 store once: the thread map and this query's keyword hits.
    A store that cannot be read is skipped quietly; search still works."""
    merged = T3Store()
    hits: list[dict] = []
    for path in t3_dbs():
        with open_readonly(path) as db:
            if db is None:
                continue
            try:
                db.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
                db.execute("PRAGMA query_only = 1")
                t3 = load_store(db)
                found = keyword_threads(db, t3, query, limit=limit)
            except sqlite3.Error as exc:
                print(f"note: T3 store {path} unreadable ({exc})", file=sys.stderr)
                continue
        merged.threads.update(t3.threads)
        for native, tid in t3.sessions.items():
            merged.sessions.setdefault(native, tid)
        hits += found
    return merged, hits


# ---------------------------------------------------------------- mapping

def thread_of(hit: dict, t3: T3Store) -> str | None:
    """The T3 thread a semantic hit belongs to, or None ("other history")."""
    origin = hit.get("file") or ""
    session = hit.get("session_id") or ""
    if origin.startswith("db:") and "#t3code:" in origin and session:
        return session  # the T3 adapter files chunks under the thread id
    return t3.sessions.get(session)


def _other_key(hit: dict) -> tuple:
    return ("other", hit.get("tenant") or "", hit.get("machine") or "",
            hit.get("session_uid") or hit.get("session_id") or hit.get("file") or "")


def fuse(semantic: list[dict], keyword: list[dict], t3: T3Store) -> list[dict]:
    """Reciprocal-rank fusion of both lists, one row per thread or session.

    Each list is first collapsed to its best hit per key, so a session with
    many matching chunks counts once per list. A row's score is the sum of
    1/(RRF_K + rank) over the lists it appears in.
    """
    rows: dict[tuple, dict] = {}

    def add(key: tuple, rank: int, make) -> None:
        row = rows.get(key)
        if row is None:
            row = rows[key] = make()
            row["score"] = 0.0
            row["sources"] = []
        row["score"] += 1.0 / (RRF_K + rank)

    seen: set[tuple] = set()
    rank = 0
    for hit in semantic:
        if hit.get("role") == "fact":
            continue  # curated facts are not conversations to open
        tid = thread_of(hit, t3)
        key = ("t3", tid) if tid else _other_key(hit)
        if key in seen:
            continue
        seen.add(key)
        if tid:
            add(key, rank, lambda tid=tid: _t3_row(tid, t3))
            row = rows[key]
            row["snippet"] = row.get("snippet") or _flat(hit.get("text"))
        else:
            add(key, rank, lambda hit=hit: _other_row(hit))
        rows[key]["sources"].append("semantic")
        rank += 1

    for rank, hit in enumerate(keyword):
        key = ("t3", hit["thread_id"])
        add(key, rank, lambda hit=hit: _t3_row(hit["thread_id"], t3))
        row = rows[key]
        row["sources"].append("keyword")
        # A keyword excerpt shows the words asked for; prefer it.
        row["snippet"] = hit["snippet"] or row.get("snippet") or ""

    ordered = sorted(rows.values(), key=lambda r: r.get("when") or "", reverse=True)
    ordered.sort(key=lambda r: -round(r["score"], search.SCORE_TIE_DECIMALS))
    for row in ordered:
        row["score"] = round(row["score"], 5)
    return ordered


def _flat(text) -> str:
    return " ".join(str(text or "").split())[:SNIPPET_CHARS]


def _t3_row(tid: str, t3: T3Store) -> dict:
    info = t3.threads.get(tid) or {"thread_id": tid, "title": "", "project": "",
                                   "cwd": "", "last_activity": "", "archived": False}
    return {"kind": "t3", **info, "when": info.get("last_activity") or "",
            "snippet": "", "open": open_thread_command(tid)}


def _other_row(hit: dict) -> dict:
    session = hit.get("session_id") or hit.get("file") or ""
    return {"kind": "other", "agent": hit.get("agent") or "?",
            "profile": hit.get("profile"),
            "machine": hit.get("machine") or config.machine_id(),
            "tenant": hit.get("tenant"), "cwd": hit.get("cwd") or "",
            "session_id": session, "timestamp": hit.get("timestamp") or "",
            "when": hit.get("timestamp") or "", "role": hit.get("role"),
            "file": hit.get("file") or "", "snippet": _flat(hit.get("text")),
            "open": show_command(session, hit.get("timestamp"), hit.get("tenant"))}


# ---------------------------------------------------------------- commands

def t3_binary() -> str:
    """The `t3` command: on PATH, else the version the running server uses."""
    if shutil.which("t3"):
        return "t3"
    home = Path(os.environ.get("T3CODE_HOME") or Path.home() / ".t3").expanduser()
    try:
        runtime = json.loads((home / "userdata/server-runtime.json").read_text())
        candidate = home / "runtime/versions" / str(runtime["serverVersion"]) / "t3"
        if candidate.is_file():
            return str(candidate)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return "t3"


_T3 = None


def open_thread_command(tid: str) -> str:
    global _T3
    if _T3 is None:
        _T3 = t3_binary()
    return f"{_quote(_T3)} thread show {_quote(tid)}"


def show_command(session: str, timestamp: str | None, tenant: str | None) -> str:
    out = f"agent-history show {_quote(session)}"
    if timestamp:
        out += f" --around {_quote(timestamp)}"
    if tenant:
        out += f" --tenant {_quote(tenant)}"
    return out


def _quote(text: str) -> str:
    import shlex
    return shlex.quote(text)


# ---------------------------------------------------------------- search

def semantic_hits(query: str, *, k: int, where: str | None) -> list[dict]:
    """agent-history's hybrid search, deciding local / hub / both as `search`
    does. A failure on this side is one note: the T3 keyword side still runs."""
    side = search._side(where, None)
    if side is None:
        return []
    options = dict(k=k, cwd=None, agent=None, machine=None, exclude_machine=None,
                   mode="hybrid", sort="relevance", window=timeaxis.Window(),
                   recency=None, roles=None, exclude_agent=None,
                   subagents="include", min_chars=0, per_session=None)
    try:
        if side == "hub":
            return search._hub_results(query, full=False, tenant=None, **options)
        results = search.search_rows(query, **options)
        if side == "both":
            results = search._merge_hub(query, results, full=False, **options)
        return results
    except (store.StoreError, embed.EmbedError, remote.RemoteError) as exc:
        print(f"note: history search unavailable ({exc}); T3 threads only",
              file=sys.stderr)
        return []


def find(query: str, *, k: int = 20, where: str | None = None) -> dict:
    """The merged result for one query, grouped. The T3 store is read on a
    second thread while the history search (often an ssh round trip to the
    hub) runs, so the wait is the slower of the two, not their sum."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as pool:
        t3_side = pool.submit(read_t3, query, limit=k)
        semantic = semantic_hits(query, k=k, where=where)
        t3, keyword = t3_side.result()
    rows = fuse(semantic, keyword, t3)
    return {"query": query,
            "t3_threads": [r for r in rows if r["kind"] == "t3"],
            "other_history": [r for r in rows if r["kind"] == "other"]}


def render(result: dict) -> None:
    threads, other = result["t3_threads"], result["other_history"]
    if not threads and not other:
        print("(no matches)")
        return
    print(f"T3 threads ({len(threads)})")
    for n, row in enumerate(threads, 1):
        title = row["title"] or "(untitled)"
        where = row["project"] or row["cwd"] or "?"
        when = timeaxis.local(row["last_activity"], 16) if row["last_activity"] else "?"
        print(f"  {n}. {title}  [{where}]  {when}")
        if row.get("snippet"):
            print(f"     {row['snippet']}")
        print(f"     {row['thread_id']}")
        print(f"     open: {row['open']}")
    print()
    print(f"Other history ({len(other)})")
    for n, row in enumerate(other, 1):
        when = timeaxis.local(row["timestamp"], 16) if row["timestamp"] else "?"
        agent = row["agent"] + profiles.tag(row.get("profile"))
        print(f"  {n}. {agent}  @{row['machine']}  {row['cwd'] or '?'}  {when}")
        if row.get("snippet"):
            print(f"     {row['snippet']}")
        print(f"     open: {row['open']}")
    print()


def run(query: str | None, *, k: int = 20, as_json: bool = False,
        where: str | None = None, ask=input) -> int:
    """One search when given a query; otherwise prompt, search, and prompt
    again until an empty line or end of input."""
    def once(text: str) -> None:
        result = find(text, k=k, where=where)
        if as_json:
            print(json.dumps(result, indent=2))
        else:
            render(result)

    if query and query.strip():
        once(query.strip())
        return 0
    while True:
        try:
            text = ask(PROMPT)
        except EOFError:
            print()
            return 0
        if not text.strip():
            return 0
        once(text.strip())
