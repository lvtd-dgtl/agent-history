"""Leads: where to look in history, never what it says.

`agent-history leads "<query>"` (and the `history_leads` MCP tool) answers with
up to ten pointers to past sessions. An excerpt handed to an agent tends to be
taken as fact, so a lead carries no passage: a date, who spoke, where, at most
80 characters to recognise the hit by, and the command that opens it.

Only what search already returns is used, so a hub needs nothing new: one
relevance-ranked pool is fetched and the leads are chosen from it (``_choose``),
one per session, user statements first.

The bar: leads read only the index and facts the same caller can search, and
show no text of a hit that a search by that caller could not. Of a hit's text
there is one ``snippet`` and no more; it has the standard redaction
(redact.py) and masks a few explicit credential forms on top. That is not a
promise that no secret passes: one that looks like a word cannot be told from
one. Flags name a lead, a session or a fact, never the values that were
compared. Every other field is checked for its shape or not printed: a hit's
metadata is as much stored data as its text.

What a hub's rows cannot say is said in the output rather than guessed: see
``HEADER`` on who "user" is, and ``_opening`` on where a command lands.
"""
from __future__ import annotations

import contextlib
import datetime
import io
import json
import re
import shlex
import sqlite3
import sys
import time
import unicodedata

from . import (config, embed, facts, inject, redact, remote, search, sessions, show,
               stitch, store, supersede, textproc, timeaxis)
from .adapters import claude_code, codex, gemini_cli, openclaw

DEFAULT_K = 5
MAX_K = 10
SNIPPET_CHARS = 80
SUBAGENT_MODES = ("exclude", "include")

# Candidates per search. The cap keeps one long session from filling the pool;
# above 1 because hits dropped below (see ``_usable``) count towards it.
POOL = 40
POOL_PER_SESSION = 3

SPEAKERS = ("user", "assistant")

HEADER = textproc.LEADS_HEADER

# Harness text and command output that reached a transcript as a message: what
# the adapters skip today (older chunks predate some of it), and `!` output.
_TOOL_OUTPUT = (*claude_code.SKIP_PREFIXES, *codex.SKIP_PREFIXES,
                *openclaw.SKIP_PREFIXES, *gemini_cli.SKIP_PREFIXES,
                "<bash-input>", "<bash-stdout>", "<bash-stderr>")
_TOOL_TAG = re.compile(
    r"<(/?)(?:bash-(?:input|stdout|stderr)|local-command-[\w-]+|command-[\w-]+"
    r"|task-notification|system-reminder)>")

# Chunks indexed before subagent labels existed are known by their path only.
_SUBAGENT_ORIGIN = re.compile(r"[\\/]subagents[\\/]")

# The line T3 Code puts above a message one agent sends to another; it lands as
# "user". Only the whole line counts: a person may well write about it.
_AGENT_ENVELOPE = re.compile(
    r'\[T3 Code: the agent in T3 thread "[\w:-]{1,200}"'
    r'(?: on linked environment "[\w:-]{1,200}")? sent this message, not the user\.\]'
    r'[ \t]*(?:\n|\Z)')

WITHHELD = "(snippet withheld)"
VALUE_WITHHELD = "(value withheld)"
NAME_WITHHELD = "(name withheld)"
UNKNOWN = "unknown"
NO_COMMAND = "no command: its session, timestamp or tenant is not in the expected form"
NOT_FOUND = "no command: its session does not show the hit"


# ------------------------------------------------------------------ text

def _one_line(text) -> str:
    """Whitespace runs as one space; control and format characters gone, so
    stored text cannot drive a terminal or break the layout."""
    kept = (c if c.isspace() or unicodedata.category(c) not in ("Cc", "Cf", "Cs")
            else "" for c in str(text or ""))
    return " ".join("".join(kept).split())


# Credential forms that say what they are, whatever the value looks like. The
# index-time patterns (redact.py) want a value that looks like a secret too.
# New token shapes belong there, where search and shipping gain as well.
_EXPLICIT = (
    re.compile(r"\bahmcp_[A-Za-z0-9_-]{20,}"),  # mcp_auth.new_token
    # --password X, --db-token=X: the rest of the line, however X is quoted
    re.compile(r"(?i)(?<![\w-])--(?:[\w-]*-)?(?:password|passwd|passphrase|token|secret"
               r"|api-?key)(?:=|[ \t]+)(?P<secret>[^\n]+)"),
    # password: the rest of the line, since it can be of several words, or in
    # YAML the line after "|"
    re.compile(r"(?i)(?:password|passwd|passphrase|pwd)[\"']?\s*[:=]\s*"
               r"(?:[|>][+-]?[ \t]*\n\s*)?(?P<secret>[^\n]+)"),
    re.compile(r"(?i)\bpin[\"']?\s*[:=]\s*[\"']?(?P<secret>\d+)"),
    # scheme://user:password@host, also with no user: all up to the last @
    re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://(?P<secret>\S*:\S*)@"),
    re.compile(r"(?i)\bauthorization[\"']?\s*[:=]\s*[\"']?(?:basic|bearer)\s+"
               r"(?P<secret>[^\s\"',]+)"),
)


def _secret_spans(text: str) -> list[redact.Span]:
    """Everything in ``text`` a snippet must not show, merged and sorted."""
    found = redact.spans(text)
    for pattern in _EXPLICIT:
        for match in pattern.finditer(text):
            group = "secret" if "secret" in pattern.groupindex else 0
            found.append((*match.span(group), "value"))
    out: list[redact.Span] = []
    for start, end, kind in sorted(found):
        if out and start < out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end), out[-1][2])
        else:
            out.append((start, end, kind))
    return out


def _mask(text: str) -> str:
    return redact.apply(text, _secret_spans(text))


_CLOSING_QUOTE = re.compile(r"""[^"']*[^\s"'(\[{=:]["'](?=[\s,;.:)\]}]|\Z)""")


def _may_open_inside_a_secret(flat: str) -> bool:
    """Whether text that may continue an unseen message could begin with a
    value whose label stayed behind: with a label put back, the standard
    redaction masks its first word (a plain capitalised one aside, since
    sentences start with those); or it is a shorter mix of letters and
    digits, which may be the end of a value; or a quotation closes that never
    opened. A value that is an ordinary word shows no such sign."""
    label = "password="
    first = flat.split(" ", 1)[0]
    word = first.strip(".,:;!?()*_#\"'`")
    return bool(flat.startswith("[REDACTED:")  # the next word may belong to it
                or word != word.capitalize() and redact.spans(label + word)
                or len(word) >= 4 and any(c.isdigit() for c in word)
                and any(c.isalpha() for c in word)
                or _CLOSING_QUOTE.match(flat[:200]))


def snippet(text: str, before: str | None = "") -> str:
    """At most SNIPPET_CHARS characters of ``text`` on one line, or WITHHELD.

    ``before`` is what precedes ``text`` in its message: a label there
    ("password=") is what gives away a value here. None when that is not
    known. Secrets go before the cut, since half a token no longer looks like
    one, and again once line breaks are gone.
    """
    context = before or ""
    window = redact.apply(text or "", _secret_spans(context + (text or "")), len(context))
    flat = _mask(_one_line(window))
    if before is None and _may_open_inside_a_secret(flat):
        return WITHHELD
    return flat if len(flat) <= SNIPPET_CHARS else flat[:SNIPPET_CHARS - 1].rstrip() + "…"


# -------------------------------------------------------------- metadata

PATH_CHARS = 120
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,39}")
# A POSIX, home, drive or UNC path; or where chats without a directory are
# filed (claude.ai and its projects, a Hermes profile).
_PROJECT = re.compile(r"(?:/|~(?:/|\Z)|[A-Za-z]:[\\/]|\\\\|claude\.ai(?:/|\Z)"
                      r"|\.hermes[\w.-]*\Z).*")
_TIMESTAMP = re.compile(r"(\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d)?)(?:\.\d{1,9})?"
                        r"(?:Z|[+-](?:[01]\d|2[0-3]):?[0-5]\d)?")


def _name(value) -> str:
    """An agent or machine name, if it is shaped like one."""
    ok = isinstance(value, str) and _NAME.fullmatch(value) and _mask(value) == value
    return value if ok else UNKNOWN


def _project(hit: dict) -> str:
    """The hit's project directory, if it is shaped like one and is not the
    hit's text under another name."""
    value, text = hit.get("cwd"), _one_line(hit.get("text"))
    if not (isinstance(value, str) and _one_line(value) == value and _PROJECT.fullmatch(value)):
        return UNKNOWN
    if (text and text in value) or any(
            " " in part and len(part) >= textproc.MIN_CHARS and part in text
            for part in re.split(r"[\\/]", value)):
        return UNKNOWN
    path = _mask(value)
    return path if len(path) <= PATH_CHARS else path[:PATH_CHARS - 1] + "…"


def _session(hit: dict) -> str | None:
    """The id that opens the hit's session: the uid every indexed chunk has,
    or a source id that is a UUID itself. Any other id could be anything."""
    return next((value for value in (hit.get("session_uid"), hit.get("session_id"))
                 if sessions.valid_uid(value)), None)


def _timestamp(hit: dict) -> str | None:
    """The stored timestamp: "" when there is none, None when it is malformed
    or no real date and time."""
    value = hit.get("timestamp") or ""
    shaped = isinstance(value, str) and _TIMESTAMP.fullmatch(value)
    try:
        return value if value == "" or (
            shaped and datetime.datetime.fromisoformat(shaped[1])) else None
    except ValueError:
        return None


def _day(timestamp: str | None) -> datetime.date | None:
    """The local day of a timestamp; None when it has none that can be told,
    which includes dates at the edge of the calendar."""
    try:
        return datetime.date.fromtimestamp(timeaxis.instant(timestamp))
    except (ValueError, OverflowError, OSError):
        return None


def _date(timestamp: str | None) -> str:
    day = _day(timestamp)
    return day.isoformat() if day else "unknown"


def age(timestamp: str | None, now: float | None = None) -> str:
    """"3 days ago", counted in local calendar days to agree with the date."""
    day = _day(timestamp)
    if day is None:
        return "unknown"
    days = (datetime.date.fromtimestamp(time.time() if now is None else now) - day).days
    if days <= 0:
        return "today"
    for size, unit in ((365, "year"), (30, "month"), (7, "week")):
        if days >= 2 * size:
            return f"{days // size} {unit}s ago"
    return "1 day ago" if days == 1 else f"{days} days ago"


# ------------------------------------------------------------ candidates

def _options(subagents: str) -> dict:
    return dict(k=POOL, per_session=POOL_PER_SESSION, subagents=subagents)


def local_pool(query: str, *, subagents: str = "exclude",
               cwd: str | None = None) -> list[dict]:
    """Candidates from this machine's index, best first, each marked
    ``local``; facts in force in ``cwd`` lead. Facts are asked for here and
    not through search, which keeps the best three of any scope."""
    try:
        found = [facts.as_hit(fact) for _score, fact in facts.matching(query, cwd=cwd)]
    except Exception:  # noqa: BLE001 - a broken facts file must not break leads
        found = []
    said = io.StringIO()
    try:
        with contextlib.redirect_stderr(said):
            rows = search.search_rows(query, include_facts=False, roles=list(SPEAKERS),
                                      **_options(subagents))
    except store.StoreError:
        if found and not config.db_path().exists():
            return found  # facts live beside the index and need none
        raise
    if "embedding unavailable" in said.getvalue():
        # Search's own note quotes the endpoint's error; this one does not.
        print("note: embedding unavailable; full-text results only", file=sys.stderr)
    return found + _with_records([{**row, "local": True} for row in rows])


def _with_records(hits: list[dict]) -> list[dict]:
    """Add what the index knows about the message each local hit is cut from:
    ``before``, the text preceding it, and ``tool``, whether the message is
    tool output. Neither shows in a chunk from the middle of a long message."""
    if not hits:
        return hits
    origins, times = ({hit[name] for hit in hits} for name in ("file", "timestamp"))
    db = store.open_for_read(check_model=False)
    try:
        rows = db.execute(
            f"SELECT {stitch.COLUMNS} FROM chunks "
            f"WHERE origin IN ({','.join('?' * len(origins))}) "
            f"AND timestamp IN ({','.join('?' * len(times))}) ORDER BY id",
            (*origins, *times)).fetchall()
    finally:
        db.close()
    known = {}
    for record in stitch.stitch(stitch.Chunk(*row) for row in rows):
        tool = record.head_anchored and record.text.lstrip().startswith(_TOOL_OUTPUT)
        for chunk, (_id, start, _end) in zip(record.chunks, record.spans):
            before = record.text[:start] if start or record.head_anchored else None
            known[chunk.origin, chunk.session_id, chunk.timestamp, chunk.role,
                  chunk.text] = {"before": before, "tool": tool or (
                      start > 0 and record.text.lstrip().startswith(_TOOL_OUTPUT))}
    return [{**hit, **known.get((hit["file"], hit["session_id"], hit["timestamp"],
                                 hit["role"], hit["text"]), {})} for hit in hits]


def _well_typed(row: dict) -> bool:
    """Whether a hub row holds text, or nothing, where text belongs."""
    fact = row.get("fact")
    return (isinstance(row.get("text"), str)
            and all(isinstance(row.get(name), str | None) for name in (
                "machine", "tenant", "agent", "session_id", "session_uid", "cwd",
                "timestamp", "file", "role"))
            and (not isinstance(fact, dict) or isinstance(fact.get("scope"), str | None)))


def _hub_pool(query: str, *, subagents: str, exclude_machine=None) -> list[dict]:
    """Candidates from the hub, each marked ``hub``. Whole chunks are asked
    for: a preview could cut a secret short of being recognised. Its facts
    (at most three, of any scope) come in the same answer. A row with anything
    but text in a text field is skipped; RemoteError covers an answer that is
    not in the shape of search results at all."""
    try:
        rows = search._hub_results(
            query, agent=None, sort="relevance", mode="hybrid", cwd=None, machine=None,
            exclude_machine=exclude_machine, full=True,
            roles=[*SPEAKERS, facts.ROLE], **_options(subagents))
        return [{**row, **{name: str(row.get(name) or "") for name in
                           ("file", "session_id", "cwd", "timestamp", "role", "text")},
                 "hub": True, "local": False, "before": None, "tool": False}
                for row in rows if _well_typed(row)]
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise remote.RemoteError("malformed answer") from exc


# Fixed wording: the exceptions behind these can quote a URL with a password
# in it, or whatever a remote command printed.
HUB_ERROR = "the hub could not be searched; check AGENT_HISTORY_REMOTE and the ssh connection"


def local_error() -> str:
    if not config.db_path().exists():
        return "no index on this machine; run: agent-history index"
    return "the local index could not be searched; run: agent-history doctor"


def _pool(query: str, subagents: str, cwd: str | None = None) -> list[dict] | None:
    """Candidates from wherever `search` would look; None when that failed
    and the error is printed."""
    side = search._side(None, None)
    local: list[dict] = []
    if side != "hub":
        try:
            local = local_pool(query, subagents=subagents, cwd=cwd)
        except (store.StoreError, embed.EmbedError, sqlite3.Error):
            print(f"error: {local_error()}", file=sys.stderr)
            return None
        if side == "local":
            return local
    try:
        hub = _hub_pool(query, subagents=subagents, exclude_machine=(
            [config.machine_id()] if side == "both" else None))
    except remote.RemoteError:
        if side == "hub":
            print(f"error: {HUB_ERROR}", file=sys.stderr)
            return None
        print(f"warning: {HUB_ERROR}; showing local leads only", file=sys.stderr)
        return local
    if side == "hub":
        return hub
    return search.fuse([local, hub], sort="relevance", k=POOL,
                       per_session=POOL_PER_SESSION)


def _linked(hits: list[dict]) -> list[dict]:
    """The hits, with ``before`` and ``tool`` filled in from one another where
    the index did not say: a hub sends no word on where in a message a chunk
    sits, but two chunks of one message share its timestamp, and neighbours
    share the text they overlap by."""
    n = textproc.CHUNK_OVERLAP
    messages: dict[tuple, list[dict]] = {}
    for hit in hits:
        if hit.get("before") is None and hit.get("timestamp"):
            messages.setdefault(tuple(hit.get(name) for name in (
                "tenant", "machine", "file", "session_id", "timestamp", "role")), []).append(hit)
    found: dict[int, dict] = {}
    for parts in messages.values():
        tool = any(_opens_as_tool_output(part["text"]) for part in parts)
        for part in parts:
            previous = next((p for p in parts if p is not part and len(part["text"]) > n
                             and p["text"][-n:] == part["text"][:n]), None)
            found[id(part)] = {
                "tool": tool or bool(part.get("tool")), "crowded": len(parts) > 1,
                "before": previous["text"][:-n] if previous else None}
    return [{**hit, **found.get(id(hit), {})} for hit in hits]


def _opens_as_tool_output(text: str) -> bool:
    """Whether the text starts as tool output, or closes one it never opened:
    the end of an output too long for one chunk."""
    tag = _TOOL_TAG.search(text)
    return text.lstrip().startswith(_TOOL_OUTPUT) or bool(tag and tag.group(1))


def _before(hit: dict) -> str | None:
    """The text before the hit in its message, or None when that is unknown.
    The last chunk of a split message is always longer than the overlap, so a
    shorter text is a whole message."""
    if hit.get("before") is None and len(hit.get("text") or "") <= textproc.CHUNK_OVERLAP:
        return ""
    return hit.get("before")


def _is_subagent(hit: dict) -> bool:
    message = ((hit.get("before") or "") + (hit.get("text") or "")).lstrip()
    return bool(hit.get("sidechain") or hit.get("agent_id")
                or _SUBAGENT_ORIGIN.search(hit.get("file") or "")
                or (hit.get("role") == "user" and _AGENT_ENVELOPE.match(message)))


def _usable(hit: dict, subagents: str) -> bool:
    text = (hit.get("text") or "").lstrip()
    return (hit.get("role") in SPEAKERS
            and not hit.get("tool")
            and not text.startswith(_TOOL_OUTPUT)
            and not (_before(hit) is None and _opens_as_tool_output(text))
            and not textproc.is_injection(text)
            # The start of leads JSON that an older indexer took in and cut.
            and not textproc.opens_leads_json(text)
            and (subagents == "include" or not _is_subagent(hit)))


def _names(hit: dict) -> set:
    """What the hit's session is known by. Machine and tenant are left out:
    a copy of a session elsewhere is still the same session."""
    names = {hit.get("session_uid"), (hit.get("agent"), hit.get("session_id"))
             if hit.get("session_id") else None} - {None, ""}
    return names or {hit.get("file") or ""}


def _best_per_session(hits: list[dict], k: int) -> list[dict]:
    seen: set = set()
    out = []
    for hit in hits:
        names = _names(hit)
        if not names & seen:
            out.append(hit)
        seen |= names
    return out[:k]


def _speaker(hit: dict) -> str:
    # A subagent's "user" is the agent that briefed it.
    return "user" if hit.get("role") == "user" and not _is_subagent(hit) else "agent"


def _choose(hits: list[dict], k: int) -> list[dict]:
    """``k`` hits of different sessions: user statements first, each group in
    relevance order. Up to half the places are held for user statements.
    Agents write most of a transcript, so by relevance alone what the user
    said is often crowded out; with every place it would crowd out the rest."""
    said = _best_per_session([h for h in hits if _speaker(h) == "user"], (k + 1) // 2)
    picked = {id(hit) for hit in _best_per_session(said + hits, k)}
    chosen = [hit for hit in hits if id(hit) in picked]
    return sorted(chosen, key=lambda hit: _speaker(hit) != "user")


# --------------------------------------------------------------- pointers

def _hub_flags(hit: dict) -> list[str] | None:
    """What makes a command read the index the hit came from; None for a
    tenant that is not a tenant name."""
    tenant = hit.get("tenant")
    if tenant:
        ok = isinstance(tenant, str) and "\n" not in tenant and config.valid_tenant(tenant)
        return ["--tenant", tenant] if ok else None
    return ["--hub"] if hit.get("hub") else []


SHOW_LIMIT = 40  # what `show` prints unless told otherwise
HUB_LIMIT = 200  # what a note says to try for a hub hit that may be out of view


def _limit_that_opens(hit: dict, session: str, when: str, first: int,
                      cap: int | None) -> int | None:
    """The first limit, from ``first`` up, at which `show` includes this local
    hit; None when it never does. ``cap`` is tried before going past it."""
    limits = [first, *(n for n in (SHOW_LIMIT, cap or 0, 100) if n > first)]
    while True:
        limit = limits.pop(0)
        rows = show.rows_for(session, around=when or None, limit=limit)
        if any((row["timestamp"] or "", row["text"]) == (when, hit["text"]) for row in rows):
            return limit
        if len(rows) < limit:  # that was the whole session
            return None
        limits = limits or [2 * limit]


def _opening(hit: dict, first: int = SHOW_LIMIT,
             cap: int | None = None) -> tuple[str | None, str | None]:
    """(command that opens the session at this hit, note on where it lands).

    `show` centres on the first chunk with the timestamp, so a hit far into a
    long message can fall outside, and without a timestamp it shows the end.
    A local hit is looked up the way the command would, and the command gets
    the limit that shows it. ``first`` and ``cap`` are the default and largest
    limit of the caller's own reader (history_show has a cap). A hub is not
    asked again: the note says what may miss, as far as its rows tell.
    """
    session, when, flags = _session(hit), _timestamp(hit), _hub_flags(hit)
    if session is None or when is None or flags is None:
        return None, NO_COMMAND
    command = ["agent-history", "show", session, *(["--around", when] if when else []), *flags]
    if hit.get("local"):
        limit = _limit_that_opens(hit, session, when, first, cap)
        if limit is None:
            return None, NOT_FOUND
        note = (f"history_show returns at most {cap} messages and would not include the "
                "hit; the command does" if cap and limit > cap else None)
        return shlex.join(command + (["--limit", str(limit)] if limit != first else [])), note
    why = ("undated" if not when else "part of a long message"
           if hit.get("crowded") or len(hit["text"]) >= textproc.MAX_CHUNK_CHARS else None)
    return shlex.join(command), why and (
        f"{why}: may not include the hit; try --limit {HUB_LIMIT} or higher")


# Words that make a fact's value a credential whatever it looks like.
_SECRET_WORDS = frozenset(
    "password passwd passphrase passcode pass pwd token secret credential cred key "
    "apikey access auth authorization bearer cookie otp pin seed private login".split())
_SECRET_PARTS = ("password", "passwd", "passphrase", "token", "secret", "credential",
                 "apikey", "authkey", "accesskey", "privatekey")


def _secret_bearing(label: str) -> bool:
    words = re.findall(r"[a-z0-9]+", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", label).lower())
    return any(word in _SECRET_WORDS or word.removesuffix("s") in _SECRET_WORDS
               or any(part in word for part in _SECRET_PARTS) for word in words)


FACT_NAME_CHARS = 40


def _fact_name(name: str) -> str:
    """A fact's subject or predicate as stored, if it is short, on one line and
    holds nothing to mask."""
    return name if len(name) <= FACT_NAME_CHARS and snippet(name) == name else NAME_WITHHELD


def _fact_pointer(fact: dict) -> dict:
    names = fact["subject"], fact["predicate"]
    subject, predicate = map(_fact_name, names)
    secret = any(map(_secret_bearing, names))
    flags = _hub_flags(fact)
    # The command repeats both names, so it exists only if they are shown.
    clean = (flags is not None and (subject, predicate) == names
             and not any(name.startswith("-") for name in names))
    return {
        "subject": subject,
        "predicate": predicate,
        # Its names are the value's label: "authkey: x" is a secret, "x" may not be.
        "value": VALUE_WITHHELD if secret else snippet(fact["value"], " ".join(names) + ": "),
        "since": _date(fact.get("valid_from")),
        "show": (shlex.join(["agent-history", "fact", "get", *names, *flags])
                 if clean else None),
    }


def _facts_in_force(query: str, pool: list[dict], cwd: str | None) -> list[dict]:
    """The pool's curated facts that hold in ``cwd``. A hub returns every
    scope; one that applies only elsewhere is not in force here."""
    found = [{**hit["fact"], "machine": hit.get("machine"), "tenant": hit.get("tenant"),
              "hub": hit.get("hub")}
             for hit in pool if hit.get("role") == facts.ROLE and isinstance(hit.get("fact"), dict)
             and all(isinstance(hit["fact"].get(name), str) for name in
                     ("fact_id", "subject", "predicate", "value", "valid_from"))]
    return [fact for _score, fact in facts.matching(query, cwd=cwd, facts=found)]


def _superseded(leads: list[dict], opened: list[tuple], hits: list[dict],
                current: list[dict]) -> list[dict | None]:
    """For each lead, what a newer statement replaces it with, by reference.
    The whole pool is compared, so the newer one need not be a lead itself. A
    lead is named only when it is that statement and its command lands on it;
    otherwise the session and timestamp of the statement are."""
    everything = [facts.as_hit(fact) for fact in current] + hits
    position = {id(hit): i for i, hit in enumerate(everything)}
    annotated = supersede.annotate(everything)
    out: list[dict | None] = []
    for lead in leads:
        hint = annotated[position[id(lead)]].get("superseded_hint")
        if not hint:
            out.append(None)
            continue
        index = hint["by_rank"] - 1
        newer = everything[index]
        session = _session(newer)
        flag = {"by": "session", "ref": session, "date": _date(newer.get("timestamp")),
                "around": (_timestamp(newer) or None) if session else None}
        if index < len(current):
            fact = _fact_pointer(current[index])
            flag.update(by="fact", ref=snippet(f"{fact['subject']} · {fact['predicate']}"),
                        around=None)
        for number, (other, (command, note)) in enumerate(zip(leads, opened), 1):
            if other is newer and command and not note:
                flag.update(by="lead", ref=number, around=None)
        out.append(flag)
    return out


def build(query: str, pool: list[dict], *, k: int = DEFAULT_K, cwd: str | None = None,
          subagents: str = "exclude", now: float | None = None,
          show_limits: tuple[int, int | None] = (SHOW_LIMIT, None)) -> dict:
    """The answer for one query, from relevance-ranked search results. The
    same dict is what ``--json`` prints and the MCP tool returns.
    ``show_limits``: default and largest limit of what the caller reads with."""
    k = max(1, min(int(k), MAX_K))
    current = _facts_in_force(query, pool, cwd)
    hits = [hit for hit in _linked(pool) if _usable(hit, subagents)]
    chosen = _choose(hits, k)
    opened = [_opening(hit, *show_limits) for hit in chosen]
    leads = []
    for hit, (command, note), newer in zip(chosen, opened,
                                           _superseded(chosen, opened, hits, current)):
        project = _project(hit)
        leads.append({
            "date": _date(hit.get("timestamp")),
            "age": age(hit.get("timestamp"), now),
            "speaker": _speaker(hit),
            "agent": _name(hit.get("agent")),
            "machine": _name(hit.get("machine")),
            "project": project,
            "snippet": snippet(hit.get("text") or "", _before(hit)),
            "flags": {
                "superseded": newer,
                "other_project": bool(cwd and project != UNKNOWN
                                      and not inject._same_scope(hit["cwd"], cwd)),
            },
            "show": command,
            "note": note,
        })
    # The header stays first: the loop guard reads the start of a text.
    return {"header": HEADER, "facts": [_fact_pointer(f) for f in current], "leads": leads}


# ---------------------------------------------------------------- command

def render(answer: dict) -> str:
    lines = [answer["header"], ""]
    for fact in answer["facts"]:
        lines += [f"fact in force: {fact['subject']} · {fact['predicate']}: "
                  f"{fact['value']}  (since {fact['since']})",
                  f"   {fact['show'] or '(no command: its name is withheld or no name)'}", ""]
    for number, lead in enumerate(answer["leads"], 1):
        lines += [f"{number}. {lead['date']} ({lead['age']})  "
                  f"{lead['speaker']} ({lead['agent']})  "
                  f"@{lead['machine']}  {lead['project']}",
                  f"   {lead['snippet']}"]
        flags = _flag_words(lead["flags"])
        if flags:
            lines.append(f"   flags: {'; '.join(flags)}")
        if lead["show"] and lead["note"]:
            lines.append(f"   note: {lead['note']}")
        lines += [f"   {lead['show'] or '(' + lead['note'] + ')'}", ""]
    if not answer["leads"]:
        lines += ["(no leads)", ""]
    return "\n".join(lines).rstrip()


def _flag_words(flags: dict) -> list[str]:
    out = []
    newer = flags["superseded"]
    if newer:
        name = {"lead": f"lead {newer['ref']}", "fact": f"the fact {newer['ref']}",
                "session": (f"session {newer['ref']} at {newer['around'] or 'an unknown time'}"
                            if newer["ref"] else "a newer statement")}[newer["by"]]
        out.append(f"possibly superseded by {name} ({newer['date']})")
    if flags["other_project"]:
        out.append("different project")
    return out


def run(query: str, *, k: int = DEFAULT_K, cwd: str | None = None,
        subagents: str = "exclude", as_json: bool = False) -> int:
    """``cwd`` decides which facts apply and what "different project" is judged
    against; it does not narrow the search for leads."""
    if not query.strip():
        print("error: query is empty", file=sys.stderr)
        return 1
    pool = _pool(query, subagents, cwd)
    if pool is None:
        return 1
    try:
        answer = build(query, pool, k=k, cwd=cwd, subagents=subagents)
    except (store.StoreError, sqlite3.Error):  # looking up where a command lands
        print(f"error: {local_error()}", file=sys.stderr)
        return 1
    print(json.dumps(answer, indent=2) if as_json else render(answer))
    return 0
