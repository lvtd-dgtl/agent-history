"""Leads: where to look in history, never what it says.

`agent-history leads "<query>"` (and the `history_leads` MCP tool) answers with
up to ten pointers to past sessions. An excerpt handed to an agent tends to be
taken as fact, so a lead carries no passage: a date, who spoke, where, at most
80 characters to recognise the hit by, and the command that opens it.

Only what search already returns is used, so a hub needs nothing new: one
relevance-ranked pool is fetched and the leads are chosen from it (``_choose``),
one per session, user statements first.

``snippet`` is the only way text of a hit reaches the output, and it shows
nothing it cannot make safe. Flags name a lead, a session or a fact, never the
values that were compared. Every other field is checked for its shape: a hit's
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

# Starts with a marker every released indexer and shipper already skips
# (textproc.INJECTION_MARKERS), so the loop guard holds on a hub that has not
# been upgraded.
HEADER = (
    f"{textproc.LEADS_MARKER} "
    "Open a session with its command and read it before relying on it. "
    "'user' means the user's side of a chat, which can include pasted or "
    "agent-written text."
)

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

# How T3 Code opens a message one agent sends another; it lands as "user".
_AGENT_BRIEF = re.compile(r"\[T3 Code: the agent in T3 thread "
                          r"|Act as the [\w -]{1,40} sub-agent for this task\b")


WITHHELD = "(snippet withheld)"
VALUE_WITHHELD = "(value withheld)"
_NAME_WITHHELD = "(withheld)"
NO_COMMAND = "no command: its session, timestamp or tenant is not in the expected form"


# ------------------------------------------------------------------ text

def _one_line(text) -> str:
    """Whitespace runs as one space; control and format characters gone, so
    stored text cannot drive a terminal or break the layout."""
    kept = (c if c.isspace() or unicodedata.category(c) not in ("Cc", "Cf", "Cs")
            else "" for c in str(text or ""))
    return " ".join("".join(kept).split())


# Secrets the index-time patterns (redact.py) leave alone. Those must keep
# prose searchable; a snippet can afford to lose a harmless word.
_LABEL = r"(?:password|passwd|passphrase|pwd|secret|token|credentials?|api[ _-]?key)"
_MORE_SECRETS = (
    re.compile(r"\bahmcp_[A-Za-z0-9_-]{8,}()"),                 # mcp_auth.new_token
    re.compile(r"(?i)" + _LABEL + r"[\w.-]*[\"']?\s*[:=]\s*(?P<q>[\"'])"
               r"(?P<secret>[^\n]+?)(?:(?P=q)|\n|\Z)"),          # quoted, spaces and all
    re.compile(r"(?i)\b" + _LABEL + r"\s+(?:is|was)\s+(?P<secret>\S+)"),
)
_RUN = re.compile(r"\[REDACTED:[a-z_]+\]|[^\s\"'`,;()\[\]{}<>|]{8,}")
_ISO_TIME = re.compile(r"\d{4}-\d\d-\d\dT[\d:.]+(?:Z|[+-][\d:]+)?")


def _token_like(run: str) -> bool:
    """Whether an unbroken run mixes characters the way a credential does and
    words, paths, versions and addresses mostly do not."""
    run = run.strip(".:!?*_#-=~")
    if len(run) < 8 or _ISO_TIME.fullmatch(run):
        return False
    lower, upper = any(c.islower() for c in run), any(c.isupper() for c in run)
    digit = any(c.isdigit() for c in run)
    if digit and lower and upper:
        return True
    if digit and (lower or upper) and re.search(r"[!#$%^&*+~?]", run):
        return True
    pieces = re.split(r"[-_/.:@=\\]+", run)
    mixed = [p for p in pieces if any(c.isdigit() for c in p) and any(c.isalpha() for c in p)]
    if len(run) >= 16 and (len(mixed) > 1 or any(len(p) >= 12 for p in mixed)):
        return True
    return any(len(p) >= 12 and p.isdigit()
               or len(p) >= 20 and p.lower() != p != p.upper() for p in pieces)


def _secret_spans(text: str) -> list[redact.Span]:
    """Everything in ``text`` a snippet must not show, merged and sorted."""
    found = redact.spans(text)
    for pattern in _MORE_SECRETS:
        for match in pattern.finditer(text):
            group = "secret" if "secret" in pattern.groupindex else 0
            if not match.group(group).startswith("[REDACTED:"):
                found.append((*match.span(group), "value"))
    found += [(*match.span(), "value") for match in _RUN.finditer(text)
              if not match.group().startswith("[") and _token_like(match.group())]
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
    value whose label stayed behind. From the 8 characters at which a labelled
    value is taken for a secret, anything but a capitalised word counts; so do
    a shorter mix of letters and digits, which may be the end of one, and a
    quotation that closes without having opened."""
    if not flat:
        return False
    if flat.startswith("[REDACTED:"):
        return True  # one word of it was recognised; the next may belong to it
    first = flat.split(" ", 1)[0]
    word = first.strip(".,:;!?()*_#\"'`")
    plain = word.isalpha() and word == word.capitalize()
    mixed = (len(word) >= 4 and any(c.isdigit() for c in word)
             and any(c.isalpha() for c in word))
    return ((len(first) >= 8 and not plain) or mixed
            or bool(_CLOSING_QUOTE.match(flat[:200])))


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
        # A value ends with its line at the latest, so the next one is safe.
        flat = _mask(_one_line(window.lstrip().partition("\n")[2]))
        if not flat or _CLOSING_QUOTE.match(flat[:200]):
            return WITHHELD
        flat = "… " + flat
    return flat if len(flat) <= SNIPPET_CHARS else flat[:SNIPPET_CHARS - 1].rstrip() + "…"


# -------------------------------------------------------------- metadata

PATH_CHARS = 200
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._ -]{0,63}")
_SESSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:@%/+=-]{0,199}")
_TIMESTAMP = re.compile(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d(?:\.\d{1,9})?)?"
                        r"(?:Z|[+-]\d\d:?\d\d)?")


def _known_secret(text: str) -> bool:
    return bool(redact.spans(text) or _MORE_SECRETS[0].search(text))


def _name(value) -> str:
    """An agent or machine name, if it is shaped like one."""
    if not value:
        return ""
    ok = (isinstance(value, str) and _NAME.fullmatch(value) and not _known_secret(value)
          and not (len(value) >= 20 and _token_like(value)))
    return value if ok else _NAME_WITHHELD


def _path(value) -> str:
    """A project directory with any segment that looks like a secret masked."""
    parts = re.split(r"([\\/])", redact.redact(_one_line(value))[0])
    path = "".join(_mask(part) for part in parts)
    return path if len(path) <= PATH_CHARS else path[:PATH_CHARS - 1] + "…"


def _session(hit: dict) -> str | None:
    """The id that opens the hit's session, or None when it has no sound one."""
    uid, raw = hit.get("session_uid"), hit.get("session_id")
    if sessions.valid_uid(uid):
        return uid
    ok = isinstance(raw, str) and _SESSION.fullmatch(raw) and not _known_secret(raw)
    return raw if ok else None


def _timestamp(hit: dict) -> str | None:
    """The stored timestamp: "" when there is none, None when malformed."""
    value = hit.get("timestamp") or ""
    return value if value == "" or (isinstance(value, str)
                                    and _TIMESTAMP.fullmatch(value)) else None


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


def _hub_pool(query: str, *, subagents: str, exclude_machine=None) -> list[dict]:
    """Candidates from the hub, each marked ``hub``. Whole chunks are asked
    for: a preview could cut a secret short of being recognised. Its facts
    (at most three, of any scope) come in the same answer. RemoteError covers
    an answer that is not in the shape of search results."""
    try:
        rows = search._hub_results(
            query, agent=None, sort="relevance", mode="hybrid", cwd=None, machine=None,
            exclude_machine=exclude_machine, full=True,
            roles=[*SPEAKERS, facts.ROLE], **_options(subagents))
        return [{**row, **{name: str(row.get(name) or "") for name in
                           ("file", "session_id", "cwd", "timestamp", "role", "text")},
                 "hub": True, "local": False, "before": None, "tool": False}
                for row in rows]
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
                or (hit.get("role") == "user" and _AGENT_BRIEF.match(message)))


def _usable(hit: dict, subagents: str) -> bool:
    text = (hit.get("text") or "").lstrip()
    return (hit.get("role") in SPEAKERS
            and not hit.get("tool")
            and not text.startswith(_TOOL_OUTPUT)
            and not (_before(hit) is None and _opens_as_tool_output(text))
            and not textproc.is_injection(text)
            # Leads output an older indexer took in: a chunk of it may no
            # longer parse. Loose is fine here, nothing is lost but a lead.
            and textproc.LEADS_MARKER not in text[:200]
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
_WIDER = (SHOW_LIMIT, 100, 200)


def _opening(hit: dict) -> tuple[str | None, str | None]:
    """(command that opens the session at this hit, note on where it lands).

    `show` centres on the first chunk with the timestamp, so a hit far into a
    long message can fall outside, and without a timestamp it shows the end.
    A local hit is looked up the way the command would, and the command
    widened if need be. A hub is not asked again: the note says what may miss.
    """
    session, when, flags = _session(hit), _timestamp(hit), _hub_flags(hit)
    if session is None or when is None or flags is None:
        return None, NO_COMMAND
    command = ["agent-history", "show", session, *(["--around", when] if when else []), *flags]
    if hit.get("local"):
        for limit in _WIDER:
            rows = show.rows_for(session, around=when or None, limit=limit)
            if any((row["timestamp"] or "", row["text"]) == (when, hit["text"]) for row in rows):
                wider = ["--limit", str(limit)] if limit != SHOW_LIMIT else []
                return shlex.join(command + wider), None
    note = None
    if not when:
        note = ("undated: this shows the end of the session; if the hit is not in view, "
                "add a larger --limit")
    elif hit.get("local") or hit.get("crowded") or _within_long_message(hit):
        note = f"long message: if the hit is not in view, add --limit {_WIDER[-1]}"
    return shlex.join(command), note


def _within_long_message(hit: dict) -> bool:
    """Whether the hit may be some way into a message of several chunks."""
    text = hit.get("text") or ""
    return bool(_before(hit) or _before(hit) is None and (
        len(text) >= textproc.MAX_CHUNK_CHARS or text[:1].islower()))


# Words that make a fact's value a credential whatever it looks like.
_SECRET_WORDS = frozenset(
    "password passwd passphrase passcode pass pwd token secret credential cred key "
    "apikey access auth authorization bearer cookie otp pin seed private login".split())
_SECRET_PARTS = ("password", "passwd", "passphrase", "token", "secret", "credential", "apikey")


def _secret_bearing(label: str) -> bool:
    words = re.findall(r"[a-z0-9]+", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", label).lower())
    return any(word in _SECRET_WORDS or word.removesuffix("s") in _SECRET_WORDS
               or any(part in word for part in _SECRET_PARTS) for word in words)


def _fact_pointer(fact: dict) -> dict:
    subject, predicate = fact["subject"], fact["predicate"]
    secret = _secret_bearing(predicate) or _secret_bearing(subject)
    flags = _hub_flags(fact)
    # The command repeats both names, so they must be fit to print as they are.
    clean = flags is not None and all(
        _mask(_one_line(name)) == name and len(name) <= facts.MAX_SUBJECT
        for name in (subject, predicate))
    return {
        "subject": snippet(subject),
        "predicate": snippet(predicate),
        "value": VALUE_WITHHELD if secret else snippet(fact["value"]),
        "since": _date(fact.get("valid_from")),
        "show": (shlex.join(["agent-history", "fact", "get", subject, predicate, *flags])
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
        flag = {"by": "session", "ref": _session(newer), "date": _date(newer.get("timestamp")),
                "around": _timestamp(newer) or None}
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
          subagents: str = "exclude", now: float | None = None) -> dict:
    """The answer for one query, from relevance-ranked search results. The
    same dict is what ``--json`` prints and the MCP tool returns."""
    k = max(1, min(int(k), MAX_K))
    current = _facts_in_force(query, pool, cwd)
    hits = [hit for hit in _linked(pool) if _usable(hit, subagents)]
    chosen = _choose(hits, k)
    opened = [_opening(hit) for hit in chosen]
    leads = []
    for hit, (command, note), newer in zip(chosen, opened,
                                           _superseded(chosen, opened, hits, current)):
        project = hit.get("cwd") or ""
        leads.append({
            "date": _date(hit.get("timestamp")),
            "age": age(hit.get("timestamp"), now),
            "speaker": _speaker(hit),
            "agent": _name(hit.get("agent")),
            "machine": _name(hit.get("machine")),
            "project": _path(project),
            "snippet": snippet(hit.get("text") or "", _before(hit)),
            "flags": {
                "superseded": newer,
                "other_project": bool(project and cwd
                                      and not inject._same_scope(project, cwd)),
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
                  f"   {fact['show'] or '(no command: its name cannot be printed safely)'}", ""]
    for number, lead in enumerate(answer["leads"], 1):
        lines += [f"{number}. {lead['date']} ({lead['age']})  "
                  f"{lead['speaker']} ({lead['agent'] or '?'})  "
                  f"@{lead['machine'] or '?'}  {lead['project'] or '?'}",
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
    """``cwd`` is what "different project" is judged against; it does not
    narrow the search."""
    if not query.strip():
        print("error: query is empty", file=sys.stderr)
        return 1
    pool = _pool(query, subagents, cwd)
    if pool is None:
        return 1
    answer = build(query, pool, k=k, cwd=cwd, subagents=subagents)
    print(json.dumps(answer, indent=2) if as_json else render(answer))
    return 0
