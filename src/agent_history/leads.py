"""Leads: where to look in history, never what it says.

`agent-history leads "<query>"` (and the `history_leads` MCP tool) answers with
up to ten pointers to past sessions. An excerpt handed to an agent tends to be
taken as fact, so a lead carries no passage: a date, who spoke, where, at most
80 characters to recognise the hit by, and the command that opens it.

Only what search already returns is used, so a hub needs nothing new: one
relevance-ranked pool is fetched and the leads are chosen from it (``_choose``),
one per session, user statements first.

``snippet`` is the only way text of a hit reaches the output. Flags therefore
name a lead, a session or a fact, never the values that were compared.
"""
from __future__ import annotations

import datetime
import json
import re
import shlex
import sys
import time
import unicodedata

from . import config, facts, inject, redact, remote, search, supersede, textproc, timeaxis
from .adapters.claude_code import SKIP_PREFIXES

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
    "AUTO-RECALLED CONTEXT (agent-history leads): pointers, not facts. "
    "Open a session with its command and read it before relying on it."
)

# Command output that reached a transcript as a message: what the Claude Code
# adapter skips today (older chunks predate some of it), and `!` shell output.
_TOOL_OUTPUT = (*SKIP_PREFIXES, "<bash-input>", "<bash-stdout>", "<bash-stderr>")

# Chunks indexed before subagent labels existed are known by their path only.
_SUBAGENT_ORIGIN = re.compile(r"[\\/]subagents[\\/]")


# ------------------------------------------------------------------ text

def _one_line(text) -> str:
    """Whitespace runs as one space; control and format characters gone, so
    stored text cannot drive a terminal or break the layout."""
    kept = (c if c.isspace() or unicodedata.category(c) not in ("Cc", "Cf", "Cs")
            else "" for c in str(text or ""))
    return " ".join("".join(kept).split())


def snippet(text: str) -> str:
    """At most SNIPPET_CHARS characters of ``text`` on one line, secrets
    redacted. Redaction runs before the cut, on the whole text, since half a
    token no longer looks like one; and again once line breaks are gone."""
    flat = _one_line(redact.redact(text or "")[0])
    flat = redact.redact(flat)[0]
    return flat if len(flat) <= SNIPPET_CHARS else flat[:SNIPPET_CHARS - 1].rstrip() + "…"


def age(timestamp: str | None, now: float | None = None) -> str:
    """"3 days ago", counted in local calendar days to agree with the date."""
    when = timeaxis.instant(timestamp)
    if when == float("-inf"):
        return "unknown"
    today = datetime.date.fromtimestamp(time.time() if now is None else now)
    days = (today - datetime.date.fromtimestamp(when)).days
    if days <= 0:
        return "today"
    for size, unit in ((365, "year"), (30, "month"), (7, "week")):
        if days >= 2 * size:
            return f"{days // size} {unit}s ago"
    return "1 day ago" if days == 1 else f"{days} days ago"


def _date(timestamp: str | None) -> str:
    if timeaxis.instant(timestamp) == float("-inf"):
        return "unknown"
    return timeaxis.local(timestamp, 10)


# ------------------------------------------------------------ candidates

def _options(subagents: str) -> dict:
    # Facts ride along so the hub's reach the client in the same answer.
    return dict(k=POOL, per_session=POOL_PER_SESSION, subagents=subagents,
                roles=[*SPEAKERS, facts.ROLE])


def local_pool(query: str, *, subagents: str = "exclude") -> list[dict]:
    """Candidates from this machine's index, best first."""
    return search.search_rows(query, **_options(subagents))


def _hub_pool(query: str, *, subagents: str, exclude_machine=None) -> list[dict]:
    """Candidates from the hub, each marked ``hub``. Whole chunks are asked
    for: a preview could cut a secret short of being recognised."""
    rows = search._hub_results(
        query, agent=None, sort="relevance", mode="hybrid", cwd=None, machine=None,
        exclude_machine=exclude_machine, full=True, **_options(subagents))
    return [{**row, "hub": True} for row in rows]


def _pool(query: str, subagents: str) -> list[dict] | None:
    """Candidates from wherever `search` would look; None when that failed
    and the error is printed."""
    side = search._side(None, None)
    if side == "local":
        return local_pool(query, subagents=subagents)
    if side == "hub":
        try:
            return _hub_pool(query, subagents=subagents)
        except remote.RemoteError as exc:
            print(f"error: hub search failed: {_one_line(exc)}", file=sys.stderr)
            return None
    local = local_pool(query, subagents=subagents)
    try:
        hub = _hub_pool(query, subagents=subagents, exclude_machine=[config.machine_id()])
    except remote.RemoteError as exc:
        print(f"warning: hub unavailable ({_one_line(exc)}); showing local leads only",
              file=sys.stderr)
        return local
    return search.fuse([local, hub], sort="relevance", k=POOL,
                       per_session=POOL_PER_SESSION)


def _is_subagent(hit: dict) -> bool:
    return bool(hit.get("sidechain") or hit.get("agent_id")
                or _SUBAGENT_ORIGIN.search(hit.get("file") or ""))


def _usable(hit: dict, subagents: str) -> bool:
    text = (hit.get("text") or "").lstrip()
    return (hit.get("role") in SPEAKERS
            and not text.startswith(_TOOL_OUTPUT)
            and not textproc.is_injection(text)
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

def _hub_flags(hit: dict) -> list[str]:
    """What makes a command read the index the hit came from."""
    if hit.get("tenant"):
        return ["--tenant", hit["tenant"]]
    return ["--hub"] if hit.get("hub") else []


def show_command(hit: dict) -> str:
    """The command that opens the conversation at this hit."""
    session = hit.get("session_uid") or hit.get("session_id") or hit.get("file") or ""
    command = ["agent-history", "show", session]
    if hit.get("timestamp"):
        command += ["--around", hit["timestamp"]]
    return shlex.join([*command, *_hub_flags(hit)])


def _fact_pointer(fact: dict) -> dict:
    clean = facts.redacted(fact)
    # "api token" + a value is recognisable as a secret only side by side.
    label = f"{clean['predicate']}: "
    value = redact.redact(label + clean["value"])[0][len(label):]
    return {
        "subject": snippet(clean["subject"]),
        "predicate": snippet(clean["predicate"]),
        "value": snippet(value),
        "since": _date(fact.get("valid_from")),
        "show": shlex.join(["agent-history", "fact", "get", clean["subject"],
                            clean["predicate"], *_hub_flags(fact)]),
    }


def _facts_in_force(query: str, pool: list[dict], cwd: str | None) -> list[dict]:
    """The pool's curated facts that hold in ``cwd``. Search returns every
    scope; one that applies only elsewhere is not in force here."""
    found = [{**hit["fact"], "machine": hit.get("machine"), "tenant": hit.get("tenant"),
              "hub": hit.get("hub")}
             for hit in pool if hit.get("role") == facts.ROLE and hit.get("fact")]
    return [fact for _score, fact in facts.matching(query, cwd=cwd, facts=found)]


def _superseded(leads: list[dict], hits: list[dict], current: list[dict]) -> list[dict | None]:
    """For each lead, what a newer statement replaces it with, by reference.
    The whole pool is compared, so the newer one need not be a lead itself."""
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
        date = _date(newer.get("timestamp"))
        if index < len(current):
            fact = _fact_pointer(current[index])
            out.append({"by": "fact", "date": date,
                        "ref": snippet(f"{fact['subject']} · {fact['predicate']}")})
            continue
        number = next((n for n, other in enumerate(leads, 1)
                       if _names(other) & _names(newer)), None)
        out.append({"by": "lead", "ref": number, "date": date} if number else
                   {"by": "session", "date": date,
                    "ref": newer.get("session_uid") or newer.get("session_id") or ""})
    return out


def build(query: str, pool: list[dict], *, k: int = DEFAULT_K, cwd: str | None = None,
          subagents: str = "exclude", now: float | None = None) -> dict:
    """The answer for one query, from relevance-ranked search results. The
    same dict is what ``--json`` prints and the MCP tool returns."""
    k = max(1, min(int(k), MAX_K))
    current = _facts_in_force(query, pool, cwd)
    hits = [hit for hit in pool if _usable(hit, subagents)]
    chosen = _choose(hits, k)
    leads = []
    for hit, newer in zip(chosen, _superseded(chosen, hits, current)):
        project = hit.get("cwd") or ""
        leads.append({
            "date": _date(hit.get("timestamp")),
            "age": age(hit.get("timestamp"), now),
            "speaker": _speaker(hit),
            "agent": _one_line(hit.get("agent")),
            "machine": _one_line(hit.get("machine")),
            "project": _one_line(project),
            "snippet": snippet(hit.get("text") or ""),
            "flags": {
                "superseded": newer,
                "other_project": bool(project and cwd
                                      and not inject._same_scope(project, cwd)),
            },
            "show": show_command(hit),
        })
    # The header stays first: the loop guard reads the start of a text.
    return {"header": HEADER, "facts": [_fact_pointer(f) for f in current], "leads": leads}


# ---------------------------------------------------------------- command

def render(answer: dict) -> str:
    lines = [answer["header"], ""]
    for fact in answer["facts"]:
        lines += [f"fact in force: {fact['subject']} · {fact['predicate']}: "
                  f"{fact['value']}  (since {fact['since']})",
                  f"   {fact['show']}", ""]
    for number, lead in enumerate(answer["leads"], 1):
        lines += [f"{number}. {lead['date']} ({lead['age']})  "
                  f"{lead['speaker']} ({lead['agent'] or '?'})  "
                  f"@{lead['machine'] or '?'}  {lead['project'] or '?'}",
                  f"   {lead['snippet']}"]
        flags = _flag_words(lead["flags"])
        if flags:
            lines.append(f"   flags: {'; '.join(flags)}")
        lines += [f"   {lead['show']}", ""]
    if not answer["leads"]:
        lines += ["(no leads)", ""]
    return "\n".join(lines).rstrip()


def _flag_words(flags: dict) -> list[str]:
    out = []
    newer = flags["superseded"]
    if newer:
        name = {"lead": "lead ", "session": "session ", "fact": "the fact "}[newer["by"]]
        out.append(f"possibly superseded by {name}{newer['ref']} ({newer['date']})")
    if flags["other_project"]:
        out.append("different project")
    return out


def run(query: str, *, k: int = DEFAULT_K, cwd: str | None = None,
        subagents: str = "exclude", as_json: bool = False) -> int:
    """``cwd`` is what "different project" is judged against; it does not
    narrow the search. StoreError (no index) is the caller's to report."""
    if not query.strip():
        print("error: query is empty", file=sys.stderr)
        return 1
    pool = _pool(query, subagents)
    if pool is None:
        return 1
    answer = build(query, pool, k=k, cwd=cwd, subagents=subagents)
    print(json.dumps(answer, indent=2) if as_json else render(answer))
    return 0
