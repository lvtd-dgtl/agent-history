"""Source adapters.

Each adapter knows how one agent stores its transcripts and turns that into a
stream of `Record`s. Adding support for another agent means adding one module
here and registering it below — the indexer and search layer never change.

Transcripts come in two shapes in the wild: append-only JSONL files, and SQLite
databases. `Record.origin` accommodates both — a file path, or `db:<path>#<table>`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Callable, Iterable, Iterator, Protocol, runtime_checkable

from .. import config


_AGENT_ID = re.compile(r"[A-Za-z0-9._:@-]{1,64}")
_AGENT_TYPE = re.compile(r"[A-Za-z0-9._:@/ -]{1,64}")
_SESSION_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{7,127}")


def _clean(pattern: re.Pattern, value: object) -> str | None:
    return value if isinstance(value, str) and pattern.fullmatch(value) else None


# C:\..., C:/..., or \\server\share\...
_WINDOWS_ORIGIN = re.compile(r"[A-Za-z]:[\\/]|\\\\")


def origin_parts(origin: str) -> tuple[str, ...]:
    """The path segments of a stored origin, whatever OS wrote it.

    A hub on Linux holds origins shipped from Windows (C:\\Users\\me\\...),
    which PurePath there would read as one segment. On POSIX, though, a
    backslash is a legal filename character (~/.claude-team\\west). So:
    a drive-letter or UNC spelling is Windows; an absolute POSIX path or
    any path with a forward slash is POSIX; a remaining backslash path
    (relative, or rooted without a drive: \\Users\\me\\...) is Windows."""
    if _WINDOWS_ORIGIN.match(origin):
        return PureWindowsPath(origin).parts
    if "/" in origin or "\\" not in origin:
        return PurePosixPath(origin).parts
    return PureWindowsPath(origin).parts


def clean_agent_id(value: object) -> str | None:
    """A subagent id, or None for anything not shaped like one (non-string,
    control characters, ANSI escapes, newlines, over 64 characters)."""
    return _clean(_AGENT_ID, value)


def clean_agent_type(value: object) -> str | None:
    """A subagent type label, or None; same rules as `clean_agent_id`."""
    return _clean(_AGENT_TYPE, value)


def clean_session_ref(value: object) -> str | None:
    """A session id named by a fork link, or None if it is not id-shaped."""
    return _clean(_SESSION_REF, value)


@dataclass(frozen=True)
class Record:
    """One message, normalised across agents."""

    agent: str
    origin: str
    session_id: str
    cwd: str
    timestamp: str  # ISO 8601
    role: str
    text: str
    # Which machine the message came from. None means "this one"; only the hub
    # inbox sets it, from the directory a shipper uploaded into.
    machine: str | None = None
    # The session's uid when the source already knows it — only shipped
    # records carry one; everything else is derived (see sessions.py).
    session_uid: str | None = None
    # (kind, value) links to the session's other ids, found on hard
    # evidence by the adapter, e.g. ("cse", "cse_01…") for remote control.
    aliases: tuple[tuple[str, str], ...] = ()
    # Claude Code subagent transcripts: the subagent's id and type, and
    # whether the message came from a sidechain. They share the parent's
    # session id; these fields keep them tellable apart.
    agent_id: str | None = None
    agent_type: str | None = None
    sidechain: bool = False
    # The session this one was forked from (its source session id).
    fork_of: str | None = None


class Unreadable(Exception):
    """A source could not be read, or not to its end.

    Whatever was yielded before it is good; the source must be tried again."""


class Deferred(Unreadable):
    """Read to the end, but a message that may still be growing was left out."""


@dataclass(frozen=True)
class Source:
    """One independently readable piece of an adapter's history.

    ``records()`` is every source read in turn, so a reader that skips the
    sources that did not change sees exactly what a full scan would.
    """

    # Names the source within its adapter, for a saved read position.
    key: str
    # Every record. Raises Unreadable instead of ending early.
    read: Callable[[], Iterable[Record]]
    # The file whose stat shows a change. None when none can, so the source is
    # always read: a database commits to a -wal (beside the file a symlink
    # points to) that readers may see only later.
    file: Path | None = None
    # Append-only sources only: the records past a saved position (None: from
    # the start) and the new position, which must survive a JSON round trip.
    resume: Callable[[dict | None], tuple[list[Record], dict]] | None = None
    # False when the records also depend on something outside ``file`` that
    # has changed since the position was saved.
    intact: Callable[[dict | None], bool] | None = None


def read_all(sources: Iterable[Source]) -> Iterator[Record]:
    """Every record of every source, passing over what cannot be read."""
    for source in sources:
        try:
            yield from source.read()
        except Unreadable:
            continue


@runtime_checkable
class Adapter(Protocol):
    name: str

    def available(self) -> bool:
        """Whether this agent's data exists on this machine."""

    def roots(self) -> list[Path]:
        """Directories and files to watch for changes."""

    def records(self) -> Iterator[Record]:
        """Every indexable message this agent has stored.

        An adapter may also have ``sources()``, yielding `Source` objects;
        `ship` uses it to skip what has not changed."""


# Agents whose records arrive only through `agent-history import` (a data
# export, read once on demand) rather than a registered adapter. A rebuild
# from disk cannot recreate them, so `reindex` treats them like deleted
# sources and refuses to wipe them without --force.
IMPORT_ONLY_AGENTS = frozenset({"claude-ai"})


def all_adapters() -> list[Adapter]:
    from .claude_code import ClaudeCodeAdapter
    from .codex import CodexAdapter
    from .docs import DocsAdapter
    from .gemini_cli import GeminiCliAdapter
    from .grok import GrokAdapter
    from .hermes import HermesAdapter
    from .inbox import InboxAdapter
    from .openclaw import OpenClawAdapter
    from .opencode import OpenCodeAdapter
    from .t3code import T3CodeAdapter

    # The hub indexes what machines ship it and nothing local: whatever
    # transcripts happen to sit on that box are not its history.
    if config.hub_mode():
        return [InboxAdapter()]
    return [
        ClaudeCodeAdapter(),
        CodexAdapter(),
        OpenCodeAdapter(),
        HermesAdapter(),
        OpenClawAdapter(),
        GrokAdapter(),
        GeminiCliAdapter(),
        T3CodeAdapter(),
        DocsAdapter(),
        InboxAdapter(),
    ]


def available_adapters() -> list[Adapter]:
    return [a for a in all_adapters() if a.available()]
