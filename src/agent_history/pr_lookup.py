"""Bounded local PR experiment. Opt in with search_rows(_pilot=Lookup(True)).

Only the existing filtered RRF pool and one ordered FTS phrase are used.
The lookup receives the same connection and visibility options as hybrid search.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from . import graph_pilot, redact, store, timeaxis

LIMIT = 64
RAW_LIMIT = 17  # the last row is an overflow sentinel
MAX_VERIFIED = 8

# A bare number, repository name without an owner, or suffix of a longer
# path/URL cannot supply identity. Preserve case even though FTS folds it.
_REPO = r"[a-zA-Z0-9][a-zA-Z0-9-]{0,38}/[a-zA-Z0-9_.-]{0,99}[a-zA-Z0-9_-]"
_PR = r"(?i:PR|pull\s+request)"
_REF = re.compile(
    rf"""(?<![\w./~$@\\%-])
    (?:
        (?:(?:https?://)?github\.com/)?(?P<url>{_REPO})/pull/(?P<num>[0-9]+)
            (?:/(?:files|commits|checks))?/?
      | (?P<repo>{_REPO})(?:[:,\s]*\#|[:,\s]+{_PR}\s*\#?)(?P<number>[0-9]+)
      | (?:{_PR}\s*\#?|\#)(?P<reverse>[0-9]+)\s+(?:(?i:in|for|on|of|from)\s+)?\(?(?P<owner>{_REPO})
      | (?:{_PR}\s*\#?|\#)(?P<bare>[0-9]+)
    )(?![\w/\\%-]|\.[\w.-])""", re.VERBOSE)
_HOME = re.compile(r"(?i)(?:^|[\s('\"=\x60])(?:~/|\$HOME/|/(?:home|users|root)/|[a-z]:[\\/]users[\\/])")


def reference(text: str, *, evidence: bool = False) -> tuple[str, str] | None:
    """One unambiguous key. Evidence must contain the literal /pull/N form."""
    keys = set()
    bare = set()
    literal = False
    for m in _REF.finditer(text):
        if m["bare"]:
            bare.add(m["bare"])
            continue
        repo = m["url"] or m["repo"] or m["owner"]
        number = m["num"] or m["number"] or m["reverse"]
        if (number.startswith("0") or "-/" in repo
                or ".." in repo or graph_pilot._UNSAFE.search(repo)):
            return None
        keys.add((repo, number))
        literal |= bool(m["url"])
    if len(keys) != 1 or (evidence and not literal):
        return None
    key = keys.pop()
    if (bare - {key[1]} or graph_pilot._MARKER.search(text) or _HOME.search(text)
            or redact.spans(text)):
        return None
    for word in text.split():
        path = word.strip("()[]<>,;:'\"\x60/").replace("\\", "/")
        if ("/" in path or "." in path) and graph_pilot._UNSAFE.search(path.rstrip(".")):
            return None
    return key


@dataclass
class Stats:
    fired: bool = False
    raw: int = 0
    verified: int = 0
    admitted: int = 0
    bypass: str | None = None


def _lookup(db, query, merged, narrowing, stats):
    key = reference(query)
    if key is None:
        stats.bypass = "unqualified"
        return merged

    repo, number = key
    phrase = store._quote(f"{repo}/pull/{number}")
    stats.fired = True
    # No ORDER BY rank or COUNT: stop at the sentinel *before* filtering.
    rows = db.execute(
        f"SELECT c.id, {store._ROW_COLS} FROM fts_chunks f "
        "JOIN chunks c ON c.id = f.rowid WHERE fts_chunks MATCH ? LIMIT ?",
        (phrase, RAW_LIMIT),
    ).fetchall()
    stats.raw = len(rows)
    if len(rows) == RAW_LIMIT:
        stats.bypass = "raw_overflow"
        return merged

    # Stock fusion identifies a result by the full row. Preserve that identity
    # even for two physical chunks with the same projected columns.
    verified = {}
    for chunk_id, *cols in rows:
        row = tuple(cols)
        if store._filter([row], **narrowing) and reference(row[6], evidence=True) == key:
            stats.verified += 1
            verified[row] = min(chunk_id, verified.get(row, chunk_id))
    if not verified or stats.verified > MAX_VERIFIED:
        stats.bypass = "no_verified" if not verified else "verified_overflow"
        return merged

    stock = {row: (rank, values[0]) for rank, (row, values) in enumerate(merged)}

    def order(row):
        return (row[5] != "assistant", stock.get(row, (len(stock), None))[0],
                -timeaxis.instant(row[4]), verified[row])

    # Stock RRF is at most 2/60. Distinct buckets survive search._order's
    # four-place rounding. Keep distances when a promoted row had one.
    prefix = [(row, [stock[row][1] if row in stock else None, 1.0 - i / 100])
              for i, row in enumerate(sorted(verified, key=order))]
    stats.admitted = len(prefix)
    return (prefix + [item for item in merged if item[0] not in verified])[:LIMIT]


@dataclass
class Lookup:
    enabled: bool = False
    observe: Callable | None = None

    def apply(self, db, query, merged, narrowing):
        stats = Stats()
        result = _lookup(db, query, merged, narrowing, stats) if self.enabled else merged
        if self.observe:
            self.observe(merged, result, stats)
        return result
