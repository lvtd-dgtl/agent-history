"""Recognize a single qualified PR and promote verified matches in hybrid search."""
from __future__ import annotations

import os
import re
from typing import Iterable

from . import redact, textproc, timeaxis

MAX_VERIFIED = 8
MAX_QUERY_CHARS = 512

# A bare number, repository name without an owner, or suffix of a longer
# path/URL cannot supply identity. Preserve case even though FTS folds it.
_REPO = r"[a-zA-Z0-9][a-zA-Z0-9-]{0,38}/[a-zA-Z0-9_.-]{0,99}[a-zA-Z0-9_-]"
_PR = r"(?i:PR|pull\s+request)"
_REF = re.compile(
    rf"""(?<![\w./~$@\\%-])
    (?:
        (?:(?ai:(?:https?://)?(?:www\.)?github\.com)/)?(?P<url>{_REPO})/pull/(?P<num>[0-9]+)
            (?:/(?:files|commits|checks))?/?
      | (?P<repo>{_REPO})(?:[:,\s]*\#|[:,\s]+{_PR}\s*\#?)(?P<number>[0-9]+)
      | (?:{_PR}\s*\#?|\#)(?P<reverse>[0-9]+)\s+(?:(?i:in|for|on|of|from)\s+)?\(?(?P<owner>{_REPO})
      | (?:{_PR}\s*\#?|\#)(?P<bare>[0-9]+)
    )(?![\w/\\%-]|\.[\w.-])""", re.VERBOSE)
_HOME = re.compile(r"(?i)(?:^|[\s('\"=\x60])(?:~/|\$HOME/|/(?:home|users|root)/|[a-z]:[\\/]users[\\/])")
_UNSAFE = re.compile(
    r"(?i)(?:^(?:home|users|root)/|(?:^|/)(?:\.?(?:env|ssh|aws|gnupg|netrc|npmrc|"
    r"credentials?|secrets?|tokens?|passwords?|id_rsa|id_ed25519|id_ecdsa)"
    r"(?:[./_-]|$)|(?:auth|service[_-]?account)\.json$|"
    r"[^/]*[._-](?:credentials?|secrets?|tokens?|private[_-]?key)\.)"
    r"|\.(?:pem|key|p8|p12|pfx|jks|kdbx|env)$)")
_MARKER = re.compile(r"(?i)[\[<]redacted\b")
_SLUG_PREFIX = re.compile(r"/(?:env|token)-(?=[a-z]+(?:-[a-z]+)*$)")


def enabled() -> bool:
    return os.environ.get("AGENT_HISTORY_PR_LOOKUP", "1").strip().lower() not in (
        "0", "false", "no", "off")


def reference(text: str, *, evidence: bool = False) -> tuple[str, str] | None:
    """One unambiguous key. Evidence must contain the literal /pull/N form."""
    # Never truncate: a conflicting key or a secret could be in the tail.
    if len(text) > (textproc.MAX_CHUNK_CHARS if evidence else MAX_QUERY_CHARS):
        return None
    keys = set()
    bare = set()
    literal = False
    for m in _REF.finditer(text):
        if m["bare"]:
            bare.add(m["bare"])
            continue
        repo = m["url"] or m["repo"] or m["owner"]
        number = m["num"] or m["number"] or m["reverse"]
        if number.startswith("0") or "-/" in repo or ".." in repo:
            return None
        keys.add((repo, number))
        literal |= bool(m["url"])
    if len(keys) != 1 or (evidence and not literal):
        return None
    key = keys.pop()
    if (bare - {key[1]} or _MARKER.search(text) or _HOME.search(text)
            or redact.looks_sensitive(text)):
        return None
    # In a qualified reference, env-config and token-service are plausible
    # repo names. Still check the owner, suffix and every unrelated path.
    repo = key[0]
    path = _SLUG_PREFIX.sub("/", repo)
    if _UNSAFE.search(path):
        return None
    if path != repo:
        text = _REF.sub(lambda m: m[0].replace(repo, path), text)
    for word in text.split():
        path = word.strip("()[]<>,;:'\"\x60/").replace("\\", "/")
        if ("/" in path or "." in path) and _UNSAFE.search(path.rstrip(".")):
            return None
    return key


def promote(merged: list, key: tuple[str, str], matches: Iterable[tuple[int, tuple]]) -> list:
    """Rank visible, literal matches first unless too many chunks qualify."""
    # Count physical chunks for the cap, then deduplicate by the same full
    # row as fusion. Use the lowest chunk id to break any remaining ties.
    verified = {}
    count = 0
    for chunk_id, row in matches:
        if reference(row[6], evidence=True) == key:
            count += 1
            if count > MAX_VERIFIED:
                return merged
            verified[row] = min(chunk_id, verified.get(row, chunk_id))
    if not verified:
        return merged

    stock = {row: (rank, values[0]) for rank, (row, values) in enumerate(merged)}

    def order(row):
        return (row[5] != "assistant", stock.get(row, (len(stock), None))[0],
                -timeaxis.instant(row[4]), verified[row])

    # Stock RRF is at most 2/60. Distinct buckets survive search._order's
    # four-place rounding. Keep distances when a promoted row had one.
    prefix = [(row, [stock[row][1] if row in stock else None, 1.0 - i / 100])
              for i, row in enumerate(sorted(verified, key=order))]
    # hybrid_query owns the cutoff, including recency and per-session refills.
    return prefix + [item for item in merged if item[0] not in verified]
