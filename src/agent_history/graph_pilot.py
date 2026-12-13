"""Test-only rescoring of filtered, fused transcript rows. No index reads.

Pass Pilot("B") or Pilot("C") as search_rows' private _pilot argument.
Only booleans survive a fetch. No keys or session links leave the pool.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import timeaxis

LIMIT = 64
EXACT = 0.002
ASSISTANT = 0.001
LINK = 0.002
SECONDS = 600

# Recognize a whole reference, never the tail of an absolute path or URL.
# A repository must qualify the number directly, in either order.
_REPO = r"[\w-]+/[\w.-]*[\w-]"
_PR = r"(?i:PR|pull\s+request)"
_REFERENCE = re.compile(
    rf"""(?<![\w./~$@\\-])
    (?:
        (?:https?://)?github\.com/(?P<url>{_REPO})/pull/(?P<num>\d+)(?=/|\b)
      | (?P<repo>{_REPO})(?:/pull/|[:,\s]*\#|[:,\s]+{_PR}\s*\#?)(?P<number>\d+)
      | (?:{_PR}\s*\#?|\#)(?P<reverse>\d+)\s+(?:(?i:in|for|on|of|from)\s+)?\(?(?P<owner>{_REPO})
      | (?P<path>(?:\./)?(?:\.?[\w-][\w.-]*/)+[\w.-]+\.[\w-]+)
      | (?P<bare>(?:{_PR}\s*\#?|\#)\d+)
    )(?![\w\\-]|\.[\w.-])""", re.VERBOSE)
_UNSAFE = re.compile(
    r"(?i)(?:^(?:home|users|root)/|(?:^|/)(?:\.?(?:env|ssh|aws|gnupg|netrc|npmrc|"
    r"credentials?|secrets?|tokens?|passwords?|id_rsa|id_ed25519|id_ecdsa)"
    r"(?:[./_-]|$)|(?:auth|service[_-]?account)\.json$|"
    r"[^/]*[._-](?:credentials?|secrets?|tokens?|private[_-]?key)\.)"
    r"|\.(?:pem|key|p8|p12|pfx|jks|kdbx|env)$)")
_MARKER = re.compile(r"(?i)[\[<]redacted\b")


def _refs(text: str) -> set:
    """None marks an unsafe or unqualified reference, never a matching key."""
    if _MARKER.search(text):
        return {None}
    refs = set()
    for m in _REFERENCE.finditer(text):
        path = m["path"]
        if path:
            # A trailing slash means the apparent filename is a directory.
            if text.startswith("/", m.end()) or _UNSAFE.search(path.removeprefix("./")):
                refs.add(None)
            else:
                refs.add(path)
        elif m["bare"]:
            refs.add(None)
        else:
            repo = m["url"] or m["repo"] or m["owner"]
            number = m["num"] or m["number"] or m["reverse"]
            refs.add((repo, number))
    return refs


def _scope(row):
    # store._ROW_COLS already resolved aliases. Never substitute session_id,
    # the current machine or an inferred project name for missing provenance.
    return row[8], row[7], row[0], row[3]


def _subagent(row):
    return bool(row[9] or row[10] or row[11])


def _link(pool, matches):
    prompts = [i for i in matches if pool[i][0][5] == "user"]
    if not prompts:
        return None
    first = prompts[0]
    prompt, (_, score) = pool[first]
    scope = _scope(prompt)
    start = timeaxis.instant(prompt[4])
    if (not all(field and field.strip() for field in scope)
            or _subagent(prompt) or start == float("-inf")
            or len(_refs(prompt[6])) != 1
            or (len(prompts) > 1 and pool[prompts[1]][1][1] == score)):
        return None

    # A tie, a new prompt or an ambiguous first reply blocks the link.
    # A directory change within this conversation cannot hide a new turn.
    later = []
    for i, (row, _) in enumerate(pool):
        if i == first or _scope(row)[:3] != scope[:3] or row[5] not in ("user", "assistant"):
            continue
        when = timeaxis.instant(row[4])
        if when == float("-inf") or when == start:
            return None
        if start < when <= start + SECONDS:
            later.append((when, i))
    if not later:
        return None
    nearest, i = min(later)
    if sum(when == nearest for when, _ in later) != 1:
        return None
    reply = pool[i][0]
    if (reply[5] == "assistant" and _scope(reply) == scope
            and not _subagent(reply) and not _refs(reply[6] or "")):
        return i
    return None


@dataclass
class Pilot:
    variant: str
    anchored: bool = False
    link_triggered: bool = False

    def __call__(self, query: str, merged: list) -> list:
        self.anchored = self.link_triggered = False
        if self.variant == "A":
            return merged
        if self.variant not in ("B", "C"):
            raise ValueError("unknown graph pilot variant")
        keys = _refs(query)
        if len(keys) != 1 or None in keys:
            return merged
        key = keys.pop()
        pool = merged[:LIMIT]
        # Most candidates need only a substring rejection. Inspect other
        # references only to disambiguate a match or a possible reply.
        literal = key if isinstance(key, str) else key[0]
        matches = [i for i, (row, _) in enumerate(pool)
                   if literal in (row[6] or "") and key in _refs(row[6])]
        if not matches or (isinstance(key, str)
                           and len({pool[i][0][3] for i in matches}) > 1):
            return merged

        self.anchored = True
        link = _link(pool, matches) if self.variant == "C" else None
        self.link_triggered = link is not None
        rescored = []
        for i, (row, (distance, score)) in enumerate(pool):
            if i in matches:
                score += EXACT
            if row[5] == "assistant":
                score += ASSISTANT
            if i == link:
                score += LINK
            rescored.append((row, [distance, score]))
        # Nonnegative increments cannot promote anything outside the prefix.
        rescored.sort(key=lambda item: -item[1][1])
        return rescored + merged[LIMIT:]
