"""Text normalisation shared by adapters and the indexer."""
from __future__ import annotations

import json
import re

MIN_CHARS = 20
MAX_CHUNK_CHARS = 1500
CHUNK_OVERLAP = 200

# Text this tool itself injects into a prompt (local inject hook, fleet
# recall injectors). If an agent persists it into a transcript, re-indexing
# it would create a feedback loop — recalled memories becoming new memories
# that get recalled again. The indexer refuses any record starting with one
# of these markers, at a single choke point covering every adapter.
INJECTION_MARKERS = (
    "Possibly relevant excerpts from past agent sessions",  # local inject.py
    "AUTO-RECALLED CONTEXT",                                # fleet injectors, leads.py
)


# The first line of `agent-history leads` and the first field of its JSON. It
# starts with a marker every released indexer and shipper already skips, so
# the loop guard holds for the text form on a hub that has not been upgraded.
LEADS_HEADER = (
    "AUTO-RECALLED CONTEXT (agent-history leads): pointers, not facts. "
    "Open a session with its command and read it before relying on it. "
    "'user' means the user's side of a chat, which can include pasted or "
    "agent-written text."
)
_LEADS_JSON = re.compile(r'\s*\{\s*"header":\s*"' + re.escape(LEADS_HEADER) + '"')


def is_injection(text: str) -> bool:
    return text.lstrip().startswith(INJECTION_MARKERS) or is_leads_json(text)


def is_leads_json(text: str) -> bool:
    """Whether ``text`` is the output of `leads --json` or the history_leads
    tool, and nothing else. What this matches never reaches the index, so a
    message that only quotes the header, or adds a word to it or to the
    output, is not a match."""
    if not opens_leads_json(text):
        return False
    try:
        data = json.loads(text)
    except ValueError:
        return False
    return (set(data) == {"header", "facts", "leads"} and data["header"] == LEADS_HEADER
            and isinstance(data["facts"], list) and isinstance(data["leads"], list))


def opens_leads_json(text: str) -> bool:
    return bool(_LEADS_JSON.match(text))


# Long base64-ish runs are embedded payloads (images, archives, keys). Embedding
# them wastes time and produces vectors that match nothing meaningful.
_BASE64_RUN = re.compile(r"[A-Za-z0-9+/=_-]{300,}")


def scrub(text: str) -> str:
    """Replace encoded blobs with a placeholder."""
    return _BASE64_RUN.sub("[blob]", text)


def chunk_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) offsets of overlapping chunks small enough to embed."""
    if len(text) <= MAX_CHUNK_CHARS:
        return [(0, len(text))]
    out: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = min(start + MAX_CHUNK_CHARS, len(text))
        out.append((start, end))
        if end == len(text):
            break
        start = end - CHUNK_OVERLAP
    return out


def chunk_text(text: str) -> list[str]:
    """Split into overlapping chunks small enough to embed."""
    return [text[start:end] for start, end in chunk_spans(text)]
