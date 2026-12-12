# Vendored for tests/test_wire.py: SessionHull's upload validator, pinned.
#   repo:   github.com/lvtd-dgtl/sessionhull
#   path:   gateway/records.py
#   commit: 111b055be777beebb8953225f9477293fc970e76
# Everything below the end-of-header line is that file byte for byte; the
# test checks its SHA-256. Do not edit it: re-vendor from a new commit.
# --- end of vendored header ---
"""FORMAT 1 transcript validation shared by the device and the hub."""

import json
import re
import uuid

from .tunnel import CAP


def machine_id(value):
    if not isinstance(value, str) or not re.fullmatch("[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,62}[A-Za-z0-9_])?", value):
        raise ValueError()
    return value


def _distinct(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError()
    return fields


def _invalid(value):
    raise ValueError()


def record(line, machine):
    row = json.loads(line, object_pairs_hook=_distinct, parse_constant=_invalid)
    if (
        not isinstance(row, dict)
        or type(row.get("v")) is not int or row["v"] != 1
        or row.get("machine") != machine
        or row.get("role") not in ("user", "assistant", "system", "tool")
        or not all(isinstance(row.get(k), str) for k in
                   ("agent", "session_id", "timestamp", "origin", "cwd", "text"))
        or not row["agent"].strip() or not row["text"].strip()
        or row["agent"] in ("fact", "note", "job", "notes", "jobs", "facts")
        or any("\x1f" in row[k] for k in ("agent", "session_id", "origin"))
        or any(not isinstance(row[k], str) for k in
               ("agent_id", "agent_type", "fork_of") if k in row)
        or type(row.get("sidechain", False)) is not bool
    ):
        raise ValueError()
    if "session_uid" in row:
        uid = row["session_uid"]
        if not isinstance(uid, str) or str(uuid.UUID(uid)) != uid:
            raise ValueError()
    aliases = row.get("aliases", [])
    if not isinstance(aliases, list) or not all(
        isinstance(pair, list) and len(pair) == 2 and all(isinstance(x, str) for x in pair)
        for pair in aliases
    ):
        raise ValueError()
    # Reject lone surrogates and numeric overflow before acknowledging the batch.
    json.dumps(row, ensure_ascii=False, allow_nan=False).encode()
    return row


def validate(body, machine):
    if len(body) > CAP:
        raise OverflowError()
    machine_id(machine)
    lines = body.decode().removesuffix("\n").split("\n")
    for line in lines:
        record(line, machine)
    return len(lines)
