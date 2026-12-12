"""`agent-history ship` — send this machine's history to a hub, redacted.

What leaves the machine is a normalised **Record** (agent, origin, session,
cwd, timestamp, role, text) with secrets already replaced by typed markers —
not the raw transcript, not embeddings. Redaction here ignores
`redact_enabled()`: the local index may keep credentials on purpose, but
nothing that leaves the machine ever does.

The flow is built so that a dropped connection loses nothing and sends
nothing twice:

1. New records are written as immutable JSONL batches into the outbox
   (<= BATCH_LINES lines each). Their hashes are recorded as *queued*.
2. The batches are uploaded with rsync, which deletes each source file only
   once it has been transferred.
3. A hash becomes *shipped* only when its batch file is gone from the outbox
   — i.e. after the upload succeeded. Leftover batches simply go again on
   the next run, and the queue stops them being re-collected meanwhile.

The hub dedups by content, so even a crash between the steps costs only a
repeated upload, never a lost or doubled record.

Each record also carries its session's uid and any link aliases
(``session_uid``, ``aliases``). The hub keeps the uid only if it equals its
own derivation from this machine's inbox directory (the same value when the
directory is named after ``config.machine_id()``), and links the aliases.
Both fields are optional on the wire: a hub accepts records from older
shippers without them, and an older hub ignores them.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import shlex
import sqlite3
import subprocess
import sys
import time
import urllib.parse
import uuid
from collections import Counter, deque
from pathlib import Path

from . import adapters, config, redact, sessions, stitch, store, textproc
from . import policy as policy_mod
from .adapters import clean_agent_id, clean_agent_type, clean_session_ref

BATCH_LINES = 2000
# A batch never holds more than this many encoded bytes, each line counted
# with its newline: the most a SessionHull hub accepts in one POST.
MAX_BATCH_BYTES = 1024 * 1024
FORMAT = 1
UPLOAD_GROUP = 200      # batch files per rsync call (keeps argv short)
BACKFILL_PAGE = 500


def record_hash(agent: str, origin: str, session_id: str, timestamp: str,
                role: str, text: str) -> str:
    """Identity of a shipped record. JSON-encoded so field boundaries cannot
    be forged by text that happens to contain a separator."""
    payload = json.dumps([agent, origin, session_id, timestamp, role, text],
                         ensure_ascii=False, separators=(",", ":"))
    # surrogatepass: the same bytes as plain UTF-8 for every valid string; a
    # lone surrogate (which no hub accepts) gets a hash instead of a crash.
    return hashlib.sha256(payload.encode("utf-8", "surrogatepass")).hexdigest()


def portable_hash(agent: str, origin: str, session_id: str, timestamp: str,
                  role: str, text: str) -> str:
    """The identity a record is deduplicated under.

    A conversation is identified by its session id, not by the file it sits
    in, so moving or copying a transcript between project directories does
    not make its records "new". Pseudo-sessions (memory and doc files, whose
    ids name a file) keep the origin in the hash, as they must.
    """
    key_origin = origin if sessions.is_pseudo(session_id) else ""
    return record_hash(agent, key_origin, session_id, timestamp, role, text)


# ---------------------------------------------------------------------- state

_SCHEMA = """
CREATE TABLE IF NOT EXISTS shipped (hash TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS queued  (hash TEXT PRIMARY KEY, batch TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_queued_batch ON queued(batch);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
-- Which record (hash) is on which line of a queued batch, and the path the
-- policy judged it by (its cwd, else origin, as it was on this machine: the
-- wire copy may show any home as ~), so a batch can be re-checked against
-- the ship policy, or split, before it is sent again.
CREATE TABLE IF NOT EXISTS queued_lines (
    batch TEXT NOT NULL, seq INTEGER NOT NULL, hash TEXT NOT NULL,
    project TEXT, PRIMARY KEY (batch, seq));
-- The hub's durable receipt for each batch an http destination settled.
CREATE TABLE IF NOT EXISTS receipts (
    batch TEXT PRIMARY KEY, sha256 TEXT NOT NULL, bytes INTEGER NOT NULL,
    records INTEGER, duplicate INTEGER NOT NULL, received_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_receipts_sha ON receipts(sha256);
-- Batches the hub refused (too_big, rejected, bad_receipt): kept, retried
-- after next_at (never for too_big), and shown by `ship --status`.
CREATE TABLE IF NOT EXISTS held (
    batch TEXT PRIMARY KEY, status TEXT NOT NULL, detail TEXT NOT NULL,
    attempts INTEGER NOT NULL, next_at REAL NOT NULL, updated_at TEXT NOT NULL);
-- Records that will not ship, and why: 'oversized' (one line over
-- MAX_BATCH_BYTES) or 'too_big' (one line the hub refused with 413), both
-- never collected again; or 'policy:<why>' (dropped from a waiting batch;
-- collected again if the policy later allows it).
CREATE TABLE IF NOT EXISTS dropped (
    hash TEXT PRIMARY KEY, reason TEXT NOT NULL, bytes INTEGER, at TEXT NOT NULL);
-- Read position per transcript for `sync`: an optimisation only. Correctness
-- never depends on it, because every record is still deduplicated by hash.
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY, size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL,
    offset INTEGER NOT NULL, bridges TEXT NOT NULL DEFAULT '{}');
"""


class State:
    """What has been sent, in a small SQLite file in the data home (0600)."""

    def __init__(self, db: sqlite3.Connection, writable: bool) -> None:
        self.db = db
        self.writable = writable

    @classmethod
    def open(cls, writable: bool, dest: str | None = None) -> "State":
        path = config.ship_state_path(dest)
        fresh = not path.exists()
        if writable:
            from . import backup
            from .store import BUSY_TIMEOUT

            config.ensure_data_home()
            # A ship-only machine has no index: its first write by a new
            # version is here, and its outbox holds batches not yet sent.
            backup.guard_upgrade()
            db = sqlite3.connect(path, timeout=BUSY_TIMEOUT)
            config.secure_file(path)
            db.executescript(_SCHEMA)
            cols = {r[1] for r in db.execute("PRAGMA table_info(queued_lines)")}
            if "project" not in cols:   # a state written by an earlier build
                db.execute("ALTER TABLE queued_lines ADD COLUMN project TEXT")
                db.commit()
            state = cls(db, True)
            if fresh and dest not in (None, config.SSH_DESTINATION):
                # A new destination has shipped nothing under the old keys:
                # there is nothing to alias, so skip the full rescan.
                state.set("portable_migrated", "1")
            return state
        # A dry run must not create anything: read what exists, else start empty.
        if path.exists():
            db = sqlite3.connect(
                f"file:{urllib.parse.quote(str(path))}?mode=ro", uri=True)
        else:
            db = sqlite3.connect(":memory:")
            db.executescript(_SCHEMA)
        return cls(db, False)

    def shipped(self, digest: str) -> bool:
        """Whether ``digest`` is confirmed delivered (not merely queued)."""
        return self.db.execute(
            "SELECT 1 FROM shipped WHERE hash = ?", (digest,)).fetchone() is not None

    def known(self, digest: str) -> bool:
        """Sent, waiting to be sent, or refused for good (oversized here,
        too big for the hub, or not in the shape the hub accepts: that is
        decided by the record alone, so judging it again changes nothing)."""
        return self.db.execute(
            "SELECT 1 FROM shipped WHERE hash = ? UNION ALL "
            "SELECT 1 FROM queued WHERE hash = ? UNION ALL "
            "SELECT 1 FROM dropped WHERE hash = ? "
            "AND (reason IN ('oversized', 'too_big') OR reason LIKE 'invalid:%')",
            (digest, digest, digest)
        ).fetchone() is not None

    def queue(self, digests: list[str], batch: str,
              projects: list[str | None] | None = None,
              commit: bool = True) -> None:
        """Record ``digests`` as the lines of ``batch``, in order, with the
        path each was judged by (``projects``, when known)."""
        projects = projects or [None] * len(digests)
        self.db.executemany(
            "INSERT OR IGNORE INTO queued(hash, batch) VALUES (?, ?)",
            [(d, batch) for d in digests])
        self.db.executemany(
            "INSERT OR REPLACE INTO queued_lines(batch, seq, hash, project) "
            "VALUES (?, ?, ?, ?)",
            [(batch, i, d, pr) for i, (d, pr) in enumerate(zip(digests, projects))])
        if commit:
            self.db.commit()

    def drop(self, digest: str, reason: str, size: int | None = None,
             commit: bool = True) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO dropped(hash, reason, bytes, at) VALUES (?,?,?,?)",
            (digest, reason, size, _now_iso()))
        if commit:
            self.db.commit()

    def line_hashes(self, batch: str) -> dict[int, str]:
        return dict(self.db.execute(
            "SELECT seq, hash FROM queued_lines WHERE batch = ?", (batch,)))

    def line_projects(self, batch: str) -> dict[int, str]:
        """seq -> the path a line was judged by, where it was recorded."""
        return dict(self.db.execute(
            "SELECT seq, project FROM queued_lines WHERE batch = ? "
            "AND project IS NOT NULL", (batch,)))

    def forget_batch(self, batch: str) -> None:
        """Remove ``batch`` from the queue without marking anything shipped."""
        self.db.execute("DELETE FROM queued WHERE batch = ?", (batch,))
        self.db.execute("DELETE FROM queued_lines WHERE batch = ?", (batch,))
        self.db.execute("DELETE FROM held WHERE batch = ?", (batch,))

    def receipt_for(self, sha: str) -> tuple | None:
        return self.db.execute(
            "SELECT batch, received_at FROM receipts WHERE sha256 = ?",
            (sha,)).fetchone()

    def settle_batch(self, batch: str, sha: str, size: int,
                     records: int | None, duplicate: bool) -> None:
        """Mark ``batch`` delivered on the hub's matching receipt (http)."""
        self.db.execute(
            "INSERT OR IGNORE INTO shipped(hash) "
            "SELECT hash FROM queued WHERE batch = ?", (batch,))
        self.forget_batch(batch)
        self.db.execute(
            "INSERT OR REPLACE INTO receipts(batch, sha256, bytes, records, "
            "duplicate, received_at) VALUES (?,?,?,?,?,?)",
            (batch, sha, size, records, int(bool(duplicate)), _now_iso()))
        self.db.commit()

    def held(self, batch: str) -> tuple | None:
        """(status, detail, attempts, next_at) for a refused batch."""
        return self.db.execute(
            "SELECT status, detail, attempts, next_at FROM held WHERE batch = ?",
            (batch,)).fetchone()

    def hold(self, batch: str, status: str, detail: str, retry: bool) -> int:
        """Record a refusal; returns the attempt count. ``retry`` False (a
        batch too big to ever be accepted) never comes due again."""
        row = self.held(batch)
        attempts = (row[2] if row else 0) + 1
        delay = REJECT_BACKOFF[min(attempts, len(REJECT_BACKOFF)) - 1]
        next_at = time.time() + delay if retry else float("inf")
        self.db.execute(
            "INSERT OR REPLACE INTO held(batch, status, detail, attempts, next_at, "
            "updated_at) VALUES (?,?,?,?,?,?)",
            (batch, status, detail, attempts, next_at, _now_iso()))
        self.db.commit()
        return attempts

    def settle(self, outbox: Path, receipts: bool = False) -> int:
        """Promote queued hashes whose batch has left the outbox to shipped.

        For rsync (the default) a batch file disappears only when rsync (or a
        test transport) has delivered it, so absence is the proof of upload.
        With ``receipts`` (an http destination) absence proves nothing: a
        batch settles only on its recorded receipt, and one that is gone
        without a receipt leaves the queue so its records are collected
        again. Returns the number of batches settled.
        """
        batches = [row[0] for row in
                   self.db.execute("SELECT DISTINCT batch FROM queued")]
        settled = 0
        for batch in batches:
            if (outbox / batch).exists() or (outbox / (batch + TOO_BIG)).exists():
                continue
            if receipts and not self.db.execute(
                    "SELECT 1 FROM receipts WHERE batch = ?", (batch,)).fetchone():
                self.forget_batch(batch)
                continue
            self.db.execute(
                "INSERT OR IGNORE INTO shipped(hash) "
                "SELECT hash FROM queued WHERE batch = ?", (batch,))
            self.db.execute("DELETE FROM queued WHERE batch = ?", (batch,))
            self.db.execute("DELETE FROM queued_lines WHERE batch = ?", (batch,))
            settled += 1
        self.db.commit()
        return settled

    def get_file(self, path: str) -> tuple[int, int, int, dict] | None:
        """(size, mtime_ns, offset, bridges) last recorded for ``path``."""
        row = self.db.execute(
            "SELECT size, mtime_ns, offset, bridges FROM files WHERE path = ?",
            (path,)).fetchone()
        if row is None:
            return None
        try:
            bridges = json.loads(row[3])
        except ValueError:
            bridges = {}
        return row[0], row[1], row[2], bridges if isinstance(bridges, dict) else {}

    def set_file(self, path: str, size: int, mtime_ns: int, offset: int,
                 bridges: dict) -> None:
        self.db.execute(
            "INSERT INTO files(path, size, mtime_ns, offset, bridges) "
            "VALUES (?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET "
            "size=excluded.size, mtime_ns=excluded.mtime_ns, "
            "offset=excluded.offset, bridges=excluded.bridges",
            (path, size, mtime_ns, offset, json.dumps(bridges)))

    def get(self, key: str, default: str = "0") -> str:
        row = self.db.execute(
            "SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else default

    def set(self, key: str, value: str) -> None:
        self.db.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))
        self.db.commit()

    def close(self) -> None:
        self.db.close()


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


# Wait before re-sending a batch the hub rejected (422/400 or a receipt that
# did not match), by attempt; the last value repeats.
REJECT_BACKOFF = (15 * 60, 60 * 60, 4 * 3600, 24 * 3600)
# Suffix a batch file gets when the hub says it is too big (413): no longer
# a ``*.jsonl``, so it is never sent again, but kept for inspection.
TOO_BIG = ".too-big"


# ------------------------------------------------- what an http hub accepts

# Agents that are not transcripts: an http (SessionHull M1) hub refuses the
# whole batch if any line carries one, whatever the ship policy says.
NOT_TRANSCRIPTS = frozenset({"fact", "note", "job", "facts", "notes", "jobs"})
_ROLES = frozenset({"user", "assistant", "system", "tool"})
_STRINGS = ("agent", "session_id", "timestamp", "origin", "cwd", "text")


def contract_problem(line: dict) -> str | None:
    """Why an http hub would refuse ``line`` (and with it the whole batch),
    or None. The rules of SessionHull's FORMAT 1 validator, less the machine
    check (the token decides that): a transcript agent; the six core fields
    strings (``cwd``/``origin`` may be empty, ``agent``/``text`` not blank);
    a known role; no ``\\x1f`` in agent, session id or origin; optional
    fields of the right type; ``session_uid`` a canonical UUID; the line
    encodable as strict UTF-8 without NaN."""
    if type(line.get("v")) is not int or line["v"] != FORMAT:
        return "v"
    if line.get("agent") in NOT_TRANSCRIPTS:
        return "not_transcript"
    for key in _STRINGS:
        if not isinstance(line.get(key), str):
            return key
    if not line["agent"].strip():
        return "agent"
    if not line["text"].strip():
        return "text"
    if line.get("role") not in _ROLES:
        return "role"
    if any("\x1f" in line[k] for k in ("agent", "session_id", "origin")):
        return "separator"
    for key in ("agent_id", "agent_type", "fork_of"):
        if key in line and not isinstance(line[key], str):
            return key
    if type(line.get("sidechain", False)) is not bool:
        return "sidechain"
    if "session_uid" in line and not sessions.valid_uid(line["session_uid"]):
        return "session_uid"
    aliases = line.get("aliases", [])
    if not isinstance(aliases, list) or not all(
            isinstance(pair, list) and len(pair) == 2
            and all(isinstance(x, str) for x in pair) for pair in aliases):
        return "aliases"
    try:
        json.dumps(line, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, UnicodeError):
        return "encoding"
    return None


# --------------------------------------------------------------------- batches

class Batches:
    """Collects redacted records and writes them out as immutable batch files.

    One instance serves one destination. ``policy`` (None: allow all) is
    checked before anything else; ``rewrite_home`` writes a leading home
    directory in ``cwd`` and ``origin`` as ``~``; a batch is flushed before
    it would pass ``max_bytes`` encoded bytes (newlines included) or
    BATCH_LINES lines. A single record whose line alone is over
    ``max_bytes`` is never split: with ``refuse_oversize`` it is refused
    (counted, and recorded in the state so it is not collected again),
    otherwise it goes in a batch of its own. With ``contract`` (an http
    destination) ``cwd`` and ``origin`` always go as strings, and a record
    the hub would refuse (``contract_problem``) is never queued: it is
    counted and recorded in ``dropped`` as ``invalid:<why>``."""

    def __init__(self, state: State, outbox: Path, dry_run: bool,
                 prefix: str = "", *, policy: "policy_mod.Policy | None" = None,
                 rewrite_home: bool = False, max_bytes: int | None = None,
                 refuse_oversize: bool = False, contract: bool = False) -> None:
        self.state = state
        self.outbox = outbox
        self.dry_run = dry_run
        # Prepended to every batch file name, e.g. a job id, so the name on
        # the hub (and in its .processed archive) says what the batch holds.
        self.prefix = prefix
        self.policy = policy
        self.rewrite_home = rewrite_home
        self.max_bytes = MAX_BATCH_BYTES if max_bytes is None else max_bytes
        self.refuse_oversize = refuse_oversize
        self.contract = contract
        self.invalid: Counter[str] = Counter()
        self.home = os.path.expanduser("~")
        self.machine = config.machine_id()
        self.pending: list[tuple[str, str]] = []   # (hash, json line)
        # Beside each pending line: the path the policy judged it by.
        self.pending_projects: list[str | None] = []
        self.pending_bytes = 0
        self.seen: set[str] = set()
        self.new = 0
        self.files = 0
        self.redacted: Counter[str] = Counter()
        self.denied: Counter[str] = Counter()
        self.oversized = 0
        self._seq = 0
        # Names never repeat: a clock tick and a pid are not enough, since
        # two runs in one second with a recycled pid would overwrite a batch
        # the hub has not read yet.
        self._stamp = "%s-%d-%s" % (
            datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            os.getpid(), uuid.uuid4().hex[:6])

    def _wire_path(self, value: str, found: Counter) -> str:
        """``cwd``/``origin`` as they go on the wire: secrets redacted and,
        when enabled, the home directory written as ``~``."""
        if not isinstance(value, str) or not value:
            return value
        clean, hits = redact.redact(value)
        found.update(hits)
        if self.rewrite_home:
            clean = redact.home_tilde(clean, self.home)
        return clean

    def add(self, *, agent: str, origin: str, session_id: str, cwd: str,
            timestamp: str, role: str, text: str,
            session_uid: str | None = None,
            aliases: tuple | list = (),
            agent_id: str | None = None,
            agent_type: str | None = None,
            sidechain: bool = False,
            fork_of: str | None = None,
            extra: dict | None = None) -> str:
        """Queue one record (redacted here) and return its hash, whether it
        was new or already sent. ``extra`` adds fields to the wire line (a
        hub ignores fields it does not know); it never replaces a core one,
        and its string values are redacted like the text. A record the
        policy refuses is counted and not queued (its hash is still
        returned, and it is collected again if the policy later allows it)."""
        if self.policy is not None:
            why = self.policy.denies(agent, cwd, origin)
            if why:
                self.denied[why] += 1
                text, _found = redact.redact(text)
                return portable_hash(agent, origin, session_id, timestamp, role, text)
        # Unconditional: this is the one place text leaves the machine.
        text, found = redact.redact(text)
        # The identity is taken from the record as it is on this machine
        # (before the wire rewrites below), so it never changes for records
        # already shipped.
        digest = portable_hash(agent, origin, session_id, timestamp, role, text)
        if digest in self.seen or self.state.known(digest):
            return digest
        # Records shipped before the hash stopped including the file path are
        # recorded under the old value: honour them so upgrading re-sends
        # nothing.
        legacy = record_hash(agent, origin, session_id, timestamp, role, text)
        if legacy != digest and self.state.known(legacy):
            return digest
        self.seen.add(digest)
        wire_origin = self._wire_path(origin, found)
        line = {
            "v": FORMAT, "machine": self.machine, "agent": agent,
            "origin": wire_origin, "session_id": session_id,
            "cwd": self._wire_path(cwd, found),
            "timestamp": timestamp, "role": role, "text": text,
            # Derived from the origin as sent, which is what a hub derives
            # it from when it checks the claim.
            "session_uid": session_uid or sessions.derive_uid(
                agent, self.machine, session_id, wire_origin),
        }
        if aliases:
            line["aliases"] = [_redact_values(list(pair), found) for pair in aliases]
        # Optional wire keys, present only when set: an old hub ignores them
        # and a line without them is still valid FORMAT 1.
        # Shape-checked (as the hub does) and redacted like any other string that leaves the machine.
        for key, value, clean in (
                ("agent_id", agent_id, clean_agent_id),
                ("agent_type", agent_type, clean_agent_type),
                ("fork_of", fork_of, clean_session_ref)):
            label = _label(value, found, clean)
            if label and not (key == "fork_of" and label == session_id):
                line[key] = label
        if sidechain:
            line["sidechain"] = True
        for key, value in (extra or {}).items():
            if key not in line:
                line[key] = _redact_values(value, found)
        if self.contract:
            for key in ("cwd", "origin"):
                if not isinstance(line[key], str):
                    line[key] = ""
            why = contract_problem(line)
            if why:
                self.invalid[why] += 1
                if not self.dry_run:
                    self.state.drop(digest, f"invalid:{why}")
                return digest
        encoded = json.dumps(line, ensure_ascii=False)
        size = len(encoded.encode("utf-8")) + 1   # with its newline
        if size > self.max_bytes and self.refuse_oversize:
            self.oversized += 1
            if not self.dry_run:
                self.state.drop(digest, "oversized", size)
            return digest
        self.new += 1
        self.redacted.update(found)
        if self.dry_run:
            return digest
        if self.pending and self.pending_bytes + size > self.max_bytes:
            self.flush()
        self.pending.append((digest, encoded))
        self.pending_projects.append(cwd or origin or None)
        self.pending_bytes += size
        if len(self.pending) >= BATCH_LINES or self.pending_bytes >= self.max_bytes:
            self.flush()
        return digest

    def flush(self) -> None:
        if not self.pending:
            return
        self._seq += 1
        name = f"{self.prefix}{self._stamp}-{self._seq:04d}.jsonl"
        _write_batch(self.outbox, name, [line for _, line in self.pending])
        # Queue only after the file exists: a crash in between leaves a batch
        # with unqueued hashes, which costs a duplicate upload, never a loss.
        self.state.queue([d for d, _ in self.pending], name, self.pending_projects)
        self.files += 1
        self.pending = []
        self.pending_projects = []
        self.pending_bytes = 0


def _write_batch(outbox: Path, name: str, lines: list[str]) -> Path:
    """Write ``lines`` as ``outbox/name`` atomically (0600, fsynced)."""
    final = outbox / name
    part = outbox / f".{name}.part"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    with os.fdopen(os.open(part, flags, 0o600), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(part, final)
    return final


class Fanout:
    """Hands each collected record to every destination's Batches."""

    def __init__(self, sinks: list[Batches]) -> None:
        self.sinks = sinks

    def add(self, **record) -> str:
        digest = ""
        for sink in self.sinks:
            digest = sink.add(**record) or digest
        return digest

    def flush(self) -> None:
        for sink in self.sinks:
            sink.flush()


def _label(value: object, counter: Counter, clean=clean_agent_id) -> str | None:
    """An optional wire label, kept only in the shape the hub accepts (at
    most 64 characters of its charset; a fork id up to 128), then redacted;
    anything else is dropped."""
    value = clean(value)
    if value:
        return _redact_values(value, counter)
    return None


def _redact_values(value, counter: Counter):
    """Redact every string inside a JSON-shaped value."""
    if isinstance(value, str):
        clean, found = redact.redact(value)
        counter.update(found)
        return clean
    if isinstance(value, dict):
        return {k: _redact_values(v, counter) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_values(v, counter) for v in value]
    return value


def migrate_portable(state: State) -> int:
    """One-time upgrade of ``ship.db``: alias every record already shipped (or
    queued) under its path-independent hash.

    Before this, the hash included the transcript's path, and the old path
    cannot be recovered once a file has moved. So while the files still sit
    where they were shipped from, each record's old hash is looked up and its
    portable hash recorded beside it. Records not found are simply new.
    Idempotent; the flag is set only when the pass completes. Run it before
    moving transcripts (`ship --migrate-keys`); skipping it costs a re-upload
    of the moved sessions, which the hub then deduplicates by content.
    """
    if state.get("portable_migrated", "") == "1":
        return 0
    added = 0
    for adapter in adapters.available_adapters():
        if adapter.name == "inbox":
            continue
        for record in adapter.records():
            if textproc.is_injection(record.text):
                continue
            text, _found = redact.redact(record.text)
            args = (record.agent, record.origin, record.session_id,
                    record.timestamp, record.role, text)
            legacy, portable = record_hash(*args), portable_hash(*args)
            if legacy == portable:
                continue
            row = state.db.execute(
                "SELECT 1 FROM shipped WHERE hash = ?", (legacy,)).fetchone()
            if row:
                cur = state.db.execute(
                    "INSERT OR IGNORE INTO shipped(hash) VALUES (?)", (portable,))
            else:
                batch = state.db.execute(
                    "SELECT batch FROM queued WHERE hash = ?", (legacy,)).fetchone()
                if not batch:
                    continue
                cur = state.db.execute(
                    "INSERT OR IGNORE INTO queued(hash, batch) VALUES (?, ?)",
                    (portable, batch[0]))
            added += cur.rowcount
    state.db.commit()
    state.set("portable_migrated", "1")
    return added


def _outbox(dest: str | None = None) -> Path:
    path = config.outbox_dir(dest)
    path.mkdir(parents=True, exist_ok=True)
    if not config.WINDOWS:
        path.chmod(0o700)
    return path


# ------------------------------------------------------------------- transport

def upload(files: list[Path], dest: str, key: str | None) -> bool:
    """Send batch files with rsync; each source is removed once delivered.

    The destination is an rsync target such as ``ahub@host:``. The hub pins
    the directory with rrsync, so the remote path is relative and usually
    empty. This is the only function that touches the network; tests swap it.
    """
    if dest.startswith("-"):
        print("ship: refusing a destination that looks like an option",
              file=sys.stderr)
        return False
    ssh = "ssh -o BatchMode=yes -o ConnectTimeout=20"
    if key:
        ssh += f" -i {shlex.quote(key)} -o IdentitiesOnly=yes"
    for start in range(0, len(files), UPLOAD_GROUP):
        group = [str(f) for f in files[start:start + UPLOAD_GROUP]]
        argv = ["rsync", "-e", ssh, "--remove-source-files", "--timeout=60",
                "--", *group, dest]
        try:
            done = subprocess.run(argv, stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True)
        except OSError as exc:
            print(f"ship: cannot run rsync: {exc}", file=sys.stderr)
            return False
        if done.returncode != 0:
            lines = (done.stderr or "").strip().splitlines()
            print(f"ship: rsync failed ({done.returncode}): "
                  f"{lines[-1] if lines else 'no output'}", file=sys.stderr)
            return False
    return True


# ------------------------------------------------------------- re-checking


def batch_lines(text: str) -> list[str]:
    """The records of a batch file, split as the hub splits them: on
    ``\\n`` only, one trailing newline allowed. Not ``str.splitlines``,
    which also breaks on U+2028, U+2029, U+0085 and others that
    ``json.dumps(ensure_ascii=False)`` writes raw inside a string."""
    if not text:
        return []
    return text.removesuffix("\n").split("\n")

def recheck(state: State, outbox: Path, files: list[Path],
            policy: "policy_mod.Policy", contract: bool = False
            ) -> tuple[list[Path], Counter]:
    """Apply ``policy`` to batches already waiting in the outbox.

    A batch whose every line is still allowed is sent as it is (same bytes,
    so a retry keeps its idempotency key). Otherwise the refused lines are
    taken out: the allowed ones (byte for byte) go into a new batch with
    their hashes, the refused hashes leave the queue and are recorded as
    dropped (so they are collected again if the policy later allows them),
    and the old file is deleted. Returns the files to send and the per-reason
    count of dropped records."""
    keep: list[Path] = []
    dropped: Counter[str] = Counter()
    for path in files:
        try:
            lines = batch_lines(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError):
            keep.append(path)   # the upload reports it
            continue
        hashes = state.line_hashes(path.name)
        mapped = len(hashes) == len(lines)
        projects = state.line_projects(path.name) if mapped else {}
        verdicts = []
        for i, line in enumerate(lines):
            try:
                rec = json.loads(line)
            except ValueError:
                rec = None
            if not isinstance(rec, dict):
                verdicts.append("unreadable")
                continue
            why = _line_verdict(policy, rec, projects.get(i))
            if not why and contract:
                bad = contract_problem(rec)
                why = f"invalid:{bad}" if bad else None
            verdicts.append(why)
        if not any(verdicts):
            keep.append(path)
            continue
        allowed = [(i, line) for i, (line, why) in enumerate(zip(lines, verdicts))
                   if not why]
        for i, why in enumerate(verdicts):
            if why:
                dropped[why] += 1
                if mapped and i in hashes:
                    reason = why if why.startswith("invalid:") else f"policy:{why}"
                    state.drop(hashes[i], reason, commit=False)
        new_path = None
        if allowed:
            name = f"{path.stem}-p{uuid.uuid4().hex[:6]}.jsonl"
            new_path = _write_batch(outbox, name, [line for _, line in allowed])
        state.forget_batch(path.name)
        if new_path is not None and mapped:
            state.queue([hashes[i] for i, _ in allowed], new_path.name,
                        [projects.get(i) for i, _ in allowed], commit=False)
        # Unmapped (a batch queued before line tracking): its allowed lines
        # still go, untracked, and are collected once more later; the hub
        # deduplicates them.
        state.db.commit()
        path.unlink(missing_ok=True)
        if new_path is not None:
            keep.append(new_path)
    return sorted(keep), dropped


def _line_verdict(policy: "policy_mod.Policy", rec: dict,
                  project: str | None) -> str | None:
    """The policy's verdict on one waiting line. The path recorded when it
    was queued is used when there is one: on the wire a home may be ``~``
    whoever's it was. Without it, a wire path starting with ``~`` cannot be
    told apart from another user's home, so it is refused (its record is
    collected again, and judged afresh, if the policy allows it)."""
    agent = rec.get("agent")
    if project is not None:
        return policy.denies(agent, project, None)
    cwd, origin = rec.get("cwd"), rec.get("origin")
    wire = cwd if isinstance(cwd, str) and cwd else origin
    if isinstance(wire, str) and wire.startswith("~") and "*" not in policy.projects:
        return policy.denies(agent, None, None)   # "agent", else "project"
    return policy.denies(agent, cwd, origin)


# ------------------------------------------------------------------------- run

def _prefix(dest: config.Destination | None) -> str:
    if dest is None or dest.name == config.SSH_DESTINATION:
        return "ship"
    return f"ship[{dest.name}]"


def rewrite_home(dest: config.Destination) -> bool:
    """Whether ``dest`` gets ``~`` for the home directory in cwd/origin: on
    for http destinations, and for the ssh destination only with
    AGENT_HISTORY_SHIP_TILDE_HOME=1 (so an existing hub keeps receiving the
    paths it always has)."""
    if dest.kind == "http":
        return True
    return config._truthy("AGENT_HISTORY_SHIP_TILDE_HOME")


def load_policy(path: str | None = None) -> "policy_mod.Policy | None":
    """The policy named by ``path`` (``--policy``) or
    AGENT_HISTORY_SHIP_POLICY; None when neither is set. Raises PolicyError."""
    source = Path(path).expanduser() if path else config.ship_policy_path()
    return policy_mod.load(source) if source else None


def policy_source(dest: config.Destination, cli_path: str | None = None,
                  explicit: bool = False) -> tuple[Path | None, str]:
    """Which policy file applies to ``dest``, and from where.

    - ``--policy FILE``: every http destination being shipped; the ssh
      destination only when it is named with ``--to ssh`` (``explicit``).
    - ``AGENT_HISTORY_SHIP_POLICY_<NAME>``: that destination only. This is
      the one way to give the ssh destination a policy from the
      environment (``AGENT_HISTORY_SHIP_POLICY_SSH``).
    - ``AGENT_HISTORY_SHIP_POLICY``: every http destination without its own.

    So a policy written for a new http hub never narrows what the existing
    ssh hub receives, nor rewrites the batches already waiting for it."""
    if cli_path and (dest.kind == "http" or explicit):
        return Path(cli_path).expanduser(), "--policy"
    own = config.ship_policy_path(dest.name)
    if own:
        return own, config.ship_policy_var(dest.name)
    if dest.kind == "http":
        shared = config.ship_policy_path()
        if shared:
            return shared, config.ship_policy_var()
    return None, ""


def policy_for(dest: config.Destination, cli_path: str | None = None,
               explicit: bool = False) -> "policy_mod.Policy | None":
    """The policy for ``dest`` (see ``policy_source``), None when it has
    none. Raises PolicyError for a file that cannot be used."""
    path, _origin = policy_source(dest, cli_path, explicit)
    return policy_mod.load(path) if path else None


def ssh_policy() -> "policy_mod.Policy | None":
    """The ssh destination's policy (AGENT_HISTORY_SHIP_POLICY_SSH), used by
    `sync`, which ships only there."""
    return policy_for(config.Destination(config.SSH_DESTINATION, "ssh", ""))


def policy_line(dest: config.Destination) -> str:
    """One line for `doctor`: which policy ``dest`` uses."""
    try:
        path, origin = policy_source(dest)
        if not path:
            return (f"{dest.name}: none (ships nothing)" if dest.kind == "http"
                    else f"{dest.name}: none (ships everything; "
                         f"{config.ship_policy_var(dest.name)} to set one)")
        policy_mod.load(path)
        return f"{dest.name}: {path} ({origin})"
    except policy_mod.PolicyError as exc:
        return f"{dest.name}: INVALID — {exc}"


def run(dry_run: bool = False, backfill: bool = False,
        migrate_only: bool = False, policy_path: str | None = None,
        only: str | None = None, status: bool = False) -> int:
    from . import trigger

    try:
        dests = config.destinations()
    except config.DestinationError as exc:
        print(f"ship: {exc}", file=sys.stderr)
        return 1
    if only:
        dests = [d for d in dests if d.name == only]
        if not dests:
            print(f"ship: no destination named {only!r} is configured",
                  file=sys.stderr)
            return 1
    if status:
        return show_status(dests)
    if not dests and not dry_run and not migrate_only:
        print("ship: AGENT_HISTORY_HUB_INGEST is not set (an rsync "
              "destination such as ahub@host:), nor AGENT_HISTORY_HUB_URL",
              file=sys.stderr)
        return 1
    if dry_run:
        # With nothing configured, preview what the ssh destination would get.
        return _run_locked(dests or [config.Destination(
            config.SSH_DESTINATION, "ssh", "")], True, backfill, policy_path, only)
    config.ensure_data_home()
    with trigger._exclusive(config.ship_lock_path()) as acquired:
        if not acquired:
            print("ship: another run is in progress; skipping")
            return 0
        config.secure_file(config.ship_lock_path())
        if migrate_only:
            state = State.open(writable=True)
            try:
                print(f"ship: aliased {migrate_portable(state)} record(s) "
                      "under path-independent keys")
            finally:
                state.close()
            return 0
        return _run_locked(dests, False, backfill, policy_path, only)


class _Plan:
    def __init__(self, dest, state, outbox, batches, policy) -> None:
        self.dest, self.state, self.outbox, self.batches = dest, state, outbox, batches
        self.policy = policy


def _backfill_start(state: State, policy: "policy_mod.Policy | None",
                    dry_run: bool) -> int:
    """Where this destination's backfill resumes. Rows past the watermark
    were judged under the policy in force then; when the policy changes, the
    watermark goes back to 0 so rows it denied are judged again (rows
    already sent are known and skipped)."""
    digest = policy.digest() if policy else "none"
    if state.get("policy_digest", "none") != digest:
        if not dry_run:
            state.set("backfill_id", "0")
            state.set("policy_digest", digest)
        return 0
    return int(state.get("backfill_id"))


def _run_locked(dests: list[config.Destination], dry_run: bool, backfill: bool,
                policy_path: str | None = None, only: str | None = None) -> int:
    failed = False
    plans: list[_Plan] = []
    starts: list[int] = []
    if policy_path and not only and any(d.kind == "ssh" for d in dests):
        print(f"{_prefix(None)}: --policy applies to http destinations; the ssh "
              "destination takes one only with --to ssh (or "
              f"{config.ship_policy_var(config.SSH_DESTINATION)})")
    try:
        for dest in dests:
            try:
                policy = policy_for(dest, policy_path, explicit=only == dest.name)
            except policy_mod.PolicyError as exc:
                # Fail closed: a broken policy never means "ship all".
                print(f"{_prefix(dest)}: {exc}; nothing shipped here", file=sys.stderr)
                failed = True
                continue
            if dest.kind == "http" and policy is None:
                print(f"{_prefix(dest)}: no ship policy (--policy, "
                      f"{config.ship_policy_var(dest.name)} or "
                      f"{config.ship_policy_var()}); an http destination ships "
                      "nothing without one", file=sys.stderr)
                failed = True
                continue
            state = State.open(writable=not dry_run, dest=dest.name)
            outbox = config.outbox_dir(dest.name)
            if not dry_run:
                outbox = _outbox(dest.name)
                for stale in outbox.glob(".*.part"):  # an interrupted write
                    stale.unlink(missing_ok=True)
                # A previous run may have delivered files and died before it
                # could record that (http: only what has a receipt).
                state.settle(outbox, receipts=dest.kind == "http")
                migrate_portable(state)
            if backfill:
                starts.append(_backfill_start(state, policy, dry_run))
            batches = Batches(state, outbox, dry_run, policy=policy,
                              rewrite_home=rewrite_home(dest),
                              refuse_oversize=dest.kind == "http",
                              contract=dest.kind == "http")
            plans.append(_Plan(dest, state, outbox, batches, policy))
        if not plans:
            return 1

        fan = Fanout([p.batches for p in plans])
        _collect(fan)
        watermark = None
        if backfill:
            watermark = _collect_index(fan, min(starts))
        fan.flush()
        if watermark is not None and not dry_run:
            for p in plans:
                p.state.set("backfill_id", str(watermark))

        for p in plans:
            if not _report_and_deliver(p, dry_run):
                failed = True
        return 1 if failed else 0
    finally:
        for p in plans:
            p.state.close()


def _report_and_deliver(p: _Plan, dry_run: bool) -> bool:
    name, batches, outbox = _prefix(p.dest), p.batches, p.outbox
    leftovers = (sorted(outbox.glob("*.jsonl")) if outbox.is_dir() else [])
    verb = "would ship" if dry_run else "queued"
    print(f"{name}: {batches.new} new record(s) {verb}"
          + ("" if dry_run else f" in {batches.files} batch(es)"))
    if batches.redacted:
        print("  redacted: " + ", ".join(
            f"{n} {cls}" for cls, n in batches.redacted.most_common()))
    if batches.denied:
        print(f"  not allowed by the ship policy: {sum(batches.denied.values())} "
              "(" + ", ".join(f"{n} by {why}" for why, n in
                              batches.denied.most_common()) + ")")
    if batches.invalid:
        print(f"  not sent, the hub would refuse them: {sum(batches.invalid.values())} "
              "(" + ", ".join(f"{n} {why}" for why, n in batches.invalid.most_common())
              + ")")
    if batches.oversized:
        print(f"  refused {batches.oversized} record(s) whose line alone is over "
              f"{batches.max_bytes} bytes (never split; see `ship --status`)")
    if dry_run:
        if leftovers:
            print(f"  {len(leftovers)} batch(es) already waiting in the outbox")
        return True
    if not leftovers:
        return True
    ok, done, remaining = deliver_to(p.state, outbox, p.dest, p.policy, leftovers)
    print(f"{name}: uploaded {done} batch(es)"
          + (f"; {remaining} left in the outbox for the next run"
             if remaining else ""))
    return ok and not remaining


def deliver_to(state: State, outbox: Path, dest: config.Destination,
               policy: "policy_mod.Policy | None",
               leftovers: list[Path] | None = None) -> tuple[bool, int, int]:
    """Send what waits in ``dest``'s outbox, policy re-checked first."""
    if leftovers is None:
        leftovers = sorted(outbox.glob("*.jsonl"))
    if dest.kind == "http":
        if policy is None:   # default deny, even for batches queued earlier
            return False, 0, len(leftovers)
        return deliver_http(state, outbox, dest, policy, leftovers)
    return deliver(state, outbox, dest.target, leftovers, policy=policy,
                   key=dest.key)


def deliver(state: State, outbox: Path, dest: str | None,
            leftovers: list[Path] | None = None, *,
            policy: "policy_mod.Policy | None" = None,
            key: str | None = None) -> tuple[bool, int, int]:
    """Upload every batch waiting in the outbox and settle what arrived.

    Returns ``(ok, batches settled, batches still waiting)``. A failed upload
    leaves the batches in place; the next run sends them. With ``policy``,
    waiting batches are re-checked against it first.
    """
    if leftovers is None:
        leftovers = sorted(outbox.glob("*.jsonl"))
    if policy is not None and leftovers:
        leftovers, dropped = recheck(state, outbox, leftovers, policy)
        _report_dropped(dropped)
    ok = True
    if leftovers:
        try:
            ok = bool(dest) and upload(leftovers, dest, key or config.hub_key())
        except Exception as exc:  # noqa: BLE001 - a transport must not lose state
            print(f"ship: upload failed: {exc}", file=sys.stderr)
            ok = False
        if ok:
            for batch in leftovers:  # delivered, whether or not the transport removed them
                batch.unlink(missing_ok=True)
    done = state.settle(outbox)
    remaining = len(list(outbox.glob("*.jsonl")))
    return ok, done, remaining


def _report_dropped(dropped: Counter) -> None:
    if dropped:
        print(f"  dropped from waiting batches by the ship policy: "
              f"{sum(dropped.values())} record(s) ("
              + ", ".join(f"{n} by {why}" for why, n in dropped.most_common()) + ")")


def deliver_http(state: State, outbox: Path, dest: config.Destination,
                 policy: "policy_mod.Policy", leftovers: list[Path]
                 ) -> tuple[bool, int, int]:
    """POST each waiting batch; settle only on a matching receipt.

    - 200 with ``sha256`` equal to the body's: settled (receipt recorded,
      hashes shipped, file removed). ``duplicate`` true counts the same.
    - 413: split in two halves, each queued and sent in its place, down to
      single lines; a single line still refused is renamed
      ``*.jsonl.too-big``, its record recorded in ``dropped`` as ``too_big``
      (never collected again), and held.
    - 422 / 400 / a 200 whose receipt does not match: held and retried only
      after a growing back-off (REJECT_BACKOFF), so it never loops. A 422
      that names the machine is shown as a likely machine id mismatch.
    - 503 (``vault_locked``), 401/403, other statuses and connection
      errors: everything stays for the next run, which stops here.
    """
    from . import ship_http

    name = _prefix(dest)
    leftovers, dropped = recheck(state, outbox, leftovers, policy, contract=True)
    _report_dropped(dropped)
    ok, settled, now = True, 0, time.time()
    work = deque(leftovers)
    while work:
        path = work.popleft()
        try:
            body = path.read_bytes()
        except OSError:
            continue
        sha = ship_http.body_sha256(body)
        if state.receipt_for(sha):
            # Settled before a crash could remove the file: nothing to send.
            state.settle_batch(path.name, sha, len(body), None, True)
            path.unlink(missing_ok=True)
            settled += 1
            continue
        held = state.held(path.name)
        if held and held[3] > now:
            ok = False
            continue
        try:
            reply = ship_http.post_batch(dest, body)
        except ship_http.TransportError as exc:
            print(f"{name}: {exc}; nothing sent", file=sys.stderr)
            ok = False
            break
        status, data = reply.status, reply.body or {}
        if status == 200 and isinstance(data.get("sha256"), str) \
                and data["sha256"].lower() == sha:
            records = data.get("records") if isinstance(data.get("records"), int) else None
            state.settle_batch(path.name, sha, len(body), records,
                               data.get("duplicate") is True)
            path.unlink(missing_ok=True)
            settled += 1
            continue
        if status == 413:
            halves = split_batch(state, outbox, path)
            if halves:
                print(f"{name}: {path.name}: too big for the hub ({len(body)} "
                      "bytes); split in two and sent again")
                work.extendleft(reversed(halves))
                continue
        ok = False
        if status is None:
            print(f"{name}: hub unreachable ({reply.error}); batches kept for "
                  "the next run", file=sys.stderr)
            break
        if status == 200:
            n = state.hold(path.name, "bad_receipt", "receipt sha256 did not match",
                           retry=True)
            print(f"{name}: {path.name}: the hub's receipt did not match the batch; "
                  f"kept, retried later (attempt {n})", file=sys.stderr)
        elif status == 413:   # a single line: nothing left to split
            path.rename(path.with_name(path.name + TOO_BIG))
            for digest in state.line_hashes(path.name).values():
                state.drop(digest, "too_big", len(body), commit=False)
            state.forget_batch(path.name)
            state.hold(path.name, "too_big", f"HTTP 413 at {len(body)} bytes",
                       retry=False)
            print(f"{name}: {path.name}: the hub refused one record as too big "
                  f"({len(body)} bytes); kept as {path.name}{TOO_BIG}, not resent",
                  file=sys.stderr)
        elif status in (400, 422):
            detail = f"HTTP {status}" + (f" {reply.error}" if reply.error else "")
            n = state.hold(path.name, "rejected", detail, retry=True)
            print(f"{name}: {path.name}: refused by the hub ({detail}); kept, "
                  f"retried after a back-off (attempt {n}); see `ship --status`",
                  file=sys.stderr)
            if status == 422:
                print(f"{name}: {machine_hint()}", file=sys.stderr)
        elif status == 503:
            print(f"{name}: hub unavailable ({reply.error or 'HTTP 503'}); "
                  "batches kept for the next run", file=sys.stderr)
            break
        elif status in (401, 403):
            print(f"{name}: the hub refused the token (HTTP {status}); "
                  "batches kept", file=sys.stderr)
            break
        else:
            print(f"{name}: unexpected HTTP {status}"
                  + (f" ({reply.error})" if reply.error else "")
                  + "; batches kept", file=sys.stderr)
            break
    remaining = len(list(outbox.glob("*.jsonl")))
    return ok, settled, remaining


def split_batch(state: State, outbox: Path, path: Path) -> list[Path] | None:
    """Replace a waiting batch the hub called too big by its two halves,
    each line byte for byte, with the queue moved over line by line. None
    for a batch of one line (nothing to split). A batch queued before line
    tracking is split too; its records leave the queue and are collected
    again later (the hub deduplicates them)."""
    try:
        lines = batch_lines(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError):
        return None
    if len(lines) < 2:
        return None
    hashes = state.line_hashes(path.name)
    mapped = len(hashes) == len(lines)
    projects = state.line_projects(path.name) if mapped else {}
    mid = len(lines) // 2
    halves = []
    for tag, lo, hi in (("a", 0, mid), ("b", mid, len(lines))):
        name = f"{path.stem}-{tag}{uuid.uuid4().hex[:6]}.jsonl"
        halves.append((_write_batch(outbox, name, lines[lo:hi]), lo, hi))
    state.forget_batch(path.name)
    if mapped:
        for half, lo, hi in halves:
            state.queue([hashes[i] for i in range(lo, hi)], half.name,
                        [projects.get(i) for i in range(lo, hi)], commit=False)
    state.db.commit()
    path.unlink(missing_ok=True)
    return [h for h, _, _ in halves]


def machine_hint() -> str:
    """Shown with a 422. SessionHull answers every invalid batch with the
    same ``invalid_batch``, and the lines this client writes are valid by
    construction, so the likely cause is a token for another machine id."""
    return ("hub refused: machine mismatch? This machine ships as "
            f"'{config.machine_id()}' (AGENT_HISTORY_MACHINE, else the host "
            "name); the hub's ingest token must belong to that machine id "
            "(for SessionHull: `shull machine add <that id>`)")


# ------------------------------------------------------------------ status

def destination_status(dest: config.Destination) -> dict:
    """What waits, what is held and what was received, for one destination,
    read without creating anything."""
    out: dict = {"name": dest.name, "kind": dest.kind, "target": dest.target}
    outbox = config.outbox_dir(dest.name)
    out["waiting_batches"] = (len(list(outbox.glob("*.jsonl")))
                              if outbox.is_dir() else 0)
    path = config.ship_state_path(dest.name)
    out.update(queued=0, shipped=0, held=[], refused_oversized=0, refused_too_big=0,
               refused_invalid=0,
               dropped_by_policy=0, last_receipt=None)
    if not path.exists():
        return out
    db = sqlite3.connect(f"file:{urllib.parse.quote(str(path))}?mode=ro", uri=True)
    try:
        def scalar(sql, *args):
            try:
                return db.execute(sql, args).fetchone()[0]
            except sqlite3.Error:
                return None
        out["queued"] = scalar("SELECT count(*) FROM queued") or 0
        out["shipped"] = scalar("SELECT count(*) FROM shipped") or 0
        out["refused_oversized"] = scalar(
            "SELECT count(*) FROM dropped WHERE reason = 'oversized'") or 0
        out["refused_too_big"] = scalar(
            "SELECT count(*) FROM dropped WHERE reason = 'too_big'") or 0
        out["refused_invalid"] = scalar(
            "SELECT count(*) FROM dropped WHERE reason LIKE 'invalid:%'") or 0
        out["dropped_by_policy"] = scalar(
            "SELECT count(*) FROM dropped WHERE reason LIKE 'policy:%'") or 0
        out["last_receipt"] = scalar("SELECT max(received_at) FROM receipts")
        try:
            out["held"] = [
                {"batch": b, "status": st, "detail": d, "attempts": a,
                 "retry_at": (None if na == float("inf") else
                              datetime.datetime.fromtimestamp(
                                  na, datetime.timezone.utc).isoformat(timespec="seconds"))}
                for b, st, d, a, na in db.execute(
                    "SELECT batch, status, detail, attempts, next_at FROM held "
                    "ORDER BY batch")]
        except sqlite3.Error:
            pass
    finally:
        db.close()
    return out


def status_lines(dests: list[config.Destination]) -> list[str]:
    lines = []
    for dest in dests:
        st = destination_status(dest)
        lines.append(
            f"{dest.name} ({dest.kind} {dest.target}): "
            f"{st['waiting_batches']} batch(es) waiting, {st['queued']} record(s) "
            f"queued, {st['shipped']} shipped"
            + (f", last receipt {st['last_receipt']}" if st["last_receipt"] else ""))
        if st["refused_oversized"]:
            lines.append(f"  {st['refused_oversized']} record(s) refused as over "
                         f"{MAX_BATCH_BYTES} bytes")
        if st["refused_too_big"]:
            lines.append(f"  {st['refused_too_big']} record(s) refused by the hub "
                         "as too big (HTTP 413 on a single line)")
        if st["refused_invalid"]:
            lines.append(f"  {st['refused_invalid']} record(s) not sent: the hub "
                         "would refuse them (not a transcript, or malformed)")
        if st["dropped_by_policy"]:
            lines.append(f"  {st['dropped_by_policy']} record(s) dropped from "
                         "waiting batches by the ship policy")
        for h in st["held"]:
            lines.append(f"  HELD {h['batch']}: {h['status']} ({h['detail']}), "
                         f"{h['attempts']} attempt(s), "
                         + ("never resent" if h["retry_at"] is None
                            else f"next try after {h['retry_at']}"))
            if h["status"] == "rejected" and h["detail"].startswith("HTTP 422"):
                lines.append(f"    {machine_hint()}")
    return lines


def show_status(dests: list[config.Destination]) -> int:
    if not dests:
        print("ship: no destination configured")
        return 0
    for line in status_lines(dests):
        print(line)
    return 0


def _collect(batches) -> None:
    """Records from every local adapter. The inbox is excluded: a hub's own
    queue is other machines' history, not this one's to re-ship."""
    for adapter in adapters.available_adapters():
        if adapter.name == "inbox":
            continue
        for record in adapter.records():
            if textproc.is_injection(record.text):
                continue
            batches.add(agent=record.agent, origin=record.origin,
                        session_id=record.session_id, cwd=record.cwd,
                        timestamp=record.timestamp, role=record.role,
                        text=record.text, aliases=record.aliases,
                        agent_id=record.agent_id, agent_type=record.agent_type,
                        sidechain=record.sidechain, fork_of=record.fork_of)


def _fork_parent_sid(db, uid: str | None) -> str | None:
    """Source session id of the session ``uid`` was forked from, if known."""
    if not uid:
        return None
    try:
        meta = db.execute("SELECT meta FROM sessions WHERE uid = ?",
                          (uid,)).fetchone()
        parent = json.loads(meta[0] or "{}").get("fork_of") if meta else None
        if not parent:
            return None
        row = db.execute("SELECT source_session_id FROM sessions WHERE uid = ?",
                         (parent,)).fetchone()
    except (sqlite3.Error, ValueError):
        return None
    return (row[0] or None) if row else None


def _cached_parent(db, uid: str | None, cache: dict) -> str | None:
    """`_fork_parent_sid`, once per session uid per backfill."""
    if uid not in cache:
        cache[uid] = _fork_parent_sid(db, uid)
    return cache[uid]


def _index_rows(db: sqlite3.Connection, last: int, progress: list[int]):
    """Chunks past the watermark in id order, a page at a time.

    ``progress[0]`` tracks the highest id handed out."""
    while True:
        rows = db.execute(
            f"SELECT {stitch.COLUMNS} FROM chunks WHERE id > ? "
            "ORDER BY id LIMIT ?", (last, BACKFILL_PAGE)).fetchall()
        if not rows:
            return
        for row in rows:
            last = progress[0] = row[0]
            yield stitch.Chunk(*row)


def _collect_index(batches, last: int) -> int | None:
    """Export records already in the local index, past the watermark.

    This covers history whose transcripts the agents have since deleted.
    Chunks are stitched back into whole records first (see ``stitch``), so a
    secret cut by a chunk boundary is redacted whole and the text matches
    what ``ship`` sends for the same record on disk, which the hub then
    dedups. A chunk that cannot be stitched ships alone, its window edges
    guarded against cut-off secret fragments. Only this machine's own chunks
    are exported, never ones merged in from elsewhere. Returns the highest
    chunk id seen; the caller persists it once the batches are safely queued.
    """
    if not config.db_path().exists():
        print("ship: no local index to back-fill from")
        return None
    local = config.machine_id()
    progress = [last]
    db = store.open_for_maintenance()
    links: dict[str, list] = {}
    fork_parents: dict[str, str | None] = {}
    try:
        for rec in stitch.stitch(_index_rows(db, last, progress)):
            c = rec.first
            if c.machine not in (None, local) or not rec.text:
                continue
            uid = c.session_uid
            if uid and uid not in links:
                links[uid] = sessions.links_of(db, uid)
            text = stitch.guard_edges(rec.text, head=not rec.head_anchored,
                                      tail=not rec.tail_anchored)
            batches.add(agent=c.agent, origin=c.origin or "",
                        session_id=c.session_id or "", cwd=c.cwd or "",
                        timestamp=c.timestamp or "", role=c.role or "",
                        text=text, session_uid=uid,
                        aliases=links.get(uid, ()),
                        agent_id=c.agent_id, agent_type=c.agent_type,
                        sidechain=bool(c.sidechain),
                        fork_of=_cached_parent(db, uid, fork_parents))
        return progress[0]
    finally:
        db.close()
