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

A run reads only what changed. Each source file (a transcript, a document)
gets a row in ``ship_sources`` once its records are safely queued: what it
looked like to ``stat``, and for a Claude Code transcript how far it was read.
An unchanged file is skipped; a grown Claude Code transcript is read from that
offset, once a hash shows the bytes before it are the same ones; any other
changed file, and every database, is read whole. The rows only ever save work:
dropping them (``ship --full``, a new version, or once a day, since a stat
cannot show every change) costs a re-read that the record hashes turn into
nothing new. They are not `sync`'s ``files`` rows, which also exist
for a transcript that was indexed but not shipped.

Three rules hold throughout. Any doubt about that saved state means reading
again, never trusting it. A bad record or source is named and passed over, and
tried again next time. Only a failure to write batches, the outbox or
``ship.db`` stops a run.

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
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, Iterator, TypeVar

from . import (__version__, adapters, config, redact, sessions, stitch, store,
               textproc)
from .adapters import clean_agent_id, clean_agent_type, clean_session_ref

T = TypeVar("T")

BATCH_LINES = 2000
FORMAT = 1
UPLOAD_GROUP = 200      # batch files per rsync call (keeps argv short)
BACKFILL_PAGE = 500
# A file touched this recently may change again without its stat showing it
# (timestamps are coarse), so it is looked at again on the next run.
SETTLE_SECONDS = 5.0
CHECKPOINT_SECONDS = 30.0   # how much reading a killed run can lose


def record_hash(agent: str, origin: str, session_id: str, timestamp: str,
                role: str, text: str) -> str:
    """Identity of a shipped record. JSON-encoded so field boundaries cannot
    be forged by text that happens to contain a separator."""
    payload = json.dumps([agent, origin, session_id, timestamp, role, text],
                         ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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
-- Read position per transcript for `sync`: an optimisation only. Correctness
-- never depends on it, because every record is still deduplicated by hash.
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY, size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL,
    offset INTEGER NOT NULL, bridges TEXT NOT NULL DEFAULT '{}');
-- What `ship` has read and queued, per source. `stat` is '' when the source
-- must be looked at again whatever its files look like.
CREATE TABLE IF NOT EXISTS ship_sources (
    key TEXT PRIMARY KEY, stat TEXT NOT NULL, position TEXT NOT NULL);
"""


class State:
    """What has been sent, in a small SQLite file in the data home (0600)."""

    def __init__(self, db: sqlite3.Connection, writable: bool) -> None:
        self.db = db
        self.writable = writable

    @classmethod
    def open(cls, writable: bool) -> "State":
        path = config.ship_state_path()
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
            return cls(db, True)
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
        return self.db.execute(
            "SELECT 1 FROM shipped WHERE hash = ? UNION ALL "
            "SELECT 1 FROM queued WHERE hash = ?", (digest, digest)
        ).fetchone() is not None

    def queue(self, digests: list[str], batch: str) -> None:
        self.db.executemany(
            "INSERT OR IGNORE INTO queued(hash, batch) VALUES (?, ?)",
            [(d, batch) for d in digests])
        self.db.commit()

    def settle(self, outbox: Path) -> int:
        """Promote queued hashes whose batch has left the outbox to shipped.

        A batch file disappears only when rsync (or a test transport) has
        delivered it, so absence is the proof of upload. Returns the number of
        batches settled.
        """
        batches = [row[0] for row in
                   self.db.execute("SELECT DISTINCT batch FROM queued")]
        settled = 0
        for batch in batches:
            if (outbox / batch).exists():
                continue
            self.db.execute(
                "INSERT OR IGNORE INTO shipped(hash) "
                "SELECT hash FROM queued WHERE batch = ?", (batch,))
            self.db.execute("DELETE FROM queued WHERE batch = ?", (batch,))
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

    def begin_read(self, full: bool = False,
                   ) -> tuple[dict[str, tuple[str, dict | None]], str | None]:
        """``(stat, position)`` per source already read, by key, and why this
        run is a full read, if it is.

        A full read forgets the rows and makes them anew. One that was cut
        short goes on from its rows. It is due on request, when another
        version wrote the rows (its readers may have missed something), and
        when the last one is old: no stat shows every change."""
        now = time.time()
        hours = config.ship_full_hours()
        started = self.get("full_read_started", None)
        at = self._past("full_read_at", now)
        why = None
        if full:
            why = "--full"
        elif self.get("ship_sources_version", "") != __version__:
            why = f"first run of {__version__}"
        elif self._past("full_read_started", now) is not None:
            return self._source_rows(), "going on with one that was cut short"
        elif started is not None or at is None:
            why = "the saved time of the last one is missing or not valid"
        elif hours and now - at >= hours * 3600:
            why = f"the last one is over {hours:g} h old"
        if why is None:
            return self._source_rows(), None
        if self.writable:
            self.db.execute("DELETE FROM ship_sources")
            self.db.executemany(
                "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                [("ship_sources_version", __version__),
                 ("full_read_started", repr(now))])
            self.db.commit()
        return {}, why

    def finish_read(self) -> None:
        """Every source has been looked at: a full read, if this was one, is
        complete, and as old as its start."""
        self.db.execute(
            "INSERT OR REPLACE INTO meta(key, value) SELECT 'full_read_at', value "
            "FROM meta WHERE key = 'full_read_started'")
        self.db.execute("DELETE FROM meta WHERE key = 'full_read_started'")
        self.db.commit()

    def _past(self, key: str, now: float) -> float | None:
        """A saved time, or None if it is missing or cannot be one."""
        try:
            at = float(self.get(key, ""))
        except ValueError:
            return None
        return at if 0 <= at <= now else None       # nor is NaN

    def _source_rows(self) -> dict[str, tuple[str, dict | None]]:
        """The saved rows. A damaged one is left out, so its source is read
        whole; as BLOBs, since SQLite refuses a whole query over bad UTF-8."""
        rows = {}
        for key, stat, position in self.db.execute(
                "SELECT CAST(key AS BLOB), CAST(stat AS BLOB), "
                "CAST(position AS BLOB) FROM ship_sources"):
            try:
                value = json.loads(position.decode("utf-8"))
                if value is None or isinstance(value, dict):
                    rows[key.decode("utf-8")] = (stat.decode("utf-8"), value)
            except (ValueError, RecursionError):
                continue
        return rows

    def save_sources(self, rows: list[tuple[str, str, dict | None]]) -> None:
        """Record sources as read. Only once their records are queued."""
        self.db.executemany(
            "INSERT OR REPLACE INTO ship_sources(key, stat, position) "
            "VALUES (?, ?, ?)",
            [(key, stat, json.dumps(position)) for key, stat, position in rows])
        self.db.commit()

    def get(self, key: str, default: str | None = "0") -> str | None:
        """A saved value as text, whatever was stored; ``default`` if none."""
        row = self.db.execute(
            "SELECT CAST(value AS BLOB) FROM meta WHERE key = ?", (key,)).fetchone()
        return (row[0] or b"").decode("utf-8", "replace") if row else default

    def set(self, key: str, value: str) -> None:
        self.db.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))
        self.db.commit()

    def close(self) -> None:
        self.db.close()


# --------------------------------------------------------------------- batches

class BadRecord(ValueError):
    """A record that cannot be hashed or written as a batch line."""


class Batches:
    """Collects redacted records and writes them out as immutable batch files."""

    def __init__(self, state: State, outbox: Path, dry_run: bool,
                 prefix: str = "") -> None:
        self.state = state
        self.outbox = outbox
        self.dry_run = dry_run
        # Prepended to every batch file name, e.g. a job id, so the name on
        # the hub (and in its .processed archive) says what the batch holds.
        self.prefix = prefix
        self.machine = config.machine_id()
        self.pending: list[tuple[str, str]] = []   # (hash, json line)
        self.seen: set[str] = set()
        self.new = 0
        self.files = 0
        self.redacted: Counter[str] = Counter()
        self._seq = 0
        # Names never repeat: a clock tick and a pid are not enough, since
        # two runs in one second with a recycled pid would overwrite a batch
        # the hub has not read yet.
        self._stamp = "%s-%d-%s" % (
            datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            os.getpid(), uuid.uuid4().hex[:6])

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
        and its string values are redacted like the text.

        Raises `BadRecord` when the record itself is at fault, having queued
        nothing; any other error is a failure to read or write state."""
        try:
            # Unconditional: this is the one place text leaves the machine.
            text, found = redact.redact(text)
            digest = portable_hash(agent, origin, session_id, timestamp, role, text)
            # Records shipped before the hash stopped including the file path
            # are recorded under the old value: honour them so upgrading
            # re-sends nothing.
            legacy = record_hash(agent, origin, session_id, timestamp, role, text)
        except Exception as exc:  # noqa: BLE001 - whatever is wrong with it
            raise BadRecord(type(exc).__name__) from exc
        if (digest in self.seen or self.state.known(digest)
                or (legacy != digest and self.state.known(legacy))):
            return digest
        try:
            line = self._line(
                found, agent=agent, origin=origin, session_id=session_id,
                cwd=cwd, timestamp=timestamp, role=role, text=text,
                session_uid=session_uid, aliases=aliases, agent_id=agent_id,
                agent_type=agent_type, sidechain=sidechain, fork_of=fork_of,
                extra=extra)
        except Exception as exc:  # noqa: BLE001
            raise BadRecord(type(exc).__name__) from exc
        self.seen.add(digest)
        self.new += 1
        self.redacted.update(found)
        if self.dry_run:
            return digest
        self.pending.append((digest, line))
        if len(self.pending) >= BATCH_LINES:
            self.flush()
        return digest

    def _line(self, found: Counter, *, agent, origin, session_id, cwd,
              timestamp, role, text, session_uid, aliases, agent_id,
              agent_type, sidechain, fork_of, extra) -> str:
        """The batch line of a record whose ``text`` is already redacted;
        what is redacted here is counted in ``found``."""
        line = {
            "v": FORMAT, "machine": self.machine, "agent": agent,
            "origin": origin, "session_id": session_id, "cwd": cwd,
            "timestamp": timestamp, "role": role, "text": text,
            "session_uid": session_uid or sessions.derive_uid(
                agent, self.machine, session_id, origin),
        }
        if aliases:
            line["aliases"] = [list(pair) for pair in aliases]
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
        encoded = json.dumps(line, ensure_ascii=False)
        encoded.encode("utf-8")     # a lone surrogate must fail here, not in flush
        return encoded

    def flush(self) -> None:
        if not self.pending:
            return
        self._seq += 1
        name = f"{self.prefix}{self._stamp}-{self._seq:04d}.jsonl"
        final = self.outbox / name
        part = self.outbox / f".{name}.part"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        with os.fdopen(os.open(part, flags, 0o600), "w", encoding="utf-8") as fh:
            fh.write("\n".join(line for _, line in self.pending) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(part, final)
        # Queue only after the file exists: a crash in between leaves a batch
        # with unqueued hashes, which costs a duplicate upload, never a loss.
        self.state.queue([d for d, _ in self.pending], name)
        self.files += 1
        self.pending = []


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


def _migratable(adapter, failed: list[str]) -> Iterator[tuple[str, str]]:
    """``(old hash, portable hash)`` of each record on disk. What could not be
    read is named and added to ``failed``."""
    name = f"all of {adapter.name}"
    try:
        for source in _sources(adapter):
            try:
                for record in _guard(source.read):
                    try:
                        if textproc.is_injection(record.text):
                            continue
                        text, _found = redact.redact(record.text)
                        args = (record.agent, record.origin, record.session_id,
                                record.timestamp, record.role, text)
                        hashes = record_hash(*args), portable_hash(*args)
                    except Exception:  # noqa: BLE001
                        continue    # has no hash, so it was never shipped
                    yield hashes
            except adapters.Deferred:
                pass                # what is held back was not shipped either
            except adapters.Unreadable as exc:
                failed.append(_source_key(adapter, source))
                _warn(failed[-1], exc, "its shipped records keep their old keys")
    except adapters.Unreadable as exc:
        failed.append(name)
        _warn(name, exc, "its shipped records keep their old keys")


def migrate_portable(state: State) -> int:
    """One-time upgrade of ``ship.db``: alias every record already shipped (or
    queued) under its path-independent hash.

    Before this, the hash included the transcript's path, and the old path
    cannot be recovered once a file has moved. So while the files still sit
    where they were shipped from, each record's old hash is looked up and its
    portable hash recorded beside it. Records not found are simply new.
    Idempotent; the flag is set only when every source could be read, so the
    next run tries again. Run it before moving transcripts
    (`ship --migrate-keys`); skipping it costs a re-upload of the moved
    sessions, which the hub then deduplicates by content.
    """
    if state.get("portable_migrated", "") == "1":
        return 0
    if not state.db.execute("SELECT EXISTS (SELECT 1 FROM shipped) OR "
                            "EXISTS (SELECT 1 FROM queued)").fetchone()[0]:
        state.set("portable_migrated", "1")     # nothing has an old hash
        return 0
    added = 0
    failed: list[str] = []
    for adapter in adapters.all_adapters():
        if adapter.name == "inbox":
            continue
        for legacy, portable in _migratable(adapter, failed):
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
    if failed:
        print(f"ship: {len(failed)} source(s) could not be read, so moving old "
              "records to path-independent keys is not complete; the next run "
              "tries again", file=sys.stderr)
    else:
        state.set("portable_migrated", "1")
    return added


def _outbox() -> Path:
    path = config.outbox_dir()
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


# ------------------------------------------------------------------------- run

def run(dry_run: bool = False, backfill: bool = False,
        migrate_only: bool = False, full: bool = False) -> int:
    from . import trigger

    dest = config.hub_ingest()
    if not dest and not dry_run and not migrate_only:
        print("ship: AGENT_HISTORY_HUB_INGEST is not set (an rsync "
              "destination such as ahub@host:)", file=sys.stderr)
        return 1
    if dry_run:
        return _run_locked(dest, True, backfill, full)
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
                return 0 if state.get("portable_migrated", "") == "1" else 1
            finally:
                state.close()
        return _run_locked(dest, False, backfill, full)


def _run_locked(dest: str | None, dry_run: bool, backfill: bool,
                full: bool = False) -> int:
    state = State.open(writable=not dry_run)
    try:
        outbox = config.outbox_dir()
        if not dry_run:
            outbox = _outbox()
            for stale in outbox.glob(".*.part"):  # an interrupted write
                stale.unlink(missing_ok=True)
            # A previous run may have delivered files and died before it
            # could record that.
            state.settle(outbox)
            migrate_portable(state)

        batches = Batches(state, outbox, dry_run)
        _collect(batches, state, full)
        watermark = None
        if backfill:
            watermark = _collect_index(batches, state)
        batches.flush()
        if watermark is not None and not dry_run:
            state.set("backfill_id", str(watermark))

        leftovers = (sorted(outbox.glob("*.jsonl")) if outbox.is_dir() else [])
        verb = "would ship" if dry_run else "queued"
        print(f"ship: {batches.new} new record(s) {verb}"
              + ("" if dry_run else f" in {batches.files} batch(es)"))
        if batches.redacted:
            print("  redacted: " + ", ".join(
                f"{n} {cls}" for cls, n in batches.redacted.most_common()))
        if dry_run:
            if leftovers:
                print(f"  {len(leftovers)} batch(es) already waiting in the outbox")
            return 0
        if not leftovers:
            return 0

        ok, done, remaining = deliver(state, outbox, dest, leftovers)
        print(f"ship: uploaded {done} batch(es)"
              + (f"; {remaining} left in the outbox for the next run"
                 if remaining else ""))
        return 0 if ok and not remaining else 1
    finally:
        state.close()


def deliver(state: State, outbox: Path, dest: str | None,
            leftovers: list[Path] | None = None) -> tuple[bool, int, int]:
    """Upload every batch waiting in the outbox and settle what arrived.

    Returns ``(ok, batches settled, batches still waiting)``. A failed upload
    leaves the batches in place; the next run sends them.
    """
    if leftovers is None:
        leftovers = sorted(outbox.glob("*.jsonl"))
    ok = True
    if leftovers:
        try:
            ok = bool(dest) and upload(leftovers, dest, config.hub_key())
        except Exception as exc:  # noqa: BLE001 - a transport must not lose state
            print(f"ship: upload failed: {exc}", file=sys.stderr)
            ok = False
        if ok:
            for batch in leftovers:  # delivered, whether or not the transport removed them
                batch.unlink(missing_ok=True)
    done = state.settle(outbox)
    remaining = len(list(outbox.glob("*.jsonl")))
    return ok, done, remaining


def _warn(what: str, exc: BaseException, then: str) -> None:
    """Name a source that could not be read, without quoting what is in it."""
    cause = exc.__cause__ or exc
    detail = type(cause).__name__
    if isinstance(cause, OSError) and cause.strerror:
        detail += f": {cause.strerror}"
    print(f"ship: could not read {what} ({detail}); {then}", file=sys.stderr)


def _guard(items: Callable[[], Iterable[T]]) -> Iterator[T]:
    """Items from an adapter, with whatever goes wrong there as Unreadable.

    Only the adapter's own errors: one raised by the code using the items
    never passes through here, so a failed write still stops the run."""
    try:
        yield from items()
    except adapters.Unreadable:
        raise
    except Exception as exc:  # noqa: BLE001 - any bad source, never the run
        raise adapters.Unreadable(str(exc)) from exc


def _sources(adapter) -> Iterator[adapters.Source]:
    """An adapter's sources; none if its agent is not on this machine."""
    def found() -> Iterator[adapters.Source]:
        if not adapter.available():
            return
        if hasattr(adapter, "sources"):
            yield from adapter.sources()
        else:
            yield adapters.Source("", adapter.records)
    return _guard(found)


def _source_key(adapter, source: adapters.Source) -> str:
    # A file name that is not UTF-8 cannot be a SQLite value as it is.
    return f"{adapter.name}:{source.key}".encode("utf-8", "backslashreplace").decode()


def _add_records(batches: Batches, records: Iterable[adapters.Record]) -> int:
    """Queue ``records``; returns how many cannot be sent (a session id that
    is not text, say, or a lone surrogate, which transcripts can hold)."""
    bad = 0
    for record in records:
        try:
            skip = textproc.is_injection(record.text)
        except Exception:  # noqa: BLE001 - its text is not text
            bad += 1
            continue
        if skip:
            continue
        try:
            batches.add(agent=record.agent, origin=record.origin,
                        session_id=record.session_id, cwd=record.cwd,
                        timestamp=record.timestamp, role=record.role,
                        text=record.text, aliases=record.aliases,
                        agent_id=record.agent_id, agent_type=record.agent_type,
                        sidechain=record.sidechain, fork_of=record.fork_of)
        except BadRecord:
            bad += 1
    return bad


def _look(path: Path) -> tuple[str, float] | None:
    """What ``path`` looks like to stat and when it last changed, or None.

    ctime and inode catch what size and mtime miss: a rewrite that puts the
    old mtime back, and a different file moved into place."""
    try:
        st = path.stat()
    except OSError:
        return None
    return (json.dumps([st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]),
            max(st.st_mtime_ns, st.st_ctime_ns) / 1e9)


def _unchanged(source: adapters.Source, look: tuple[str, float] | None,
               stat: str, position: dict | None) -> bool:
    if not look or look[0] != stat:
        return False
    try:
        return source.intact is None or source.intact(position)
    except Exception:  # noqa: BLE001 - then reading it decides
        return False


def _read_source(batches: Batches, source: adapters.Source, name: str,
                 position: dict | None) -> tuple[dict | None, int]:
    """Queue a source's records past ``position``; returns the new position
    and how many records cannot be sent. Raises Unreadable."""
    if not source.resume:
        return None, _add_records(batches, _guard(source.read))
    if position:
        try:
            records, after = source.resume(position)
        except adapters.Unreadable:
            pass
        except Exception as exc:  # noqa: BLE001 - a bad position, perhaps
            _warn(name, exc, "reading it from the start")
        else:
            return after, _add_records(batches, records)
    records, after = next(_guard(lambda: [source.resume(None)]))
    return after, _add_records(batches, records)


def _collect(batches: Batches, state: State, full: bool = False) -> None:
    """New records from every local adapter, reading only changed sources.

    The inbox is excluded: a hub's own queue is other machines' history, not
    this one's to re-ship. A source that cannot be read is named and left for
    the next run; it never stops the others or the upload."""
    known, why = state.begin_read(full)
    if why:
        print(f"ship: full read of all history ({why})")
    done: list[tuple[str, str, dict | None]] = []
    saved_at = time.monotonic()

    def checkpoint() -> None:
        nonlocal saved_at
        batches.flush()     # a source counts as read once its records are queued
        state.save_sources(done)
        done.clear()
        saved_at = time.monotonic()

    def collect(key: str, source: adapters.Source) -> None:
        before = known.get(key)
        stat, position = before or ("", None)
        # Clock, then stat, then read: a change during the read leaves a stat
        # that no longer matches, so the next run looks again.
        now = time.time()
        look = _look(source.file) if source.file else None
        if _unchanged(source, look, stat, position):
            return
        after: tuple[str, dict | None] = ("", None)     # look again next time
        try:
            reached, bad = _read_source(batches, source, key, position)
            if bad:
                print(f"ship: {bad} record(s) in {key} are malformed and "
                      "cannot be sent", file=sys.stderr)
                after = ("", position)
            else:
                settled = look is not None and now - look[1] >= SETTLE_SECONDS
                after = (look[0] if settled else "", reached)
        except adapters.Deferred:
            pass
        except adapters.Unreadable as exc:
            _warn(key, exc, "will try again next run")
        if source.file and after != before and not batches.dry_run:
            done.append((key, *after))
            if time.monotonic() - saved_at >= CHECKPOINT_SECONDS:
                checkpoint()

    for adapter in adapters.all_adapters():
        if adapter.name == "inbox":
            continue
        try:
            for source in _sources(adapter):
                collect(_source_key(adapter, source), source)
        except adapters.Unreadable as exc:
            _warn(f"all of {adapter.name}", exc, "will try again next run")
    if not batches.dry_run:
        checkpoint()
        state.finish_read()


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


def _collect_index(batches: Batches, state: State) -> int | None:
    """Export records already in the local index, past the watermark.

    This covers history whose transcripts the agents have since deleted.
    Chunks are stitched back into whole records first (see ``stitch``), so a
    secret cut by a chunk boundary is redacted whole and the text matches
    what ``ship`` sends for the same record on disk, which the hub then
    dedups. A chunk that cannot be stitched ships alone, its window edges
    guarded against cut-off secret fragments. Only this machine's own chunks
    are exported, never ones merged in from elsewhere. Returns the highest
    chunk id seen, which the caller persists once the batches are safely
    queued, or None when something was passed over and must be tried again.
    """
    if not config.db_path().exists():
        print("ship: no local index to back-fill from")
        return None
    local = config.machine_id()
    try:
        last = max(0, int(state.get("backfill_id")))
    except ValueError:
        last = 0
    progress = [last]

    def found() -> Iterator[dict]:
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
                yield dict(agent=c.agent, origin=c.origin or "",
                           session_id=c.session_id or "", cwd=c.cwd or "",
                           timestamp=c.timestamp or "", role=c.role or "",
                           text=text, session_uid=uid,
                           aliases=links.get(uid, ()),
                           agent_id=c.agent_id, agent_type=c.agent_type,
                           sidechain=bool(c.sidechain),
                           fork_of=_cached_parent(db, uid, fork_parents))
        finally:
            db.close()

    bad = 0
    try:
        for record in _guard(found):
            try:
                batches.add(**record)
            except BadRecord:
                bad += 1
    except adapters.Unreadable as exc:
        _warn("the local index", exc, "will try again next run")
        return None
    if bad:
        print(f"ship: {bad} record(s) in the local index are malformed and "
              "cannot be sent", file=sys.stderr)
        return None
    return progress[0]
