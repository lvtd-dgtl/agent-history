"""Hub inbox adapter.

On a hub, machines do not hand over transcripts; `agent-history ship` uploads
already-redacted Records as JSONL batches, and sshd (rrsync) drops them into
``<inbox>/<machine>/``. That layout is the whole protocol, so the transport
can change without touching this reader.

The machine is the *directory name*, which the hub's authorized_keys pins per
key; a ``machine`` field inside a batch is ignored, so one machine cannot file
history under another's name. A record's ``session_uid`` and link
``aliases`` are taken when well-formed (older shippers send neither); the
uid itself is always derived from the directory's machine, and a claimed one
that differs is ignored.

The inbox is a queue, so this adapter is the one that retires what it read:
after the indexer has committed, ``release()`` moves the consumed batches to
``<inbox>/.processed/<machine>/``. Until then a crash just means the same
batches are read again, and content-hash dedup makes that free. Pruning
``.processed`` is left to the operator (it is the hub's only raw copy of what
was shipped).
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Iterator

from .. import config, wire
from . import Record

AGENT = "inbox"
PROCESSED = ".processed"
SHIPPABLE_KINDS = wire.SHIPPABLE_KINDS
_MACHINE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
# How a batch is read. LEGACY: batches already in the inbox from today's rsync
# shippers, line by line as always (claimed machine ignored, history_record
# summaries become notes). UPLOAD: each batch must pass wire.validate_batch
# as a whole (machine = the directory, which is the uploader's identity);
# a refused batch is not indexed, not diverted and not retired.
LEGACY = "legacy"
UPLOAD = "upload"


class InboxAdapter:
    name = AGENT

    def __init__(self, mode: str = LEGACY) -> None:
        if mode not in (LEGACY, UPLOAD):
            raise ValueError(f"unknown inbox mode {mode!r}")
        self.mode = mode
        self._consumed: list[tuple[str, Path]] = []

    def roots(self) -> list[Path]:
        root = config.inbox_dir()
        return [root] if root else []

    def available(self) -> bool:
        root = config.inbox_dir()
        return bool(root) and root.is_dir()

    def _batches(self) -> list[tuple[str, Path]]:
        """(machine, file) for every unprocessed batch, oldest name first."""
        root = config.inbox_dir()
        out: list[tuple[str, Path]] = []
        if not root:
            return out
        try:
            machines = sorted(p for p in root.iterdir()
                              if _MACHINE.match(p.name) and p.is_dir()
                              and not p.is_symlink())
        except OSError:
            return out
        for directory in machines:
            try:
                files = sorted(p for p in directory.glob("*.jsonl")
                               if p.is_file() and not p.is_symlink()
                               and not p.name.startswith("."))
            except OSError:
                continue
            out += [(directory.name, f) for f in files]
        return out

    def has_pending(self) -> bool:
        """Whether unread batches exist — the hub's "something changed"."""
        return bool(self._batches())

    def records(self) -> Iterator[Record]:
        for machine, path in self._batches():
            yield from self._read(machine, path)

    def _read(self, machine: str, path: Path) -> Iterator[Record]:
        if self.mode == UPLOAD:
            yield from self._read_upload(machine, path)
            return
        bad = 0
        try:
            handle = open(path, encoding="utf-8", errors="replace")
        except OSError:
            return
        diverted = 0
        with handle:
            for line in handle:
                if _divert_record(line, machine):
                    diverted += 1
                    continue
                record = _parse(line, machine)
                if record is None:
                    bad += line.strip() != ""
                    continue
                yield record
        if bad:
            print(f"inbox: skipped {bad} malformed line(s) in {machine}/{path.name}",
                  file=sys.stderr)
        if diverted:
            print(f"inbox: {diverted} history_record line(s) in {machine}/{path.name} "
                  "went to the notes store, not the transcript index")
        # Only a fully read batch is eligible to be retired.
        self._consumed.append((machine, path))

    def _read_upload(self, machine: str, path: Path) -> Iterator[Record]:
        try:
            records = wire.parse_batch(path.read_bytes(), machine)
        except OSError:
            return
        except wire.BatchError as exc:
            print(f"inbox: refused {machine}/{path.name}: {exc}", file=sys.stderr)
            return
        yield from (r for r in records if r is not None)
        self._consumed.append((machine, path))

    def release(self) -> None:
        """Move batches read so far out of the way. Call after the commit."""
        root = config.inbox_dir()
        consumed, self._consumed = self._consumed, []
        if not root:
            return
        for machine, path in consumed:
            target = root / PROCESSED / machine
            try:
                target.mkdir(parents=True, exist_ok=True)
                if not config.WINDOWS:
                    (root / PROCESSED).chmod(0o700)
                    target.chmod(0o700)
                destination = target / path.name
                n = 0
                while destination.exists():  # same name shipped twice
                    n += 1
                    destination = target / f"{path.name}.{n}"
                os.replace(path, destination)
            except OSError as exc:
                print(f"inbox: could not retire {machine}/{path.name}: {exc}",
                      file=sys.stderr)


def _divert_record(line: str, machine: str, mode: str = LEGACY) -> bool:
    """A history_record line in the old format is a summary, not a
    transcript: write it as a note into this machine's notes/ directory (the
    notes indexer picks it up in the same run) and keep it out of the
    transcript index. True when the line was one. Never in UPLOAD mode: an
    upload cannot create a note (wire refuses a summary line outright)."""
    from .. import notes

    if mode != LEGACY:
        return False
    try:
        data = json.loads(line)
    except ValueError:
        return False
    if not notes.legacy_record_line(data):
        return False
    root = config.inbox_dir()
    try:
        note = notes.from_legacy(str(data.get("text") or ""),
                                 session=str(data.get("session_id") or ""),
                                 machine=machine, timestamp=str(data.get("timestamp") or ""),
                                 origin=str(data.get("origin")))
        notes.write_file(root / machine / notes.NOTES_DIR, note)
    except (notes.NoteError, OSError) as exc:
        print(f"inbox: could not divert a history_record line from {machine}: {exc}",
              file=sys.stderr)
    return True


def _parse(line: str, machine: str, mode: str = LEGACY) -> Record | None:
    """One inbox line as a Record for ``machine`` (the directory's). LEGACY:
    None for a malformed line. UPLOAD: wire.BatchError unless the line passes
    the strict upload rules."""
    if mode == UPLOAD:
        return wire.to_record(wire.check_line(line.removesuffix("\n"), machine), machine)
    line = line.strip()
    if not line:
        return None
    try:
        data = json.loads(line)
    except ValueError:
        return None
    return wire.to_record(data, machine)


def _aliases(raw: object) -> tuple[tuple[str, str], ...]:
    """Kept for callers of the old name; see wire.aliases."""
    return wire.aliases(raw)
