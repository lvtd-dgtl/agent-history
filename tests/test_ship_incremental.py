"""`ship` reads only what changed, and still ships every record a full read would.

Most tests run with the clock an hour ahead (`settled`), so files written a
moment ago count as quiet and may be skipped. The ones about fresh files do not.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import sqlite3
import time
from pathlib import Path

import pytest

import test_adapter_codex as cx
import test_adapter_gemini_cli as gm
import test_adapter_grok as gk
import test_adapter_hermes as hm
import test_adapter_openclaw as oc
import test_adapter_t3code as t3
from agent_history import adapters, cli, config, index, ship, store, sync
from agent_history.adapters import Unreadable
from agent_history.adapters.claude_code import ClaudeCodeAdapter
from agent_history.adapters.hermes import HermesAdapter
from conftest import msg
from test_adapter_opencode import opencode_db  # noqa: F401 - fixture

GH = "".join(["gh", "p_", "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"])
TEXT = "message number %d, long enough to ship"

needs_vec = pytest.mark.skipif(not store.extensions_supported(),
                               reason="this Python cannot load SQLite extensions")
posix_only = pytest.mark.skipif(
    config.WINDOWS, reason="Windows reports creation time as st_ctime")


@pytest.fixture
def hub(tmp_path, monkeypatch):
    landing = tmp_path / "landing"
    landing.mkdir()
    monkeypatch.setenv("AGENT_HISTORY_HUB_INGEST", "ahub@example.invalid:")

    def upload(files, dest, key):
        for f in files:
            shutil.copy(f, landing / f.name)
            f.unlink()
        return True

    monkeypatch.setattr(ship, "upload", upload)
    return landing


@pytest.fixture
def settled(monkeypatch):
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + 3600)


@pytest.fixture
def reads(monkeypatch):
    """Keys of the sources read, across runs; clear it between them."""
    seen: list[str] = []
    real = adapters.available_adapters

    class Spy:
        def __init__(self, adapter):
            self.adapter = adapter

        def __getattr__(self, name):
            return getattr(self.adapter, name)

        def sources(self):
            import dataclasses
            for s in self.adapter.sources():
                def read(s=s):
                    seen.append(s.key)
                    return s.read()

                def resume(position, s=s):
                    seen.append(s.key)
                    return s.resume(position)
                yield dataclasses.replace(
                    s, read=read, resume=resume if s.resume else None)

    monkeypatch.setattr(adapters, "available_adapters",
                        lambda: [Spy(a) for a in real()])
    return seen


def shipped(landing):
    return [json.loads(line) for f in sorted(landing.glob("*.jsonl"))
            for line in f.read_text(encoding="utf-8").splitlines()]


def texts(landing):
    return sorted(r["text"] for r in shipped(landing))


def turn(n, role="user", **kw):
    return msg(role, TEXT % n, timestamp=f"2026-01-01T{n // 60:02d}:{n % 60:02d}:00Z", **kw)


def append(path, *messages):
    with path.open("a", encoding="utf-8") as fh:
        fh.write("".join(json.dumps(m) + "\n" for m in messages))


def rows():
    db = sqlite3.connect(config.ship_state_path())
    try:
        return dict(db.execute("SELECT key, stat FROM ship_sources"))
    finally:
        db.close()


# ------------------------------------------------------- every kind of store

@pytest.fixture
def every_store(isolated_env, monkeypatch, transcripts, opencode_db):  # noqa: F811
    """One source per adapter, and a function adding a record to each."""
    root = isolated_env
    claude = transcripts("proj", "s", [turn(1)])
    memory = root / "projects/proj/memory"
    memory.mkdir()
    (memory / "MEMORY.md").write_text("a durable project memory note")

    codex = root / "codex/2026/08/09/rollout-a.jsonl"
    codex.parent.mkdir(parents=True)
    append(codex, cx.meta(), cx.message("user", "the first codex message here"))

    gemini = gm.chat(root, [gm.HEADER, gm.msg("m1", "user", "the first gemini message")])
    grok = gk.write_session(root, [
        gk._update("user_message_chunk", "the first grok message here", 1795230000)])

    claw = root / "openclaw/agents/a/sessions/x.jsonl"
    claw.parent.mkdir(parents=True)
    append(claw, oc.header(), oc.message("user", "the first openclaw message"))

    hermes = hm.make_profile(root / "hermes")
    hermes.execute("PRAGMA journal_mode=WAL")
    hermes.execute("PRAGMA wal_autocheckpoint=0")
    monkeypatch.setenv("AGENT_HISTORY_HERMES_DIRS", str(root / "hermes/hermes-ops"))

    def hermes_msg(text):
        hermes.execute("INSERT INTO messages (session_id, role, content, timestamp)"
                       " VALUES ('h', 'user', ?, 1770000000.5)", (text,))
        hermes.commit()
    hermes_msg("the first hermes message here")

    opencode_db("ses-1", "m-1", "user", "the first opencode message")
    t3db = t3.make_db(root)
    t3.add_thread(t3db, "t-agy", "antigravity")
    t3.add_msg(t3db, "t-agy", "user", "the first antigravity message")

    docs = root / "docs"
    docs.mkdir()
    (docs / "one.md").write_text("the first document in the tree")
    monkeypatch.setenv("AGENT_HISTORY_DOCS_DIRS", str(docs))

    add = {
        "claude-code": lambda: append(claude, turn(2)),
        "codex": lambda: append(codex, cx.message("user", "the second codex message here")),
        "gemini-cli": lambda: append(gemini, gm.msg("m2", "gemini", "the second gemini message")),
        "grok": lambda: append(grok, gk._update(
            "agent_message_chunk", "the second grok message here", 1795230009)),
        "openclaw": lambda: append(claw, oc.message("assistant", "the second openclaw message")),
        "hermes": lambda: hermes_msg("the second hermes message here"),
        "opencode": lambda: opencode_db("ses-1", "m-2", "user", "the second opencode message"),
        "t3code": lambda: t3.add_msg(t3db, "t-agy", "user", "the second antigravity message"),
        "docs": lambda: (docs / "two.md").write_text("the second document in the tree"),
    }
    yield add
    hermes.close()
    t3db.close()


def test_every_adapter_is_skipped_when_unchanged_and_read_when_not(
        every_store, hub, settled, reads):
    names = {a.name for a in adapters.available_adapters()} - {"inbox"}
    assert names == set(every_store), "a new adapter needs a case here"
    assert ship.run() == 0
    assert len(shipped(hub)) == 10          # one each, and Claude's memory file
    ship.run()                              # a -wal may appear on the first read
    reads.clear()
    assert ship.run() == 0
    always = 3 if config.WINDOWS else 0     # the databases
    assert len(reads) == always
    assert len(shipped(hub)) == 10

    for count, (name, add) in enumerate(every_store.items(), 11):
        add()
        reads.clear()
        assert ship.run() == 0
        assert len(shipped(hub)) == count, name
        if not always:
            assert len(reads) == 1, name


def test_records_is_every_source_in_order(every_store):
    for adapter in adapters.available_adapters():
        if adapter.name != "inbox":
            whole = list(adapter.records())
            assert whole and whole == [
                r for s in adapter.sources() for r in s.read()], adapter.name


# ---------------------------------------------------------- transcript tails

def test_only_the_new_part_of_a_transcript_is_parsed(transcripts, hub, settled,
                                                     monkeypatch):
    path = transcripts("p", "s", [turn(1)])
    ship.run()
    offsets = []
    real = ClaudeCodeAdapter.read_tail

    def spy(self, path, offset=0, *a, **k):
        offsets.append(offset)
        return real(self, path, offset, *a, **k)
    monkeypatch.setattr(ClaudeCodeAdapter, "read_tail", spy)
    size = path.stat().st_size
    append(path, turn(2))
    ship.run()
    assert offsets == [size]
    assert texts(hub) == [TEXT % 1, TEXT % 2]


def test_a_half_written_line_ships_once_it_is_complete(transcripts, hub, settled):
    path = transcripts("p", "s", [turn(1)])
    line = json.dumps(turn(2)) + "\n"
    with path.open("a") as fh:
        fh.write(line[:30])
    ship.run()
    assert texts(hub) == [TEXT % 1]
    with path.open("a") as fh:
        fh.write(line[30:])
    ship.run()
    assert texts(hub) == [TEXT % 1, TEXT % 2]


@posix_only
def test_a_rewrite_with_the_same_size_and_mtime_is_seen(transcripts, hub, settled):
    path = transcripts("p", "s", [turn(1)])
    ship.run()
    before = path.stat()
    time.sleep(0.05)
    path.write_text(path.read_text().replace(TEXT % 1, TEXT % 7))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    ship.run()
    assert texts(hub) == [TEXT % 1, TEXT % 7]


def test_a_just_written_file_is_looked_at_again(transcripts, hub, monkeypatch):
    """A second write inside one clock tick changes no timestamp at all."""
    path = transcripts("p", "s", [turn(1)])
    frozen = json.dumps("same stat"), time.time()
    monkeypatch.setattr(ship, "_look", lambda files: frozen)
    ship.run()
    path.write_text(path.read_text().replace(TEXT % 1, TEXT % 7))
    ship.run()
    assert texts(hub) == [TEXT % 1, TEXT % 7]


@pytest.mark.parametrize("new", [
    pytest.param([turn(3)], id="truncated and rewritten"),
    pytest.param([turn(n) for n in (11, 12, 13, 14)], id="replaced by a longer one"),
    pytest.param([turn(2), turn(3), turn(4)], id="a line removed, then appended"),
    pytest.param([turn(8), turn(2), turn(3)], id="an early line edited, then appended"),
])
@pytest.mark.parametrize("in_place", [True, False])
def test_a_rewritten_transcript_is_read_from_the_start(
        transcripts, hub, settled, tmp_path, new, in_place):
    path = transcripts("p", "s", [turn(1), turn(2)])
    ship.run()
    body = "".join(json.dumps(m) + "\n" for m in new)
    if in_place:
        path.write_text(body)
    else:
        other = tmp_path / "other"
        other.write_text(body)
        os.replace(other, path)
    ship.run()
    want = {TEXT % 1, TEXT % 2} | {m["message"]["content"][0]["text"] for m in new}
    assert texts(hub) == sorted(want)


@pytest.mark.parametrize("seed", range(6))
def test_any_history_of_edits_ships_what_full_reads_would(
        transcripts, hub, settled, seed):
    """After each random edit, one incremental run must leave the hub with
    exactly what a full scan at that moment (and every earlier one) yields."""
    rng = random.Random(seed)
    path = transcripts("p", "s", [turn(0)])
    expected: set[str] = set()
    n = 1
    for _ in range(25):
        raw = path.read_bytes()
        lines = raw.splitlines(keepends=True)
        op = rng.choice(["append"] * 4 + ["partial", "truncate", "drop", "edit", "none"])
        if op == "append":
            if raw and not raw.endswith(b"\n"):
                raw += b"\n"
            for _ in range(rng.randint(1, 3)):
                raw += json.dumps(turn(n)).encode() + b"\n"
                n += 1
        elif op == "partial":
            raw += json.dumps(turn(n)).encode()[:rng.randint(1, 60)]
            n += 1
        elif op == "truncate":
            raw = raw[:rng.randint(0, len(raw))]
        elif op == "drop" and lines:
            del lines[rng.randrange(len(lines))]
            raw = b"".join(lines)
        elif op == "edit" and lines:
            lines[rng.randrange(len(lines))] = json.dumps(turn(n)).encode() + b"\n"
            n += 1
            raw = b"".join(lines)
        if op != "none":
            path.write_bytes(raw)
        expected |= {r.text for r in ClaudeCodeAdapter().records()}
        assert ship.run() == 0
        assert texts(hub) == sorted(expected), op


def test_new_turns_keep_the_labels_a_full_read_gives_them(transcripts, hub, settled,
                                                          monkeypatch, tmp_path):
    """Fork parent from the head of the file, bridge id from the transcript,
    else from that day's sessions/*.json."""
    monkeypatch.setenv("AGENT_HISTORY_EXTRA_DIRS", "")
    live = {"s-live": "cse_old"}
    monkeypatch.setattr(ClaudeCodeAdapter, "_session_bridges", lambda self: dict(live))
    fork = {"sessionId": "ghost-parent", "messageUuid": "u"}
    a = transcripts("p", "s-fork", [
        turn(1, session="s-fork", forkedFrom=fork),
        {"type": "bridge-session", "sessionId": "s-fork", "bridgeSessionId": "cse_file"}])
    b = transcripts("p", "s-live", [turn(2, session="s-live")])
    ship.run()
    live["s-live"] = "cse_new"
    live["s-fork"] = "cse_ignored"
    append(a, turn(3, session="s-fork"))
    append(b, turn(4, session="s-live"))
    ship.run()
    got = {r["text"]: r for r in shipped(hub)}
    assert got[TEXT % 3]["fork_of"] == "ghost-parent"
    assert got[TEXT % 3]["aliases"] == [["cse", "cse_file"]]
    assert got[TEXT % 2]["aliases"] == [["cse", "cse_old"]]
    assert got[TEXT % 4]["aliases"] == [["cse", "cse_new"]]


@pytest.mark.parametrize("grown", [False, True])
def test_a_forks_copies_ship_once_the_parents_file_is_gone(
        transcripts, hub, settled, grown):
    fork = {"sessionId": "parent-1", "messageUuid": "u"}
    parent = transcripts("p", "parent-1", [turn(1, session="parent-1")])
    child = transcripts("p", "child-1", [
        turn(1, session="child-1", forkedFrom=fork), turn(2, session="child-1")])
    ship.run()
    if grown:                       # the copies now lie before the saved offset
        append(child, turn(3, session="child-1"))
        ship.run()
    assert (TEXT % 1, "child-1") not in {
        (r["text"], r["session_id"]) for r in shipped(hub)}
    parent.unlink()
    ship.run()
    assert (TEXT % 1, "child-1") in {
        (r["text"], r["session_id"]) for r in shipped(hub)}


def test_redaction_covers_a_resumed_read(transcripts, hub, settled):
    path = transcripts("p", "s", [turn(1)])
    ship.run()
    append(path, msg("user", f"here is my token {GH} do not leak it"))
    ship.run()
    assert len(shipped(hub)) == 2
    assert all(GH.encode() not in f.read_bytes() for f in hub.iterdir())
    assert GH.encode() not in config.ship_state_path().read_bytes()


# ------------------------------------------------------------------- sqlite

@pytest.fixture
def wal_hermes(isolated_env, monkeypatch):
    """A live writer whose commits stay in the -wal."""
    db = hm.make_profile(isolated_env / "hermes")
    monkeypatch.setenv("AGENT_HISTORY_HERMES_DIRS",
                       str(isolated_env / "hermes/hermes-ops"))
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA wal_autocheckpoint=0")
    db.execute("INSERT INTO messages (session_id, role, content, timestamp) "
               "VALUES ('h', 'user', 'the original wording here', 1770000000.5)")
    db.commit()
    yield db
    db.close()


def test_rows_still_in_the_wal_and_rows_updated_in_place_ship(
        wal_hermes, hub, settled, isolated_env):
    main = isolated_env / "hermes/hermes-ops/state.db"
    ship.run()
    ship.run()
    before = main.stat()
    wal_hermes.execute("UPDATE messages SET content = 'the corrected wording here'")
    wal_hermes.commit()
    after = main.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    ship.run()
    assert texts(hub) == ["the corrected wording here", "the original wording here"]


def test_a_database_on_a_windows_drive_is_always_read(
        wal_hermes, hub, settled, reads, monkeypatch):
    """Its stat may not show a commit while the writer has it open."""
    ship.run()
    ship.run()
    reads.clear()
    real = Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda self, **k: (
        Path("/mnt/c/Users/me/.hermes/state.db") if self.name == "state.db"
        else real(self, **k)))
    ship.run()
    assert len(reads) == 1


def test_a_database_that_fails_half_way_is_read_again(
        wal_hermes, hub, settled, monkeypatch):
    wal_hermes.execute("INSERT INTO messages (session_id, role, content, timestamp) "
                       "VALUES ('h', 'user', 'a second row to be read', 1770000001.5)")
    wal_hermes.commit()
    real = HermesAdapter._read

    def breaks(self, *a):
        yield next(real(self, *a))
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(HermesAdapter, "_read", breaks)
    assert ship.run() == 0
    assert texts(hub) == ["the original wording here"]
    monkeypatch.setattr(HermesAdapter, "_read", real)
    ship.run()
    assert texts(hub) == ["a second row to be read", "the original wording here"]


# ------------------------------------------------- held back, or unreadable

def test_groks_held_back_message_ships_though_the_file_never_changes(
        isolated_env, hub, monkeypatch):
    monkeypatch.setattr(ship, "SETTLE_SECONDS", 0.0)    # the adapter's own rule
    gk.write_session(isolated_env, [
        gk._update("user_message_chunk", "the question is complete", 1795230000),
        gk._update("agent_message_chunk", "the answer may still be streaming", 1795230001),
    ], age=1)
    ship.run()
    assert texts(hub) == ["the question is complete"]
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + 60)
    ship.run()
    assert len(shipped(hub)) == 2


def test_a_source_that_could_not_be_opened_is_tried_again(
        transcripts, hub, settled, monkeypatch):
    transcripts("p", "s", [turn(1)])
    real = ClaudeCodeAdapter._resume

    def refuse(self, path, *a):
        raise Unreadable(str(path))
    monkeypatch.setattr(ClaudeCodeAdapter, "_resume", refuse)
    assert ship.run() == 0
    assert shipped(hub) == [] and rows() == {}
    monkeypatch.setattr(ClaudeCodeAdapter, "_resume", real)
    ship.run()
    assert texts(hub) == [TEXT % 1]


# ---------------------------------------------------------- killed part-way

@pytest.mark.parametrize("step", ["flush", "queue"])
def test_a_run_killed_before_queuing_ships_everything_next_time(
        transcripts, hub, settled, monkeypatch, step):
    for n in range(3):
        transcripts("p", f"s{n}", [turn(n, session=f"s{n}")])
    with monkeypatch.context() as m:
        def die(*a, **k):
            raise KeyboardInterrupt
        m.setattr(*{"flush": (ship.Batches, "flush"),
                    "queue": (ship.State, "queue")}[step], die)
        with pytest.raises(KeyboardInterrupt):
            ship.run()
    assert rows() == {}
    ship.run()
    assert set(texts(hub)) == {TEXT % n for n in range(3)}


def test_a_killed_run_keeps_its_last_checkpoint(transcripts, hub, settled,
                                                monkeypatch, reads):
    for n in range(4):
        transcripts("p", f"s{n}", [turn(n, session=f"s{n}")])
    monkeypatch.setattr(ship, "CHECKPOINT_SECONDS", 0.0)
    real = ship._add_records
    with monkeypatch.context() as m:
        def die_on_third(batches, records):
            if len(reads) == 3:
                raise KeyboardInterrupt
            real(batches, records)
        m.setattr(ship, "_add_records", die_on_third)
        with pytest.raises(KeyboardInterrupt):
            ship.run()
    assert len(rows()) == 2
    reads.clear()
    assert ship.run() == 0
    assert len(reads) == 2
    assert texts(hub) == [TEXT % n for n in range(4)]


# ------------------------------------------------------ state, old and shared

def test_state_from_an_older_version_resends_nothing_and_misses_nothing(
        transcripts, hub, settled):
    """An 0.21 ship.db: no ship_sources table, one record shipped, and sync's
    `files` rows claiming both transcripts are done."""
    old = transcripts("p", "s1", [turn(1, session="s1")])
    new = transcripts("p", "s2", [turn(2, session="s2")])
    config.ensure_data_home()
    db = sqlite3.connect(config.ship_state_path())
    db.executescript("""
        CREATE TABLE shipped (hash TEXT PRIMARY KEY);
        CREATE TABLE queued (hash TEXT PRIMARY KEY, batch TEXT NOT NULL);
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE files (path TEXT PRIMARY KEY, size INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL, offset INTEGER NOT NULL,
            bridges TEXT NOT NULL DEFAULT '{}');
        INSERT INTO meta VALUES ('portable_migrated', '1');""")
    db.execute("INSERT INTO shipped VALUES (?)", (ship.portable_hash(
        "claude-code", str(old), "s1", turn(1)["timestamp"], "user", TEXT % 1),))
    for path in (old, new):
        st = path.stat()
        db.execute("INSERT INTO files VALUES (?,?,?,?,'{}')",
                   (str(path.resolve()), st.st_size, st.st_mtime_ns, st.st_size))
    db.commit()
    db.close()
    assert ship.run(dry_run=True) == 0          # reads the old file as it is
    assert ship.run() == 0
    assert texts(hub) == [TEXT % 2]


def test_a_new_version_reads_everything_once(transcripts, hub, settled, reads,
                                             monkeypatch):
    transcripts("p", "s", [turn(1)])
    ship.run()
    monkeypatch.setattr(ship, "__version__", "999.0")
    reads.clear()
    ship.run()
    ship.run()
    assert len(reads) == 1
    assert len(shipped(hub)) == 1


def test_a_transcript_sync_did_not_ship_is_still_shipped(transcripts, hub, settled):
    path = transcripts("p", "s", [turn(1)])
    assert sync.sync_files([path], do_ship=False, do_index=False)
    state = ship.State.open(writable=False)
    assert state.get_file(str(path.resolve()))       # done, as far as sync knows
    state.close()
    ship.run()
    assert texts(hub) == [TEXT % 1]


@needs_vec
def test_a_transcript_ship_sent_is_still_indexed_by_sync(transcripts, hub, settled,
                                                         fake_embed):
    path = transcripts("p", "s", [turn(1)])
    ship.run()
    assert sync.sync_files([path], do_index=True)
    db = store.open_for_maintenance()
    assert [r[0] for r in db.execute("SELECT text FROM chunks")] == [TEXT % 1]
    db.close()
    assert len(shipped(hub)) == 1


# --------------------------------------------------------- the other options

def test_dry_run_counts_the_same_and_records_nothing(
        transcripts, hub, settled, capsys, monkeypatch):
    monkeypatch.setattr(ship, "CHECKPOINT_SECONDS", 0.0)
    path = transcripts("p", "s", [turn(1)])
    ship.run()
    before = rows()
    append(path, turn(2))
    for _ in range(2):
        capsys.readouterr()
        ship.run(dry_run=True)
        assert "1 new record(s) would ship" in capsys.readouterr().out
    assert rows() == before
    ship.run()
    assert texts(hub) == [TEXT % 1, TEXT % 2]


def test_migrate_only_leaves_the_read_positions_alone(transcripts, hub, settled):
    transcripts("p", "s", [turn(1)])
    assert ship.run(migrate_only=True) == 0
    assert rows() == {} and shipped(hub) == []
    ship.run()
    before = rows()
    assert before and ship.run(migrate_only=True) == 0
    assert rows() == before


@needs_vec
def test_backfill_still_finds_what_only_the_index_has(transcripts, hub, settled,
                                                      fake_embed):
    transcripts("p", "kept", [turn(1, session="kept")])
    gone = transcripts("p", "gone", [turn(2, session="gone")])
    index.run()
    gone.unlink()
    ship.run()
    assert texts(hub) == [TEXT % 1]
    ship.run(backfill=True)
    assert texts(hub) == [TEXT % 1, TEXT % 2]


def test_full_reads_everything_again_and_sends_only_what_is_missing(
        transcripts, hub, settled, reads):
    transcripts("p", "s", [turn(1), turn(2)])
    ship.run()
    db = sqlite3.connect(config.ship_state_path())
    db.execute("DELETE FROM shipped WHERE hash = ?", (ship.portable_hash(
        "claude-code", "", "sess-1", turn(2)["timestamp"], "user", TEXT % 2),))
    db.commit()
    db.close()
    ship.run()
    assert len(shipped(hub)) == 2
    reads.clear()
    assert cli.main(["ship", "--full"]) == 0
    assert len(reads) == 1
    assert texts(hub) == [TEXT % 1, TEXT % 2, TEXT % 2]
    reads.clear()
    ship.run()
    assert reads == []


@posix_only
def test_a_position_can_be_kept_for_a_name_that_is_not_utf8(transcripts, hub, settled):
    """SQLite takes no lone surrogates. (A record from such a file cannot be
    hashed either, before or after this; one with nothing to ship must not
    stop the run.)"""
    path = transcripts("p", "s", [msg("user", "ok")])
    try:
        os.rename(path, os.fsencode(path.parent) + b"/bad-\xff.jsonl")
    except OSError:
        pytest.skip("this file system only takes UTF-8 names")
    assert ship.run() == 0
    assert len(rows()) == 1
