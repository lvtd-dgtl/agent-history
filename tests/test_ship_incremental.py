"""`ship` reads only what changed, and still ships every record a full read would.

Most tests run with the clock an hour ahead (`settled`), so files written a
moment ago count as quiet and may be skipped. The ones about fresh files do not.
"""
from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import random
import shutil
import sqlite3
import time

import pytest

import test_adapter_codex as cx
import test_adapter_gemini_cli as gm
import test_adapter_grok as gk
import test_adapter_hermes as hm
import test_adapter_openclaw as oc
import test_adapter_t3code as t3
from agent_history import adapters, cli, config, index, ship, store, sync
from agent_history.adapters.claude_code import ClaudeCodeAdapter
from agent_history.adapters.codex import CodexAdapter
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
    real = adapters.all_adapters

    class Spy:
        def __init__(self, adapter):
            self.adapter = adapter

        def __getattr__(self, name):
            return getattr(self.adapter, name)

        def sources(self):
            for s in self.adapter.sources():
                def read(s=s):
                    seen.append(s.key)
                    return s.read()

                def resume(position, s=s):
                    seen.append(s.key)
                    return s.resume(position)
                yield dataclasses.replace(
                    s, read=read, resume=resume if s.resume else None)

    monkeypatch.setattr(adapters, "all_adapters",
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
    """key -> (stat, position), as stored."""
    db = sqlite3.connect(config.ship_state_path())
    try:
        return {k: (s, p) for k, s, p in
                db.execute("SELECT key, stat, position FROM ship_sources")}
    finally:
        db.close()


def state_sql(sql, *args):
    """Change ship.db by hand; returns the rows, if any."""
    db = sqlite3.connect(config.ship_state_path())
    try:
        with db:
            return db.execute(sql, args).fetchall()
    finally:
        db.close()


@pytest.fixture
def waiting(transcripts, hub, monkeypatch, capsys):
    """One batch still in the outbox, from a run that could not upload."""
    transcripts("p", "first", [turn(1)])
    with monkeypatch.context() as m:
        m.setattr(ship, "upload", lambda *a: False)
        assert ship.run() == 1
    assert shipped(hub) == []
    capsys.readouterr()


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


DATABASES = {"hermes", "opencode", "t3code"}


def test_unchanged_files_are_skipped_and_databases_always_read(
        every_store, hub, settled, reads):
    names = {a.name for a in adapters.available_adapters()} - {"inbox"}
    assert names == set(every_store), "a new adapter needs a case here"
    assert ship.run() == 0
    assert len(shipped(hub)) == 10          # one each, and Claude's memory file
    reads.clear()
    assert ship.run() == 0
    assert len(reads) == 3 and all(".db" in k or ".sqlite" in k for k in reads)
    assert len(shipped(hub)) == 10

    for count, (name, add) in enumerate(every_store.items(), 11):
        add()
        reads.clear()
        assert ship.run() == 0
        assert len(shipped(hub)) == count, name
        assert len(reads) == (3 if name in DATABASES else 4), name


def test_records_come_whole_and_in_their_documented_order(
        isolated_env, monkeypatch, transcripts, opencode_db):  # noqa: F811
    """Two sources each, against an order written down here (or taken from the
    directory itself where an adapter promises none)."""
    root = isolated_env
    want = {}
    for name in ("s-a", "s-b"):
        transcripts("proj", name, [msg(
            "user", f"a long enough claude text in {name}", session=name)])
    (root / "projects/proj/memory").mkdir()
    (root / "projects/proj/memory/M.md").write_text("claude memory comes last")
    want["claude-code"] = [f"a long enough claude text in {p.stem}"
                           for p in (root / "projects").rglob("*.jsonl")
                           ] + ["claude memory comes last"]

    day = root / "codex/2026/08/09"
    day.mkdir(parents=True)
    for name in ("a", "b"):
        append(day / f"rollout-{name}.jsonl", cx.meta(f"sess-{name}"),
               cx.message("user", f"a long enough codex text in rollout-{name}"))
    want["codex"] = [f"a long enough codex text in {p.stem}"
                     for p in (root / "codex").rglob("rollout-*.jsonl")]

    for name in ("b", "a"):
        gm.chat(root, [gm.HEADER, gm.msg("m1", "user", f"a long enough gemini text in {name}")],
                project=name)
        gk.write_session(root, [gk._update(
            "user_message_chunk", f"a long enough grok text in {name}", 1795230000)], group=name)
        path = root / f"openclaw/agents/{name}/sessions/x.jsonl"
        path.parent.mkdir(parents=True)
        append(path, oc.header(), oc.message("user", f"a long enough openclaw text in {name}"))
    (root / "openclaw/workspace").mkdir()
    (root / "openclaw/workspace/MEMORY.md").write_text("openclaw memory comes last")
    want["gemini-cli"] = ["a long enough gemini text in a", "a long enough gemini text in b"]
    want["grok"] = ["a long enough grok text in a", "a long enough grok text in b"]
    want["openclaw"] = ["a long enough openclaw text in a", "a long enough openclaw text in b",
                        "openclaw memory comes last"]

    profiles = []
    for name in ("z-first", "a-second"):        # the order they are named in
        db = hm.make_profile(root / "hermes", name)
        db.execute("INSERT INTO messages (session_id, role, content, timestamp) "
                   "VALUES ('h', 'user', ?, 1770000000.5)",
                   (f"a long enough hermes text in {name}",))
        db.commit()
        db.close()
        profiles.append(str(root / "hermes" / name))
    monkeypatch.setenv("AGENT_HISTORY_HERMES_DIRS", os.pathsep.join(profiles))
    want["hermes"] = ["a long enough hermes text in z-first",
                      "a long enough hermes text in a-second"]

    opencode_db("ses-1", "m-1", "user", "a long enough opencode text in part one")
    want["opencode"] = ["a long enough opencode text in part one"]    # only ever one database

    db = t3.make_db(root)
    t3.add_thread(db, "t-agy", "antigravity")
    t3.add_msg(db, "t-agy", "user", "a long enough t3 text in store one")
    db.close()
    other = root / "t3/other.sqlite"
    shutil.copy(root / "t3/statev2.sqlite", other)
    db = sqlite3.connect(other)
    db.execute("UPDATE orchestration_v2_projection_messages SET payload_json = ?",
               (json.dumps({"text": "a long enough t3 text in store two"}),))
    db.commit()
    db.close()
    monkeypatch.setenv("AGENT_HISTORY_T3_DBS", os.pathsep.join(
        [str(root / "t3/statev2.sqlite"), str(other)]))
    want["t3code"] = ["a long enough t3 text in store one", "a long enough t3 text in store two"]

    for d in ("y-first", "b-second"):
        (root / d).mkdir()
        for n in ("2", "1"):
            (root / d / f"{n}.md").write_text(f"a long enough docs text in {d} {n}")
    monkeypatch.setenv("AGENT_HISTORY_DOCS_DIRS", os.pathsep.join(
        [str(root / "y-first"), str(root / "b-second")]))
    want["docs"] = [f"a long enough docs text in {d} {n}"
                    for d in ("y-first", "b-second") for n in "12"]

    got = {a.name: [r.text for r in a.records()]
           for a in adapters.available_adapters() if a.name != "inbox"}
    assert got == want


# ---------------------------------------------------------- transcript tails

def test_only_the_new_part_of_a_transcript_is_parsed(transcripts, hub, settled,
                                                     monkeypatch):
    path = transcripts("p", "s", [turn(1)])
    ship.run()
    offsets = []
    real = ClaudeCodeAdapter._read_from

    def spy(self, handle, path, offset, *a, **k):
        offsets.append(offset)
        return real(self, handle, path, offset, *a, **k)
    monkeypatch.setattr(ClaudeCodeAdapter, "_read_from", spy)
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
    monkeypatch.setattr(ship, "_look", lambda path: frozen)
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


@posix_only
def test_a_commit_behind_a_symlinked_database_ships(wal_hermes, hub, settled,
                                                    isolated_env, monkeypatch):
    """The -wal lies beside the file the link points to, not beside the link."""
    linked = isolated_env / "hermes/linked"
    linked.mkdir()
    (linked / "state.db").symlink_to(isolated_env / "hermes/hermes-ops/state.db")
    monkeypatch.setenv("AGENT_HISTORY_HERMES_DIRS", str(linked))
    ship.run()
    wal_hermes.execute("UPDATE messages SET content = 'the corrected wording here'")
    wal_hermes.commit()
    ship.run()
    assert texts(hub) == ["the corrected wording here", "the original wording here"]


def test_a_commit_no_stat_shows_ships(wal_hermes, hub, settled, monkeypatch):
    """A commit can reach the files before readers can see it."""
    monkeypatch.setattr(ship, "_look", lambda path: ("an old stat", 0.0))
    ship.run()
    wal_hermes.execute("UPDATE messages SET content = 'the corrected wording here'")
    wal_hermes.commit()
    ship.run()
    assert texts(hub) == ["the corrected wording here", "the original wording here"]


def test_a_database_that_fails_half_way_is_named_and_read_again(
        wal_hermes, hub, settled, monkeypatch, capsys):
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
    assert "state.db (OperationalError)" in capsys.readouterr().err
    monkeypatch.setattr(HermesAdapter, "_read", real)
    ship.run()
    assert texts(hub) == ["a second row to be read", "the original wording here"]


# ------------------------------------------------- held back, or unreadable

GROK = [gk._update("user_message_chunk", "the question is complete", 1795230000),
        gk._update("agent_message_chunk", "the answer may still be streaming", 1795230001)]


def test_groks_held_back_message_ships_though_the_file_never_changes(
        isolated_env, hub, monkeypatch, capsys):
    gk.write_session(isolated_env, GROK, age=1)
    monkeypatch.setattr(ship, "SETTLE_SECONDS", 0.0)    # Grok's word alone counts
    ship.run()
    assert texts(hub) == ["the question is complete"]
    assert capsys.readouterr().err == ""                # held back is not an error
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + 60)
    ship.run()
    assert len(shipped(hub)) == 2


def test_a_message_held_back_by_a_clock_step_ships_later(isolated_env, hub,
                                                         monkeypatch):
    """`ship` sees the file at age 31, Grok at age 29 in the same pass."""
    path = gk.write_session(isolated_env, GROK)
    st = path.stat()
    changed = max(st.st_mtime, st.st_ctime)
    os.utime(path, (changed, changed))
    clock = {"ship": 31.0, "grok": 29.0}

    class Clock:
        def __init__(self, who):
            self.who = who

        def time(self):
            return changed + clock[self.who]

        def __getattr__(self, name):
            return getattr(time, name)

    from agent_history.adapters import grok
    monkeypatch.setattr(ship, "time", Clock("ship"))
    monkeypatch.setattr(grok, "time", Clock("grok"))
    ship.run()
    assert texts(hub) == ["the question is complete"]
    clock.update(ship=120.0, grok=120.0)
    ship.run()
    assert len(shipped(hub)) == 2


class Broken:
    """An open file whose reads fail after ``good`` lines or blocks."""

    def __init__(self, fh, good):
        self.fh, self.good = fh, good

    def _next(self, get):
        if self.good <= 0:
            raise OSError(5, "Input/output error")
        self.good -= 1
        return get()

    def __iter__(self):
        return self

    def __next__(self):
        return self._next(lambda: next(self.fh))

    def read(self, *a):
        return self._next(lambda: self.fh.read(*a))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.fh.close()

    def __getattr__(self, name):
        return getattr(self.fh, name)


@pytest.fixture
def bad_disk(monkeypatch):
    """bad_disk(path, good) breaks opening ``path`` (good=None) or reading it."""
    broken = {}
    real = pathlib.Path.open

    def opens(self, *a, **k):
        if self in broken:
            if broken[self] is None:
                raise PermissionError(13, "Permission denied")
            return Broken(real(self, *a, **k), broken[self])
        return real(self, *a, **k)
    monkeypatch.setattr(pathlib.Path, "open", opens)
    return broken


@pytest.mark.parametrize("good", [None, 0, 1])
@pytest.mark.parametrize("kind", ["claude", "codex", "gemini", "grok", "openclaw"])
def test_a_source_that_cannot_be_read_is_named_and_stops_nothing(
        isolated_env, transcripts, hub, settled, bad_disk, capsys, kind, good):
    """Opening it fails, or a later read does; the rest ships, and so does it
    once the disk is well."""
    root = isolated_env
    if kind == "claude":
        path = transcripts("p", "bad", [turn(1), turn(2)])
    elif kind == "codex":
        path = root / "codex/rollout-bad.jsonl"
        path.parent.mkdir()
        append(path, cx.meta(), cx.message("user", TEXT % 1), cx.message("user", TEXT % 2))
    elif kind == "gemini":
        path = gm.chat(root, [gm.HEADER, gm.msg("a", "user", TEXT % 1),
                              gm.msg("b", "user", TEXT % 2)])
    elif kind == "grok":
        path = gk.write_session(root, [
            gk._update("user_message_chunk", TEXT % 1, 1795230000),
            gk._update("agent_message_chunk", TEXT % 2, 1795230001)])
    else:
        path = root / "openclaw/agents/a/sessions/x.jsonl"
        path.parent.mkdir(parents=True)
        append(path, oc.header(), oc.message("user", TEXT % 1), oc.message("user", TEXT % 2))
    transcripts("p", "fine", [turn(9, session="fine")])
    bad_disk[path] = good
    assert ship.run() == 0
    assert TEXT % 9 in texts(hub) and TEXT % 2 not in texts(hub)
    err = capsys.readouterr().err
    assert str(path) in err
    assert ("Permission denied" if good is None else "Input/output error") in err
    bad_disk.clear()
    assert ship.run() == 0
    assert texts(hub) == [TEXT % 1, TEXT % 2, TEXT % 9]


def test_a_read_that_fails_while_checking_the_earlier_bytes(
        transcripts, hub, settled, bad_disk, capsys):
    path = transcripts("p", "s", [turn(1)])
    transcripts("p", "fine", [turn(9, session="fine")])
    ship.run()
    append(path, turn(2))
    bad_disk[path] = 0
    assert ship.run() == 0
    assert str(path) in capsys.readouterr().err
    bad_disk.clear()
    ship.run()
    assert texts(hub) == [TEXT % 1, TEXT % 2, TEXT % 9]


@pytest.mark.parametrize("step", ["open", "read"])
def test_a_resume_that_fails_once_becomes_a_whole_read_in_the_same_run(
        transcripts, hub, settled, monkeypatch, capsys, step):
    path = transcripts("p", "s", [turn(1)])
    ship.run()
    append(path, turn(2))
    real, opened = pathlib.Path.open, []

    def opens(self, *a, **k):
        if self != path:
            return real(self, *a, **k)
        opened.append(1)
        if len(opened) > 1:
            return real(self, *a, **k)
        if step == "open":
            raise OSError(5, "Input/output error")
        return Broken(real(self, *a, **k), 0)
    monkeypatch.setattr(pathlib.Path, "open", opens)
    assert ship.run() == 0
    assert len(opened) == 2
    assert texts(hub) == [TEXT % 1, TEXT % 2]
    assert "will try again" not in capsys.readouterr().err


def test_a_failed_write_still_stops_the_run(transcripts, hub, settled, monkeypatch):
    """Only the source's own errors are passed over."""
    transcripts("p", "s", [turn(1)])
    monkeypatch.setattr(ship, "BATCH_LINES", 1)     # so add() writes the batch

    real, failed = ship.Batches.flush, []

    def full_disk(self):
        if not failed:          # once: a later flush that works must not hide it
            failed.append(1)
            raise OSError(28, "No space left on device")
        real(self)
    with monkeypatch.context() as m:
        m.setattr(ship.Batches, "flush", full_disk)
        with pytest.raises(OSError, match="No space"):
            ship.run()
    assert rows() == {}
    ship.run()
    assert texts(hub) == [TEXT % 1]


def test_a_failed_read_of_ship_db_still_stops_the_run(transcripts, hub, settled,
                                                      monkeypatch):
    transcripts("p", "s", [turn(1)])

    def broken(self, digest):
        raise sqlite3.DatabaseError("database disk image is malformed")
    monkeypatch.setattr(ship.State, "known", broken)
    with pytest.raises(sqlite3.DatabaseError):
        ship.run()


def test_a_bridge_for_a_session_called_fork_does_not_break_the_tail(
        transcripts, hub, settled, capsys):
    path = transcripts("p", "s", [
        {"type": "bridge-session", "sessionId": "_fork", "bridgeSessionId": "cse_example"}])
    ship.run()
    append(path, turn(1), turn(2, session="_fork"))
    assert ship.run() == 0
    got = {r["text"]: r.get("aliases") for r in shipped(hub)}
    assert got == {TEXT % 1: None, TEXT % 2: [["cse", "cse_example"]]}
    assert capsys.readouterr().err == ""
    # sync keeps both in one map
    ad = ClaudeCodeAdapter()
    _, end, state = ad.read_tail(path, 0, parents=frozenset())
    append(path, turn(3))
    records, _, _ = ad.read_tail(path, end, {"_fork": "cse_example"}, parents=frozenset())
    assert [r.text for r in records] == [TEXT % 3]


@pytest.mark.parametrize("damage", [{"fork": "nonsense"}, {"bridges": []}, {"offset": "x"}])
def test_a_position_that_cannot_be_used_means_a_read_from_the_start(
        transcripts, hub, settled, capsys, damage):
    path = transcripts("p", "s", [turn(1)])
    ship.run()
    db = sqlite3.connect(config.ship_state_path())
    (position,), = db.execute("SELECT position FROM ship_sources")
    db.execute("UPDATE ship_sources SET position = ?",
               (json.dumps({**json.loads(position), **damage}),))
    db.commit()
    db.close()
    append(path, turn(2))
    assert ship.run() == 0
    assert "reading it from the start" in capsys.readouterr().err
    assert texts(hub) == [TEXT % 1, TEXT % 2]
    ship.run()
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("position", [
    "{", "", "5", "[]", "{}", '{"offset": 3}', "[" * 200_000, b'{"offset": "\xff"}'],
    ids=["truncated", "empty", "number", "list", "no keys", "one key", "deep", "bytes"])
@pytest.mark.parametrize("when", ["ordinary", "full read in progress", "daily read off"])
def test_a_damaged_position_means_reading_that_source_whole(
        transcripts, hub, settled, monkeypatch, reads, position, when):
    path = transcripts("p", "bad", [turn(1)])
    transcripts("p", "fine", [turn(2, session="fine")])
    ship.run()
    if when == "full read in progress":
        state_sql("INSERT INTO meta SELECT 'full_read_started', value FROM meta "
                  "WHERE key = 'full_read_at'")
    elif when == "daily read off":
        monkeypatch.setenv("AGENT_HISTORY_SHIP_FULL_HOURS", "0")
    state_sql("UPDATE ship_sources SET position = CAST(? AS TEXT) WHERE key LIKE '%bad%'",
              position)
    look = ship._look(path)
    path.write_text(path.read_text().replace(TEXT % 1, TEXT % 7))   # not at its end
    real = ship._look
    monkeypatch.setattr(ship, "_look", lambda p: look if p == path else real(p))
    reads.clear()
    assert ship.run() == 0
    assert set(reads) == {str(path)}
    assert texts(hub) == [TEXT % 1, TEXT % 2, TEXT % 7]
    reads.clear()
    assert ship.run() == 0
    assert reads == []                              # and the row is good again


@pytest.mark.parametrize("position", ["{", "5"])
def test_a_damaged_row_of_a_file_read_whole_is_not_trusted(
        isolated_env, hub, settled, reads, position):
    path = isolated_env / "codex/rollout-a.jsonl"
    path.parent.mkdir()
    append(path, cx.meta(), cx.message("user", TEXT % 1))
    ship.run()
    state_sql("UPDATE ship_sources SET position = ?", position)
    reads.clear()
    ship.run()
    ship.run()
    assert reads == [str(path)]


@pytest.mark.parametrize("bad", [
    msg("user", "half an emoji \ud83d in the text"),
    msg("user", "a fine text in a strange place", cwd="/work/\ud83d"),
    msg("user", "a fine text with a strange id", session=5),
    msg("user", "a fine text with a stranger id", session=["x"]),
], ids=["text", "cwd", "session number", "session list"])
def test_a_malformed_record_stops_neither_the_run_nor_waiting_batches(
        transcripts, hub, settled, waiting, capsys, bad):
    path = transcripts("p", "bad", [bad])
    transcripts("p", "last", [turn(2, session="last")])
    assert ship.run() == 0
    assert texts(hub) == [TEXT % 1, TEXT % 2]
    assert path.name in capsys.readouterr().err


def test_a_record_whose_text_is_not_text_is_only_counted(isolated_env):
    state = ship.State.open(writable=True)
    batches = ship.Batches(state, isolated_env, dry_run=False)
    record = adapters.Record("x", "/o", "s", "", "", "user", TEXT % 1)
    bad = dataclasses.replace(record, text=None)
    assert ship._add_records(batches, [bad, record]) == 1
    assert batches.new == 1
    state.close()


def test_a_deeply_nested_cwd_does_not_stop_the_run(transcripts, hub, settled, waiting):
    deep = []
    for _ in range(599):
        deep = [deep]
    transcripts("p", "deep", [turn(2, cwd=deep), turn(3)])
    assert ship.run() == 0
    assert texts(hub) == [TEXT % 1, TEXT % 2, TEXT % 3]     # JSON can carry it


def test_a_binary_cwd_does_not_stop_the_run(wal_hermes, hub, settled, waiting, capsys):
    wal_hermes.execute("INSERT INTO sessions (id, cwd) VALUES ('blob', x'ff00')")
    wal_hermes.executemany(
        "INSERT INTO messages (session_id, role, content, timestamp) "
        "VALUES (?, 'user', ?, 1770000001.5)",
        [("blob", "a row whose folder is binary"), ("h", "a good row after the bad one")])
    wal_hermes.commit()
    assert ship.run() == 0
    assert texts(hub) == ["a good row after the bad one", TEXT % 1,
                          "the original wording here"]
    assert "1 record(s) in hermes:" in capsys.readouterr().err


def test_a_bad_character_inside_a_redacted_value_does_not_matter(
        transcripts, hub, settled, capsys):
    """What is checked is what leaves, not what was read."""
    transcripts("p", "s", [msg(
        "user", "before it password=Zx9\ud83dQw8Er7Ty6 and after it")])
    assert ship.run() == 0
    assert texts(hub) == ["before it password=[REDACTED:assignment] and after it"]
    assert capsys.readouterr().err == ""


def test_an_adapter_that_cannot_look_for_its_files_stops_only_itself(
        transcripts, hub, settled, waiting, monkeypatch, capsys):
    def fails(self):
        raise OSError(5, "Input/output error")
    monkeypatch.setattr(CodexAdapter, "available", fails)
    transcripts("p", "s", [turn(2)])
    assert ship.run() == 0
    assert texts(hub) == [TEXT % 1, TEXT % 2]
    assert "could not read all of codex (OSError: Input/output error)" \
        in capsys.readouterr().err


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


def test_a_run_killed_between_queuing_and_saving_sends_once(
        transcripts, hub, settled, monkeypatch, reads):
    transcripts("p", "s", [turn(1)])
    with monkeypatch.context() as m:
        def die(*a, **k):
            raise KeyboardInterrupt
        m.setattr(ship.State, "save_sources", die)
        with pytest.raises(KeyboardInterrupt):
            ship.run()
    db = sqlite3.connect(config.ship_state_path())
    assert db.execute("SELECT count(*) FROM queued").fetchone() == (1,)
    db.close()
    assert rows() == {} and shipped(hub) == []
    reads.clear()
    ship.run()
    assert len(reads) == 1
    assert texts(hub) == [TEXT % 1]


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
            return real(batches, records)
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
        transcripts, hub, settled, capsys):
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
    before = list(db.iterdump())
    assert ship.run(dry_run=True) == 0
    assert "1 new record(s) would ship" in capsys.readouterr().out
    assert list(db.iterdump()) == before        # schema and rows as they were
    db.close()
    assert ship.run() == 0
    assert texts(hub) == [TEXT % 2]


@pytest.fixture
def old_keys(isolated_env, hub, settled):
    """A Codex file whose two records were shipped under their old keys."""
    path = isolated_env / "codex/rollout-old.jsonl"
    path.parent.mkdir()
    append(path, cx.meta(), cx.message("user", TEXT % 1), cx.message("user", TEXT % 2))
    ship.run()
    state_sql("DELETE FROM shipped")
    state_sql("DELETE FROM meta WHERE key = 'portable_migrated'")
    for rec in CodexAdapter().records():
        state_sql("INSERT INTO shipped VALUES (?)", ship.record_hash(
            rec.agent, rec.origin, rec.session_id, rec.timestamp, rec.role, rec.text))
    for batch in hub.iterdir():
        batch.unlink()
    return path


def migrated():
    return state_sql("SELECT value FROM meta WHERE key = 'portable_migrated'") == [("1",)]


@pytest.mark.parametrize("fault", ["read", "available"])
def test_a_key_migration_that_could_not_read_everything_is_not_done(
        old_keys, transcripts, hub, bad_disk, monkeypatch, capsys, fault):
    with monkeypatch.context() as m:
        if fault == "read":
            bad_disk[old_keys] = 2                  # the second message fails
        else:
            def fails(self):
                raise OSError(5, "Input/output error")
            m.setattr(CodexAdapter, "available", fails)
        assert cli.main(["ship", "--migrate-keys"]) == 1
        err = capsys.readouterr().err
        assert (str(old_keys) if fault == "read" else "all of codex") in err
        assert "not complete" in err and not migrated()
        transcripts("p", "s", [turn(9)])
        assert ship.run() == 0                      # the rest ships meanwhile
        assert texts(hub) == [TEXT % 9] and not migrated()
    bad_disk.clear()
    assert cli.main(["ship", "--migrate-keys"]) == 0
    assert migrated()
    old_keys.rename(old_keys.with_name("rollout-moved.jsonl"))
    assert ship.run() == 0
    assert texts(hub) == [TEXT % 9]                 # nothing was sent again


def test_a_held_back_message_does_not_keep_the_key_migration_open(
        old_keys, isolated_env, monkeypatch):
    path = gk.write_session(isolated_env, GROK)
    monkeypatch.setattr(time, "time", lambda: path.stat().st_mtime + 1)
    assert ship.run(migrate_only=True) == 0
    assert migrated()


def test_a_new_ship_db_has_no_keys_to_migrate(transcripts, hub, settled, reads):
    transcripts("p", "s", [turn(1)])
    assert ship.run(migrate_only=True) == 0
    assert migrated() and reads == []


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


# --------------------------------------------------------- the daily full read

@pytest.fixture
def clock(monkeypatch):
    """Hours to run ahead of the real clock."""
    real = time.time
    ahead = {"h": 1.0}
    monkeypatch.setattr(time, "time", lambda: real() + ahead["h"] * 3600)
    return ahead


def test_a_change_no_stat_shows_ships_within_a_day(transcripts, hub, clock,
                                                   monkeypatch, capsys):
    path = transcripts("p", "s", [turn(1)])
    monkeypatch.setattr(ship, "_look", lambda path: ("an old stat", 0.0))
    ship.run()
    path.write_text(path.read_text().replace(TEXT % 1, TEXT % 7))
    clock["h"] = 24.9
    capsys.readouterr()
    ship.run()
    assert texts(hub) == [TEXT % 1]                 # the miss this bounds
    assert "full read" not in capsys.readouterr().out
    clock["h"] = 25.1
    ship.run()
    assert "full read of all history (the last one is over 24 h old)" \
        in capsys.readouterr().out
    assert texts(hub) == [TEXT % 1, TEXT % 7]
    ship.run()
    assert "full read" not in capsys.readouterr().out


@pytest.mark.parametrize("hours, later, due", [
    ("0", 29, False), ("-3", 29, False), ("100", 29, False),
    ("2", 1.9, False), ("2", 3, True), ("0.5", 0.6, True),
    ("", 23, False), ("", 29, True), ("soon", 23, False), ("soon", 29, True),
    ("nan", 23, False), ("nan", 29, True)])
def test_the_interval_is_a_setting(transcripts, hub, clock, reads, monkeypatch,
                                   hours, later, due):
    monkeypatch.setenv("AGENT_HISTORY_SHIP_FULL_HOURS", hours)
    transcripts("p", "s", [turn(1)])
    ship.run()
    clock["h"] += later
    reads.clear()
    ship.run()
    assert len(reads) == due


@pytest.mark.parametrize("back", [0.1, 23, 1000])
def test_a_full_read_dated_in_the_future_is_done_again(transcripts, hub, clock, reads,
                                                       back):
    clock["h"] = 1 + back
    transcripts("p", "s", [turn(1)])
    ship.run()
    clock["h"] = 1
    reads.clear()
    ship.run()
    ship.run()
    assert len(reads) == 1


@pytest.mark.parametrize("hours", ["", "0"])
@pytest.mark.parametrize("key", ["full_read_at", "full_read_started"])
@pytest.mark.parametrize("value", [
    "nan", "inf", "-inf", "-5", "?", "", None, b"\xff", "9e9"])
def test_a_saved_time_that_cannot_be_right_means_a_clean_full_read(
        transcripts, hub, settled, waiting, monkeypatch, capsys, reads,
        hours, key, value):
    monkeypatch.setenv("AGENT_HISTORY_SHIP_FULL_HOURS", hours)
    path = transcripts("p", "s", [turn(2)])
    look = ship._look(path)
    monkeypatch.setattr(ship, "_look", lambda path: look)
    ship.run()
    path.write_text(path.read_text().replace(TEXT % 2, TEXT % 7))   # no stat shows it
    state_sql("INSERT OR REPLACE INTO meta(key, value) VALUES (?, CAST(? AS TEXT))",
              key, value)
    reads.clear()
    capsys.readouterr()
    assert ship.run() == 0
    assert "missing or not valid" in capsys.readouterr().out
    assert len(reads) == 2
    assert texts(hub) == [TEXT % 1, TEXT % 2, TEXT % 7]
    reads.clear()
    assert ship.run() == 0
    assert reads == []                              # and the times are good again


def test_a_missing_time_means_a_full_read(transcripts, hub, settled, reads):
    transcripts("p", "s", [turn(1)])
    ship.run()
    state_sql("DELETE FROM meta WHERE key = 'full_read_at'")
    reads.clear()
    ship.run()
    ship.run()
    assert len(reads) == 1


def test_a_full_read_cut_short_goes_on_and_counts_from_its_start(
        transcripts, hub, clock, reads, monkeypatch, capsys):
    for n in range(4):
        transcripts("p", f"s{n}", [turn(n, session=f"s{n}")])
    ship.run()
    clock["h"] = 30
    monkeypatch.setattr(ship, "CHECKPOINT_SECONDS", 0.0)
    real = ship._add_records
    reads.clear()
    with monkeypatch.context() as m:
        def die_on_third(batches, records):
            if len(reads) == 3:
                raise KeyboardInterrupt
            return real(batches, records)
        m.setattr(ship, "_add_records", die_on_third)
        with pytest.raises(KeyboardInterrupt):
            ship.run()
    reads.clear()
    capsys.readouterr()
    clock["h"] = 40
    ship.run()
    assert "cut short" in capsys.readouterr().out
    assert len(reads) == 2
    clock["h"] = 53                                 # 23 h after it began
    reads.clear()
    ship.run()
    assert reads == []
    clock["h"] = 55                                 # 25 h after, 15 h after it ended
    ship.run()
    assert len(reads) == 4


def test_a_dry_run_does_not_count_as_the_full_read(transcripts, hub, clock, reads):
    transcripts("p", "s", [turn(1)])
    ship.run()
    clock["h"] = 30
    reads.clear()
    ship.run(dry_run=True)
    ship.run()
    assert len(reads) == 2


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


@needs_vec
@pytest.mark.parametrize("fault", ["record", "index", "watermark"])
def test_a_bad_backfill_stops_nothing_and_is_tried_again(
        transcripts, hub, settled, fake_embed, monkeypatch, capsys, fault):
    gone = [transcripts("p", f"gone{n}", [turn(n, session=f"gone{n}")]) for n in (2, 3)]
    index.run()
    for path in gone:
        path.unlink()
    transcripts("p", "kept", [turn(1)])
    db = store.open_for_maintenance()
    with monkeypatch.context() as m:
        if fault == "record":
            with db:
                db.execute("UPDATE chunks SET cwd = x'ff' WHERE text = ?", (TEXT % 2,))
        elif fault == "index":
            def fails():
                raise sqlite3.OperationalError("disk I/O error")
            m.setattr(store, "open_for_maintenance", fails)
        else:
            ship.run(migrate_only=True)
            state_sql("INSERT INTO meta VALUES ('backfill_id', '?')")
        assert ship.run(backfill=True) == 0
    err = capsys.readouterr().err
    first = {"record": [1, 3], "index": [1], "watermark": [1, 2, 3]}[fault]
    assert texts(hub) == [TEXT % n for n in first]
    assert ("the local index" in err) == (fault != "watermark")
    with db:
        db.execute("UPDATE chunks SET cwd = '/work'")
    db.close()
    assert ship.run(backfill=True) == 0
    assert texts(hub) == [TEXT % n for n in (1, 2, 3)]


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
@pytest.mark.parametrize("text", ["ok", "a text long enough to be shipped"])
def test_a_file_name_that_is_not_utf8_does_not_stop_the_run(transcripts, hub, settled,
                                                            text):
    path = transcripts("p", "s", [msg("user", text)])
    try:
        os.rename(path, os.fsencode(path.parent) + b"/bad-\xff.jsonl")
    except OSError:
        pytest.skip("this file system only takes UTF-8 names")
    transcripts("p", "fine", [turn(1)])
    assert ship.run() == 0
    assert len(rows()) == 2
    assert texts(hub) == [TEXT % 1]
