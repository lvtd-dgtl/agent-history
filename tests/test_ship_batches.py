"""Batches are capped by encoded bytes (newline included) as well as lines;
a record whose line alone is over the cap is refused, never split."""
from __future__ import annotations

import json
import shutil
import sqlite3

import pytest

from agent_history import config, ship
from conftest import msg
from test_ship_http import _db, http_hub, policy_file  # noqa: F401  (fixtures)

MIB = 1024 * 1024


def _batches(tmp_path, **kw):
    state = ship.State.open(writable=True, dest=kw.pop("dest", "hub"))
    outbox = tmp_path / "box"
    outbox.mkdir(exist_ok=True)
    return state, ship.Batches(state, outbox, False, **kw)


def _add(b, text, ts="2026-01-01T00:00:00Z"):
    return b.add(agent="claude-code", origin="/o/s.jsonl", session_id="s1",
                 cwd="/work", timestamp=ts, role="user", text=text)


def _overhead(tmp_path):
    """Encoded bytes of a line (with newline) besides its text."""
    state, b = _batches(tmp_path, dest="probe")
    _add(b, "x")
    b.flush()
    (f,) = b.outbox.glob("*.jsonl")
    size = f.stat().st_size - 1
    f.unlink()
    state.close()
    return size


def _text_of(nbytes):
    """Multibyte text of exactly ``nbytes`` UTF-8 bytes (4-, 2- and 1-byte
    characters), none of which JSON escapes."""
    four, rest = divmod(nbytes, 4)
    return "\U0001F600" * four + "é" * (rest // 2) + "x" * (rest % 2)


def test_a_line_of_exactly_1mib_ships_and_one_byte_more_is_refused(tmp_path):
    overhead = _overhead(tmp_path)
    state, b = _batches(tmp_path, refuse_oversize=True)
    exact = _text_of(MIB - overhead)
    assert len(exact.encode()) == MIB - overhead
    d1 = _add(b, exact, "2026-01-01T00:00:01Z")
    d2 = _add(b, _text_of(MIB - overhead + 1), "2026-01-01T00:00:02Z")
    d3 = _add(b, "a small record after the big ones", "2026-01-01T00:00:03Z")
    b.flush()
    files = sorted(b.outbox.glob("*.jsonl"), key=lambda f: f.name)
    sizes = [f.stat().st_size for f in files]
    assert sizes[0] == MIB, "exactly at the cap: one batch, never split"
    assert len(files) == 2
    lines = [json.loads(line) for f in files for line in f.read_text().splitlines()]
    assert [r["timestamp"][-3:] for r in lines] == ["01Z", "03Z"]
    assert b.oversized == 1 and b.new == 2
    # refused, accounted for, never re-collected, never marked shipped
    assert state.db.execute("SELECT reason, bytes FROM dropped WHERE hash = ?",
                            (d2,)).fetchone() == ("oversized", MIB + 1)
    assert state.known(d2) and not state.shipped(d2)
    queued = {h for (h,) in state.db.execute("SELECT hash FROM queued")}
    assert queued == {d1, d3}
    state.close()


def test_batches_split_on_bytes_with_whole_lines_only(tmp_path):
    state, b = _batches(tmp_path, max_bytes=2000)
    texts = [f"record {i} " + "é😀" * (i % 37) for i in range(120)]
    digests = [_add(b, t, f"2026-01-01T00:{i // 60:02d}:{i % 60:02d}Z")
               for i, t in enumerate(texts)]
    b.flush()
    files = sorted(b.outbox.glob("*.jsonl"), key=lambda f: f.name)
    assert len(files) > 5
    got = []
    for f in files:
        raw = f.read_bytes()
        assert len(raw) <= 2000 and raw.endswith(b"\n")
        got += [json.loads(line)["text"] for line in raw.decode().splitlines()]
        # the line map matches the file, line for line
        hashes = state.line_hashes(f.name)
        assert len(hashes) == len(raw.decode().splitlines())
    assert got == texts
    order = [h for f in files for _, h in sorted(state.line_hashes(f.name).items())]
    assert order == digests
    state.close()


def test_the_line_cap_still_applies(tmp_path, monkeypatch):
    monkeypatch.setattr(ship, "BATCH_LINES", 4)
    state, b = _batches(tmp_path)
    for i in range(10):
        _add(b, f"short record {i}", f"2026-01-01T00:00:{i:02d}Z")
    b.flush()
    assert sorted(len(f.read_text().splitlines()) for f in b.outbox.glob("*.jsonl")) \
        == [2, 4, 4]
    state.close()


def test_http_refuses_an_oversized_record_and_ships_the_rest(
        transcripts, http_hub, capsys):  # noqa: F811
    transcripts("proj", "s", [
        msg("user", "before the big one, long enough", timestamp="2026-01-01T00:00:01Z"),
        msg("user", _text_of(MIB), timestamp="2026-01-01T00:00:02Z"),
        msg("user", "after the big one, long enough", timestamp="2026-01-01T00:00:03Z")])
    assert ship.run() == 0
    out = capsys.readouterr().out
    assert "refused 1 record(s)" in out
    assert sorted(r["text"] for r in http_hub.records()) == [
        "after the big one, long enough", "before the big one, long enough"]
    assert all(len(body) <= MIB for body in http_hub.stored.values())
    ship.run(status=True)
    assert "1 record(s) refused as over" in capsys.readouterr().out
    # not collected (or counted as new) again
    assert ship.run() == 0
    assert "refused" not in capsys.readouterr().out
    assert len(http_hub.requests) == 1


def test_nothing_settles_before_its_batch_is_accepted_and_resume_is_exact(
        transcripts, http_hub, monkeypatch):  # noqa: F811
    monkeypatch.setattr(ship, "MAX_BATCH_BYTES", 1500)
    transcripts("proj", "s", [msg("user", f"record {i} " + "ü" * 200,
                                  timestamp=f"2026-01-01T00:00:{i:02d}Z")
                              for i in range(20)])
    http_hub.mode = "locked"
    assert ship.run() == 1
    files = list(config.outbox_dir("hub").glob("*.jsonl"))
    assert len(files) > 3
    assert _db().execute("SELECT count(*) FROM shipped").fetchone()[0] == 0
    assert _db().execute("SELECT count(*) FROM queued").fetchone()[0] == 20

    # The hub takes the first two batches, then locks again.
    calls = []
    from agent_history import ship_http
    real = ship_http.post_batch

    def flaky(dest, body, timeout=60):
        calls.append(body)
        http_hub.mode = "ok" if len(calls) <= 2 else "locked"
        return real(dest, body, timeout)

    monkeypatch.setattr(ship_http, "post_batch", flaky)
    assert ship.run() == 1
    assert _db().execute("SELECT count(*) FROM receipts").fetchone()[0] == 2
    shipped = _db().execute("SELECT count(*) FROM shipped").fetchone()[0]
    assert 0 < shipped < 20
    assert shipped == sum(len(b.splitlines()) for b in calls[:2])

    monkeypatch.setattr(ship_http, "post_batch", real)
    http_hub.mode = "ok"
    assert ship.run() == 0
    texts = [r["text"] for r in http_hub.records()]
    assert len(texts) == 20 and len(set(texts)) == 20, "every record exactly once"


def test_ssh_keeps_sending_a_single_big_record_in_a_batch_of_its_own(
        transcripts, tmp_path, monkeypatch):
    """The rsync hub takes any size: an over-cap record is not refused there,
    it just travels alone (as before batches had a byte cap)."""
    landing = tmp_path / "landing"
    landing.mkdir()
    monkeypatch.setenv("AGENT_HISTORY_HUB_INGEST", "ahub@example.invalid:")

    def upload(files, dest, key):
        for f in files:
            shutil.copy(f, landing / f.name)
        return True

    monkeypatch.setattr(ship, "upload", upload)
    monkeypatch.setattr(ship, "MAX_BATCH_BYTES", 1000)
    transcripts("proj", "s", [
        msg("user", "the small one before the big one", timestamp="2026-01-01T00:00:01Z"),
        msg("user", " ".join(f"word{i}" for i in range(800)), timestamp="2026-01-01T00:00:02Z"),
        msg("user", "the small one after the big one", timestamp="2026-01-01T00:00:03Z")])
    assert ship.run() == 0
    sizes = sorted(len(f.read_text().splitlines()) for f in landing.glob("*.jsonl"))
    assert sum(sizes) == 3
    big = [f for f in landing.glob("*.jsonl") if f.stat().st_size > 1000]
    assert len(big) == 1 and len(big[0].read_text().splitlines()) == 1
    db = sqlite3.connect(config.ship_state_path())
    assert db.execute("SELECT count(*) FROM shipped").fetchone()[0] == 3
