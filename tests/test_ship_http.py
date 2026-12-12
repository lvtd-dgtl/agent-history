"""`ship` to http destinations: per-destination state, the SessionHull
`/v1/batches` contract, durable receipts, and the old layout kept as is.

Every hub here is a local fake (`fakehub.FakeHub`) on 127.0.0.1; nothing
opens a connection anywhere else, and no test runs rsync or ssh.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import stat

import pytest

from agent_history import backup, cli, config, ship, ship_http
from conftest import msg
import fakehub

TOKEN = "tok-" + "Zq9" * 12   # synthetic


def _token_file(path, mode=0o600, token=TOKEN):
    path.write_text(token + "\n")
    path.chmod(mode)
    return path


@pytest.fixture
def policy_file(tmp_path, monkeypatch):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"agents": ["claude-code"], "projects": ["/work"]}))
    monkeypatch.setenv("AGENT_HISTORY_SHIP_POLICY", str(path))
    return path


@pytest.fixture
def http_hub(tmp_path, monkeypatch, policy_file):
    hub = fakehub.FakeHub(TOKEN)
    monkeypatch.setenv("AGENT_HISTORY_HUB_URL", hub.url)
    monkeypatch.setenv("AGENT_HISTORY_HUB_TOKEN_FILE",
                       str(_token_file(tmp_path / "hub.token")))
    yield hub
    hub.close()


@pytest.fixture
def ssh_landing(tmp_path, monkeypatch):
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


def _lines(landing):
    out = []
    for f in sorted(landing.glob("*.jsonl")):
        out += [json.loads(line) for line in f.read_text().splitlines()]
    return out


def _db(name="hub"):
    return sqlite3.connect(config.ship_state_path(name))


def _three(transcripts):
    transcripts("proj", "s", [msg("user", f"message {i} worth shipping to the hub",
                                  timestamp=f"2026-01-01T00:00:0{i}Z")
                              for i in range(3)])


# ------------------------------------------------------------ the happy path

def test_http_ships_settles_on_matching_receipt_and_sends_once(transcripts, http_hub):
    _three(transcripts)
    assert ship.run() == 0
    assert len(http_hub.stored) == 1 and len(http_hub.records()) == 3
    (req,) = http_hub.requests
    body = req["body"]
    assert req["headers"]["Idempotency-Key"] == hashlib.sha256(body).hexdigest()
    assert req["host_values"] == [f"127.0.0.1:{http_hub.port}"]
    assert "Origin" not in req["headers"]
    assert req["headers"]["Authorization"] == f"Bearer {TOKEN}"
    db = _db()
    (sha, records, dup), = db.execute("SELECT sha256, records, duplicate FROM receipts")
    assert (sha, records, dup) == (hashlib.sha256(body).hexdigest(), 3, 0)
    assert db.execute("SELECT count(*) FROM shipped").fetchone()[0] == 3
    assert db.execute("SELECT count(*) FROM queued").fetchone()[0] == 0
    assert not list(config.outbox_dir("hub").glob("*"))
    # The ssh layout is untouched: no ship.db, no outbox.
    assert not config.ship_state_path().exists() and not config.outbox_dir().exists()
    assert ship.run() == 0
    assert len(http_hub.requests) == 1, "nothing new: nothing sent"


@pytest.mark.skipif(config.WINDOWS, reason="Windows has no POSIX mode bits")
def test_http_state_and_outbox_are_owner_only(transcripts, http_hub):
    http_hub.mode = "locked"
    transcripts("proj", "s", [msg("user", "a message worth shipping to the hub")])
    ship.run()
    assert stat.S_IMODE(config.outbox_dir("hub").stat().st_mode) == 0o700
    (batch,) = config.outbox_dir("hub").glob("*.jsonl")
    assert stat.S_IMODE(batch.stat().st_mode) == 0o600
    assert stat.S_IMODE(config.ship_state_path("hub").stat().st_mode) == 0o600


# --------------------------------------------- lost replies and duplicates

def test_a_lost_reply_is_retried_with_the_same_bytes_and_settles_once(
        transcripts, http_hub):
    _three(transcripts)
    http_hub.drop_once = True          # hub writes the batch, the reply is lost
    assert ship.run() == 1
    assert len(http_hub.stored) == 1   # it did arrive
    (waiting,) = config.outbox_dir("hub").glob("*.jsonl")
    assert _db().execute("SELECT count(*) FROM shipped").fetchone()[0] == 0

    assert ship.run() == 0
    first, second = http_hub.requests
    assert first["body"] == second["body"]
    assert first["headers"]["Idempotency-Key"] == second["headers"]["Idempotency-Key"]
    assert len(http_hub.stored) == 1, "one copy on the hub"
    db = _db()
    assert db.execute("SELECT count(*), sum(duplicate) FROM receipts").fetchone() == (1, 1)
    assert db.execute("SELECT count(*) FROM shipped").fetchone()[0] == 3
    assert not waiting.exists()
    assert ship.run() == 0 and len(http_hub.requests) == 2


def test_a_duplicate_true_receipt_with_a_matching_sha_settles(transcripts, http_hub):
    """The hub already holds the batch (e.g. sent by an earlier run that died
    before recording it): 200 duplicate=true settles like duplicate=false."""
    _three(transcripts)
    http_hub.mode = "locked"
    ship.run()
    (waiting,) = config.outbox_dir("hub").glob("*.jsonl")
    body = waiting.read_bytes()
    http_hub.stored[hashlib.sha256(body).hexdigest()] = body
    http_hub.mode = "ok"
    assert ship.run() == 0
    assert _db().execute("SELECT duplicate FROM receipts").fetchone() == (1,)
    assert _db().execute("SELECT count(*) FROM shipped").fetchone()[0] == 3
    assert len(http_hub.stored) == 1


def test_settled_but_not_yet_removed_is_not_sent_again(transcripts, http_hub):
    """A crash after the receipt was recorded but before the file went."""
    _three(transcripts)
    assert ship.run() == 0
    (req,) = http_hub.requests
    (config.outbox_dir("hub") / "again.jsonl").write_bytes(req["body"])
    assert ship.run() == 0
    assert len(http_hub.requests) == 1
    assert not list(config.outbox_dir("hub").glob("*.jsonl"))


# ---------------------------------------------------- refusals and outages

def test_vault_locked_keeps_everything_for_the_next_run(transcripts, http_hub, capsys):
    _three(transcripts)
    http_hub.mode = "locked"
    assert ship.run() == 1
    assert "vault_locked" in capsys.readouterr().err
    assert len(list(config.outbox_dir("hub").glob("*.jsonl"))) == 1
    assert ship.run() == 1
    assert len(list(config.outbox_dir("hub").glob("*.jsonl"))) == 1, "not re-batched"
    http_hub.mode = "ok"
    assert ship.run() == 0
    assert len(http_hub.records()) == 3


def test_an_unreachable_hub_keeps_everything(transcripts, http_hub, monkeypatch):
    _three(transcripts)
    http_hub.close()
    assert ship.run() == 1
    assert len(list(config.outbox_dir("hub").glob("*.jsonl"))) == 1
    assert _db().execute("SELECT count(*) FROM queued").fetchone()[0] == 3
    assert _db().execute("SELECT count(*) FROM shipped").fetchone()[0] == 0


def test_a_rejected_batch_is_held_backs_off_and_is_shown(transcripts, http_hub,
                                                         monkeypatch, capsys):
    _three(transcripts)
    http_hub.mode = "reject"
    assert ship.run() == 1
    assert "invalid_record" in capsys.readouterr().err
    assert len(http_hub.requests) == 1
    # Straight away: held, not sent again (no loop), still counted as waiting.
    assert ship.run() == 1
    assert len(http_hub.requests) == 1
    assert _db().execute("SELECT count(*) FROM shipped").fetchone()[0] == 0
    assert ship.run(status=True) == 0
    out = capsys.readouterr().out
    assert "HELD" in out and "rejected" in out and "422" in out
    assert cli.main(["doctor"]) in (0, 1)
    assert "HELD" in capsys.readouterr().out
    # Once the back-off has passed it goes again, and settles when accepted.
    real = ship.time.time
    monkeypatch.setattr(ship.time, "time", lambda: real() + ship.REJECT_BACKOFF[0] + 1)
    http_hub.mode = "ok"
    assert ship.run() == 0
    assert len(http_hub.requests) == 2
    assert _db().execute("SELECT count(*) FROM held").fetchone()[0] == 0
    assert len(http_hub.records()) == 3


def test_a_mismatched_receipt_never_settles(transcripts, http_hub):
    _three(transcripts)
    http_hub.mode = "bad_receipt"
    assert ship.run() == 1
    assert _db().execute("SELECT count(*) FROM shipped").fetchone()[0] == 0
    assert _db().execute("SELECT status FROM held").fetchone() == ("bad_receipt",)
    assert len(list(config.outbox_dir("hub").glob("*.jsonl"))) == 1


def test_a_batch_the_hub_calls_too_big_is_split_and_lone_lines_kept_aside(
        transcripts, http_hub, monkeypatch, capsys):
    monkeypatch.setattr(fakehub, "MAX", 50)   # not even one line fits
    _three(transcripts)
    assert ship.run() == 1
    err = capsys.readouterr().err
    assert "too big" in err
    assert not list(config.outbox_dir("hub").glob("*.jsonl"))
    kept = list(config.outbox_dir("hub").glob("*" + ship.TOO_BIG))
    assert len(kept) == 3 and all(len(k.read_text().splitlines()) == 1 for k in kept)
    db = _db()
    assert db.execute("SELECT count(*) FROM held WHERE status = 'too_big'"
                      ).fetchone()[0] == 3
    assert db.execute("SELECT count(*) FROM shipped").fetchone()[0] == 0
    assert db.execute("SELECT count(*) FROM queued").fetchone()[0] == 0
    n = len(http_hub.requests)
    assert n == 5   # 3 lines, then 1 + 2, then 1 + 1
    ship.run()
    assert len(http_hub.requests) == n, "not sent again"
    ship.run(status=True)
    assert "too_big" in capsys.readouterr().out


# ----------------------------------------------- transport safety and config

def test_plain_http_is_loopback_only():
    for url in ("http://10.0.0.5:8080", "http://localhost:8080",
                "http://example.invalid:80", "http://0.0.0.0:1"):
        with pytest.raises(ship_http.TransportError):
            ship_http.endpoint(url)
    for url in ("ftp://127.0.0.1:1", "http://u:p@127.0.0.1:1", "http://127.0.0.1:1/?q=1"):
        with pytest.raises(ship_http.TransportError):
            ship_http.endpoint(url)
    assert ship_http.endpoint("http://127.0.0.1:8123").host_header == "127.0.0.1:8123"
    assert ship_http.endpoint("http://[::1]:8123").host == "::1"
    assert ship_http.endpoint("https://hub.example.invalid").port == 443
    assert ship_http.endpoint("http://127.0.0.1:9", "hub.local:9").host_header == "hub.local:9"
    with pytest.raises(ship_http.TransportError):
        ship_http.endpoint("http://127.0.0.1:9", "evil\r\nX: y")


def test_non_loopback_http_destination_ships_nothing(transcripts, http_hub,
                                                     monkeypatch, capsys):
    monkeypatch.setenv("AGENT_HISTORY_HUB_URL", "http://192.0.2.10:8080")
    _three(transcripts)
    assert ship.run() == 1
    assert "loopback" in capsys.readouterr().err
    assert http_hub.requests == []


@pytest.mark.skipif(config.WINDOWS, reason="Windows has no POSIX mode bits")
@pytest.mark.parametrize("mode", [0o640, 0o604, 0o644])
def test_a_token_file_others_can_read_is_refused(transcripts, http_hub, tmp_path,
                                                 monkeypatch, capsys, mode):
    loose = _token_file(tmp_path / "loose.token", mode)
    monkeypatch.setenv("AGENT_HISTORY_HUB_TOKEN_FILE", str(loose))
    _three(transcripts)
    assert ship.run() == 1
    cap = capsys.readouterr()
    assert "chmod 600" in cap.err
    assert http_hub.requests == []
    assert TOKEN not in cap.out + cap.err


def test_the_token_never_reaches_output_argv_or_env(transcripts, http_hub,
                                                   monkeypatch, capsys):
    seen_argv = []
    real_run = ship.subprocess.run
    monkeypatch.setattr(ship.subprocess, "run",
                        lambda argv, *a, **k: seen_argv.append(argv) or real_run(argv, *a, **k))
    _three(transcripts)
    http_hub.mode = "locked"
    ship.run()
    http_hub.mode = "reject"
    ship.run()
    http_hub.mode = "ok"
    monkeypatch.setattr(ship.time, "time", lambda: 10**12)
    ship.run()
    ship.run(status=True)
    cli.main(["doctor"])
    cap = capsys.readouterr()
    assert TOKEN not in cap.out + cap.err
    assert not any(TOKEN in " ".join(map(str, a)) for a in seen_argv)
    assert not any(TOKEN in v for v in os.environ.values())
    # nor in the local state or outbox
    data = b"".join(p.read_bytes() for p in config.data_home().rglob("*") if p.is_file())
    assert TOKEN.encode() not in data


def test_proxy_settings_are_ignored(transcripts, http_hub, monkeypatch):
    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "all_proxy"):
        monkeypatch.setenv(name, "http://192.0.2.1:3128")
    _three(transcripts)
    assert ship.run() == 0
    assert len(http_hub.records()) == 3


def test_a_configured_host_header_is_sent_exactly(transcripts, http_hub, monkeypatch):
    http_hub.host_header = "shull.local:7777"
    monkeypatch.setenv("AGENT_HISTORY_HUB_HOST", "shull.local:7777")
    _three(transcripts)
    assert ship.run() == 0
    assert http_hub.requests[0]["host_values"] == ["shull.local:7777"]


def test_misconfigured_destinations_fail_closed(transcripts, http_hub, monkeypatch,
                                               capsys):
    _three(transcripts)
    monkeypatch.delenv("AGENT_HISTORY_HUB_TOKEN_FILE")
    assert ship.run() == 1
    assert "AGENT_HISTORY_HUB_TOKEN_FILE" in capsys.readouterr().err
    monkeypatch.setenv("AGENT_HISTORY_HUB_TOKEN_FILE", "/nonexistent")
    monkeypatch.setenv("AGENT_HISTORY_HUB_URL_SSH", http_hub.url)
    assert ship.run() == 1
    assert "not allowed" in capsys.readouterr().err
    assert http_hub.requests == []


# -------------------------------------------- several destinations, old layout

def test_a_second_hub_gets_its_own_copy(transcripts, http_hub, ssh_landing,
                                        tmp_path, monkeypatch):
    second = fakehub.FakeHub(TOKEN)
    try:
        monkeypatch.setenv("AGENT_HISTORY_HUB_URL_SECOND", second.url)
        monkeypatch.setenv("AGENT_HISTORY_HUB_TOKEN_FILE_SECOND",
                           str(_token_file(tmp_path / "second.token")))
        _three(transcripts)
        assert [d.name for d in config.destinations()] == ["ssh", "hub", "second"]
        assert ship.run() == 0
        assert len(_lines(ssh_landing)) == 3
        assert len(http_hub.records()) == 3
        assert len(second.records()) == 3
        for name in ("hub", "second"):
            assert config.ship_state_path(name).exists()
            assert config.outbox_dir(name).is_dir()
        # One destination down does not hold back the others, and it catches
        # up later with its own state.
        transcripts("proj", "s2", [msg("user", "a later message for every hub",
                                       session="sess-2")])
        second.mode = "locked"
        assert ship.run() == 1
        assert len(_lines(ssh_landing)) == 4 and len(http_hub.records()) == 4
        assert len(second.records()) == 3
        second.mode = "ok"
        assert ship.run() == 0
        assert len(second.records()) == 4
        assert len(_lines(ssh_landing)) == 4 and len(http_hub.records()) == 4
        assert ship.run(only="second") == 0
    finally:
        second.close()


_OLD_SCHEMA = """
CREATE TABLE shipped (hash TEXT PRIMARY KEY);
CREATE TABLE queued  (hash TEXT PRIMARY KEY, batch TEXT NOT NULL);
CREATE INDEX idx_queued_batch ON queued(batch);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE files (
    path TEXT PRIMARY KEY, size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL,
    offset INTEGER NOT NULL, bridges TEXT NOT NULL DEFAULT '{}');
"""


def test_an_old_layout_becomes_the_ssh_destination_with_zero_resends(
        transcripts, ssh_landing, http_hub):
    """ship.db and outbox/ as 0.21.1 left them: one record shipped, one
    queued in a batch still in the outbox."""
    path = transcripts("proj", "s", [
        msg("user", "the record that was shipped long ago",
            timestamp="2026-01-01T00:00:01Z"),
        msg("user", "the record still waiting in the outbox",
            timestamp="2026-01-01T00:00:02Z")])
    home = config.ensure_data_home()
    db = sqlite3.connect(home / "ship.db")
    db.executescript(_OLD_SCHEMA)
    h_sent = ship.portable_hash("claude-code", str(path), "sess-1",
                                "2026-01-01T00:00:01Z", "user",
                                "the record that was shipped long ago")
    h_wait = ship.portable_hash("claude-code", str(path), "sess-1",
                                "2026-01-01T00:00:02Z", "user",
                                "the record still waiting in the outbox")
    db.execute("INSERT INTO shipped VALUES (?)", (h_sent,))
    db.execute("INSERT INTO queued VALUES (?, 'old-0001.jsonl')", (h_wait,))
    db.execute("INSERT INTO meta VALUES ('portable_migrated', '1')")
    db.commit()
    db.close()
    (home / "outbox").mkdir()
    (home / "outbox" / "old-0001.jsonl").write_text(json.dumps(
        {"v": 1, "machine": "testbox", "agent": "claude-code", "origin": str(path),
         "session_id": "sess-1", "cwd": "/work", "timestamp": "2026-01-01T00:00:02Z",
         "role": "user", "text": "the record still waiting in the outbox"}) + "\n")

    assert ship.run() == 0
    # ssh: only the waiting batch went, nothing was re-sent.
    assert [f.name for f in ssh_landing.glob("*.jsonl")] == ["old-0001.jsonl"]
    assert len(_lines(ssh_landing)) == 1
    db = sqlite3.connect(home / "ship.db")
    assert {r[0] for r in db.execute("SELECT hash FROM shipped")} == {h_sent, h_wait}
    # the new destination got its own full copy, with its own state
    assert sorted(r["text"] for r in http_hub.records()) == [
        "the record still waiting in the outbox", "the record that was shipped long ago"]
    assert ship.run() == 0
    assert len(_lines(ssh_landing)) == 1 and len(http_hub.records()) == 2


def test_destination_stores_are_backed_up_before_a_new_version_writes(
        transcripts, http_hub):
    http_hub.mode = "locked"
    transcripts("proj", "s", [msg("user", "a message worth shipping to the hub")])
    ship.run()
    assert backup.backups() == [], "fresh stores are stamped, not copied"
    (config.data_home() / backup.STAMP).write_text("0.19.0\n")
    ship.run()
    (made, manifest), = backup.backups()
    assert "ship-hub.db" in manifest["files"]
    assert "outbox-hub" in manifest["extras"]
    assert list((made / "outbox-hub").glob("*.jsonl"))
    # and a restore puts a waiting batch back
    for f in config.outbox_dir("hub").glob("*.jsonl"):
        f.unlink()
    backup.restore(made)
    assert list(config.outbox_dir("hub").glob("*.jsonl"))
