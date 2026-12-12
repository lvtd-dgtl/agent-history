"""Fixes from the independent review of the ship policy and http transport:
the policy is per destination (the ssh hub is never narrowed by one meant
for an http hub), policy paths cannot escape by ``..`` or another user's
home, a widened policy re-runs the backfill, a 413 splits instead of
stranding good records, a machine mismatch is named, and an http batch
settles only on a receipt."""
from __future__ import annotations

import json
import shutil

import pytest

from agent_history import cli, config, index, policy, ship, store, sync
from conftest import msg
from test_ship_http import (TOKEN, _db, _lines, _three, _token_file,  # noqa: F401
                            http_hub, policy_file, ssh_landing)
import fakehub

needs_vec = pytest.mark.skipif(
    not store.extensions_supported(), reason="this Python cannot load sqlite-vec")


def _policy(tmp_path, agents=("claude-code",), projects=("/work",), name="policy.json"):
    path = tmp_path / name
    path.write_text(json.dumps({"agents": list(agents), "projects": list(projects)}))
    return path


def _two_projects(transcripts):
    transcripts("work", "s", [msg("user", "a record from the allowed project here",
                                  cwd="/work/app", session="w1")])
    transcripts("secret", "s", [msg("user", "a record from the private project here",
                                    cwd="/secret/stuff", session="p1",
                                    timestamp="2026-01-01T00:00:05Z")])


def _snapshot(outbox):
    return {f.name: f.read_bytes() for f in sorted(outbox.glob("*.jsonl"))}


# ------------------------------------------- 1. the policy is per destination

def test_a_policy_for_the_http_hub_never_narrows_the_ssh_hub(
        transcripts, http_hub, ssh_landing, monkeypatch):  # noqa: F811
    """AGENT_HISTORY_SHIP_POLICY (http only) set, both destinations configured:
    ssh gets every record and its waiting batches stay byte-identical."""
    _two_projects(transcripts)
    monkeypatch.setattr(ship, "upload", lambda files, dest, key: False)
    http_hub.mode = "locked"
    ship.run()
    before = _snapshot(config.outbox_dir())
    assert len(before) == 1
    assert sum(len(b.splitlines()) for b in before.values()) == 2
    ship.run()   # a retry re-checks nothing on the ssh side
    assert _snapshot(config.outbox_dir()) == before

    def upload(files, dest, key):
        for f in files:
            shutil.copy(f, ssh_landing / f.name)
            f.unlink()
        return True

    monkeypatch.setattr(ship, "upload", upload)
    http_hub.mode = "ok"
    assert ship.run() == 0
    assert {f.name: f.read_bytes() for f in ssh_landing.glob("*.jsonl")} == before
    assert sorted(r["cwd"] for r in _lines(ssh_landing)) == ["/secret/stuff", "/work/app"]
    assert [r["cwd"] for r in http_hub.records()] == ["/work/app"]
    assert not _db("ssh").execute("SELECT count(*) FROM dropped").fetchone()[0]


def test_ship_policy_flag_applies_to_ssh_only_with_to_ssh(
        transcripts, ssh_landing, tmp_path, capsys):  # noqa: F811
    _two_projects(transcripts)
    narrow = _policy(tmp_path)
    assert ship.run(policy_path=str(narrow)) == 0
    assert "only with --to ssh" in capsys.readouterr().out
    assert len(_lines(ssh_landing)) == 2
    transcripts("secret", "s2", [msg("user", "a second private record in here",
                                     cwd="/secret/stuff", session="p2")])
    assert ship.run(policy_path=str(narrow), only="ssh") == 0
    assert len(_lines(ssh_landing)) == 2, "the opted-in policy kept it home"


def test_an_ssh_policy_is_opt_in_by_name(transcripts, ssh_landing, tmp_path,  # noqa: F811
                                         monkeypatch):
    monkeypatch.setenv("AGENT_HISTORY_SHIP_POLICY", str(_policy(tmp_path)))
    a = transcripts("secret", "s", [msg("user", "a record from the private project here",
                                        cwd="/secret/stuff", session="p1")])
    assert sync.sync_files([a], do_index=False)
    assert [r["cwd"] for r in _lines(ssh_landing)] == ["/secret/stuff"]
    monkeypatch.setenv("AGENT_HISTORY_SHIP_POLICY_SSH",
                       str(_policy(tmp_path, name="ssh.json")))
    b = transcripts("secret", "s2", [msg("user", "a later record from the private one",
                                         cwd="/secret/stuff", session="p2")])
    assert sync.sync_files([b], do_index=False)
    assert len(_lines(ssh_landing)) == 1
    assert ship.run() == 0 and len(_lines(ssh_landing)) == 1


def test_a_named_http_destination_takes_its_own_policy(
        transcripts, http_hub, tmp_path, monkeypatch):
    second = fakehub.FakeHub(TOKEN)
    try:
        monkeypatch.setenv("AGENT_HISTORY_HUB_URL_SECOND", second.url)
        monkeypatch.setenv("AGENT_HISTORY_HUB_TOKEN_FILE_SECOND",
                           str(_token_file(tmp_path / "second.token")))
        monkeypatch.setenv("AGENT_HISTORY_SHIP_POLICY_SECOND", str(_policy(
            tmp_path, projects=["/secret"], name="second.json")))
        _two_projects(transcripts)
        assert ship.run() == 0
        assert [r["cwd"] for r in http_hub.records()] == ["/work/app"]
        assert [r["cwd"] for r in second.records()] == ["/secret/stuff"]
    finally:
        second.close()


def test_a_broken_policy_stops_only_the_destinations_it_applies_to(
        transcripts, http_hub, ssh_landing, tmp_path, monkeypatch, capsys):  # noqa: F811
    bad = tmp_path / "bad.json"
    bad.write_text('{"agents": ["*"]}')
    monkeypatch.setenv("AGENT_HISTORY_SHIP_POLICY", str(bad))
    _two_projects(transcripts)
    assert ship.run() == 1
    assert "missing" in capsys.readouterr().err
    assert http_hub.requests == []
    assert len(_lines(ssh_landing)) == 2


# ----------------------------------------------- 2. no escaping the policy

def test_dotdot_never_escapes_a_listed_project(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", "/home/me")
    p = policy.load(_policy(tmp_path, projects=["~/repos/app", "/srv/site"]))
    for cwd in ("/home/me/repos/app/../secret", "/home/me/repos/app/..",
                "~/repos/app/../../other", "/srv/site/../etc", "C:\\srv\\site\\..\\x"):
        assert p.denies("claude-code", cwd, "") == "project", cwd
    assert p.denies("claude-code", "/home/me/repos/app/./src", "") is None
    with pytest.raises(policy.PolicyError, match=r"\.\."):
        policy.load(_policy(tmp_path, projects=["~/repos/../x"], name="dd.json"))


def test_tilde_is_only_this_accounts_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", "/home/me")
    p = policy.load(_policy(tmp_path, projects=["~/repos/app"]))
    assert p.denies("claude-code", "/home/me/repos/app/x", "") is None
    for cwd in ("/home/claude-rc/repos/app", "/mnt/c/Users/Bob/repos/app/x",
                "/Users/bob/repos/app", "C:\\Users\\bob\\repos\\app", "/root/repos/app",
                "/home/me/repos/app2", "/home/me2/repos/app"):
        assert p.denies("claude-code", cwd, "") == "project", cwd
    other = policy.load(_policy(tmp_path, projects=["/home/claude-rc/repos/app"],
                                name="o.json"))
    assert other.denies("claude-code", "/home/claude-rc/repos/app/src", "") is None
    assert other.denies("claude-code", "/home/me/repos/app", "") == "project"


def test_a_waiting_batch_is_rechecked_against_the_original_path(
        transcripts, http_hub, tmp_path, monkeypatch):
    """On the wire another user's home is ``~`` too; narrowing the policy to
    this account's ``~/repos/app`` must still drop that line."""
    monkeypatch.setenv("HOME", str(tmp_path / "me"))
    wide = _policy(tmp_path, projects=["~/repos/app", "/home/other/repos/app"],
                   name="wide.json")
    monkeypatch.setenv("AGENT_HISTORY_SHIP_POLICY", str(wide))
    transcripts("other", "s", [msg("user", "a record from another user's checkout",
                                   cwd="/home/other/repos/app", session="o1")])
    http_hub.mode = "locked"
    ship.run()
    (waiting,) = config.outbox_dir("hub").glob("*.jsonl")
    assert json.loads(waiting.read_text())["cwd"] == "~/repos/app"
    monkeypatch.setenv("AGENT_HISTORY_SHIP_POLICY",
                       str(_policy(tmp_path, projects=["~/repos/app"])))
    http_hub.mode = "ok"
    ship.run()
    assert http_hub.stored == {}


# ------------------------------------------------- 3. a widened policy re-backfills

@needs_vec
def test_a_widened_policy_backfills_rows_it_denied_before(
        transcripts, fake_embed, http_hub, tmp_path, monkeypatch):
    _two_projects(transcripts)
    index.run()
    for f in transcripts.root.rglob("*.jsonl"):
        f.unlink()
    assert ship.run(backfill=True) == 0
    assert [r["cwd"] for r in http_hub.records()] == ["/work/app"]
    monkeypatch.setenv("AGENT_HISTORY_SHIP_POLICY", str(_policy(
        tmp_path, projects=["/work", "/secret"], name="both.json")))
    assert ship.run(backfill=True) == 0
    assert sorted(r["cwd"] for r in http_hub.records()) == ["/secret/stuff", "/work/app"]
    assert ship.run(backfill=True) == 0
    assert len(http_hub.records()) == 2, "each row ships once"


# ---------------------------------------------------- 4. a 413 splits

def test_a_413_splits_the_batch_until_it_fits(transcripts, http_hub, monkeypatch):
    _three(transcripts)
    http_hub.mode = "locked"
    ship.run()
    (waiting,) = config.outbox_dir("hub").glob("*.jsonl")
    longest = max(len(line) + 1 for line in waiting.read_bytes().splitlines())
    monkeypatch.setattr(fakehub, "MAX", longest + 5)   # one line fits, two do not
    http_hub.mode = "ok"
    assert ship.run() == 0
    assert len(http_hub.records()) == 3
    db = _db()
    assert db.execute("SELECT count(*) FROM shipped").fetchone()[0] == 3
    assert db.execute("SELECT count(*) FROM queued").fetchone()[0] == 0
    assert not list(config.outbox_dir("hub").iterdir())
    n = len(http_hub.requests)
    assert ship.run() == 0 and len(http_hub.requests) == n


def test_a_single_line_over_the_hubs_limit_is_dropped_with_a_reason(
        transcripts, http_hub, monkeypatch, capsys):
    monkeypatch.setattr(fakehub, "MAX", 50)
    _three(transcripts)
    assert ship.run() == 1
    db = _db()
    assert db.execute("SELECT reason, count(*) FROM dropped GROUP BY reason"
                      ).fetchall() == [("too_big", 3)]
    assert db.execute("SELECT count(*) FROM queued").fetchone()[0] == 0
    n = len(http_hub.requests)
    assert ship.run() == 0 and len(http_hub.requests) == n, "never collected again"
    ship.run(status=True)
    assert "3 record(s) refused by the hub as too big" in capsys.readouterr().out


# --------------------------------------------- 5. a machine mismatch is named

def test_a_machine_mismatch_is_named_in_status_and_doctor(
        transcripts, http_hub, capsys):
    http_hub.machine = "someotherbox"
    _three(transcripts)
    assert ship.run() == 1
    assert "machine mismatch?" in capsys.readouterr().err
    ship.run(status=True)
    out = capsys.readouterr().out
    assert "machine mismatch?" in out and config.machine_id() in out
    cli.main(["doctor"])
    assert "machine mismatch?" in capsys.readouterr().out


# ---------------------------------- 6. http settles only on a receipt

def test_an_http_batch_gone_without_a_receipt_is_collected_again(
        transcripts, http_hub):
    _three(transcripts)
    http_hub.mode = "locked"
    ship.run()
    (waiting,) = config.outbox_dir("hub").glob("*.jsonl")
    waiting.unlink()
    http_hub.mode = "ok"
    assert ship.run() == 0
    assert len(http_hub.records()) == 3
    assert _db().execute("SELECT count(*) FROM receipts").fetchone()[0] == 1
