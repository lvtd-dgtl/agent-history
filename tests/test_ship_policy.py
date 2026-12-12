"""`ship --policy`: an explicit allow-list of agents and projects, applied
before preview, backfill, queue and retry; default deny for http."""
from __future__ import annotations

import json
import shutil
import sqlite3

import pytest

from agent_history import cli, config, index, policy, ship, store, sync
from conftest import msg, set_own_home
from test_ship_http import TOKEN, _db, _lines, _token_file, ssh_landing  # noqa: F401
import fakehub

needs_vec = pytest.mark.skipif(
    not store.extensions_supported(), reason="this Python cannot load sqlite-vec")


def _policy(tmp_path, agents=("claude-code",), projects=("/work",), name="policy.json"):
    path = tmp_path / name
    path.write_text(json.dumps({"agents": list(agents), "projects": list(projects)}))
    return path


@pytest.fixture
def hub_no_policy(tmp_path, monkeypatch):
    hub = fakehub.FakeHub(TOKEN)
    monkeypatch.setenv("AGENT_HISTORY_HUB_URL", hub.url)
    monkeypatch.setenv("AGENT_HISTORY_HUB_TOKEN_FILE",
                       str(_token_file(tmp_path / "hub.token")))
    yield hub
    hub.close()


# Marks the denied project's record. Not a word that can turn up in a path:
# macOS keeps temp dirs under /private/var, which the allowed record's origin
# carries, so a marker like "private" would match an allowed record.
DENIED = "zq7-denied-record-marker"


def _two_projects(transcripts):
    transcripts("work", "s", [msg("user", "a record from the allowed project here",
                                  cwd="/work/app", session="w1")])
    transcripts("secret", "s", [msg("user", f"a record from the denied project {DENIED}",
                                    cwd="/secret/stuff", session="p1",
                                    timestamp="2026-01-01T00:00:05Z")])


# ------------------------------------------------------------- the file

@pytest.mark.parametrize("body, needle", [
    ("[]", "JSON object"),
    ("{", "not valid JSON"),
    ('{"agents": ["codex"]}', "missing"),
    ('{"agents": [], "projects": [], "allow_all": true}', "unknown key"),
    ('{"agents": ["codex"], "projects": ["repos/app"]}', "absolute"),
    ('{"agents": "codex", "projects": []}', "list"),
    ('{"agents": [""], "projects": []}', "list"),
    ('{"version": 2, "agents": [], "projects": []}', "version"),
])
def test_a_malformed_policy_is_refused(tmp_path, body, needle):
    path = tmp_path / "p.json"
    path.write_text(body)
    with pytest.raises(policy.PolicyError, match=needle):
        policy.load(path)


def test_project_matching_is_by_directory_with_home_normalised(tmp_path, monkeypatch):
    # ~ is this account's own home only; other homes stay distinct.
    set_own_home(monkeypatch, "/home/bob")
    p = policy.load(_policy(tmp_path, agents=["claude-code", "codex"],
                            projects=["~/repos/app", "/srv/site/", "C:\\Work\\Proj"]))
    ok = [("/home/bob/repos/app", ""), ("/home/bob/repos/app/src", ""),
          ("/home/bob//repos/app/", ""), ("/srv/site", ""),
          ("/srv//site/a/", ""), ("c:\\work\\proj\\sub", ""),
          ("", "/home/bob/repos/app/notes.md")]   # no cwd: judged by origin
    for cwd, origin in ok:
        assert p.denies("codex", cwd, origin) is None, (cwd, origin)
    no = [("/home/bob/repos/app2", ""), ("/home/bob/repos", ""), ("/srv/sites", ""),
          ("/srv", ""), ("", ""), ("/tmp/home/bob/repos/app", ""),
          ("/Users/bob/repos/app", ""), ("C:\\Users\\bob\\repos\\app\\x", ""),
          ("/mnt/c/Users/bob/repos/app", ""), ("/home/alice/repos/app", "")]
    for cwd, origin in no:
        assert p.denies("codex", cwd, origin) == "project", (cwd, origin)
    assert p.denies("gemini-cli", "/srv/site", "") == "agent"
    star = policy.load(_policy(tmp_path, agents=["*"], projects=["*"], name="s.json"))
    assert star.denies("anything", "", "") is None


# ---------------------------------------------------- default deny for http

def test_http_without_a_policy_ships_nothing(transcripts, hub_no_policy, capsys):
    _two_projects(transcripts)
    assert ship.run() == 1
    assert "ships nothing without one" in capsys.readouterr().err
    assert hub_no_policy.requests == []
    assert not config.outbox_dir("hub").exists()


def test_http_batches_queued_under_a_policy_stay_put_when_it_is_removed(
        transcripts, hub_no_policy, tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_HISTORY_SHIP_POLICY", str(_policy(tmp_path)))
    hub_no_policy.mode = "locked"
    _two_projects(transcripts)
    ship.run()
    assert list(config.outbox_dir("hub").glob("*.jsonl"))
    hub_no_policy.mode = "ok"
    monkeypatch.delenv("AGENT_HISTORY_SHIP_POLICY")
    assert ship.run() == 1
    assert len(hub_no_policy.requests) == 1   # only the locked attempt
    assert ship.deliver_to(ship.State.open(True, "hub"), config.outbox_dir("hub"),
                           config.destinations()[0], None)[0] is False


def test_ssh_without_a_policy_is_unchanged(transcripts, ssh_landing):  # noqa: F811
    _two_projects(transcripts)
    assert ship.run() == 0
    assert sorted(r["cwd"] for r in _lines(ssh_landing)) == ["/secret/stuff", "/work/app"]


# ---------------------------------------------------------- preview, queue

def test_preview_and_queue_apply_the_policy(transcripts, hub_no_policy, tmp_path, capsys):
    _two_projects(transcripts)
    path = _policy(tmp_path)
    assert ship.run(dry_run=True, policy_path=str(path)) == 0
    out = capsys.readouterr().out
    assert "ship[hub]: 1 new record(s) would ship" in out
    assert "not allowed by the ship policy: 1 (1 by project)" in out
    assert hub_no_policy.requests == [] and not config.outbox_dir("hub").exists()

    assert cli.main(["ship", "--policy", str(path)]) == 0
    assert [r["cwd"] for r in hub_no_policy.records()] == ["/work/app"]
    sent = json.dumps(hub_no_policy.records())
    assert DENIED not in sent and "/secret" not in sent and '"p1"' not in sent


def test_a_project_revoked_between_queue_and_retry_sends_zero_records(
        transcripts, hub_no_policy, tmp_path, monkeypatch, capsys):
    both = _policy(tmp_path, projects=["/work", "/secret"], name="both.json")
    monkeypatch.setenv("AGENT_HISTORY_SHIP_POLICY", str(both))
    transcripts("secret", "s", [msg("user", f"private record number {i} in here",
                                    cwd="/secret/stuff", session="p1",
                                    timestamp=f"2026-01-01T00:00:0{i}Z")
                                for i in range(3)])
    hub_no_policy.mode = "locked"
    ship.run()
    assert _db().execute("SELECT count(*) FROM queued").fetchone()[0] == 3

    monkeypatch.setenv("AGENT_HISTORY_SHIP_POLICY", str(_policy(tmp_path)))
    hub_no_policy.mode = "ok"
    assert ship.run() == 0
    assert "dropped from waiting batches by the ship policy: 3" in capsys.readouterr().out
    assert len(hub_no_policy.requests) == 1, "only the locked attempt; nothing since"
    assert hub_no_policy.stored == {}
    db = _db()
    assert db.execute("SELECT count(*) FROM queued").fetchone()[0] == 0
    assert db.execute("SELECT count(*) FROM shipped").fetchone()[0] == 0
    assert db.execute("SELECT count(DISTINCT reason) || reason FROM dropped"
                      ).fetchone()[0] == "1policy:project"
    assert not list(config.outbox_dir("hub").glob("*.jsonl"))
    ship.run(status=True)
    assert "3 record(s) dropped" in capsys.readouterr().out

    # Allowed again later: collected again, and sent.
    monkeypatch.setenv("AGENT_HISTORY_SHIP_POLICY", str(both))
    assert ship.run() == 0
    assert len(hub_no_policy.records()) == 3


def test_a_mixed_batch_loses_only_the_revoked_lines(transcripts, hub_no_policy,
                                                   tmp_path, monkeypatch):
    both = _policy(tmp_path, projects=["/work", "/secret"], name="both.json")
    monkeypatch.setenv("AGENT_HISTORY_SHIP_POLICY", str(both))
    _two_projects(transcripts)
    hub_no_policy.mode = "locked"
    ship.run()
    (old,) = config.outbox_dir("hub").glob("*.jsonl")
    old_lines = old.read_text().splitlines()
    monkeypatch.setenv("AGENT_HISTORY_SHIP_POLICY", str(_policy(tmp_path)))
    hub_no_policy.mode = "ok"
    assert ship.run() == 0
    (body,) = hub_no_policy.stored.values()
    sent = body.decode().splitlines()
    assert sent == [line for line in old_lines if "/work/app" in line], \
        "the allowed line goes byte for byte"
    db = _db()
    assert db.execute("SELECT count(*) FROM shipped").fetchone()[0] == 1
    assert db.execute("SELECT reason FROM dropped").fetchall() == [("policy:project",)]
    assert ship.run() == 0 and len(hub_no_policy.requests) == 2


def test_ssh_retry_rechecks_the_policy_too(transcripts, ssh_landing, tmp_path,  # noqa: F811
                                         monkeypatch):
    both = _policy(tmp_path, projects=["/work", "/secret"], name="both.json")
    _two_projects(transcripts)
    monkeypatch.setattr(ship, "upload", lambda files, dest, key: False)
    # --policy reaches the ssh destination only when it is named.
    ship.run(policy_path=str(both), only="ssh")

    def upload(files, dest, key):
        for f in files:
            shutil.copy(f, ssh_landing / f.name)
            f.unlink()
        return True

    monkeypatch.setattr(ship, "upload", upload)
    assert ship.run(policy_path=str(_policy(tmp_path)), only="ssh") == 0
    assert [r["cwd"] for r in _lines(ssh_landing)] == ["/work/app"]


def test_sync_applies_the_ssh_policy_and_a_broken_one_ships_nothing(
        transcripts, ssh_landing, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("AGENT_HISTORY_SHIP_POLICY_SSH", str(_policy(tmp_path)))
    a = transcripts("work", "s", [msg("user", "a record from the allowed project here",
                                      cwd="/work/app", session="w1")])
    b = transcripts("secret", "s", [msg("user", "a record from the private project here",
                                        cwd="/secret/stuff", session="p1")])
    assert sync.sync_files([a, b], do_index=False)
    assert [r["cwd"] for r in _lines(ssh_landing)] == ["/work/app"]
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    monkeypatch.setenv("AGENT_HISTORY_SHIP_POLICY_SSH", str(bad))
    c = transcripts("work", "s2", [msg("user", "another record from the allowed one",
                                       cwd="/work/app", session="w2")])
    assert sync.sync_files([c], do_index=False) is False
    assert len(_lines(ssh_landing)) == 1


def test_a_broken_policy_named_for_ssh_stops_it(transcripts, ssh_landing,  # noqa: F811
                                               tmp_path, monkeypatch, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text('{"agents": ["*"]}')
    _two_projects(transcripts)
    assert ship.run(policy_path=str(bad), only="ssh") == 1
    assert "missing" in capsys.readouterr().err
    assert _lines(ssh_landing) == []


# ---------------------------------------------------------------- backfill

def _view(records):
    return sorted((r["session_id"], r["timestamp"], r["role"], r["text"], r["cwd"])
                  for r in records)


@needs_vec
def test_an_allowed_projects_live_and_backfill_records_agree(
        transcripts, fake_embed, tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_HISTORY_SHIP_POLICY", str(_policy(tmp_path)))
    _two_projects(transcripts)
    index.run()

    live = fakehub.FakeHub(TOKEN)
    try:
        monkeypatch.setenv("AGENT_HISTORY_HUB_URL", live.url)
        monkeypatch.setenv("AGENT_HISTORY_HUB_TOKEN_FILE",
                           str(_token_file(tmp_path / "t1")))
        assert ship.run() == 0
        live_view = _view(live.records())
    finally:
        live.close()

    # The transcripts are gone; a fresh destination gets them from the index.
    for f in transcripts.root.rglob("*.jsonl"):
        f.unlink()
    back = fakehub.FakeHub(TOKEN)
    try:
        monkeypatch.delenv("AGENT_HISTORY_HUB_URL")
        monkeypatch.setenv("AGENT_HISTORY_HUB_URL_BACK", back.url)
        monkeypatch.setenv("AGENT_HISTORY_HUB_TOKEN_FILE_BACK",
                           str(_token_file(tmp_path / "t2")))
        assert ship.run(dry_run=True, backfill=True) == 0
        assert ship.run(backfill=True) == 0
        back_view = _view(back.records())
    finally:
        back.close()
    assert live_view == back_view
    assert [v[4] for v in live_view] == ["/work/app"]
