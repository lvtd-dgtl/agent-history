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
from conftest import msg, set_own_home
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
    set_own_home(monkeypatch, "/home/me")
    p = policy.load(_policy(tmp_path, projects=["~/repos/app", "/srv/site"]))
    for cwd in ("/home/me/repos/app/../secret", "/home/me/repos/app/..",
                "~/repos/app/../../other", "/srv/site/../etc", "C:\\srv\\site\\..\\x"):
        assert p.denies("claude-code", cwd, "") == "project", cwd
    assert p.denies("claude-code", "/home/me/repos/app/./src", "") is None
    with pytest.raises(policy.PolicyError, match=r"\.\."):
        policy.load(_policy(tmp_path, projects=["~/repos/../x"], name="dd.json"))


def test_tilde_is_only_this_accounts_home(tmp_path, monkeypatch):
    set_own_home(monkeypatch, "/home/me")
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


# ----------------------- 7. an http batch holds only lines the hub accepts

_hub_accepts = fakehub.accepts


_MIX = [
    dict(agent="fact", origin="", session_id="fact:1", cwd="", role="user",
         text="a fact that must never reach an http hub"),
    dict(agent="note", origin="", session_id="note:1", cwd="", role="user",
         text="a note that must never reach an http hub"),
    dict(agent="job", origin="/jobs/j1", session_id="j1", cwd="/work", role="user",
         text="a job record that must never reach an http hub"),
    dict(agent="jobs", origin="/jobs/j2", session_id="j2", cwd="/work", role="user",
         text="another job record"),
    dict(agent="docs", origin="/work/RUNBOOK.md", session_id="doc:RUNBOOK.md",
         cwd=None, role="user", text="a doc record with no cwd at all"),
    dict(agent="claude-code", origin=None, session_id="memory:x", cwd=None,
         role="user", text="a memory record with no cwd or origin"),
    dict(agent="claude-code", origin="/work/s.jsonl", session_id="s1", cwd="/work",
         role="assistant", text="an ordinary transcript line"),
    dict(agent="claude-code", origin="/work/s.jsonl", session_id="s1", cwd="/work",
         role="narrator", text="a role the hub does not know"),
    dict(agent="claude-code", origin="/work/s.jsonl", session_id="s\x1f1",
         cwd="/work", role="user", text="a unit separator in the session id"),
    dict(agent="claude-code", origin="/work/s.jsonl", session_id="s1", cwd="/work",
         role="user", text="   "),
    dict(agent="claude-code", origin="/work/s.jsonl", session_id="s1", cwd="/work",
         role="user", text="a claimed uid that is not canonical",
         session_uid="NOT-A-UUID"),
    dict(agent="claude-code", origin="/work/s.jsonl", session_id="s1", cwd="/work",
         role="user", text="a lone surrogate \ud800 in the text"),
]


def test_an_http_batch_holds_only_lines_the_hub_accepts(tmp_path):
    star = policy.load(_policy(tmp_path, agents=["*"], projects=["*"]))
    state = ship.State.open(writable=True, dest="hub")
    outbox = tmp_path / "outbox"
    outbox.mkdir()
    batches = ship.Batches(state, outbox, False, policy=star, rewrite_home=True,
                           refuse_oversize=True, contract=True)
    for i, rec in enumerate(_MIX):
        batches.add(timestamp=f"2026-01-01T00:00:{i:02d}Z", **rec)
    batches.flush()
    lines = [line for f in outbox.glob("*.jsonl") for line in f.read_text().splitlines()]
    assert lines and all(_hub_accepts(line, config.machine_id()) for line in lines)
    sent = [json.loads(line) for line in lines]
    assert sorted(r["text"] for r in sent) == sorted([
        "a doc record with no cwd at all", "a memory record with no cwd or origin",
        "an ordinary transcript line"])
    assert {r["agent"] for r in sent} <= {"docs", "claude-code"}
    reasons = dict(state.db.execute(
        "SELECT reason, count(*) FROM dropped GROUP BY reason").fetchall())
    assert reasons == {"invalid:not_transcript": 4, "invalid:role": 1,
                       "invalid:separator": 1, "invalid:text": 1,
                       "invalid:session_uid": 1, "invalid:encoding": 1}


def test_the_ssh_batch_is_unchanged_by_the_http_rules(tmp_path):
    state = ship.State.open(writable=True)
    outbox = tmp_path / "outbox"
    outbox.mkdir()
    batches = ship.Batches(state, outbox, False)
    for i, rec in enumerate(_MIX[:6]):
        batches.add(timestamp=f"2026-01-01T00:00:{i:02d}Z", **rec)
    batches.flush()
    sent = [json.loads(line) for f in outbox.glob("*.jsonl")
            for line in f.read_text().splitlines()]
    assert [r["agent"] for r in sent] == ["fact", "note", "job", "jobs", "docs",
                                          "claude-code"]
    assert sent[4]["cwd"] is None and sent[5]["origin"] is None


def test_a_waiting_http_batch_loses_lines_the_hub_would_refuse(
        transcripts, http_hub, tmp_path, monkeypatch):
    """A batch queued before these checks (here: edited by hand) is cleaned
    before it is sent, so one bad line never refuses the rest, even when the
    policy allows every agent."""
    monkeypatch.setenv("AGENT_HISTORY_SHIP_POLICY", str(_policy(
        tmp_path, agents=["*"], projects=["*"], name="star.json")))
    _three(transcripts)
    http_hub.mode = "locked"
    ship.run()
    (waiting,) = config.outbox_dir("hub").glob("*.jsonl")
    rows = [json.loads(line) for line in waiting.read_text().splitlines()]
    rows[1]["agent"] = "fact"
    waiting.write_text("".join(json.dumps(r) + "\n" for r in rows))
    http_hub.mode = "ok"
    assert ship.run() == 0
    assert len(http_hub.records()) == 2
    assert all(r["agent"] != "fact" for r in http_hub.records())
    assert _db().execute("SELECT reason FROM dropped").fetchall() == [
        ("invalid:not_transcript",)]


# ------------------------------------- second review: line separators in text

SEPARATORS = ("\u2028", "\u2029", "\u0085")


def _separated(transcripts):
    transcripts("proj", "s", [
        msg("user", f"line one{sep}line two, still one record worth shipping",
            timestamp=f"2026-01-01T00:00:0{i}Z")
        for i, sep in enumerate(SEPARATORS)])


def _texts(hub):
    return " ".join(r["text"] for r in hub.records())


def test_batch_lines_split_like_the_hub():
    assert ship.batch_lines("") == []
    assert ship.batch_lines('{"a":1}\n') == ['{"a":1}']
    assert ship.batch_lines('{"a":"x\u2028y"}\n{"b":2}') == ['{"a":"x\u2028y"}', '{"b":2}']


def test_a_record_with_a_line_separator_survives_the_policy_recheck(
        transcripts, http_hub):
    _separated(transcripts)
    http_hub.mode = "locked"
    ship.run()
    (queued,) = config.outbox_dir("hub").glob("*.jsonl")
    raw = queued.read_text(encoding="utf-8")
    assert all(sep in raw for sep in SEPARATORS), "written raw, not escaped"
    http_hub.mode = "ok"
    assert ship.run() == 0
    assert all(sep in _texts(http_hub) for sep in SEPARATORS)
    db = _db()
    assert db.execute("SELECT count(*) FROM shipped").fetchone()[0] == 3
    assert db.execute("SELECT count(*) FROM queued").fetchone()[0] == 0
    assert db.execute("SELECT count(*) FROM dropped").fetchone()[0] == 0
    n = len(http_hub.requests)
    assert ship.run() == 0 and len(http_hub.requests) == n, "nothing collected again"


def test_a_413_split_never_cuts_a_record_at_a_line_separator(
        transcripts, http_hub, monkeypatch):
    _separated(transcripts)
    http_hub.mode = "locked"
    ship.run()
    (queued,) = config.outbox_dir("hub").glob("*.jsonl")
    longest = max(len(line.encode()) for line in ship.batch_lines(
        queued.read_text(encoding="utf-8")))
    monkeypatch.setattr(fakehub, "MAX", longest + 2)   # one line fits, two do not
    http_hub.mode = "ok"
    for _ in range(4):
        ship.run()
    assert all(sep in _texts(http_hub) for sep in SEPARATORS)
    db = _db()
    assert db.execute("SELECT count(*) FROM shipped").fetchone()[0] == 3
    assert db.execute("SELECT count(*) FROM dropped").fetchone()[0] == 0
    assert db.execute("SELECT count(*) FROM held").fetchone()[0] == 0


def test_a_record_refused_as_invalid_is_not_judged_again(tmp_path):
    state = ship.State.open(writable=True, dest="hub")
    state.drop("h-invalid", "invalid:agent")
    state.drop("h-policy", "policy:project")
    assert state.known("h-invalid")
    assert not state.known("h-policy"), "a policy drop is collected again later"


def test_paths_compare_in_nfc_and_keep_network_shares_apart(tmp_path, monkeypatch):
    set_own_home(monkeypatch, "/home/bob")
    p = policy.load(_policy(tmp_path, projects=["~/Caf\u00e9", "\\\\server\\share"]))
    assert p.denies("claude-code", "/home/bob/Cafe\u0301/x", "") is None   # NFD on disk
    assert p.denies("claude-code", "\\\\server\\share\\proj", "") is None
    assert p.denies("claude-code", "/server/share/proj", "") == "project"
    posix = policy.load(_policy(tmp_path, projects=["/server/share"], name="p.json"))
    assert posix.denies("claude-code", "\\\\server\\share\\proj", "") == "project"


def test_a_tilde_entry_matches_a_windows_home_in_any_case():
    homes = (policy._clean("C:\\Users\\Bob"),)
    entry = policy.normalise("~/Repos/App", homes)
    assert policy.normalise("C:\\Users\\Bob\\Repos\\App\\src", homes).startswith(entry)
    assert entry == "~/repos/app"


def test_a_windows_home_policy_matches_in_any_case(tmp_path, monkeypatch):
    """The rule as it runs on Windows, checked on every OS: home
    C:\\Users\\Bob, entry ~/Repos/App, a cwd in other letter case."""
    set_own_home(monkeypatch, "C:\\Users\\Bob")
    p = policy.load(_policy(tmp_path, projects=["~/Repos/App", "\\\\server\\share"]))
    assert p.denies("claude-code", "C:\\Users\\bob\\repos\\app\\src", "") is None
    assert p.denies("claude-code", "c:/USERS/BOB/Repos/App", "") is None
    assert p.denies("claude-code", "C:\\Users\\bob\\repos\\app2", "") == "project"
    assert p.denies("claude-code", "C:\\Users\\alice\\repos\\app", "") == "project"
    assert p.denies("claude-code", "\\\\server\\share\\proj", "") is None
    assert p.denies("claude-code", "/server/share/proj", "") == "project"


def test_userprofile_is_not_a_home_off_windows(tmp_path, monkeypatch):
    """A stray USERPROFILE on Linux or macOS (WSL interop, a copied
    environment) is not this account's home, and must not make ``~``
    entries compare case-blind."""
    monkeypatch.setattr(config, "WINDOWS", False)
    monkeypatch.setattr(policy.os.path, "expanduser",
                        lambda p: "/home/bob" + p[1:] if p.startswith("~") else p)
    monkeypatch.setenv("USERPROFILE", "C:\\Users\\Bob")
    assert policy.own_homes() == ("/home/bob",)
    p = policy.load(_policy(tmp_path, projects=["~/Repos/App"]))
    assert p.denies("claude-code", "/home/bob/Repos/App/src", "") is None
    assert p.denies("claude-code", "/home/bob/repos/app/src", "") == "project"
    assert p.denies("claude-code", "C:\\Users\\Bob\\Repos\\App", "") == "project"


def test_userprofile_is_a_home_on_windows(monkeypatch):
    monkeypatch.setattr(config, "WINDOWS", True)
    monkeypatch.setattr(policy.os.path, "expanduser", lambda p: p)
    monkeypatch.setenv("USERPROFILE", "C:\\Users\\Bob")
    assert policy.own_homes() == ("c:/users/bob",)
