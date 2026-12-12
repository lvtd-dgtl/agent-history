"""What leaves the machine besides the text: cwd, origin, aliases and extra
metadata are redacted, and the home directory is written as ``~`` (always
for http destinations, opt-in for ssh). Checked on the exact wire bytes."""
from __future__ import annotations

import json

import pytest

from agent_history import config, redact, sessions, ship, store
from conftest import msg
from test_ship_http import ssh_landing  # noqa: F401  (fixture)
from test_ship_http import http_hub, policy_file  # noqa: F401  (fixtures)

GH = "".join(["gh", "p_", "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"])
AGE = "AGE-SECRET-KEY-1" + "QPZRY9X8GF2TVDW0S3JN54KHCE6MUA7L" * 2 + "QPZRY9"  # synthetic
BOAT = "boat_" + "q7Lm2Xv9" * 8                                             # synthetic
AGE_PLUGIN = "AGE-PLUGIN-YUBIKEY-1" + "QPZRY9X8GF2TVDW0S3JN54"                 # synthetic


def test_age_and_boat_patterns():
    for secret, cls in ((AGE, "age_secret_key"), (AGE_PLUGIN, "age_secret_key"),
                        (BOAT, "boat_key")):
        out, found = redact.redact(f"before {secret} after")
        assert out == f"before [REDACTED:{cls}] after" and found == {cls: 1}
    # identifiers that only look alike are kept
    for keep in ("boat_api_url", "boat_" + "a" * 20, "set BOAT_API_URL=x",
                 "AGE-SECRET-KEY-1 is the prefix", "ascii_sandbox_ed25519"):
        assert redact.redact(keep)[0] == keep


@pytest.mark.parametrize("path, want", [
    ("/home/alice/repos/app", "~/repos/app"),
    ("/home/alice", "~"),
    ("/Users/alice/Code/app", "~/Code/app"),
    ("/root/work", "~/work"),
    ("C:\\Users\\alice\\repos\\app", "~\\repos\\app"),
    ("c:/users/alice/repos", "~/repos"),
    ("/mnt/c/Users/alice/repos/app", "~/repos/app"),
    ("db:/home/alice/.local/share/opencode/opencode.db#part",
     "db:~/.local/share/opencode/opencode.db#part"),
    ("/homework/alice", "/homework/alice"),
    ("/srv/app", "/srv/app"),
    ("", ""),
])
def test_home_tilde(path, want):
    assert redact.home_tilde(path) == want


def test_home_tilde_also_knows_this_accounts_own_home():
    assert redact.home_tilde("/var/lib/svc/x", "/var/lib/svc") == "~/x"
    assert redact.home_tilde("/var/lib/svcx", "/var/lib/svc") == "/var/lib/svcx"
    assert redact.home_tilde("/x", "/") == "/x"


def _line(tmp_path, dest="hub", rewrite=True, **fields):
    state = ship.State.open(writable=True, dest=dest)
    outbox = tmp_path / f"box-{dest}"
    outbox.mkdir()
    b = ship.Batches(state, outbox, False, rewrite_home=rewrite)
    record = dict(agent="claude-code", origin="/o/s.jsonl", session_id="s1",
                  cwd="/work", timestamp="2026-01-01T00:00:00Z", role="user",
                  text="an ordinary message")
    record.update(fields)
    b.add(**record)
    b.flush()
    state.close()
    (f,) = outbox.glob("*.jsonl")
    raw = f.read_bytes()
    return raw, json.loads(raw)


def test_cwd_alone_is_redacted_and_rewritten_on_the_wire(tmp_path):
    raw, line = _line(tmp_path, cwd=f"/home/alice/repos/leak-{GH}")
    assert line["cwd"] == "~/repos/leak-[REDACTED:github_token]"
    assert GH.encode() not in raw and b"alice" not in raw


def test_origin_alone_is_redacted_and_rewritten_on_the_wire(tmp_path):
    raw, line = _line(tmp_path, origin=f"C:\\Users\\alice\\.claude\\projects\\{AGE}\\s.jsonl")
    assert line["origin"] == "~\\.claude\\projects\\[REDACTED:age_secret_key]\\s.jsonl"
    assert AGE.encode() not in raw and b"alice" not in raw
    # the uid is the one a hub derives from the origin it receives
    assert line["session_uid"] == sessions.derive_uid(
        "claude-code", "testbox", "s1", line["origin"])


def test_aliases_alone_are_redacted_on_the_wire(tmp_path):
    raw, line = _line(tmp_path, aliases=[("t3_thread", f"thr-{BOAT}")])
    assert line["aliases"] == [["t3_thread", "thr-[REDACTED:boat_key]"]]
    assert BOAT.encode() not in raw


def test_nested_metadata_alone_is_redacted_on_the_wire(tmp_path):
    raw, line = _line(tmp_path, extra={"job": {"env": [f"KEY={BOAT}", {"k": AGE}],
                                               "n": 3}})
    assert line["job"] == {"env": ["KEY=[REDACTED:boat_key]",
                                   {"k": "[REDACTED:age_secret_key]"}], "n": 3}
    assert BOAT.encode() not in raw and AGE.encode() not in raw


def test_exact_wire_bytes_for_a_windows_record(tmp_path):
    raw, _ = _line(tmp_path, origin="/mnt/c/Users/alice/.codex/sessions/r.jsonl",
                   cwd="C:\\Users\\alice\\repos\\app", agent="codex")
    expected = {
        "v": 1, "machine": "testbox", "agent": "codex",
        "origin": "~/.codex/sessions/r.jsonl", "session_id": "s1",
        "cwd": "~\\repos\\app", "timestamp": "2026-01-01T00:00:00Z", "role": "user",
        "text": "an ordinary message",
        "session_uid": sessions.derive_uid("codex", "testbox", "s1",
                                           "~/.codex/sessions/r.jsonl")}
    assert raw == (json.dumps(expected, ensure_ascii=False) + "\n").encode()


def test_the_hash_is_unchanged_by_the_wire_rewrite(tmp_path):
    """Upgrading must not re-send: the identity is the record as it is here."""
    state = ship.State.open(writable=True, dest="hub")
    b = ship.Batches(state, tmp_path, True, rewrite_home=True)
    got = b.add(agent="claude-code", origin="/home/alice/p/s.jsonl", session_id="s1",
                cwd="/home/alice/p", timestamp="t", role="user", text="hello there")
    state.close()
    assert got == ship.portable_hash("claude-code", "/home/alice/p/s.jsonl", "s1",
                                     "t", "user", "hello there")


def test_ssh_keeps_home_paths_unless_asked_but_still_redacts(tmp_path, monkeypatch):
    _, line = _line(tmp_path, dest="ssh", rewrite=ship.rewrite_home(
        config.Destination("ssh", "ssh", "x")), cwd=f"/home/alice/{GH}")
    assert line["cwd"] == "/home/alice/[REDACTED:github_token]"
    monkeypatch.setenv("AGENT_HISTORY_SHIP_TILDE_HOME", "1")
    assert ship.rewrite_home(config.Destination("ssh", "ssh", "x")) is True
    assert ship.rewrite_home(config.Destination("hub", "http", "x")) is True


def test_sent_body_carries_no_secret_or_user_name(transcripts, http_hub, tmp_path,  # noqa: F811
                                                  monkeypatch, policy_file):  # noqa: F811
    policy_file.write_text(json.dumps({"agents": ["*"], "projects": ["*"]}))
    transcripts(f"proj-{BOAT}", "s", [msg(
        "user", f"use {AGE} for the vault", cwd=f"/home/alice/repos/x-{GH}")])
    assert ship.run() == 0
    (body,) = http_hub.stored.values()
    for secret in (BOAT, AGE, GH):
        assert secret.encode() not in body
    (line,) = [json.loads(x) for x in body.decode().splitlines()]
    assert line["cwd"] == "~/repos/x-[REDACTED:github_token]"
    assert "[REDACTED:boat_key]" in line["origin"]
    assert b"alice" not in body


def test_ssh_wire_is_unchanged_for_ordinary_records(transcripts, ssh_landing):  # noqa: F811
    transcripts("proj", "s", [msg("user", "a message worth shipping to the hub",
                                  cwd="/home/alice/repos/x")])
    assert ship.run() == 0
    (f,) = ssh_landing.glob("*.jsonl")
    line = json.loads(f.read_text())
    assert line["cwd"] == "/home/alice/repos/x"
    assert line["session_uid"] == sessions.derive_uid("claude-code", "testbox", "sess-1")


# ----------------------------------------------- project filters still work

def _row(cwd):
    # (agent, origin, session_id, cwd, timestamp, role, text, machine)
    return ("claude-code", "o", "s", cwd, "2026-01-01T00:00:00Z", "user", "t", None)


def test_a_cwd_filter_with_a_full_home_path_matches_the_tilde_form():
    rows = [_row("~/repos/app/src"), _row("~/repos/other"), _row("/home/alice/repos/app")]
    got = store._filter(rows, cwd="/home/alice/repos/app", agent=None)
    assert [r[3] for r in got] == ["~/repos/app/src", "/home/alice/repos/app"]
    assert [r[3] for r in store._filter(rows, cwd="repos/app", agent=None)] == [
        "~/repos/app/src", "/home/alice/repos/app"]


@pytest.mark.skipif(not store.extensions_supported(), reason="needs sqlite-vec")
def test_session_listing_by_project_matches_the_tilde_form(fake_embed):
    db, _ = store.open_for_write()
    for i, cwd in enumerate(("~/repos/app", "~/repos/other")):
        store.insert_chunk(db, agent="claude-code", origin=f"/o{i}", session_id=f"s{i}",
                           cwd=cwd, timestamp="2026-01-01T00:00:00Z", role="user",
                           text=f"text {i}", content_hash=f"h{i}", vector=[0.0] * 8,
                           machine="laptop")
    db.commit()
    got = store.session_summaries(db, cwd="/home/alice/repos/app")
    assert [r[2] for r in got] == ["~/repos/app"]
