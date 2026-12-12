"""The shared upload validator (wire) and the inbox reader's two modes.

Upload mode must accept and refuse exactly what SessionHull's gateway
validator does (gateway/records.py at 111b055), so the gateway can import
ours. The cases below are SessionHull's own (tests/test_m1_astra.py) plus
edge cases, and they also run through SessionHull's validator: a pinned copy
vendored in tests/data (checked by SHA-256), compared with the sessionhull
repo itself when that is on this machine.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from agent_history import wire
from agent_history.adapters import inbox as inbox_mod
from agent_history.adapters.inbox import LEGACY, UPLOAD, InboxAdapter
from test_history_record_notes import legacy_line

SESSIONHULL = Path.home() / "repos" / "sessionhull"
SESSIONHULL_REF = "111b055"
MACHINE = "Test.PC_1"
UID = "0f8b6c1e-3a52-4c55-9d4e-0d3e8f6a7b21"


def line(**changes):
    """SessionHull's test line, byte for byte."""
    row = dict(v=1, machine=MACHINE, agent="codex", session_id="test", role="user",
               text="example message", timestamp="2026-01-01T00:00:00Z",
               origin="~/work/file", cwd="~/work/project")
    row.update(changes)
    for key in [k for k, v in row.items() if v is DROP]:
        del row[key]
    return (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


DROP = object()

# Batches (bytes) the upload rules refuse. SessionHull's list first.
REFUSED = {
    "empty": b"",
    "array": line() + b"[]",
    "truncated": line() + b"{",
    "null": line() + b"null",
    "bare v": line() + b'{"v":1}',
    "blank line": line() + line() + b"\n",
    "summary role": line() + line(role="summary"),
    "fact agent": line() + line(agent="fact"),
    "other machine (case)": line() + line(machine="test.pc_1"),
    "traversal machine": line() + line(machine="../"),
    "int timestamp": line() + line(timestamp=1),
    "blank text": line() + line(text=" "),
    "bool v": line() + line(v=True),
    "bad uid": line() + line(session_uid="invalid"),
    "bad alias": line() + line(aliases=[[[], "test"]]),
    "duplicate key": line() + line().replace(b'"v":1', b'"v":2,"v":1'),
    # Beyond SessionHull's list: today's non-transcript kinds and odd values.
    "job header": line(role="job", job={"job_id": "j1", "kind": "job"}),
    "job result": line(role="result"),
    "memory role": line(role="memory"),
    "legacy history_record summary": (legacy_line() + "\n").encode(),
    "notes agent": line(agent="notes"),
    "jobs agent": line(agent="jobs"),
    "facts agent": line(agent="facts"),
    "no machine": line(machine=DROP),
    "absolute machine": line(machine="/etc"),
    "dot machine": line(machine="."),
    "v 2": line(v=2),
    "v float": line(v=1.0),
    "NaN": line().replace(b'"v":1', b'"v":1,"x":NaN'),
    "Infinity": line().replace(b'"v":1', b'"v":1,"x":-Infinity'),
    "nested duplicate": line(extra={"a": 1}).replace(b'{"a":1}', b'{"a":1,"a":2}'),
    "lone surrogate": line().replace(b"example message", b"bad \\ud800 text"),
    "not utf-8": line().replace(b"example", b"ex\xffample"),
    "unit separator in session": line(session_id="a\x1fb"),
    "unit separator in origin": line(origin="a\x1fb"),
    "missing cwd": line(cwd=DROP),
    "null origin": line(origin=None),
    "blank agent": line(agent="  "),
    "uppercase uid": line(session_uid=UID.upper()),
    "braced uid": line(session_uid="{" + UID + "}"),
    "int agent_id": line(agent_id=7),
    "null fork_of": line(fork_of=None),
    "string sidechain": line(sidechain="true"),
    "aliases not list": line(aliases={"bridge": "x"}),
    "alias triple": line(aliases=[["a", "b", "c"]]),
    "role missing": line(role=DROP),
}

# Batches the upload rules accept.
ACCEPTED = {
    "one line": line(),
    "no trailing newline": line().rstrip(b"\n"),
    "two lines": line() + line(text="next"),
    "carriage return inside JSON whitespace": line().replace(b"{", b"{\r ", 1) + line(text="next"),
    "empty cwd and origin": line(cwd="", origin=""),
    "every role": b"".join(line(role=r) for r in ("user", "assistant", "system", "tool")),
    "optional fields": line(session_uid=UID, agent_id="a1", agent_type="Explore",
                            fork_of="parent-session-1", sidechain=True,
                            aliases=[["bridge", "cse_123"], ["source", "x"]]),
    "unknown extra keys": line(claude_session_id="abc", job={"job_id": "j1"}),
    "unicode text": line(text="café \U0001f600"),
    "CRLF line end (JSON whitespace)": line().replace(b"\n", b"\r\n") + line(),
}


def test_the_case_lists_cover_sessionhulls():
    assert len(REFUSED) > 16 and len(ACCEPTED) > 5


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_upload_refuses(name):
    body = REFUSED[name]
    with pytest.raises(wire.BatchError) as caught:
        wire.validate_batch(body, MACHINE)
    assert caught.value.status == 422


@pytest.mark.parametrize("name", sorted(ACCEPTED))
def test_upload_accepts(name):
    body = ACCEPTED[name]
    rows = wire.validate_batch(body, MACHINE)
    assert len(rows) == body.rstrip(b"\n").count(b"\n") + 1
    assert all(r["machine"] == MACHINE for r in rows)


def test_the_size_cap_is_one_mebibyte_inclusive():
    payload = line(text="x" * (wire.MAX_BATCH_BYTES - len(line(text=""))))
    assert len(payload) == wire.MAX_BATCH_BYTES
    assert len(wire.validate_batch(payload, MACHINE)) == 1
    with pytest.raises(wire.BatchTooLarge) as caught:
        wire.validate_batch(payload + b"x", MACHINE)
    assert caught.value.status == 413


def test_machine_ids_match_sessionhulls():
    for name in ("_", "A", "a.b_C-2", "X" * 64):
        assert wire.check_machine(name) == name
    for name in ("", ".", "..", "-bad", "bad.", "bad-", "a/b", "a\\b", "a\n", "a" * 65,
                 "../laptop", "/abs", "C:", None, 7):
        with pytest.raises(wire.BatchError):
            wire.check_machine(name)
        with pytest.raises(wire.BatchError):
            wire.validate_batch(line(), name)


def test_errors_name_the_line():
    with pytest.raises(wire.BatchError) as caught:
        wire.validate_batch(line() + line() + line(machine="laptop"), MACHINE)
    assert caught.value.line == 3 and "machine" in str(caught.value)


def test_every_refusal_names_its_rule():
    for name, body in REFUSED.items():
        with pytest.raises(wire.BatchError) as caught:
            wire.validate_batch(body, MACHINE)
        assert caught.value.code, name


def test_ships_queue_time_check_is_wires_rules_less_the_machine():
    """ship.contract_problem is wire.check_row without the machine check:
    on every one-line case it refuses exactly what upload refuses, except a
    machine claim, which only the hub (holding the token) can judge."""
    from agent_history import ship

    checked = 0
    for name, body in {**REFUSED, **ACCEPTED}.items():
        lines = body.rstrip(b"\n").split(b"\n")
        try:
            row = json.loads(lines[-1])
        except ValueError:
            continue
        if len(lines) != 1 or not isinstance(row, dict) or b"NaN" in body \
                or b"Infinity" in body or "duplicate" in name:
            continue  # several lines, or a parse-level rule ship never meets
        try:
            wire.validate_batch(body, MACHINE)
            upload = None
        except wire.BatchError as exc:
            upload = exc.code
        if upload == "machine":  # judged as if the claim were right
            try:
                wire.check_row(dict(row, machine=MACHINE), MACHINE)
                upload = None
            except wire.BatchError as exc:
                upload = exc.code
        assert ship.contract_problem(row) == upload, name
        checked += 1
    assert checked > 30


def test_parse_batch_yields_records_for_the_token_machine():
    (rec,) = wire.parse_batch(line(session_uid=UID, aliases=[["source", "x"], ["bridge", "cse_1"]]),
                              MACHINE)
    assert rec.machine == MACHINE and rec.session_uid == UID
    assert rec.aliases == (("bridge", "cse_1"),), "source/uid aliases stay the hub's own"


# ------------------------------------------------- parity with SessionHull

VENDORED = Path(__file__).parent / "data" / "sessionhull_gateway_records.py"
VENDORED_SHA256 = "fc64be16d10f6f674edc8a7263c42b88c3c1206eeb63c3c7e715b1476daec01a"
_HEADER_END = "# --- end of vendored header ---\n"


def _vendored_source() -> str:
    """The vendored copy's body: SessionHull's file byte for byte."""
    text = VENDORED.read_text(encoding="utf-8")
    return text[text.index(_HEADER_END) + len(_HEADER_END):]


def _live_source() -> str | None:
    """The same file read from a local sessionhull checkout, or None."""
    try:
        return subprocess.run(
            ["git", "-C", str(SESSIONHULL), "show", f"{SESSIONHULL_REF}:gateway/records.py"],
            capture_output=True, text=True, timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def _load_validator(source: str):
    """SessionHull's gateway/records.py, loaded with a stub for its only
    local import (tunnel.CAP)."""
    package = types.ModuleType("_shull_gateway")
    package.__path__ = []
    tunnel = types.ModuleType("_shull_gateway.tunnel")
    tunnel.CAP = 1024 * 1024
    module = types.ModuleType("_shull_gateway.records")
    module.__package__ = "_shull_gateway"
    saved = {k: sys.modules.get(k) for k in ("_shull_gateway", "_shull_gateway.tunnel")}
    sys.modules.update({"_shull_gateway": package, "_shull_gateway.tunnel": tunnel})
    try:
        exec(compile(source, "sessionhull:gateway/records.py", "exec"), module.__dict__)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return module


def _deeply_nested() -> bytes:
    """A line whose text is nested far past Python's recursion limit."""
    depth = sys.getrecursionlimit() * 20
    return line() + (b'{"v":1,"text":' + b"[" * depth + b"]" * depth + b"}\n")


def test_the_vendored_validator_is_the_pinned_commit():
    source = _vendored_source()
    assert hashlib.sha256(source.encode("utf-8")).hexdigest() == VENDORED_SHA256


@pytest.mark.skipif(_live_source() is None,
                    reason="sessionhull repo (or its pinned commit) not on this machine")
def test_the_vendored_validator_matches_the_sessionhull_repo():
    assert _live_source() == _vendored_source()


def test_a_deeply_nested_batch_is_refused():
    with pytest.raises(wire.BatchError):
        wire.validate_batch(_deeply_nested(), MACHINE)


def test_same_verdicts_as_sessionhulls_validator():
    theirs = _load_validator(_vendored_source())

    def their_verdict(body, machine):
        try:
            theirs.validate(body, machine)
            return True
        except (ValueError, OverflowError):  # its refusals (422 / 413)
            return False
        except RecursionError:  # json.loads gave up on the nesting: refused too
            return False

    cases = {**REFUSED, **ACCEPTED,
             "at cap": line(text="x" * (wire.MAX_BATCH_BYTES - len(line(text="")))),
             "over cap": line(text="x" * (wire.MAX_BATCH_BYTES + 1 - len(line(text="")))),
             "deeply nested": _deeply_nested()}
    differ = []
    for name, body in cases.items():
        try:
            wire.validate_batch(body, MACHINE)
            ours = True
        except wire.BatchError:
            ours = False
        if ours != their_verdict(body, MACHINE):
            differ.append(name)
    assert differ == []
    for name in ("_", "A", "a.b_C-2", "..", "a/b", "bad."):
        ours = True
        try:
            wire.check_machine(name)
        except wire.BatchError:
            ours = False
        try:
            theirs.machine_id(name)
            them = True
        except ValueError:
            them = False
        assert ours == them, name


# ---------------------------------------------------------- the inbox reader

@pytest.fixture
def inbox(tmp_path, monkeypatch):
    path = tmp_path / "inbox"
    path.mkdir()
    monkeypatch.setenv("AGENT_HISTORY_INBOX", str(path))
    return path


def drop(inbox, machine, name, body: bytes):
    d = inbox / machine
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_bytes(body)
    return d / name


def test_upload_mode_refuses_a_cross_machine_claim_as_a_whole_batch(inbox, capsys):
    path = drop(inbox, "laptop", "b1.jsonl",
                line(machine="laptop", text="good line from the laptop")
                + line(machine="desktop", text="claims to be the desktop"))
    reader = InboxAdapter(UPLOAD)
    assert list(reader.records()) == []
    assert "refused laptop/b1.jsonl" in capsys.readouterr().err
    reader.release()
    assert path.exists(), "a refused batch is neither indexed nor retired"
    # The same batch from the right machine only is read.
    drop(inbox, "laptop", "b2.jsonl", line(machine="laptop", text="good line only"))
    path.unlink()
    assert [r.text for r in InboxAdapter(UPLOAD).records()] == ["good line only"]


def test_upload_mode_refuses_traversal_in_the_claimed_machine(inbox):
    drop(inbox, "laptop", "b1.jsonl", line(machine="../laptop"))
    assert list(InboxAdapter(UPLOAD).records()) == []
    with pytest.raises(wire.BatchError):
        inbox_mod._parse(line(machine="../laptop").decode(), "laptop", UPLOAD)


def test_a_summary_cannot_create_a_note_in_upload_mode(inbox):
    body = (legacy_line() + "\n").encode()
    drop(inbox, "claude-ai", "b1.jsonl", body)
    assert list(InboxAdapter(UPLOAD).records()) == []
    assert not (inbox / "claude-ai" / "notes").exists()
    # Not through the line-level helpers either.
    assert inbox_mod._divert_record(legacy_line(), "claude-ai", UPLOAD) is False
    assert not (inbox / "claude-ai" / "notes").exists()
    with pytest.raises(wire.BatchError):
        wire.validate_batch(body, "claude-ai")


def today_batch(machine: str) -> bytes:
    """What today's (0.20.x/0.21.x) rsync shippers put in an inbox: a plain
    transcript line claiming another machine, a subagent line, a job header,
    job transcript and result lines with the `job` object, a memory record,
    and an old-format history_record summary line."""
    job = {"job": {"job_id": "job-20261201-abc", "duet_channel_id": "C1",
                   "studio_task_key": "T-1", "kind": "job"}}
    rows = [
        {"v": 1, "machine": "claimed-elsewhere", "agent": "claude-code",
         "origin": "/home/me/.claude/projects/p/s.jsonl", "session_id": "s1",
         "cwd": "/work", "timestamp": "2026-12-01T10:00:00Z", "role": "user",
         "text": "plain transcript line, long enough", "session_uid": UID,
         "aliases": [["bridge", "cse_abc"], ["uid", "ignored"]]},
        {"v": 1, "machine": machine, "agent": "claude-code", "origin": "/o",
         "session_id": "s1", "cwd": "/work", "timestamp": "2026-12-01T10:00:01Z",
         "role": "assistant", "text": "subagent reply, long enough",
         "agent_id": "a74d", "agent_type": "Explore", "sidechain": True},
        {"v": 1, "machine": machine, "agent": "claude-code", "origin": "/jobs/j/job.json",
         "session_id": "job-20261201-abc", "cwd": "/jobs/job-20261201-abc",
         "timestamp": "2026-12-01T09:00:00Z", "role": "job",
         "text": "job job-20261201-abc header with the quoted ask", **job},
        {"v": 1, "machine": machine, "agent": "claude-code", "origin": "/jobs/j/t.jsonl",
         "session_id": "job-20261201-abc", "cwd": "/jobs/job-20261201-abc",
         "timestamp": "2026-12-01T09:00:02Z", "role": "assistant",
         "text": "job transcript text, long enough", "claude_session_id": "x", **job},
        {"v": 1, "machine": machine, "agent": "claude-code", "origin": "/jobs/j/t.jsonl",
         "session_id": "job-20261201-abc", "cwd": "/jobs/job-20261201-abc",
         "timestamp": "2026-12-01T09:00:03Z", "role": "result",
         "text": "result: success", **job},
        {"v": 1, "machine": machine, "agent": "claude-code", "origin": "/m/MEMORY.md",
         "session_id": "memory:MEMORY", "cwd": "/work", "timestamp": "",
         "role": "memory", "text": "a memory file's text"},
    ]
    lines = [json.dumps(r, ensure_ascii=False) for r in rows] + [legacy_line()]
    return ("\n".join(lines) + "\n").encode()


# What the pre-change reader (0.21.1) yields for today_batch: pinned so the
# legacy path keeps indexing exactly as now.
LEGACY_EXPECTED = [
    ("claude-code", "s1", "user", "plain transcript line, long enough", UID,
     (("bridge", "cse_abc"),), None, None, False),
    ("claude-code", "s1", "assistant", "subagent reply, long enough", None, (),
     "a74d", "Explore", True),
    ("claude-code", "job-20261201-abc", "job",
     "job job-20261201-abc header with the quoted ask", None, (), None, None, False),
    ("claude-code", "job-20261201-abc", "assistant", "job transcript text, long enough",
     None, (), None, None, False),
    ("claude-code", "job-20261201-abc", "result", "result: success", None, (),
     None, None, False),
    ("claude-code", "memory:MEMORY", "memory", "a memory file's text", None, (),
     None, None, False),
]


def test_legacy_local_migration_reads_todays_batches_as_before(inbox, capsys):
    path = drop(inbox, "laptop", "20261201T100000Z-1-abcdef-0001.jsonl", today_batch("laptop"))
    reader = InboxAdapter()  # the default: LEGACY, as ahub runs today
    assert reader.mode == LEGACY
    got = [(r.agent, r.session_id, r.role, r.text, r.session_uid, r.aliases,
            r.agent_id, r.agent_type, r.sidechain) for r in reader.records()]
    assert got == LEGACY_EXPECTED
    assert {r.machine for r in InboxAdapter().records()} == {"laptop"}
    out = capsys.readouterr()
    assert "went to the notes store" in out.out
    # The old-format summary still became a note for the notes indexer.
    assert list((inbox / "laptop" / "notes").glob("*.jsonl"))
    reader.release()
    assert not path.exists()
    assert (inbox / ".processed" / "laptop" / path.name).exists()


def test_the_same_batch_is_refused_whole_in_upload_mode(inbox):
    drop(inbox, "laptop", "b.jsonl", today_batch("laptop"))
    assert list(InboxAdapter(UPLOAD).records()) == []
    assert not (inbox / "laptop" / "notes").exists()


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        InboxAdapter("strict")
