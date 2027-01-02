"""`agent-history leads`: pointers to history, never its text.

`subprocess.run` is mocked for the hub cases; no test opens a connection.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import re
import shlex
import sqlite3
import subprocess
import time
import uuid

import pytest

from agent_history import (cli, config, embed, facts, index, leads, mcp_auth,
                           remote, search, serve_ssh, store, textproc)
from agent_history.index import _pending
from conftest import msg

pytestmark = pytest.mark.skipif(
    not store.extensions_supported(),
    reason="this Python cannot load SQLite extensions",
)

GH = "".join(["gh", "p_", "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"])
FIELDS = {"date", "age", "speaker", "agent", "machine", "project", "snippet",
          "flags", "show", "note"}
# Synthetic, and shaped like nothing redact.py knows on its own.
VALUE = "".join(["Qw7", "Zt4", "Lm9", "Xc2"])
MCP_TOKEN = "ahmcp_" + "Ab3-dE_f" * 5 + "Xyz"  # the shape of mcp_auth.new_token()


def ago(days):
    when = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days)
    return when.strftime("%Y-%m-%dT%H:%M:%S.123Z")


def uid(session):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, session))


def hit(text, session="s1", **extra):
    """One search result, as search_rows and the hub's --json give it."""
    return {"agent": "claude-code", "file": f"/t/{session}.jsonl", "session_id": session,
            "session_uid": uid(session), "cwd": "/work/alpha", "timestamp": ago(3),
            "role": "user", "text": text, "machine": "pc", "agent_id": None,
            "agent_type": None, "sidechain": False, "distance": None, "score": 0.02,
            **extra}


def put(db, text, *, session="s1", role="user", ts=None, origin=None, cwd="/work/alpha",
        sidechain=False):
    store.insert_chunk(
        db, agent="claude-code", origin=origin or f"/t/{session}.jsonl",
        session_id=session, cwd=cwd, timestamp=ts or ago(3), role=role, text=text,
        content_hash=hashlib.sha256(f"{session}{text}".encode()).hexdigest(),
        vector=embed.embed(text), machine="testbox", sidechain=sidechain)
    db.commit()


def strings(value):
    """Every string anywhere in a JSON value."""
    if isinstance(value, dict):
        return [s for v in value.values() for s in strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in strings(v)]
    return [value] if isinstance(value, str) else []


class Done:
    def __init__(self, stdout="", returncode=0, stderr=""):
        self.stdout, self.returncode, self.stderr = stdout, returncode, stderr


def outputs(query, capsys, *options):
    """What the CLI prints as text and as JSON, and what the MCP tool sends."""
    from agent_history import mcp_server
    out = {}
    for name, extra in (("text", []), ("json", ["--json"])):
        assert cli.main(["leads", *extra, *options, query]) == 0
        cap = capsys.readouterr()
        out[name] = cap.out + cap.err
    reader = mcp_auth.Identity("t", frozenset({"read"}), None, "m")
    out["mcp"] = mcp_server._dump(mcp_server.leads(reader, query))
    return out


@pytest.fixture
def words_only(monkeypatch, fake_embed):
    """No embedder at query time: which hits match is then certain."""
    def down(*args, **kwargs):
        raise embed.EmbedError("down")

    return lambda: monkeypatch.setattr(embed, "embed", down)


@pytest.fixture
def hub(monkeypatch, tmp_path, fake_embed):
    """A real index behind the real SSH gate, and this machine its client.
    ``hub(fill)`` lets ``fill(db)`` write the hub's index first."""
    import contextlib
    import io

    home = str(tmp_path / "hub")

    def answer(argv, capture_output=False, **kw):
        out, err = io.StringIO(), io.StringIO()
        with monkeypatch.context() as env:
            env.setenv("AGENT_HISTORY_HOME", home)
            env.delenv("AGENT_HISTORY_REMOTE")
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = serve_ssh.run(None, argv[-1])
        if not capture_output:
            print(out.getvalue() + err.getvalue())
        return Done(out.getvalue(), code, err.getvalue())

    def start(fill):
        monkeypatch.setenv("AGENT_HISTORY_HOME", home)
        db, _ = store.open_for_write()
        fill(db)
        db.close()
        monkeypatch.setattr(remote.subprocess, "run", answer)
        monkeypatch.setenv("AGENT_HISTORY_HOME", str(tmp_path / "client"))
        monkeypatch.setenv("AGENT_HISTORY_REMOTE", "ssh://reader@hub.example.invalid")

    return start


@pytest.fixture
def ssh(monkeypatch):
    """A hub that answers with ``ssh.answer``; ``ssh`` lists the commands sent."""
    class Sent(list):
        answer = Done("[]")

    sent = Sent()

    def fake_run(argv, **kw):
        sent.append(shlex.split(argv[-1]))
        if isinstance(sent.answer, Exception):
            raise sent.answer
        return sent.answer

    monkeypatch.setattr(remote.subprocess, "run", fake_run)
    monkeypatch.setenv("AGENT_HISTORY_REMOTE", "ssh://reader@hub.example.invalid")
    return sent


# --- risk 1: passage text past the cap ----------------------------------------

@pytest.mark.parametrize("text", [
    "word " * 300,
    "x" * 1500,
    "first line\n\nsecond\tline\r\n" * 60,
    "```python\ndef deploy():\n    return 'ZZTAIL'\n```\n" * 30,
    "日本語のテキスト🚀" * 100,
    "e\u0301👩\u200d💻 " * 100,
    "\x1b[31mred\x1b[0m \u202eflip " * 60,
])
def test_snippet_is_one_line_within_the_cap(text):
    got = leads.snippet(text)
    assert 0 < len(got) <= leads.SNIPPET_CHARS == 80
    assert len(got.splitlines()) == 1
    assert "\x1b" not in got and "\u202e" not in got
    got.encode("utf-8")


def test_short_text_is_kept_whole():
    assert leads.snippet("we  picked\nblue") == "we picked blue"
    assert leads.snippet("y" * 80) == "y" * 80


@pytest.mark.parametrize("as_json", [True, False])
def test_no_passage_text_leaves_except_the_snippet(as_json):
    head = "The deploy box moved, "
    tail = "ZZTAIL-one\nZZTAIL-two ssh deploy@10.9.8.7 ZZTAIL-three " * 15
    pool = [hit(head + "filler " * 12 + tail),
            hit("Newer: ssh deploy@10.1.1.1 " + "filler " * 12 + tail.replace("10.9.8.7", "x"),
                "s2", timestamp=ago(1))]
    answer = leads.build("deploy box", pool)
    out = json.dumps(answer) if as_json else leads.render(answer)
    assert "ZZTAIL" not in out
    # The flag refers to the newer lead; it must not quote what was compared.
    assert answer["leads"][0]["flags"]["superseded"]["by"] == "lead"
    assert "10.9.8.7" not in out


# --- risk 2: secrets ------------------------------------------------------------

@pytest.mark.parametrize("before", ["", "the token is ", "x" * 60 + " ", "x" * 75 + " "])
def test_a_secret_is_redacted_before_the_cut(before):
    got = leads.snippet(before + GH + " and more text")
    assert GH[:8] not in got and len(got) <= 80


def test_a_secret_split_by_a_line_break_is_redacted():
    assert "hunter2-Xyz9" not in leads.snippet("password:\n   hunter2-Xyz9 for the vault")


def test_a_long_token_is_seen_whole_on_the_hub_path(ssh):
    """A preview would cut this JWT before its third part, and half a JWT is
    not recognised. So the hub is asked for whole chunks."""
    jwt = "eyJ" + "a1B2" * 20 + ".eyJ" + "c3D4" * 150 + "." + "e5F6" * 20
    ssh.answer = Done(json.dumps([hit("use " + jwt)]))
    answer = leads.build("jwt", leads._pool("jwt", "exclude"))
    assert "--full" in ssh[0]
    assert answer["leads"][0]["snippet"] == "use [REDACTED:jwt]"


def test_a_secret_fact_value_is_redacted():
    fact = facts.build("vault", "api token", "abcd1234-Zyx")
    answer = leads.build("vault", [facts.as_hit(fact)])
    assert answer["facts"] and "abcd1234" not in json.dumps(answer)


# --- risk 3: the loop guard -------------------------------------------------------

def test_every_output_form_is_recognised_as_injected():
    from agent_history import mcp_server
    answer = leads.build("q", [hit("we picked the blue logo")])
    for text in (leads.render(answer), json.dumps(answer, indent=2), json.dumps(answer),
                 mcp_server._dump(answer), "\n " + leads.HEADER):
        assert textproc.is_injection(text)
    assert not textproc.is_injection('{"header": "Content-Type"}')
    # Hubs and shippers in the field know only this marker, so it is the one
    # that has to match: a new one would not protect them.
    assert leads.HEADER.startswith("AUTO-RECALLED CONTEXT")


def test_leads_output_in_a_transcript_is_not_indexed(transcripts, fake_embed):
    answer = leads.build("q", [hit("we picked the blue logo")])
    transcripts("proj", "s", [
        msg("assistant", leads.render(answer)),
        msg("user", json.dumps(answer, indent=2)),
        msg("user", "a genuine question that should be indexed"),
    ])
    pending, _produced, _mut = _pending(set())
    assert [p[1] for p in pending] == ["a genuine question that should be indexed"]


def test_leads_output_already_indexed_is_not_a_lead():
    assert leads.build("q", [hit(leads.HEADER + " old")])["leads"] == []


# --- risk 4: one lead per session, no subagents, no tool output -------------------

def test_one_lead_per_session_user_first_then_relevance():
    pool = [hit("agent 1", "a", role="assistant"),
            hit("agent 2, same session", "a", role="assistant"),
            hit("agent 3", "b", role="assistant"),
            hit("agent 4", "c", role="assistant"),
            hit("user 5", "d"),
            hit("user 6 said this in a session an agent hit led", "b"),
            hit("user 7", "e")]

    def got(k):
        return [g["snippet"][:7].strip(" ,") for g in leads.build("q", pool, k=k)["leads"]]

    # Half the places (rounded up) are the user's, however low they rank.
    assert got(3) == ["user 5", "user 6", "agent 1"]
    assert got(4) == ["user 5", "user 6", "agent 1", "agent 4"]
    assert got(5) == ["user 5", "user 6", "user 7", "agent 1", "agent 4"]


def test_places_nobody_claims_go_to_the_other_speaker():
    agents = [hit(f"agent {n}", f"a{n}", role="assistant") for n in range(6)]
    users = [hit(f"user {n}", f"u{n}") for n in range(6)]
    assert len(leads.build("q", agents + users[:1])["leads"]) == 5
    assert len(leads.build("q", users + agents[:1])["leads"]) == 5


def test_a_copy_of_a_session_elsewhere_is_the_same_session():
    pool = [hit("one", "raw", tenant="kim", machine="pc"),
            hit("two", "raw", tenant="globex", machine="laptop"),
            hit("three", "raw", session_uid=None)]
    assert len(leads.build("q", pool)["leads"]) == 1


def test_subagents_are_left_out_unless_asked_for():
    path = "/p/parent/subagents/agent-1.jsonl"
    pool = [hit("labelled brief", "a", sidechain=True),
            hit("unlabelled old brief", "b", file=path),
            hit("unlabelled windows brief", "c", file=path.replace("/", "\\")),
            hit("the parent itself", "b", role="assistant")]
    assert [g["snippet"] for g in leads.build("q", pool)["leads"]] == ["the parent itself"]
    included = leads.build("q", pool, subagents="include")["leads"]
    assert len(included) == 3
    assert {g["speaker"] for g in included} == {"agent"}, "a brief was written by an agent"


@pytest.mark.parametrize("extra", [
    {"role": "tool"}, {"role": "memory"}, {"role": "summary"},
    {"text": "[{'tool_use_id': 'toolu_1', 'content': 'secret listing'}]"},
    {"text": "<local-command-stdout>total 48</local-command-stdout>"},
    {"text": "<bash-stdout>total 48</bash-stdout>"},
])
def test_only_what_a_user_or_agent_said_is_a_lead(extra):
    assert leads.build("q", [{**hit("a listing"), **extra}])["leads"] == []


def test_defaults_on_a_real_index(fake_embed, capsys):
    db, _ = store.open_for_write()
    for n in range(12):
        put(db, f"deploy pipeline decision number {n}", session=f"s{n}")
    for n in range(6):
        put(db, f"deploy pipeline decision, long session part {n}", session="long")
    put(db, "deploy pipeline decision brief for a helper", session="sub", sidechain=True,
        origin="/p/s/subagents/agent-1.jsonl")
    put(db, "deploy pipeline decision memory file", session="mem", role="memory")

    def shown(*options):
        assert cli.main(["leads", *options, "--json", "deploy", "pipeline"]) == 0
        return json.loads(capsys.readouterr().out)["leads"]

    assert len(shown()) == 5
    everything = shown("-k", "50")
    assert len(everything) == leads.MAX_K == 10
    sessions = [shlex.split(g["show"])[2] for g in everything]
    assert len(set(sessions)) == len(sessions)
    assert not any("helper" in g["snippet"] or "memory file" in g["snippet"]
                   for g in everything)


# --- risk 5: the command opens the hit ----------------------------------------------

def test_the_command_opens_a_local_hit(fake_embed, monkeypatch, capsys):
    db, _ = store.open_for_write()
    for n in range(100):
        put(db, f"message {n:03} about nothing much", session="big",
            ts=f"2026-03-01T10:{n // 60:02}:{n % 60:02}.000Z")
    put(db, "the walrus decision, hidden mid-session", session="big",
        ts="2026-03-01T10:00:30.500Z")

    def down(*args, **kwargs):
        raise embed.EmbedError("down")  # words alone, so which hit leads is certain

    monkeypatch.setattr(embed, "embed", down)
    answer = leads.build("walrus", leads.local_pool("walrus decision hidden"))
    (lead,) = answer["leads"]
    assert "walrus" in lead["snippet"]
    argv = shlex.split(lead["show"])
    assert argv[0] == "agent-history" and "--around" in argv
    assert "--hub" not in argv and "--tenant" not in argv
    assert cli.main(argv[1:]) == 0
    assert "the walrus decision" in capsys.readouterr().out


@pytest.mark.parametrize("tenants", ["kim,globex", "kim", None])
def test_the_command_opens_a_hub_hit(tenants, monkeypatch, tmp_path, fake_embed, capsys):
    """Both halves against the real gate: the search leads sends is accepted
    by serve-ssh, and the printed command, run by the real CLI, comes back
    with that hit. The session exists in both tenants, so a command without
    the tenant would be refused as ambiguous."""
    monkeypatch.setenv("AGENT_HISTORY_TENANTS", str(tmp_path / "tenants"))
    homes = ["kim", "globex"] if tenants else [None]
    hub_home = tmp_path / "hub"
    for name in homes:
        if name is None:
            monkeypatch.setenv("AGENT_HISTORY_HOME", str(hub_home))
        with (config.tenant_home(name) if name else _nothing()):
            db, _ = store.open_for_write()
            put(db, f"walrus deploy plan of {name}", session="shared")
            db.close()

    import contextlib
    import io

    def hub(argv, capture_output=False, **kw):
        """What sshd would do: run the forced command with this request."""
        out, err = io.StringIO(), io.StringIO()
        with monkeypatch.context() as env:
            env.setenv("AGENT_HISTORY_HOME", str(hub_home))
            env.delenv("AGENT_HISTORY_REMOTE")
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = serve_ssh.run(tenants, argv[-1])
        if not capture_output:
            print(out.getvalue() + err.getvalue())
        return Done(out.getvalue(), code, err.getvalue())

    monkeypatch.setattr(remote.subprocess, "run", hub)
    monkeypatch.setenv("AGENT_HISTORY_HOME", str(tmp_path / "client"))
    monkeypatch.setenv("AGENT_HISTORY_REMOTE", "ssh://reader@hub.example.invalid")

    assert cli.main(["leads", "--json", "walrus deploy plan"]) == 0
    (lead,) = json.loads(capsys.readouterr().out)["leads"]
    argv = shlex.split(lead["show"])
    assert ("--tenant" in argv) == bool(tenants) and ("--hub" in argv) != bool(tenants)
    assert cli.main(argv[1:]) == 0
    assert lead["snippet"] in capsys.readouterr().out


class _nothing:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def test_a_hostile_session_id_gets_no_command():
    answer = leads.build("q", [hit("x", "a; rm -rf ~", session_uid=None)])
    assert answer["leads"][0]["show"] is None
    assert "rm -rf" not in json.dumps(answer) + leads.render(answer)


# --- risk 6: hub down, no index -------------------------------------------------------

@pytest.mark.parametrize("answer", [
    Done("", returncode=255, stderr="ssh: connect to host: Connection refused\n"),
    subprocess.TimeoutExpired("ssh", 60), FileNotFoundError("ssh"), Done("garbage"),
])
def test_hub_down_is_one_line_and_a_failure(ssh, capsys, answer):
    ssh.answer = answer
    assert cli.main(["leads", "deploy"]) == 1
    cap = capsys.readouterr()
    assert cap.out == ""
    assert cap.err.startswith("error: ") and len(cap.err.strip().splitlines()) == 1


def test_no_index_is_one_line_and_a_failure(capsys):
    assert cli.main(["leads", "deploy"]) == 1
    cap = capsys.readouterr()
    assert cap.out == ""
    assert cap.err.startswith("error: ") and len(cap.err.strip().splitlines()) == 1


def test_a_local_index_still_answers_when_the_hub_is_down(ssh, fake_embed, capsys):
    db, _ = store.open_for_write()
    put(db, "local deploy pipeline notes")
    ssh.answer = Done("", returncode=255, stderr="refused")
    assert cli.main(["leads", "deploy pipeline"]) == 0
    cap = capsys.readouterr()
    assert "local deploy" in cap.out and cap.err.startswith("warning: ")
    assert len(cap.err.strip().splitlines()) == 1 and "refused" not in cap.err


def test_nothing_found_is_not_a_failure(ssh, capsys):
    assert cli.main(["leads", "deploy"]) == 0
    assert "(no leads)" in capsys.readouterr().out


# --- risk 7: the JSON shape -------------------------------------------------------------

def test_json_shape_is_stable_and_holds_no_long_text(ssh, capsys):
    long = "alpha beta gamma " * 90
    fact = facts.build("deploy box", "address", "value " * 200)
    ssh.answer = Done(json.dumps([
        facts.as_hit(fact), hit(long, "a"), hit(long, "b", role="assistant", tenant="kim"),
        hit(long, "c", timestamp="", cwd="", machine="", agent="")]))
    assert cli.main(["leads", "--json", "--cwd", "/work/beta", "deploy box"]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert list(answer) == ["header", "facts", "leads"]
    assert [set(f) for f in answer["facts"]] == [{"subject", "predicate", "value",
                                                  "since", "show"}]
    assert len(answer["leads"]) == 3
    for lead in answer["leads"]:
        assert set(lead) == FIELDS
        assert set(lead["flags"]) == {"superseded", "other_project"}
        assert len(lead["snippet"]) <= 80
    texts = [s for s in strings(answer) if "alpha beta" in s or "value value" in s]
    assert len(texts) == 4 and max(map(len, texts)) <= 80


# --- hub request, merge, flags, dates -----------------------------------------------------

def test_the_hub_gets_one_search_it_already_understands(ssh, capsys):
    cli.main(["leads", "--cwd", "/work", "rm -rf; $HOME"])
    (sent,) = ssh
    assert sent[0] == "search" and sent[-2:] == ["--", "rm -rf; $HOME"]
    assert sent[sent.index("--subagents") + 1] == "exclude"
    assert "--cwd" not in sent, "a project is a flag here, not a filter"
    ssh.clear()
    cli.main(["leads", "--subagents", "include", "x"])
    assert "--subagents" not in ssh[0]


def test_local_and_hub_leads_merge_each_with_its_own_command(ssh, fake_embed, capsys):
    db, _ = store.open_for_write()
    put(db, "local deploy pipeline notes", session="here")
    ssh.answer = Done(json.dumps([hit("hub deploy pipeline notes", "there", machine="server")]))
    assert cli.main(["leads", "--json", "deploy pipeline"]) == 0
    got = {g["snippet"].split()[0]: g["show"]
           for g in json.loads(capsys.readouterr().out)["leads"]}
    assert got["hub"].endswith("--hub") and "--hub" not in got["local"]
    assert ssh[0][ssh[0].index("--exclude-machine") + 1] == "testbox"


def test_superseded_names_a_lead_a_session_or_a_fact():
    old = hit("we ssh deploy@10.0.0.5 for this", "old", timestamp=ago(30))
    new = hit("now ssh deploy@10.0.0.9 instead", "new", timestamp=ago(2), role="assistant")
    other = hit("unrelated words", "mid")
    answer = leads.build("q", [old, other, new])
    flag = answer["leads"][0]["flags"]["superseded"]
    assert (flag["by"], flag["ref"]) == ("lead", 3)
    assert "possibly superseded by lead 3" in leads.render(answer)
    assert answer["leads"][2]["flags"]["superseded"] is None

    flag = leads.build("q", [old, other, new], k=2)["leads"][0]["flags"]["superseded"]
    assert flag == {"by": "session", "ref": uid("new"), "date": leads._date(new["timestamp"]),
                    "around": new["timestamp"]}

    fact = facts.build("deploy box", "login", "ssh deploy@10.0.0.7", since=ago(1))
    flag = leads.build("deploy box", [facts.as_hit(fact), old])["leads"][0]["flags"]["superseded"]
    assert (flag["by"], flag["ref"]) == ("fact", "deploy box · login")


@pytest.mark.parametrize("cwd, project, flagged", [
    ("/work/alpha", "/work/alpha/tests", False), ("/work/alpha/tests", "/work/alpha", False),
    ("/work/alpha", "/work/alphabet", True), (None, "/work/alpha", False),
    ("/work/alpha", "", False)])
def test_other_project_follows_the_injection_rule(cwd, project, flagged):
    answer = leads.build("q", [hit("x", cwd=project)], cwd=cwd)
    assert answer["leads"][0]["flags"]["other_project"] is flagged
    assert ("different project" in leads.render(answer)) is flagged


def test_facts_lead_only_where_they_apply():
    everywhere = facts.build("deploy box", "ssh", "deploy@10.0.0.5")
    scoped = facts.build("deploy box", "branch", "release", scope="/work/beta")
    pool = [facts.as_hit(everywhere), facts.as_hit(scoped), hit("deploy box notes")]
    here = leads.build("deploy box", pool, cwd="/work/alpha")
    assert [f["predicate"] for f in here["facts"]] == ["ssh"]
    assert len(here["leads"]) == 1, "a fact is not a lead"
    there = leads.build("deploy box", pool, cwd="/work/beta/x")
    assert {f["predicate"] for f in there["facts"]} == {"ssh", "branch"}
    out = leads.render(here)
    assert out.index("fact in force: deploy box · ssh: deploy@10.0.0.5") < out.index("1. ")


def test_a_fact_answers_on_the_local_path(fake_embed, capsys):
    db, _ = store.open_for_write()
    put(db, "deploy box notes")
    assert cli.main(["fact", "set", "deploy box", "ssh", "deploy@10.0.0.5"]) == 0
    capsys.readouterr()
    assert cli.main(["leads", "--json", "deploy box"]) == 0
    (fact,) = json.loads(capsys.readouterr().out)["facts"]
    assert fact["value"] == "deploy@10.0.0.5"
    assert cli.main(shlex.split(fact["show"])[1:]) == 0
    assert "deploy@10.0.0.5" in capsys.readouterr().out


@pytest.mark.parametrize("days, words", [
    (0, "today"), (1, "1 day ago"), (3, "3 days ago"), (13, "13 days ago"),
    (14, "2 weeks ago"), (59, "8 weeks ago"), (60, "2 months ago"),
    (800, "2 years ago"), (-2, "today")])
def test_age_in_words(days, words):
    noon = time.mktime((2026, 6, 15, 12, 0, 0, 0, 0, -1))
    then = datetime.datetime.fromtimestamp(noon) - datetime.timedelta(days=days)
    assert leads.age(then.isoformat(), noon) == words


def test_an_undated_hit_says_so():
    lead = leads.build("q", [hit("x", timestamp="")])["leads"][0]
    assert (lead["date"], lead["age"]) == ("unknown", "unknown")
    assert "--around" not in lead["show"]


# --- review findings, with the reviewers' inputs -----------------------------------------

@pytest.mark.parametrize("label, value", [
    ("password=", VALUE), ("password=", "peach"), ("password: |\n  ", "peach")])
def test_finding_1_a_secret_at_the_start_of_a_continuation_chunk(
        label, value, transcripts, words_only, capsys):
    """The label ends chunk 1; chunk 2 starts at the value and wins the search.
    Nothing about "peach" gives it away but the text before the chunk."""
    text = ("Setup notes. " + "filler " * 200)[:1300 - len(label)] + label + value + " then "
    text += "padding " * 30 + "walrus " * 40
    second = textproc.chunk_text(text)[1]
    assert second.startswith(value)
    transcripts("proj", "s", [msg("user", text)])
    assert not config.redact_enabled() and index.run() == 0
    words_only()
    capsys.readouterr()
    for name, out in outputs("walrus", capsys).items():
        assert "[REDACTED:" in out and value not in out, name


@pytest.mark.parametrize("start", [
    VALUE + " and so on", VALUE[-6:] + " and so on", GH + " and so on",
    'horse battery" is the vault one', "p@ss!word1 for the vault"])
def test_finding_1_a_start_that_shows_it_may_be_a_secret_is_withheld(start):
    """A hub does not say what came before."""
    text = start + " plain words" * 30
    (lead,) = leads.build("q", [hit(text, hub=True, before=None)])["leads"]
    assert lead["snippet"] == leads.WITHHELD


def test_finding_1_yaml_block_on_a_hub():
    text = "password: |\n  peach\n  walrus" + " plain words" * 30
    (lead,) = leads.build("q", [hit(text, hub=True, before=None)])["leads"]
    assert "peach" not in lead["snippet"]


@pytest.mark.parametrize("value", ["peach", "Pineapple", "short pass phrase"])
def test_documents_a_limit_an_ordinary_word_whose_label_a_hub_did_not_send(value):
    """Nothing tells it from prose, and search shows the same text."""
    text = value + " then" + " plain words" * 30
    (lead,) = leads.build("q", [hit(text, hub=True, before=None)])["leads"]
    assert lead["snippet"].startswith(value)


@pytest.mark.parametrize("start", ["We picked the blue logo", "Unfortunately it broke",
                                   "ok do that", "something, then", "\"Here\" is the word"])
def test_finding_1_ordinary_starts_are_still_shown(start):
    assert leads.snippet(start + " plain words" * 30, None).startswith(start)


def test_finding_2_mcp_tokens_and_secret_bearing_facts(words_only, capsys):
    db, _ = store.open_for_write()
    put(db, f"vault walrus: {MCP_TOKEN} is for the reader")
    assert len(MCP_TOKEN) == len(mcp_auth.new_token())
    assert leads.snippet(mcp_auth.new_token()) == "[REDACTED:value]"
    for predicate, value in (("access", MCP_TOKEN), ("password", '"first Second"'),
                             ("address", MCP_TOKEN)):
        assert cli.main(["fact", "set", "walrus vault", predicate, value]) == 0
    words_only()
    capsys.readouterr()
    for name, out in outputs("walrus vault", capsys).items():
        assert "ahmcp_" not in out and "Second" not in out and "first" not in out, name
        assert out.count(leads.VALUE_WITHHELD) == 2, name
        assert "agent-history fact get 'walrus vault' password" in out, name
        assert "vault walrus: [REDACTED:value] is for" in out, name


@pytest.mark.parametrize("predicate", ["authkey", "accesskey", "privatekey", "auth-key"])
def test_a_fact_value_is_read_together_with_its_names(predicate, words_only, capsys):
    db, _ = store.open_for_write()
    put(db, "unrelated")
    assert cli.main(["fact", "set", "walrus", predicate, "peach1234"]) == 0
    words_only()
    capsys.readouterr()
    for name, out in outputs("walrus", capsys).items():
        assert predicate in out and "peach1234" not in out, name


def test_the_names_of_a_fact_label_its_value_for_the_standard_redaction(monkeypatch):
    """Also without the list of names whose value is withheld whole."""
    monkeypatch.setattr(leads, "_secret_bearing", lambda label: False)
    fact = facts.build("walrus", "authkey", "peach1234")
    (shown,) = leads.build("walrus", [facts.as_hit(fact)])["facts"]
    assert shown["value"] == "[REDACTED:assignment]"


@pytest.mark.parametrize("text, kept", [
    ("walrus --password peach now", "walrus --password [REDACTED:value]"),
    ("walrus --password 'peach pie' now", "walrus --password [REDACTED:value]"),
    ("walrus --password short\\ peach", "walrus --password [REDACTED:value]"),
    ('walrus --token "fruit\\" peach"', "walrus --token [REDACTED:value]"),
    ("walrus --db-token=peach now", "walrus --db-token=[REDACTED:value]"),
    ("walrus PIN: 123456 now", "walrus PIN: [REDACTED:value] now"),
    ("walrus use redis://:peach@localhost", "walrus use redis://[REDACTED:value]@localhost"),
    ("walrus use redis://:pea'ch@host now", "walrus use redis://[REDACTED:value]@host now"),
    ("walrus use redis://me:p@/?#peach@host", "walrus use redis://[REDACTED:value]@host"),
    ("walrus Authorization: Basic dXNlcjpwZWFjaA==",
     "walrus Authorization: Basic [REDACTED:value]"),
    ("walrus Authorization: Bearer peach now", "walrus Authorization: Bearer [REDACTED:value] now"),
])
def test_explicit_credential_syntax_is_masked_whatever_the_value(text, kept, words_only, capsys):
    assert leads.snippet(text) == kept
    db, _ = store.open_for_write()
    put(db, text)
    assert cli.main(["fact", "set", "walrus", "connection", text]) == 0
    words_only()
    capsys.readouterr()
    for name, out in outputs("walrus", capsys).items():
        assert out.count("[REDACTED:value]") == 2, name
        assert "peach" not in out and "123456" not in out and "dXNl" not in out, name


@pytest.mark.parametrize("text", [
    "Use Python3.12 on Ubuntu22.04", "We discussed tokenization: the tokenizer is slow",
    "the token is a short word here", "tokens: three were spent", "run it with -p 8080",
    "see https://example.com:8080/a", "https://medium.com/@me/post", "ssh://git@github.com/x", "a spinning wheel: 12", "commit 3f2a9bc1d4e5f6",
    "Dec7Report-v2.docx is the file", "deploy with --token-file ./x"])
def test_ordinary_text_is_not_masked(text):
    assert leads.snippet(text) == text


@pytest.mark.parametrize("text", [
    "password: correct horse battery", "pwd=horse7", '{"password": "correct horse battery"}',
    "password:\n  correct horse battery", "password: [REDACTED:secret] horse battery\"",
    "password: '" + "correct " * 12 + "horse battery'",
    "password: none, " + "see below " * 6 + "token: horse battery"])
def test_finding_2_all_that_follows_a_password_label_is_masked(text):
    for got in (leads.snippet(text), leads.snippet("The " + text, None)):
        assert "[REDACTED:" in got and "horse" not in got and "battery" not in got


@pytest.mark.parametrize("label", ["password", "API key", "dbPassword", "access_token",
                                   "secrets", "login", "credential"])
def test_finding_2_a_secret_bearing_name_withholds_the_whole_value(label):
    for subject, predicate in ((label, "value"), ("box", label)):
        fact = facts.build(subject, predicate, "plain words only")
        (shown,) = leads.build(f"{subject} {predicate}", [facts.as_hit(fact)])["facts"]
        assert shown["value"] == leads.VALUE_WITHHELD


# --- review findings: every field that is not hit text -----------------------------------

def test_finding_3_a_credential_in_a_project_path_is_masked(words_only, capsys):
    db, _ = store.open_for_write()
    put(db, "walrus notes", cwd=f"/work/{GH}/{MCP_TOKEN}/app")
    put(db, "walrus notes, more", session="s2", cwd="/work/redis://:peach@localhost/app")
    words_only()
    for name, out in outputs("walrus", capsys).items():
        assert GH not in out and "ahmcp_" not in out and "peach" not in out, name
        assert out.count("/work/") == 2 and "/app" in out, name


PASSAGE = "walrus the board decided the new brand should ship in January. "


@pytest.mark.parametrize("project, shown", [
    (PASSAGE * 3, "unknown"), ("/" + PASSAGE * 3, "unknown"), ("/x\n" + PASSAGE, "unknown"),
    ("/" + PASSAGE[:40], "unknown"), ("just some words", "unknown"), ("", "unknown"),
    (None, "unknown"), ("/work/" + "a" * 200, "/work/" + "a" * 113 + "…"),
    ("/home/me/My Files/app", "/home/me/My Files/app"), ("~/app", "~/app"),
    ("C:\\Users\\Mia\\repos", "C:\\Users\\Mia\\repos"), ("claude.ai", "claude.ai"),
    ("claude.ai/Brand work", "claude.ai/Brand work"), (".hermes-ops", ".hermes-ops")])
def test_a_project_is_a_path_or_a_surface_and_never_the_hit(project, shown):
    answer = leads.build("walrus", [hit(PASSAGE * 3, cwd=project)], cwd="/elsewhere")
    (lead,) = answer["leads"]
    assert lead["project"] == shown and len(shown) <= 120
    assert leads.render(answer).count("the board decided") == 1
    assert lead["flags"]["other_project"] is (shown != "unknown")


@pytest.mark.parametrize("machine, shown", [
    ("password is plum", "unknown"), (GH, "unknown"), ("x\ny", "unknown"), ("a" * 41, "unknown"),
    ("", "unknown"), (None, "unknown"), (7, "unknown"), ("fleet-linuxuser", "fleet-linuxuser")])
def test_a_machine_and_an_agent_are_short_names(machine, shown):
    answer = leads.build("q", [hit("walrus", machine=machine, agent=machine)])
    assert (answer["leads"][0]["machine"], answer["leads"][0]["agent"]) == (shown, shown)
    assert f"({shown})  @{shown}  " in leads.render(answer)


@pytest.mark.parametrize("raw, uid_, opens", [
    ("password=peach", None, False), ("peach", None, False), ("peach", "peach", False),
    (GH, "", False), ("b\nc", None, False), (uid("a"), None, True), ("peach", uid("a"), True)])
def test_a_session_is_a_uuid_or_there_is_no_command_and_no_reference(raw, uid_, opens):
    old = hit("we ssh deploy@10.0.0.5 for this", "old", timestamp=ago(30))
    new = hit("now ssh deploy@10.0.0.9 instead", raw, session_uid=uid_, timestamp=ago(2),
              role="assistant")
    flag = leads.build("q", [old, new], k=1)["leads"][0]["flags"]["superseded"]
    assert (flag["by"], flag["ref"]) == ("session", uid("a") if opens else None)
    assert bool(flag["around"]) is opens
    answer = leads.build("q", [old, new])
    assert bool(answer["leads"][1]["show"]) is opens
    for out in (json.dumps(answer), leads.render(answer), json.dumps(flag)):
        assert "peach" not in out and GH not in out
    if not opens:
        assert "superseded by a newer statement" in leads.render(
            leads.build("q", [old, new], k=1))


@pytest.mark.parametrize("tenant", ["../kim", "Kim", "kim\n", "password is plum", 7, "k" * 60])
def test_a_tenant_that_is_no_tenant_name_gives_no_command(tenant):
    answer = leads.build("q", [hit("walrus", tenant=tenant)])
    assert answer["leads"][0]["show"] is None
    assert str(tenant).strip() not in json.dumps({**answer, "header": ""}).replace(uid("s1"), "")


def test_finding_3_a_malformed_timestamp_gives_no_command():
    bad = "2026-01-01T00:00:00Z\n" + "stored text " * 12
    answer = leads.build("q", [hit("one", timestamp=bad)])
    (lead,) = answer["leads"]
    assert (lead["show"], lead["date"], lead["age"]) == (None, "unknown", "unknown")
    assert "(no command: " in leads.render(answer)
    assert "stored text" not in json.dumps(answer) + leads.render(answer)


@pytest.mark.parametrize("subject, command", [
    ("walrus " + "very long name " * 9 + "ends here", False), ("walrus password=peach", False),
    ("--walrus", False), ("walrus box", True)])
def test_a_fact_command_repeats_only_names_that_are_shown(subject, command):
    answer = leads.build("walrus " + subject, [
        facts.as_hit(facts.build(subject, "address", "x"))])
    (fact,) = answer["facts"]
    assert bool(fact["show"]) is command and len(fact["subject"]) <= 80
    out = json.dumps(answer) + leads.render(answer)
    assert "ends here" not in out and "peach" not in out


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("url, answer", [
    (f"ssh://reader:{VALUE}@hub.example.invalid:badport", Done("[]")),
    ("ssh://reader@hub.example.invalid", Done("", 255, f"{VALUE} " + "diagnostic " * 34)),
    ("ssh://reader@hub.example.invalid", Done(json.dumps([{"text": VALUE, "role": 3,
                                                          "score": VALUE}]))),
])
def test_finding_3_remote_errors_are_one_fixed_line(url, answer, local, ssh, fake_embed,
                                                    capsys, monkeypatch):
    if local:
        db, _ = store.open_for_write()
        put(db, "walrus notes")
    monkeypatch.setenv("AGENT_HISTORY_REMOTE", url)
    ssh.answer = answer
    code = cli.main(["leads", "walrus"])
    cap = capsys.readouterr()
    assert VALUE not in cap.out + cap.err and "diagnostic" not in cap.err
    if '"text"' not in answer.stdout:  # an odd row is dropped or an error, never printed
        assert code == (0 if local else 1)
        assert cap.err.count("\n") == 1 and leads.HUB_ERROR in cap.err


def test_finding_3_embedding_errors_are_not_passed_on(fake_embed, capsys, monkeypatch):
    from agent_history import mcp_server
    db, _ = store.open_for_write()
    put(db, "walrus notes")

    def down(*args, **kwargs):
        raise embed.EmbedError(f"http://me:{VALUE}@10.0.0.1:11434 refused")

    monkeypatch.setattr(embed, "embed", down)
    for name, out in outputs("walrus", capsys).items():  # words still find it
        assert "walrus notes" in out and VALUE not in out, name
    assert VALUE not in capsys.readouterr().err

    monkeypatch.setattr(search, "search_rows", down)
    assert cli.main(["leads", "walrus"]) == 1
    cap = capsys.readouterr()
    assert cap.out == "" and cap.err.count("\n") == 1 and VALUE not in cap.err
    with pytest.raises(mcp_server.ToolFailure) as failure:
        mcp_server.leads(mcp_auth.Identity("t", frozenset({"read"}), None, "m"), "walrus")
    assert VALUE not in str(failure.value) and len(str(failure.value)) < 200


@pytest.mark.parametrize("error", [
    store.StoreError(f"cannot open http://me:{VALUE}@x"),
    sqlite3.OperationalError(f"near {VALUE}: syntax error")])
def test_an_error_while_a_command_is_checked_is_one_fixed_line(
        error, words_only, capsys, monkeypatch):
    from agent_history import mcp_server
    db, _ = store.open_for_write()
    put(db, "walrus notes")
    words_only()

    def broken(*args, **kwargs):
        raise error

    monkeypatch.setattr(leads.show, "rows_for", broken)
    assert cli.main(["leads", "walrus"]) == 1
    cap = capsys.readouterr()
    assert cap.out == "" and VALUE not in cap.err
    assert cap.err.strip().splitlines()[-1] == f"error: {leads.local_error()}"
    with pytest.raises(mcp_server.ToolFailure, match="could not be searched") as failure:
        mcp_server.leads(mcp_auth.Identity("t", frozenset({"read"}), None, "m"), "walrus")
    assert VALUE not in str(failure.value)


@pytest.mark.parametrize("options", [["-k", "x1"], ["--subagents", "x1"]])
def test_a_refused_argument_is_answered_before_anything_is_read(options, ssh, capsys):
    ssh.answer = Done(json.dumps([hit("stored walrus")]))
    with pytest.raises(SystemExit) as stop:
        cli.main(["leads", *options, "walrus"])
    cap = capsys.readouterr()
    assert stop.value.code == 2 and ssh == []
    assert cap.out == "" and "x1" in cap.err and "stored" not in cap.err


def test_a_long_or_broken_fact_name_is_withheld():
    passage = "the board approved the revised shipping dates and booked a s"
    assert len(passage) == 60
    fact = facts.as_hit(facts.build("walrus", "address", "x"))
    for name, shown in ((passage, "(name withheld)"), ("a" * 41, "(name withheld)"),
                        ("first\nsecond", "(name withheld)"), ("a" * 40, "a" * 40),
                        ("where it is; roughly?", "where it is; roughly?")):
        row = {**fact, "fact": {**fact["fact"], "predicate": name}}
        answer = leads.build("walrus", [row])
        (got,) = answer["facts"]
        assert got["predicate"] == shown and bool(got["show"]) is (shown == name)
        assert "the board" not in json.dumps(answer) + leads.render(answer)


@pytest.mark.parametrize("field", ["machine", "tenant", "agent", "session_id", "session_uid",
                                   "cwd", "timestamp", "text", "role"])
def test_a_hub_row_with_the_wrong_type_is_skipped(field, ssh, fake_embed, capsys):
    good = hit("walrus from a sound row", "good")
    fact = facts.as_hit(facts.build("walrus", "address", "x"))
    fact["fact"]["scope"] = ["x"]
    rows = [{**hit("walrus from an odd row"), field: odd} for odd in (["x"], {"a": 1}, 7)]
    ssh.answer = Done(json.dumps([*rows, fact, good]))
    assert cli.main(["leads", "--json", "walrus"]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert [lead["snippet"] for lead in answer["leads"]] == [good["text"]]
    assert answer["facts"] == []
    db, _ = store.open_for_write()  # and when merged with leads from here
    put(db, "walrus from this machine")
    assert cli.main(["leads", "--json", "walrus"]) == 0
    assert len(json.loads(capsys.readouterr().out)["leads"]) == 2


@pytest.mark.parametrize("when, real", [
    ("2026-13-45T99:99:99Z", False), ("2026-02-30T10:00:00Z", False),
    ("2026-01-01T10:00:00+99:99", False), ("2026-01-01T10:00:00.123456789Z", True),
    ("2026-01-01T10:00:00.5", True), ("2026-01-01 10:00", True)])
def test_a_timestamp_that_is_no_real_time_gives_no_command(when, real):
    (lead,) = leads.build("q", [hit("walrus", timestamp=when)])["leads"]
    assert bool(lead["show"]) is real and (when in (lead["show"] or "").replace("'", "")) is real


# --- review findings: who is speaking ------------------------------------------------------

@pytest.fixture
def sources(isolated_env, transcripts, fake_embed, monkeypatch):
    """Transcripts as three agents write them, taken in by the real adapters."""
    import sqlite3
    from test_adapter_codex import message, meta
    from test_adapter_hermes import make_profile

    long = "<bash-stdout>" + "listing line\n" * 250 + "</bash-stdout>"
    long = long[:1600] + " narwhal " + long[1600:]
    parts = textproc.chunk_text(long)
    assert ["narwhal" in part for part in parts] == [False, True, False]
    transcripts("proj", "claude", [msg("user", long, session="claude")])

    day = isolated_env / "codex/2026/08/09"
    day.mkdir(parents=True)
    start = meta("codex-child")
    start["payload"]["source"] = {"subagent": {"thread_spawn": {"parent_thread_id": "p"}}}
    (day / "rollout-a.jsonl").write_text("\n".join(json.dumps(line) for line in (
        start, message("user", "walrus brief written by the parent agent"))) + "\n")

    monkeypatch.setenv("AGENT_HISTORY_HERMES_DIRS", str(isolated_env / "hermes/hermes-ops"))
    db = make_profile(isolated_env / "hermes")
    assert isinstance(db, sqlite3.Connection)
    db.execute("INSERT INTO sessions (id, source, started_at, cwd) "
               "VALUES ('hs', 'cli', 1770000000.5, '/srv')")
    db.execute("INSERT INTO messages (session_id, role, content, timestamp) VALUES (?,?,?,?)",
               ("hs", "assistant", json.dumps([{"type": "tool_result", "content": [
                   {"type": "text", "text": "walrus rows returned by a tool"}]}]), 1770000000.5))
    db.commit()
    db.close()
    assert index.run() == 0


def test_finding_4_the_middle_of_a_tool_output_is_not_a_lead(sources, words_only, capsys):
    """Only that chunk matches, so nothing else in the results gives it away."""
    words_only()
    rows = search.search_rows("narwhal", k=40, per_session=9, roles=["user", "assistant"])
    assert len(rows) == 1 and "stdout" not in rows[0]["text"], "search does return it"
    capsys.readouterr()
    for name, out in outputs("narwhal", capsys).items():
        assert "listing" not in out, name
    assert leads.build("narwhal", leads.local_pool("narwhal"))["leads"] == []


def speakers(query):
    return {lead["snippet"]: lead["speaker"]
            for lead in leads.build(query, leads.local_pool(query))["leads"]}


@pytest.mark.xfail(strict=True, reason="known gap: the Codex adapter drops "
                                       "session_meta.source.subagent")
def test_known_gap_a_codex_subagent_brief_is_not_the_user(sources, words_only):
    words_only()
    assert speakers("walrus").get("walrus brief written by the parent agent") != "user"


@pytest.mark.xfail(strict=True, reason="known gap: the Hermes adapter reads a nested "
                                       "tool_result as prose")
def test_known_gap_a_nested_hermes_tool_result_is_not_a_lead(sources, words_only):
    words_only()
    assert "walrus rows returned by a tool" not in speakers("walrus")


def test_finding_4_tool_output_in_hub_results():
    """A hub row says nothing of the message it is from: its own tags do, or
    another chunk of the same message in the same results."""
    lines = "walrus listing line\n" * 160
    first, middle, last = textproc.chunk_text("<bash-stdout>" + lines + "</bash-stdout>")
    rows = [hit(text, hub=True, before=None) for text in (first, middle, last)]
    assert leads.build("walrus", rows)["leads"] == []
    assert leads.build("walrus", rows[1:])["leads"] == []
    assert leads.build("walrus", rows[2:])["leads"] == []


@pytest.mark.xfail(strict=True, reason="known gap: hub 0.21.1 does not say which message "
                                       "a chunk is from")
def test_known_gap_a_lone_middle_chunk_of_tool_output_from_a_hub():
    middle = textproc.chunk_text("<bash-stdout>" + "walrus listing line\n" * 160)[1]
    assert leads.build("walrus", [hit(middle, hub=True, before=None)])["leads"] == []


@pytest.mark.parametrize("thread", [
    '"' + uid("t") + '"', '"mcp:launch:0cf0"',
    '"' + uid("t") + '" on linked environment "' + uid("e") + '"'])
def test_a_message_under_the_t3_envelope_is_from_an_agent(thread):
    brief = hit(f"[T3 Code: the agent in T3 thread {thread} sent this message, not the user.]"
                "\n\nwalrus")
    assert leads.build("q", [brief])["leads"] == []
    (lead,) = leads.build("q", [brief], subagents="include")["leads"]
    assert lead["speaker"] == "agent"


@pytest.mark.parametrize("text", [
    "Act as the review sub-agent for this task. Please read the diff.",
    '[T3 Code: the agent in T3 thread "x" is what I keep seeing, what is it?',
    '[T3 Code: the agent in T3 thread "x" sent this message, not the user.] means what?',
    'What is [T3 Code: the agent in T3 thread "x" sent this message, not the user.]'])
def test_a_prompt_that_resembles_a_brief_is_still_the_user(text):
    for mode in leads.SUBAGENT_MODES:
        (lead,) = leads.build("q", [hit(text)], subagents=mode)["leads"]
        assert lead["speaker"] == "user"


# --- review findings: the command opens the hit, or the lead says so ----------------------

def shown(lead, capsys, *more):
    argv = shlex.split(lead["show"])
    assert cli.main([*argv[1:], *more]) == 0
    return capsys.readouterr().out


def found_by_following(lead, needle, capsys):
    """Whether a reader gets to the hit: with the command, or with the limit
    its note says to add."""
    if needle in shown(lead, capsys):
        return True
    limit = re.search(r"may not include the hit; try --limit (\d+) or higher$", lead["note"] or "")
    return bool(limit) and needle in shown(lead, capsys, "--limit", limit[1])


def test_finding_5_a_hub_command_centres_on_the_hit(hub, words_only, capsys):
    def fill(db):
        for n in range(100):
            put(db, f"message {n:03} about nothing much", session="big",
                ts=f"2026-03-01T10:{n // 60:02}:{n % 60:02}.000Z")
        put(db, "the walrus decision, hidden mid-session", session="big",
            ts="2026-03-01T10:00:30.500Z")

    hub(fill)
    words_only()
    assert cli.main(["leads", "--json", "walrus"]) == 0
    (lead,) = json.loads(capsys.readouterr().out)["leads"]
    assert lead["show"].endswith("--hub") and lead["note"] is None
    out = shown(lead, capsys)
    assert "the walrus decision" in out and "message 099" not in out


def long_message(chunks, match):
    """A message of so many chunks, all with its one timestamp."""
    def fill(db):
        for n in range(1, chunks + 1):
            put(db, (f"Part {n:03} " + ("walrus " if n == match else "") + "x y z " * 300)[:1500],
                session="big", ts="2026-03-01T10:00:00.000Z")
    return fill


def undated(db):
    for n in range(1, 51):
        put(db, f"Part {n:03} " + ("walrus" if n == 1 else "other"), session="big")
    db.execute("UPDATE chunks SET timestamp = ''")
    db.commit()


def test_finding_5_the_middle_of_a_long_message_on_a_hub(hub, words_only, capsys):
    hub(long_message(50, 46))
    words_only()
    assert cli.main(["leads", "--json", "walrus"]) == 0
    (lead,) = json.loads(capsys.readouterr().out)["leads"]
    assert found_by_following(lead, "Part 046", capsys)


def test_finding_5_an_undated_match_on_a_hub(hub, words_only, capsys):
    hub(undated)
    words_only()
    assert cli.main(["leads", "--json", "walrus"]) == 0
    (lead,) = json.loads(capsys.readouterr().out)["leads"]
    assert found_by_following(lead, "Part 001", capsys)


def test_a_hub_hit_that_shows_no_sign_of_a_long_message_has_no_note(hub, words_only, capsys):
    text = ("lowercase walrus message " + "plain words " * 50)[:520]
    hub(lambda db: put(db, text))
    words_only()
    assert cli.main(["leads", "--json", "walrus"]) == 0
    (lead,) = json.loads(capsys.readouterr().out)["leads"]
    assert lead["note"] is None and "lowercase walrus" in shown(lead, capsys)


@pytest.mark.xfail(strict=True, reason="known gap: hub 0.21.1 does not say that a short chunk "
                                       "ends a very long message")
def test_known_gap_the_end_of_a_very_long_message_on_a_hub(hub, words_only, capsys):
    def fill(db):
        long_message(45, 0)(db)
        put(db, "Final section " + "plain words " * 20 + "walrus", session="big",
            ts="2026-03-01T10:00:00.000Z")

    hub(fill)
    words_only()
    assert cli.main(["leads", "--json", "walrus"]) == 0
    (lead,) = json.loads(capsys.readouterr().out)["leads"]
    assert found_by_following(lead, "Final section", capsys)


@pytest.mark.parametrize("fill, needle", [
    (long_message(50, 5), "Part 005"), (long_message(50, 46), "Part 046"),
    (long_message(130, 120), "Part 120"), (long_message(230, 222), "Part 222"),
    (undated, "Part 001")])
def test_finding_5_a_local_command_always_opens_its_hit(fill, needle, words_only, capsys):
    """For the command line, and for history_show with its lower cap."""
    from agent_history import mcp_server
    db, _ = store.open_for_write()
    fill(db)
    words_only()
    (lead,) = leads.build("walrus", leads.local_pool("walrus"))["leads"]
    assert lead["note"] is None and needle in shown(lead, capsys)

    reader = mcp_auth.Identity("t", frozenset({"read"}), None, "m")
    (lead,) = mcp_server.leads(reader, "walrus")["leads"]
    assert needle in shown(lead, capsys)
    args = shlex.split(lead["show"])[3:]
    options = dict(zip(args[::2], args[1::2]))
    got = mcp_server.show_session(
        reader, shlex.split(lead["show"])[2], around=options.get("--around"),
        limit=int(options.get("--limit", mcp_server.DEFAULT_SHOW_LIMIT)))
    assert (needle in json.dumps(got)) is (lead["note"] is None)
    if lead["note"]:
        assert "history_show returns at most 50 messages" in lead["note"]


def test_a_hit_its_session_does_not_show_has_no_command(words_only):
    db, _ = store.open_for_write()
    put(db, "walrus notes")
    words_only()
    (row,) = leads.local_pool("walrus")
    answer = leads.build("walrus", [{**row, "text": "walrus notes since rewritten"}])
    assert answer["leads"][0]["show"] is None
    assert "(no command: its session does not show the hit)" in leads.render(answer)


def test_finding_5_a_flag_names_a_lead_only_when_it_opens_the_correction():
    """Lead 2 is from January 3; the correction came later in its session."""
    first = hit("we ssh deploy@10.0.0.5 for this", "one", timestamp="2026-01-01T09:00:00Z")
    early = hit("unrelated words", "two", timestamp="2026-01-03T09:00:00Z")
    fixed = hit("now ssh deploy@10.0.0.9 instead", "two", timestamp="2026-01-20T09:00:00Z")
    answer = leads.build("q", [first, early, fixed])
    assert len(answer["leads"]) == 2
    assert answer["leads"][0]["flags"]["superseded"] == {
        "by": "session", "ref": uid("two"), "date": "2026-01-20", "around": "2026-01-20T09:00:00Z"}
    assert (f"possibly superseded by session {uid('two')} at 2026-01-20T09:00:00Z"
            in leads.render(answer))


def test_finding_6_genuine_json_is_still_indexed(transcripts, fake_embed):
    answer = leads.build("q", [hit("we picked the blue logo")])
    kept = [
        '{"header":"AUTO-RECALLED CONTEXT examples","question":"Can you explain the loop guard?"}',
        json.dumps({"header": leads.HEADER, "question": "why does this start like that?"}),
        json.dumps({**answer, "question": "which of these should I open?"}),
        json.dumps({**answer, "header": "AUTO-RECALLED CONTEXT, my own notes on it"}),
        json.dumps({**answer, "header": leads.HEADER + " Which should I open?",
                    "facts": [], "leads": ["a real question"]}),
        json.dumps(answer) + "\nwhich of these should I open?",
    ]
    skipped = [json.dumps(answer), json.dumps(answer, indent=2),
               textproc.INJECTION_MARKERS[0] + " plain text, as before"]
    transcripts("proj", "s", [msg("user", text) for text in skipped + kept])
    pending, _produced, _mut = _pending(set())
    assert [p[1] for p in pending] == kept


def test_a_question_about_the_header_can_be_a_lead():
    text = f"What does {leads.HEADER} mean?"
    assert len(leads.build("q", [hit(text)])["leads"]) == 1
    cut = json.dumps(leads.build("q", [hit("walrus " * 20)]))[:400]
    assert leads.build("q", [hit(cut)])["leads"] == [], "JSON an older indexer took in and cut"


def test_finding_7_facts_scoped_elsewhere_do_not_crowd_out_one_that_applies(
        words_only, capsys, tmp_path):
    db, _ = store.open_for_write()
    put(db, "unrelated")
    for name in ("port", "host", "alias"):
        assert cli.main(["fact", "set", "deploy box", f"ssh {name}", "x",
                         "--scope", str(tmp_path / name)]) == 0
    here = tmp_path / "here"
    assert cli.main(["fact", "set", "deploy box", "user", "deploy", "--scope", str(here)]) == 0
    words_only()
    capsys.readouterr()
    assert cli.main(["leads", "--json", "--cwd", str(here), "deploy box ssh"]) == 0
    got = json.loads(capsys.readouterr().out)["facts"]
    assert [(f["subject"], f["value"]) for f in got] == [("deploy box", "deploy")]


@pytest.mark.parametrize("when", ["0001-01-01T00:00:00+14:00", "9999-12-31T23:59:59-14:00",
                                  "2026-13-45T00:00:00Z"])
def test_finding_8_extreme_dates_are_unknown(when):
    answer = leads.build("q", [hit("x", timestamp=when)])
    lead = answer["leads"][0]
    assert (lead["date"], lead["age"]) == ("unknown", "unknown")
    assert "(unknown)" in leads.render(answer)


# --- the MCP tool ----------------------------------------------------------------------------

def test_mcp_tool_gives_the_same_pointers_for_its_own_tenant(tmp_path, monkeypatch, fake_embed):
    pytest.importorskip("mcp")
    from agent_history import mcp_server
    from test_mcp import data, run_calls

    monkeypatch.setenv("AGENT_HISTORY_TENANTS", str(tmp_path / "tenants"))
    monkeypatch.setenv("AGENT_HISTORY_MCP_TOKENS", str(tmp_path / "tokens.json"))
    for name in ("kim", "globex"):
        with config.tenant_home(name):
            db, _ = store.open_for_write()
            for n in range(12):
                put(db, f"{name} vault plan {n} " + "tail words " * 40, session=f"{name}-{n}")
            db.close()
    token = mcp_auth.add_token("kim-read", ["read"], "kim")

    async def calls(client):
        return [await client.call_tool("history_leads", args) for args in (
            {"query": "vault plan", "cwd": "/work/alpha"}, {"query": "vault plan", "k": 99},
            {"query": " "}, {"query": "x", "subagents": "only"})]

    first, many, empty, bad = run_calls(token, calls)
    got = data(first)
    assert list(got) == ["header", "facts", "leads"] and len(got["leads"]) == 5
    assert len(data(many)["leads"]) == leads.MAX_K
    for lead in got["leads"]:
        assert set(lead) == FIELDS and lead["snippet"].startswith("kim ")
        assert len(lead["snippet"]) <= 80
        assert shlex.split(lead["show"])[-2:] == ["--tenant", "kim"]
    assert empty.is_error and bad.is_error

    monkeypatch.setenv("AGENT_HISTORY_TENANTS", str(tmp_path / "nowhere"))
    with pytest.raises(mcp_server.ToolFailure):
        mcp_server.leads(mcp_auth.Identity("t", frozenset({"read"}), "kim", "m"), "vault")
