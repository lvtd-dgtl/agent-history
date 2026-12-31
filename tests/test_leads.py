"""`agent-history leads`: pointers to history, never its text.

`subprocess.run` is mocked for the hub cases; no test opens a connection.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import shlex
import subprocess
import time

import pytest

from agent_history import (cli, config, embed, facts, leads, remote, serve_ssh,
                           store, textproc)
from agent_history.index import _pending
from conftest import msg

pytestmark = pytest.mark.skipif(
    not store.extensions_supported(),
    reason="this Python cannot load SQLite extensions",
)

GH = "".join(["gh", "p_", "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"])
FIELDS = {"date", "age", "speaker", "agent", "machine", "project", "snippet",
          "flags", "show"}


def ago(days):
    when = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days)
    return when.strftime("%Y-%m-%dT%H:%M:%S.123Z")


def hit(text, session="s1", **extra):
    """One search result, as search_rows and the hub's --json give it."""
    return {"agent": "claude-code", "file": f"/t/{session}.jsonl", "session_id": session,
            "session_uid": None, "cwd": "/work/alpha", "timestamp": ago(3),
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
    tail = "ZZTAIL-one\nZZTAIL-two ssh deploy@10.9.8.7 ZZTAIL-three " * 20
    pool = [hit(head + "filler " * 12 + tail),
            hit("newer: ssh deploy@10.1.1.1 " + "filler " * 12 + tail.replace("10.9.8.7", "x"),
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
    pool = [hit("one", "raw", session_uid="uid", tenant="kim", machine="pc"),
            hit("two", "raw", session_uid="uid", tenant="globex", machine="laptop"),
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


def test_the_command_survives_a_hostile_session_id():
    lead = leads.build("q", [hit("x", "a; rm -rf ~", timestamp="")])["leads"][0]
    assert shlex.split(lead["show"]) == ["agent-history", "show", "a; rm -rf ~"]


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
    assert "local deploy" in cap.out and cap.err.startswith("warning: hub unavailable")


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
    assert flag == {"by": "session", "ref": "new", "date": leads._date(new["timestamp"])}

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


# --- the MCP tool ----------------------------------------------------------------------------

def test_mcp_tool_gives_the_same_pointers_for_its_own_tenant(tmp_path, monkeypatch, fake_embed):
    pytest.importorskip("mcp")
    from agent_history import mcp_auth, mcp_server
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
