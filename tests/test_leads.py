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


def test_a_hostile_session_id_gets_no_command():
    answer = leads.build("q", [hit("x", "a; rm -rf ~")])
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
    assert flag == {"by": "session", "ref": "new", "date": leads._date(new["timestamp"]),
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


# --- review findings: one test each, with the reviewer's inputs --------------------------

def test_finding_1_a_secret_at_the_start_of_a_continuation_chunk(
        transcripts, words_only, capsys):
    """The label ends chunk 1; chunk 2 starts at the value and wins the search."""
    text = ("Setup notes. " + "filler " * 200)[:1291] + "password=" + VALUE + " then "
    text += "padding " * 30 + "walrus " * 40
    second = textproc.chunk_text(text)[1]
    assert text.index(VALUE) == 1300 and second.startswith(VALUE)
    transcripts("proj", "s", [msg("user", text)])
    assert not config.redact_enabled() and index.run() == 0
    words_only()
    capsys.readouterr()
    for name, out in outputs("walrus", capsys).items():
        assert "[REDACTED:" in out and VALUE not in out, name

    # A hub does not say what came before, so nothing of it is shown.
    answer = leads.build("walrus", [hit(second, hub=True, before=None)])
    assert answer["leads"][0]["snippet"] == leads.WITHHELD
    assert VALUE not in leads.render(answer)


@pytest.mark.parametrize("start", [
    VALUE + " and so on", VALUE[-6:] + " and so on", "correcthorse then more",
    'horse battery" is the vault one', "p@ss!word1 for the vault"])
def test_finding_1_a_start_that_could_be_a_secret_is_withheld(start):
    text = start + " plain words" * 30
    assert leads.snippet(text, None) == leads.WITHHELD


def test_finding_1_the_next_line_is_shown_instead():
    for start in (VALUE, "\n  " + VALUE, 'horse battery"', "entangled words of a sentence"):
        text = start + "\n\nThe walrus plan is on." + " plain words" * 30
        assert leads.snippet(text, None).startswith("… The walrus plan is on.")
    assert leads.snippet(VALUE + "\nhorse battery\" ok" + " more" * 60, None) == leads.WITHHELD


@pytest.mark.parametrize("start", ["We picked the blue logo", "Unfortunately it broke",
                                   "ok do that", "\"Here\" is the word"])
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


@pytest.mark.parametrize("text", [
    "password: correct horse battery", "Password is correct horse battery", "pwd=horse7",
    "api_key = 'correct horse battery'", '{"password": "correct horse battery"}',
    "password:\n  correct horse battery", "password: [REDACTED:secret] horse battery\"",
    "password: '" + "correct " * 12 + "horse battery'",
    "password: none, " + "see below " * 6 + "token: horse battery"])
def test_finding_2_all_that_follows_a_label_is_masked(text):
    for got in (leads.snippet(text), leads.snippet("The " + text, None)):
        assert "[REDACTED:" in got and "horse" not in got and "battery" not in got


@pytest.mark.parametrize("label", ["password", "API key", "dbPassword", "access_token",
                                   "secrets", "login", "credential"])
def test_finding_2_a_secret_bearing_name_withholds_the_whole_value(label):
    for subject, predicate in ((label, "value"), ("box", label)):
        fact = facts.build(subject, predicate, "plain words only")
        (shown,) = leads.build(f"{subject} {predicate}", [facts.as_hit(fact)])["facts"]
        assert shown["value"] == leads.VALUE_WITHHELD


def test_finding_3_a_credential_in_a_project_path_is_masked(words_only, capsys):
    db, _ = store.open_for_write()
    put(db, "walrus notes", cwd=f"/work/{GH}/{MCP_TOKEN}/app")
    words_only()
    for name, out in outputs("walrus", capsys).items():
        assert GH not in out and "ahmcp_" not in out, name
        assert "/work/[REDACTED:" in out and "/app" in out, name


def test_finding_3_malformed_metadata_gives_no_command():
    bad = "2026-01-01T00:00:00Z\n" + "stored text " * 12
    answer = leads.build("q", [
        hit("one", "a", timestamp=bad), hit("two", "b\nc"), hit("three", GH),
        hit("four", "d", tenant="../kim"), hit("five", "e", agent="x\ny", machine=GH)], k=10)
    out = leads.render(answer)
    assert [lead["show"] is None for lead in answer["leads"]] == [True] * 4 + [False]
    assert out.count("(no command: ") == 4 and out.count("\n   agent-history show ") == 1
    for text in (out, json.dumps(answer)):
        assert "stored text" not in text and GH not in text and "../kim" not in text
    assert (answer["leads"][0]["date"], answer["leads"][0]["age"]) == ("unknown", "unknown")


def test_finding_3_a_flag_does_not_expose_a_raw_session_id():
    old = hit("we ssh deploy@10.0.0.5 for this", "old", timestamp=ago(30))
    new = hit("now ssh deploy@10.0.0.9 instead", GH, timestamp=ago(2), role="assistant")
    answer = leads.build("q", [old, new], k=1)
    assert answer["leads"][0]["flags"]["superseded"]["ref"] is None
    assert GH not in json.dumps(answer)
    assert "superseded by a newer statement" in leads.render(answer)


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


@pytest.fixture
def sources(isolated_env, transcripts, fake_embed, monkeypatch):
    """Transcripts as three agents write them, taken in by the real adapters."""
    import sqlite3
    from test_adapter_codex import message, meta
    from test_adapter_hermes import make_profile

    long = "<bash-stdout>" + "walrus listing line\n" * 160 + "</bash-stdout>"
    assert len(textproc.chunk_text(long)) == 3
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


def test_finding_4_tool_output_from_adapter_to_search(sources, words_only, capsys):
    """No chunk of a long command output is a lead, the middle one included.
    Two cases keep their place, because the adapters store them exactly like
    ordinary messages; the header owns up to it. When an adapter starts to
    label them, this test is where it shows."""
    words_only()
    rows = search.search_rows("walrus", k=40, per_session=9, roles=["user", "assistant"])
    assert sum("listing line" in row["text"] for row in rows) == 3, "search does return it"
    capsys.readouterr()
    for name, out in outputs("walrus", capsys).items():
        assert "listing line" not in out, name
        assert "can include pasted or agent-written text" in out, name
    got = {lead["snippet"]: lead["speaker"]
           for lead in leads.build("walrus", leads.local_pool("walrus"))["leads"]}
    assert got == {"walrus brief written by the parent agent": "user",
                   "walrus rows returned by a tool": "agent"}


def test_finding_4_tool_output_in_hub_results():
    """A hub row says nothing of the message it is from: its own tags do, or
    another chunk of the same message in the same results."""
    lines = "walrus listing line\n" * 160
    first, middle, last = textproc.chunk_text("<bash-stdout>" + lines + "</bash-stdout>")
    rows = [hit(text, hub=True, before=None) for text in (first, middle, last)]
    assert leads.build("walrus", rows)["leads"] == []
    assert leads.build("walrus", rows[1:])["leads"] == []
    assert leads.build("walrus", rows[2:])["leads"] == []
    # Known limit on hub 0.21.1: a middle chunk on its own shows no sign.
    assert len(leads.build("walrus", rows[1:2])["leads"]) == 1


def test_finding_4_a_brief_from_another_t3_thread_is_not_the_user():
    brief = hit('[T3 Code: the agent in T3 thread "x" sent this]\nwalrus')
    assert leads.build("q", [brief])["leads"] == []
    (lead,) = leads.build("q", [brief], subagents="include")["leads"]
    assert lead["speaker"] == "agent"
    assert len(leads.build("q", [hit("what does [T3 Code: the agent in T3 thread mean")])
               ["leads"]) == 1


def shown(lead, capsys):
    argv = shlex.split(lead["show"])
    assert cli.main(argv[1:]) == 0
    return capsys.readouterr().out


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


def fifty(db):
    """One message of 50 chunks: one timestamp, the match in chunk 46."""
    for n in range(1, 51):
        put(db, (f"Part {n:02} " + ("walrus " if n == 46 else "") + "x y z " * 300)[:1500],
            session="big", ts="2026-03-01T10:00:00.000Z")


def test_finding_5_fifty_chunks_with_one_timestamp_on_a_hub(hub, words_only, capsys):
    hub(fifty)
    words_only()
    assert cli.main(["leads", "--json", "walrus"]) == 0
    (lead,) = json.loads(capsys.readouterr().out)["leads"]
    assert "--limit 200" in lead["note"]
    assert "Part 46" not in shown(lead, capsys), "what the note warns of"
    lead["show"] += " --limit 200"
    assert "Part 46" in shown(lead, capsys)


def test_finding_5_fifty_chunks_with_one_timestamp_here(words_only, capsys):
    db, _ = store.open_for_write()
    fifty(db)
    words_only()
    (lead,) = leads.build("walrus", leads.local_pool("walrus"))["leads"]
    assert lead["note"] is None and "--limit 100" in lead["show"]
    assert "Part 46" in shown(lead, capsys)


def test_finding_5_an_undated_match_is_noted(hub, words_only, capsys):
    def fill(db):
        for n in range(1, 51):
            put(db, f"part {n:02} " + ("walrus" if n == 1 else "other"), session="big")
        db.execute("UPDATE chunks SET timestamp = ''")
        db.commit()

    hub(fill)
    words_only()
    assert cli.main(["leads", "walrus"]) == 0
    out = capsys.readouterr().out
    assert "note: undated: this shows the end of the session" in out
    (lead,) = leads.build("walrus", leads._pool("walrus", "exclude"))["leads"]
    assert "part 01" not in shown(lead, capsys)
    lead["show"] += " --limit 200"
    assert "part 01" in shown(lead, capsys)


def test_finding_5_a_flag_names_a_lead_only_when_it_opens_the_correction():
    """Lead 2 is from January 3; the correction came later in its session."""
    first = hit("we ssh deploy@10.0.0.5 for this", "one", timestamp="2026-01-01T09:00:00Z")
    early = hit("unrelated words", "two", timestamp="2026-01-03T09:00:00Z")
    fixed = hit("now ssh deploy@10.0.0.9 instead", "two", timestamp="2026-01-20T09:00:00Z")
    answer = leads.build("q", [first, early, fixed])
    assert len(answer["leads"]) == 2
    assert answer["leads"][0]["flags"]["superseded"] == {
        "by": "session", "ref": "two", "date": "2026-01-20", "around": "2026-01-20T09:00:00Z"}
    assert ("possibly superseded by session two at 2026-01-20T09:00:00Z"
            in leads.render(answer))


def test_finding_6_genuine_json_is_still_indexed(transcripts, fake_embed):
    answer = leads.build("q", [hit("we picked the blue logo")])
    kept = [
        '{"header":"AUTO-RECALLED CONTEXT examples","question":"Can you explain the loop guard?"}',
        json.dumps({"header": leads.HEADER, "question": "why does this start like that?"}),
        json.dumps({**answer, "question": "which of these should I open?"}),
        json.dumps({**answer, "header": "AUTO-RECALLED CONTEXT, my own notes on it"}),
        json.dumps(answer) + "\nwhich of these should I open?",
    ]
    skipped = [json.dumps(answer), json.dumps(answer, indent=2),
               textproc.INJECTION_MARKERS[0] + " plain text, as before"]
    transcripts("proj", "s", [msg("user", text) for text in skipped + kept])
    pending, _produced, _mut = _pending(set())
    assert [p[1] for p in pending] == kept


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
