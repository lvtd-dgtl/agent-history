"""Reading a hub over http (`shull serve`, CONTRACT.md "M1 Hub"): search and
show through POST /v1/search and /v1/show, with the ssh path's semantics.

Every hub is a local fake (`fakehub.FakeReadHub`) on 127.0.0.1 with
synthetic rows. `subprocess.run` is replaced so that no test can run ssh;
the parity tests feed the same rows through the ssh path's mock.
"""
from __future__ import annotations

import json
import socket
import uuid

import pytest

from agent_history import cli, config, remote, search, show, store
import fakehub
from test_remote_search import Calls, Done, hub_hit, put

pytestmark = pytest.mark.skipif(
    not store.extensions_supported(),
    reason="this Python cannot load SQLite extensions",
)

READ_TOKEN = "rd-" + "Kp7" * 12     # synthetic
INGEST_TOKEN = "in-" + "Wx3" * 12   # synthetic; must never be sent on reads


def _token_file(path, token, mode=0o600):
    path.write_text(token + "\n")
    path.chmod(mode)
    return path


@pytest.fixture
def ssh(monkeypatch):
    """The ssh path's mock, so tests can see it is (or is not) used."""
    calls = Calls()

    def fake_run(argv, **kw):
        calls.append({"argv": argv, **kw})
        if isinstance(calls.answer, Exception):
            raise calls.answer
        return calls.answer

    monkeypatch.setattr(remote.subprocess, "run", fake_run)
    return calls


@pytest.fixture
def hub(tmp_path, monkeypatch, ssh):
    hub = fakehub.FakeReadHub(READ_TOKEN)
    monkeypatch.setenv("AGENT_HISTORY_HUB_URL", hub.url)
    monkeypatch.setenv("AGENT_HISTORY_HUB_TOKEN_FILE",
                       str(_token_file(tmp_path / "ingest.token", INGEST_TOKEN)))
    monkeypatch.setenv("AGENT_HISTORY_HUB_READ_TOKEN_FILE",
                       str(_token_file(tmp_path / "read.token", READ_TOKEN)))
    yield hub
    hub.close()


@pytest.fixture
def local_index(fake_embed):
    db, _ = store.open_for_write()
    put(db, "local first deploy pipeline notes", session="l1")
    put(db, "local second deploy pipeline notes", session="l2")
    return db


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _hub_rows():
    older = "2025-12-01T00:00:00Z"
    return [hub_hit("hub first deploy pipeline notes", ts=older),
            hub_hit("hub second deploy pipeline notes", ts=older)]


def _json_out(capsys):
    return json.loads(capsys.readouterr().out)


def _shape(rows):
    return [(r["text"], r["machine"], round(r["score"], 6)) for r in rows]


# --- choosing the transport ---------------------------------------------------

def test_http_with_read_token_wins_over_ssh(hub, local_index, monkeypatch, capsys):
    monkeypatch.setenv("AGENT_HISTORY_REMOTE", "ssh://reader@hub.example.invalid")
    hub.search_rows = _hub_rows()
    assert remote.transport() == "http"
    assert search.run("deploy pipeline", mode="text", as_json=True) == 0
    assert {r["machine"] for r in _json_out(capsys)} == {"testbox", "server"}
    assert len(hub.bodies("/v1/search")) == 1


def test_ingest_token_alone_does_not_make_a_read_hub(tmp_path, monkeypatch, ssh):
    monkeypatch.setenv("AGENT_HISTORY_HUB_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("AGENT_HISTORY_HUB_TOKEN_FILE",
                       str(_token_file(tmp_path / "i.token", INGEST_TOKEN)))
    assert remote.transport() is None
    monkeypatch.setenv("AGENT_HISTORY_REMOTE", "ssh://reader@hub.example.invalid")
    assert remote.transport() == "ssh"


def test_status_names_the_http_hub(hub, capsys):
    assert remote.describe() == f"{hub.url} (http)"


# --- semantics match the ssh path ---------------------------------------------

@pytest.mark.parametrize("extra", [{}, {"k": 3}, {"per_session": 1},
                                   {"sort": "newest"}])
def test_merge_matches_the_ssh_path_for_the_same_rows(
        hub, local_index, monkeypatch, capsys, ssh, extra):
    # Rows as a hub ranks them (its search_rows order), whichever transport.
    rows = search._order(_hub_rows() + [hub_hit("hub third deploy pipeline notes")],
                         "relevance")
    options = {"mode": "text", "k": 4, "as_json": True, **extra}

    hub.search_rows = rows
    assert search.run("deploy pipeline", **options) == 0
    over_http = _json_out(capsys)

    monkeypatch.delenv("AGENT_HISTORY_HUB_READ_TOKEN_FILE")
    monkeypatch.setenv("AGENT_HISTORY_REMOTE", "ssh://reader@hub.example.invalid")
    # What a real hub's `search --json` answers: its own sort and cap.
    answer = search._order(rows, options.get("sort", "relevance"))
    if options.get("per_session"):
        answer = search.cap_per_session(answer, options["per_session"])
    ssh.answer = Done(json.dumps(answer))
    assert search.run("deploy pipeline", **options) == 0
    over_ssh = _json_out(capsys)

    assert len(ssh) == 1 and len(hub.bodies("/v1/search")) == 1
    assert _shape(over_http) == _shape(over_ssh)


def test_hub_only_rows_keep_rank_and_source(hub, monkeypatch, capsys):
    hub.search_rows = _hub_rows()
    assert search.run("deploy pipeline", k=3) == 0       # no local index
    out = capsys.readouterr().out
    assert out.index("hub first") < out.index("hub second")
    assert "@server" in out
    assert hub.bodies("/v1/search") == [{"query": "deploy pipeline", "k": 3}]


def test_hub_only_mode_keeps_full_text_and_json_trim(hub, capsys):
    long = "deploy " + "x" * 900
    hub.search_rows = [hub_hit(long)]
    search.run("deploy", as_json=True)
    assert len(_json_out(capsys)[0]["text"]) == search.JSON_PREVIEW_CHARS
    search.run("deploy", as_json=True, full=True)
    assert _json_out(capsys)[0]["text"] == long


# --- fall back to local --------------------------------------------------------

def _one_warning(err: str) -> str:
    warnings = [l for l in err.splitlines() if l.startswith("warning")]
    assert len(warnings) == 1, err
    return warnings[0]


def test_offline_hub_gives_local_results_and_one_warning(
        hub, local_index, monkeypatch, capsys):
    monkeypatch.setenv("AGENT_HISTORY_HUB_URL", f"http://127.0.0.1:{_free_port()}")
    assert search.run("deploy pipeline", mode="text") == 0
    cap = capsys.readouterr()
    assert "local first" in cap.out
    line = _one_warning(cap.err)
    assert line.startswith("warning: hub unavailable (cannot connect")
    assert line.endswith("showing local results only")


def test_locked_hub_gives_local_results_and_one_warning(hub, local_index, capsys):
    hub.mode = "locked"
    assert search.run("deploy pipeline", mode="text") == 0
    cap = capsys.readouterr()
    assert "local first" in cap.out
    assert "hub is locked (HTTP 503 vault_locked)" in _one_warning(cap.err)


@pytest.mark.parametrize("mode", ["refused"])
def test_refused_token_gives_local_results_and_one_warning(
        hub, local_index, capsys, mode):
    hub.mode = mode
    assert search.run("deploy pipeline", mode="text") == 0
    cap = capsys.readouterr()
    assert "local first" in cap.out
    assert "hub refused the read token (HTTP 403 read_required)" in _one_warning(cap.err)


def test_hub_flag_with_hub_down_is_a_clear_error(hub, local_index, monkeypatch, capsys):
    monkeypatch.setenv("AGENT_HISTORY_HUB_URL", f"http://127.0.0.1:{_free_port()}")
    assert search.run("deploy pipeline", mode="text", where="hub") == 1
    cap = capsys.readouterr()
    assert cap.err.splitlines()[-1].startswith("error: hub search failed: cannot connect")
    assert "local first" not in cap.out


def test_hub_flag_with_hub_locked_is_a_clear_error(hub, local_index, capsys):
    hub.mode = "locked"
    assert search.run("deploy pipeline", where="hub") == 1
    assert "error: hub search failed: hub is locked" in capsys.readouterr().err


def test_local_flag_never_calls_the_http_hub(hub, local_index, capsys):
    search.run("deploy pipeline", mode="text", where="local")
    assert hub.requests == []


def test_stale_index_answer_is_read_with_a_note(hub, capsys):
    hub.mode = "stale"
    hub.search_rows = _hub_rows()
    assert search.run("deploy pipeline", as_json=True) == 0
    cap = capsys.readouterr()
    assert len(json.loads(cap.out)) == 2
    assert "still indexing" in cap.err


# --- filters --------------------------------------------------------------------

def test_contract_filters_travel_in_the_body(hub, capsys):
    hub.search_rows = _hub_rows()
    search.run("deploy pipeline", machine="server", agent="hermes", cwd="/srv",
               where="hub")
    assert hub.bodies("/v1/search") == [{"query": "deploy pipeline", "k": 8,
                                         "machine": "server", "agent": "hermes",
                                         "project": "/srv"}]


def test_agent_list_is_asked_one_agent_at_a_time(hub, capsys):
    hub.search_rows = _hub_rows()
    search.run("deploy pipeline", agent="hermes,codex", where="hub", as_json=True)
    assert sorted(b["agent"] for b in hub.bodies("/v1/search")) == ["codex", "hermes"]
    assert len(_json_out(capsys)) == 2


def test_other_filters_are_applied_to_the_returned_rows(hub, capsys):
    sub = hub_hit("hub subagent deploy pipeline notes")
    sub.update(agent_id="agent-1234", sidechain=True)
    short = hub_hit("deploy")
    user = hub_hit("hub user deploy pipeline notes")
    user["role"] = "user"
    other_machine = hub_hit("hub laptop deploy pipeline notes", machine="laptop")
    old = hub_hit("hub old deploy pipeline notes", ts="2024-01-01T00:00:00Z")
    codex = hub_hit("hub codex deploy pipeline notes")
    codex["agent"] = "codex"
    hub.search_rows = [sub, short, user, other_machine, old, codex,
                       hub_hit("hub kept deploy pipeline notes")]
    window, _ = search.time_options(since="2025-06-01")
    search.run("deploy pipeline", where="hub", as_json=True, k=5,
               roles=["assistant"], exclude_agent=["codex"], subagents="exclude",
               min_chars=10, exclude_machine=["laptop"], window=window)
    assert [r["text"] for r in _json_out(capsys)] == ["hub kept deploy pipeline notes"]
    # Narrowing here, so the hub is asked for all it will give.
    assert hub.bodies("/v1/search")[0]["k"] == 20


def test_mode_and_large_k_are_reported_not_silently_dropped(hub, capsys):
    hub.search_rows = _hub_rows()
    search.run("deploy pipeline", where="hub", mode="text", k=50)
    err = capsys.readouterr().err
    assert "hybrid mode; --mode text" in err
    assert "at most 20" in err
    assert hub.bodies("/v1/search")[0]["k"] == 20


def test_tenant_is_refused_for_the_http_hub(hub, capsys):
    assert search.run("x", tenant="kim") == 1
    assert show.run("x", tenant="kim") == 1
    assert hub.requests == []
    assert "not supported by the http hub" in capsys.readouterr().err


# --- show -------------------------------------------------------------------------

def _session(uid: str, n: int = 5):
    return [{"agent": "hermes", "file": "db:/x#messages", "session_id": "h1",
             "session_uid": uid, "cwd": "/srv",
             "timestamp": f"2026-01-0{i + 1}T00:00:00Z", "role": "user",
             "text": f"turn {i}", "machine": "server", "agent_id": None,
             "agent_type": None, "sidechain": False} for i in range(n)]


def test_show_by_session_id_over_http(hub, local_index, capsys):
    uid = str(uuid.uuid4())
    hub.sessions["h1"] = _session(uid)
    assert show.run("h1", as_json=True) == 0
    assert [r["text"] for r in _json_out(capsys)] == [f"turn {i}" for i in range(5)]
    assert hub.bodies("/v1/show") == [{"session_id": "h1"}]


def test_show_by_session_uid_over_http_with_window(hub, local_index, capsys):
    uid = str(uuid.uuid4())
    hub.sessions[uid] = _session(uid)
    assert show.run(uid, limit=2, around="2026-01-02") == 0
    out = capsys.readouterr().out
    assert "turn 1" in out and "turn 4" not in out
    assert "machine=server" in out
    assert hub.bodies("/v1/show") == [{"session_uid": uid}]


def test_show_prefers_local_then_http(hub, local_index, capsys):
    assert show.run("l1") == 0
    assert hub.requests == []


def test_show_hub_flag_with_hub_down_is_a_clear_error(hub, local_index, monkeypatch,
                                                      capsys):
    monkeypatch.setenv("AGENT_HISTORY_HUB_URL", f"http://127.0.0.1:{_free_port()}")
    assert show.run("h1", where="hub") == 1
    assert "error: hub show failed: cannot connect" in capsys.readouterr().err


def test_show_locked_hub_is_a_clear_error(hub, capsys):
    hub.mode = "locked"
    assert show.run("h1") == 1
    assert "hub is locked" in capsys.readouterr().err


# --- the token and the query stay out of argv, URLs and logs --------------------

def test_token_and_query_travel_only_where_they_should(hub, local_index, monkeypatch,
                                                       capsys, ssh):
    query = "secret-ish query 'x' $(id)"
    hub.search_rows = _hub_rows()
    assert cli.main(["search", "--mode", "text", query]) == 0
    hub.mode = "refused"
    cli.main(["search", "--mode", "text", query])
    cli.main(["show", "--hub", "h1"])
    cap = capsys.readouterr()
    assert ssh == [], "no subprocess, so nothing reaches argv"
    for req in hub.requests:
        assert req["path"] in ("/v1/search", "/v1/show")
        assert req["headers"]["Authorization"] == f"Bearer {READ_TOKEN}"
        assert req["host_values"] == [hub.host_header]
        assert "Origin" not in req["headers"]
        assert READ_TOKEN.encode() not in req["body"]
        assert INGEST_TOKEN not in json.dumps(req["headers"])
        assert not any(query in v for v in req["headers"].values())
    assert json.loads(hub.requests[0]["body"])["query"] == query
    for text in (cap.out, cap.err):
        assert READ_TOKEN not in text and INGEST_TOKEN not in text


def test_loose_read_token_file_fails_open_without_printing_it(
        hub, local_index, tmp_path, capsys):
    _token_file(tmp_path / "read.token", READ_TOKEN, mode=0o644)
    assert search.run("deploy pipeline", mode="text") == 0
    cap = capsys.readouterr()
    assert "local first" in cap.out
    assert "chmod 600" in _one_warning(cap.err)
    assert READ_TOKEN not in cap.err
    assert hub.requests == []


def test_plain_http_to_a_non_loopback_host_is_refused(hub, local_index, monkeypatch,
                                                      capsys):
    monkeypatch.setenv("AGENT_HISTORY_HUB_URL", "http://hub.example.invalid:8080")
    assert search.run("deploy pipeline", mode="text") == 0
    assert "only a loopback IP" in _one_warning(capsys.readouterr().err)


def test_read_settings_are_read_from_env(monkeypatch):
    monkeypatch.setenv("AGENT_HISTORY_HUB_URL", "http://127.0.0.1:8770")
    monkeypatch.setenv("AGENT_HISTORY_HUB_READ_TOKEN_FILE", "/r.token")
    monkeypatch.setenv("AGENT_HISTORY_HUB_HOST", "127.0.0.1:8770")
    assert config.read_hub() == config.ReadHub("http://127.0.0.1:8770", "/r.token",
                                               "127.0.0.1:8770")
