"""t3-find: T3 thread mapping, keyword match, fusion, and the CLI loop.

Every store here is a fixture under tmp_path (conftest pins
AGENT_HISTORY_T3_DBS there); no test reads the real ~/.t3.
"""
from __future__ import annotations

import json
import sqlite3

import pytest

from agent_history import cli, t3find

T3_ORIGIN = "db:/home/me/.t3/userdata/statev2.sqlite#t3code:antigravity"


def make_store(tmp_path):
    path = tmp_path / "t3/statev2.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript("""
    CREATE TABLE projection_projects (project_id TEXT PRIMARY KEY, title TEXT,
        workspace_root TEXT, scripts_json TEXT);
    CREATE TABLE orchestration_v2_projection_threads (thread_id TEXT PRIMARY KEY,
        project_id TEXT, title TEXT, default_provider TEXT, created_at TEXT,
        updated_at TEXT, archived_at TEXT, deleted_at TEXT, payload_json TEXT,
        provider_instance_id TEXT);
    CREATE TABLE orchestration_v2_projection_provider_threads (
        provider_thread_id TEXT PRIMARY KEY, thread_id TEXT, driver TEXT,
        provider_instance_id TEXT, payload_json TEXT);
    CREATE TABLE provider_session_runtime (thread_id TEXT PRIMARY KEY,
        provider_name TEXT, resume_cursor_json TEXT, runtime_payload_json TEXT);
    CREATE TABLE orchestration_v2_projection_messages (message_id TEXT PRIMARY KEY,
        thread_id TEXT, role TEXT, streaming INTEGER, created_at TEXT,
        updated_at TEXT, payload_json TEXT);
    CREATE TABLE auth_sessions (token TEXT);
    """)
    db.execute("INSERT INTO projection_projects VALUES "
               "('p1','agent-history','/home/me/repos/agent-history','{}')")
    db.execute("INSERT INTO auth_sessions VALUES ('SECRET-SESSION-TOKEN')")
    db.commit()
    return db, path


def add_thread(db, tid, title, *, updated="2026-12-01T10:00:00.000Z",
               native=None, resume=None, deleted=None):
    db.execute("INSERT INTO orchestration_v2_projection_threads VALUES "
               "(?,?,?,?,?,?,?,?,?,?)",
               (tid, "p1", title, "claudeAgent", updated, updated, None,
                deleted, "{}", "claudeAgent_x"))
    payload = {"driver": "claudeAgent"}
    if native:
        payload["nativeThreadRef"] = {"driver": "claudeAgent", "nativeId": native}
    db.execute("INSERT INTO orchestration_v2_projection_provider_threads "
               "VALUES (?,?,?,?,?)", ("pt-" + tid, tid, "claudeAgent",
                                      "claudeAgent_x", json.dumps(payload)))
    if resume:
        db.execute("INSERT INTO provider_session_runtime VALUES (?,?,?,?)",
                   (tid, "claudeAgent",
                    json.dumps({"threadId": tid, "resume": resume}), "{}"))
    db.commit()


_n = [0]


def add_msg(db, tid, role, text, *, ts="2026-12-01T10:00:00.000Z", streaming=0):
    _n[0] += 1
    db.execute("INSERT INTO orchestration_v2_projection_messages VALUES "
               "(?,?,?,?,?,?,?)",
               (f"m{_n[0]}", tid, role, streaming, ts, ts,
                json.dumps({"id": f"m{_n[0]}", "role": role, "text": text})))
    db.commit()


def hit(session, *, agent="claude-code", file=None, machine="testbox",
        ts="2026-12-01T09:00:00Z", text="some chunk text", **extra):
    return {"agent": agent, "file": file or f"/home/me/.claude/projects/x/{session}.jsonl",
            "session_id": session, "session_uid": None, "cwd": "/home/me/repos",
            "timestamp": ts, "role": "assistant", "text": text, "machine": machine,
            "profile": "claude", "score": 0.03, "distance": None, **extra}


# ---------------------------------------------------------------- store

def test_load_store_maps_resume_and_native_ids(isolated_env):
    db, path = make_store(isolated_env)
    add_thread(db, "t-native", "Native", native="sess-native")
    add_thread(db, "t-resume", "Resume", resume="sess-resume")
    add_thread(db, "t-gone", "Deleted", native="sess-gone", deleted="2026-12-02")
    t3, _ = t3find.read_t3("anything")
    assert t3.sessions["sess-native"] == "t-native"
    assert t3.sessions["sess-resume"] == "t-resume"
    assert set(t3.threads) == {"t-native", "t-resume"}
    info = t3.threads["t-native"]
    assert info["project"] == "agent-history"
    assert info["cwd"] == "/home/me/repos/agent-history"


def test_t3_store_is_opened_read_only(isolated_env, monkeypatch):
    db, path = make_store(isolated_env)
    add_thread(db, "t-a", "Worktree root decision")
    db.close()
    before = path.read_bytes()
    t3find.read_t3("worktree root")
    assert path.read_bytes() == before


def test_missing_store_is_quiet(isolated_env):
    t3, found = t3find.read_t3("worktree root")
    assert t3.threads == {} and found == []


def test_broken_store_is_quiet(isolated_env):
    p = isolated_env / "t3/statev2.sqlite"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"not a database")
    t3, found = t3find.read_t3("worktree root")
    assert found == []


# ---------------------------------------------------------------- keyword

def test_keyword_ranks_title_then_phrase_then_terms(isolated_env):
    db, _ = make_store(isolated_env)
    add_thread(db, "t-terms", "Misc")
    add_msg(db, "t-terms", "user", "the root of the worktree problem")
    add_thread(db, "t-phrase", "Other")
    add_msg(db, "t-phrase", "assistant", "We set the worktree root to ~/worktrees")
    add_thread(db, "t-title", "Worktree root for jobs")
    add_thread(db, "t-none", "Unrelated")
    add_msg(db, "t-none", "user", "nothing to see here at all")
    _, found = t3find.read_t3("Worktree Root")
    assert [f["thread_id"] for f in found] == ["t-title", "t-phrase", "t-terms"]
    assert "worktree root" in found[1]["snippet"].lower()


def test_keyword_ignores_json_keys_streaming_and_deleted(isolated_env):
    db, _ = make_store(isolated_env)
    add_thread(db, "t-a", "A")
    add_msg(db, "t-a", "user", "only the word role appears")  # "id" is a JSON key
    add_msg(db, "t-a", "assistant", "half written id text", streaming=1)
    add_thread(db, "t-del", "Deleted", deleted="2026-12-02")
    add_msg(db, "t-del", "user", "id and role in a deleted thread")
    _, found = t3find.read_t3("id")
    assert found == []


def test_keyword_never_reads_other_tables(isolated_env):
    db, _ = make_store(isolated_env)
    add_thread(db, "t-a", "SECRET thread")
    _, found = t3find.read_t3("SECRET")
    assert all("SESSION-TOKEN" not in json.dumps(f) for f in found)


def test_like_wildcards_are_literal(isolated_env):
    db, _ = make_store(isolated_env)
    add_thread(db, "t-a", "A")
    add_msg(db, "t-a", "user", "plain words only, long enough")
    _, found = t3find.read_t3("%")
    assert found == []


# ---------------------------------------------------------------- mapping

def test_thread_of_maps_claude_sessions_and_t3_adapter_hits():
    t3 = t3find.T3Store(threads={"t-1": {}}, sessions={"sess-1": "t-1"})
    assert t3find.thread_of(hit("sess-1"), t3) == "t-1"
    assert t3find.thread_of(hit("t-agy", agent="antigravity", file=T3_ORIGIN),
                            t3) == "t-agy"
    assert t3find.thread_of(hit("sess-other"), t3) is None
    # A db origin that is not T3's is not a thread.
    assert t3find.thread_of(hit("x", file="db:/opencode.db#opencode:x"), t3) is None


# ---------------------------------------------------------------- fusion

def _t3(threads=None, sessions=None):
    threads = threads or {}
    return t3find.T3Store(
        threads={tid: {"thread_id": tid, "title": title, "project": "proj",
                       "cwd": "/w", "last_activity": "2026-12-01T00:00:00Z",
                       "archived": False} for tid, title in threads.items()},
        sessions=sessions or {})


def test_fuse_collapses_to_one_row_per_thread_and_session():
    t3 = _t3({"t-1": "Thread one"}, {"sess-1": "t-1"})
    semantic = [hit("sess-1", text="first"), hit("sess-1", text="second"),
                hit("sess-2"), hit("sess-2"), hit("sess-3")]
    rows = t3find.fuse(semantic, [], t3)
    assert [r["kind"] for r in rows] == ["t3", "other", "other"]
    assert rows[0]["snippet"] == "first"
    assert [r.get("session_id") for r in rows[1:]] == ["sess-2", "sess-3"]
    # Collapsing happens before ranking: sess-3 is rank 2, not rank 4.
    assert rows[2]["score"] == round(1 / 62, 5)


def test_fuse_adds_scores_of_a_thread_found_both_ways():
    t3 = _t3({"t-1": "One", "t-2": "Two"}, {"sess-1": "t-1"})
    semantic = [hit("sess-x"), hit("sess-1")]
    keyword = [{"thread_id": "t-1", "snippet": "keyword excerpt"},
               {"thread_id": "t-2", "snippet": "other excerpt"}]
    rows = t3find.fuse(semantic, keyword, t3)
    assert rows[0]["thread_id"] == "t-1"
    assert rows[0]["sources"] == ["semantic", "keyword"]
    assert rows[0]["score"] == round(1 / 61 + 1 / 60, 5)
    assert rows[0]["snippet"] == "keyword excerpt"


def test_fuse_skips_facts_and_keeps_tenants_apart():
    t3 = _t3()
    semantic = [{**hit("f"), "role": "fact"},
                hit("sess-1", tenant="a"), hit("sess-1", tenant="b")]
    rows = t3find.fuse(semantic, [], t3)
    assert [r["tenant"] for r in rows] == ["a", "b"]


def test_other_rows_carry_the_show_command():
    rows = t3find.fuse([hit("sess-9", ts="2026-12-01T09:00:00Z", tenant="dennis")],
                       [], _t3())
    assert rows[0]["open"] == ("agent-history show sess-9 --around "
                               "2026-12-01T09:00:00Z --tenant dennis")


def test_t3_rows_carry_the_thread_command(monkeypatch):
    monkeypatch.setattr(t3find, "_T3", "t3")
    rows = t3find.fuse([], [{"thread_id": "t-1", "snippet": "s"}], _t3({"t-1": "One"}))
    assert rows[0]["open"] == "t3 thread show t-1"
    assert rows[0]["title"] == "One" and rows[0]["project"] == "proj"


# ---------------------------------------------------------------- command

@pytest.fixture
def no_history(monkeypatch):
    """History search stand-in: returns `semantic` for every query."""
    state = {"semantic": [], "queries": []}

    def fake(query, *, k, where):
        state["queries"].append(query)
        return state["semantic"]

    monkeypatch.setattr(t3find, "semantic_hits", fake)
    monkeypatch.setattr(t3find, "_T3", "t3")
    return state


def test_json_output_groups_both_kinds(isolated_env, no_history, capsys):
    db, _ = make_store(isolated_env)
    add_thread(db, "t-1", "Worktree root decision", native="sess-1")
    no_history["semantic"] = [hit("sess-1"), hit("sess-elsewhere", machine="MSI")]
    assert cli.main(["t3-find", "worktree", "root", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["query"] == "worktree root"
    assert [r["thread_id"] for r in out["t3_threads"]] == ["t-1"]
    assert out["t3_threads"][0]["sources"] == ["semantic", "keyword"]
    assert [r["machine"] for r in out["other_history"]] == ["MSI"]


def test_text_output_shows_groups_and_open_lines(isolated_env, no_history, capsys):
    db, _ = make_store(isolated_env)
    add_thread(db, "t-1", "Worktree root decision")
    no_history["semantic"] = [hit("sess-elsewhere", machine="MSI")]
    assert cli.main(["t3-find", "worktree root"]) == 0
    out = capsys.readouterr().out
    assert "T3 threads (1)" in out and "Other history (1)" in out
    assert "open: t3 thread show t-1" in out
    assert "open: agent-history show sess-elsewhere --around" in out


def test_prompt_loops_until_empty_line(isolated_env, no_history, capsys):
    answers = iter(["first", "second", ""])
    assert t3find.run(None, ask=lambda _prompt: next(answers)) == 0
    assert no_history["queries"] == ["first", "second"]


def test_prompt_exits_on_end_of_input(isolated_env, no_history):
    def ask(_prompt):
        raise EOFError
    assert t3find.run("", ask=ask) == 0
    assert no_history["queries"] == []


def test_history_search_failure_still_returns_t3_threads(isolated_env, monkeypatch,
                                                         capsys):
    from agent_history import store
    db, _ = make_store(isolated_env)
    add_thread(db, "t-1", "Worktree root decision")

    def broken(*_a, **_k):
        raise store.StoreError("no index yet")

    monkeypatch.setattr(t3find.search, "search_rows", broken)
    result = t3find.find("worktree root")
    assert [r["thread_id"] for r in result["t3_threads"]] == ["t-1"]
    assert "history search unavailable" in capsys.readouterr().err
