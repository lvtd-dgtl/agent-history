"""`eval` (retrieval metrics), `mcp token rotate`, and `purge --tenant`."""
from __future__ import annotations

import hashlib
import json

import pytest

from agent_history import cli, config, embed, evaluate, mcp_auth, store

needs_vec = pytest.mark.skipif(not store.extensions_supported(),
                               reason="this Python cannot load SQLite extensions")


def put(db, text, *, session, ts="2026-06-01T00:00:00Z", agent="claude-code"):
    store.insert_chunk(
        db, agent=agent, origin=f"/t/{session}.jsonl", session_id=session,
        cwd="/w", timestamp=ts, role="assistant", text=text,
        content_hash=hashlib.sha256(text.encode()).hexdigest(),
        vector=embed.embed(text))
    db.commit()


@pytest.fixture
def indexed(fake_embed):
    db, _ = store.open_for_write()
    put(db, "we split the auth middleware because session refresh runs first",
        session="auth")
    put(db, "the resolver failed with os error 11001 on the windows box",
        session="resolver")
    put(db, "kitchen renovation budget spreadsheet numbers", session="kitchen")
    db.close()


def write(tmp_path, lines):
    path = tmp_path / "queries.jsonl"
    path.write_text("\n".join(lines) + "\n")
    return str(path)


# --- eval -------------------------------------------------------------------------

def test_metrics_from_ranks():
    assert evaluate.score([1, 2, None, 4], k=3) == {
        "queries": 4, "hit_at_1": 0.25, "recall_at_k": 0.5, "mrr": round((1 + 0.5) / 4, 4)}
    assert evaluate.score([], k=3)["recall_at_k"] == 0.0


def test_expectations_match_on_every_given_field():
    hit = {"text": "Session Refresh runs first", "session_id": "s1", "session_uid": "u1",
           "agent": "codex", "file": "/home/x/.codex/sessions/a.jsonl"}
    assert evaluate.matches(hit, {"text": "session refresh"})
    assert evaluate.matches(hit, {"session": "u1", "agent": "codex"})
    assert evaluate.matches(hit, {"file": "sessions/a.jsonl"})
    assert not evaluate.matches(hit, {"session": "s1", "agent": "claude-code"})
    assert evaluate.first_rank([{"text": "no"}, hit], [{"text": "nope"}, {"session": "s1"}]) == 2


@pytest.mark.parametrize("line, why", [
    ("not json", "not JSON"),
    ('{"expect": "x"}', "query"),
    ('{"query": "q"}', "expect"),
    ('{"query": "q", "expect": {"colour": "red"}}', "expect"),
    ('{"query": "q", "expect": "x", "since": "whenever"}', "not a date"),
])
def test_a_bad_queries_file_is_refused(tmp_path, line, why):
    with pytest.raises(evaluate.EvalError, match=why):
        evaluate.load(write(tmp_path, [line]))


def test_comments_and_blank_lines_are_skipped(tmp_path):
    queries = evaluate.load(write(tmp_path, ["# a comment", "", '{"query": "q", "expect": "x"}']))
    assert len(queries) == 1 and queries[0]["line"] == 3


@needs_vec
def test_eval_scores_the_real_search(indexed, tmp_path, capsys):
    path = write(tmp_path, [
        '{"query": "why did we split the auth middleware", "expect": "session refresh"}',
        '{"query": "os error 11001", "expect": {"session": "resolver"}}',
        '{"query": "something never discussed anywhere", "expect": "zebra migration"}',
    ])
    assert cli.main(["eval", path, "--mode", "text", "-k", "3", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    (result,) = report["results"]
    assert report["queries"] == 3 and report["chunks"] == 3
    assert result["ranks"][:2] == [1, 1] and result["ranks"][2] is None
    assert result["recall_at_k"] == pytest.approx(2 / 3, abs=1e-3)
    assert result["hit_at_1"] == pytest.approx(2 / 3, abs=1e-3)

    assert cli.main(["eval", path, "--mode", "all", "--recency", "30d", "--details"]) == 0
    out = capsys.readouterr().out
    for label in ("hybrid", "vector", "text", "text+rec30d"):
        assert label in out
    assert "recall@10" in out and "line   3" in out


def test_eval_without_an_index_says_so(tmp_path, capsys):
    path = write(tmp_path, ['{"query": "q", "expect": "x"}'])
    assert cli.main(["eval", path]) == 1
    assert "error" in capsys.readouterr().err


# --- token rotation -----------------------------------------------------------------

def test_rotate_replaces_the_secret_and_keeps_the_identity(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AGENT_HISTORY_MCP_TOKENS", str(tmp_path / "tokens.json"))
    old = mcp_auth.add_token("router-read", ["read"], "kim")
    (entry,) = mcp_auth.list_tokens()
    assert entry["created"] and entry["age_days"] == 0 and entry["rotated"] is None

    assert cli.main(["mcp", "token", "rotate", "router-read"]) == 0
    cap = capsys.readouterr()
    new = cap.out.strip()
    assert new and new != old and "shown only this once" in cap.err

    tokens = mcp_auth.TokenStore()
    assert tokens.authenticate(old) is None, "the old secret stops working"
    who = tokens.authenticate(new)
    assert who.name == "router-read" and who.scopes == {"read"} and who.tenant == "kim"
    (entry,) = mcp_auth.list_tokens()
    assert entry["rotated"] and entry["age_days"] == 0
    assert "sha256" not in entry

    assert cli.main(["mcp", "token", "rotate", "nobody"]) == 1
    capsys.readouterr()


def test_tokens_from_before_dates_have_no_age(tmp_path, monkeypatch):
    path = tmp_path / "tokens.json"
    monkeypatch.setenv("AGENT_HISTORY_MCP_TOKENS", str(path))
    mcp_auth.add_token("legacy", ["read"], None)
    raw = json.loads(path.read_text())
    raw["tokens"][0].pop("created")
    path.write_text(json.dumps(raw))
    path.chmod(0o600)
    assert mcp_auth.list_tokens()[0]["age_days"] is None


# --- purge --tenant -------------------------------------------------------------------

@needs_vec
def test_purge_reaches_one_tenant_only(tmp_path, monkeypatch, fake_embed, capsys):
    monkeypatch.setenv("AGENT_HISTORY_TENANTS", str(tmp_path / "tenants"))
    for tenant in ("kim", "globex"):
        with config.tenant_home(tenant):
            db, _ = store.open_for_write()
            put(db, f"{tenant} private plan number one", session=f"{tenant}-1")
            db.close()

    assert cli.main(["purge", "--tenant", "kim", "--all"]) == 0
    assert "would delete 1" in capsys.readouterr().out
    assert cli.main(["purge", "--tenant", "kim", "--all", "--yes"]) == 0
    assert "tenant: kim" in capsys.readouterr().out
    with config.tenant_home("kim"):
        assert store.stats(store.open_for_read(check_model=False))["total"] == 0
    with config.tenant_home("globex"):
        assert store.stats(store.open_for_read(check_model=False))["total"] == 1

    assert cli.main(["purge", "--tenant", "../etc", "--all"]) == 1
    assert cli.main(["purge", "--tenant", "nobody", "--all"]) == 1
    capsys.readouterr()


@needs_vec
def test_eval_scores_transcripts_not_facts(indexed, tmp_path, capsys):
    from agent_history import facts

    facts.save(facts.build("auth middleware", "split reason", "a curated answer"))
    path = write(tmp_path, ['{"query": "why did we split the auth middleware", '
                            '"expect": "session refresh"}'])
    assert cli.main(["eval", path, "--mode", "text", "--json"]) == 0
    (result,) = json.loads(capsys.readouterr().out)["results"]
    assert result["ranks"] == [1], "a matching fact must not push the answer down"


def test_token_edits_wait_for_each_other(tmp_path, monkeypatch):
    import threading

    path = tmp_path / "tokens.json"
    monkeypatch.setenv("AGENT_HISTORY_MCP_TOKENS", str(path))
    errors = []

    def add(n):
        try:
            mcp_auth.add_token(f"t{n}", ["read"], "kim")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=add, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert sorted(t["name"] for t in mcp_auth.list_tokens()) == [f"t{n}" for n in range(8)]


def test_a_held_token_lock_refuses_instead_of_racing(tmp_path, monkeypatch):
    from agent_history import trigger

    path = tmp_path / "tokens.json"
    monkeypatch.setenv("AGENT_HISTORY_MCP_TOKENS", str(path))
    mcp_auth.add_token("router-read", ["read"], "kim")
    before = path.read_text()
    monkeypatch.setattr(mcp_auth, "EDIT_LOCK_TIMEOUT", 0.3)
    with trigger._exclusive(path.with_name(f".{path.name}.lock")) as held:
        assert held
        with pytest.raises(mcp_auth.TokenConfigError, match="another token command"):
            mcp_auth.rotate_token("router-read")
    assert path.read_text() == before, "nothing was written while the lock was held"
    assert mcp_auth.rotate_token("router-read")


# --- eval: expected sessions resolve through aliases ---------------------------------

SUFFIX = "01AbCdEfGhJkLmNpQrStUvWx"


@pytest.fixture
def aliased(fake_embed):
    """An index where search reports canonical uids that the queries file may
    name some other way: a merged-away session, an export alias, a remote-control
    bridge id, a fork (a different conversation) and an ambiguous memory id."""
    from agent_history import sessions

    db, _ = store.open_for_write()
    put(db, "the early half of the teleport conversation about the cache warmer",
        session="early", ts="2026-01-01T00:00:00Z")
    put(db, "the teleported copy settled the zebra crossing migration plan",
        session="late", ts="2026-02-01T00:00:00Z")
    put(db, "the parent session chose the lighthouse deploy window",
        session="parent")
    put(db, "the forked child picked the walrus rollback strategy",
        session="child")
    for project, text in (("a", "alpha durable memory names the ferret budget"),
                          ("b", "beta durable memory names the otter budget")):
        store.insert_chunk(
            db, agent="claude-code", origin=f"/p/{project}/memory/MEMORY.md",
            session_id="memory:MEMORY", cwd="/w", timestamp="2026-06-01T00:00:00Z",
            role="assistant", text=text,
            content_hash=hashlib.sha256(text.encode()).hexdigest(),
            vector=embed.embed(text))
    uid = {sid: sessions.resolve_session(db, sid)
           for sid in ("early", "late", "parent", "child")}
    assert sessions.merge(db, uid["late"], uid["early"]) == uid["early"]
    sessions.link_alias(db, uid["early"], "export", "claude-ai-export-1")
    sessions.link_bridge(db, uid["early"], f"cse_{SUFFIX}")
    sessions.link_fork(db, uid["child"], uid["parent"])
    db.commit()
    db.close()
    return uid


def ranks_for(tmp_path, capsys, lines):
    path = write(tmp_path, lines)
    assert cli.main(["eval", path, "--mode", "text", "-k", "3", "--json"]) == 0
    (result,) = json.loads(capsys.readouterr().out)["results"]
    return result["ranks"]


@needs_vec
@pytest.mark.parametrize("name", [
    "late-uid",           # the merged-away uid of the session that holds the answer
    "early",              # the raw source id of the session it was merged into
    "early-uid",          # the canonical uid itself (always worked)
    "claude-ai-export-1",  # an export alias
    f"session_{SUFFIX}",  # either half of a remote-control bridge pair
    f"cse_{SUFFIX}",
])
def test_an_expected_session_matches_under_any_of_its_names(aliased, tmp_path,
                                                            capsys, name):
    session = {"late-uid": aliased["late"], "early-uid": aliased["early"]}.get(name, name)
    ranks = ranks_for(tmp_path, capsys, [json.dumps(
        {"query": "zebra crossing migration", "expect": {"session": session}})])
    assert ranks == [1]


@needs_vec
def test_a_fork_is_not_its_parent(aliased, tmp_path, capsys):
    # A fork is a different conversation: naming one never credits the other.
    ranks = ranks_for(tmp_path, capsys, [
        json.dumps({"query": "walrus rollback strategy",
                    "expect": {"session": aliased["parent"]}}),
        json.dumps({"query": "lighthouse deploy window",
                    "expect": {"session": "child"}}),
        json.dumps({"query": "walrus rollback strategy",
                    "expect": {"session": "child"}}),
    ])
    assert ranks == [None, None, 1]


@needs_vec
def test_an_unresolvable_session_still_matches_literally(aliased, tmp_path, capsys):
    # memory:MEMORY names two sessions, so it resolves to neither; the raw id
    # on the hit still counts, as it always did.
    ranks = ranks_for(tmp_path, capsys, [
        json.dumps({"query": "ferret budget", "expect": {"session": "memory:MEMORY"}}),
        json.dumps({"query": "ferret budget", "expect": {"session": "never-indexed"}}),
    ])
    assert ranks == [1, None]


def test_matches_compares_canonical_uids_when_given():
    hit = {"text": "t", "session_id": "late", "session_uid": "U-early"}
    canon = {"export-1": "U-early", "other": "U-other"}
    assert not evaluate.matches(hit, {"session": "export-1"})
    assert evaluate.matches(hit, {"session": "export-1"}, canon)
    assert not evaluate.matches(hit, {"session": "other"}, canon)
    assert evaluate.matches(hit, {"session": "late"}, canon)  # literal still counts
    assert evaluate.first_rank([{"text": "x"}, hit], [{"session": "export-1"}], canon) == 2
