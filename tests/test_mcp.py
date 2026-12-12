"""`agent-history mcp`: tools over the MCP protocol, auth, tenancy, caps.

Every protocol test goes through the SDK's own client against the real ASGI
app (bearer front door included) in-process: no sockets, no Ollama, and no
index outside tmp_path.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat

import anyio
import pytest

pytest.importorskip("mcp")

import httpx2  # noqa: E402  (a dependency of the mcp SDK)
from mcp import Client  # noqa: E402
from mcp.client.streamable_http import streamable_http_client  # noqa: E402

from agent_history import (cli, config, embed, index, mcp_auth,  # noqa: E402
                           mcp_server, store)

pytestmark = pytest.mark.skipif(
    not store.extensions_supported(),
    reason="this Python cannot load SQLite extensions",
)

GH = "".join(["gh", "p_", "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"])
BASE = "http://127.0.0.1:8765"


def put(db, text, *, session, machine="pc", cwd="/work/alpha",
        timestamp="2026-01-01T00:00:00Z", role="user", agent="claude-code",
        origin=None):
    store.insert_chunk(
        db, agent=agent, origin=origin or f"/home/someone/{session}.jsonl",
        session_id=session, cwd=cwd, timestamp=timestamp, role=role, text=text,
        content_hash=hashlib.sha256(text.encode()).hexdigest(),
        vector=embed.embed(text), machine=machine)


@pytest.fixture
def hub(tmp_path, monkeypatch, fake_embed):
    """Two tenants with their own index, an inbox per tenant, and tokens."""
    monkeypatch.setenv("AGENT_HISTORY_TENANTS", str(tmp_path / "tenants"))
    inbox = tmp_path / "inbox"
    for tenant in ("kim", "globex"):
        (inbox / tenant).mkdir(parents=True)
    monkeypatch.setenv("AGENT_HISTORY_INBOX", str(inbox))
    monkeypatch.setenv("AGENT_HISTORY_MCP_TOKENS", str(tmp_path / "tokens.json"))

    with config.tenant_home("kim"):
        db, _ = store.open_for_write()
        put(db, "kim vault rotation plan, decided to rotate quarterly",
            session="sess-kim")
        put(db, "a follow-up on the vault rotation plan " + "x" * 3000,
            session="sess-kim", role="assistant",
            timestamp="2026-01-01T00:01:00Z")
        for n in range(30):
            put(db, f"filler chunk number {n} about deployment pipelines",
                session=f"sess-fill-{n}")
        db.commit()
        db.close()
    with config.tenant_home("globex"):
        db, _ = store.open_for_write()
        put(db, "globex client onboarding plan for bot1", session="sess-globex")
        db.commit()
        db.close()

    tokens = {
        "read": mcp_auth.add_token("kim-read", ["read"], "kim"),
        "write": mcp_auth.add_token("kim-write", ["write"], "kim",
                                    machine="claude-ai"),
        "globex": mcp_auth.add_token("globex-read", ["read"], "globex"),
    }
    return {"inbox": inbox, "tokens": tokens, "tmp": tmp_path}


def app_for(limiter=None):
    gate = mcp_server.Gate(mcp_auth.TokenStore(), limiter=limiter)
    return mcp_server.http_app(gate)


def session(app, token, *, mode="legacy"):
    """An SDK client over Streamable HTTP into ``app``. 'legacy' is the
    initialize handshake the MCP router (TypeScript SDK) performs."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    http = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app),
                              base_url=BASE, headers=headers)
    return http, Client(streamable_http_client(f"{BASE}/mcp", http_client=http),
                        mode=mode)


def run_calls(token, calls, *, app=None, mode="legacy"):
    """Open one client, run ``calls(client)``, return its result."""
    app = app or app_for()
    out = {}

    async def main():
        async with app.server.session_manager.run():
            http, client = session(app, token, mode=mode)
            async with http, client:
                out["value"] = await calls(client)

    anyio.run(main)
    return out["value"]


def text_of(result):
    return result.content[0].text


def data(result):
    assert not result.is_error, text_of(result)
    return json.loads(text_of(result))


# ------------------------------------------------------------------ listing

def test_tool_listing_follows_the_token_scope(hub):
    async def names(client):
        return {t.name: t for t in (await client.list_tools()).tools}

    read = run_calls(hub["tokens"]["read"], names)
    write = run_calls(hub["tokens"]["write"], names)
    assert set(read) == {"history_recall", "history_show", "history_fact_get"}
    assert set(write) == {"history_record", "history_note", "history_fact"}
    assert read["history_recall"].annotations.read_only_hint is True
    assert write["history_record"].annotations.read_only_hint is False
    assert write["history_record"].annotations.destructive_hint is False
    schema = read["history_recall"].input_schema
    assert schema["required"] == ["query"]
    assert set(schema["properties"]) == {"query", "k", "agent", "surface", "cwd",
                                         "machine", "mode", "sort", "notes",
                                         "since", "until", "recency", "role",
                                         "exclude_agent", "subagents", "min_chars",
                                         "per_session"}
    assert schema["properties"]["notes"]["default"] == "exclude"
    assert write["history_note"].annotations.destructive_hint is False


def test_no_tool_can_change_or_delete_history(hub):
    combined = mcp_auth.add_token("both", ["read", "write"], "kim")

    async def names(client):
        return {t.name for t in (await client.list_tools()).tools}

    # history_fact only ever adds a row (retiring a value is a row too).
    assert run_calls(combined, names) == {"history_recall", "history_show",
                                          "history_record", "history_note",
                                          "history_fact", "history_fact_get"}


def test_modern_protocol_clients_work_too(hub):
    async def names(client):
        return {t.name for t in (await client.list_tools()).tools}

    assert run_calls(hub["tokens"]["read"], names, mode="auto") == {
        "history_recall", "history_show", "history_fact_get"}


# ------------------------------------------------------------------- recall

def test_recall_returns_bounded_hits_without_paths(hub):
    async def call(client):
        return await client.call_tool("history_recall",
                                      {"query": "vault rotation plan", "mode": "text"})

    out = data(run_calls(hub["tokens"]["read"], call))
    assert out["count"] >= 1
    hit = out["results"][0]
    assert set(hit) == {"rank", "timestamp", "agent", "machine", "profile", "project",
                        "session_id", "session", "role", "score", "distance", "excerpt"}
    assert hit["session_id"] == "sess-kim" and hit["machine"] == "pc"
    assert hit["project"] == "/work/alpha"
    assert all(len(h["excerpt"]) <= mcp_server.EXCERPT_CHARS + 2
               for h in out["results"])
    # The origin (a file path on the machine that shipped it) is never sent.
    assert "/home/someone" not in json.dumps(out)


def test_recall_names_the_claude_profile_but_not_the_path(hub):
    """A second Claude account (CLAUDE_CONFIG_DIR=~/.claude-org) is told apart
    by profile name; the path it was read from still never leaves the hub."""
    with config.tenant_home("kim"):
        db, _ = store.open_for_write()
        put(db, "org account staging cutover checklist for the launch",
            session="sess-org",
            origin="/home/someone/.claude-org/projects/-work/sess-org.jsonl")
        db.commit()

    async def call(client):
        return await client.call_tool("history_recall",
                                      {"query": "staging cutover checklist", "mode": "text"})

    out = data(run_calls(hub["tokens"]["read"], call))
    hit = next(h for h in out["results"] if h["session_id"] == "sess-org")
    assert hit["profile"] == "claude-org"
    assert ".claude-org" not in json.dumps(out)


def test_recall_hybrid_uses_the_embedder(hub, fake_embed):
    async def call(client):
        return await client.call_tool("history_recall", {"query": "vault rotation"})

    out = data(run_calls(hub["tokens"]["read"], call))
    assert out["mode"] == "hybrid" and out["count"] >= 1
    assert "vault rotation" in fake_embed


def test_recall_caps_k(hub):
    async def call(client):
        return await client.call_tool("history_recall", {
            "query": "filler chunk deployment pipelines", "k": 500, "mode": "text"})

    out = data(run_calls(hub["tokens"]["read"], call))
    assert out["count"] == mcp_server.MAX_K


def test_recall_rejects_an_oversized_query(hub):
    async def call(client):
        return await client.call_tool("history_recall", {"query": "q" * 5000})

    result = run_calls(hub["tokens"]["read"], call)
    assert result.is_error and "longer than" in text_of(result)


def test_recall_filters_reach_search(hub):
    async def call(client):
        return await client.call_tool("history_recall", {
            "query": "vault rotation plan", "mode": "text", "surface": "codex"})

    assert data(run_calls(hub["tokens"]["read"], call))["count"] == 0


# --------------------------------------------------------------------- show

def test_show_reads_around_a_hit_and_caps_text(hub):
    async def call(client):
        return await client.call_tool("history_show", {"session": "sess-kim"})

    out = data(run_calls(hub["tokens"]["read"], call))
    assert out["session_id"] == "sess-kim"
    assert [m["role"] for m in out["messages"]] == ["user", "assistant"]
    assert all(len(m["text"]) <= mcp_server.SHOW_TEXT_CHARS + 2
               for m in out["messages"])
    assert "/home/someone" not in json.dumps(out)


def test_show_limit_is_capped(hub):
    with config.tenant_home("kim"):
        db = store.open_for_maintenance()
        for n in range(80):
            put(db, f"long session line {n}", session="sess-long",
                timestamp=f"2026-02-01T00:{n // 60:02d}:{n % 60:02d}Z")
        db.commit()
        db.close()

    async def call(client):
        return await client.call_tool("history_show",
                                      {"session": "sess-long", "limit": 1000})

    out = data(run_calls(hub["tokens"]["read"], call))
    assert len(out["messages"]) == mcp_server.MAX_SHOW_LIMIT


def test_show_unknown_session_is_an_error(hub):
    async def call(client):
        return await client.call_tool("history_show", {"session": "nope"})

    assert run_calls(hub["tokens"]["read"], call).is_error


def test_show_resolves_aliases_when_the_store_supports_it(hub, monkeypatch):
    monkeypatch.setattr(store, "resolve_session",
                        lambda db, any_id: "sess-kim" if any_id == "alias-1" else None,
                        raising=False)

    async def call(client):
        return await client.call_tool("history_show", {"session": "alias-1"})

    out = data(run_calls(hub["tokens"]["read"], call))
    assert out["messages"]


def test_session_uid_is_preferred_when_present():
    assert mcp_server._session_of({"session_uid": "u1", "session_id": "s1"}) == "u1"
    assert mcp_server._session_of({"session_id": "s1"}) == "s1"


# ------------------------------------------------------------------- record

RECORD = {
    "title": "Decided the hub MCP design",
    "summary": f"Agreed on scoped tokens. Pasted by mistake: {GH}",
    "decisions": ["two tokens: read and write", "loopback only"],
    "findings": ["the router holds one header per upstream"],
    "links": ["https://github.com/d3layd/agent-history/issues/28"],
    "chat_url": "https://claude.ai/chat/0b5e1d4c-1111-4222-8333-444455556666",
    "project": "agent-history",
}


def batches(hub, machine="claude-ai"):
    return sorted((hub["inbox"] / "kim" / machine).glob("*.jsonl"))


def record_files(hub, machine="claude-ai"):
    """history_record writes a note now (piece D), into the notes inbox."""
    return sorted((hub["inbox"] / "kim" / machine / "notes").glob("*.jsonl"))


def test_record_is_redacted_and_lands_in_the_inbox(hub):
    async def call(client):
        return await client.call_tool("history_record", RECORD)

    out = data(run_calls(hub["tokens"]["write"], call))
    assert out["record_id"].startswith("rec-")
    assert out["session"] == "claude-ai-chat-0b5e1d4c-1111-4222-8333-444455556666"
    assert out["redacted"] == {"github_token": 1}

    assert not batches(hub), "nothing goes to the transcript inbox any more"
    (path,) = record_files(hub)
    if os.name != "nt":  # Windows has no POSIX mode bits
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    raw = path.read_text()
    assert GH not in raw and "[REDACTED:github_token]" in raw
    from agent_history import notes
    note = notes.parse(raw)
    assert note["origin"] == "history_record"
    assert note["source"] == {"kind": "claude-ai", "url": RECORD["chat_url"]}
    assert note["record"]["session"] == out["session"]
    assert note["record"]["project"] == "agent-history"
    assert out["record_id"] in note["record"]["text"] and "two tokens" in note["record"]["text"]
    assert note["note_id"] == out["note_id"] == notes.record_note_id(out["record_id"])


def test_record_is_append_only(hub):
    async def call(client):
        first = await client.call_tool("history_record", RECORD)
        second = await client.call_tool("history_record", RECORD)
        return data(first), data(second)

    first, second = run_calls(hub["tokens"]["write"], call)
    assert first["record_id"] != second["record_id"]
    assert first["session"] == second["session"]  # one chat, one session
    paths = record_files(hub)
    assert len(paths) == 2
    before = {p: p.read_bytes() for p in paths}

    async def third(client):
        return await client.call_tool("history_record", {**RECORD, "title": "later"})

    data(run_calls(hub["tokens"]["write"], third))
    assert all(p.read_bytes() == b for p, b in before.items())
    assert len(record_files(hub)) == 3


def test_recorded_chats_are_indexed_like_shipped_records(hub, monkeypatch):
    """The record takes the same inbox → index path as `ship`, then is
    found by history_recall and readable with history_show."""
    async def write(client):
        return await client.call_tool("history_record", RECORD)

    written = data(run_calls(hub["tokens"]["write"], write))

    monkeypatch.setenv("AGENT_HISTORY_HUB", "1")
    monkeypatch.setenv("AGENT_HISTORY_INBOX", str(hub["inbox"] / "kim"))
    from agent_history import notes
    with config.tenant_home("kim"):
        assert index.run() == 0
        assert notes.index_inbox() == 0      # the hub unit runs both (trigger)
    monkeypatch.setenv("AGENT_HISTORY_INBOX", str(hub["inbox"]))
    assert not record_files(hub), "the notes indexer retires what it read"

    async def read(client):
        found = await client.call_tool("history_recall", {
            "query": "hub MCP design scoped tokens", "mode": "text",
            "surface": "claude-ai-chat"})
        shown = await client.call_tool("history_show",
                                       {"session": written["session"]})
        return data(found), data(shown)

    found, shown = run_calls(hub["tokens"]["read"], read)
    assert found["count"] >= 1
    hit = found["results"][0]
    assert hit["agent"] == "claude-ai-chat" and hit["machine"] == "claude-ai"
    assert hit["session_id"] == written["session"]
    assert GH not in json.dumps(found)
    assert shown["messages"][0]["role"] == "summary"


def test_record_validates_its_input(hub):
    async def call(client):
        return [
            await client.call_tool("history_record", {"title": "", "summary": "s"}),
            await client.call_tool("history_record", {"title": "t" * 500, "summary": "s"}),
            await client.call_tool("history_record", {
                "title": "t", "summary": "s", "decisions": ["d"] * 100}),
            await client.call_tool("history_record", {
                "title": "t", "summary": "s", "chat_url": "javascript:alert(1)"}),
        ]

    assert all(r.is_error for r in run_calls(hub["tokens"]["write"], call))
    assert not batches(hub)


def test_record_needs_the_tenant_inbox_to_exist(hub):
    (hub["inbox"] / "kim").rename(hub["inbox"] / "elsewhere")

    async def call(client):
        return await client.call_tool("history_record", RECORD)

    result = run_calls(hub["tokens"]["write"], call)
    assert result.is_error and "inbox" in text_of(result)
    assert not (hub["inbox"] / "kim").exists(), "a client must not create it"


# --------------------------------------------------------------------- auth

def post(app, headers):
    async def main():
        async with app.server.session_manager.run():
            async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app),
                                          base_url=BASE) as http:
                return await http.post("/mcp", headers=headers, json={
                    "jsonrpc": "2.0", "id": 1, "method": "tools/list"})

    return anyio.run(main)


@pytest.mark.parametrize("headers", [
    {},
    {"Authorization": "Bearer wrong-token-wrong-token-wrong-token"},
    {"Authorization": "Basic dXNlcjpwYXNz"},
    {"Authorization": "Bearer"},
])
def test_missing_or_wrong_tokens_are_rejected_before_mcp(hub, headers):
    response = post(app_for(), headers)
    assert response.status_code == 401
    assert response.json() == {"error": "unauthorized"}


def test_healthz_needs_no_token_and_says_nothing(hub):
    async def main():
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app_for()),
                                      base_url=BASE) as http:
            return await http.get("/healthz")

    response = anyio.run(main)
    assert response.status_code == 200 and response.text == "ok\n"


def test_read_token_cannot_record(hub):
    async def call(client):
        return await client.call_tool("history_record", RECORD)

    result = run_calls(hub["tokens"]["read"], call)
    assert result.is_error and "may not call" in text_of(result)
    assert not batches(hub)


def test_write_token_cannot_read(hub):
    async def call(client):
        return [await client.call_tool("history_recall", {"query": "vault"}),
                await client.call_tool("history_show", {"session": "sess-kim"})]

    results = run_calls(hub["tokens"]["write"], call)
    assert all(r.is_error and "may not call" in text_of(r) for r in results)
    assert all("vault" not in text_of(r) for r in results)


def test_revoked_token_stops_working_without_a_restart(hub):
    app = app_for()
    mcp_auth.revoke_token("kim-read")
    assert post(app, {"Authorization": f"Bearer {hub['tokens']['read']}"}).status_code == 401


# ------------------------------------------------------------------ tenancy

def test_tenants_are_isolated(hub):
    async def call(client):
        return [await client.call_tool("history_recall",
                                       {"query": "vault rotation", "mode": "text"}),
                await client.call_tool("history_show", {"session": "sess-kim"}),
                await client.call_tool("history_recall",
                                       {"query": "onboarding plan", "mode": "text"})]

    dennis_hit, dennis_show, own = run_calls(hub["tokens"]["globex"], call)
    assert data(dennis_hit)["count"] == 0
    assert dennis_show.is_error
    assert data(own)["results"][0]["session_id"] == "sess-globex"


def test_a_tenant_cannot_be_chosen_by_the_request(hub):
    async def call(client):
        return await client.call_tool("history_recall", {
            "query": "vault rotation", "mode": "text", "tenant": "kim"})

    result = run_calls(hub["tokens"]["globex"], call)
    assert result.is_error or data(result)["count"] == 0


# ------------------------------------------------------------------- limits

def test_rate_limit(hub):
    limiter = mcp_auth.RateLimiter({"read": 2, "write": 1})

    async def call(client):
        return [await client.call_tool("history_recall", {"query": "x", "mode": "text"})
                for _ in range(3)]

    results = run_calls(hub["tokens"]["read"], call, app=app_for(limiter))
    assert [r.is_error for r in results] == [False, False, True]
    assert "rate limit" in text_of(results[2])


def test_rate_limiter_window_slides():
    now = [0.0]
    limiter = mcp_auth.RateLimiter({"read": 1}, clock=lambda: now[0])
    assert limiter.allow("a", "read") and not limiter.allow("a", "read")
    assert limiter.allow("b", "read"), "limits are per token"
    now[0] = 61
    assert limiter.allow("a", "read")


# ------------------------------------------------------------ token storage

def test_token_file_stores_only_hashes_and_is_private(hub):
    path = hub["tmp"] / "tokens.json"
    raw = path.read_text()
    if os.name != "nt":  # Windows has no POSIX mode bits
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert all(token not in raw for token in hub["tokens"].values())
    assert mcp_auth.list_tokens() and all("sha256" not in e
                                          for e in mcp_auth.list_tokens())


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
def test_a_readable_token_file_is_refused(hub):
    (hub["tmp"] / "tokens.json").chmod(0o644)
    with pytest.raises(mcp_auth.TokenConfigError, match="0600"):
        mcp_auth.TokenStore()


def test_env_tokens(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_HISTORY_MCP_TOKENS", str(tmp_path / "none.json"))
    monkeypatch.setenv("AGENT_HISTORY_MCP_READ_TOKEN", "r" * 40)
    monkeypatch.setenv("AGENT_HISTORY_MCP_TENANT", "kim")
    store_ = mcp_auth.TokenStore()
    who = store_.authenticate("r" * 40)
    assert who.scopes == {"read"} and who.tenant == "kim"
    assert store_.authenticate("r" * 39) is None
    monkeypatch.setenv("AGENT_HISTORY_MCP_WRITE_TOKEN", "short")
    with pytest.raises(mcp_auth.TokenConfigError, match="shorter"):
        mcp_auth.TokenStore()


def test_bearer_parsing():
    assert mcp_auth.bearer("Bearer abc") == "abc"
    assert mcp_auth.bearer("bearer  abc ") == "abc"
    assert mcp_auth.bearer("Basic abc") is None
    assert mcp_auth.bearer("Bearer a b") is None
    assert mcp_auth.bearer(None) is None


# -------------------------------------------------------------- serve / cli

def test_http_refuses_a_public_bind(hub, capsys):
    assert mcp_server.serve(host="0.0.0.0", port=1) == 1
    assert "refusing to bind" in capsys.readouterr().err


def test_http_refuses_to_start_without_tokens(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("AGENT_HISTORY_MCP_TOKENS", str(tmp_path / "none.json"))
    assert mcp_server.serve(port=1) == 1
    assert "no tokens" in capsys.readouterr().err


def test_stdio_needs_a_valid_token_from_the_environment(hub, monkeypatch, capsys):
    assert mcp_server.serve(transport="stdio") == 1
    monkeypatch.setenv("AGENT_HISTORY_MCP_TOKEN", "not-a-token")
    assert mcp_server.serve(transport="stdio") == 1
    assert "AGENT_HISTORY_MCP_TOKEN" in capsys.readouterr().err


def test_in_process_server_with_a_fixed_identity(hub):
    """stdio's model: one identity for the whole connection, still scoped."""
    from agent_history.mcp_app import build_server

    who = mcp_auth.TokenStore().authenticate(hub["tokens"]["read"])
    server = build_server(mcp_server.Gate(None, fixed=who))

    async def main():
        async with Client(server) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            denied = await client.call_tool("history_record", RECORD)
            found = await client.call_tool("history_recall",
                                           {"query": "vault rotation", "mode": "text"})
            return names, denied, found

    names, denied, found = anyio.run(main)
    assert names == {"history_recall", "history_show", "history_fact_get"}
    assert denied.is_error and data(found)["count"] >= 1


def test_cli_token_commands(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("AGENT_HISTORY_MCP_TOKENS", str(tmp_path / "t" / "tokens.json"))
    assert cli.main(["mcp", "token", "add", "router-read", "--scope", "read",
                     "--tenant", "kim"]) == 0
    token = capsys.readouterr().out.strip()
    assert token.startswith(mcp_auth.TOKEN_PREFIX)
    assert mcp_auth.TokenStore().authenticate(token).name == "router-read"
    assert cli.main(["mcp", "token", "add", "router-read", "--scope", "read"]) == 1
    assert cli.main(["mcp", "token", "list"]) == 0
    listed = capsys.readouterr().out
    assert "router-read" in listed and token not in listed
    assert cli.main(["mcp", "token", "revoke", "router-read"]) == 0
    assert mcp_auth.TokenStore().authenticate(token) is None
    if os.name != "nt":
        assert stat.S_IMODE((tmp_path / "t").stat().st_mode) == 0o700


def test_cli_serve_options_parse_either_side():
    parser = cli._build_parser()
    args = parser.parse_args(["mcp", "--port", "9001", "serve"])
    assert args.port == 9001 and args.host == "127.0.0.1"
    args = parser.parse_args(["mcp", "serve", "--port", "9002", "--stdio"])
    assert args.port == 9002 and args.stdio


# ------------------------------------------- scope-shaped MCP (M1, item 9)

NOTE_ARGS = {"title": "t", "summary": "s",
             "chat_url": "https://claude.ai/chat/00000000-0000-4000-8000-000000000000"}
FACT_ARGS = {"subject": "lvtd-test-1", "predicate": "ssh host", "value": "10.0.0.9"}
WRITE_WORDS = ("history_record", "history_note", "history_fact ", "history_fact,",
               "save", "append-only")


def _instructions(token, mode="legacy"):
    async def get(client):
        return client.instructions

    return run_calls(token, get, mode=mode)


@pytest.mark.parametrize("mode", ["legacy", "auto"])
def test_read_identity_gets_read_only_instructions(hub, mode):
    text = _instructions(hub["tokens"]["read"], mode)
    assert text == mcp_server.READ_INSTRUCTIONS
    assert "history_recall" in text and "read-only" in text
    assert not any(w in text for w in WRITE_WORDS)


def test_write_identity_instructions_are_unchanged(hub):
    combined = mcp_auth.add_token("both", ["read", "write"], "kim")
    assert _instructions(hub["tokens"]["write"]) == mcp_server.INSTRUCTIONS
    assert _instructions(combined) == mcp_server.INSTRUCTIONS
    assert "history_record" in mcp_server.INSTRUCTIONS


@pytest.mark.parametrize("tool,args", [
    ("history_record", None), ("history_note", NOTE_ARGS), ("history_fact", FACT_ARGS)])
def test_read_identity_direct_write_calls_are_denied(hub, tool, args):
    async def call(client):
        return await client.call_tool(tool, args or RECORD)

    result = run_calls(hub["tokens"]["read"], call)
    assert result.is_error and "may not call" in text_of(result)
    assert not batches(hub)
    with config.tenant_home("kim"):
        assert "10.0.0.9" not in json.dumps(mcp_server.fact_get(
            mcp_auth.TokenStore().authenticate(hub["tokens"]["read"])))


def test_ingest_scope_opens_no_mcp(hub):
    ingest = mcp_auth.add_token("kim-ingest", ["ingest"], "kim")
    who = mcp_auth.TokenStore().authenticate(ingest)
    assert who is not None and who.scopes == {"ingest"} and not who.uses_mcp
    response = post(app_for(), {"Authorization": f"Bearer {ingest}"})
    assert response.status_code == 403
    assert response.json() == {"error": "forbidden"}
    gate = mcp_server.Gate(None)
    for tool in mcp_server.TOOL_SCOPE:
        with pytest.raises(mcp_server.ToolFailure, match="may not call"):
            gate.authorize(who, tool)
    # ingest + read is read, not write
    mixed = mcp_auth.TokenStore().authenticate(
        mcp_auth.add_token("kim-mixed", ["ingest", "read"], "kim"))
    with pytest.raises(mcp_server.ToolFailure):
        gate.authorize(mixed, "history_record")
    assert mcp_server.instructions_for(who) == mcp_server.NO_TOOLS_INSTRUCTIONS


def test_stdio_refuses_an_ingest_only_token(hub, monkeypatch, capsys):
    monkeypatch.setenv("AGENT_HISTORY_MCP_TOKEN",
                       mcp_auth.add_token("kim-ingest", ["ingest"], "kim"))
    assert mcp_server.serve(transport="stdio") == 1
    assert "no read or write scope" in capsys.readouterr().err


def test_cli_can_add_an_ingest_token(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("AGENT_HISTORY_MCP_TOKENS", str(tmp_path / "t" / "tokens.json"))
    assert cli.main(["mcp", "token", "add", "boat-ingest", "--scope", "ingest"]) == 0
    assert mcp_auth.list_tokens()[0]["scope"] == ["ingest"]


def _legacy_token_file(path, tokens):
    """The live hub's file as `token add` wrote it before M1: scope as a list
    or a bare string, created/rotated dates, machine optional."""
    entries = [
        {"name": "router-read", "sha256": mcp_auth.digest(tokens["r"]).hex(),
         "scope": ["read"], "tenant": None, "created": "2026-10-01"},
        {"name": "router-write", "sha256": mcp_auth.digest(tokens["w"]).hex(),
         "scope": ["write"], "tenant": None, "machine": "claude-ai",
         "created": "2026-10-01", "rotated": "2026-11-02"},
        {"name": "old-style", "sha256": mcp_auth.digest(tokens["o"]).hex(),
         "scope": "read", "tenant": "kim"},
        {"name": "both", "sha256": mcp_auth.digest(tokens["b"]).hex(),
         "scope": ["read", "write"], "tenant": "kim"},
    ]
    path.write_text(json.dumps({"tokens": entries}, indent=2) + "\n")
    path.chmod(0o600)


def test_existing_token_file_keeps_its_tools(hub, monkeypatch):
    path = hub["tmp"] / "legacy-tokens.json"
    tokens = {k: f"ahmcp_{k}" + "x" * 40 for k in "rwob"}
    _legacy_token_file(path, tokens)
    monkeypatch.setenv("AGENT_HISTORY_MCP_TOKENS", str(path))

    async def names(client):
        return {t.name for t in (await client.list_tools()).tools}

    read_tools = {"history_recall", "history_show", "history_fact_get"}
    write_tools = {"history_record", "history_note", "history_fact"}
    assert run_calls(tokens["r"], names) == read_tools
    assert run_calls(tokens["o"], names) == read_tools
    assert run_calls(tokens["w"], names) == write_tools
    assert run_calls(tokens["b"], names) == read_tools | write_tools
    store_ = mcp_auth.TokenStore()
    assert store_.authenticate(tokens["w"]).machine == "claude-ai"
    assert all(store_.authenticate(t).uses_mcp for t in tokens.values())


# ----------------------------------------------- expected Host (M1, item 7)

PUBLIC = "history.hub.example.test"
INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
    "protocolVersion": "2025-06-18", "capabilities": {},
    "clientInfo": {"name": "t", "version": "0"}}}


def raw_post(app, headers: list[tuple[bytes, bytes]], body=INIT, path="/mcp"):
    """One request straight into the ASGI app, headers exactly as given
    (httpx would merge a duplicate Host)."""
    payload = json.dumps(body).encode()
    out = {"status": None, "body": b""}

    async def main():
        async with app.server.session_manager.run():
            sent = False

            async def receive():
                nonlocal sent
                if sent:
                    return {"type": "http.disconnect"}
                sent = True
                return {"type": "http.request", "body": payload, "more_body": False}

            async def send(message):
                if message["type"] == "http.response.start":
                    out["status"] = message["status"]
                elif message["type"] == "http.response.body":
                    out["body"] += message.get("body", b"")

            await app({"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                       "method": "POST", "scheme": "http", "path": path,
                       "raw_path": path.encode(), "root_path": "", "query_string": b"",
                       "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8765),
                       "headers": headers}, receive, send)

    anyio.run(main)
    return out


def h(token, host=PUBLIC.encode(), *extra):
    return [(b"host", host), (b"authorization", f"Bearer {token}".encode()),
            (b"content-type", b"application/json"),
            (b"accept", b"application/json, text/event-stream"), *extra]


def guarded():
    return mcp_server.http_app(mcp_server.Gate(mcp_auth.TokenStore()),
                               expected_host=PUBLIC)


def test_expected_host_initializes_without_421(hub):
    out = raw_post(guarded(), h(hub["tokens"]["read"]))
    assert out["status"] == 200, out
    assert json.loads(out["body"])["result"]["serverInfo"]["name"] == "agent-history"
    # case and the port the proxy forwards are compared exactly, case-folded
    assert raw_post(guarded(), h(hub["tokens"]["read"],
                                 PUBLIC.upper().encode()))["status"] == 200


@pytest.mark.parametrize("headers,status", [
    (lambda t: h(t, b"evil.example.test"), 421),
    (lambda t: h(t, b"127.0.0.1:8765"), 421),
    (lambda t: h(t, PUBLIC.encode() + b":444"), 421),
    (lambda t: [x for x in h(t) if x[0] != b"host"], 400),
    (lambda t: h(t, PUBLIC.encode(), (b"host", PUBLIC.encode())), 400),
    (lambda t: h(t, PUBLIC.encode(), (b"host", b"evil.example.test")), 400),
    (lambda t: h(t, PUBLIC.encode(), (b"origin", b"")), 403),
    (lambda t: h(t, PUBLIC.encode(), (b"origin", f"https://{PUBLIC}".encode())), 403),
    (lambda t: h(t, PUBLIC.encode(), (b"origin", b"http://127.0.0.1:8765")), 403),
])
def test_expected_host_refuses_everything_else(hub, headers, status):
    out = raw_post(guarded(), headers(hub["tokens"]["read"]))
    assert out["status"] == status, out
    assert b"serverInfo" not in out["body"]


def test_expected_host_still_needs_a_token(hub):
    assert raw_post(guarded(), h("wrong-" * 8))["status"] == 401


def test_without_expected_host_behaviour_is_unchanged(hub):
    token = hub["tokens"]["read"]
    assert raw_post(app_for(), h(token, b"127.0.0.1:8765"))["status"] == 200
    assert raw_post(app_for(), h(token))["status"] == 421  # the SDK's own check
    assert raw_post(app_for(), h(token, b"127.0.0.1:8765",
                                 (b"origin", b"http://127.0.0.1:8765")))["status"] == 200
    assert raw_post(app_for(), h(token, b"127.0.0.1:8765",
                                 (b"origin", b"https://evil.example.test")))["status"] == 403


def test_expected_host_setting(monkeypatch):
    monkeypatch.delenv("AGENT_HISTORY_MCP_EXPECTED_HOST", raising=False)
    assert mcp_server.expected_host_setting() is None
    monkeypatch.setenv("AGENT_HISTORY_MCP_EXPECTED_HOST", " Hub.Example.Test:443 ")
    assert mcp_server.expected_host_setting() == "hub.example.test:443"
    assert mcp_server.expected_host_setting("other.test") == "other.test"
    for bad in ("https://hub.test", "hub.test/mcp", "a.test,b.test", "hub test", "*"):
        with pytest.raises(ValueError):
            mcp_server.expected_host_setting(bad)
    args = cli._build_parser().parse_args(["mcp", "serve", "--expected-host", "h.test"])
    assert args.expected_host == "h.test"


def test_serve_refuses_a_bad_expected_host(hub, capsys):
    assert mcp_server.serve(expected_host="https://x.test") == 1
    assert "bare host" in capsys.readouterr().err


def test_expected_host_refuses_websockets():
    import asyncio

    sent = []
    reached = []

    async def inner(scope, receive, send):
        reached.append(scope)

    async def send(msg):
        sent.append(msg)

    async def receive():
        return {"type": "websocket.connect"}

    guard = mcp_server.HostGuard(inner, PUBLIC, loopback="127.0.0.1:8765")
    scope = {"type": "websocket", "path": "/mcp",
             "headers": [(b"host", PUBLIC.encode())]}
    asyncio.run(guard(scope, receive, send))
    assert reached == []
    assert sent == [{"type": "websocket.close", "code": 1008}]
