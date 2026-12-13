"""Synthetic-only checks for the bounded PR lookup, including real FTS rows."""
import hashlib
import json
import sqlite3

import pytest

from agent_history import embed, search, store, timeaxis
from agent_history.pr_lookup import promote, reference

KEY = "org-one/my_repo.js#77"
URL = "https://github.com/org-one/my_repo.js/pull/77"


@pytest.mark.parametrize("text", [
    KEY, URL, URL + "/files", "PR #77 in org-one/my_repo.js.",
    "org-one/my_repo.js PR 77", "org-one/my_repo.js: pull request #77",
    f"({URL}). See {KEY}", f"PR #77. {URL}",
])
def test_normalization(text):
    assert reference(text) == ("org-one/my_repo.js", "77")


@pytest.mark.parametrize("text", [
    "#77", "PR 77", "my_repo.js PR #77", "src/main.py", "org/foo#0",
    "/home/org/repo#77", "~/org/repo#77", "org/.env#77", "org/credentials.json#77",
    "https://other.com/org/foo/pull/77", "https://notgithub.com/org/foo/pull/77",
    KEY + "1x", KEY + "-x", KEY + ".1", KEY + "/more", URL + "ABC", URL + "%30",
    KEY + " org-two/my_repo.js#77", KEY + " #78", URL + " PR #78",
    URL + " [REDACTED:key]", URL + " config/.env.local", URL + " /home/me/private",
])
def test_reject_unsafe_ambiguous_or_partial(text):
    assert reference(text) is None


@pytest.fixture
def serialized_search(monkeypatch):
    """Fixed vector and text pools with a qualified match in the second row."""
    rows = [("codex", "/t/s", "raw", "/work", f"2026-01-01T00:0{i}:00Z",
             role, text, "box", "uid", None, None, 0)
            for i, (role, text) in enumerate([("user", "noise"), ("assistant", URL)])]
    monkeypatch.setattr(store, "open_for_read", lambda **kw: sqlite3.connect(":memory:"))
    monkeypatch.setattr(store, "fts_enabled", lambda db: True)
    monkeypatch.setattr(embed, "embed", lambda *a, **kw: [1.0])
    monkeypatch.setattr(store, "query", lambda *a, **kw: [(*r, 1.5) for r in rows])
    monkeypatch.setattr(store, "text_query", lambda *a, **kw: rows[::-1])

    def output(query, **kwargs):
        return json.dumps(search.search_rows(query, include_facts=False, **kwargs)).encode()

    return output


# SHA-256 of the exact JSON bytes from this fixture on main (bce3020).
MAIN_SHA256 = "48935bd1aaa849e839b22d992e01d460c69de6d004511251640d58ee89de7d20"


def test_off_switch_matches_main_byte_for_byte(monkeypatch, serialized_search):
    monkeypatch.setenv("AGENT_HISTORY_PR_LOOKUP", "0")
    assert hashlib.sha256(serialized_search(KEY)).hexdigest() == MAIN_SHA256


@pytest.mark.parametrize("query", ["#77", "repo PR 77", "look up src/main.py", "ordinary",
                                   KEY + " #78"])
def test_unqualified_unchanged_by_default(monkeypatch, serialized_search, query):
    actual = serialized_search(query)
    monkeypatch.setenv("AGENT_HISTORY_PR_LOOKUP", "0")
    assert actual == serialized_search(query)
    assert hashlib.sha256(actual).hexdigest() == MAIN_SHA256


@pytest.mark.parametrize("options", [{"mode": "text"}, {"mode": "vector"}, {"sort": "newest"}])
def test_only_hybrid_relevance_uses_lookup(monkeypatch, serialized_search, options):
    actual = serialized_search(KEY, **options)
    monkeypatch.setenv("AGENT_HISTORY_PR_LOOKUP", "0")
    assert actual == serialized_search(KEY, **options)


def test_hybrid_fallbacks_skip_lookup(monkeypatch, serialized_search):
    monkeypatch.setattr(store, "fts_enabled", lambda db: False)
    assert serialized_search(KEY) == serialized_search(KEY, mode="vector")

    def unavailable(*args, **kwargs):
        raise embed.EmbedError("offline")

    monkeypatch.setattr(store, "fts_enabled", lambda db: True)
    monkeypatch.setattr(embed, "embed", unavailable)
    assert serialized_search(KEY) == serialized_search(KEY, mode="text")


@pytest.fixture
def db(fake_embed):
    if not store.extensions_supported():
        pytest.skip("sqlite-vec unavailable")
    db, _ = store.open_for_write()
    yield db
    db.close()


def add(db, i, text=URL, **kwargs):
    row = dict(agent="codex", origin="/t/s", session_id=str(i), session_uid=f"uid{i}",
               cwd="/work", machine="box", timestamp=f"2026-01-01T00:{i:02d}:00Z",
               role="assistant", text=text, content_hash=str(i), vector=[0.0] * 8)
    store.insert_chunk(db, **{**row, **kwargs})


def lookup(db, merged, **opts):
    key = reference(KEY)
    matches = store._pr_matches(db, key, {"cwd": None, "agent": None, **opts})
    return promote(merged, key, matches)


@pytest.mark.parametrize("visible,hidden,promoted", [
    (0, 0, 0), (1, 0, 1), (8, 0, 8), (9, 0, 0),
    (8, 8, 8), (1, 16, 0), (18, 0, 0),
])
def test_raw_cap_precedes_filtering_and_verified_cap(db, visible, hidden, promoted):
    for i in range(visible + hidden):
        add(db, i, cwd="/work" if i < visible else "/hidden")
    pool = []
    statements = []
    db.set_trace_callback(statements.append)
    ranked = lookup(db, pool, cwd="/work")
    queries = [s for s in statements if "fts_chunks MATCH" in s]
    assert len(queries) == 1
    assert queries[0].endswith("LIMIT 17") and "ORDER BY" not in queries[0]
    assert len(ranked) == promoted
    if not promoted:
        assert ranked is pool


def test_verified_cap_counts_physical_chunks_before_deduplication(db):
    for i in range(8):
        add(db, 0, content_hash=str(i))
    assert len(lookup(db, [])) == 1
    add(db, 0, content_hash="8")
    assert lookup(db, []) == []


def test_token_matches_must_be_literal_and_safe(db):
    for i, text in enumerate([
        URL.lower().replace("org-one", "ORG-one"), URL.replace("my_repo", "my-repo"),
        URL.replace("org-one", "org.one"), URL + "-extra", URL + "x", URL + "0",
        URL.replace("github.com", "other.net"), URL + " org/two#77", URL + " <redacted>",
        "org-one my_repo.js pull 77 " + KEY, URL,
    ]):
        add(db, i, text)
    matches = list(store._pr_matches(db, reference(KEY), {"cwd": None, "agent": None}))
    assert len(matches) > 5
    ranked = promote([], reference(KEY), matches)
    assert [row[6] for row, _ in ranked] == [URL]


def test_admission_order_distances_dedup_and_final_sort(db):
    for i in range(6):
        add(db, i, role="user" if i == 0 else "assistant",
            timestamp=f"2026-01-01T00:0{min(i, 4)}:00Z")
    rows = db.execute(f"SELECT {store._ROW_COLS} FROM chunks c ORDER BY c.id").fetchall()
    pool = [(rows[i], [2.0, .03]) for i in [0, 2, 3]]
    pool.extend([((*rows[0][:6], f"noise {i}", *rows[0][7:]), [i, .01]) for i in range(80)])
    ranked = lookup(db, pool)
    assert len(ranked) == len(set(row for row, _ in ranked)) == 64
    assert [row[2] for row, _ in ranked[:6]] == ["2", "3", "4", "5", "1", "0"]
    assert [values[0] for _, values in ranked[:6]] == [2, 2, None, None, None, 2]
    assert ranked[6:] == pool[3:61]
    hits = [search._as_dict((*r, *v)) for r, v in ranked[:8]]
    assert search._order(hits, "relevance")[:6] == hits[:6]


@pytest.mark.parametrize("opts", [
    {"roles": ["user"]}, {"agent": "other"}, {"exclude_agent": ["codex"]},
    {"machine": "other"}, {"exclude_machine": ["box"]}, {"min_chars": 1000},
    {"cwd": "other"}, {"subagents": "exclude"},
    {"window": timeaxis.window(since="2026-01-02T00:00:00Z")},
    {"window": timeaxis.window(until="2025-12-31T23:59:59Z")},
])
def test_search_visibility_and_bypass(db, opts):
    add(db, 1, sidechain=True)
    db.commit()
    assert search.search_rows(KEY, include_facts=False)[0]["score"] == 1
    assert search.search_rows(KEY, include_facts=False, **opts) == []


def test_default_finds_a_visible_match_outside_both_pools(db, monkeypatch):
    add(db, 1)
    db.commit()
    monkeypatch.setattr(store, "query", lambda *args, **kwargs: [])
    monkeypatch.setattr(store, "text_query", lambda *args, **kwargs: [])
    hit, = search.search_rows(KEY, include_facts=False)
    assert (hit["text"], hit["score"], hit["distance"]) == (URL, 1.0, None)
    monkeypatch.setenv("AGENT_HISTORY_PR_LOOKUP", "0")
    assert search.search_rows(KEY, include_facts=False) == []
