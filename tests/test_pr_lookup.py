"""Synthetic-only checks for the bounded PR lookup, including real FTS rows."""
import hashlib
import json
import sqlite3
import time

import pytest

from agent_history import embed, redact, search, store, timeaxis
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


@pytest.mark.parametrize("host", ["GitHub.COM", "www.github.com", "WWW.GitHub.com"])
def test_host_folds_case_but_repository_does_not(host):
    url = f"https://{host}/Org/Repo/pull/77"
    assert reference(url) == reference(url, evidence=True) == ("Org/Repo", "77")
    assert reference(url + " org/repo#77") is None


@pytest.mark.parametrize("repo", ["org/env-config", "org/token-service"])
def test_plain_hyphenated_repo_is_not_a_secret_file(repo):
    assert reference(f"{repo}#77") == (repo, "77")
    url = f"https://github.com/{repo}/pull/77"
    assert reference(url, evidence=True) == (repo, "77")
    assert reference(url + f" config/{repo}", evidence=True) is None


@pytest.mark.parametrize("text", [
    "#77", "PR 77", "my_repo.js PR #77", "src/main.py", "org/foo#0",
    "/home/org/repo#77", "~/org/repo#77", "org/.env#77", "org/credentials.json#77",
    "org/.env-config#77", "org/env-config.json#77", "org/token-service.key#77",
    "org/token-credentials#77", "home/env-config#77", "org/env-prod2#77",
    "https://other.com/org/foo/pull/77", "https://notgithub.com/org/foo/pull/77",
    "https://evil.www.github.com/org/foo/pull/77",
    KEY + "1x", KEY + "-x", KEY + ".1", KEY + "/more", URL + "ABC", URL + "%30",
    KEY + " org-two/my_repo.js#77", KEY + " #78", URL + " PR #78",
    URL + " [REDACTED:key]", URL + " config/.env.local", URL + " /home/me/private",
])
def test_reject_unsafe_ambiguous_or_partial(text):
    assert reference(text) is None


def test_long_query_skips_lookup_before_secret_scan(monkeypatch):
    def unexpected_scan(text):
        pytest.fail("overlong query reached the redactor")

    monkeypatch.setattr(redact, "spans", unexpected_scan)
    start = time.process_time()
    assert reference(KEY + " " + "a." * 10_000) is None
    assert time.process_time() - start < 0.25


@pytest.mark.parametrize("evidence,limit", [(False, 512), (True, 1500)])
def test_lookup_skips_oversize_inputs_instead_of_truncating(evidence, limit):
    assert reference(URL.ljust(limit), evidence=evidence) == reference(KEY)
    assert reference(URL.ljust(limit + 1), evidence=evidence) is None


def test_hostile_evidence_has_bounded_cost():
    # Repeated word boundaries used to restart the assignment pattern at
    # every letter. Exercise a full batch, including a secret at the end.
    text = URL + " " + "a." * 700
    start = time.process_time()
    for _ in range(8):
        assert reference(text, evidence=True) == reference(KEY)
        assert reference(text + " token=example123", evidence=True) is None
    assert time.process_time() - start < 0.5


@pytest.mark.parametrize("suffix", [
    "[REDACTED:key]", "<redacted>", "password=example123",
    "postgres://app:example123@host/db", "gh" + "p_" + "A" * 32,
])
def test_reject_secret_like_evidence_anywhere(suffix):
    assert reference(URL + " " + "safe " * 240 + suffix, evidence=True) is None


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


@pytest.mark.parametrize("value", ["0", " False ", "OFF", "nO"])
def test_off_switch_matches_main_byte_for_byte(monkeypatch, serialized_search, value):
    def unexpected_lookup(*args):
        pytest.fail("disabled lookup tried to query FTS")

    monkeypatch.setattr(store, "_pr_matches", unexpected_lookup)
    monkeypatch.setenv("AGENT_HISTORY_PR_LOOKUP", value)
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
    assert len(ranked) == len(set(row for row, _ in ranked)) == 86
    assert [row[2] for row, _ in ranked[:6]] == ["2", "3", "4", "5", "1", "0"]
    assert [values[0] for _, values in ranked[:6]] == [2, 2, None, None, None, 2]
    assert ranked[6:] == pool[3:]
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


@pytest.fixture
def deep_index(db):
    # One PR hit and 130 neighbours from one chat before the other chats.
    # Strictly increasing distances put the sole recent hit at rank 80.
    add(db, 0)
    for i in range(1, 140):
        session = "long" if i <= 130 else str(i)
        add(db, i, f"neighbour {i}", session_id=session, session_uid=session,
            vector=[float(i)] * 8, timestamp=("2026-02-01T00:00:00Z" if i == 79
                                              else "2026-01-01T00:00:00Z"))
    db.commit()


def test_large_k_keeps_the_requested_pool(deep_index):
    hits = search.search_rows(KEY, k=100, include_facts=False)
    assert hits[0]["text"] == URL
    assert len({hit["text"] for hit in hits}) == 100


def test_session_refill_can_go_past_64_and_128(deep_index):
    hits = search.search_rows(KEY, k=8, per_session=1, include_facts=False)
    assert len({hit["session_uid"] for hit in hits}) == 8
    assert hits[0]["text"] == URL


def test_recency_can_lift_the_eightieth_hit(deep_index):
    hits = search.search_rows(KEY, k=20, recency=86400, include_facts=False,
                              window=timeaxis.window(until="2026-02-01T00:00:00Z"))
    assert hits[0]["text"] == "neighbour 79"


def test_promoted_score_decays_from_one(db):
    add(db, 1, "org/env-config/pull/77", timestamp="2026-01-01T00:00:00Z")
    db.commit()
    hit, = search.search_rows("org/env-config#77", recency=86400, include_facts=False,
                              window=timeaxis.window(until="2026-01-06T00:00:00Z"))
    assert hit["relevance"] == 1.0
    assert hit["score"] == 1 / 32


def test_broken_fts_keeps_stock_vector_results(db, monkeypatch):
    add(db, 1)
    db.execute("DROP TABLE fts_chunks")
    db.execute("CREATE TABLE fts_chunks(text)")
    db.commit()
    assert store.fts_enabled(db)
    actual = search.search_rows(KEY, include_facts=False)
    monkeypatch.setenv("AGENT_HISTORY_PR_LOOKUP", "0")
    assert actual == search.search_rows(KEY, include_facts=False)
    assert [hit["text"] for hit in actual] == [URL]


def test_hub_fusion_replaces_promoted_scores_with_rank(db):
    add(db, 1, URL.replace("github.com", "www.GitHub.com"))
    add(db, 2, role="user")
    db.commit()
    local = search.search_rows(KEY, include_facts=False)
    hub = [{**local[0], "text": "newer hub hit", "machine": "remote",
            "timestamp": "2026-02-01T00:00:00Z", "score": 0.01}]
    fused = search.fuse([local, hub], sort="relevance", k=3)
    assert [hit["score"] for hit in local] == [1.0, 0.99]
    assert [hit["text"] for hit in fused] == [hub[0]["text"], local[0]["text"], URL]
    assert [hit["score"] for hit in fused] == [1 / 60, 1 / 60, 1 / 61]
