"""Synthetic probes for the temporary, local-only reranker."""
import hashlib
import json

import pytest

from agent_history import embed, search, store
from agent_history.graph_pilot import Pilot

PATH = "src/lib/file.py"


def row(text=PATH, *, role="user", minute=0, uid="uid", machine="box",
        agent="codex", cwd="/work", timestamp="auto", sub=None, side=False,
        kind=None, session="s"):
    if timestamp == "auto":
        timestamp = f"2026-01-01T00:{minute:02}:00Z"
    return (agent, "/t/s", session, cwd, timestamp, role, text, machine, uid,
            sub, kind, int(side))


def reply(text="done", **kwargs):
    kwargs.setdefault("minute", 1)
    return row(text, role="assistant", **kwargs)


@pytest.fixture
def synthetic(monkeypatch):
    vectors = [row("noise"), row(), reply(), row("other", uid="two")]
    texts = [vectors[1], vectors[0], row("extra", uid="three")]
    monkeypatch.setattr(store, "open_for_read", lambda **kw: None)
    monkeypatch.setattr(store, "fts_enabled", lambda db: True)
    monkeypatch.setattr(embed, "embed", lambda *a, **kw: [1.0])
    monkeypatch.setattr(store, "query", lambda *a, **kw:
                        [(*r, i / 2) for i, r in enumerate(vectors)])
    monkeypatch.setattr(store, "text_query", lambda *a, **kw: texts)
    return vectors, texts


def serialized(**options):
    return json.dumps([
        search.search_rows(PATH, k=4, include_facts=False, **opts, **options)
        for opts in ({}, {"sort": "newest"}, {"mode": "vector"},
                     {"mode": "text"}, {"per_session": 1},
                     {"recency": 3600, "window": search.timeaxis.Window(until=1767229200)})
    ]).encode()


def test_off_matches_main_bytes(synthetic):
    # Digest of serialized() on bce3020, including ordering, scores and fields.
    assert hashlib.sha256(serialized()).hexdigest() == (
        "c33031b64e4f7c9dc7b7db8294f5aaaa29bf96fed595f35343663cce34ee525c")


def pool(*rows):
    return [(r, [i / 2, 1 / (60 + i)]) for i, r in enumerate(rows)]


def bonuses(query, *rows, variant="C"):
    source = pool(*rows)
    scores = {r: v[1] for r, v in Pilot(variant)(query, source)}
    return [round(scores[r] - v[1], 8) for r, v in source]


@pytest.mark.parametrize("key, mention", [
    (PATH, f"\x60{PATH}\x60:45"),
    ("src/a-b.c_d.py", "(src/a-b.c_d.py)."),
    ("src/auth.py", "src/auth.py"),
    ("./src/a.py", "./src/a.py"),
    (".github/workflows/ci.yml", ".github/workflows/ci.yml"),
    ("org/repo#77", "https://github.com/org/repo/pull/77"),
    ("https://github.com/org/repo/pull/77/files", "org/repo PR #77"),
    ("PR #77 in org/repo", "org/repo #77"),
    ("org/repo pull request 77", "PR 77 for org/repo"),
    ("org/repo/pull/77", "org/repo#77"),
    ("org/repo: #77", "org/repo, PR #77"),
])
def test_one_key_across_syntaxes(key, mention):
    assert bonuses(f"What changed in {key}?", row(mention), reply()) == [.002, .003]


@pytest.mark.parametrize("key", [
    "77", "#77", "PR 77", "PR #77", "org/repo", "foo.py", "src/file",
    "a/x.py b/y.py", "org/repo#77 org/repo#78", "org/repo#77 a/x.py",
    "/home/me/src/file.py", "~/src/file.py", "Users/me/src/file.py",
    "$HOME/src/a.py", "../src/a.py", "C:/Users/me/src/a.py",
    "config/.env.local", ".ssh/id_rsa.pub", "config/credentials.json",
    "config/KEY.PEM", "config/.aws/credentials.json", "secrets/config.json",
    "config/service-account.key", "config/service_account.json", "config/auth.json",
    "src/file.py [REDACTED:github_token]",
    "src/file.py <redacted>", "why did we decide this?",
])
def test_ineligible_query_keeps_stock(key):
    source = pool(row(key), reply())
    for variant in "BC":
        assert Pilot(variant)(key, source) is source


@pytest.mark.parametrize("text", [
    "lib/file.py", "src/lib/file.PY", "src/lib/file.py.bak", "src/lib/file.py/sub",
    "src/lib/file.python", "other/src/lib/file.py", "/home/me/src/lib/file.py",
    "src/lib/file.py [REDACTED:key]", "src/lib/file.py-2", "asrc/lib/file.py",
])
def test_no_partial_path_or_role_only_bonus(text):
    assert bonuses(PATH, row(text), reply()) == [0, 0]


@pytest.mark.parametrize("text", [
    "org/repo#770", "other/repo#77", "org/other#77", "PR #77",
    "xorg/repo#77", "https://github.com/xorg/repo/pull/77", "org/repo#77x",
])
def test_no_partial_or_unqualified_pr(text):
    assert bonuses("org/repo#77", row(text), reply()) == [0, 0]


def test_path_collision_disables_both_adjustments_but_pr_is_qualified():
    for variant in "BC":
        assert bonuses(PATH, row(), row(cwd="/other"), reply(), variant=variant) == [0]*3
    key = "org/repo#4"
    other = row(key, cwd="/other", uid="separate-session")
    assert bonuses(key, row(key), other, reply()) == [.002, .002, .003]


def test_direct_and_role_once_and_only_in_prefix():
    rows = [row(f"{PATH} {PATH}"), reply(PATH), reply(minute=2)]
    rows += [reply(str(i), uid=str(i)) for i in range(62)]
    for variant in "BC":
        assert bonuses(PATH, *rows, variant=variant) == [.002, .003] + [.001]*62 + [0]
    rows = [reply(str(i)) for i in range(64)] + [row()]
    assert bonuses(PATH, *rows) == [0]*65


def test_only_c_boosts_one_nearest_reply_for_best_prompt():
    rows = (row(), row(uid="two"), reply("second", minute=5),
            reply("first", minute=2), reply("other", uid="two"))
    assert bonuses(PATH, *rows, variant="A") == [0]*5
    assert bonuses(PATH, *rows, variant="B") == [.002, .002, .001, .001, .001]
    assert bonuses(PATH, *rows) == [.002, .002, .001, .003, .001]
    assert bonuses(PATH, reply(PATH), reply(minute=2)) == [.003, .001]


@pytest.mark.parametrize("changes", [
    {"uid": "different"}, {"machine": "other"}, {"agent": "other"},
    {"cwd": "/work/"}, {"uid": ""}, {"machine": None}, {"agent": ""}, {"cwd": ""},
    {"sub": "child"}, {"side": True}, {"kind": "Explore"},
    {"timestamp": None}, {"timestamp": "bad"}, {"timestamp": ""},
])
@pytest.mark.parametrize("side", ["prompt", "reply"])
def test_require_direct_provenance_and_times(changes, side):
    prompt = row(**changes) if side == "prompt" else row()
    answer = reply(**changes) if side == "reply" else reply()
    assert bonuses(PATH, prompt, answer) == [.002, .001]


@pytest.mark.parametrize("field", ["uid", "agent", "cwd", "machine"])
def test_equal_but_missing_scope_is_not_an_identity(field):
    assert bonuses(PATH, row(**{field: None}), reply(**{field: None})) == [.002, .001]


def test_canonical_uid_beats_raw_id_and_ten_minutes_is_inclusive():
    assert bonuses(PATH, row(), reply(session="alias", minute=10)) == [.002, .003]
    assert bonuses(PATH, row(), reply(timestamp="2026-01-01T00:10:01Z")) == [.002, .001]
    assert bonuses(PATH, row(minute=3), reply()) == [.002, .001]


@pytest.mark.parametrize("other", [
    row("changed topic", minute=1), row("tied", minute=2),
    row("changed directory", minute=1, cwd="/elsewhere"),
    reply("tied", minute=2), reply("at prompt", minute=0),
    reply("ambiguous", timestamp=None), reply("see org/repo#123"),
    reply("PR #12"), reply("different/file.py"), reply("[REDACTED:key]"),
    reply("also done", side=True),
])
def test_no_jumping_over_ambiguity(other):
    rows = (row(), reply(minute=2), other)
    assert bonuses(PATH, *rows) == bonuses(PATH, *rows, variant="B")


def test_competing_prompt_and_tied_rrf_prompts():
    assert bonuses(PATH, row(PATH + " b/other.py"), reply()) == [.002, .001]
    tied = pool(row(), row(uid="two"), reply())
    tied[1][1][1] = tied[0][1][1]
    assert Pilot("C")(PATH, tied) == Pilot("B")(PATH, tied)


def test_filtered_out_rows_cannot_anchor(fake_embed):
    from agent_history import timeaxis
    if not store.extensions_supported():
        pytest.skip("sqlite-vec unavailable")
    db, _ = store.open_for_write()
    for r in (row(), reply()):
        store.insert_chunk(db, agent=r[0], origin=r[1], session_id=r[2], cwd=r[3],
                           timestamp=r[4], role=r[5], text=r[6], machine=r[7],
                           session_uid=r[8], content_hash=r[6], vector=[0.0]*8)
    db.commit()
    db.close()
    pilot = Pilot("C")
    search.search_rows(PATH, _pilot=pilot)
    assert pilot.link_triggered
    for opts in ({"roles": ["assistant"]}, {"machine": "other"}, {"cwd": "other"},
                 {"agent": "other"}, {"exclude_machine": ["box"]},
                 {"window": timeaxis.window(since="2026-01-01T00:00:30Z")}):
        assert search.search_rows(PATH, _pilot=pilot, **opts) == search.search_rows(PATH, **opts)
        assert not pilot.anchored


def test_stock_a_and_bypass_modes(synthetic, monkeypatch):
    assert serialized(_pilot=Pilot("A")) == serialized()

    def fail(*args):
        pytest.fail("pilot must only run for successful hybrid relevance")

    for opts in ({"sort": "newest"}, {"mode": "text"}, {"mode": "vector"}):
        search.search_rows(PATH, _pilot=fail, **opts)
    monkeypatch.setattr(store, "fts_enabled", lambda db: False)
    search.search_rows(PATH, _pilot=fail)
    monkeypatch.setattr(store, "fts_enabled", lambda db: True)

    def unavailable(*args, **kwargs):
        raise embed.EmbedError("offline")

    monkeypatch.setattr(embed, "embed", unavailable)
    search.search_rows(PATH, _pilot=fail)


def test_before_truncation_each_refill_and_fact_precedence(synthetic, monkeypatch):
    vectors, texts = synthetic
    texts.clear()
    vectors[0] = row("noise", minute=5)
    assert search.search_rows(PATH, k=1)[0]["text"] == "noise"
    assert search.search_rows(PATH, k=1, _pilot=Pilot("C"))[0]["text"] == "done"
    calls = []

    def observe(query, merged):
        calls.append(len(merged))
        return Pilot("C")(query, merged)

    search.config.ensure_data_home()
    search.config.db_path().touch()
    monkeypatch.setattr(search, "_fact_hits", lambda *a, **kw: [{"role": "fact"}])
    results = search.search_rows(PATH, k=2, per_session=1, recency=None, _pilot=observe)
    assert calls == [4, 4]
    assert [r.get("text") for r in results] == [None, "done", "other"]
