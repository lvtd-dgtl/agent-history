"""End-to-end offline evaluation on an isolated synthetic index."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import pytest

from agent_history import config, embed, sessions, store
from test_pr_lookup import add, db, KEY, URL

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_pr_lookup as runner

graph = runner.graph


def item(**kwargs):
    return dict({"group": "pr", "query": KEY, "topic": "mail", "answer_roles": ["assistant"],
                 "expect": [{"text": "real answer", "session": "uid2"}]}, **kwargs)


def write(path, *rows):
    path.write_text("# comment\n\n" + "".join(json.dumps(row) + "\n" for row in rows))
    return path


@pytest.fixture
def snapshot(db, tmp_path, monkeypatch):
    add(db, 1, f"Merged {URL}")
    add(db, 2, f"{URL} real answer")
    add(db, 3, "real answer", role="user")
    sessions.link_alias(db, "uid2", "bridge", "bridge-alias")
    sessions.merge(db, "uid2", "uid3")
    db.commit()
    db.close()
    path = write(tmp_path / "questions", item(), item(query="ordinary", group="path"))
    monkeypatch.setattr(graph, "_model_digest", lambda: "local-test")
    with patch.dict(os.environ):
        yield path
    time.tzset()


def test_alias_resolution_role_positions_and_topic_grouping(snapshot):
    aliases = ["uid3", "bridge-alias", "3", "uid2", "unresolved"]
    path = write(snapshot, *(item(expect={"session": value, "text": "real answer"})
                             for value in aliases))
    queries = runner.questions(path, 0)
    assert [q["resolved_aliases"] for q in queries] == [1, 1, 1, 0, 0]
    assert {q["topic"] for q in queries} == {0}
    assert queries[0]["line"] == 3
    quote = dict(session_uid="uid2", session_id="3", text="real answer", role="user")
    collision = dict(quote, session_uid="other", session_id="uid2", role="assistant")
    hits = [collision, quote, dict(quote, role="assistant")]
    for q in queries[:-1]:
        assert runner._rank(hits, q, "strict") == 3
        assert runner._rank(hits, q, "lenient") == 2
        assert runner._rank(hits[:2], q, "strict") is None
    assert runner._rank(hits, queries[-1], "lenient") is None


def test_legacy_metadata_cannot_relax_strict_scoring(snapshot):
    legacy = item()
    del legacy["topic"], legacy["answer_roles"]
    q = runner.questions(write(snapshot, legacy), 0)[0]
    assert q["missing_topic"] and q["missing_roles"] and q["answer_roles"] == ["assistant"]
    with pytest.raises(graph.Invalid, match="evidence policy"):
        runner.questions(write(snapshot, item(answer_roles=["user"])), 0)


def test_read_only_run_and_private_output(snapshot, tmp_path, capsys, fake_embed):
    before = graph._digest(config.db_path())
    output = tmp_path / "report.json"
    assert runner.main([str(snapshot), "--output", str(output), "--expected-chunks", "3"]) == 0
    assert len(fake_embed) == 3
    assert "FAIL" in capsys.readouterr().out
    report = json.loads(output.read_text())
    assert report["valid"] and report["gate"]["verdict"] == "FAIL"
    assert report["manifest"]["chunks_before"] == report["manifest"]["chunks_after"] == 3
    assert report["manifest"]["snapshot_sha256"] == before == graph._digest(config.db_path())
    assert report["overall"]["lookups_fired"] == report["overall"]["lookups_admitted"] == 1
    assert report["overall"]["bypasses"] == {"unqualified": 1}
    assert report["overall"]["visibility_leaks"] == 0
    assert report["queries"][1]["identical"]
    assert report["queries"][0]["lookup"]["admitted"] == 2
    assert report["overall"]["status_only_promoted"] == 1
    assert report["by_group"]["pr"]["strict"]["variants"]["B"]["candidate_recall_at_64"] == 1
    assert set(report["performance"]) == {"A", "B"}
    assert all(p["warm_p95_ms"] > 0 and p["peak_rss_mib"] > 0
               for p in report["performance"].values())
    for sensitive in (KEY, URL, "real answer", "uid2", "mail", "ordinary"):
        assert sensitive not in output.read_text()


def test_reject_fallback_and_embedding_errors(snapshot, tmp_path, monkeypatch, capsys):
    q = runner.questions(snapshot, 0)[0]
    with monkeypatch.context() as m:
        m.setattr(store, "fts_enabled", lambda db: False)
        with pytest.raises(graph.Invalid, match="fallback"):
            runner._trial("B", q, [0.0] * 8, 0)

    def fail(*args, **kwargs):
        raise embed.EmbedError("private-message")

    monkeypatch.setattr(embed, "embed", fail)
    output = tmp_path / "report.json"
    assert runner.main([str(snapshot), "--output", str(output), "--expected-chunks", "3"]) == 1
    assert "FAIL" in capsys.readouterr().out
    assert not json.loads(output.read_text())["valid"]
    assert "private-message" not in output.read_text()


def test_byte_checks_include_fields_scores_and_candidates(snapshot):
    q = runner.questions(snapshot, 0)[1]
    a = runner._trial("A", q, [0.0] * 8, 0)
    b = runner._trial("B", q, [0.0] * 8, 0)
    for field in ("hits", "candidates", "stock"):
        with pytest.raises(graph.Invalid, match="changed output|different fused pools"):
            runner._paired(q, {"A": a, "B": {**b, field: b"modified"}}, 1.0)
    b["stats"]["fired"] = True
    with pytest.raises(graph.Invalid, match="unqualified"):
        runner._paired(q, {"A": a, "B": b}, 1.0)


def test_visibility_audit_observes_effective_filters(snapshot):
    q = runner.questions(write(snapshot, item(agent="codex", cwd="work", machine="box",
                                               roles=["assistant"], until="2026-01-01T00:01:00Z")), 0)[0]
    with graph.closing(graph._open()) as conn:
        pool = [(row, [None, .01]) for row in conn.execute(
            f"SELECT {store._ROW_COLS} FROM chunks c")]
    assert runner._visibility_leaks(q, pool) == 2
    trial = runner._trial("B", q, [0.0] * 8, 0)
    assert trial["leaks"] == 0 and trial["stats"]["admitted"] == 1
    assert trial["scores"]["strict"]["rank"] is None


def test_replay_counts_only_displacement_caused_by_status_promotion(snapshot):
    q = runner.questions(snapshot, 0)[0]

    def result(text, uid="other"):
        row = ("codex", "/t", "raw", "/work", None, "assistant", text, "box", uid, None, None, 0)
        return row, [None, .01]

    stock = [result(str(i)) for i in range(7)] + [result("real answer", "uid2")]
    pool = [result(f"PR merged: {URL}")] + stock
    count, replay = runner._without_status(q, stock, pool, 1)
    assert count == 1 and replay["strict"]["rank"] == 8
    assert runner._without_status(q, stock, [result(f"Merged {URL} with a schema fix")], 1) == (0, None)
    a = runner._trial("A", q, [0.0] * 8, 0)
    b = runner._trial("B", q, [0.0] * 8, 0)
    a["scores"] = replay
    b["replay"] = deepcopy(replay)
    b["scores"]["strict"] = dict(rank=None, correct_in_first_64=True)
    row = runner._paired(q, {"A": a, "B": b}, 0)
    assert row["strict"]["status_only_displaced"] == ["mrr_at_8", "recall_at_8"]
    b["replay"]["strict"]["rank"] = None
    assert not runner._paired(q, {"A": a, "B": b}, 0)["strict"]["status_only_displaced"]


def test_paired_query_weighted_bootstrap_resamples_whole_topics():
    def row(topic, a, b):
        def score(rank):
            return {"rank": rank, "correct_in_first_64": rank is not None}
        return {"topic": topic, "strict": {"A": score(a), "B": score(b),
                                            "status_only_displaced": []}}

    rows = [row(0, 1, None), row(0, None, 1), row(1, None, 2)]
    assert graph.DRAWS == 10_000
    scores = runner.bootstrap(rows, "strict")
    assert scores == runner.bootstrap(rows, "strict")
    assert scores["paired"]["candidate_recall_at_64"] == dict(
        delta=1/3, wins=2, losses=1, ci95=[0, 1], status_only_displaced=0)
    assert scores["paired"]["mrr_at_8"]["ci95"] == [0, .5]
    assert scores["paired"]["mrr_at_8"]["delta"] == 1/6
    assert scores["paired"]["hit_at_1"]["ci95"] == [0, 0]


def test_gate_thresholds_are_inclusive_but_zero_ci_fails():
    pr = {"queries": 200, "strict": {"paired": {
        "candidate_recall_at_64": {"delta": .08, "ci95": [.001, .12]},
        "mrr_at_8": {"delta": .02, "ci95": [.001, .03]}}}}
    overall = dict(missing_topic=0, missing_answer_roles=0, unqualified_changes=0,
                   visibility_leaks=0, strict={"paired": {"recall_at_8": {"delta": 0},
                                                         "hit_at_1": {"delta": 0}}})
    perf = {"A": dict(warm_p95_ms=100, peak_rss_mib=50), "B": dict(warm_p95_ms=110, peak_rss_mib=58)}
    assert runner.gate(overall, pr, perf)["verdict"] == "PASS"
    for mapping, field, invalid in [
        (pr, "queries", 199), (overall, "missing_topic", 1), (overall, "missing_answer_roles", 1),
        (overall, "unqualified_changes", 1), (overall, "visibility_leaks", 1),
        (perf["B"], "warm_p95_ms", 110.01), (perf["B"], "peak_rss_mib", 58.01),
        (overall["strict"]["paired"]["recall_at_8"], "delta", -.001),
        (overall["strict"]["paired"]["hit_at_1"], "delta", -.001),
        (pr["strict"]["paired"]["candidate_recall_at_64"], "delta", .079),
        (pr["strict"]["paired"]["mrr_at_8"], "delta", .019),
        (pr["strict"]["paired"]["candidate_recall_at_64"], "ci95", [0, .09]),
        (pr["strict"]["paired"]["mrr_at_8"], "ci95", [0, .03]),
    ]:
        with patch.dict(mapping, {field: invalid}):
            assert runner.gate(overall, pr, perf)["verdict"] == "FAIL"
