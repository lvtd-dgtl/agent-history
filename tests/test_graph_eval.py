"""The graph runner must fail closed and keep related asks paired."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from unittest.mock import patch

import pytest

from agent_history import config, embed, store, timeaxis

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_graph as runner


def item(**kw):
    return {"query": "src/mail.py", "group": "file", "topic": "mail delivery",
            "expect": [{"session": "uid", "text": "accepts a subject"}], **kw}


def write(path, *items):
    path.write_text("# fixture\n\n" + "".join(json.dumps(q) + "\n" for q in items))
    return path


def test_clock_labels_and_topic_clusters(tmp_path):
    path = write(tmp_path / "questions", item(since="24h", until="now", topic=0),
                 item(group="pr", topic=0), item(topic="another"))
    now = timeaxis.instant(runner.CLOCK)
    queries = runner.questions(path, now)
    assert queries[0]["window"] == timeaxis.Window(now - 86400, now)
    assert [r["line"] for r in queries] == [3, 4, 5]
    assert [r["topic"] for r in queries] == [0, 0, 1]
    hit = {"session_uid": "other", "session_id": "uid", "text": "accepts a subject"}
    assert runner._rank([hit], queries[0]["expect"]) is None
    assert runner._rank([hit, dict(hit, session_uid="uid")], queries[0]["expect"]) == 2
    path = write(path, item(expect="text alone"))
    with pytest.raises(runner.Invalid, match="session and text"):
        runner.questions(path, now)


def test_cluster_resampling_is_paired_and_query_weighted():
    # The first cluster's two opposite changes always cancel. Drawing
    # single questions would produce negative resamples.
    rows = [{"topic": 0, "ranks": {"A": 1, "B": None, "C": None}},
            {"topic": 0, "ranks": {"A": None, "B": 1, "C": 1}},
            {"topic": 1, "ranks": {"A": None, "B": 2, "C": 2}}]
    result = runner.bootstrap(rows)
    assert runner.DRAWS == 10_000
    assert result == runner.bootstrap(rows)
    assert result["C-B"]["ci95"] == [0, 0]
    for pair in ("C-A", "B-A"):
        assert result[pair] == dict(delta_mrr_at_8=1/6, ci95=[0, .5],
                                    lost_first=1, lost_recall=1)


def test_mismatched_pools_and_unanchored_rank_changes_are_invalid():
    trials = {a: dict(rank=1, pool=b"same", anchored=False) for a in runner.ARMS}
    trials["B"]["pool"] = b"different"
    with pytest.raises(runner.Invalid, match="different fused pools"):
        runner._paired(item(line=1), trials, 0)
    trials["B"].update(pool=b"same", rank=2)
    with pytest.raises(runner.Invalid, match="unanchored rank changed"):
        runner._paired(item(line=1), trials, 0)


@pytest.fixture
def snapshot(fake_embed, tmp_path, monkeypatch):
    if not store.extensions_supported():
        pytest.skip("sqlite-vec unavailable")
    db, _ = store.open_for_write()
    for i, text in enumerate(("Update src/mail.py", "Mail accepts a subject")):
        store.insert_chunk(db, agent="codex", origin="/t/s", session_id="s",
                           session_uid="uid", cwd="/work", machine="box",
                           timestamp=f"2026-12-01T12:0{i}:00Z", role=("user", "assistant")[i],
                           text=text, content_hash=str(i), vector=[0.0]*8)
    db.commit()
    db.close()
    path = write(tmp_path / "queries.jsonl", item(), item(group="decision", query="subject"))
    monkeypatch.setattr(runner, "_model_digest", lambda: "local-test")
    with patch.dict(os.environ):
        yield path
    time.tzset()


def test_read_only_and_fallback(snapshot, monkeypatch):
    with runner.closing(runner._open()) as db:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.execute("DELETE FROM chunks")
    q = runner.questions(snapshot, 0)[0]
    monkeypatch.setattr(store, "fts_enabled", lambda db: False)
    with pytest.raises(runner.Invalid, match="fallback"):
        runner._trial("C", q, [0.0]*8, 0)


def test_embedding_failure_is_invalid_json(snapshot, tmp_path, monkeypatch):
    def fail(*args, **kw):
        raise embed.EmbedError("sensitive detail")

    monkeypatch.setattr(embed, "embed", fail)
    output = tmp_path / "invalid.json"
    assert runner.main([str(snapshot), "--output", str(output), "--expected-chunks", "2"]) == 1
    data = json.loads(output.read_text())
    assert not data["valid"] and "embedding failure" in data["reason"]
    assert data["manifest"]["chunks_after"] == 2
    assert "sensitive detail" not in output.read_text()


def test_all_arms_one_embedding_per_question_and_no_raw_labels(snapshot, fake_embed, tmp_path):
    output = tmp_path / "report.json"
    before = runner._digest(config.db_path())
    assert runner.main([str(snapshot), "--output", str(output), "--expected-chunks", "2"]) == 0
    assert len(fake_embed) == 3  # two questions + one warmup
    report = json.loads(output.read_text())
    assert report["valid"] is True
    assert report["manifest"]["snapshot_sha256"] == before == runner._digest(config.db_path())
    assert report["manifest"]["chunks_before"] == report["manifest"]["chunks_after"] == 2
    assert report["identifiers"]["queries"] == 1
    assert report["overall"]["correct_in_first_64"] == 2
    assert report["by_group"]["file"]["link_triggered"] == 1
    assert report["by_group"]["decision"]["anchored"] == 0
    assert set(report["queries"][0]["ranks"]) == set(report["performance"]) == set("ABC")
    assert all(p["warm_p95_ms"] > 0 and p["peak_rss_mib"] > 0
               for p in report["performance"].values())
    assert all(value not in output.read_text() for value in
               ("src/mail.py", "mail delivery", "accepts a subject", "uid"))
