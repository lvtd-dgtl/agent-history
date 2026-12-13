"""Offline graph pilot. Run from a checkout with AGENT_HISTORY_HOME set to a
directory containing a frozen index.db (a standalone copy, without a WAL).

    python scripts/eval_graph.py queries.jsonl --output results.json

Use eval JSONL with session + text expectations, a group and, where available,
a topic (shared by related questions). Repeat --identifier-group to name the
PR and path groups if their names aren't recognized. No labels, transcripts,
topic strings, identifiers, links or pool fingerprints are written.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import resource
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import requests
import sqlite_vec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agent_history import config, embed, evaluate, graph_pilot, search, store, timeaxis

K = 8
ARMS = "ABC"
PAIRS = ("C-B", "C-A", "B-A")
DRAWS = 10_000
SEED = 20261212
CLOCK = "2026-12-13T00:00:00-06:00"
MODEL = "nomic-embed-text"
ENDPOINT = "http://127.0.0.1:11434"


class Invalid(Exception):
    """Safe, label-free failure message for the output manifest."""


def questions(path, now, *, annotate=None):
    # Keep stock eval validation and matching, with a fixed reference for
    # relative dates. Metadata is joined by physical line, including comments.
    with patch.object(timeaxis, "time", SimpleNamespace(time=lambda: now)):
        queries = evaluate.load(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    topics = {}
    for q in queries:
        raw = json.loads(lines[q["line"] - 1])
        group = raw.get("group")
        if not isinstance(group, str) or not group.strip():
            raise Invalid(f'missing group on line {q["line"]}')
        if not all("session" in e and "text" in e for e in q["expect"]):
            raise Invalid(f'expected session and text on line {q["line"]}')
        topic = raw.get("topic", raw.get("topic_id"))
        q["group"] = group
        if annotate:
            topic = annotate(q, raw)
        if topic is None or topic == "":
            topic = group
        q["topic"] = topics.setdefault(topic, len(topics))
    return queries


def _digest(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _open():
    # Never enter reader migration/backfill, CLI triggers or index discovery.
    uri = config.db_path().resolve().as_uri() + "?mode=ro&immutable=1"
    db = sqlite3.connect(uri, uri=True)
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    db.execute("PRAGMA temp_store=MEMORY")
    db.execute("PRAGMA query_only=ON")
    return db


def _snapshot():
    with closing(_open()) as db:
        if store.get_meta(db, "model") != MODEL or not store.fts_enabled(db):
            raise Invalid("snapshot model mismatch or missing FTS")
        return {"chunks": db.execute("SELECT count(*) FROM chunks").fetchone()[0],
                "dimension": int(store.get_meta(db, "dimension"))}


def _model_digest():
    try:
        response = requests.get(ENDPOINT + "/api/tags", timeout=10, allow_redirects=False)
        response.raise_for_status()
        for model in response.json()["models"]:
            if model["name"] in (MODEL, MODEL + ":latest"):
                return model["digest"]
    except (requests.RequestException, ValueError, KeyError, TypeError):
        pass
    raise Invalid("local embedding model unavailable")


def _embedding(q, dimension):
    started = time.perf_counter()
    try:
        vector = embed.embed(q["query"], timeout=60)
        if len(vector) != dimension or not all(map(math.isfinite, vector)):
            raise Invalid("invalid embedding")
    except (embed.EmbedError, TypeError, ValueError, OverflowError):
        raise Invalid(f'embedding failure on line {q["line"]}') from None
    return vector, (time.perf_counter() - started) * 1000


def _rank(hits, expect, *, roles=None):
    # Session labels are canonical UIDs. A matching raw id in an unrelated
    # session must not satisfy the same expectation.
    for i, hit in enumerate(hits, 1):
        if roles is not None and hit["role"] not in roles:
            continue
        if any(hit["session_uid"] == e["session"] and evaluate.matches(hit, e)
               for e in expect):
            return i
    return None


def search_once(q, vector, now, pilot):
    with closing(_open()) as db, \
            patch.object(store, "open_for_read", lambda **kw: db), \
            patch.object(embed, "embed", lambda *a, **kw: vector), \
            patch.object(search, "time", SimpleNamespace(time=lambda: now)):
        start = time.perf_counter()
        hits = search.search_rows(q["query"], k=K, cwd=q["cwd"], agent=q["agent"],
                                  window=q["window"], mode="hybrid", include_facts=False,
                                  _pilot=pilot, **q.get("filters", {}))
        elapsed = 1000 * (time.perf_counter() - start)
    return hits, elapsed


def peak_rss_mib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024**2 if sys.platform == "darwin" else 1024)


def _trial(variant, q, vector, now):
    """One warm local search. Timing excludes IPC, validation and scoring labels."""
    pilot = graph_pilot.Pilot(variant)
    pools = []

    def observe(query, merged):
        pools.append(merged)
        return pilot(query, merged)

    hits, elapsed = search_once(q, vector, now, observe)
    if len(pools) != 1:
        raise Invalid(f'fallback or missing hybrid pool on line {q["line"]}')
    pool = pools[0]
    signature = hashlib.sha256()
    for item in pool:
        signature.update(repr(item).encode())
    first = (search._as_dict((*row, *values))
             for row, values in pool[:graph_pilot.LIMIT])
    return dict(rank=_rank(hits, q["expect"]), pool=signature.digest(),
                correct_in_first_64=_rank(first, q["expect"]) is not None,
                anchored=pilot.anchored, link_triggered=pilot.link_triggered,
                search_ms=elapsed, peak_rss_mib=peak_rss_mib())


def _paired(q, trials, embed_ms):
    if len({t["pool"] for t in trials.values()}) != 1:
        raise Invalid(f'different fused pools on line {q["line"]}')
    ranks = {arm: trials[arm]["rank"] for arm in ARMS}
    if not trials["B"]["anchored"] and len(set(ranks.values())) > 1:
        raise Invalid(f'unanchored rank changed on line {q["line"]}')
    return dict(line=q["line"], group=q["group"], topic=q["topic"], ranks=ranks,
                correct_in_first_64=trials["A"]["correct_in_first_64"],
                anchored=trials["B"]["anchored"], link_triggered=trials["C"]["link_triggered"],
                latency_ms={arm: round(trials[arm]["search_ms"] + embed_ms, 4) for arm in ARMS})


def run_queries(queries, now, snapshot, *, arms=ARMS, trial_fn=_trial, pair_fn=_paired):
    # Fresh interpreters keep high-water RSS independent. One local embedding
    # per question, sequential searches in rotating order to share cache effects.
    rows = []
    rss = dict.fromkeys(arms, 0)
    with ExitStack() as stack:
        workers = {a: stack.enter_context(ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn"))) for a in arms}
        for arm in arms:
            if workers[arm].submit(_snapshot).result() != snapshot:
                raise Invalid(f"snapshot changed before {arm}")
        try:
            for i, q in enumerate([queries[0], *queries]):  # one discarded warmup
                vector, embed_ms = _embedding(q, snapshot["dimension"])
                trials = {}
                shift = (i - 1) % len(arms)
                for arm in arms[shift:] + arms[:shift]:
                    trial = workers[arm].submit(trial_fn, arm, q, vector, now).result()
                    rss[arm] = max(rss[arm], trial["peak_rss_mib"])
                    trials[arm] = trial
                row = pair_fn(q, trials, embed_ms)
                if i:
                    rows.append(row)
        finally:
            for arm in arms:
                if workers[arm].submit(_snapshot).result() != snapshot:
                    raise Invalid(f"snapshot changed after {arm}")
    perf = {}
    for arm in arms:
        times = sorted(r["latency_ms"][arm] for r in rows)
        perf[arm] = {"warm_p95_ms": times[math.ceil(.95 * len(times)) - 1],
                     "peak_rss_mib": round(rss[arm], 4)}
    return rows, perf


def reciprocal(rank):
    return 1 / rank if rank else 0.0


def bootstrap(rows):
    """Resample whole topics with replacement, retaining every paired query.

    Sum gains and query counts separately so that unequal cluster sizes
    estimate query-weighted MRR, just as in the observed results.
    """
    topics = defaultdict(list)
    for row in rows:
        topics[row["topic"]].append(row["ranks"])
    blocks = []
    for ranks in topics.values():
        sums = {a: sum(reciprocal(r[a]) for r in ranks) for a in ARMS}
        blocks.append((len(ranks), *(sums[p[0]] - sums[p[2]] for p in PAIRS)))
    rng = random.Random(SEED)
    samples = {p: [] for p in PAIRS}
    for _ in range(DRAWS):
        draw = rng.choices(blocks, k=len(blocks))
        count, *gains = map(sum, zip(*draw))
        for pair, gain in zip(PAIRS, gains):
            samples[pair].append(gain / count)
    out = {}
    for i, pair in enumerate(PAIRS, 1):
        values = sorted(samples[pair])
        x, y = pair[0], pair[2]
        out[pair] = {
            "delta_mrr_at_8": sum(b[i] for b in blocks) / len(rows),
            "ci95": [values[DRAWS // 40 - 1], values[DRAWS - DRAWS // 40 - 1]],
            "lost_first": sum(r["ranks"][y] == 1 and r["ranks"][x] != 1 for r in rows),
            "lost_recall": sum(r["ranks"][y] is not None and r["ranks"][x] is None
                               for r in rows),
        }
    return out


def summarize(rows):
    if not rows:
        return None
    metrics = {}
    for arm in ARMS:
        score = evaluate.score([r["ranks"][arm] for r in rows], K)
        metrics[arm] = {"hit_at_1": score["hit_at_1"], "recall_at_8": score["recall_at_k"],
                        "mrr_at_8": score["mrr"]}
    return {"queries": len(rows), "topics": len({r["topic"] for r in rows}),
            "anchored": sum(r["anchored"] for r in rows),
            "correct_in_first_64": sum(r["correct_in_first_64"] for r in rows),
            "link_triggered": sum(r["link_triggered"] for r in rows),
            "variants": metrics, "paired": bootstrap(rows)}


def identifier_groups(groups, requested):
    if requested:
        if set(requested) - set(groups):
            raise Invalid("unknown identifier group")
        return sorted(set(requested))
    return sorted(g for g in groups if set(g.lower().replace("-", "_").split("_"))
                  & {"pr", "prs", "file", "files", "path", "paths", "pull"})


def frozen_run(args, manifest, *, load_questions=questions, **options):
    if not os.environ.get("AGENT_HISTORY_HOME"):
        raise Invalid("set AGENT_HISTORY_HOME to the frozen copy")
    now = timeaxis.instant(args.now)
    if not math.isfinite(now):
        raise Invalid("invalid frozen clock")
    queries = load_questions(args.queries, now)
    manifest.update(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        model=MODEL, clock=timeaxis.iso(now), timezone=os.environ["TZ"],
        input_sha256=_digest(args.queries),
        filters={"k": K, "mode": "hybrid", "sort": "relevance", "include_facts": False,
                 "recency": None, "per_session": None, "subagents": "include",
                 "per_query": ["cwd", "agent", "since", "until"]},
        bootstrap={"draws": DRAWS, "seed": SEED, "unit": "topic or topic_id, else group",
                   "interval": "paired percentile 95%, nearest rank"},
        latency="warm search plus shared local embedding, rotating order, nearest-rank p95",
        memory="peak RSS per isolated search worker, MiB",
    )
    snapshot = _snapshot()
    manifest.update(chunks_before=snapshot["chunks"], dimension=snapshot["dimension"])
    if snapshot["chunks"] != args.expected_chunks:
        raise Invalid("unexpected chunk count before run")
    manifest["snapshot_sha256"] = _digest(config.db_path())
    try:
        manifest["model_digest"] = _model_digest()
        rows, perf = run_queries(queries, now, snapshot, **options)
        if _model_digest() != manifest["model_digest"]:
            raise Invalid("embedding model changed")
    finally:
        manifest["chunks_after"] = _snapshot()["chunks"]
        if (manifest["chunks_after"] != args.expected_chunks
                or _digest(config.db_path()) != manifest["snapshot_sha256"]):
            raise Invalid("snapshot changed during run")
    return rows, perf


def evaluate_file(args, manifest):
    def load(path, now):
        queries = questions(path, now)
        groups = sorted({q["group"] for q in queries})
        manifest["identifier_groups"] = identifier_groups(groups, args.identifier_group)
        return queries

    manifest.update(
        weights={"exact": graph_pilot.EXACT, "assistant": graph_pilot.ASSISTANT,
                 "link": graph_pilot.LINK, "seconds": graph_pilot.SECONDS,
                 "limit": graph_pilot.LIMIT},
    )
    rows, perf = frozen_run(args, manifest, load_questions=load)
    groups = sorted({q["group"] for q in rows})
    identifiers = manifest["identifier_groups"]
    return {"valid": True, "performance": perf, "queries": rows,
            "overall": summarize(rows),
            "identifiers": summarize([r for r in rows if r["group"] in identifiers]),
            "by_group": {g: summarize([r for r in rows if r["group"] == g]) for g in groups}}


def argument_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("queries", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-chunks", type=int, default=209665)
    parser.add_argument("--now", default=CLOCK, help="fixed ISO datetime")
    return parser


def run_cli(parser, argv, evaluate_fn):
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("choose a new output file")
    os.environ.update(OLLAMA_URL=ENDPOINT, AGENT_HISTORY_MODEL=MODEL, NO_PROXY="*",
                      no_proxy="*", TZ="America/Chicago")
    time.tzset()
    manifest = {}
    try:
        result = evaluate_fn(args, manifest)
    except Invalid as exc:
        result = {"valid": False, "reason": str(exc)}
    except (evaluate.EvalError, sqlite3.Error, OSError, ValueError, TypeError) as exc:
        # Do not echo an exception that may contain a label or query.
        result = {"valid": False, "reason": type(exc).__name__}
    result["manifest"] = manifest
    # Exclusive creation avoids overwriting labels or the index by mistake.
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    if not result["valid"]:
        print("invalid run:", result["reason"], file=sys.stderr)
    return result


def main(argv=None):
    parser = argument_parser(__doc__)
    parser.add_argument("--identifier-group", action="append")
    result = run_cli(parser, argv, evaluate_file)
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
