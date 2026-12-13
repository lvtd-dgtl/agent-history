"""Offline stock (A) vs bounded PR lookup (B) at k=8.

    AGENT_HISTORY_HOME=/path/to/frozen-copy python scripts/eval_pr_lookup.py \
        questions.jsonl --output results.json

Use group "pr" for the primary comparison. Each JSONL row needs group, topic,
answer_roles ["assistant"], and one or more session + text expectations.
Legacy dev files may omit topic and answer_roles, which disables a gate pass.
Only counts, anonymized line/topic numbers, ranks, timings and the manifest
leave the workers in the report. A failed gate is a valid measurement.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict
import hashlib
import json
import math
import random
import re
import time

import eval_graph as graph
from agent_history import pr_lookup, search, sessions, store

ARMS = "AB"
POLICIES = ("strict", "lenient")
METRICS = ("candidate_recall_at_64", "mrr_at_8", "hit_at_1", "recall_at_8")
FILTERS = ("machine", "exclude_machine", "roles", "exclude_agent", "subagents", "min_chars")


def _annotate(q, raw):
    # This is an evidence restriction, never a search-time role filter.
    roles = raw.get("answer_roles", ["assistant"])
    if roles != ["assistant"]:
        raise graph.Invalid(f'invalid assistant evidence policy on line {q["line"]}')
    q["answer_roles"] = roles
    q["filters"] = {k: raw[k] for k in FILTERS if k in raw}
    topic = raw.get("topic")
    if topic is not None and (not isinstance(topic, (str, int)) or not str(topic).strip()):
        raise graph.Invalid(f'invalid topic on line {q["line"]}')
    q["missing_topic"] = topic is None
    q["missing_roles"] = "answer_roles" not in raw
    # A separate namespace prevents legacy group defaults colliding with a topic.
    return ("group", q["group"]) if topic is None else ("topic", topic)


def questions(path, now):
    queries = graph.questions(path, now, annotate=_annotate)
    # _ROW_COLS already provides canonical hit UIDs. Resolve labels once on
    # the same snapshot. An ambiguous raw id must never match unrelated UIDs.
    resolved = {}
    with closing(graph._open()) as db:
        for q in queries:
            q["resolved_aliases"] = 0
            for label in q["expect"]:
                value = label["session"]
                if value not in resolved:
                    resolved[value] = sessions.resolve_session(db, value) or value
                label["session"] = resolved[value]
                q["resolved_aliases"] += value != resolved[value]
    return queries


def _rank(hits, q, policy):
    # Preserve positions of non-assistant rows in both denominators.
    roles = q["answer_roles"] if policy == "strict" else None
    return graph._rank(hits, q["expect"], roles=roles)


def _scores(candidates, hits, q):
    return {policy: {"rank": _rank(hits, q, policy),
                     "correct_in_first_64": _rank(candidates, q, policy) is not None}
            for policy in POLICIES}


# Conservative status-only proxy. Require an explicit lifecycle/check word,
# no answer match and no other substantive words after removing PR references.
_STATUS = set("open opened merged closed pending draft ready approved passing passed failed "
              "green red queued running waiting created pushed checks ci reviewed".split())
_FILLER = set("pr pull request is was has been now the a an i it this for in on at to and "
              "all are successfully status review by github here link done".split())


def _status_only(hit, q):
    if graph._rank([hit], q["expect"]):
        return False
    words = set(re.findall(r"[^\W\d_]+", pr_lookup._REF.sub(" ", hit["text"]).lower()))
    return bool(words & _STATUS) and words <= _STATUS | _FILLER


def _as_hits(pool):
    return [search._as_dict((*row, *values)) for row, values in pool[:pr_lookup.LIMIT]]


def _without_status(q, stock, pool, admitted):
    """Undo only status promotions, returning those rows to their stock slots."""
    prefix = [item for item, hit in zip(pool, _as_hits(pool[:admitted]))
              if not _status_only(hit, q)]
    count = admitted - len(prefix)
    if not count:
        return 0, None
    promoted = {r for r, _ in prefix}
    candidates = _as_hits(prefix + [item for item in stock if item[0] not in promoted])
    hits = search._order(candidates[:graph.K], "relevance")
    return count, _scores(candidates, hits, q)


def _visibility_leaks(q, pool):
    opts = q["filters"]
    filters = search.make_filters(**{k: opts[k] for k in FILTERS[2:] if k in opts})
    agents = store.agent_set(q["agent"]) - {"fact"}
    rows = [row for row, _ in pool[:pr_lookup.LIMIT]]
    visible = store._filter(rows, cwd=q["cwd"], agent=",".join(agents),
                            window=q["window"], filters=filters, machine=opts.get("machine"),
                            exclude_machine=opts.get("exclude_machine"))
    return len(rows) - len(visible)


def _signature(items):
    digest = hashlib.sha256()
    for item in items:
        digest.update(json.dumps(item, ensure_ascii=False, allow_nan=False).encode())
    return digest.digest()


def _trial(arm, q, vector, now):
    pools = []
    pilot = pr_lookup.Lookup(arm == "B", lambda *args: pools.append(args))
    # Include opening/closing the immutable local connection. The parent
    # adds the shared embedding time, excluding IPC and all scoring work.
    start = time.perf_counter()
    hits, _ = graph.search_once(q, vector, now, pilot)
    elapsed = (time.perf_counter() - start) * 1000
    if len(pools) != 1:
        raise graph.Invalid(f'fallback or missing hybrid pool on line {q["line"]}')
    stock, pool, stats = pools[0]
    candidates = _as_hits(pool)
    if hits != search._order(candidates[:graph.K], "relevance"):
        raise graph.Invalid(f'unexpected final ordering on line {q["line"]}')
    status_count, replay = _without_status(q, stock, pool, stats.admitted)
    return dict(search_ms=elapsed, peak_rss_mib=graph.peak_rss_mib(),
                stock=_signature(stock), candidates=_signature(pool[:pr_lookup.LIMIT]),
                hits=_signature(hits), leaks=_visibility_leaks(q, pool), stats=asdict(stats),
                scores=_scores(candidates, hits, q), status_count=status_count, replay=replay)


def _values(score):
    rank = score["rank"]
    return (int(score["correct_in_first_64"]), graph.reciprocal(rank),
            int(rank == 1), int(rank is not None))


def _paired(q, trials, embed_ms):
    a, b = trials["A"], trials["B"]
    if a["stock"] != b["stock"]:
        raise graph.Invalid(f'different fused pools on line {q["line"]}')
    qualified = pr_lookup.reference(q["query"]) is not None
    identical = a["hits"] == b["hits"] and a["candidates"] == b["candidates"]
    if not qualified and b["stats"]["fired"]:
        raise graph.Invalid(f'unqualified lookup fired on line {q["line"]}')
    if (not qualified or not b["stats"]["admitted"]) and not identical:
        raise graph.Invalid(f'bypass changed output on line {q["line"]}')
    row = dict(line=q["line"], group=q["group"], topic=q["topic"],
               missing_topic=q["missing_topic"], missing_roles=q["missing_roles"],
               resolved_aliases=q["resolved_aliases"], qualified=qualified,
               identical=identical, visibility_leaks=a["leaks"] + b["leaks"],
               lookup=b["stats"], status_only_promoted=b["status_count"],
               latency_ms={arm: round(trials[arm]["search_ms"] + embed_ms, 4) for arm in ARMS})
    for policy in POLICIES:
        scores = {arm: trials[arm]["scores"][policy] for arm in ARMS}
        # A loss counts only when undoing the status promotions restores it.
        replay = (b["replay"] or b["scores"])[policy]
        scores["status_only_displaced"] = [
            name for name, before, after, restored in zip(
                METRICS, _values(scores["A"]), _values(scores["B"]), _values(replay))
            if after < before <= restored
        ]
        row[policy] = scores
    return row


def bootstrap(rows, policy):
    """Paired B-A percentile intervals. Draw whole topics with replacement,
    keeping every question in a sampled topic, including all bypasses.
    """
    grouped = defaultdict(list)
    scores = {arm: [_values(row[policy][arm]) for row in rows] for arm in ARMS}
    changes = []
    for row, a, b in zip(rows, scores["A"], scores["B"]):
        delta = tuple(y - x for x, y in zip(a, b))
        grouped[row["topic"]].append(delta)
        changes.append(delta)
    blocks = [(len(group), *map(math.fsum, zip(*group))) for group in grouped.values()]
    rng = random.Random(graph.SEED)
    samples = [[] for _ in METRICS]
    for _ in range(graph.DRAWS):
        draw = rng.choices(blocks, k=len(blocks))
        count, *sums = map(math.fsum, zip(*draw))
        for sample, gain in zip(samples, sums):
            sample.append(gain / count)
    paired = {}
    for name, values, sample in zip(METRICS, zip(*changes), samples):
        sample.sort()
        paired[name] = dict(delta=math.fsum(values) / len(rows),
                            ci95=[sample[graph.DRAWS // 40 - 1],
                                  sample[graph.DRAWS - graph.DRAWS // 40 - 1]],
                            wins=sum(v > 0 for v in values), losses=sum(v < 0 for v in values),
                            status_only_displaced=sum(
                                name in row[policy]["status_only_displaced"] for row in rows))
    variants = {arm: {name: math.fsum(values) / len(rows)
                      for name, values in zip(METRICS, zip(*scores[arm]))}
                for arm in ARMS}
    return {"variants": variants, "paired": paired}


def summarize(rows):
    bypasses = Counter(r["lookup"]["bypass"] for r in rows if r["lookup"]["bypass"])
    return dict(queries=len(rows), topics=len({r["topic"] for r in rows}),
                missing_topic=sum(r["missing_topic"] for r in rows),
                missing_answer_roles=sum(r["missing_roles"] for r in rows),
                resolved_aliases=sum(r["resolved_aliases"] for r in rows),
                unqualified=sum(not r["qualified"] for r in rows),
                unqualified_changes=sum(not r["qualified"] and not r["identical"] for r in rows),
                visibility_leaks=sum(r["visibility_leaks"] for r in rows),
                lookups_fired=sum(r["lookup"]["fired"] for r in rows),
                lookups_admitted=sum(bool(r["lookup"]["admitted"]) for r in rows),
                rows_promoted=sum(r["lookup"]["admitted"] for r in rows),
                status_only_promoted=sum(r["status_only_promoted"] for r in rows),
                bypasses=dict(bypasses),
                **{policy: bootstrap(rows, policy) for policy in POLICIES})


def gate(overall, pr, perf):
    """Strict scores decide. Never pool performance across targets."""
    paired = pr["strict"]["paired"] if pr else {}
    aggregate = overall["strict"]["paired"]
    p95 = round(perf["B"]["warm_p95_ms"] - perf["A"]["warm_p95_ms"], 4)
    rss = round(perf["B"]["peak_rss_mib"] - perf["A"]["peak_rss_mib"], 4)
    checks = {
        "200_pr_queries": bool(pr and pr["queries"] == 200),
        "explicit_topics_and_roles": not (overall["missing_topic"] or overall["missing_answer_roles"]),
        "aggregate_recall_at_8": aggregate["recall_at_8"]["delta"] >= 0,
        "aggregate_hit_at_1": aggregate["hit_at_1"]["delta"] >= 0,
        "identical_unqualified": overall["unqualified_changes"] == 0,
        "zero_visibility_leaks": overall["visibility_leaks"] == 0,
        "p95_increase_at_most_10_ms": p95 <= 10,
        "rss_increase_at_most_8_mib": rss <= 8,
    }
    for name, threshold in (("candidate_recall_at_64", .08), ("mrr_at_8", .02)):
        checks[f"pr_{name}_gain"] = bool(pr and paired[name]["delta"] >= threshold)
        checks[f"pr_{name}_ci_above_zero"] = bool(pr and paired[name]["ci95"][0] > 0)
    return dict(verdict="PASS" if all(checks.values()) else "FAIL", checks=checks,
                policy="strict", delta_p95_ms=p95, delta_peak_rss_mib=rss)


def evaluate_file(args, manifest):
    manifest.update(
        lookup={"raw_limit": pr_lookup.RAW_LIMIT, "verified_limit": pr_lookup.MAX_VERIFIED,
                "fused_limit": pr_lookup.LIMIT, "per_source": graph.K * 10},
        scoring="canonical uid + text, strict requires assistant, lenient accepts any role",
        status_only="lifecycle/check vocabulary only, no label match, replay without promotion",
    )
    rows, perf = graph.frozen_run(args, manifest, load_questions=questions,
                                  arms=ARMS, trial_fn=_trial, pair_fn=_paired)
    manifest["latency"] = "warm search including DB open/close + shared embedding, rotating order, nearest-rank p95"
    manifest["bootstrap"]["unit"] = "topic (legacy dev only: group if missing)"
    manifest["filters"]["per_query"].extend(FILTERS)
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    overall = summarize(rows)
    by_group = {name: summarize(group) for name, group in groups.items()}
    return {"valid": True, "performance": perf, "queries": rows,
            "overall": overall, "by_group": by_group,
            "gate": gate(overall, by_group.get("pr"), perf)}


def main(argv=None):
    report = graph.run_cli(graph.argument_parser(__doc__), argv, evaluate_file)
    if not report["valid"]:
        print("FAIL (invalid run)")
        return 1
    decision = report["gate"]
    print(decision["verdict"], *(key for key, passed in decision["checks"].items() if not passed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
