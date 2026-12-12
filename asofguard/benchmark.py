"""Audit synthetic LongMemEval clocks and separately exercise delayed and derived records."""

import argparse
import hashlib
import json
import math
import random
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import networkx as nx
from llama_index.core.evaluation.retrieval.metrics import MRR, HitRate
from rank_bm25 import BM25Okapi

from asofguard import audit, longmemeval

URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json"
SHA = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        target = Path(temp) / "input"
        subprocess.run(
            ["curl", "-fsSL", "--max-time", "240", "--retry", "2", URL, "-o", target],
            check=True,
        )
        if checksum(target) != SHA:
            raise ValueError("checksum mismatch")
        path.hardlink_to(target)


def tokens(text):
    return re.findall("[a-z0-9]+", text.lower())


def rank(sessions, prompt, pool):
    if not pool:
        return []
    scores = BM25Okapi([sessions[i] for i in pool]).get_scores(prompt)
    return [pool[j] for j in sorted(range(len(pool)), key=lambda j: (-scores[j], j))]


def study_graphs():
    def stamp(hour):
        return f"2025-01-01T{hour:02d}:00:00Z"

    rng = random.Random(518)
    totals = Counter()
    for _ in range(200):
        graph = nx.DiGraph()
        records = {}
        for pos in range(24):
            doc = str(pos)
            event = rng.randrange(13)
            known = event + rng.randrange(6)
            sources = rng.sample(list(records), rng.randint(0, min(len(records), 3)))
            records[doc] = dict(
                event_at=stamp(event), known_at=stamp(known), sources=sources
            )
            graph.add_node(doc)
            graph.add_edges_from((doc, parent) for parent in sources)
        queries = [
            dict(id=str(t), as_of=stamp(t), ranked=list(records)) for t in (7, 11, 15)
        ]
        report = audit(dict(documents=records, k=len(records), queries=queries))
        totals["graphs"] += 1
        for q in report["queries"]:
            limit = q["as_of"]
            flagged = {f["document"] for f in q["flags"]}
            for doc in records:
                totals["positions"] += 1
                closure = nx.descendants(graph, doc) | {doc}
                wrong = any(
                    records[d][key] > limit
                    for d in closure
                    for key in ("event_at", "known_at")
                )
                if wrong != (doc in flagged):
                    raise ValueError("NetworkX closure mismatch")
                if wrong:
                    totals["blocked"] += 1
                    if records[doc]["event_at"] > limit:
                        totals["own_event"] += 1
                    elif records[doc]["known_at"] > limit:
                        totals["own_late_write"] += 1
                    else:
                        totals["inherited_only"] += 1
            for flag in q["flags"]:
                for witness in flag["witnesses"]:
                    path = witness["path"]
                    field = witness["field"]
                    if (
                        field not in ("event_at", "known_at")
                        or path[0] != flag["document"]
                        or not nx.is_path(graph, path)
                        or witness["at"] != records[path[-1]][field]
                        or witness["at"] <= limit
                    ):
                        raise ValueError("invalid temporal witness")
                    totals["verified_paths"] += 1
    return dict(seed=518, disagreements=0, **totals)


def run(path):
    if checksum(path) != SHA:
        raise ValueError("checksum mismatch")
    with path.open(encoding="utf8") as f:
        data = json.load(f)
    k = 5
    counts = Counter()
    by_mode = {name: [] for name in ("observed", "retained", "refilled", "rebuilt")}
    reference = (HitRate(), MRR())
    for row in data:
        sessions = [
            tokens(" ".join(message["content"] for message in session))
            for session in row["haystack_sessions"]
        ]
        prompt = tokens(row["question"])
        order = rank(sessions, prompt, list(range(len(sessions))))
        manifest = longmemeval(row, order, k, assume_immediate=True)
        q = audit(manifest)["queries"][0]
        dates = row["haystack_dates"]
        cutoff = row["question_date"]
        # Compare actual upstream minute strings independently of the importer.
        allowed = [i for i, ts in enumerate(dates) if ts <= cutoff]
        permitted = set(allowed)
        future = [i for i in order if i not in permitted]
        compacted = [i for i in order if i in permitted][:k]
        if [order[i - 1] for i in q["refilled_from"]] != compacted:
            raise ValueError("time filter disagrees with source minutes")
        blocked_positions = [j + 1 for j, i in enumerate(order[:k]) if i not in permitted]
        if [f["rank"] for f in q["flags"]] != blocked_positions:
            raise ValueError("unexpected flagged positions")
        counts.update(
            records=1,
            sessions=len(sessions),
            sessions_after_question=len(future),
            after_question_on_later_day=sum(dates[i][:10] > cutoff[:10] for i in future),
            time_ties=dates.count(cutoff),
            questions_with_future_sessions=int(bool(future)),
            queries_flagged_at_k=int(bool(blocked_positions)),
            positions_flagged_at_k=len(blocked_positions),
        )
        if q["first_hit"] is None:
            counts["unjudged"] += 1
            continue
        counts["judged"] += 1
        labels = row["answer_session_ids"]
        ids = row["haystack_session_ids"]
        gold = {i for i, doc in enumerate(ids) if doc in labels}
        if {int(f["document"]) for f in q["label_flags"]} != gold - permitted:
            raise ValueError("flagged label mismatch")
        counts["judged_with_future_labels"] += int(bool(q["label_flags"]))
        counts["judged_all_labels_future"] += int(not (gold & permitted))
        counts["judged_short_after_refill"] += int(len(compacted) < k)
        rebuilt = rank(sessions, prompt, allowed)[:k] if future else order[:k]
        counts["judged_refill_list_differs_from_rebuild"] += int(compacted != rebuilt)
        views = {
            "observed": order[:k],
            "retained": [i if i in permitted else None for i in order[:k]],
            "refilled": compacted,
            "rebuilt": rebuilt,
        }
        for mode, positions in views.items():
            first = next((j for j, i in enumerate(positions, 1) if i in gold), None)
            if mode != "rebuilt" and q["first_hit"][mode] != first:
                raise ValueError("first hit mismatch")
            by_mode[mode].append(first)
            if positions:
                for scorer, expected in zip(
                    reference,
                    [int(first is not None), 1 / first if first else 0.0],
                    strict=True,
                ):
                    actual = scorer.compute(
                        expected_ids=[str(i) for i in gold],
                        retrieved_ids=[
                            str(i) if i is not None else "masked" for i in positions
                        ],
                    ).score
                    if abs(actual - expected) > 1e-12:
                        raise ValueError("LlamaIndex metric disagreement")
                    counts["metric_checks"] += 1
            else:
                counts["empty_lists_excluded_from_library_checks"] += 1
    scores = {}
    for mode, first_hits in by_mode.items():
        scores[mode] = dict(
            hits=sum(i is not None for i in first_hits),
            mrr=round(math.fsum(1 / i for i in first_hits if i) / len(first_hits), 6),
            lost_vs_observed=sum(
                a is not None and b is None
                for a, b in zip(by_mode["observed"], first_hits, strict=True)
            ),
            gained_vs_observed=sum(
                a is None and b is not None
                for a, b in zip(by_mode["observed"], first_hits, strict=True)
            ),
        )
    return dict(
        sha256=SHA,
        k=k,
        clock_sensitivity=dict(counts),
        metric_disagreements=0,
        lexical_scores=scores,
        synthetic_lineage=study_graphs(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        fetch(args.path)
    result = run(args.path)
    if (
        args.verify
        and json.loads(Path(__file__).with_name("results.json").read_text()) != result
    ):
        raise SystemExit("reference results changed")
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
