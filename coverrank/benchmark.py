"""Compare conventional retrieval scores and independent evidence assignments."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json"
SHA = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        out = Path(tmp) / "download"
        subprocess.run(
            ["curl", "-fsSL", "--max-time", "240", "--retry", "2", URL, "-o", out],
            check=True,
        )
        if checksum(out) != SHA:
            raise ValueError("trace checksum mismatch")
        out.replace(path)


def load(path):
    if checksum(path) != SHA:
        raise ValueError("trace checksum mismatch")
    with path.open(encoding="utf8") as f:
        return json.load(f)


import random
import re
from collections import Counter

import numpy as np
from llama_index.core.evaluation.retrieval.metrics import MRR, HitRate, Recall
from rank_bm25 import BM25Okapi
from scipy.optimize import linear_sum_assignment

from coverrank import assemble, audit, coverage, longmemeval


def rank(row):
    def tokens(text):
        return re.findall(r"[a-z0-9]+", text.lower())

    docs = [
        tokens(" ".join(t["content"] for t in session))
        for session in row["haystack_sessions"]
    ]
    values = BM25Okapi(docs).get_scores(tokens(row["question"]))
    return [
        row["haystack_session_ids"][i]
        for i in sorted(range(len(docs)), key=lambda i: (-values[i], i))
    ]


def assignment_study():
    rng = random.Random(407)
    disagreements = checks = conflicts = reusable = 0
    for _ in range(700):
        n = rng.randint(1, 12)
        docs = list(map(str, range(rng.randint(1, 16))))
        need = {
            f"r{i}": rng.sample(docs, rng.randint(1, min(5, len(docs)))) for i in range(n)
        }
        k = rng.randint(1, len(docs))
        src = {d: "s" + str(rng.randint(1, 9)) for d in docs}
        query = dict(id="q", needs=need, ranked=docs, lineage=src)
        result = coverage(query, k)
        independent = coverage(query, k, distinct=False)
        groups = sorted(set(src.values()))
        graph = np.asarray(
            [
                [any(d in candidates and src[d] == g for d in docs[:k]) for g in groups]
                for candidates in need.values()
            ],
            dtype=int,
        )
        a, b = linear_sum_assignment(graph, maximize=True)
        count = int(graph[a, b].sum())
        disagreements += int(count != result["matched"])
        checks += 1
        reusable += int(independent["matched"] == n)
        conflicts += int(independent["matched"] == n and result["matched"] != n)
        blocker = result["blocker"]
        if blocker:
            neighbors = {
                src[d] for name in blocker["needs"] for d in need[name] if d in docs[:k]
            }
            if (
                sorted(neighbors) != blocker["sources"]
                or len(blocker["needs"]) - len(neighbors) != n - count
            ):
                raise ValueError("invalid blocking set")
    if disagreements:
        raise ValueError("assignment mismatch")
    return dict(
        seed=407,
        graphs=checks,
        disagreements=disagreements,
        reusable_complete=reusable,
        blocked_by_independence=conflicts,
    )


def run(path):
    data = load(path)
    truth, skipped = longmemeval(data)
    runs = {r["question_id"]: rank(r) for r in data if r["question_id"] in truth}
    entries = assemble(truth, runs)
    reference = [(HitRate(), "hit"), (Recall(), "coverage"), (MRR(), "reciprocal_rank")]
    checks = failures = 0
    curves = {}
    breakdown = {}
    for k in [1, 3, 5, 10, 20]:
        result = audit(entries, k)
        summary = result["summary"]
        measure = Counter()
        for r in result["queries"]:
            expected = truth[r["id"]]
            retrieved = runs[r["id"]][:k]
            for scorer, key in reference:
                actual = scorer.compute(
                    expected_ids=expected, retrieved_ids=retrieved
                ).score
                failures += int(abs(r[key] - actual) > 1e-12)
                checks += 1
            first = max(runs[r["id"]].index(d) + 1 for d in expected)
            if first != r["first_complete"]:
                raise ValueError("completeness rank mismatch")
            if len(expected) > 1:
                measure["multi"] += 1
                measure["multi_with_hit"] += int(r["hit"])
                measure["multi_complete"] += int(r["status"] == "complete")
        curves[str(k)] = dict(
            hit=summary["with_hit"],
            complete=summary["complete"],
            missing_after_hit=summary["with_hit"] - summary["complete"],
            recall=round(summary["mean_coverage"], 6),
            mrr=round(summary["mrr"], 6),
            **measure,
        )
        if k == 5:
            by_type = {r["question_id"]: r["question_type"] for r in data}
            for row in result["queries"]:
                key = by_type[row["id"]]
                entry = breakdown.setdefault(key, dict(queries=0, hit=0, complete=0))
                entry["queries"] += 1
                entry["hit"] += int(row["hit"])
                entry["complete"] += int(row["status"] == "complete")
    if failures:
        raise ValueError("retrieval metric mismatch")
    return dict(
        sha256=SHA,
        original_queries=len(data),
        answerable=len(entries),
        excluded=len(skipped),
        queries_with_repeat=sum(len(x) != len(set(x)) for x in runs.values()),
        metric_checks=checks,
        disagreements=failures,
        cutoffs=curves,
        by_type_at_5=breakdown,
        synthetic_independence=assignment_study(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("path", type=Path)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    if args.fetch:
        fetch(args.path)
    result = run(args.path)
    if (
        args.verify
        and json.loads(Path(__file__).with_name("results.json").read_text()) != result
    ):
        raise SystemExit("reference results changed")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
