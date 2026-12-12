"""Replay two lexical checkpoints and deliberately change only tie order or strict scores."""

import argparse
import hashlib
import json
import math
import random
import subprocess
import tempfile
from itertools import combinations, product
from pathlib import Path

from scipy.stats import kendalltau
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.metrics import jaccard_score
from sklearn.metrics.pairwise import linear_kernel

from driftlens import compare, read_trec

URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json"
SHA = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"


def checksum(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def download(path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / "download"
        subprocess.run(
            ["curl", "-fsSL", "--retry", "2", "--max-time", "240", URL, "-o", target],
            check=True,
        )
        if checksum(target) != SHA:
            raise ValueError("download checksum mismatch")
        target.replace(path)


def encode(row):
    texts = [
        " ".join(t["content"] for t in session) for session in row["haystack_sessions"]
    ]
    ids = row["haystack_session_ids"]
    if len(texts) != len(ids):
        raise ValueError("unpaired sessions")
    pair = []
    for encoder in (
        TfidfVectorizer(),
        HashingVectorizer(n_features=2**14, alternate_sign=False),
    ):
        corpus = encoder.fit_transform(texts)
        query = encoder.transform([row["question"]])
        scores = linear_kernel(query, corpus)[0]
        pair.append(dict(zip(ids, map(float, scores), strict=True)))
    return row["question_id"], pair


def rank(pool, side, scale, reverse=False):
    rows = []
    for qid, models in pool:
        scores = models[side]
        hits = [(d, round(scores[d] * scale)) for d in sorted(scores, reverse=reverse)]
        hits.sort(key=lambda hit: -hit[1])
        rows.append(dict(id=qid, hits=hits, exhaustive=True))
    return rows


def truncated(rows, k):
    return read_trec(
        f"{r['id']} Q0 {d} {i} {s} clipped"
        for r in rows
        for i, (d, s) in enumerate(r["hits"][:k], 1)
    )


def compare_metrics(first, second, k, repeat=None):
    report = compare(first, second, k, control=repeat)
    a = {row["id"]: dict(row["hits"]) for row in first}
    b = {row["id"]: dict(row["hits"]) for row in second}
    checks = 0
    discordant_with_same_topk = 0
    for row in report["queries"]:
        q = row["id"]
        left = set(list(a[q])[:k])
        right = set(list(b[q])[:k])
        both = sorted(left | right)
        observed = jaccard_score(
            [int(d in left) for d in both], [int(d in right) for d in both]
        )
        if abs(row["observed"]["jaccard"] - observed) > 1e-12:
            raise ValueError("scikit-learn set comparison failed")
        if observed == 1 and row["order"]["reversals"]:
            discordant_with_same_topk += 1
        shared = sorted(set(a[q]) & set(b[q]))
        expected = kendalltau(
            [a[q][d] for d in shared], [b[q][d] for d in shared], variant="b"
        ).statistic
        actual = row["order"]["tau_b"]
        if (actual is None and not math.isnan(expected)) or (
            actual is not None
            and (not math.isfinite(expected) or abs(actual - expected) > 1e-12)
        ):
            raise ValueError("SciPy rank comparison failed")
        checks += 2
    s = report["summary"]
    values = {
        key: s[key]
        for key in (
            "paired",
            "observed_changes",
            "forced_changes",
            "tie_compatible",
            "open_boundaries",
            "order_reversals",
            "beyond_control",
        )
        if key in s
    }
    values["same_set_with_shared_pool_reversals"] = discordant_with_same_topk
    values["mean_jaccard"] = round(s["mean_observed_jaccard"], 6)
    return values, checks


def synthetic():
    rng = random.Random(792)
    ambiguous = forced = 0
    total = 0
    for _ in range(600):
        k = rng.randrange(1, 6)
        ids = list("abcdefghijk")

        def generate(ids, k):
            hits = [(d, rng.randrange(3)) for d in rng.sample(ids, rng.randrange(k, 10))]
            return dict(
                id="q", hits=sorted(hits, key=lambda pair: -pair[1]), exhaustive=True
            )

        def legal(row, k):
            hits = row["hits"]
            cutoff = hits[k - 1][1]
            keep = {d for d, v in hits if v > cutoff}
            pool = [d for d, v in hits if v == cutoff]
            return [keep | set(group) for group in combinations(pool, k - len(keep))]

        old, new = generate(ids, k), generate(ids, k)
        observed = compare([old], [new], k)["queries"][0]["bounds"]
        left, right = legal(old, k), legal(new, k)
        changes = [len(x - y) for x, y in product(left, right)]
        total += len(changes)
        for op, field in [(min, "min_replacements"), (max, "max_replacements")]:
            if observed[field] != op(changes):
                raise ValueError("tie bound disagreement")
        ambiguous += int(min(changes) != max(changes))
        forced += int(min(changes) > 0)
    return dict(
        seed=792,
        queries=600,
        set_pairs=total,
        non_singleton_ranges=ambiguous,
        forced_changes=forced,
        disagreements=0,
    )


def run(path):
    if checksum(path) != SHA:
        raise ValueError("dataset checksum mismatch")
    with path.open(encoding="utf8") as stream:
        data = json.load(stream)
    pool = [
        encode(row)
        for row in data
        if len(set(row["haystack_session_ids"])) == len(row["haystack_session_ids"])
    ]
    checks = 0
    output = dict(
        sha256=SHA,
        source_queries=len(data),
        paired=len(pool),
        skipped_duplicate_ids=len(data) - len(pool),
    )
    for precision, scale in [("six_decimals", 1000000), ("two_decimals", 100)]:
        first = rank(pool, 0, scale)
        repeat = rank(pool, 0, scale, True)
        second = rank(pool, 1, scale)
        summaries = {}
        for k in (1, 5, 10):
            metrics, count = compare_metrics(first, second, k, repeat)
            checks += count
            summaries[f"checkpoint_at_{k}"] = metrics
        control, count = compare_metrics(first, repeat, 5)
        checks += count
        if control["forced_changes"] or control["order_reversals"]:
            raise ValueError("tie-only permutation triggered strict drift")
        summaries["reversed_ties_at_5"] = control
        limited = compare(truncated(first, 5), truncated(second, 5), 5)["summary"]
        if limited["open_boundaries"] != len(pool):
            raise ValueError("closed a truncated cutoff")
        summaries["trec_top5_only_open"] = limited["open_boundaries"]
        if scale == 1000000:
            eligible = [
                row
                for row in first
                if row["hits"][0][1] > row["hits"][1][1] > row["hits"][2][1]
            ]
            flipped = []
            for row in eligible:
                hits = row["hits"].copy()
                a, b = hits[:2]
                hits[:2] = [(b[0], a[1]), (a[0], b[1])]
                flipped.append(dict(row, hits=hits))
            reorder, count = compare_metrics(eligible, flipped, 5)
            checks += count
            if reorder["observed_changes"] or reorder["order_reversals"] != len(eligible):
                raise ValueError("order-only change mislabeled")
            summaries["synthetic_top_two_flip_at_5"] = reorder
        output[precision] = summaries
    output.update(
        reference_scalar_checks=checks,
        reference_disagreements=0,
        synthetic_ties=synthetic(),
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        download(args.path)
    result = run(args.path)
    if (
        args.verify
        and json.loads(Path(__file__).with_name("results.json").read_text(encoding="utf8"))
        != result
    ):
        raise SystemExit("reference results changed")
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
