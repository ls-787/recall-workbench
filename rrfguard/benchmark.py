"""Test duplicate parent scoring and finite-depth RRF on LongMemEval-S."""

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


import re
from collections import Counter

from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from rrfguard import from_documents, fuse, resolve


def rankings(row):
    words = []
    mapping = []
    sessions = []
    names = row["haystack_session_ids"]
    tokenize = re.compile(r"[a-z0-9]+").findall
    for name, messages in zip(names, row["haystack_sessions"], strict=True):
        sessions.append(" ".join(t["content"] for t in messages))
        for turn in messages:
            tokens = tokenize(turn["content"].lower())
            if tokens:
                words.append(tokens)
                mapping.append(name)
    scores = BM25Okapi(words).get_scores(tokenize(row["question"].lower()))
    model = TfidfVectorizer(sublinear_tf=True)
    matrix = model.fit_transform(sessions)
    cosine = (matrix @ model.transform([row["question"]]).T).toarray().ravel()

    def ordered(values, ids):
        return [
            ids[i]
            for i in sorted(
                range(len(ids)), key=lambda i: (-round(float(values[i]), 10), i)
            )
            if values[i] > 1e-10
        ]

    return dict(turn=ordered(scores, mapping), session=ordered(cosine, names))


def quality(record, ids, truth):
    record["any_hit"] += int(bool(set(ids) & truth))
    record["complete"] += int(truth <= set(ids))
    record["relevant"] += len(set(ids) & truth)


def run(path):
    model = EnsembleRetriever(
        retrievers=[RunnableLambda(lambda _: []) for _ in range(2)],
        weights=[1.0, 1.0],
        c=60,
        id_key="parent",
    )

    def native(lists):
        return [d.metadata["parent"] for d in model.weighted_reciprocal_rank(lists)]

    def documents(ids):
        return [Document(page_content="", metadata={"parent": doc}) for doc in ids]

    data = load(path)
    stats = Counter()
    depth_stats = {}
    policies = {
        k: Counter()
        for k in [
            "native_repeated",
            "first_occurrence",
            "compressed",
            "full_first_occurrence",
        ]
    }
    for example in data:
        if example["question_id"].endswith("_abs"):
            stats["skipped"] += 1
            continue
        truth = set(example["answer_session_ids"])
        stats["queries"] += 1
        stats["labeled_sessions"] += len(truth)
        all_lists = rankings(example)

        def request(depth, lists=all_lists):
            return dict(
                k=5,
                channels=[
                    from_documents(
                        name,
                        documents(ids[:depth]),
                        key="parent",
                        complete=len(ids) <= depth,
                    )
                    for name, ids in lists.items()
                ],
            )

        full = fuse(request(max(map(len, all_lists.values()))))
        quality(policies["full_first_occurrence"], full["top"], truth)
        for depth in (5, 10, 20, 40):
            counts = depth_stats.setdefault(str(depth), Counter())
            req = request(depth)
            state = fuse(req)
            difference = set(state["top"]) != set(full["top"])
            stable = state["certificate"]["stable"]
            counts["compared"] += 1
            counts["certified"] += int(stable)
            counts["wrong_certificate"] += int(stable and difference)
            counts["uncertain_changed"] += int(not stable and difference)
            counts["uncertain_unchanged"] += int(not stable and not difference)
            if stable and difference:
                raise ValueError("certified membership changed")
            if depth == 10:
                original = native([documents(c["ids"]) for c in req["channels"]])[:5]
                compressed = [list(dict.fromkeys(c["ids"])) for c in req["channels"]]
                prepared = native([documents(seq) for seq in compressed])[:5]
                control = fuse(
                    dict(
                        k=5,
                        channels=[
                            dict(name=str(i), ids=ids, complete=True)
                            for i, ids in enumerate(compressed)
                        ],
                    )
                )
                stats["original_order_disagreements"] += int(original != state["naive_top"])
                stats["compressed_order_disagreements"] += int(prepared != control["top"])
                stats["repeated_parents"] += int(state["summary"]["repeated_slots"] > 0)
                stats["membership_changed"] += int(set(original) != set(state["top"]))
                stats["winner_changed"] += int(original[:1] != state["top"][:1])
                stats["complete_gained"] += int(
                    truth <= set(state["top"]) and not truth <= set(original)
                )
                stats["complete_lost"] += int(
                    truth <= set(original) and not truth <= set(state["top"])
                )
                for policy, ids in [
                    ("native_repeated", original),
                    ("first_occurrence", state["top"]),
                    ("compressed", prepared),
                ]:
                    quality(policies[policy], ids, truth)

        stats["initial_requests"] += len(all_lists)
        stats["prefix_returned_slots"] += sum(min(5, len(v)) for v in all_lists.values())

        def get(name, limit, lists=all_lists):
            stats["extension_requests"] += 1
            stats["prefix_returned_slots"] += min(limit, len(lists[name]))
            return lists[name][:limit], len(lists[name]) <= limit

        path_result = resolve(request(5), get, page=10, max_rounds=3)
        final = path_result["result"]
        stats["progressive_certified"] += int(final["certificate"]["stable"])
        stats["progressive_wrong_set"] += int(set(final["top"]) != set(full["top"]))
        stats["progressive_slots"] += final["summary"]["raw_slots"]
        stats["fixed_35_slots"] += sum(min(35, len(v)) for v in all_lists.values())
        if final["certificate"]["stable"] and set(final["top"]) != set(full["top"]):
            raise ValueError("invalid progressive certificate")
    if stats["original_order_disagreements"] or stats["compressed_order_disagreements"]:
        raise ValueError(f"native order discrepancy {stats}")
    return dict(
        dataset_sha256=SHA, summary=dict(stats), depths=depth_stats, quality_at_5=policies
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
