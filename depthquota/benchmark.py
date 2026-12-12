"""Replay candidate budgets on disjoint LongMemEval-S questions with LangChain."""

import argparse
import hashlib
import itertools
import json
import re
import subprocess
import tempfile
from pathlib import Path

from langchain_classic.retrievers.merger_retriever import MergerRetriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi

from depthquota import capture, plan

URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json"
SHA = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
NAMES = ("all", "assistant", "user")
BUDGETS = (3, 6, 9, 12)


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path, fetch):
    if fetch and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            out = Path(tmp) / "input"
            subprocess.run(
                ["curl", "-fsSL", "--max-time", "240", "--retry", "2", URL, "-o", out],
                check=True,
            )
            if checksum(out) != SHA:
                raise ValueError("unexpected corpus checksum")
            path.hardlink_to(out)
    if checksum(path) != SHA:
        raise ValueError("unexpected corpus checksum")
    with path.open(encoding="utf8") as f:
        return json.load(f)


def split(records):
    # A repeated supporting session may have a different ID on another question.
    # Keep components connected by positive IDs or by positive dialogue content together.
    parent = {r["question_id"]: r["question_id"] for r in records}
    first = {}

    def root(q):
        while q != parent[q]:
            q = parent[q]
        return q

    for row in records:
        key = row["question_id"]
        labels = set(row["answer_session_ids"])
        signatures = []
        for doc, turns in zip(
            row["haystack_session_ids"], row["haystack_sessions"], strict=True
        ):
            if doc in labels:
                body = [(t["role"], t["content"]) for t in turns]
                signatures += [
                    ("id", doc),
                    ("dialogue", hashlib.sha256(json.dumps(body).encode()).digest()),
                ]
        for token in signatures:
            a, b = root(key), root(first.setdefault(token, key))
            parent[max(a, b)] = min(a, b)
    return {k: root(k) for k in parent}


def branch_runs(row):
    def tokens(text):
        return re.findall(r"[a-z0-9]+", text.lower())

    query = tokens(row["question"])
    docs = row["haystack_session_ids"]
    sessions = [
        [(m["role"], tokens(m["content"])) for m in s] for s in row["haystack_sessions"]
    ]
    runs = {}
    shards = {n: [] for n in NAMES}
    for name in NAMES:
        index = [
            [t for role, words in s if name == "all" or name == role for t in words]
            for s in sessions
        ]
        scores = BM25Okapi(index).get_scores(query)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        runs[name] = [Document(id=docs[i], page_content="") for i in order[: max(BUDGETS)]]
        if name == "all":
            # Simulated filtered replicas of this exact same global ranking.
            for i in order:
                bucket = (
                    int.from_bytes(hashlib.sha256(docs[i].encode()).digest(), "big") % 5
                )
                for n, keep in zip(
                    NAMES, (bucket <= 2, bucket in (2, 3), bucket == 4), strict=True
                ):
                    if keep:
                        shards[n].append(Document(id=docs[i], page_content=""))
    return runs, shards


class Prefix(BaseRetriever):
    rows: dict[str, list[Document]]
    depth: int

    def _get_relevant_documents(self, query, *, run_manager):
        return self.rows[query][: self.depth]


def observed(rows, depths):
    # The merger and its child invocations are real. Only the stored retrievals are replayed.
    children = [
        Prefix(
            rows={
                r["id"]: [Document(id=d, page_content="") for d in r["runs"][name]]
                for r in rows
            },
            depth=k,
        )
        for name, k in depths.items()
        if k
    ]
    merger = MergerRetriever(retrievers=children)
    count = duplicates = fetched = 0
    for row in rows:
        ids = [d.id for d in merger.invoke(row["id"])]
        if len(ids) != sum(min(k, len(row["runs"][n])) for n, k in depths.items()):
            raise ValueError("unexpected merged depth")
        count += len(set(ids).intersection(row["relevant"]))
        duplicates += len(ids) - len(set(ids))
        fetched += len(ids)
    return dict(depths=depths, recovered=count, duplicate_slots=duplicates, fetched=fetched)


def controls(train, budget, equal):
    # Independent exhaustive check with ordinary sets instead of prefix masks.
    union = []
    additive = []
    single = []
    for depths in itertools.product(range(budget + 1), repeat=len(NAMES)):
        if sum(depths) > budget:
            continue
        actual = separate = 0
        for row in train:
            hits = [
                set(row["runs"][n][:k]).intersection(row["relevant"])
                for n, k in zip(NAMES, depths, strict=True)
            ]
            actual += len(set.union(*hits))
            separate += sum(map(len, hits))
        tie = (sum(depths), depths != tuple(equal.values()), depths)
        union.append((-actual, *tie))
        additive.append((-separate, *tie))
        if sum(bool(k) for k in depths) == 1 and sum(depths) == budget:
            single.append((-actual, *tie))

    def best(pool):
        return dict(zip(NAMES, min(pool)[-1], strict=True))

    return best(union), best(additive), best(single), len(union)


def run(data):
    rows = [r for r in data if not r["question_id"].endswith("_abs")]
    groups = split(rows)
    train, test, replica_train, replica_test = [], [], [], []
    for row in rows:
        key = row["question_id"]
        group = groups[key]
        holdout = int.from_bytes(hashlib.sha256(group.encode()).digest(), "big") % 3 == 0
        runs, shards = branch_runs(row)
        labels = sorted(set(row["answer_session_ids"]))
        (test if holdout else train).append(capture(key, group, labels, runs))
        (replica_test if holdout else replica_train).append(
            capture(key, group, labels, shards, exhausted=NAMES)
        )

    def size(items):
        return dict(
            groups=len({r["group"] for r in items}),
            questions=len(items),
            positives=sum(len(r["relevant"]) for r in items),
        )

    return dict(
        sha256=SHA,
        excluded_abstentions=len(data) - len(rows),
        calibration=size(train),
        holdout=size(test),
        by_role=experiment(train, test),
        filtered_replicas=experiment(replica_train, replica_test, replicas=True),
    )


def experiment(train, test, replicas=False):
    results = {}
    for budget in BUDGETS:
        baseline = {name: budget // 3 for name in NAMES}
        spec = dict(
            budget=budget,
            baseline=baseline,
            channels={name: {"max": budget} for name in NAMES},
            calibration=train,
        )
        frozen = plan(spec)
        correct, additive, single, checked = controls(train, budget, baseline)
        if frozen["policy"] != correct or frozen["feasible_plans"] != checked:
            raise ValueError("independent grid disagrees")
        report = plan(spec, test)
        if frozen != {k: v for k, v in report.items() if k != "holdout"}:
            raise ValueError("holdout changed fit")
        held = report["holdout"]
        metrics = {}
        for name, depths in (
            ("baseline", baseline),
            ("policy", correct),
            ("additive", additive),
            ("single", single),
        ):
            value = observed(test, depths)
            if name in held and any(
                value[k] != held[name][k]
                for k in ("recovered", "duplicate_slots", "fetched")
            ):
                raise ValueError("LangChain replay mismatch")
            if replicas:
                value["depths"] = dict(
                    zip(("A", "B", "C"), value["depths"].values(), strict=True)
                )
            metrics[name] = value
        results[str(budget)] = dict(
            checked=checked,
            calibration={
                key: report["calibration"][key]["recovered"]
                for key in ("baseline", "policy")
            },
            holdout=metrics,
            paired_queries={key: held[key] for key in ("won", "lost", "tied")},
        )

    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    results = run(load(args.path, args.fetch))
    text = json.dumps(results, indent=2, sort_keys=True, allow_nan=False)
    if args.verify:
        expected = json.loads(Path(__file__).with_name("results.json").read_text())
        if text != json.dumps(expected, indent=2, sort_keys=True, allow_nan=False):
            raise SystemExit("reference results changed")
    print(text)


if __name__ == "__main__":
    main()
