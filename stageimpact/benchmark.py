"""Measure a two-factor retrieval ablation on the BEIR SciFact test split."""

import argparse
import csv
import hashlib
import json
from io import TextIOWrapper
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import ir_measures as im
import numpy as np
from llama_index.core.schema import NodeWithScore, TextNode
from sklearn.feature_extraction.text import TfidfVectorizer

from stageimpact import analyze, from_nodes

SHA = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"


def validate(data):
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("expected the pinned BEIR SciFact zip")


def fetch(path):
    if path.exists():
        validate(path.read_bytes())
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(URL, timeout=90) as response:
        data = response.read()
    validate(data)
    path.write_bytes(data)


def read(path):
    validate(path.read_bytes())
    labels = {}
    with ZipFile(path) as z:
        with z.open("scifact/qrels/test.tsv") as stream:
            for row in csv.DictReader(
                TextIOWrapper(stream, encoding="utf8"), delimiter="\t"
            ):
                if int(row["score"]) > 0:
                    labels.setdefault(row["query-id"], []).append(row["corpus-id"])
        with z.open("scifact/queries.jsonl") as stream:
            items = [json.loads(line) for line in stream]
            text = {x["_id"]: x["text"] for x in items}
        with z.open("scifact/corpus.jsonl") as stream:
            corpus = [json.loads(line) for line in stream]
    return corpus, labels, [text[q] for q in labels]


def score(docs, questions):
    v = TfidfVectorizer()
    vectors = v.fit_transform(docs)
    return (v.transform(questions) @ vectors.T).toarray().round(10)


def capture(path):
    corpus, labels, questions = read(path)
    titles = score([doc["title"] for doc in corpus], questions)
    broad = score([doc["title"] + " " + doc["text"] for doc in corpus], questions)
    nodes = [TextNode(id_=doc["_id"], text=doc["text"]) for doc in corpus]
    ids = [n.node_id for n in nodes]
    snapshot = "scifact-" + SHA[:12]
    data = dict(
        snapshot=snapshot,
        k=5,
        stages=["search", "handoff", "ranked"],
        factors=["wide", "rerank"],
        queries=[dict(id=q, relevant=labels[q]) for q in labels],
        runs=[],
    )
    for wide, rerank in [(False, False), (True, False), (False, True), (True, True)]:
        enabled = [s for s, flag in zip(data["factors"], (wide, rerank)) if flag]
        data["runs"].append(dict(snapshot=snapshot, enabled=enabled, traces=[]))
    for i, q in enumerate(labels):
        first = np.argsort(-titles[i], kind="stable")[:50].tolist()
        captured = from_nodes(
            [NodeWithScore(node=nodes[j], score=float(titles[i, j])) for j in first]
        )
        if captured != [ids[j] for j in first]:
            raise ValueError("wrong document projection")
        for arm in data["runs"]:
            pick = first[: 50 if "wide" in arm["enabled"] else 5]
            rerank = "rerank" in arm["enabled"]
            result = sorted(pick, key=lambda j: -broad[i, j]) if rerank else pick
            ranked = from_nodes(
                [
                    NodeWithScore(
                        node=nodes[j], score=float(broad[i, j] if rerank else titles[i, j])
                    )
                    for j in result
                ]
            )
            if ranked != [ids[j] for j in result]:
                raise ValueError("wrong reranker projection")
            arm["traces"].append(
                dict(
                    id=q,
                    cost=len(pick) if rerank else 0,
                    stages=dict(
                        search=captured, handoff=captured[: len(pick)], ranked=ranked
                    ),
                )
            )
    return data, len(corpus), labels


def run(path):
    data, documents, labels = capture(path)
    report = analyze(data)
    checks = 0
    summaries = []
    measures = {im.R @ 5: "recall", im.Success @ 5: "success", im.RR @ 5: "mrr"}
    qrels = {q: {d: 1 for d in ids} for q, ids in labels.items()}
    for arm, output in zip(data["runs"], report["runs"]):
        if arm["enabled"] != output["enabled"]:
            raise ValueError("wrong configuration")
        observed = {
            r["id"]: {doc: -i for i, doc in enumerate(r["stages"]["ranked"], 1)}
            for r in arm["traces"]
        }
        rows = {r["id"]: r for r in output["traces"]}
        for event in im.iter_calc(list(measures), qrels, observed):
            actual = rows[event.query_id][measures[event.measure]]
            if abs(event.value - actual) > 1e-12:
                raise ValueError("ir_measures mismatch")
            checks += 1
        cases = sum(bool(d["retained"]) for d in rows.values())
        summaries.append(
            dict(
                enabled=output["enabled"],
                recall=output["recall"],
                hits=cases,
                mrr=output["mrr"],
                handoff=output["stages"][1],
                losses=output["losses"],
                rerank_slots=sum(r["cost"] for r in rows.values()),
            )
        )
    if checks != len(labels) * len(measures) * 4:
        raise ValueError("incomplete metric comparison")
    if report["attribution"]["recall"]["standalone"] != {"wide": 0.0, "rerank": 0.0}:
        raise ValueError("one switch changed membership in isolation")
    paired = report["paired"]
    short = analyze(dict(data, runs=data["runs"][:-1]))
    if short["attribution"] is not None:
        raise ValueError("unexpected imputation")
    return dict(
        corpus_size=documents,
        queries=len(labels),
        positives=sum(map(len, labels.values())),
        runs=summaries,
        comparison=dict(scalar_checks=checks, disagreements=0),
        paired={key: paired[key] for key in ["gains", "losses", "unchanged"]},
        attribution=report["attribution"],
        negative_control_missing=short["missing"],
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
