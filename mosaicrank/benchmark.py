"""Compare bounded reranking with LangChain MMR over recorded memory judgments."""

import argparse
import hashlib
import itertools
import json
import re
import subprocess
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from langchain_core.vectorstores.utils import maximal_marginal_relevance
from sklearn.feature_extraction.text import TfidfVectorizer

from mosaicrank import from_documents, rerank

URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json"
SHA = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
WINDOW = 20
KEEP = 5


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path, fetch):
    if fetch and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as d:
            out = Path(d) / "input"
            subprocess.run(
                ["curl", "-fsSL", "--max-time", "240", "--retry", "2", URL, "-o", out],
                check=True,
            )
            if checksum(out) != SHA:
                raise ValueError("wrong data checksum")
            path.hardlink_to(out)
    if checksum(path) != SHA:
        raise ValueError("wrong data checksum")
    with path.open(encoding="utf8") as f:
        return json.load(f)


def normalize(s):
    return unicodedata.normalize("NFKC", s).casefold()


def candidates(question, documents):
    # Quantized weights keep dot products exact at this scale.
    vectorizer = TfidfVectorizer(
        lowercase=False, token_pattern=r"\w+", norm=None, sublinear_tf=True
    )
    matrix = vectorizer.fit_transform([normalize(d.page_content) for d in documents])
    matrix.data = np.rint(matrix.data * 1000)
    q = vectorizer.transform([normalize(question)])
    q.data = np.rint(q.data * 1000)
    lengths = np.sqrt(matrix.multiply(matrix).sum(axis=1).A1 * float(q.multiply(q).sum()))
    scores = np.divide(
        (matrix @ q.T).toarray().ravel(),
        lengths,
        out=np.zeros(len(documents)),
        where=lengths > 0,
    )
    order = sorted(range(len(documents)), key=lambda i: (-scores[i], i))[:WINDOW]
    selected = matrix[order]
    use = np.union1d(selected.indices, q.indices)
    vec = selected[:, use].toarray()
    query = q[:, use].toarray()[0]
    if not query.any() or len(order) < WINDOW:
        raise ValueError("insufficient candidate vectors")
    vocabulary = vectorizer.vocabulary_
    idf = vectorizer.idf_
    present = dict.fromkeys(
        w for w in re.findall(r"\w+", normalize(question)) if w in vocabulary
    )
    terms = sorted(present, key=lambda w: -idf[vocabulary[w]])[:4]
    shortlist = [documents[i] for i in order]
    marks = from_documents(shortlist, {t: [t] for t in terms}, k=KEEP, max_swaps=3)
    return marks, query, vec


def movement(ranks):
    # Move each result into the target prefix from left to right.
    remaining = list(range(WINDOW))
    moves = 0
    for rank in ranks:
        moves += remaining.index(rank)
        remaining.remove(rank)
    return moves


def project(target, budget=3):
    # Custom control. Project a library MMR set onto the same movement budget.
    options = []
    for ranks in itertools.combinations(range(KEEP + budget), KEEP):
        if ranks[0] or movement(ranks) > budget:
            continue
        missed = tuple(i not in ranks for i in target)
        options.append((sum(missed), missed, movement(ranks), ranks))
    return list(min(options)[-1])


def selections(spec, query, vectors):
    rows = spec["candidates"]
    positions = {r["id"]: i for i, r in enumerate(rows)}
    outputs = {"original": list(range(KEEP))}
    # Select one top item per source, then backfill if fewer than k are available.
    first = {}
    for i, r in enumerate(rows):
        first.setdefault(r["source"], i)
    order = list(first.values()) + [i for i in range(WINDOW) if i not in first.values()]
    outputs["group_first"] = sorted(order[:KEEP])
    for weight in (0.5, 0.75, 0.9, 1.0):
        outputs[f"mmr_{weight}"] = maximal_marginal_relevance(
            query, vectors, lambda_mult=weight, k=KEEP
        )
        if weight < 1.0:
            outputs[f"projected_{weight}"] = project(outputs[f"mmr_{weight}"])
    variants = {f"swaps_{b}": {**spec, "max_swaps": b} for b in (1, 3, 6, 12)}
    variants["only_sources_3"] = {
        **spec,
        "facets": [],
        "candidates": [{**r, "facets": []} for r in rows],
    }
    variants["only_terms_3"] = {
        **spec,
        "candidates": [{**r, "source": "shared"} for r in rows],
    }
    examined = {}
    for name, variant in variants.items():
        result = rerank(variant)
        chosen = [positions[key] for key in result["selected"]]
        if (
            movement(chosen) != result["swaps"]
            or movement(chosen) > variant["max_swaps"]
            or chosen[0] != 0
        ):
            raise ValueError("move accounting failed")
        if not set(result["before"]["covered"]) <= set(result["after"]["covered"]):
            raise ValueError("lost a facet")
        if len(result["before"]["sources"]) > len(result["after"]["sources"]):
            raise ValueError("lost source diversity")
        outputs[name] = chosen
        examined[name] = result["explored"]
    return outputs, examined


def run(data):
    totals = Counter()
    methods = defaultdict(Counter)
    for record in data:
        if record["question_id"].endswith("_abs"):
            totals["excluded_abstentions"] += 1
            continue
        totals["questions"] += 1
        documents = []
        marked = set()
        gold_sessions = set(record["answer_session_ids"])
        marked_sessions = set()
        for source, turns in zip(
            record["haystack_session_ids"], record["haystack_sessions"], strict=True
        ):
            for turn in turns:
                key = str(len(documents))
                documents.append(
                    Document(
                        id=key, metadata={"source": source}, page_content=turn["content"]
                    )
                )
                if turn.get("has_answer") is True:
                    marked.add(key)
                    marked_sessions.add(source)
        totals["turns"] += len(documents)
        totals["marked_turns"] += len(marked)
        totals["labeled_sessions"] += len(gold_sessions)
        totals["marked_sessions"] += len(marked_sessions)
        totals["different_label_sets"] += int(marked_sessions != gold_sessions)
        spec, query, vectors = candidates(record["question"], documents)
        outputs, work = selections(spec, query, vectors)
        rows = spec["candidates"]
        totals["pool_marked_turns"] += sum(r["id"] in marked for r in rows)
        totals["query_terms"] += len(spec["facets"])
        base_hits = sum(r["id"] in marked for r in rows[:KEEP])
        base_terms = {f for r in rows[:KEEP] for f in r["facets"]}
        base_parents = len({r["source"] for r in rows[:KEEP]} & gold_sessions)
        for name, prefix in outputs.items():
            if len(set(prefix)) != KEEP or len(prefix) != KEEP:
                raise ValueError("invalid prefix")
            picked = [rows[i] for i in prefix]
            hits = [r for r in picked if r["id"] in marked]
            sources = {r["source"] for r in picked}
            metrics = methods[name]
            metrics["marked_turns"] += len(hits)
            metrics["marked_sessions"] += len({r["source"] for r in hits})
            metrics["labeled_sessions"] += len(sources & gold_sessions)
            metrics["sources"] += len(sources)
            terms = {f for r in picked for f in r["facets"]}
            metrics["matched_terms"] += len(terms)
            metrics["dropped_terms_queries"] += int(bool(base_terms - terms))
            metrics["won_parents"] += int(len(sources & gold_sessions) > base_parents)
            metrics["lost_parents"] += int(len(sources & gold_sessions) < base_parents)
            metrics["over_three_moves"] += int(movement(prefix) > 3)
            metrics["won"] += int(len(hits) > base_hits)
            metrics["lost"] += int(len(hits) < base_hits)
            metrics["tied"] += int(len(hits) == base_hits)
            metrics["moves"] += movement(prefix)
            metrics["max_moves"] = max(metrics["max_moves"], movement(prefix))
            metrics["changed_queries"] += int(prefix != outputs["original"])
            if name in work:
                metrics["subsets_examined"] += work[name]
    return dict(
        sha256=SHA,
        fetch=WINDOW,
        k=KEEP,
        corpus=dict(totals),
        methods={k: dict(v) for k, v in methods.items()},
    )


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
