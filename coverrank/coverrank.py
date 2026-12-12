"""Audit a ranked memory list against all required evidence with optional source independence."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict, deque
from typing import Any, Iterable, Mapping, Optional, Sequence


def label(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            "nonempty query, requirement, document and source identifiers required"
        )
    return value


def object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON member")
        result[key] = value
    return result


def matching(
    edges: Mapping[str, Mapping[str, str]], distinct: bool
) -> tuple[dict[str, str], Optional[dict[str, Any]]]:
    """Maximum bipartite matching with an alternating-path certificate of any shortfall."""
    if not distinct:
        chosen = {need: next(iter(options)) for need, options in edges.items() if options}
        missing = sorted(set(edges) - set(chosen))
        return chosen, (
            dict(needs=missing, sources=[], shortfall=len(missing)) if missing else None
        )
    assigned: dict[str, str] = {}
    owner: dict[str, str] = {}
    for start in edges:
        queue = deque([start])
        previous: dict[str, str] = {}
        free = None
        while queue and free is None:
            current = queue.popleft()
            for source in edges[current]:
                if source in previous:
                    continue
                previous[source] = current
                if source not in owner:
                    free = source
                    break
                if owner[source] != current:
                    queue.append(owner[source])
        while free is not None:
            current = previous[free]
            old = assigned.get(current)
            assigned[current] = free
            owner[free] = current
            free = old
    if len(assigned) == len(edges):
        return assigned, None
    left = set(edges) - set(assigned)
    right = set()
    queue = deque(sorted(left))
    while queue:
        current = queue.popleft()
        for source in edges[current]:
            if source not in right:
                right.add(source)
                peer = owner[source]
                if peer not in left:
                    left.add(peer)
                    queue.append(peer)
    if len(left) - len(right) != len(edges) - len(assigned):
        raise RuntimeError("matching witness is inconsistent")
    return assigned, dict(
        needs=sorted(left), sources=sorted(right), shortfall=len(left) - len(right)
    )


def coverage(query: Mapping[str, Any], k: int, *, distinct: bool = True) -> dict[str, Any]:
    if type(k) is not int or k < 1 or type(distinct) is not bool:
        raise ValueError("positive cutoff and boolean independence required")
    if not isinstance(query, Mapping) or set(query) - {"id", "needs", "lineage", "ranked"}:
        raise ValueError("unexpected query fields")
    qid = label(query.get("id"))
    raw = query.get("needs")
    ranked = query.get("ranked")
    lineage = query.get("lineage", {})
    if (
        not isinstance(raw, Mapping)
        or not raw
        or not isinstance(ranked, list)
        or not isinstance(lineage, Mapping)
    ):
        raise ValueError("supply nonempty needs, ranked array and optional lineage object")
    for key, value in lineage.items():
        label(key)
        label(value)
    needs: dict[str, list[str]] = {}
    first: dict[str, int] = {}
    for i, doc in enumerate(ranked, 1):
        first.setdefault(label(doc), i)
    hits: dict[str, list[tuple[int, str, str]]] = {}
    for name, options in raw.items():
        if not isinstance(options, list) or not options:
            raise ValueError("each requirement needs at least one acceptable document")
        names = [label(x) for x in options]
        if len(set(names)) != len(names):
            raise ValueError("duplicate alternative")
        needs[label(name)] = names
        hits[name] = sorted((first[d], lineage.get(d, d), d) for d in names if d in first)

    def solve(
        limit: int,
    ) -> tuple[dict[str, str], Optional[dict[str, Any]], dict[str, dict[str, str]]]:
        edges: dict[str, dict[str, str]] = {}
        for name in needs:
            available: dict[str, str] = {}
            for pos, source, doc in hits[name]:
                if pos > limit:
                    break
                available.setdefault(source, doc)
            edges[name] = available
        chosen, blocker = matching(edges, distinct)
        return chosen, blocker, edges

    chosen, blocker, edges = solve(k)
    any_rank = min((matches[0][0] for matches in hits.values() if matches), default=None)
    if blocker is None:
        lo, hi = 1, min(k, len(ranked))
    else:
        lo, hi = k + 1, len(ranked)
    complete: Optional[int] = None
    if lo <= hi and solve(hi)[1] is None:
        while lo < hi:
            mid = (lo + hi) // 2
            if solve(mid)[1] is None:
                hi = mid
            else:
                lo = mid + 1
        complete = lo
    absent = sorted(n for n, v in hits.items() if not v)
    state = (
        "complete"
        if blocker is None
        else "below_cutoff"
        if complete is not None
        else "unretrieved"
        if absent
        else "shared_origin"
    )
    return dict(
        id=qid,
        status=state,
        hit=any_rank is not None and any_rank <= k,
        reciprocal_rank=1 / any_rank if any_rank is not None and any_rank <= k else 0.0,
        needed=len(needs),
        matched=len(chosen),
        coverage=len(chosen) / len(needs),
        first_complete=complete,
        blocker=blocker,
        absent_from_run=absent,
        duplicates_at_k=len(ranked[:k]) - len(set(ranked[:k])),
        assignment={
            n: dict(source=s, document=edges[n][s], rank=first[edges[n][s]])
            for n, s in chosen.items()
        },
    )


def audit(
    queries: Iterable[Mapping[str, Any]], k: int, *, distinct: bool = True
) -> dict[str, Any]:
    results = []
    seen = set()
    for row in queries:
        out = coverage(row, k, distinct=distinct)
        if out["id"] in seen:
            raise ValueError("duplicate query ID")
        seen.add(out["id"])
        results.append(out)
    if not results:
        raise ValueError("empty query collection")
    statuses = Counter(r["status"] for r in results)
    return dict(
        summary=dict(
            queries=len(results),
            k=k,
            distinct=distinct,
            with_hit=sum(int(r["hit"]) for r in results),
            complete=statuses["complete"],
            below_cutoff=statuses["below_cutoff"],
            unretrieved=statuses["unretrieved"],
            shared_origin=statuses["shared_origin"],
            duplicates=sum(r["duplicates_at_k"] for r in results),
            mean_coverage=math.fsum(r["coverage"] for r in results) / len(results),
            mrr=math.fsum(r["reciprocal_rank"] for r in results) / len(results),
        ),
        queries=results,
    )


def runfile(lines: Iterable[str]) -> dict[str, list[str]]:
    """Read a single six-column TREC run by explicit rank, including repeated hits."""
    grouped: dict[str, dict[int, str]] = defaultdict(dict)
    tags = set()
    for line in lines:
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 6:
            raise ValueError("expected six TREC columns")
        q, _, doc, value, score, tag = parts
        pos = int(value)
        tags.add(tag)
        if not math.isfinite(float(score)) or pos < 1 or pos in grouped[q] or len(tags) > 1:
            raise ValueError("require one run tag, positive unique ranks and finite scores")
        grouped[q][pos] = doc
    result = {}
    for q, order in grouped.items():
        if max(order) != len(order):
            raise ValueError("ranks must start at 1 with no gaps")
        result[q] = [order[i] for i in range(1, len(order) + 1)]
    return result


def qrels(lines: Iterable[str]) -> dict[str, list[str]]:
    seen = set()
    result: dict[str, list[str]] = defaultdict(list)
    for line in lines:
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 4:
            raise ValueError("expected four qrels columns")
        q, _, doc, val = parts
        if (q, doc) in seen:
            raise ValueError("duplicate qrels judgment")
        seen.add((q, doc))
        result.setdefault(q, [])
        if int(val) > 0:
            result[q].append(doc)
    if any(not ids for ids in result.values()):
        raise ValueError("no positive judgment for a query")
    return dict(result)


def longmemeval(
    records: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, list[str]], set[str]]:
    if not isinstance(records, list):
        raise ValueError("expected a LongMemEval array")
    result = {}
    skipped = set()
    for obj in records:
        if not isinstance(obj, Mapping):
            raise ValueError("expected a LongMemEval record")
        q = label(obj.get("question_id"))
        if q in result or q in skipped:
            raise ValueError("duplicate question_id")
        if q.endswith("_abs"):
            skipped.add(q)
            continue
        ids = obj.get("answer_session_ids")
        pool = obj.get("haystack_session_ids")
        if not isinstance(ids, list) or not ids or not isinstance(pool, list):
            raise ValueError("incomplete answer sessions or haystack")
        names = [label(x) for x in ids]
        if len(set(names)) != len(names) or not set(names) <= set(label(x) for x in pool):
            raise ValueError("ambiguous or absent answer session")
        result[q] = names
    return result, skipped


def assemble(
    truth: Mapping[str, Sequence[str]],
    runs: Mapping[str, list[str]],
    skipped: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Treat each labeled item as a separate requirement. Missing queries stay in evaluation."""
    if set(runs) - set(truth) - set(skipped):
        raise ValueError("run contains an unlabeled query")
    return [
        dict(id=q, needs={label(d): [d] for d in items}, ranked=runs.get(q, []))
        for q, items in truth.items()
    ]


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", help="JSON audit, LongMemEval file or qrels")
    p.add_argument("--format", choices=["json", "longmemeval", "qrels"], default="json")
    p.add_argument("--run", help="six-column TREC run file")
    p.add_argument("--k", type=int)
    p.add_argument("--allow-shared", action="store_true")
    p.add_argument("--require-complete", action="store_true")
    p.add_argument("--summary", action="store_true")
    a = p.parse_args(argv)
    try:
        skipped: set[str] = set()
        with open(a.path, encoding="utf8") as f:
            if a.format == "json":
                data = json.load(f, object_pairs_hook=object_pairs)
                if (
                    a.run
                    or not isinstance(data, dict)
                    or set(data) - {"k", "queries"}
                    or not isinstance(data.get("queries"), list)
                ):
                    raise ValueError("JSON requires queries and optional k, without --run")
                k = a.k if a.k is not None else data.get("k")
                rows = data["queries"]
            else:
                if not a.run or a.k is None:
                    raise ValueError("supply --run and --k")
                if a.format == "qrels":
                    truth = qrels(f)
                else:
                    truth, skipped = longmemeval(
                        json.load(f, object_pairs_hook=object_pairs)
                    )
                with open(a.run, encoding="utf8") as run:
                    rows = assemble(truth, runfile(run), skipped)
                k = a.k
        if k is None:
            raise ValueError("cutoff k required")
        report = audit(rows, k, distinct=not a.allow_shared)
        report["summary"]["skipped_abstention"] = len(skipped)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        p.error(str(exc))
    print(json.dumps(report["summary"] if a.summary else report, indent=2, allow_nan=False))
    return int(
        a.require_complete and report["summary"]["queries"] != report["summary"]["complete"]
    )


def _entry() -> int:
    """Run the sample from source or from the installed wheel, independent of cwd."""
    from pathlib import Path

    if sys.argv[1:] != ["--demo"]:
        if sys.argv[1:] in (["--help"], ["-h"]):
            print("Run the bundled example with coverrank --demo.")
        return main()
    samples = Path(__file__).resolve().parent
    if (
        not (samples / "example.json").is_file()
        or not (samples / "pyproject.toml").is_file()
    ):
        from importlib.metadata import distribution

        dist = distribution("ls787-coverrank")
        suffix = "share/ls787/coverrank/example.json"
        match = next((f for f in dist.files or [] if f.as_posix().endswith(suffix)), None)
        if match is None:
            raise SystemExit(
                "Demo data unavailable. Install a wheel or use the source directory."
            )
        samples = Path(str(dist.locate_file(match))).parent
    return main([str(samples / "example.json")])


if __name__ == "__main__":
    raise SystemExit(_entry())
