"""Audit historical rankings against the event and availability clocks of every source."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from graphlib import CycleError, TopologicalSorter
from typing import Any, Iterable, Mapping, NamedTuple, Optional, Sequence

_CLOCK = re.compile(
    r"([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2})"
    r"(?:\.([0-9]{1,6}))?(Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)
_FIELDS = ("event_at", "known_at", "unverified")
_MODES = ("observed", "retained", "refilled")


def _instant(value: Any) -> datetime:
    match = _CLOCK.fullmatch(value) if isinstance(value, str) else None
    if match is None or match[3] == "-00:00":
        raise ValueError("expected YYYY-MM-DDTHH:MM:SS[.ffffff] and a known UTC offset")
    frac = (match[2] or "").ljust(6, "0")
    zone = "+00:00" if match[3] == "Z" else match[3]
    try:
        return datetime.fromisoformat(f"{match[1]}.{frac}{zone}").astimezone(timezone.utc)
    except (ValueError, OverflowError) as exc:
        raise ValueError("invalid date or time outside supported UTC range") from exc


def _id(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("nonempty string IDs required")
    return value


def _ids(raw: Any, *, repeat: bool = False) -> list[str]:
    if not isinstance(raw, list):
        raise ValueError("expected an array of identifiers")
    items = [_id(x) for x in raw]
    if not repeat and len(set(items)) != len(items):
        raise ValueError("duplicate source or relevant ID")
    return items


class _Mark(NamedTuple):
    doc: str
    field: str
    value: Optional[datetime]
    predecessor: Optional[_Mark]


def _unknown(doc: str) -> dict[str, _Mark]:
    return {"unverified": _Mark(doc, "missing_document", None, None)}


def _index(documents: Any) -> dict[str, dict[str, _Mark]]:
    """Propagate clock maxima and one unresolved dependency by shared backpointers."""
    if not isinstance(documents, Mapping):
        raise ValueError("documents must map version IDs to metadata")
    graph: dict[str, list[str]] = {}
    marks: dict[str, dict[str, _Mark]] = {}
    for doc, row in documents.items():
        _id(doc)
        if not isinstance(row, Mapping) or set(row) - {"event_at", "known_at", "sources"}:
            raise ValueError("document requires clock and source metadata only")
        local: dict[str, _Mark] = {}
        for key in _FIELDS[:2]:
            if row.get(key) is None:
                local.setdefault("unverified", _Mark(doc, "missing_" + key, None, None))
            else:
                local[key] = _Mark(doc, key, _instant(row[key]), None)
        if row.get("sources") is None:
            local.setdefault("unverified", _Mark(doc, "missing_sources", None, None))
            graph[doc] = []
        else:
            graph[doc] = _ids(row["sources"])
        marks[doc] = local
    try:
        for node in TopologicalSorter(graph).static_order():
            if node not in graph:
                marks[node] = _unknown(node)
                continue
            local = marks[node]
            for source in graph[node]:
                for key, parent in marks[source].items():
                    prev = local.get(key)
                    if prev is None or (
                        prev.value is not None
                        and parent.value is not None
                        and parent.value > prev.value
                    ):
                        local[key] = _Mark(node, parent.field, parent.value, parent)
    except CycleError as exc:
        raise ValueError("cycle in document sources") from exc
    return marks


def _witness(mark: _Mark) -> dict[str, Any]:
    path = [mark.doc]
    while mark.predecessor is not None:
        mark = mark.predecessor
        path.append(mark.doc)
    return dict(
        path=path,
        field=mark.field,
        at=mark.value.isoformat().replace("+00:00", "Z") if mark.value else None,
    )


def _query(
    row: Any,
    k: int,
    index: dict[str, dict[str, _Mark]],
    exclusive: bool,
    run: Optional[Mapping[str, list[str]]],
) -> dict[str, Any]:
    if not isinstance(row, Mapping) or set(row) - {"id", "as_of", "ranked", "relevant"}:
        raise ValueError("unexpected query fields")
    qid = _id(row.get("id"))
    instant = _instant(row.get("as_of"))
    if run is not None and "ranked" in row:
        raise ValueError("supply either an external run or inline ranked lists")
    if run is not None and qid not in run:
        raise ValueError("missing query in external run")
    ranked = _ids(row.get("ranked") if run is None else run.get(qid), repeat=True)
    gold = _ids(row["relevant"]) if "relevant" in row else []
    if not gold and "relevant" in row:
        raise ValueError("omit relevant for queries without positive judgments")
    positives = set(gold)

    def check(doc: str, *, details: bool = True) -> Optional[dict[str, Any]]:
        markers = index[doc] if doc in index else _unknown(doc)
        reasons = []
        for key in _FIELDS:
            if key in markers:
                at = markers[key].value
                if at is None or at > instant or (exclusive and at == instant):
                    reasons.append(markers[key])
        if not reasons:
            return None
        if not details:
            return {}
        blocked = any(m.value is not None for m in reasons)
        return dict(
            document=doc,
            status="blocked" if blocked else "unknown",
            witnesses=[_witness(mark) for mark in reasons],
        )

    flags = []
    label_flags = [flag for d in gold if (flag := check(d)) is not None]
    first: dict[str, Optional[int]] = {m: None for m in _MODES}
    retained = []
    refilled = []
    for pos, doc in enumerate(ranked, 1):
        if pos <= k and doc in positives and first["observed"] is None:
            first["observed"] = pos
        flag = check(doc, details=pos <= k)
        if flag is not None:
            if pos <= k:
                flags.append(dict(rank=pos, **flag))
            continue
        if pos <= k:
            retained.append(pos)
            if doc in positives and first["retained"] is None:
                first["retained"] = pos
        refilled.append(pos)
        if doc in positives and first["refilled"] is None:
            first["refilled"] = len(refilled)
        if len(refilled) == k:
            break

    return dict(
        id=qid,
        as_of=row["as_of"],
        logged=len(ranked),
        repeats_at_k=len(ranked[:k]) - len(set(ranked[:k])),
        flags=flags,
        label_flags=label_flags,
        retained_ranks=retained,
        refilled_from=refilled,
        depth_for_k=refilled[-1] if len(refilled) == k else None,
        first_hit=first if gold else None,
    )


def audit(
    data: Mapping[str, Any],
    *,
    k: Optional[int] = None,
    exclusive: bool = False,
    run: Optional[Mapping[str, list[str]]] = None,
) -> dict[str, Any]:
    """Audit a manifest. A refill is a projection of logged ranks, never a new search."""
    if not isinstance(data, Mapping) or set(data) - {"k", "documents", "queries"}:
        raise ValueError("expected k, documents and queries")
    if k is None:
        k = data.get("k")
    if type(k) is not int or k < 1 or type(exclusive) is not bool:
        raise ValueError("positive integer k and boolean exclusive required")
    if run is not None and not isinstance(run, Mapping):
        raise ValueError("run must map queries to ranked lists")
    queries = data.get("queries")
    if not isinstance(queries, list) or not queries:
        raise ValueError("nonempty queries array required")
    index = _index(data.get("documents"))
    seen: set[str] = set()
    results = []
    for row in queries:
        item = _query(row, k, index, exclusive, run)
        if item["id"] in seen:
            raise ValueError("duplicate query ID")
        seen.add(item["id"])
        results.append(item)
    if run is not None and set(run) != seen:
        raise ValueError("external run and manifest must cover the same queries")
    judged = [q["first_hit"] for q in results if q["first_hit"] is not None]
    flags = [f for q in results for f in q["flags"]]
    metrics = {}
    for mode in _MODES:
        hits = [r[mode] for r in judged if r[mode] is not None]
        metrics[mode] = dict(
            hits=len(hits),
            hit_rate=len(hits) / len(judged) if judged else None,
            mrr=math.fsum(1 / rank for rank in hits) / len(judged) if judged else None,
        )
    return dict(
        summary=dict(
            k=k,
            exclusive=exclusive,
            queries=len(results),
            judged=len(judged),
            flagged_queries=sum(bool(q["flags"] or q["label_flags"]) for q in results),
            queries_with_flagged_labels=sum(bool(q["label_flags"]) for q in results),
            blocked_at_k=sum(f["status"] == "blocked" for f in flags),
            unknown_at_k=sum(f["status"] == "unknown" for f in flags),
            short_after_refill=sum(q["depth_for_k"] is None for q in results),
            metrics=metrics,
        ),
        queries=results,
    )


def trec(lines: Iterable[str]) -> dict[str, list[str]]:
    """Read explicit one-based ranks from one six-column TREC run."""
    rows: dict[str, dict[int, str]] = defaultdict(dict)
    tags = set()
    for line in lines:
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 6:
            raise ValueError("expected six TREC columns")
        qid, _, doc, rank, score, tag = fields
        if not re.fullmatch(r"[0-9]+", rank) or not math.isfinite(float(score)):
            raise ValueError("expected unsigned integer rank and finite score")
        tags.add(tag)
        pos = int(rank)
        if len(tags) != 1 or pos == 0 or pos in rows[qid]:
            raise ValueError("expected one run tag and distinct positive ranks")
        rows[qid][pos] = doc
    out = {}
    for name, ranks in rows.items():
        if len(ranks) != max(ranks):
            raise ValueError("gaps in run ranks")
        out[name] = [ranks[i] for i in range(1, len(ranks) + 1)]
    return out


def _lme_date(value: Any) -> str:
    # The synthetic clock has no timezone. Use one fixed offset for comparisons.
    match = re.fullmatch(
        r"([0-9]{4}/[0-9]{2}/[0-9]{2}) \((Mon|Tue|Wed|Thu|Fri|Sat|Sun)\) ([0-9]{2}:[0-9]{2})",
        value if isinstance(value, str) else "",
    )
    if not match:
        raise ValueError("invalid LongMemEval date")
    stamp = match[1].replace("/", "-") + "T" + match[3] + ":00Z"
    if "Mon Tue Wed Thu Fri Sat Sun".split()[_instant(stamp).weekday()] != match[2]:
        raise ValueError("weekday and date disagree")
    return stamp


def longmemeval(
    row: Mapping[str, Any],
    ranked_indices: Iterable[int],
    k: int,
    *,
    assume_immediate: bool = False,
) -> dict[str, Any]:
    """Convert one LongMemEval record. Position IDs keep repeated session IDs distinct."""
    if not isinstance(row, Mapping) or type(assume_immediate) is not bool:
        raise ValueError("expected a record and boolean assume_immediate")
    if type(k) is not int or k < 1:
        raise ValueError("positive integer k required")
    qid = _id(row.get("question_id"))
    ids = _ids(row.get("haystack_session_ids"), repeat=True)
    dates = row.get("haystack_dates")
    if not isinstance(dates, list) or len(dates) != len(ids):
        raise ValueError("unaligned session IDs and dates")
    documents: dict[str, dict[str, Any]] = {}
    for pos, date in enumerate(dates):
        at = _lme_date(date)
        documents[str(pos)] = dict(
            event_at=at, known_at=at if assume_immediate else None, sources=[]
        )
    order = list(ranked_indices)
    if any(type(i) is not int or not 0 <= i < len(ids) for i in order):
        raise ValueError("expected zero-based haystack indices")
    query: dict[str, Any] = dict(
        id=qid, as_of=_lme_date(row.get("question_date")), ranked=list(map(str, order))
    )
    if not qid.endswith("_abs"):
        answers = set(_ids(row.get("answer_session_ids")))
        if not answers or answers - set(ids):
            raise ValueError("missing answer session")
        query["relevant"] = [str(i) for i, sid in enumerate(ids) if sid in answers]
    return dict(k=k, documents=documents, queries=[query])


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="JSON manifest")
    parser.add_argument("--run", help="six-column TREC run, instead of inline rankings")
    parser.add_argument("--k", type=int, help="override the manifest cutoff")
    parser.add_argument("--exclusive", action="store_true", help="exclude clock ties")
    parser.add_argument("--summary", action="store_true", help="omit individual IDs")
    parser.add_argument("--require-clean", action="store_true", help="exit 1 on flags")
    args = parser.parse_args(argv)
    try:
        with open(args.path, encoding="utf8") as f:
            manifest = json.load(f, object_pairs_hook=_unique)
        run = None
        if args.run is not None:
            with open(args.run, encoding="utf8") as f:
                run = trec(f)
        report = audit(manifest, k=args.k, exclusive=args.exclusive, run=run)
    except (OSError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(report["summary"] if args.summary else report, indent=2, allow_nan=False)
    )
    return int(args.require_clean and report["summary"]["flagged_queries"] > 0)


def _entry() -> int:
    """Run the sample from source or from the installed wheel, independent of cwd."""
    import sys
    from pathlib import Path

    if sys.argv[1:] != ["--demo"]:
        if sys.argv[1:] in (["--help"], ["-h"]):
            print("Run the bundled example with asofguard --demo.")
        return main()
    samples = Path(__file__).resolve().parent
    if (
        not (samples / "example.json").is_file()
        or not (samples / "pyproject.toml").is_file()
    ):
        from importlib.metadata import distribution

        dist = distribution("ls787-asofguard")
        suffix = "share/ls787/asofguard/example.json"
        match = next((f for f in dist.files or [] if f.as_posix().endswith(suffix)), None)
        if match is None:
            raise SystemExit(
                "Demo data unavailable. Install a wheel or use the source directory."
            )
        samples = Path(str(dist.locate_file(match))).parent
    return main([str(samples / "example.json")])


if __name__ == "__main__":
    raise SystemExit(_entry())
