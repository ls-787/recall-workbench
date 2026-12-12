"""Compare retrieval checkpoints by query and document ID, allowing for cutoff ties."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from itertools import groupby
from typing import Any, Iterable, Mapping, Optional, Sequence

Row = dict[str, Any]


def _id(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("nonempty query and document IDs required")
    return value


def _number(value: Any) -> Decimal:
    if isinstance(value, Decimal):
        score = value
    elif type(value) is float:
        score = Decimal.from_float(value)
    elif type(value) is int:
        score = Decimal(value)
    else:
        raise ValueError("expected a numeric score")
    if not score.is_finite():
        raise ValueError("scores must be finite")
    return score


@dataclass
class _Ranking:
    scores: dict[str, Decimal]
    exhaustive: bool


def _read(rows: Iterable[Mapping[str, Any]]) -> dict[str, _Ranking]:
    result: dict[str, _Ranking] = {}
    for row in rows:
        if not isinstance(row, Mapping) or set(row) - {"id", "hits", "exhaustive"}:
            raise ValueError("expected a query with hits and optional exhaustive flag")
        q = _id(row.get("id"))
        if q in result:
            raise ValueError("duplicate query ID in a run")
        hits = row.get("hits")
        exhaustive = row.get("exhaustive", False)
        if not isinstance(hits, list) or type(exhaustive) is not bool:
            raise ValueError("expected a hits array and a boolean exhaustive flag")
        scores: dict[str, Decimal] = {}
        last = None
        for hit in hits:
            if not isinstance(hit, (list, tuple)) or len(hit) != 2:
                raise ValueError("hits must be [document ID, score] pairs")
            doc = _id(hit[0])
            if doc in scores:
                raise ValueError("duplicate document in a query")
            score = _number(hit[1])
            if last is not None and score > last:
                raise ValueError("scores must be nonincreasing in rank order")
            scores[doc] = last = score
        result[q] = _Ranking(scores, exhaustive)
    return result


@dataclass
class _Boundary:
    fixed: set[str]
    pool: set[str]
    take: int
    closed: bool
    score: Decimal

    def report(self) -> Row:
        return dict(
            fixed=len(self.fixed),
            tied=len(self.pool),
            slots=self.take,
            closed=self.closed,
            score=str(self.score),
        )

    def mandatory(self) -> set[str]:
        if self.take == len(self.pool):
            return self.fixed | self.pool
        return self.fixed


def _boundary(run: _Ranking, k: int) -> _Boundary:
    threshold = list(run.scores.values())[k - 1]
    fixed = {d for d, s in run.scores.items() if s > threshold}
    pool = {d for d, s in run.scores.items() if s == threshold}
    closed = run.exhaustive or len(fixed) + len(pool) < len(run.scores)
    return _Boundary(fixed, pool, k - len(fixed), closed, threshold)


def _limits(a: _Boundary, b: _Boundary, k: int) -> Row:
    """Realize both overlap extrema without enumerating the boundary combinations."""
    common = sorted(a.pool & b.pool)

    def choose(x: _Boundary, y: _Boundary, maximize: bool, reverse: bool) -> set[str]:
        paid = sorted(x.pool & y.fixed)
        free = sorted(x.pool - y.pool - y.fixed)
        if maximize:
            choices = paid + common + free
        else:
            choices = free + (common[::-1] if reverse else common) + paid
        return x.fixed | set(choices[: x.take])

    def realize(maximize: bool) -> Row:
        first = choose(a, b, maximize, False)
        second = choose(b, a, maximize, True)
        return dict(
            before=sorted(first), after=sorted(second), replacements=k - len(first & second)
        )

    best = realize(True)
    worst = realize(False)
    return dict(
        min_replacements=best["replacements"],
        max_replacements=worst["replacements"],
        always_lost=sorted(a.mandatory() - b.fixed - b.pool),
        always_gained=sorted(b.mandatory() - a.fixed - a.pool),
        closest=best,
        furthest=worst,
    )


def _order(a: _Ranking, b: _Ranking) -> Row:
    """Kendall tau-b and one strict reversal on the shared scored pool."""
    docs = [d for d in a.scores if d in b.scores]
    n = len(docs)
    levels = {s: i for i, s in enumerate(sorted({b.scores[d] for d in docs}), 1)}
    tree = [0] * (len(levels) + 1)

    def below(pos: int) -> int:
        count = 0
        while pos:
            count += tree[pos]
            pos -= pos & -pos
        return count

    def pairs(size: int) -> int:
        return size * (size - 1) // 2

    discordant = tied_a = tied_both = 0
    witness = None
    lowest: Optional[str] = None
    for _, group in groupby(docs, key=a.scores.__getitem__):
        block = list(group)
        tied_a += pairs(len(block))
        tied_both += sum(pairs(c) for c in Counter(b.scores[d] for d in block).values())
        # Query all items before adding any member of this equal-score block.
        for d in block:
            discordant += below(levels[b.scores[d]] - 1)
            if witness is None and lowest is not None and b.scores[lowest] < b.scores[d]:
                witness = dict(before=[lowest, d], after=[d, lowest])
        for d in block:
            pos = levels[b.scores[d]]
            while pos < len(tree):
                tree[pos] += 1
                pos += pos & -pos
            if lowest is None or b.scores[d] < b.scores[lowest]:
                lowest = d
    tied_b = sum(pairs(c) for c in Counter(b.scores[d] for d in docs).values())
    total = pairs(n)
    concordant = total - tied_a - tied_b + tied_both - discordant
    denominator = math.sqrt((total - tied_a) * (total - tied_b))
    return dict(
        shared=n,
        concordant=concordant,
        reversals=discordant,
        tied_before_only=tied_a - tied_both,
        tied_after_only=tied_b - tied_both,
        tied_both=tied_both,
        tau_b=(concordant - discordant) / denominator if denominator else None,
        example=witness,
    )


def _pair(a: _Ranking, b: _Ranking, k: int) -> Row:
    first = list(a.scores)
    second = list(b.scores)
    out: Row = dict(
        depth_before=len(first),
        depth_after=len(second),
        only_before_in_export=sorted(a.scores.keys() - b.scores.keys()),
        only_after_in_export=sorted(b.scores.keys() - a.scores.keys()),
        order=_order(a, b),
        observed=None,
        bounds=None,
    )
    if min(len(first), len(second)) < k:
        out["status"] = "short"
        return out
    left = set(first[:k])
    right = set(second[:k])
    distance = k - len(left & right)
    out["observed"] = dict(
        replacements=distance,
        jaccard=len(left & right) / len(left | right),
        lost=[d for d in first[:k] if d not in right],
        gained=[d for d in second[:k] if d not in left],
    )
    x, y = _boundary(a, k), _boundary(b, k)
    out["cutoff"] = dict(before=x.report(), after=y.report())
    if not x.closed or not y.closed:
        out["status"] = "open"
        return out
    limits = _limits(x, y, k)
    out["bounds"] = limits
    if not limits["min_replacements"] <= distance <= limits["max_replacements"]:
        raise RuntimeError("observed result outside attainable tie bounds")
    out["status"] = (
        "forced"
        if limits["min_replacements"]
        else "tie_compatible"
        if distance
        else "unchanged"
    )
    return out


def compare(
    before: Iterable[Mapping[str, Any]],
    after: Iterable[Mapping[str, Any]],
    k: int,
    *,
    control: Optional[Iterable[Mapping[str, Any]]] = None,
) -> Row:
    """Align two runs by query ID. Optionally compare with one baseline rerun."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    old = _read(before)
    new = _read(after)
    repeat = _read(control) if control is not None else {}
    if not old and not new:
        raise ValueError("expected at least one query")
    rows = []
    similarity = []
    bounded = 0
    beyond = 0
    for q in sorted(old.keys() & new.keys()):
        report = _pair(old[q], new[q], k)
        report["id"] = q
        if report["observed"] is not None:
            similarity.append(report["observed"]["jaccard"])
        if control is not None:
            report["control"] = None
            if q in repeat:
                rerun = _pair(old[q], repeat[q], k)
                details: Row = dict(
                    status=rerun["status"],
                    min_replacements=None,
                    max_replacements=None,
                    excess_lower_bound=None,
                )
                if rerun["bounds"] is not None:
                    details["min_replacements"] = rerun["bounds"]["min_replacements"]
                    details["max_replacements"] = rerun["bounds"]["max_replacements"]
                    if report["bounds"] is not None:
                        bounded += 1
                        excess = max(
                            0,
                            report["bounds"]["min_replacements"]
                            - details["max_replacements"],
                        )
                        beyond += int(excess > 0)
                        details["excess_lower_bound"] = excess
                report["control"] = details
        rows.append(report)
    categories = Counter(row["status"] for row in rows)
    before_only = sorted(old.keys() - new.keys())
    after_only = sorted(new.keys() - old.keys())
    summary: Row = dict(
        k=k,
        paired=len(rows),
        before_only=len(before_only),
        after_only=len(after_only),
        full_pairs=len(similarity),
        short_pairs=categories["short"],
        open_boundaries=categories["open"],
        observed_changes=sum(
            int(r["observed"] is not None and r["observed"]["replacements"] > 0)
            for r in rows
        ),
        forced_changes=categories["forced"],
        tie_compatible=categories["tie_compatible"],
        unchanged=categories["unchanged"],
        order_reversals=sum(int(r["order"]["reversals"] > 0) for r in rows),
        mean_observed_jaccard=math.fsum(similarity) / len(similarity)
        if similarity
        else None,
    )
    out: Row = dict(
        summary=summary, before_only=before_only, after_only=after_only, queries=rows
    )
    if control is not None:
        missing = sorted((old.keys() & new.keys()) - repeat.keys())
        extra = sorted(repeat.keys() - (old.keys() & new.keys()))
        out.update(control_missing=missing, control_unpaired=extra)
        summary.update(
            control_missing=len(missing),
            control_unpaired=len(extra),
            control_bounded=bounded,
            beyond_control=beyond,
        )
    return out


def read_trec(lines: Iterable[str]) -> list[Row]:
    """Import a single ranked TREC result file by explicit, one-based rank."""
    grouped: dict[str, dict[int, list[Any]]] = defaultdict(dict)
    tags = set()
    for line in lines:
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 6:
            raise ValueError("expected six TREC columns")
        q, _, doc, position, value, tag = fields
        rank = int(position)
        tags.add(tag)
        if len(tags) > 1 or rank < 1 or rank in grouped[q]:
            raise ValueError("expected one tag and unique positive ranks")
        try:
            score = _number(Decimal(value))
        except InvalidOperation:
            raise ValueError("invalid TREC score") from None
        grouped[q][rank] = [doc, score]
    rows = []
    for q, order in grouped.items():
        if len(order) != max(order):
            raise ValueError("ranks must start at one with no gaps")
        rows.append(dict(id=q, hits=[order[i] for i in range(1, len(order) + 1)]))
    _read(rows)
    return rows


def _object(pairs: list[tuple[str, Any]]) -> Row:
    obj: Row = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", help="paired JSON object or first TREC run")
    p.add_argument("--after", help="second TREC file when using run inputs")
    p.add_argument("--control", help="baseline rerun in TREC format")
    p.add_argument("--k", type=int, help="override JSON cutoff, required with TREC")
    p.add_argument(
        "--summary", action="store_true", help="omit identifiers and pair details"
    )
    p.add_argument(
        "--require-compatible",
        action="store_true",
        help="require a common attainable top-k set for every query",
    )
    args = p.parse_args(argv)
    try:
        with open(args.path, encoding="utf8") as f:
            if args.after is not None:
                if args.k is None:
                    raise ValueError("supply --k with TREC inputs")
                before = read_trec(f)
                with open(args.after, encoding="utf8") as g:
                    after = read_trec(g)
                control = None
                if args.control is not None:
                    with open(args.control, encoding="utf8") as h:
                        control = read_trec(h)
                result = compare(before, after, args.k, control=control)
            else:
                data = json.load(f, object_pairs_hook=_object, parse_float=Decimal)
                if (
                    args.control is not None
                    or not isinstance(data, dict)
                    or set(data) - {"k", "before", "after", "control"}
                    or any(
                        not isinstance(data.get(side), list) for side in ("before", "after")
                    )
                    or ("control" in data and not isinstance(data["control"], list))
                ):
                    raise ValueError("expected paired JSON arrays or TREC with --after")
                k = args.k if args.k is not None else data.get("k")
                if k is None:
                    raise ValueError("supply a positive integer k")
                result = compare(
                    data["before"], data["after"], k, control=data.get("control")
                )
    except (OSError, ValueError, TypeError, OverflowError, InvalidOperation) as exc:
        p.error(str(exc))
    summary = result["summary"]
    print(json.dumps(summary if args.summary else result, indent=2, allow_nan=False))
    fail = any(
        summary[key]
        for key in (
            "before_only",
            "after_only",
            "short_pairs",
            "open_boundaries",
            "forced_changes",
        )
    )
    return int(args.require_compatible and fail)


def _entry() -> int:
    """Run the sample from source or from the installed wheel, independent of cwd."""
    import sys
    from pathlib import Path

    if sys.argv[1:] != ["--demo"]:
        if sys.argv[1:] in (["--help"], ["-h"]):
            print("Run the bundled example with driftlens --demo.")
        return main()
    samples = Path(__file__).resolve().parent
    if (
        not (samples / "example.json").is_file()
        or not (samples / "pyproject.toml").is_file()
    ):
        from importlib.metadata import distribution

        dist = distribution("ls787-driftlens")
        suffix = "share/ls787/driftlens/example.json"
        match = next((f for f in dist.files or [] if f.as_posix().endswith(suffix)), None)
        if match is None:
            raise SystemExit(
                "Demo data unavailable. Install a wheel or use the source directory."
            )
        samples = Path(str(dist.locate_file(match))).parent
    return main([str(samples / "example.json")])


if __name__ == "__main__":
    raise SystemExit(_entry())
