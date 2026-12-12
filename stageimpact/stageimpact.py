"""Trace missing evidence and decompose paired changes on an observed retrieval grid."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

Row = dict[str, Any]


def _label(v: Any) -> str:
    if not isinstance(v, str) or not v.strip():
        raise ValueError("identifiers must be nonempty strings")
    return v


def _ids(raw: Any, *, required: bool = False) -> list[str]:
    if not isinstance(raw, list) or (required and not raw):
        raise ValueError("expected a list of identifiers")
    result = [_label(x) for x in raw]
    if len(set(result)) != len(result):
        raise ValueError("duplicate ID in a ranking, label set or configuration")
    return result


def _fields(row: Any, required: set[str], optional: Optional[set[str]] = None) -> None:
    if not isinstance(row, Mapping) or not required <= row.keys() <= required | (
        optional or set()
    ):
        raise ValueError("missing or unexpected fields")


def _integer(x: Any, low: int) -> int:
    if type(x) is not int or not low <= x <= 2**63 - 1:
        raise ValueError("expected a bounded integer cutoff or cost")
    return int(x)


def from_nodes(nodes: Iterable[Any]) -> list[str]:
    """Project ordered LlamaIndex NodeWithScore objects or their model dumps to IDs only."""
    ids = []
    for n in nodes:
        if isinstance(n, Mapping):
            obj = n.get("node")
            if not isinstance(obj, Mapping):
                raise ValueError("expected a NodeWithScore dump")
            raw = obj.get("id_")
        else:
            raw = getattr(n, "node_id", None)
        ids.append(_label(raw))
    return _ids(ids)


def _mask_names(factors: list[str], mask: int) -> list[str]:
    return [f for i, f in enumerate(factors) if mask & (1 << i)]


def _decompose(factors: list[str], values: list[Fraction]) -> Row:
    """Subset differences plus equal shares of each difference for its participants."""
    diff = values.copy()
    for bit in range(len(factors)):
        for mask in range(len(diff)):
            if mask & (1 << bit):
                diff[mask] -= diff[mask ^ (1 << bit)]
    effects = {f: Fraction() for f in factors}
    interactions = []
    for mask, value in enumerate(diff):
        if mask == 0:
            continue
        keys = _mask_names(factors, mask)
        for key in keys:
            effects[key] += value / len(keys)
        if len(keys) > 1:
            interactions.append(dict(enabled=keys, delta=float(value)))
    total = values[-1] - values[0]
    if sum(effects.values(), Fraction()) != total:
        raise RuntimeError("interaction decomposition did not close")
    return dict(
        baseline=float(values[0]),
        full=float(values[-1]),
        delta=float(total),
        standalone={f: float(diff[1 << i]) for i, f in enumerate(factors)},
        interactions=interactions,
        effects={f: float(x) for f, x in effects.items()},
    )


def _trace(
    row: Mapping[str, Any], names: list[str], truth: list[str], k: int
) -> tuple[Row, dict[str, Fraction]]:
    stages = row["stages"]
    _fields(stages, set(names))
    prior: Optional[dict[str, int]] = None
    judged = set(truth)
    steps = []
    missing: dict[str, Row] = {}
    last: dict[str, int] = {}
    for name in names:
        ids = _ids(stages[name])
        positions = {d: i for i, d in enumerate(ids, 1)}
        if prior is not None and not positions.keys() <= prior.keys():
            raise ValueError("new or reintroduced ID after the first stage")
        for doc in truth:
            if doc not in positions and doc not in missing:
                missing[doc] = dict(
                    id=doc,
                    reason="absent" if prior is None else "removed",
                    stage=name,
                    previous_rank=None if prior is None else prior[doc],
                )
        hits = len(judged.intersection(positions))
        top = len(judged.intersection(ids[:k]))
        steps.append(
            dict(
                name=name,
                width=len(ids),
                locked=len(ids) <= k,
                available=hits,
                top_hits=top,
                capacity=min(k, hits),
            )
        )
        prior = last = positions
    for doc in truth:
        if doc in last and last[doc] > k:
            missing[doc] = dict(
                id=doc, reason="below_cutoff", stage=names[-1], rank=last[doc]
            )
    found = sorted((last[d], d) for d in truth if d in last and last[d] <= k)
    metrics = dict(
        recall=Fraction(len(found), len(truth)),
        success=Fraction(int(bool(found))),
        mrr=Fraction(1, found[0][0]) if found else Fraction(),
    )
    if "cost" in row:
        metrics["cost"] = Fraction(_integer(row["cost"], 0))
    info = dict(
        id=row["id"],
        stages=steps,
        retained=[d for _, d in found],
        losses=[missing[d] for d in truth if d in missing],
        **{key: float(v) for key, v in metrics.items()},
    )
    if "cost" in row:
        info["cost"] = row["cost"]
    return info, metrics


def _aggregate(
    details: list[Row],
    scores: list[dict[str, Fraction]],
    names: list[str],
    truth: dict[str, list[str]],
) -> tuple[Row, dict[str, Fraction]]:
    count = len(details)
    avgs = {key: sum((s[key] for s in scores), Fraction()) / count for key in scores[0]}
    totals = []
    for i, name in enumerate(names):
        rows = [d["stages"][i] for d in details]
        ceiling = (
            sum(
                (
                    Fraction(s["capacity"], len(truth[d["id"]]))
                    for s, d in zip(rows, details)
                ),
                Fraction(),
            )
            / count
        )
        actual = (
            sum(
                (
                    Fraction(s["top_hits"], len(truth[d["id"]]))
                    for s, d in zip(rows, details)
                ),
                Fraction(),
            )
            / count
        )
        lost = sum(
            1
            for d in details
            for loss in d["losses"]
            if loss["stage"] == name and loss["reason"] != "below_cutoff"
        )
        totals.append(
            dict(
                name=name,
                slots=sum(s["width"] for s in rows),
                locked=sum(s["locked"] for s in rows),
                first_missing=lost,
                recall=float(actual),
                recall_ceiling=float(ceiling),
            )
        )
    report = dict(
        stages=totals,
        losses=dict(
            sorted(Counter(x["reason"] for d in details for x in d["losses"]).items())
        ),
        traces=details,
        **{key: float(v) for key, v in avgs.items()},
    )
    return report, avgs


def analyze(experiment: Mapping[str, Any], *, query: Optional[str] = None) -> Row:
    """Compare only observed runs on one shared judgment set and one declared snapshot."""
    _fields(experiment, {"snapshot", "k", "stages", "factors", "queries", "runs"})
    snapshot = _label(experiment["snapshot"])
    k = _integer(experiment["k"], 1)
    names = _ids(experiment["stages"], required=True)
    factors = _ids(experiment["factors"], required=True)
    if len(factors) > 8:
        raise ValueError("at most eight switches")
    if len(names) < 2:
        raise ValueError("log at least two stages")
    truth = {}
    queries, runs = experiment["queries"], experiment["runs"]
    if (
        not isinstance(queries, list)
        or not queries
        or not isinstance(runs, list)
        or not runs
    ):
        raise ValueError("expected nonempty queries and runs")
    for entry in queries:
        _fields(entry, {"id", "relevant"})
        q = _label(entry["id"])
        if q in truth:
            raise ValueError("duplicate query")
        truth[q] = _ids(entry["relevant"], required=True)
    if query is not None and _label(query) not in truth:
        raise ValueError("unknown query")
    targets = [query] if query is not None else list(truth)
    totals: dict[int, dict[str, Fraction]] = {}
    reports: dict[int, Row] = {}
    individual: dict[int, list[dict[str, Fraction]]] = {}
    costs: set[bool] = set()
    for run in runs:
        _fields(run, {"snapshot", "enabled", "traces"})
        if run["snapshot"] != snapshot:
            raise ValueError("snapshot mismatch")
        enabled = _ids(run["enabled"])
        if set(enabled) - set(factors):
            raise ValueError("unknown switch")
        mask = sum(1 << factors.index(f) for f in enabled)
        if mask in reports:
            raise ValueError("repeated configuration")
        traces = run["traces"]
        if not isinstance(traces, list):
            raise ValueError("supply a trace list")
        detail_by_id = {}
        for row in traces:
            _fields(row, {"id", "stages"}, {"cost"})
            q = _label(row["id"])
            if q in detail_by_id or q not in truth:
                raise ValueError("duplicate or unexpected query")
            costs.add("cost" in row)
            if len(costs) > 1:
                raise ValueError("supply cost for all traces or none")
            detail_by_id[q] = _trace(row, names, truth[q], k)
        if detail_by_id.keys() != truth.keys():
            raise ValueError("a query is missing from a run")
        individual[mask] = [detail_by_id[q][1] for q in targets]
        report, totals[mask] = _aggregate(
            [detail_by_id[q][0] for q in targets], individual[mask], names, truth
        )
        reports[mask] = dict(enabled=_mask_names(factors, mask), **report)
    size = 1 << len(factors)
    missing = [_mask_names(factors, m) for m in range(size) if m not in reports]
    output: Row = dict(
        status="incomplete" if missing else "complete",
        snapshot=snapshot,
        k=k,
        factors=factors,
        queries=len(targets),
        missing=missing,
        runs=[reports[m] for m in sorted(reports)],
        attribution=None,
        paired=None,
    )
    if missing:
        return output
    output["attribution"] = {
        field: _decompose(factors, [totals[m][field] for m in range(size)])
        for field in totals[0]
    }
    transitions = []
    for i, q in enumerate(targets):
        values = [individual[m][i]["recall"] for m in range(size)]
        credit = _decompose(factors, values)
        transitions.append(
            dict(
                id=q,
                before=float(values[0]),
                after=float(values[-1]),
                outcome="gain"
                if values[-1] > values[0]
                else "loss"
                if values[-1] < values[0]
                else "same",
                effects=credit["effects"],
            )
        )
    counts = Counter(r["outcome"] for r in transitions)
    output["paired"] = dict(
        gains=counts["gain"],
        losses=counts["loss"],
        unchanged=counts["same"],
        by_query=transitions,
    )
    return output


def _unique(pairs: list[tuple[str, Any]]) -> Row:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field")
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="JSON traces, or - for stdin")
    parser.add_argument(
        "--check", action="store_true", help="exit 1 if configurations are missing"
    )
    parser.add_argument("--brief", action="store_true", help="omit per-query evidence")
    parser.add_argument(
        "--query", help="inspect just one query ID after validating the entire experiment"
    )
    args = parser.parse_args(argv)
    try:
        raw = (
            sys.stdin.read()
            if args.path == "-"
            else Path(args.path).read_text(encoding="utf8")
        )
        report = analyze(json.loads(raw, object_pairs_hook=_unique), query=args.query)
        if args.brief:
            for run in report["runs"]:
                del run["traces"]
            if report["paired"] is not None:
                del report["paired"]["by_query"]
        print(json.dumps(report, indent=2, allow_nan=False))
        return int(args.check and bool(report["missing"]))
    except (OSError, ValueError, RecursionError) as exc:
        print("stageimpact:", exc, file=sys.stderr)
        return 2


def _entry() -> int:
    """Run the sample from source or from the installed wheel, independent of cwd."""
    import sys
    from pathlib import Path

    if sys.argv[1:] != ["--demo"]:
        if sys.argv[1:] in (["--help"], ["-h"]):
            print("Run the bundled example with stageimpact --demo.")
        return main()
    samples = Path(__file__).resolve().parent
    if (
        not (samples / "example.json").is_file()
        or not (samples / "pyproject.toml").is_file()
    ):
        from importlib.metadata import distribution

        dist = distribution("ls787-stageimpact")
        suffix = "share/ls787/stageimpact/example.json"
        match = next((f for f in dist.files or [] if f.as_posix().endswith(suffix)), None)
        if match is None:
            raise SystemExit(
                "Demo data unavailable. Install a wheel or use the source directory."
            )
        samples = Path(str(dist.locate_file(match))).parent
    return main([str(samples / "example.json"), "--brief"])


if __name__ == "__main__":
    raise SystemExit(_entry())
