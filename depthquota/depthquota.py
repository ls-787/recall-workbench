"""Calibrate fixed per-retriever candidate limits from overlapping ranked traces."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

Object = dict[str, Any]
Depths = dict[str, int]
MAX_PLANS = 100_000


def _id(x: Any) -> str:
    if not isinstance(x, str) or not x.strip() or x != x.strip():
        raise ValueError("expected a nonempty identifier without outer whitespace")
    x.encode("utf8")
    return x


def _number(x: Any, minimum: int = 0) -> int:
    if isinstance(x, bool) or not isinstance(x, int) or x < minimum:
        raise ValueError(f"expected an integer >= {minimum}")
    return x


def _fields(x: Any, required: str, optional: str = "") -> None:
    if not isinstance(x, dict) or not set(required.split()) <= x.keys() <= set(
        required.split() + optional.split()
    ):
        raise ValueError(f"expected {required} (optional: {optional or 'none'})")


def _array(x: Any, *, unique: bool = True) -> list[str]:
    if not isinstance(x, list):
        raise ValueError("expected a list of identifiers")
    values = [_id(s) for s in x]
    if unique and len(values) != len(set(values)):
        raise ValueError("duplicate identifier in a set")
    return values


def capture(
    query_id: str,
    group: str,
    relevant: Sequence[str],
    results: Mapping[str, Iterable[Any]],
    *,
    exhausted: Sequence[str] = (),
) -> Object:
    """Project LangChain Document results to IDs, preserving duplicate positions."""
    if isinstance(relevant, str) or isinstance(exhausted, str):
        raise ValueError("expected sequences of identifiers")
    labels = _array(list(relevant))
    done = _array(list(exhausted))
    if not labels or not results or not set(done) <= results.keys():
        raise ValueError("need positive labels and named runs with known exhaustion flags")
    return {
        "id": _id(query_id),
        "group": _id(group),
        "relevant": labels,
        "runs": {
            _id(name): [_id(getattr(d, "id", None)) for d in docs]
            for name, docs in results.items()
        },
        "exhausted": done,
    }


@dataclass(frozen=True)
class _Channel:
    name: str
    floor: int
    cap: int
    unit: int
    start: int

    def cost(self, depth: int) -> int:
        return self.start + self.unit * depth if depth else 0

    def affordable(self, available: int) -> int:
        return min(self.cap, max(0, (available - self.start) // self.unit))


def _config(spec: Object) -> tuple[int, list[_Channel], Depths]:
    _fields(spec, "budget channels baseline calibration")
    budget = _number(spec["budget"], 1)
    items, old = spec["channels"], spec["baseline"]
    if not isinstance(items, dict) or not 2 <= len(items) <= 16:
        raise ValueError("use between two and sixteen channels")
    if not isinstance(old, dict) or old.keys() != items.keys():
        raise ValueError("baseline must specify every channel")
    channels = []
    for name in sorted(_id(k) for k in items):
        raw = items[name]
        _fields(raw, "max", "min unit start")
        c = _Channel(
            name,
            _number(raw.get("min", 0)),
            _number(raw["max"], 1),
            _number(raw.get("unit", 1), 1),
            _number(raw.get("start", 0)),
        )
        if c.cap > 4096 or not c.floor <= _number(old[name]) <= c.cap:
            raise ValueError("require min <= baseline <= max <= 4096")
        channels.append(c)
    if sum(c.cost(old[c.name]) for c in channels) > budget:
        raise ValueError("baseline exceeds budget")
    return budget, channels, {c.name: old[c.name] for c in channels}


@dataclass(frozen=True)
class _Row:
    key: str
    group: str
    labels: set[str]
    runs: dict[str, list[str]]


def _rows(data: Any, required: Depths) -> list[_Row]:
    if not isinstance(data, list) or not data:
        raise ValueError("provide a nonempty list of labeled queries")
    seen: set[str] = set()
    rows: list[_Row] = []
    for raw in data:
        _fields(raw, "id group relevant runs", "exhausted")
        key, group = _id(raw["id"]), _id(raw["group"])
        labels = set(_array(raw["relevant"]))
        done = set(_array(raw.get("exhausted", [])))
        if key in seen or not labels:
            raise ValueError("query IDs must be unique and labels nonempty")
        seen.add(key)
        runs = raw["runs"]
        if (
            not isinstance(runs, dict)
            or runs.keys() != required.keys()
            or not done <= runs.keys()
        ):
            raise ValueError(
                "provide every configured channel and flag only known channels"
            )
        parsed = {name: _array(ids, unique=False) for name, ids in runs.items()}
        for name, k in required.items():
            if len(parsed[name]) < k and name not in done:
                raise ValueError(
                    f"query {len(rows) + 1}: short trace for {name}, need {k} or explicit exhaustion"
                )
        rows.append(_Row(key, group, labels, parsed))
    return rows


def _prefixes(rows: list[_Row], caps: Depths) -> dict[str, list[int]]:
    # One bit per (query, relevant document). OR across branches removes overlap.
    bits = {name: [0] * (k + 1) for name, k in caps.items()}
    offset = 0
    for row in rows:
        labels = {doc: offset + i for i, doc in enumerate(sorted(row.labels))}
        offset += len(labels)
        for name, k in caps.items():
            for rank, doc in enumerate(row.runs[name][:k], 1):
                if doc in labels:
                    bits[name][rank] |= 1 << labels[doc]
    for line in bits.values():
        for i in range(1, len(line)):
            line[i] |= line[i - 1]
    return bits


def _count(bits: int) -> int:
    if sys.version_info >= (3, 10):
        return bits.bit_count()
    return bin(bits).count("1")


def _fit(rows: list[_Row], channels: list[_Channel], budget: int, old: Depths) -> Object:
    base_costs = [c.cost(c.floor) for c in channels]
    extra = budget - sum(base_costs)
    caps = {c.name: c.affordable(extra + base_costs[i]) for i, c in enumerate(channels)}
    masks = _prefixes(rows, caps)
    # Best count and tie-breaks per cost. Prefer the current policy at equal cost.
    best: dict[int, tuple[int, bool, tuple[int, ...]]] = {}
    examined = 0

    def visit(index: int, remaining: int, mask: int, chosen: tuple[int, ...]) -> None:
        nonlocal examined
        if index == len(channels):
            examined += 1
            if examined > MAX_PLANS:
                raise ValueError(
                    "more than 100000 feasible policies, reduce channel ranges"
                )
            cost = budget - remaining
            entry = (-_count(mask), chosen != tuple(old.values()), chosen)
            if cost not in best or entry < best[cost]:
                best[cost] = entry
            return
        c = channels[index]
        allowed = remaining + base_costs[index]
        for k in range(c.floor, c.affordable(allowed) + 1):
            visit(index + 1, allowed - c.cost(k), mask | masks[c.name][k], (*chosen, k))

    visit(0, extra, 0, ())
    frontier: list[Object] = []
    for cost, (negative, _, choices) in sorted(best.items()):
        if not frontier or -negative > frontier[-1]["recovered"]:
            frontier.append(
                dict(
                    cost=cost,
                    recovered=-negative,
                    depths={name: choices[i] for i, name in enumerate(caps)},
                )
            )
    signal = frontier[-1]["recovered"] > 0
    return {
        "budget": budget,
        "baseline": old,
        "status": "fitted" if signal else "no_signal",
        "policy": frontier[-1]["depths"] if signal else old.copy(),
        "feasible_plans": examined,
        "frontier": frontier,
    }


def _score(
    rows: list[_Row], channels: list[_Channel], depths: Depths
) -> tuple[Object, list[int]]:
    counts = []
    fetched = duplicate_slots = repeated_labels = 0
    for row in rows:
        ids = [x for name, k in depths.items() for x in row.runs[name][:k]]
        recovered = len(set(ids) & row.labels)
        counts.append(recovered)
        fetched += len(ids)
        duplicate_slots += len(ids) - len(set(ids))
        repeated_labels += sum(x in row.labels for x in ids) - recovered
    return dict(
        cost_per_request=sum(c.cost(depths[c.name]) for c in channels),
        fetched=fetched,
        duplicate_slots=duplicate_slots,
        repeated_positives=repeated_labels,
        recovered=sum(counts),
        micro_recall=sum(counts) / sum(len(r.labels) for r in rows),
    ), counts


def _compare(
    rows: list[_Row], channels: list[_Channel], old: Depths, policy: Depths
) -> Object:
    baseline, before = _score(rows, channels, old)
    metrics, after = _score(rows, channels, policy)
    return dict(
        queries=len(rows),
        groups=len({r.group for r in rows}),
        positives=sum(len(r.labels) for r in rows),
        baseline=baseline,
        policy=metrics,
        won=sum(after[i] > x for i, x in enumerate(before)),
        lost=sum(after[i] < x for i, x in enumerate(before)),
        tied=sum(after[i] == x for i, x in enumerate(before)),
    )


def plan(spec: Object, holdout: list[Object] | None = None) -> Object:
    """Freeze a global request policy on calibration before inspecting holdout rows."""
    budget, channels, old = _config(spec)
    floor = sum(c.cost(c.floor) for c in channels)
    required = {c.name: c.affordable(budget - floor + c.cost(c.floor)) for c in channels}
    rows = _rows(spec["calibration"], required)
    report = _fit(rows, channels, budget, old)
    policy = report["policy"]
    report["calibration"] = _compare(rows, channels, old, policy)
    if holdout is not None:
        test = _rows(holdout, {k: max(old[k], policy[k]) for k in old})
        if {r.key for r in rows} & {r.key for r in test} or {r.group for r in rows} & {
            r.group for r in test
        }:
            raise ValueError("calibration and holdout share a query or group")
        report["holdout"] = _compare(test, channels, old, policy)
    return report


def _unique(items: list[tuple[str, Any]]) -> Object:
    if len(dict(items)) != len(items):
        raise ValueError("duplicate JSON key")
    return dict(items)


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf8"), object_pairs_hook=_unique)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec", type=Path, help="JSON cost model, baseline and calibration rows")
    p.add_argument("--holdout", type=Path, help="independent JSON array of labeled traces")
    p.add_argument(
        "--require-gain",
        action="store_true",
        help="fail unless more held-out positives are recovered",
    )
    args = p.parse_args(argv)
    try:
        test = _load(args.holdout) if args.holdout else None
        if args.holdout and not isinstance(test, list):
            raise ValueError("holdout must be an array")
        if args.require_gain and not args.holdout:
            raise ValueError("--require-gain needs --holdout")
        report = plan(_load(args.spec), test)
        print(json.dumps(report, indent=2, allow_nan=False))
        if args.require_gain:
            scores = report["holdout"]
            return int(scores["policy"]["recovered"] <= scores["baseline"]["recovered"])
        return int(report["status"] == "no_signal")
    except (ValueError, OSError, RecursionError) as exc:
        print(f"depthquota: {exc}", file=sys.stderr)
        return 2


def _entry() -> int:
    """Run the sample from source or from the installed wheel, independent of cwd."""
    import sys
    from pathlib import Path

    if sys.argv[1:] != ["--demo"]:
        if sys.argv[1:] in (["--help"], ["-h"]):
            print("Run the bundled example with depthquota --demo.")
        return main()
    samples = Path(__file__).resolve().parent
    if (
        not (samples / "example-holdout.json").is_file()
        or not (samples / "pyproject.toml").is_file()
    ):
        from importlib.metadata import distribution

        dist = distribution("ls787-depthquota")
        suffix = "share/ls787/depthquota/example-holdout.json"
        match = next((f for f in dist.files or [] if f.as_posix().endswith(suffix)), None)
        if match is None:
            raise SystemExit(
                "Demo data unavailable. Install a wheel or use the source directory."
            )
        samples = Path(str(dist.locate_file(match))).parent
    return main(
        [str(samples / "example.json"), "--holdout", str(samples / "example-holdout.json")]
    )


if __name__ == "__main__":
    raise SystemExit(_entry())
