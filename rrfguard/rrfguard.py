"""Weighted reciprocal rank fusion with one vote per list and a top-k stopping test."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Callable, Mapping, Optional, Sequence


def label(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("identifiers and channel names must be nonempty strings")
    return value


def integer(value: Any, field: str, low: int = 1) -> int:
    if type(value) is not int or not low <= value <= 10**9:
        raise ValueError(f"{field} must be an integer in [{low}, 1000000000]")
    return int(value)


@dataclass(frozen=True)
class Channel:
    name: str
    ids: tuple[str, ...]
    complete: bool
    weight: Fraction

    @classmethod
    def read(cls, row: Mapping[str, Any]) -> Channel:
        if not isinstance(row, Mapping) or set(row) - {"name", "ids", "weight", "complete"}:
            raise ValueError("unexpected channel fields")
        name = label(row.get("name"))
        weight = row.get("weight", 1)
        if type(weight) not in (int, float, Decimal):
            raise ValueError("weight must be numeric")
        number = Decimal(str(weight))
        if not number.is_finite() or not Decimal("1e-12") <= number <= Decimal("1e12"):
            raise ValueError("weight must be finite and in [1e-12, 1e12]")
        ids = row.get("ids")
        if not isinstance(ids, list) or type(row.get("complete")) is not bool:
            raise ValueError("supply an ids array and an explicit complete boolean")
        return cls(name, tuple(label(v) for v in ids), row["complete"], Fraction(number))


def parse(request: Mapping[str, Any]) -> tuple[list[Channel], int, int]:
    if not isinstance(request, Mapping) or set(request) - {"k", "constant", "channels"}:
        raise ValueError("expected channels, k and optional constant")
    data = request.get("channels")
    if not isinstance(data, list) or not data:
        raise ValueError("at least one ranked channel is required")
    channels = [Channel.read(r) for r in data]
    if len({c.name for c in channels}) != len(channels):
        raise ValueError("duplicate channel name")
    return (
        channels,
        integer(request.get("k"), "k"),
        integer(request.get("constant", 60), "constant", 0),
    )


def from_documents(
    name: str, documents: Sequence[Any], *, key: str, complete: bool, weight: float = 1.0
) -> dict[str, Any]:
    """Read metadata from LangChain Documents or serialized document dicts. Never copy text."""
    ids = []
    label(key)
    for item in documents:
        metadata = (
            item.get("metadata")
            if isinstance(item, Mapping)
            else getattr(item, "metadata", None)
        )
        if not isinstance(metadata, Mapping) or key not in metadata:
            raise ValueError("document missing its source metadata")
        ids.append(label(metadata[key]))
    row = dict(name=name, ids=ids, weight=weight, complete=complete)
    Channel.read(row)
    return row


def fuse(request: Mapping[str, Any]) -> dict[str, Any]:
    """Return the observed order, duplicate diagnostics and a sufficient membership test."""
    channels, k, constant = parse(request)
    scores: dict[str, Fraction] = {}
    naive: dict[str, Fraction] = {}
    positions: dict[str, dict[str, int]] = {}
    tails: dict[str, Fraction] = {}
    repeated = []
    for c in channels:
        for rank, doc in enumerate(c.ids, 1):
            contribution = c.weight / (constant + rank)
            naive[doc] = naive.get(doc, Fraction(0)) + contribution
            first = positions.setdefault(doc, {})
            if c.name in first:
                repeated.append(
                    dict(id=doc, channel=c.name, rank=rank, first=first[c.name])
                )
                continue
            first[c.name] = rank
            scores[doc] = scores.get(doc, Fraction(0)) + contribution
        if not c.complete:
            tails[c.name] = c.weight / (constant + len(c.ids) + 1)

    # Dict insertion order gives the first occurrence across the supplied channels.
    order = sorted(scores, key=scores.__getitem__, reverse=True)
    naive_top = sorted(naive, key=naive.__getitem__, reverse=True)[:k]
    top = order[:k]
    unseen = sum(tails.values(), Fraction(0))
    bounds: dict[str, Fraction] = {}
    rows = []
    for doc in order:
        observed = positions[doc]
        upper = (
            scores[doc]
            + unseen
            - sum((tails[ch] for ch in observed if ch in tails), Fraction(0))
        )
        bounds[doc] = upper
        rows.append(
            dict(
                id=doc,
                first=observed,
                score=float(scores[doc]),
                upper=float(upper),
                all_occurrences=float(naive[doc]),
            )
        )
    worst = scores[top[-1]] if len(top) == k else None
    outsider = max(order[k:], key=bounds.__getitem__, default=None)
    if outsider is not None and bounds[outsider] < unseen:
        outsider = None
    possible = unseen if outsider is None else bounds[outsider]
    margin = None if worst is None else worst - possible
    if not tails:
        status = "exhausted"
    elif margin is None:
        status = "too_few"
        outsider = None
        possible = unseen
    elif margin > 0:
        status = "separated"
    elif margin == 0:
        status = "tie_possible"
    else:
        status = "can_change"
    stable = status in ("separated", "exhausted")
    extension = []
    if status in ("too_few", "can_change", "tie_possible"):
        slots = positions[outsider] if outsider is not None else {}
        extension = [
            dict(channel=c.name, rank=len(c.ids) + 1)
            for c in channels
            if c.name in tails and c.name not in slots
        ]
    # Null challenger denotes the same hypothetical new parent in each unfinished list.
    certificate = dict(
        status=status,
        stable=stable,
        challenger=outsider,
        unseen_upper=float(unseen),
        challenger_upper=float(possible),
        kth_lower=None if worst is None else float(worst),
        margin=None if margin is None else float(margin),
        next_occurrences=extension,
    )
    return dict(
        top=top,
        naive_top=naive_top,
        summary=dict(
            k=k,
            constant=constant,
            unique=len(scores),
            raw_slots=sum(len(c.ids) for c in channels),
            repeated_slots=len(repeated),
            changed=top != naive_top,
            membership_changed=set(top) != set(naive_top),
            unfinished=list(tails),
        ),
        certificate=certificate,
        ranking=rows,
        repeated=repeated,
    )


def resolve(
    request: Mapping[str, Any],
    fetch: Callable[[str, int], tuple[Sequence[str], bool]],
    *,
    page: int,
    max_rounds: int = 5,
) -> dict[str, Any]:
    """Fetch longer, snapshot-consistent prefixes until membership is fixed or budget runs out."""
    integer(page, "page")
    integer(max_rounds, "max_rounds", 0)
    channels, k, constant = parse(request)
    current: list[dict[str, Any]] = [
        dict(
            name=c.name,
            ids=list(c.ids),
            complete=c.complete,
            weight=original.get("weight", 1),
        )
        for c, original in zip(channels, request["channels"])
    ]
    history = []
    for turn in range(max_rounds + 1):
        report = fuse(dict(channels=current, constant=constant, k=k))
        state = report["certificate"]["status"]
        history.append(
            dict(
                depths={c["name"]: len(c["ids"]) for c in current},
                top=report["top"],
                status=state,
            )
        )
        if report["certificate"]["stable"] or turn == max_rounds:
            return dict(result=report, history=history, channels=current)
        for channel in current:
            if channel["complete"]:
                continue
            old = channel["ids"]
            limit = len(old) + page
            ids, complete = fetch(channel["name"], limit)
            if (
                not isinstance(ids, (list, tuple))
                or type(complete) is not bool
                or len(ids) > limit
            ):
                raise ValueError(
                    "fetch must return (list of parent IDs, completion flag) within the requested limit"
                )
            values = [label(x) for x in ids]
            if values[: len(old)] != old:
                raise ValueError(
                    "changed retrieval prefix, restart from a consistent snapshot"
                )
            if len(values) == len(old) and not complete:
                raise ValueError("fetch returned no new ranks for an unfinished channel")
            channel["ids"] = values
            channel["complete"] = complete
    raise RuntimeError("invalid iteration budget")


def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    record = {}
    for key, value in pairs:
        if key in record:
            raise ValueError("duplicate JSON field")
        record[key] = value
    return record


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="one JSON fusion request, or - for stdin")
    parser.add_argument(
        "--check", action="store_true", help="exit 1 if membership is uncertified"
    )
    parser.add_argument(
        "--brief", action="store_true", help="omit full ranking and duplicate positions"
    )
    args = parser.parse_args(argv)
    try:
        if args.path == "-":
            data = json.load(sys.stdin, object_pairs_hook=unique, parse_float=Decimal)
        else:
            with open(args.path, encoding="utf8") as f:
                data = json.load(f, object_pairs_hook=unique, parse_float=Decimal)
        result = fuse(data)
    except (
        ValueError,
        OSError,
        TypeError,
        OverflowError,
        InvalidOperation,
        RecursionError,
    ) as exc:
        parser.error(str(exc))
    if args.brief:
        del result["ranking"], result["repeated"]
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(args.check and not result["certificate"]["stable"])


def _entry() -> int:
    """Run the sample from source or from the installed wheel, independent of cwd."""
    import sys
    from pathlib import Path

    if sys.argv[1:] != ["--demo"]:
        if sys.argv[1:] in (["--help"], ["-h"]):
            print("Run the bundled example with rrfguard --demo.")
        return main()
    samples = Path(__file__).resolve().parent
    if (
        not (samples / "example.json").is_file()
        or not (samples / "pyproject.toml").is_file()
    ):
        from importlib.metadata import distribution

        dist = distribution("ls787-rrfguard")
        suffix = "share/ls787/rrfguard/example.json"
        match = next((f for f in dist.files or [] if f.as_posix().endswith(suffix)), None)
        if match is None:
            raise SystemExit(
                "Demo data unavailable. Install a wheel or use the source directory."
            )
        samples = Path(str(dist.locate_file(match))).parent
    return main([str(samples / "example.json"), "--brief"])


if __name__ == "__main__":
    raise SystemExit(_entry())
