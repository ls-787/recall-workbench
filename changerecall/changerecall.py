"""Replay retrieval probes across ordered changes in the evidence for one fact at a time."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable, Mapping, NamedTuple, Optional, Sequence


def _id(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("use nonempty string identifiers")
    return raw


def _ids(raw: Any, *, repeat: bool = False) -> list[str]:
    if not isinstance(raw, list):
        raise ValueError("expected an array of IDs")
    items = [_id(x) for x in raw]
    if not repeat and len(items) != len(set(items)):
        raise ValueError("duplicate evidence ID")
    return items


def _tick(raw: Any) -> int:
    if type(raw) is not int or raw < 0:
        raise ValueError("timestamps must be nonnegative integer ticks")
    return raw


def _record(item: Any, fields: set[str], name: str) -> None:
    if not isinstance(item, Mapping) or set(item) != fields:
        raise ValueError(f"{name} requires exactly " + ", ".join(sorted(fields)))


class _Change(NamedTuple):
    id: str
    at: int
    current: list[str]


class _Probe(NamedTuple):
    id: str
    at: int
    ranked: list[str]


def _from_scores(scores: Any, k: int) -> list[str]:
    """Read one BEIR-style score row. Ties involving a top-k position need explicit ranks."""
    if not isinstance(scores, Mapping):
        raise ValueError("provide a mapping of document IDs to scores per probe")
    items = []
    for doc, score in scores.items():
        if type(score) not in (int, float, Decimal):
            raise ValueError("expected finite numeric scores")
        number = Decimal.from_float(score) if isinstance(score, float) else Decimal(score)
        if not number.is_finite():
            raise ValueError("expected finite numeric scores")
        items.append((_id(doc), number))
    items.sort(key=lambda pair: pair[1], reverse=True)
    if any(items[i][1] == items[i + 1][1] for i in range(min(k, len(items) - 1))):
        raise ValueError("ambiguous top-k score tie, supply logged ranked lists")
    return [doc for doc, _ in items]


def _changes(items: Any, initial: list[str]) -> list[_Change]:
    if not isinstance(items, list) or not items:
        raise ValueError("at least one change per stream required")
    result: list[_Change] = []
    seen = set()
    previous = set(initial)
    for row in items:
        _record(row, {"id", "at", "current"}, "change")
        event = _Change(_id(row["id"]), _tick(row["at"]), _ids(row["current"]))
        if event.id in seen or (result and event.at <= result[-1].at):
            raise ValueError("require unique changes in strictly increasing tick order")
        if previous.intersection(event.current) or (not previous and not event.current):
            raise ValueError(
                "adjacent revisions must differ and have disjoint evidence IDs"
            )
        previous = set(event.current)
        seen.add(event.id)
        result.append(event)
    return result


def _probes(
    items: Any,
    first_tick: int,
    scores: Optional[Mapping[str, Any]],
    k: int,
    seen: set[str],
) -> list[_Probe]:
    if not isinstance(items, list):
        raise ValueError("probes must be an array")
    fields = {"id", "at", "ranked"} if scores is None else {"id", "at"}
    result: list[_Probe] = []
    for row in items:
        _record(row, fields, "probe")
        name = _id(row["id"])
        at = _tick(row["at"])
        if name in seen:
            raise ValueError("probe IDs must be unique across streams")
        if at < first_tick or (result and at <= result[-1].at):
            raise ValueError(
                "order probes strictly by tick, starting at or after first change"
            )
        if scores is None:
            ranked = _ids(row["ranked"], repeat=True)
        else:
            if name not in scores:
                raise ValueError(
                    "missing probe in score run, use {} for an observed empty result"
                )
            ranked = _from_scores(scores[name], k)
        result.append(_Probe(name, at, ranked))
        seen.add(name)
    return result


def _judge(
    probe: _Probe,
    current: set[str],
    past: Mapping[str, Optional[str]],
    declared: set[str],
    k: int,
    policy: str,
) -> dict[str, Any]:
    """Record the first witness of each class without assigning meaning to distractors."""
    prefix = probe.ranked[:k]
    first: dict[str, dict[str, Any]] = {}
    for rank, doc in enumerate(prefix, 1):
        if doc not in declared:
            continue
        if doc in current:
            kind = "current"
        elif doc in past:
            kind = "old"
        else:
            kind = "premature"
        if kind not in first:
            first[kind] = dict(document=doc, rank=rank)
            if kind == "old":
                first[kind]["last_change"] = past[doc]
    if "premature" in first:
        state = "premature"
    elif "current" in first and "old" in first:
        state = (
            "current_first"
            if first["current"]["rank"] < first["old"]["rank"]
            else "old_first"
        )
    elif "current" in first:
        state = "current_only"
    elif "old" in first:
        state = "old_only"
    else:
        state = "unjudged" if prefix else "abstained"
    if not current:
        passed = state == "abstained"
    else:
        passed = state == "current_only" or (
            policy == "leading" and state == "current_first"
        )
    return dict(
        id=probe.id,
        at=probe.at,
        state=state,
        passed=passed,
        witnesses=first,
        positions=len(prefix),
        repeats=len(prefix) - len(set(prefix)),
    )


def _episode(
    stream: str,
    change: _Change,
    until: Optional[int],
    observations: list[dict[str, Any]],
    confirm: int,
) -> dict[str, Any]:
    def mark(point: dict[str, Any]) -> dict[str, Any]:
        return dict(probe=point["id"], delay=point["at"] - change.at)

    streak = 0
    first_pass = None
    first_confirmation = None
    relapses = []
    for probe in observations:
        if probe["passed"]:
            streak += 1
            if first_pass is None:
                first_pass = mark(probe)
            if streak == confirm and first_confirmation is None:
                first_confirmation = mark(probe)
        else:
            if streak:
                relapses.append(probe["id"])
            streak = 0
    if not observations:
        status = "unobserved"
    elif first_pass is None:
        status = "no_pass"
    elif not streak:
        status = "regressed"
    elif streak < confirm:
        status = "pending"
    else:
        status = "confirmed"
    return dict(
        stream=stream,
        change=change.id,
        at=change.at,
        until=until,
        current=change.current,
        withdrawal=not change.current,
        status=status,
        first_pass=first_pass,
        first_confirmation=first_confirmation,
        relapse_probes=relapses,
        end_streak=streak,
        end_streak_start=mark(observations[-streak]) if streak else None,
        last_observed=mark(observations[-1]) if observations else None,
        probes=observations,
    )


def replay(
    manifest: Mapping[str, Any],
    *,
    k: Optional[int] = None,
    confirm: Optional[int] = None,
    policy: str = "leading",
    scores: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Evaluate changes over [at, next change), retaining unobserved episodes."""
    if not isinstance(manifest, Mapping) or set(manifest) - {"k", "confirm", "streams"}:
        raise ValueError("expected streams, k and optional confirm")
    if k is None:
        k = manifest.get("k")
    if confirm is None:
        confirm = manifest.get("confirm", 2)
    if type(k) is not int or k < 1 or type(confirm) is not int or confirm < 1:
        raise ValueError("k and confirm must be positive integers")
    if policy not in ("leading", "clean"):
        raise ValueError("policy must be leading or clean")
    if scores is not None and not isinstance(scores, Mapping):
        raise ValueError("external scores must map probe IDs to score rows")
    streams = manifest.get("streams")
    if not isinstance(streams, list) or not streams:
        raise ValueError("expected a nonempty array of streams")
    seen: set[str] = set()
    probe_ids: set[str] = set()
    episodes = []
    for stream in streams:
        _record(stream, {"id", "initial", "changes", "probes"}, "stream")
        name = _id(stream["id"])
        if name in seen:
            raise ValueError("duplicate stream ID")
        seen.add(name)
        initial = _ids(stream["initial"])
        changes = _changes(stream["changes"], initial)
        probes = _probes(stream["probes"], changes[0].at, scores, k, probe_ids)
        declared = set(initial)
        for change in changes:
            declared.update(change.current)
        past: dict[str, Optional[str]] = {d: None for d in initial}
        cursor = 0
        for i, change in enumerate(changes):
            until = changes[i + 1].at if i + 1 < len(changes) else None
            current = set(change.current)
            details = []
            while cursor < len(probes) and (until is None or probes[cursor].at < until):
                details.append(_judge(probes[cursor], current, past, declared, k, policy))
                cursor += 1
            episodes.append(_episode(name, change, until, details, confirm))
            for doc in current:
                past[doc] = change.id
    if scores is not None and set(scores) != probe_ids:
        raise ValueError("score run contains unknown probes")
    statuses = Counter(e["status"] for e in episodes)
    points = [p for e in episodes for p in e["probes"]]
    return dict(
        summary=dict(
            k=k,
            confirm=confirm,
            policy=policy,
            streams=len(streams),
            episodes=len(episodes),
            withdrawals=sum(e["withdrawal"] for e in episodes),
            unobserved=statuses["unobserved"],
            no_pass=statuses["no_pass"],
            regressed=statuses["regressed"],
            pending=statuses["pending"],
            confirmed_at_end=statuses["confirmed"],
            ever_confirmed=sum(e["first_confirmation"] is not None for e in episodes),
            episodes_with_relapse=sum(bool(e["relapse_probes"]) for e in episodes),
            relapses=sum(len(e["relapse_probes"]) for e in episodes),
            probes=len(points),
            passes=sum(p["passed"] for p in points),
            current_hits=sum("current" in p["witnesses"] for p in points),
            co_returned=sum(
                "current" in p["witnesses"] and "old" in p["witnesses"] for p in points
            ),
            abstentions=sum(p["state"] == "abstained" for p in points),
            states=dict(sorted(Counter(p["state"] for p in points).items())),
        ),
        episodes=episodes,
    )


def longmemeval_update(
    row: Mapping[str, Any], rankings: Mapping[int, Iterable[int]]
) -> dict[str, Any]:
    """Convert an answerable knowledge-update row and prefix rankings into one stream."""
    if not isinstance(row, Mapping) or not isinstance(rankings, Mapping):
        raise ValueError("expected one record and a prefix-to-ranking mapping")
    name = _id(row.get("question_id"))
    if row.get("question_type") != "knowledge-update" or name.endswith("_abs"):
        raise ValueError("requires an answerable knowledge-update row")
    sessions = _ids(row.get("haystack_session_ids"), repeat=True)
    labels = _ids(row.get("answer_session_ids"))
    if (
        len(labels) != 2
        or not labels[0].endswith("_1")
        or labels[1] != labels[0][:-1] + "2"
        or any(sessions.count(doc) != 1 for doc in labels)
    ):
        raise ValueError("expected an unambiguous _1 then _2 session pair")
    old, new = (sessions.index(label) for label in labels)
    if old >= new:
        raise ValueError("update must follow the original session")
    lengths = [_tick(length) for length in rankings]
    probes = []
    for length in sorted(lengths):
        if not new < length <= len(sessions):
            raise ValueError("prefix must include the update and fit the session list")
        order = list(rankings[length])
        if any(type(x) is not int or x < 0 or x >= length for x in order):
            raise ValueError("expected zero-based indices inside the prefix")
        probes.append(dict(id=f"{name}/{length}", at=length, ranked=list(map(str, order))))
    return dict(
        id=name,
        initial=[str(old)],
        changes=[dict(id="update", at=new + 1, current=[str(new)])],
        probes=probes,
    )


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="JSON stream manifest")
    parser.add_argument("--scores", help="JSON score run in place of inline ranked lists")
    parser.add_argument("--k", type=int, help="override retrieval depth")
    parser.add_argument("--confirm", type=int, help="consecutive passes required")
    parser.add_argument("--policy", choices=("leading", "clean"), default="leading")
    parser.add_argument("--summary", action="store_true", help="omit identifiers")
    parser.add_argument(
        "--require-stable",
        action="store_true",
        help="require a confirmed ending for every change",
    )
    args = parser.parse_args(argv)
    try:
        with open(args.path, encoding="utf8") as f:
            data = json.load(f, object_pairs_hook=_unique)
        scores = None
        if args.scores is not None:
            with open(args.scores, encoding="utf8") as f:
                scores = json.load(f, object_pairs_hook=_unique, parse_float=Decimal)
            if not isinstance(scores, dict):
                raise ValueError("expected an object of score rows")
        report = replay(
            data, k=args.k, confirm=args.confirm, policy=args.policy, scores=scores
        )
    except (
        OSError,
        TypeError,
        ValueError,
        OverflowError,
        RecursionError,
        InvalidOperation,
    ) as exc:
        parser.error(str(exc))
    summary = report["summary"]
    print(json.dumps(summary if args.summary else report, indent=2, allow_nan=False))
    return int(args.require_stable and summary["confirmed_at_end"] != summary["episodes"])


def _entry() -> int:
    """Run the sample from source or from the installed wheel, independent of cwd."""
    import sys
    from pathlib import Path

    if sys.argv[1:] != ["--demo"]:
        if sys.argv[1:] in (["--help"], ["-h"]):
            print("Run the bundled example with changerecall --demo.")
        return main()
    samples = Path(__file__).resolve().parent
    if (
        not (samples / "example.json").is_file()
        or not (samples / "pyproject.toml").is_file()
    ):
        from importlib.metadata import distribution

        dist = distribution("ls787-changerecall")
        suffix = "share/ls787/changerecall/example.json"
        match = next((f for f in dist.files or [] if f.as_posix().endswith(suffix)), None)
        if match is None:
            raise SystemExit(
                "Demo data unavailable. Install a wheel or use the source directory."
            )
        samples = Path(str(dist.locate_file(match))).parent
    return main([str(samples / "example.json")])


if __name__ == "__main__":
    raise SystemExit(_entry())
