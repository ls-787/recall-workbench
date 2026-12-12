"""Reconcile a versioned source log against successful point reads and ranked hits."""

from __future__ import annotations

import argparse
import json
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from typing import Any, Mapping, Optional, Sequence
from uuid import UUID

Row = dict[str, Any]
Key = tuple[str, str]


def _integer(value: Any, low: int = 0) -> int:
    if type(value) is not int or value < low:
        raise ValueError("expected a nonnegative time/checkpoint or positive revision")
    return value


def _label(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("nonempty string namespace and ID required")
    return value


def _keys(row: Any, required: set[str], optional: Optional[set[str]] = None) -> None:
    if not isinstance(row, Mapping) or not required <= row.keys() <= (
        required | (optional or set())
    ):
        raise ValueError("missing or unexpected fields")


def _ids(raw: Any) -> list[str]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("provide a nonempty list of tracked IDs")
    ids = [_label(i) for i in raw]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate target ID")
    return ids


def _point_id(value: Any) -> str:
    if type(value) is int:
        return str(_integer(value))
    return _label(value)


def _point_key(value: str) -> str:
    """Canonicalize only UUID spellings in the Qdrant adapter."""
    raw = value
    if raw.lower().startswith("urn:uuid:"):
        raw = raw[9:]
    elif raw.startswith("{") and raw.endswith("}"):
        raw = raw[1:-1]
    if re.fullmatch(
        r"[0-9a-fA-F]{32}|[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", raw
    ):
        return str(UUID(raw))
    return value


def qdrant_probe(
    namespace: str,
    at_ms: int,
    kind: str,
    ids: Sequence[Any],
    result: Any,
    *,
    through_seq: Optional[int] = None,
) -> Row:
    """Convert a successful Qdrant retrieve/query response to minimal observations.

    Pass a REST envelope or the JSON dumps of the corresponding client result.
    Never pass a partial or failed point read as a successful empty response.
    """
    if not isinstance(ids, (list, tuple)):
        raise ValueError("expected list of target IDs")
    targets = _ids([_point_id(i) for i in ids])
    wanted = {_point_key(target): target for target in targets}
    if len(wanted) != len(targets):
        raise ValueError("duplicate target UUID")
    out: Row = dict(
        namespace=_label(namespace), at_ms=_integer(at_ms), kind=kind, ids=targets, seen=[]
    )
    if through_seq is not None:
        out["through_seq"] = _integer(through_seq)
    if isinstance(result, Mapping) and ("result" in result or "status" in result):
        if result.get("status") != "ok" or "result" not in result:
            raise ValueError("expected a successful Qdrant response")
        result = result["result"]
    if kind == "topk":
        if not isinstance(result, Mapping):
            raise ValueError("expected query result with points")
        result = result.get("points")
    if kind not in ("topk", "fetch") or not isinstance(result, list):
        raise ValueError("expected fetch records or topk points")
    returned = set()
    for point in result:
        if not isinstance(point, Mapping):
            raise ValueError("expected a point")
        if kind == "fetch" and "score" in point:
            raise ValueError("a scored point cannot certify a direct read")
        key = _point_key(_point_id(point.get("id")))
        if key in returned:
            raise ValueError("duplicate point in response")
        returned.add(key)
        if key not in wanted:
            if kind == "fetch":
                raise ValueError("unexpected point in direct read")
            continue
        payload = point.get("payload")
        if payload is not None and not isinstance(payload, Mapping):
            raise ValueError("invalid point payload")
        revision = (payload or {}).get("source_seq")
        if revision is not None:
            revision = _integer(revision, 1)
        out["seen"].append(dict(id=wanted[key], seq=revision))
    return out


def _verdict(write: Row, kind: str, present: bool, seen: Optional[int]) -> str:
    if not present and kind == "topk":
        return "not_ranked"
    if write["op"] == "delete":
        return "deleted_returned" if present else "match"
    if not present:
        return "missing"
    if seen is None:
        return "unversioned"
    if seen < write["seq"]:
        return "older"
    if seen > write["seq"]:
        return "ahead"
    return "match"


def _read(probe: Mapping[str, Any]) -> dict[str, Optional[int]]:
    if not isinstance(probe["seen"], list):
        raise ValueError("seen must list the target IDs returned")
    found: dict[str, Optional[int]] = {}
    for hit in probe["seen"]:
        _keys(hit, {"id", "seq"})
        doc = _label(hit["id"])
        if doc in found:
            raise ValueError("duplicate result")
        found[doc] = None if hit["seq"] is None else _integer(hit["seq"], 1)
    return found


def _fetch_stats(write: Row) -> Row:
    first = last_bad = None
    matched = False
    regressions = 0
    for sample in write["observations"]:
        if sample["kind"] != "fetch" or sample["verdict"] == "unversioned":
            continue
        lag = sample["at_ms"] - write["at_ms"]
        if sample["verdict"] == "match":
            if first is None:
                first = lag
            matched = True
        else:
            regressions += int(matched)
            matched = False
            if first is None:
                last_bad = lag
    status = (
        ("matched" if matched else "regressed")
        if first is not None
        else "censored"
        if last_bad is not None
        else "unobserved"
    )
    return dict(
        status=status,
        first_match_ms=first,
        last_mismatch_before_match_ms=last_bad if first is not None else None,
        censored_after_ms=last_bad if first is None else None,
        regressions=regressions,
    )


def _decision(write: Row, until: int, max_age: Optional[int]) -> str:
    """A later successful point read can clear earlier, but not concurrent, concerns."""
    confirmed = uncertain = mismatch = -1
    for sample in write["observations"]:
        time = sample["at_ms"]
        if sample["verdict"] == "match":
            if sample["kind"] == "fetch":
                confirmed = time
        elif sample["verdict"] == "unversioned":
            uncertain = time
        elif sample["verdict"] != "not_ranked":
            mismatch = time
    if mismatch >= 0 and mismatch >= confirmed:
        return "mismatch"
    if confirmed < 0 or uncertain >= confirmed:
        return "unverified"
    if max_age is not None and until - confirmed > max_age:
        return "expired_check"
    return "confirmed"


def audit(trace: Mapping[str, Any], *, max_age_ms: Optional[int] = None) -> Row:
    """Return per-revision evidence, current decisions and IDs for the next point read."""
    _keys(trace, {"writes", "probes", "until_ms"})
    until = _integer(trace["until_ms"])
    if max_age_ms is not None:
        _integer(max_age_ms)
    if (
        not isinstance(trace["writes"], list)
        or not trace["writes"]
        or not isinstance(trace["probes"], list)
    ):
        raise ValueError("expected writes and probes arrays with at least one write")
    versions: list[Row] = []
    for entry in trace["writes"]:
        _keys(entry, {"namespace", "at_ms", "seq", "op", "id"})
        if entry["op"] not in ("upsert", "delete") or _integer(entry["at_ms"]) > until:
            raise ValueError("invalid operation or write beyond horizon")
        versions.append(
            dict(
                namespace=_label(entry["namespace"]),
                id=_label(entry["id"]),
                at_ms=entry["at_ms"],
                op=entry["op"],
                seq=_integer(entry["seq"], 1),
                observations=[],
            )
        )
    versions.sort(key=lambda r: (r["namespace"], r["seq"]))
    times: dict[Key, list[int]] = defaultdict(list)
    by_key: dict[Key, list[Row]] = defaultdict(list)
    previous: dict[str, tuple[int, int]] = {}
    for write in versions:
        ns = write["namespace"]
        seq, tick = previous.get(ns, (0, 0))
        if write["seq"] == seq or write["at_ms"] < tick:
            raise ValueError(
                "source revisions must be unique and time ordered per namespace"
            )
        previous[ns] = write["seq"], write["at_ms"]
        key = (ns, write["id"])
        if by_key[key]:
            by_key[key][-1]["superseded_at_ms"] = write["at_ms"]
        by_key[key].append(write)
        times[key].append(write["at_ms"])
        write["superseded_at_ms"] = None
    seen_samples: set[tuple[Key, int, str]] = set()
    mismatches: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    for probe in trace["probes"]:
        _keys(probe, {"namespace", "ids", "at_ms", "kind", "seen"}, {"through_seq"})
        ns = _label(probe["namespace"])
        when = _integer(probe["at_ms"])
        kind = probe["kind"]
        if when > until or kind not in ("fetch", "topk"):
            raise ValueError("unknown probe type or probe beyond horizon")
        checkpoint = _integer(probe["through_seq"]) if "through_seq" in probe else None
        ids = _ids(probe["ids"])
        found = _read(probe)
        if found.keys() - set(ids):
            raise ValueError("seen must contain only target IDs")
        for doc in ids:
            key = (ns, doc)
            index = bisect_right(times.get(key, []), when) - 1
            if index < 0:
                raise ValueError("probe target has no preceding source write")
            token = (key, when, kind)
            if token in seen_samples:
                raise ValueError("ambiguous duplicate probe at the same time")
            seen_samples.add(token)
            current = by_key[key][index]
            verdict = _verdict(current, kind, doc in found, found.get(doc))
            stage = (
                "unknown"
                if checkpoint is None
                else "after"
                if checkpoint >= current["seq"]
                else "before"
            )
            counts[verdict] += 1
            if verdict not in ("match", "unversioned", "not_ranked"):
                mismatches[stage] += 1
            current["observations"].append(
                dict(
                    at_ms=when,
                    kind=kind,
                    through_seq=checkpoint,
                    checkpoint=stage,
                    present=doc in found,
                    observed_seq=found.get(doc),
                    verdict=verdict,
                )
            )
    statuses: Counter[str] = Counter()
    fetches: Counter[str] = Counter()
    follow_up: dict[str, list[str]] = defaultdict(list)
    for write in versions:
        write["observations"].sort(key=lambda r: (r["at_ms"], r["kind"]))
        write["fetch"] = _fetch_stats(write)
        fetches[write["fetch"]["status"]] += 1
        if write["superseded_at_ms"] is not None:
            write["decision"] = "superseded"
            continue
        decision = _decision(write, until, max_age_ms)
        write["decision"] = decision
        statuses[decision] += 1
        if decision != "confirmed":
            follow_up[write["namespace"]].append(write["id"])
    return dict(
        summary=dict(
            until_ms=until,
            max_age_ms=max_age_ms,
            revisions=len(versions),
            current=len(by_key),
            confirmed=statuses["confirmed"],
            mismatch=statuses["mismatch"],
            unverified=statuses["unverified"],
            expired_check=statuses["expired_check"],
            fetch_regressions=sum(w["fetch"]["regressions"] for w in versions),
            fetch_censored=fetches["censored"],
            fetch_unobserved=fetches["unobserved"],
            mismatches_after_checkpoint=mismatches["after"],
            mismatches_before_checkpoint=mismatches["before"],
            mismatches_without_checkpoint=mismatches["unknown"],
            observations=dict(sorted(counts.items())),
        ),
        next_fetch=[
            dict(namespace=ns, ids=sorted(ids)) for ns, ids in sorted(follow_up.items())
        ],
        revisions=versions,
    )


def _object(pairs: list[tuple[str, Any]]) -> Row:
    obj: Row = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", help="write and probe log in JSON")
    p.add_argument("--max-age-ms", type=int, help="maximum age of a confirming direct read")
    p.add_argument("--summary", action="store_true", help="print aggregate counters only")
    p.add_argument(
        "--require-confirmed",
        action="store_true",
        help="exit 1 if any current ID needs another read",
    )
    args = p.parse_args(argv)
    try:
        with open(args.path, encoding="utf8") as f:
            data = json.load(f, object_pairs_hook=_object)
        result = audit(data, max_age_ms=args.max_age_ms)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        p.error(str(exc))
    print(
        json.dumps(result["summary"] if args.summary else result, indent=2, allow_nan=False)
    )
    return int(args.require_confirmed and bool(result["next_fetch"]))


def _entry() -> int:
    """Run the sample from source or from the installed wheel, independent of cwd."""
    import sys
    from pathlib import Path

    if sys.argv[1:] != ["--demo"]:
        if sys.argv[1:] in (["--help"], ["-h"]):
            print("Run the bundled example with indexfront --demo.")
        return main()
    samples = Path(__file__).resolve().parent
    if (
        not (samples / "example.json").is_file()
        or not (samples / "pyproject.toml").is_file()
    ):
        from importlib.metadata import distribution

        dist = distribution("ls787-indexfront")
        suffix = "share/ls787/indexfront/example.json"
        match = next((f for f in dist.files or [] if f.as_posix().endswith(suffix)), None)
        if match is None:
            raise SystemExit(
                "Demo data unavailable. Install a wheel or use the source directory."
            )
        samples = Path(str(dist.locate_file(match))).parent
    return main([str(samples / "example.json")])


if __name__ == "__main__":
    raise SystemExit(_entry())
