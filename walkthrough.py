"""Replay two synthetic retrieval incidents with the independent local packages."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODULES = (
    "coverrank",
    "depthquota",
    "asofguard",
    "rrfguard",
    "mosaicrank",
    "stageimpact",
    "indexfront",
    "changerecall",
    "driftlens",
    "spanmerge",
)
for module in MODULES:
    sys.path.insert(0, str(ROOT / module))

import asofguard
import changerecall
import coverrank
import depthquota
import driftlens
import indexfront
import mosaicrank
import rrfguard
import spanmerge
import stageimpact


def fixture(name):
    return json.loads((ROOT / name / "example.json").read_text(encoding="utf8"))


def scenario():
    """Original three-question coverage exercise."""
    request = fixture("coverrank")
    return coverrank.audit(request["queries"], request["k"]), coverrank.audit(
        request["queries"], 3
    )


def retrieval(*, calendar_known="2025-03-05T08:50:00Z"):
    """Move one request slot, keeping the total fetch budget and reader size fixed."""
    # The training sample is separate from the replay question. Its labels stay here.
    policy = depthquota.plan(fixture("depthquota"))
    history = fixture("asofguard")["documents"]
    time = "2025-03-05T09:00:00Z"
    note_time = "2025-03-05T08:00:00Z"
    history.update(
        {
            "summary": dict(event_at=note_time, known_at=note_time, sources=[]),
            "copy": dict(event_at=note_time, known_at=note_time, sources=["summary"]),
            "calendar": dict(event_at=note_time, known_at=calendar_known, sources=[]),
        }
    )
    logged = {
        "notes": ["digest", "summary", "copy"],
        "tickets": ["summary", "copy", "calendar"],
    }
    # Audit the entire supplied log. Budget counts entries after eligibility checks.
    checked = asofguard.audit(
        dict(
            k=3,
            documents=history,
            queries=[
                dict(id=name, as_of=time, ranked=docs) for name, docs in logged.items()
            ],
        )
    )
    eligible = {
        q["id"]: [logged[q["id"]][pos - 1] for pos in q["refilled_from"]]
        for q in checked["queries"]
    }
    pool = list(dict.fromkeys(d for docs in eligible.values() for d in docs))
    # Facets are supplied independently of the downstream relevance judgments.
    tags = {
        "summary": ("memo", "date"),
        "copy": ("memo", "date"),
        "calendar": ("schedule", "booking"),
    }
    query = fixture("coverrank")["queries"][0]
    snapshot = "move-at-nine"
    runs = []
    details = []
    for promote in (False, True):
        for shift in (False, True):
            allocation = policy["policy" if shift else "baseline"]
            channels = [
                dict(
                    name=name,
                    ids=ids[: allocation[name]],
                    complete=len(ids) <= allocation[name],
                )
                for name, ids in eligible.items()
            ]
            fused = rrfguard.fuse(dict(k=2, channels=channels))
            handoff = [r["id"] for r in fused["ranking"]]
            candidates = [
                dict(id=d, source=tags[d][0], facets=[tags[d][1]]) for d in handoff
            ]
            if promote:
                adjustment = mosaicrank.rerank(
                    dict(
                        k=2, max_swaps=1, facets=["date", "booking"], candidates=candidates
                    )
                )
                selected = adjustment["selected"]
                ranked = selected + [d for d in handoff if d not in selected]
            else:
                ranked = handoff
            stages = dict(eligible=pool, handoff=handoff, ranked=ranked)
            enabled = [
                f for f, active in [("shift", shift), ("promote", promote)] if active
            ]
            runs.append(
                dict(
                    snapshot=snapshot,
                    enabled=enabled,
                    traces=[dict(id=query["id"], stages=stages)],
                )
            )
            coverage = coverrank.audit([dict(query, ranked=ranked)], 2)["queries"][0]
            details.append(
                dict(
                    enabled=enabled,
                    allocation=allocation,
                    slots=sum(len(r["ids"]) for r in channels),
                    fusion=fused["certificate"],
                    reader=ranked[:2],
                    coverage=coverage,
                )
            )
    # Judge the independent calendar witness separately from the two-source criterion.
    impact = stageimpact.analyze(
        dict(
            snapshot=snapshot,
            k=2,
            stages=["eligible", "handoff", "ranked"],
            factors=["shift", "promote"],
            queries=[dict(id=query["id"], relevant=["calendar"])],
            runs=runs,
        )
    )
    return dict(clock=checked, eligible=eligible, policies=details, impact=impact)


def revision(*, later_read=False):
    """The old desk appears in search even after its deletion was observed."""
    before = [["new", 9], ["old", 7]]
    after = [["old", 8], ["new", 6]]
    rounds = [(10, before), (13, after)]
    changes = changerecall.replay(
        dict(
            k=1,
            confirm=1,
            streams=[
                dict(
                    id="desk",
                    initial=["old"],
                    changes=[dict(id="seat-change", at=10, current=["new"])],
                    probes=[
                        dict(id=f"search-{t}", at=t, ranked=[d for d, _ in hits])
                        for t, hits in rounds
                    ],
                )
            ],
        )
    )
    shift = driftlens.compare(
        [dict(id="desk", hits=before)], [dict(id="desk", hits=after)], 1
    )
    writes = [
        dict(namespace="desks", id=d, seq=i, at_ms=t, op=op)
        for i, (t, d, op) in enumerate(
            [(1, "old", "upsert"), (10, "new", "upsert"), (11, "old", "delete")], 1
        )
    ]
    version = {"old": 1, "new": 2}

    def observed(t, kind, ids):
        return dict(
            namespace="desks",
            kind=kind,
            at_ms=t,
            ids=["old", "new"],
            seen=[dict(id=d, seq=version[d]) for d in ids],
        )

    probes = [observed(t, "topk", [d for d, _ in hits]) for t, hits in rounds]
    probes.append(observed(12, "fetch", ["new"]))
    if later_read:
        probes.append(observed(14, "fetch", ["new"]))
    check = indexfront.audit(dict(until_ms=14, writes=writes, probes=probes))
    # Use the actual conflicting search IDs to recover both versions for inspection.
    evidence = fixture("spanmerge")
    lookup = {r["id"]: r for r in evidence["chunks"]}
    evidence["chunks"] = [lookup[d] for d, _ in after]
    packed = spanmerge.pack(evidence, include_text=True)
    return dict(index=check, changes=changes, drift=shift, quotes=packed)


def describe_retrieval(report):
    flag = report["clock"]["queries"][0]["flags"][0]
    chain = " -> ".join(flag["witnesses"][0]["path"])
    print(f"09:00  Excluded {chain}")
    for name, row in zip(
        ["Baseline", "Shift only", "Promote only", "Both"], report["policies"]
    ):
        view = " + ".join(row["reader"])
        evidence = row["coverage"]
        print(
            f"{name:12}  {view:20}  {evidence['matched']}/{evidence['needed']} independent sources"
        )
    change = report["impact"]["attribution"]["recall"]["interactions"][0]
    print(f"Calendar Recall@2 interaction {change['delta']:+.1f} on one synthetic query")


def describe_revision(report):
    print("Old and new desk records")
    for b in report["quotes"]["blocks"]:
        print(f"{b['revision']}  {b['text']}")
    print(f"Forced top-one changes {report['drift']['summary']['forced_changes']}")
    print(f"Retrieval relapses {report['changes']['summary']['relapses']}")
    pending = [d for group in report["index"]["next_fetch"] for d in group["ids"]]
    print("Next point read", ", ".join(pending) if pending else "none")


def describe_coverage(result):
    before, after = result
    first, _, third = before["queries"]
    s = before["summary"]
    print(f"Top {s['k']}    {s['with_hit']} hits, {s['complete']} complete")
    print(
        f"Top 3    {after['summary']['with_hit']} hits, {after['summary']['complete']} complete"
    )
    print(f"{first['id']} needs a second source at rank {first['first_complete']}")
    print(f"{third['id']} is missing {', '.join(third['absent_from_run'])} at every depth")


def main(argv=None):
    cases = {
        "retrieval": (retrieval, describe_retrieval),
        "revision": (revision, describe_revision),
        "coverage": (scenario, describe_coverage),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=[*cases, "all"], default="retrieval")
    parser.add_argument(
        "--json",
        action="store_true",
        help="include machine-readable intermediate decisions",
    )
    args = parser.parse_args(argv)
    output = {
        name: generate()
        for name, (generate, _) in cases.items()
        if args.case in (name, "all")
    }
    if args.json:
        print(json.dumps(output, indent=2, allow_nan=False))
    else:
        for i, (name, report) in enumerate(output.items()):
            if i:
                print()
            cases[name][1](report)


if __name__ == "__main__":
    main()
