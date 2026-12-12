"""Replay partial and reordered source delivery with the Qdrant Python client in memory."""

import argparse
import json
from pathlib import Path

from qdrant_client import QdrantClient, models

from indexfront import audit, qdrant_probe


def replay(client):
    name = "memories"
    client.create_collection(
        name, vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT)
    )
    writes = []
    probes = []
    source = {}
    replica = {}
    snapshots = {}
    checks = 0
    errors = 0
    ranked_only = []
    through = 0

    def commit(ids, time, delete=False):
        for i in ids:
            seq = len(writes) + 1
            writes.append(
                dict(
                    namespace=name,
                    id=str(i),
                    seq=seq,
                    at_ms=time,
                    op="delete" if delete else "upsert",
                )
            )
            source[i] = None if delete else seq

    def deliver(changes):
        nonlocal through
        points = []
        removed = []
        for i, seq in changes.items():
            if seq is None:
                removed.append(i)
                replica.pop(i, None)
            else:
                points.append(
                    models.PointStruct(
                        id=i, vector=[float(i + 1), 1.0], payload={"source_seq": seq}
                    )
                )
                replica[i] = seq
        if points:
            client.upsert(name, points=points, wait=True)
        if removed:
            client.delete(name, points_selector=removed, wait=True)
        while through < len(writes):
            row = writes[through]
            desired = None if row["op"] == "delete" else row["seq"]
            if replica.get(int(row["id"])) != desired:
                break
            through += 1

    def snapshot(stage, time):
        nonlocal checks, errors
        ids = sorted(source)
        total = client.count(name, exact=True).count
        records = client.retrieve(name, ids=ids, with_payload=True, with_vectors=False)
        search = client.query_points(name, query=[1.0, 0.0], limit=8, with_payload=True)
        actual = {r.id: r.payload["source_seq"] for r in records}
        if actual != replica or len(actual) != total:
            raise ValueError("planned delivery differs from stored IDs or revisions")
        ranked = {x.id for x in search.points}
        if ranked != set(sorted(replica)[-8:]):
            raise ValueError("unexpected top-eight dot-product results")
        point = qdrant_probe(
            name,
            time,
            "fetch",
            ids,
            [p.model_dump(mode="json") for p in records],
            through_seq=through,
        )
        top = qdrant_probe(
            name, time, "topk", ids, search.model_dump(mode="json"), through_seq=through
        )
        probes.extend([point, top])
        ranked_only.append(top)
        state = audit(dict(until_ms=time, writes=writes, probes=probes))
        limited = audit(dict(until_ms=time, writes=writes, probes=ranked_only))
        if limited["summary"]["confirmed"]:
            raise ValueError("a ranked search alone cleared a point read")
        target = {
            int(row["id"]): row["decision"]
            for row in state["revisions"]
            if row["decision"] != "superseded"
        }
        expected_count = sum(v is not None for v in source.values())
        bad_ids = {k for k, v in source.items() if v != actual.get(k)}
        follow = {int(i) for batch in state["next_fetch"] for i in batch["ids"]}
        if follow != bad_ids:
            raise ValueError("targeted follow-up disagrees with independent point reads")
        for i in ids:
            checks += 1
            errors += int(target[i] != ("mismatch" if i in bad_ids else "confirmed"))
        summary = state["summary"]
        snapshots[stage] = dict(
            worker_checkpoint=through,
            expected_count=expected_count,
            exact_count=total,
            missing=sum(v is not None and i not in actual for i, v in source.items()),
            stale=sum(
                v is not None and i in actual and actual[i] != v for i, v in source.items()
            ),
            returned_deletes=sum(v is None and i in actual for i, v in source.items()),
            next_fetch=len(follow),
            matched_points=summary["confirmed"],
            censored_revisions_so_far=summary["fetch_censored"],
            point_regressions_so_far=summary["fetch_regressions"],
            present_outside_top8=len(set(actual) - ranked),
            returned_deletes_outside_top8=sum(
                source[i] is None for i in set(actual) - ranked
            ),
            ranked_only_unverified=limited["summary"]["unverified"],
        )
        return state

    commit(range(120), 0)
    original = source.copy()
    deliver(source)
    snapshot("initial", 10)
    commit(range(48), 20)
    commit(range(48, 72), 20, True)
    commit(range(120, 144), 20)
    deliver({i: source[i] for i in [*range(24), *range(48, 60), *range(120, 132)]})
    snapshot("partial", 30)
    deliver({i: source[i] for i in [*range(24, 48), *range(60, 72), *range(132, 144)]})
    snapshot("caught_up", 50)
    # An old retry and a dropped batch after the forward worker reported completion.
    delay = {i: original[i] for i in [*range(6), *range(48, 51)]}
    delay.update({i: None for i in range(120, 123)})
    deliver(delay)
    snapshot("old_retry", 70)
    deliver({i: source[i] for i in delay})
    final = snapshot("repaired", 90)
    if errors or final["next_fetch"]:
        raise ValueError("direct comparison failed")
    return dict(
        source_mutations=len(writes),
        direct_id_comparisons=checks,
        decision_disagreements=errors,
        masked_by_equal_counts=sum(
            int(x["expected_count"] == x["exact_count"] and x["next_fetch"] > 0)
            for x in snapshots.values()
        ),
        snapshots=snapshots,
        final_summary=final["summary"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    client = QdrantClient(":memory:")
    try:
        result = replay(client)
    finally:
        client.close()
    if (
        args.verify
        and json.loads(Path(__file__).with_name("results.json").read_text(encoding="utf8"))
        != result
    ):
        raise SystemExit("reference results changed")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
