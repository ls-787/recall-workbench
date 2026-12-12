# Indexfront

Reconcile source writes with point reads and search hits, isolating stale revisions and unconfirmed deletes behind a worker checkpoint.

[中文入口](../README.zh-CN.md) · [Comparison and trade-offs](BENCHMARK.md) · [Compatibility](../CHANGELOG.md)

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python indexfront.py example.json
```

Selected output from the bundled example, using dotted paths and zero-based array indices.

```json
{
  "summary.current": 4,
  "summary.confirmed": 2,
  "summary.mismatch": 1,
  "summary.unverified": 1,
  "summary.mismatches_after_checkpoint": 1,
  "summary.fetch_regressions": 1
}
```

Install only this tool in a virtual environment. The installed command includes the sample files. [Pinned installation](../INSTALL.md) is available for reproducible runs.

```sh
python -m pip install 'git+https://github.com/ls-787/recall-workbench.git#subdirectory=indexfront'
indexfront --demo
```

## Two IDs need a second look

In the bundled trace, the worker reports progress through revision 6. A direct read of `a` showed revision 3 at 50 ms. At 90 ms that same ID returned revision 1. A search omitted both `b` and `d`, yet only `b` has a successful point read confirming absence after deletion. The next read needs just `a` and `d`.

```python
import json
from pathlib import Path
from indexfront import audit, qdrant_probe

trace = json.loads(Path("example.json").read_text())
before = audit(trace)
assert before["next_fetch"] == [{"namespace": "notes", "ids": ["a", "d"]}]
assert before["revisions"][2]["fetch"]["regressions"] == 1

# Synthetic successful response to a point retrieval for exactly the two requested keys.
reply = {
    "status": "ok",
    "result": [
        {"id": "a", "payload": {"source_seq": 3}},
        {"id": "d", "payload": {"source_seq": 6}},
    ],
}
trace["probes"].append(qdrant_probe("notes", 95, "fetch", ["a", "d"], reply, through_seq=6))
after = audit(trace)
assert after["next_fetch"] == []
assert after["summary"]["fetch_regressions"] == 1
```

The sample uses short labels for readability. In Qdrant use valid numeric IDs or UUIDs. A subsequent matching point read clears a pending check while preserving the earlier regression.

## Connect a change feed

1. Export an ordered source log for each collection or tenant. Every entry in `writes` has a nonempty `namespace`, string `id`, positive integer `seq`, nonnegative integer `at_ms` and `op` of `upsert` or `delete`. Persist that source revision as `payload.source_seq` with the corresponding vector. Give each change its own sequence number even inside a batch. Retain tombstones in the source log.
2. Log each successful read in `probes` with the same clock, namespace, `kind`, tracked `ids` and `seen` array. List every returned target as `{"id":"a","seq":3}`. Use a null sequence for a returned point lacking its revision. Set the root `until_ms` to the observation horizon. The optional `through_seq` is the last contiguous source revision the worker reported handling at that read. Keep the worker's sequence domain separate from internal point versions and vendor log offsets. Omit this field if unavailable.
3. Collect a `fetch` using [retrieve by IDs](https://api.qdrant.tech/api-reference/points/get-points) for precisely the requested keys. Only a complete successful response can establish absence. Exclude partial responses, timeouts and failures. A `topk` [query](https://api.qdrant.tech/api-reference/search/query-points) reports positive evidence only. Search filters and limited depth can both omit a stored ID.
4. Pass a successful REST body to `qdrant_probe` as above. With the Python client pass `[p.model_dump(mode="json") for p in records]` for `retrieve`, or `response.model_dump(mode="json")` for `query_points`. The adapter converts integer IDs to strings and matches compact, hyphenated, braced or URN UUIDs by value. It keeps the target spelling in the output and rejects duplicate aliases in a single target list or reply. Supply the spelling from the write log on every call. The generic audit treats all string identifiers literally. Only the targeted IDs and revisions go into the trace. [The benchmark](benchmark.py) makes actual calls to both methods in local mode.

```sh
python indexfront.py example.json --summary
python indexfront.py example.json --max-age-ms 40 --require-confirmed
```

The second command exits 1. It additionally requests `c` because its last direct confirmation is 45 ms old. Exit 0 means inspection completed, or every current key has a qualifying read when the gate is enabled. Invalid traces exit 2.

## Interpret a revision

| Evidence | Current decision and next check |
| --- | --- |
| A direct read returns the source revision or omits a deleted key | `confirmed`. An optional age limit can turn this into `expired_check`. |
| A direct read omits a live ID, either read returns an older or higher revision, or a deleted key appears | `mismatch`. Check ordering, replay and the source capture before considering repair. |
| Only ranked matches, omissions or missing revision labels are available | `unverified`. Request a direct read with payload. |
| A newer source write for this key exists | `superseded`. Keep the historical probes and evaluate the new revision separately. |

A contradiction persists until a strictly later matching direct read. A later unversioned read of a live ID also requires a new check. A simultaneous contradiction wins. Ranked omissions never clear or invalidate evidence. Checkpoint counters count individual mismatching observations, including repeats. A mismatch before the checkpoint reached the revision may reflect queue lag. A mismatch after it warrants checking delivery order and the read path. Neither identifies the cause.

`fetch` reports time from source commit to the **first observed** matching direct read. It records the last preceding mismatch when available. A revision with only negative direct checks is censored at the last such check. A revision with no conclusive direct probe is unobserved. A transition from matching to mismatching direct reads increments the regression count. These samples cannot reveal what happened between probes. A confirmed absence after a delete can occur even if the initial insert never arrived.

The importer sorts writes per namespace and assigns each observation to the latest applicable change for its ID. Source times must be nondecreasing by unique sequence number. At equal times all writes precede reads. Supply at most one observation of each kind per key and millisecond. IDs without a preceding write are rejected. Keep raw logs private and use `--summary` for aggregate output. Replaying the same trace is deterministic and changes no store. With W writes and P individual probe targets, allow O((W + P) log(W + P + 1)) time and O(W + P) space plus the raw JSON input.

## When to use Indexfront

Use this when operating a memory index fed from another store. A Pinecone user reported that deleted IDs still appeared after a successful request. [Source and motivation](https://community.pinecone.io/t/vectors-arent-immediately-deleted-after-sending-delete-request/5279).

A matching count can hide a lost insertion and a missed delete. A search miss leaves both existence and revision unknown. Indexfront relates each observation to the source revision then in force and the worker checkpoint captured with that observation.

Choose it if you need a list of IDs to probe again or evidence that an older revision returned after a correct point read. Replay the equal-count and delayed-delivery controls before adopting a release check. [Reproduce the comparison](BENCHMARK.md).

Use the service's native consistency controls for request-time guarantees. This offline audit needs a trustworthy source feed, shared clocks and successful typed reads. It cannot certify permanent deletion, index coverage or replica convergence.

## Background and tests

A user asked how to verify a deletion after an index accepted it. The local replay explores that question with explicit source revisions and two read paths. [Read the source context](https://community.pinecone.io/t/vectors-arent-immediately-deleted-after-sending-delete-request/5279).

```sh
python -m unittest -v test_indexfront.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
