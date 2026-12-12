# An exact count of 120 concealed 48 mismatches

A source update changes 48 vectors, deletes 24 and adds 24. Half of each group arrives in the first delivery. The [Qdrant local client](https://github.com/qdrant/qdrant-client#local-mode) still returns an exact count of 120. Of 144 tracked IDs including tombstones, 24 have older revisions, 12 are missing and 12 deleted keys still appear. Indexfront requests another read for those 48 keys.

| Delivery stage | Worker through | Exact count | Older | Missing | Returned deletes | Next reads by ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial insertion | 120 | 120 | 0 | 0 | 0 | 0 |
| Partial update | 144 | 120 | 24 | 12 | 12 | 48 |
| Caught up | 216 | 120 | 0 | 0 | 0 | 0 |
| Old retry | 216 | 120 | 6 | 3 | 3 | 12 |
| Repaired | 216 | 120 | 0 | 0 | 0 | 0 |

The second fault deliberately writes six older versions, reinserts three deleted IDs and drops three new IDs after the forward worker reached its checkpoint. All twelve had already passed a direct read. A repair clears every pending key while retaining evidence of twelve regressions. The partially updated snapshot also has 48 revisions with no observed matching point read yet. Excluding them from latency reporting would hide the outstanding work.

## Method and controls

- **Real calls, synthetic sequence.** [benchmark.py](benchmark.py) uses `qdrant-client==1.20.1` with an in-memory collection and synchronous writes. The benchmark deliberately delays, replays and drops operations at the application boundary. All times are logical milliseconds. It measures neither a production latency distribution nor a server defect.
- **Independent reconciliation.** Each of five snapshots executes one exact count, one point retrieval and one dot-product search at depth eight. The script checks stored IDs and revisions against the planned delivery, then compares the source map with retrieved payloads independently of Indexfront. All **696** decisions agree. A hand-written full point comparison suffices for a single snapshot.
- **Negative control.** Every present point has vector `[id + 1, 1]`, queried with `[1, 0]`. Each search omits 112 stored IDs, including all 12 and 3 returned deletes in the two fault stages. A replay using only these ranked responses confirms zero targets. The guard costs point reads even for correct search hits.
- **Scope.** The worker checkpoint is simulated application progress. On a service offering [native log sequence checks](https://docs.pinecone.io/guides/data/check-data-freshness), use those within the documented namespace and API. No Pinecone deployment, replicated Qdrant cluster, concurrent race or physical erasure is tested here. Checking source metadata cannot detect a wrong embedding paired with a correct revision.

## Reproduce

Use Python 3.13 in this directory. The benchmark requires no credentials and downloads no data. It prints [the measured counters](results.json). Verification also runs with assertions disabled.

```sh
python -m venv .bench
. .bench/bin/activate
python -m pip install -r requirements-bench.txt
python benchmark.py --verify
python -O benchmark.py --verify
```
