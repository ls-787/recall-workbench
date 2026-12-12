# Driftlens

Separate unavoidable top-k changes from cutoff ties and strict order reversals across two retrieval checkpoints.

[中文入口](../README.zh-CN.md) · [Comparison and trade-offs](BENCHMARK.md) · [Compatibility](../CHANGELOG.md)

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python driftlens.py example.json
```

Selected output from the bundled example, using dotted paths and zero-based array indices.

```json
{
  "summary.paired": 4,
  "summary.observed_changes": 3,
  "summary.forced_changes": 1,
  "summary.tie_compatible": 1,
  "summary.open_boundaries": 1,
  "summary.order_reversals": 2
}
```

Install only this tool in a virtual environment. The installed command includes the sample files. [Pinned installation](../INSTALL.md) is available for reproducible runs.

```sh
python -m pip install 'git+https://github.com/ls-787/recall-workbench.git#subdirectory=driftlens'
driftlens --demo
```

## Three changed sets need three different responses

At depth two, **route** loses `n` to `o` even under the most favorable tie order. In **gate**, both `h` and `i` scored 7 and either can fill the second slot. **shift** stops at rank two, so another tied item might exist. Export a deeper run before classifying it. The fourth query, **desk**, keeps both IDs while reversing their order.

```python
import json
from pathlib import Path
from driftlens import compare, read_trec

runs = json.loads(Path("example.json").read_text())
report = compare(**runs)
queries = {q["id"]: q for q in report["queries"]}
assert queries["route"]["bounds"]["always_lost"] == ["n"]
assert queries["route"]["control"]["excess_lower_bound"] == 1
assert queries["gate"]["bounds"]["closest"]["replacements"] == 0
assert queries["shift"]["status"] == "open"
assert queries["desk"]["order"]["example"]["after"] == ["b", "a"]
```

## Test an index rebuild

1. Replay the same questions against both versions. Preserve query IDs, stable document IDs, full score precision and the order actually returned. Record collection snapshots, filters and query preprocessing separately. An optional third run repeats the baseline under the same conditions.
2. Request enough hits to include a score **below** the score at rank k for each query. If the backend returns all eligible candidates, set `exhaustive` to true in JSON. An approximate search may still omit a better candidate. Interpret every bound within the scored rankings you captured.
3. Supply a JSON object with integer `k`, arrays `before` and `after`, and optional `control`. Each query has the form `{"id":"q","hits":[["x",9],["y",8]],"exhaustive":false}`. Scores must be finite and nonincreasing. Negate smaller-is-better distances before export. IDs are nonempty strings, unique per run for queries and per query for documents.
4. Alternatively, read two [six-column TREC files](https://github.com/usnistgov/trec_eval/blob/main/get_trec_results.c) and optionally a third with `--control`. Each file needs a single tag. This reader follows explicit, contiguous one-based ranks so that the observed order of ties survives. Every TREC run is treated as a prefix.

```sh
python driftlens.py example-before.trec --after example-after.trec --k 2
python driftlens.py example.json --summary --require-compatible
```

The second command exits 1. The compatibility check requires every primary query to be paired, sufficiently deep, closed at the cutoff and capable of sharing a top-k set. It permits order changes and evaluates the optional control separately. Ordinary inspection exits 0. Malformed files exit 2. Use `--summary` to withhold IDs from the report.

```python
with open("example-before.trec") as first, open("example-after.trec") as second:
    comparison = compare(read_trec(first), read_trec(second), k=2)
assert comparison["summary"]["observed_changes"] == 2
assert comparison["summary"]["forced_changes"] == 1
```

## Read the differences

| Field or status | What to inspect |
| --- | --- |
| `before_only`, `after_only` | Missing query IDs. These never count as matches. A present query with no hits has an empty array. |
| `short`, `open` | Too few hits for k, or an unfinished cutoff group. Bounds are unavailable. Full-length open pairs still contribute to observed Jaccard similarity. |
| `observed` | IDs lost or gained and the actual number of replacements, equal to k minus the intersection size. |
| `forced`, `tie_compatible`, `unchanged` | Among closed pairs, every tie order changes membership, some tie order can preserve a visibly changed set, or both observed sets agree. |
| `bounds` | Smallest and largest attainable replacement counts with example sets. Arrays here are sorted by ID. A change can be inevitable even if no single ID is always lost. |
| `order` | Kendall’s tau-b and a strict reversal example across **all shared hits**, including lower ranks. A null correlation means one side has no comparable variation. |
| `control` | The positive part of the new minimum minus the repeat’s maximum forms a conservative lower bound on excess replacements. A single rerun cannot establish a noise distribution. |

The summary counts queries for `order_reversals`. The individual report counts reversed **pairs**. A reported difference in export membership can reflect a retrieval cutoff. It cannot establish that a document disappeared from storage. Neither scores nor IDs measure answer quality.

## Why the bounds are attainable

Each side keeps every document scoring above its cutoff and fills the remaining slots from the cutoff group. To maximize overlap, first select tied documents already fixed on the opposite side. Each earns one match for a single slot. Then select shared tied IDs in the same order. To minimize overlap, take IDs absent from the other eligible set first. Draw shared tied IDs from opposite ends of one sorted list. Any remaining slot must match a fixed or already selected item. The two witness sets show the choices explicitly.

Only exact score equality creates a tie. The file readers preserve decimal score precision. The Python API compares floats at their exact binary value, including in mixed integer and float lists. To preserve original decimal strings, use `Decimal` before any float conversion. A common monotone rescaling within a run leaves rankings unchanged if it preserves strict inequalities. The order check processes equal-score groups together and counts strict inversions with a Fenwick tree. For Q queries and N total captured hits, allow O((Q + N) log(Q + N + 1)) time and O(Q + N) memory. Replays are deterministic and write no state.

## When to use Driftlens

Use this when replaying fixed memory queries across two index builds or embedding checkpoints. An OpenSearch user reported different top results across nodes for the same query and model. [Source and motivation](https://github.com/opensearch-project/k-NN/issues/1153).

Set similarity counts a displaced ID even when either side could select it at a tied cutoff. Correlation on common IDs misses replaced candidates. Driftlens computes exact overlap limits under independent tie breaking and separately locates strict order reversals.

Choose it when a deployment review should distinguish forced replacements from a permitted tie order and request deeper exports where the cutoff group may be incomplete. [Reproduce the comparison](BENCHMARK.md).

Use scikit-learn for ordinary set metrics and SciPy for rank statistics and hypothesis tests. This comparison needs paired query IDs, stable document IDs and retained scores. It does not determine relevance, diagnose a root cause or estimate user impact.

## Background and tests

A report from OpenSearch describes top-k differences between nodes despite using the same model and query. Its cause is independent of the synthetic ties demonstrated here. [Read the source context](https://github.com/opensearch-project/k-NN/issues/1153).

```sh
python -m unittest -v test_driftlens.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
