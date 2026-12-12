# Depthquota

Set per-retriever fetch depths from labeled traces. Count overlapping evidence once and check the frozen plan on held-out queries.

[中文入口](../README.zh-CN.md) · [Comparison and trade-offs](BENCHMARK.md) · [Compatibility](../CHANGELOG.md)

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python depthquota.py example.json --holdout example-holdout.json
```

Selected output from the bundled example, using dotted paths and zero-based array indices.

```json
{
  "baseline": {
    "notes": 2,
    "tickets": 2
  },
  "policy": {
    "notes": 1,
    "tickets": 3
  },
  "calibration.baseline.recovered": 3,
  "calibration.policy.recovered": 5,
  "holdout.baseline.recovered": 4,
  "holdout.policy.recovered": 5
}
```

Install only this tool in a virtual environment. The installed command includes the sample files. [Pinned installation](../INSTALL.md) is available for reproducible runs.

```sh
python -m pip install 'git+https://github.com/ls-787/recall-workbench.git#subdirectory=depthquota'
depthquota --demo
```

## One more ticket, one fewer note

The example allows four returned positions per query. Notes and tickets both return the booking and memo. Giving one of those positions to the third ticket brings the override into the pool. The resulting **1 + 3** split recovers five of six labeled items in a separate example, up from four. It also loses the waiver on one request. Inspect `holdout.lost` before changing limits.

```python
import json
from pathlib import Path
from depthquota import plan

spec = json.loads(Path("example.json").read_text())
frozen = plan(spec)
limits = frozen["policy"]
assert limits == {"notes": 1, "tickets": 3}
test = json.loads(Path("example-holdout.json").read_text())
check = plan(spec, test)
assert check["policy"] == limits
assert check["holdout"]["lost"] == 1
```

## Apply the limits before retrieval

1. Log deep, ordered results **per branch** from the same request. Use canonical IDs so copies of an item share an ID across branches. Supply a positive judgment set for each query, including positives no branch returned. Split by user or another independent group before fitting.
2. With LangChain, pass a mapping of branch names to lists of returned `Document` objects to `capture(query_id, group, relevant_ids, results)`. It retains `Document.id` and discards content and metadata. Set stable IDs first. The [benchmark](benchmark.py) runs the adapter and LangChain's merger. The CLI accepts the same records as plain JSON.
3. Fit once. Check the proposed policy on a disjoint set. Use the approved limits on later requests **without** using their answers or running every branch to full depth. If a limit is zero, skip that call. For example, pass each positive limit as the vector store's `k` argument.

```python
def fetch(stores, query, limits):
    return {
        name: stores[name].similarity_search(query, k=depth)
        for name, depth in limits.items()
        if depth
    }
```

This plans the pool available to a subsequent ranker. It assumes smaller limits return exact prefixes. Check this with your backend first, especially for approximate search or score-dependent filtering. Keep authorization filters fixed across traces and live requests.

## Input and decisions

| Field | Contract |
| --- | --- |
| `budget` | Positive integer cost per request. The default unit is a requested slot. |
| `channels` | Map of 2–16 names. Each needs a `max` depth from 1 to 4096. Optional `min` and `start` default to zero. Positive `unit` defaults to one. Use integers. |
| `baseline` | Current feasible depth for every channel. Positive depth d costs `start + unit * d` even if fewer results arrive. A skipped channel costs zero. |
| `calibration` | Nonempty array of records with a unique `id`, a `group`, a nonempty set of `relevant` IDs as an array, and a `runs` map containing an ordered array per channel. Use nonblank string IDs. |
| `exhausted` | Optional array on each record. Name a channel only if its run reached the end of available results. A shallow log alone does not establish exhaustion. |

Calibration requires the deepest feasible prefix of each channel or explicit exhaustion. The separate `--holdout` file needs only the longer of the baseline and fitted prefixes per channel. The tool rejects shared query IDs or groups across splits. Related requests recorded under different IDs can still leak across splits.

For each question, every occurrence consumes a slot. Only the first instance of a relevant ID adds credit. Distinct question–positive pairs have equal weight, so questions with many labels matter more. The exact search maximizes recovered pairs, then minimizes cost, then prefers the baseline, then the lexicographically smallest depth tuple by sorted channel name. The `frontier` lists the cheapest calibration improvements. If no feasible policy recovers a positive, `no_signal` preserves the baseline.

```sh
python depthquota.py example.json --holdout example-holdout.json --require-gain
```

Exit 0 indicates a fitted plan. Exit 1 means no calibration signal or, with `--require-gain`, no strict improvement in held-out pair count. Input errors and searches over 100,000 feasible plans exit 2. This gate makes no statistical claim. Inspect query wins and losses, then verify latency and final ranking separately.

The search stores a bitset over P labeled pairs per prefix and unions them across C channels. For F feasible policies, allow O(F C P) bit operations plus trace preparation. Prefix storage takes O(P times the sum of feasible depths) bits, in addition to the loaded traces, per-cost winners and report. The CLI outputs aggregate counts and channel names. Keep identifiers and raw files local.

## When to use Depthquota

Use this when setting candidate limits for several memory retrievers. An OpenSearch report shows how a useful result can sit just outside every subquery window. [Source and motivation](https://github.com/opensearch-project/neural-search/issues/325).

Changing fusion weights cannot restore an absent candidate. Depthquota uses recorded prefixes and judgments to choose one set of request limits before future queries arrive. It counts each relevant ID once per query across all branches.

Choose it if a frozen plan recovers more judged candidates on separate requests within your budget, or matches candidate coverage with lower cost. [Reproduce the comparison](BENCHMARK.md).

Keep native retriever defaults when you lack deep traces, when changing the limit changes the ranking, or when your bottleneck is final ranking. Calibrating every permitted split requires offline work and can overfit.

## Background and tests

An OpenSearch user shows how changing the size of branch results changes which documents reach a hybrid search stage. [Read the source context](https://github.com/opensearch-project/neural-search/issues/325).

```sh
python -m unittest -v test_depthquota.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
