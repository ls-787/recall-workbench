# AsOfGuard

Trace future evidence through summaries in historical retrieval runs and measure how much of the recorded hit rate survives.

[中文入口](../README.zh-CN.md) · [Comparison and trade-offs](BENCHMARK.md) · [Compatibility](../CHANGELOG.md)

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python asofguard.py example.json
```

Selected output from the bundled example, using dotted paths and zero-based array indices.

```json
{
  "queries.0.id": "desk-at-nine",
  "queries.0.flags.0.witnesses.0": {
    "path": [
      "digest",
      "card",
      "correction"
    ],
    "field": "event_at",
    "at": "2025-03-05T11:00:00Z"
  },
  "queries.0.first_hit": {
    "observed": 1,
    "retained": null,
    "refilled": 2
  },
  "queries.0.depth_for_k": 4,
  "summary.unknown_at_k": 1
}
```

Install only this tool in a virtual environment. The installed command includes the sample files. [Pinned installation](../INSTALL.md) is available for reproducible runs.

```sh
python -m pip install 'git+https://github.com/ls-787/recall-workbench.git#subdirectory=asofguard'
asofguard --demo
```

## The same digest at 09:00 and noon

A synthetic export dates a digest at 08:00, but the recorded version depends on an 11:00 correction. Its own metadata would pass a 09:00 cutoff. Follow the first witness to inspect the version joins that produced this contradiction.

```text
digest → card → correction (event 11:00, known 11:05)
batch (event 07:00, known 10:15)
```

Both top results fail at 09:00. The roster at rank four can restore a hit only if a downstream filter reads four rows to keep two. By noon the original digest passes. A separate query returns a copy with no availability time. That flag means insufficient evidence.

| 09:00 view | Positions in the logged run | First relevant rank |
| --- | --- | --- |
| Observed | 1 and 2 | 1 |
| Retained in place | Neither survives | None |
| Refilled from the log | 3 and 4 | 2 |

```python
import json
from pathlib import Path
from asofguard import audit, trec

data = json.loads(Path("example.json").read_text())
report = audit(data)
morning = report["queries"][0]
assert morning["first_hit"] == {"observed": 1, "retained": None, "refilled": 2}
assert morning["refilled_from"] == [3, 4]
assert report["queries"][1]["flags"] == []
assert report["summary"]["queries_with_flagged_labels"] == 1
```

Check the original version IDs when a path points into the future. An export can accidentally attach the newest source to an old summary. A late write can also be legitimate historical backfill. Resolve the clock or version mismatch before relying on the score.

## Audit your own run

Use one opaque ID per **immutable version**. Export only clocks and relationships. A single manifest can contain queries at different times over the same version graph.

- `documents` maps IDs to `event_at` (when the underlying observation occurred), `known_at` (when this version was available) and `sources` (immediate source version IDs). Use `[]` for an original. Use the time a plan was stated for its observation time, even if it concerns a future appointment.
- Each entry in `queries` has a unique `id`, a cutoff `as_of` and a list `ranked` in returned order. Set a positive integer `k` at the root or pass `--k`. Repeated positions consume budget. Optionally supply `relevant` as a nonempty array of positive IDs for any-hit scoring. Omit it for an unjudged query.
- Use timestamps such as `2025-03-05T17:00:00+08:00` or `2025-03-05T09:00:00.125Z`. Seconds and a known offset are required, with up to six fractional digits. Equal instants pass by default. Add `--exclusive` to exclude ties. The policy applies to **both** clocks on every dependency.
- For an external six-column TREC file, omit inline rankings. Supply one run tag, finite scores, contiguous one-based ranks and the same query IDs as the manifest. Explicit ranks control order. Use inline `ranked: []` to represent a real empty result.

```sh
python asofguard.py example-manifest.json --run example.trec --summary
python asofguard.py example.json --require-clean
```

The second command prints the report and exits 1. A strict run fails for a blocked or unverified top-k position **or** a flagged positive label, including one absent from the results. A short ranking alone passes. Without the gate a valid audit exits 0. Malformed input, duplicate JSON keys and source cycles exit 2. The tool reads local files without changing them. Use `--summary` to omit individual identifiers from successful output. Keep detailed paths and input errors local.

```python
manifest = json.loads(Path("example-manifest.json").read_text())
run = trec(Path("example.trec").read_text().splitlines())
assert audit(manifest, run=run) == report
```

For [LongMemEval](https://github.com/xiaowu0162/LongMemEval), `longmemeval(row, ranked_indices, k)` converts one record into a manifest. Supply zero-based indices into that row's haystack. Position IDs distinguish repeated session IDs. The converter compares the displayed minutes on a common fixed clock. It has no write times, so passing the event cutoff alone leaves each session unverified. The [experiment](BENCHMARK.md) explicitly sets `assume_immediate=True` for a sensitivity check. It excludes `_abs` rows from scoring while checking their returned evidence.

## Interpret the report

`blocked` means some supplied timestamp fails the cutoff. `unknown` means no clock fails but a document, clock or list of sources is missing or null. A blocked position may also have unknown inputs. For each flag the report shows one path per offending clock to its maximum and one example of incomplete provenance if present. It does not enumerate every offending path. Ties prefer local metadata, then sources in declared order. A missing dependency cannot silently become a safe original.

The three metric views keep every judged query in the denominator, including queries whose labels all fail. Inspect `label_flags` before attributing a loss to the retriever. A hit is any positive result. Reciprocal rank is zero without a hit. Aggregate rates are null without judgments. Only the logged prefix can affect the observed and retained scores. The refill projection skips blocked and unknown candidates, preserving order. `depth_for_k` is null if the log runs out. Recomputing a search with a different corpus can change even the surviving order.

For V records, E edges, R logged positions and labels, and W reported path entries, budget O(V + E + R + W) expected time and space with hash maps. The CLI loads both the input and report in memory. Undeclared dependencies, incorrect clocks and semantic use of evidence inside generated text cannot be detected.

## When to use AsOfGuard

Use this when replaying retrieval at past question times. A LongMemEval contributor asks how to evaluate a retrieval policy relative to each question date. [Source and motivation](https://github.com/xiaowu0162/LongMemEval/issues/42).

A summary stamped with yesterday's date can use tomorrow's correction. Even a check on both timestamps of the returned item misses that dependency. The audit follows source versions and reports a path to a disqualifying clock or missing record.

Choose AsOfGuard when a result has to survive a historical cutoff. Compare the original hit with hits retained at their logged ranks, then check the extra depth needed to refill from the same list. [Reproduce the comparison](BENCHMARK.md).

Use LlamaIndex for ordinary relevance metrics or native time filters to constrain a live search. This offline audit needs version IDs and trustworthy provenance. It cannot determine which words of a summary used an out-of-window source.

## Background and tests

An evaluator asks how to use question time in a memory retrieval benchmark. Choosing a cutoff and tracing every returned version makes the assumption testable. [Read the source context](https://github.com/xiaowu0162/LongMemEval/issues/42).

```sh
python -m unittest -v test_asofguard.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
