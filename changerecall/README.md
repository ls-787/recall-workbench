# ChangeRecall

Replay retrieval probes after memory updates to measure when new evidence wins, when old evidence returns and when abstention holds.

[中文入口](../README.zh-CN.md) · [Comparison and trade-offs](BENCHMARK.md) · [Compatibility](../CHANGELOG.md)

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python changerecall.py example.json
```

Selected output from the bundled example, using dotted paths and zero-based array indices.

```json
{
  "episodes.0.change": "move",
  "episodes.0.first_pass": {
    "probe": "p2",
    "delay": 4
  },
  "episodes.0.relapse_probes": [
    "p4"
  ],
  "episodes.0.status": "regressed",
  "summary.confirmed_at_end": 1,
  "summary.unobserved": 1
}
```

Install only this tool in a virtual environment. The installed command includes the sample files. [Pinned installation](../INSTALL.md) is available for reproducible runs.

```sh
python -m pip install 'git+https://github.com/ls-787/recall-workbench.git#subdirectory=changerecall'
changerecall --demo
```

## Find the old result that came back

In this synthetic desk assignment, a move occurs at tick 10. A and B refer to two versions of the assignment. An evaluator checking only whether B appeared in the top two gives every move probe credit.

| Probe | Tick | Two results | Interpretation |
| --- | ---: | --- | --- |
| p1 | 11 | A, B | Old evidence leads |
| p2 | 14 | B, A | First pass four ticks after the move |
| p3 | 16 | B, map | Two consecutive passes |
| p4 | 24 | A, B | Old evidence leads again |

Open the record for p4 to see which version outranked the update. At tick 30 the assignment is withdrawn. A search at that exact tick still returns B. Two later searches return empty lists, so the withdrawal finishes with two passes. At tick 40 A is restored. There are no probes for that change.

```python
import json
from pathlib import Path
from changerecall import replay

data = json.loads(Path("example.json").read_text())
report = replay(data)
move, withdrawal, restored = report["episodes"]
assert move["first_pass"] == {"probe": "p2", "delay": 4}
assert move["first_confirmation"]["probe"] == "p3"
assert move["relapse_probes"] == ["p4"]
assert move["probes"][-1]["witnesses"]["old"]["document"] == "seat-a"
assert withdrawal["status"] == "confirmed"
assert restored["status"] == "unobserved"
```

## Bring your own searches

Choose one fact and one repeatable search intent per stream. Use a common nonnegative integer tick scale such as elapsed seconds or session count. Supply the **intended** revision order separately from the retriever's observed results.

- `streams` contains unique `id` strings. Each stream lists `initial` evidence IDs, nonempty `changes` and a `probes` array. An empty initial set means a first write.
- A change has a stream-local `id`, an `at` tick and a `current` array of acceptable alternatives. An empty array withdraws the fact. Consecutive sets must differ and share no IDs. Use version-specific IDs for in-place edits. An earlier set may later be restored.
- A probe has a globally unique `id`, an `at` tick and a `ranked` list of returned document IDs in order. Repeat positions consume budget. Supply an empty list only for an observed empty search. Exclude failed requests and report them separately. A missing observation cannot confirm a change.
- Changes and probes must each be in strictly increasing tick order within a stream. Begin probing at or after the first change. A change applies at its tick, up to the next change. Confirmation and relapse tracking reset on every change.

If your evaluator already writes [BEIR-style scores](https://github.com/beir-cellar/beir/blob/main/beir/retrieval/evaluation.py), export the nested mapping from probe ID to document ID to numeric score as JSON. Omit inline rankings. Keep an explicit empty object for an observed empty result. Every probe must have a matching row. Larger scores rank first. The CLI preserves JSON score decimals. Python accepts finite Decimal, integer and float values. Floats are compared at their actual binary value, so pass Decimal for an exact decimal threshold or tie. Any tie that touches the requested prefix requires the original ordered lists instead.

```sh
python changerecall.py example-manifest.json --scores example-scores.json --summary
python changerecall.py example.json --policy clean --confirm 2 --require-stable
```

```python
manifest = json.loads(Path("example-manifest.json").read_text())
scores = json.loads(Path("example-scores.json").read_text())
assert replay(manifest, scores=scores) == report
assert replay(data, policy="clean")["episodes"][0]["first_pass"]["probe"] == "p3"
```

For one answerable LongMemEval knowledge update, `longmemeval_update(row, rankings)` creates a stream. Pass a mapping from observed prefix length to zero-based session indices in retrieval order. The adapter checks the two labeled sessions and rejects positions outside each prefix. The [experiment](BENCHMARK.md) explains the old/new assumption.

## Decide what counts as a switch

The default `leading` policy passes when the first current item ranks ahead of every superseded item in the first `k` positions. The `clean` policy requires a current item and excludes any old item in that prefix. Evidence declared only in a later change is `premature` and fails either policy. The report records the first witness for each class. An old witness with a null `last_change` comes from the initial state.

Unlabeled items consume positions. A prefix containing only unlabeled items is `unjudged` and fails. For withdrawals, only a recorded empty result passes. This is retrieval abstention. A generator might still answer from another source. Use a narrowly targeted retrieval endpoint if empty results are meaningful for your task.

A relapse is a passing probe followed by a failing one **within the same episode**. Repeated failures count once. Inspect the named probe to distinguish stale evidence from an empty or unrelated result. The reported delay measures the interval to an observed pass. Sparse probes cannot establish the exact time behavior changed.

| Final status | Evidence in the episode |
| --- | --- |
| `unobserved` | No probes |
| `no_pass` | At least one probe and no pass |
| `regressed` | A pass followed by a failing ending |
| `pending` | Ending streak shorter than the confirmation requirement |
| `confirmed` | At least `confirm` consecutive passes at the end |

Use a positive `k` and optional positive `confirm` (default two). Command-line values override the manifest. `--require-stable` exits 1 unless every episode ends confirmed, including the unobserved restoration in the example. Earlier relapses remain visible after recovery. A valid inspection exits 0. Malformed input, duplicate JSON keys and ambiguous score runs exit 2.

The program reads local files without modifying them. Export opaque identifiers and use `--summary` to omit per-probe details. With inline rankings, expected time and memory are linear in event, evidence and result counts. External scores add a sort per probe. The report describes observed rankings. It cannot infer why a search failed or prove a record was removed from storage.

## When to use ChangeRecall

Use this to evaluate memory search after edits, corrections or withdrawals. An experiment on obsolete facts found that a retrieved update can compete with a superseded statement. [Source and motivation](https://arxiv.org/abs/2610.36308).

Averaging rank metrics hides the order of successes and failures. ChangeRecall segments a probe stream at declared revisions, traces competing versions and measures regressions after the first successful switch.

Choose it to distinguish delayed adoption from recovery followed by relapse and to retain unobserved episodes in the report. [Reproduce the comparison](BENCHMARK.md).

Use standard retrieval metrics for static judgments. This analysis requires labeled revisions and repeated probes. It cannot infer what a generator actually answered.

## Background and tests

Research on obsolete statements in agent memory separates retrieval of an update from competition with a previous version. This tool examines that competition across probes. [Read the source context](https://arxiv.org/abs/2610.36308).

```sh
python -m unittest -v test_changerecall.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
