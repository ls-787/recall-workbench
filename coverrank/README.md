# Coverrank

Find the first rank that covers every evidence requirement, with independent sources and explicit alternatives.

[中文入口](../README.zh-CN.md) · [Comparison and trade-offs](BENCHMARK.md) · [Compatibility](../CHANGELOG.md)

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python coverrank.py example.json
```

Selected output from the bundled example, using dotted paths and zero-based array indices.

```json
{
  "summary.queries": 3,
  "summary.with_hit": 3,
  "summary.complete": 1,
  "queries.0.first_complete": 3,
  "queries.0.blocker": {
    "needs": [
      "announcement",
      "confirmation"
    ],
    "sources": [
      "memo"
    ],
    "shortfall": 1
  }
}
```

Install only this tool in a virtual environment. The installed command includes the sample files. [Pinned installation](../INSTALL.md) is available for reproducible runs.

```sh
python -m pip install 'git+https://github.com/ls-787/recall-workbench.git#subdirectory=coverrank'
coverrank --demo
```

## Three hits, one complete answer

At depth two every query in the example has a hit. Only **assigned-desk** has every required source. For **move-date**, a summary and a copy both trace back to one memo. A separate calendar event arrives at rank three. For **return-policy**, no exception appears anywhere in the supplied list.

```python
from coverrank import coverage

case = dict(
    id="move",
    needs={"date": ["note", "calendar"], "approval": ["note"]},
    ranked=["note", "calendar"],
)
early = coverage(case, 1)
assert early["blocker"]["shortfall"] == 1
assert early["first_complete"] == 2
late = coverage(case, 2)
assert late["assignment"]["approval"]["document"] == "note"
assert late["assignment"]["date"]["document"] == "calendar"
```

The matcher can revise its first choice to leave the only acceptable approval for the second requirement. A greedy first-hit assignment can incorrectly reject this case.

## Use existing retrieval runs

```sh
python coverrank.py example.qrels --format qrels --run example.trec --k 2
python coverrank.py example-lme.json --format longmemeval --run example.trec --k 3
python coverrank.py example.json --k 3 --require-complete
```

- The TREC reader takes a single six-column run and sorts by **explicit rank**. Require one tag, finite scores and contiguous one-based ranks for each query. It preserves duplicate positions. Queries missing from the run are evaluated with no hits. Unlabeled queries fail validation.
- The qrels reader treats every positive integer label as a separate requirement. Ordinary IR qrels can contain interchangeable answers. Use the JSON format to group them into alternatives instead.
- The LongMemEval reader uses `question_id`, `answer_session_ids` and `haystack_session_ids`. It skips `_abs` questions and reports how many. The file may contain other fields. No text is scored during import. Use [the experiment](BENCHMARK.md) to create a lexical run from the original data.
- The third command exits 1 because the exception was absent. Omit `--require-complete` for inspection. Malformed input exits 2. Add `--summary` to omit identifiers.

## Evidence contract

`queries` is a list of unique `id` strings with a `ranked` array and nonempty `needs` map. Each need accepts one or more document IDs. The optional `lineage` maps document IDs directly to canonical sources. An unmapped document is its own source. Resolve alias chains before import. The default allows one assignment per source. Use `--allow-shared` if a single document can legitimately satisfy several requirements.

| Status | Interpretation |
| --- | --- |
| `complete` | Every need has a distinct witness by the cutoff, unless reuse was enabled. |
| `below_cutoff` | A longer prefix of this run would suffice. |
| `unretrieved` | Some requirement has no hit in the full run. Inspect `absent_from_run`. |
| `shared_origin` | Every requirement has a candidate somewhere, but their origins cannot be assigned independently. |

The assignment describes the cutoff. `first_complete` searches the full run and may be null. The blocking set lists requirements reachable from unmatched needs by alternating paths. They have fewer neighboring origins than requirements. The deficit is a lower bound on the number of new independent matches needed. It does not identify unique missing facts. Independent evidence is only as reliable as the supplied lineage.

Matching uses iterative augmenting paths and a binary search over prefix length. With N needs, E acceptable edges and D returned positions, budget O(D + E log(E + 1) + N E log(D + 2)) time and O(D + E + N) space per query. The CLI loads the file and report in memory. Keep identifiers local when they can reveal user history.

## When to use Coverrank

Use this when evaluating a memory retriever whose answer may need several independent sources. A LlamaIndex discussion asks how hit rate and reciprocal rank behave when more than one ID is relevant [Source and motivation](https://github.com/run-llama/llama_index/issues/9527).

A single hit can hide a missing premise. A single document can also match two lists of alternatives even when the policy requires independent originals. Coverrank solves the assignment and returns a set of requirements that compete for too few sources.

Choose it if you need to distinguish a short cutoff from a missing source or an independence constraint, and to identify the first rank at which the evidence is complete. [Reproduce the comparison](BENCHMARK.md).

Use LlamaIndex for standard retrieval metrics and integration with its nodes. This check requires explicit judgments. It cannot decide whether a sentence entails a claim.

## Background and tests

LlamaIndex users discuss what hit rate and reciprocal rank mean when several IDs are relevant. The example here asks a stronger question about complete support. [Read the source context](https://github.com/run-llama/llama_index/issues/9527).

```sh
python -m unittest -v test_coverrank.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
