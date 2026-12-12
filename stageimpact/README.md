# Stageimpact

Identify where retrieval loses evidence and explain combined changes across a complete set of logged pipeline ablations.

[中文入口](../README.zh-CN.md) · [Comparison and trade-offs](BENCHMARK.md) · [Compatibility](../CHANGELOG.md)

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python stageimpact.py example.json --brief
```

Selected output from the bundled example, using dotted paths and zero-based array indices.

```json
{
  "status": "complete",
  "runs.0.stages.1.locked": 2,
  "runs.0.stages.1.recall_ceiling": 0.5,
  "runs.3.recall": 1.0,
  "attribution.recall.effects": {
    "wide": 0.25,
    "rerank": 0.25
  },
  "attribution.recall.interactions": [
    {
      "enabled": [
        "wide",
        "rerank"
      ],
      "delta": 0.5
    }
  ]
}
```

Install only this tool in a virtual environment. The installed command includes the sample files. [Pinned installation](../INSTALL.md) is available for reproducible runs.

```sh
python -m pip install 'git+https://github.com/ls-787/recall-workbench.git#subdirectory=stageimpact'
stageimpact --demo
```

## The booking disappears before the reranker

In the supplied trace, the booking is third. The handoff passes just the first two items. There is no possible permutation of those two that can recover the booking. Widening the handoff alone still leaves it third. The wider pool plus reranking puts it first. In the other query a card moves down one place and the reciprocal rank gets worse.

```text
search             narrow handoff       reader at k = 2
memo               memo                 memo
copy       →       copy         →       copy
booking            removed here
```

```python
import json
from pathlib import Path
from stageimpact import analyze

experiment = json.loads(Path("example.json").read_text())
r = analyze(experiment, query="move")
loss = r["runs"][0]["traces"][0]["losses"][0]
assert loss == {
    "id": "booking",
    "reason": "removed",
    "stage": "handoff",
    "previous_rank": 3,
}
assert r["runs"][0]["stages"][1]["recall_ceiling"] == 0
assert r["runs"][1]["stages"][1]["recall_ceiling"] == 1
assert r["attribution"]["recall"]["standalone"] == {"wide": 0, "rerank": 0}
assert r["attribution"]["recall"]["delta"] == 1
partial = analyze({**experiment, "runs": experiment["runs"][:-1]})
assert partial["missing"] == [["wide", "rerank"]]
assert partial["attribution"] is None
```

## Capture your own pipeline

1. Freeze a corpus, ID namespace and binary judgments. Supply a string `snapshot` shared by every run, positive integer `k`, at least two unique stage names in processing order, and one to eight distinct binary `factors`. Keep thresholds, query text and all other settings fixed. Each entry in `queries` has a unique `id` and a nonempty list of unique `relevant` document IDs.
2. For each combination, record a run with its `snapshot`, list of `enabled` switches and one trace for each query, including empty results. Log actual outputs at each stage, especially the **input** to a reranker. Each trace has query `id` and a `stages` mapping from stage name to an ordered array of unique document IDs. Include an optional nonnegative integer `cost` for every trace or none. Use one consistent unit.
3. Run `python stageimpact.py example.json --check`. Replace the file with your trace. Use `--query move` to inspect a single query, `--brief` for aggregate output or `-` for stdin. The tool checks the entire input before selecting a query. An incomplete grid still gives stage diagnostics and lists missing configurations. With `--check` it exits 1. Invalid data exits 2. Other reports exit 0.

```python
from stageimpact import from_nodes

# A live list of LlamaIndex NodeWithScore objects also works.
dump = [{"node": {"id_": "memo", "text": "private"}, "score": 0.2}]
ids = from_nodes(dump)
assert ids == ["memo"] and "private" not in str(ids)
```

Each stage must be a subset or permutation of its predecessor. Put independent candidate generation before the first logged stage. A second retrieval or replacing child IDs with parent IDs needs a separate trace or a consistent identity projection across the whole experiment. A failed request is missing data. Do not encode it as an observed empty list. The snapshot is checked for consistency across records. The caller must ensure it represents the same real corpus.

## What can still change?

The first missing location for each labeled ID is `absent` in the initial pool, `removed` between stages, or `below_cutoff` at the end. `first_missing` counts the first two kinds by stage. `locked` counts queries whose stage has at most k candidates. Changing only their order cannot improve membership at k, although first rank may change. For each query the best possible recall from any later permutation is min(k, available positives) / total positives. The ceiling is the average of these fractions. Unjudged IDs receive no credit.

The full grid reports mean per-query recall, success (any hit), reciprocal rank at k and optional cost. `standalone` compares each single switch with the all-off baseline. Each larger subset's interaction is its change minus all contributions from its proper nonempty subsets. Splitting each interaction equally among its participants yields the Shapley `effects`, also available per query for recall. Their sum equals the all-on minus all-off change. These are two views of the same change. Do not add the interactions again. Exact fractions are used internally before float display. No unmeasured configuration receives a value.

Results use the declared factor order, from the empty subset upwards by bit mask. Query order follows the manifest. The report contains identifiers. Use opaque values and remove private text at capture. Work grows with total logged slots plus the number of judgments checked at each stage. For q queries and f switches, attribution costs O(q × f × 2^f) arithmetic operations. The trace and resulting per-query reports are held in memory. Runs are read-only.

## When to use Stageimpact

Use this when evaluating retrieval pipeline changes on one pinned collection. A Mem0 report describes a reranker receiving only the final number of results after an earlier truncation. [Source and motivation](https://github.com/mem0ai/mem0/issues/6448).

Final recall alone hides where a positive disappeared. Stageimpact finds that boundary, computes the best recall still attainable from the remaining IDs and compares logged combinations of switches on exactly the same queries.

Choose it when a pipeline change only helps in combination with another setting. A complete grid separates an isolated gain from an interaction, shows per-query regressions and allocates measured changes without imputing missing runs. [Reproduce the comparison](BENCHMARK.md).

Use BEIR or ir_measures for a broad set of metrics on one run. This analysis needs ordered intermediate IDs, binary judgments and a shared snapshot. A full experiment requires exponentially many runs. It cannot infer the effect of an unobserved configuration.

## Background and tests

A report about the number of candidates passed to a reranker motivates this check. Actual behavior depends on the pipeline version and configuration. [Read the source context](https://github.com/mem0ai/mem0/issues/6448).

```sh
python -m unittest -v test_stageimpact.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
