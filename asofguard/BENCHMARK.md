# What changes if displayed times are hard cutoffs?

[LongMemEval](https://github.com/xiaowu0162/LongMemEval) gives an agent the history before asking the question. Its [history builder](https://github.com/xiaowu0162/LongMemEval/blob/main/data/custom_history/sample_haystack_and_timestamp.py) generates timestamps. We tested a different, deliberately literal policy. A session is eligible only if its displayed minute is at or before the question minute. We assume immediate availability because write times are absent.

Across the [pinned cleaned S split](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f), 1,475 of 23,867 session positions are later than their question. This occurs for 76 of 500 histories. **Every such difference is within one day.** A calendar-day cutoff would flag none. There are three exact ties. The literal policy flags 168 of the top-five positions across 57 queries in a new BM25 run. These are clock-policy differences. They do not establish leakage in the original benchmark or an agent deployment.

## Scores on the same 470 judged questions

| Top five | Questions with any labeled hit | Mean reciprocal rank |
| --- | ---: | ---: |
| Original lexical ranking | 452 | 0.906844 |
| Keep eligible positions at their original ranks | 434 | 0.862163 |
| Refill from the original list | 434 | 0.869610 |
| Rebuild BM25 using only eligible sessions | 434 | 0.869610 |

The policy excludes at least one labeled session for 41 judged queries. It excludes every labeled session for 18. The original score loses 18 hits under all three restricted views. The experiment deliberately leaves judgments and denominators fixed to expose that incompatibility. Review the time policy before using this difference to compare systems.

The refill and rebuild have the same rounded scores, yet their ordered top-five lists differ for **33** questions. BM25 statistics can change with corpus membership. Six judged runs have fewer than five eligible positions. Refill only describes a filter downstream of the logged search.

## Reproduce the controls

Use Python 3.13, curl and room for the 272 MiB source file and its parsed contents. The optional download checks SHA-256 and leaves existing files alone. The audit itself makes no requests. Only aggregate results are distributed.

```sh
python -m venv .bench
. .bench/bin/activate
python -m pip install -r requirements-bench.txt
python benchmark.py /tmp/longmemeval_s_cleaned.json --fetch --verify
```

- Use each question's sessions as one candidate pool. Concatenate all message contents per session and lowercase both sides. Extract `[a-z0-9]+` tokens and use [BM25Okapi](https://github.com/dorianbrown/rank_bm25) 0.2.2 defaults. Break ties by original position. Match positive session IDs at any associated position. Omit the 30 `_abs` records from ranking scores.
- Compare the imported clock decisions against comparisons of the original fixed-width date strings. Check first hits independently and call [LlamaIndex HitRate and MRR](https://github.com/run-llama/llama_index/blob/abf5e30743f8c2c46fce69c9a935091e10423fb9/llama-index-core/llama_index/core/evaluation/retrieval/metrics.py), core 0.14.26, on every nonempty list. Replace gaps in the retained view with an irrelevant placeholder. Two empty views score zero locally and are excluded from library calls. All **3,756** scalar checks agree within 1e−12.
- In a **separate synthetic stress test**, generate 200 acyclic version graphs with 24 nodes each, seed 518. Sample event hours 0–12, add 0–5 hours to availability, and attach zero to three earlier numbered sources. Evaluate each node at 07:00, 11:00 and 15:00. The deliberately inconsistent associations model faulty exports. Use [NetworkX descendants](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.dag.descendants.html) 3.7 on edges from a summary to its inputs as an independent full-closure check.

Of 14,400 synthetic positions, 2,219 fail their own event cutoff. Adding the returned item's availability clock catches another 2,065. Checking the entire graph catches **3,327 more** with passing local clocks. NetworkX agrees on all 7,611 exclusions and all passing positions. The script checks 12,293 witness paths against graph edges and source timestamps. These proportions describe the generator only.

[Feast's point-in-time documentation](https://github.com/feast-dev/feast/blob/master/docs/getting-started/concepts/point-in-time-joins.md) explains the importance of backfills. For ordinary historical feature joins, use the store's native controls. For ordinary ranked lists, LlamaIndex has the metrics directly. The extra metadata here earns its cost when you need to explain which source behind a ranked artifact invalidates a historical evaluation. [Machine-readable results](results.json).
