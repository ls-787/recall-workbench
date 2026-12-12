# Does a higher cutoff make the updated session win?

In a replay of 72 knowledge updates, a lexical retriever found the updated session in **825 of 842** top-five lists. In **375** of those hits, the older session ranked ahead. Increasing the cutoff from one to five added 375 current hits and left the number of current leads unchanged in this experiment.

| Depth | Updated session present | Updated session MRR | Updated session leads | Updated session without older session |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 450 | 0.534442 | 450 | 450 |
| 3 | 803 | 0.739311 | 450 | 5 |
| 5 | 825 | 0.745368 | 450 | 5 |

Both sessions can be useful when answering a question about a change. The clean policy deliberately tests a stricter requirement for a consumer that should see only current evidence. These counts measure retrieval behavior under two policies. They do not measure answer quality.

## What the sequence reveals

At depth five, **40 of 72** update episodes had at least one leading result. One first led only after another session arrived. Two episodes contained four transitions from pass to fail in total. The last two probes both passed in 34 episodes. Five ended with an unconfirmed pass, one with a regression, and 32 never passed. Seven histories offered only one probe and could never meet a two-probe confirmation requirement. The clean policy ended confirmed in one episode.

A second, synthetic control holds the rank distribution fixed. A win places the new item first and the old one second. A loss reverses them.

| Sequence | LlamaIndex hit rate | MRR | First pass delay | Relapses | Ending |
| --- | ---: | ---: | ---: | ---: | --- |
| Loss, loss, win, win | 1 | 0.75 | 2 | 0 | Confirmed |
| Win, loss, loss, win | 1 | 0.75 | 0 | 1 | Pending |

The probe schedule here is one tick apart, starting at the change. Aggregate hit rate and MRR cannot distinguish the two sequences. Use standard metrics when the timing of corrections is irrelevant.

## How the data were used

Use the [cleaned LongMemEval-S release](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f). Of 500 records, 78 are knowledge updates. Skip six `_abs` rows. For each remaining question, check that its two labeled sessions occur exactly once in `_1` then `_2` order. Following the [upstream history builder](https://github.com/xiaowu0162/LongMemEval/blob/main/data/custom_history/sample_haystack_and_timestamp.py), treat the first as earlier evidence and the second as the update. This is a session-level proxy. No one adjudicated every sentence as obsolete. The original dataset labels both sessions as evidence.

Starting at the update, repeat the final question once per growing prefix, including the final history. These are **simulated probes**. They were never user queries issued at those times. Prefix length is the clock, so delay counts additional sessions. Each history contributes one episode and can contribute many probes. The probes are dependent observations. Withdrawals and restorations are covered by synthetic tests only.

Concatenate each session's messages, lowercase both the question and the session, then tokenize with `[a-z0-9]+`. Fit [BM25Okapi](https://github.com/dorianbrown/rank_bm25) 0.2.2 with defaults separately on each available prefix. Use original positions to break ties and preserve repeated session IDs as distinct occurrences. One boundary tie at depth five involved distractors. The exported top-five score maps have no internal ties. Replay them through the score importer and require equality with the ordered input at all three cutoffs.

For both the current and old label separately, call [LlamaIndex HitRate and MRR](https://github.com/run-llama/llama_index/blob/abf5e30743f8c2c46fce69c9a935091e10423fb9/llama-index-core/llama_index/core/evaluation/retrieval/metrics.py) 0.14.26 and [pytrec_eval](https://github.com/terrierteam/pytrec_eval) via pytrec-eval-terrier 0.5.11 on the same cropped lists. Recall for one positive equals a binary hit. All **20,208** scalar checks agree within 1e−12. Independently enumerate every consecutive confirmation window and pass-to-fail transition for both policies. [Full counts](results.json).

## Reproduce

Use Python 3.13, curl and storage for a 272 MiB JSON file plus the parsed data. The optional fetch verifies a pinned SHA-256 and leaves existing inputs alone. No conversations or probe IDs are included in the aggregate report.

```sh
python -m venv .bench
. .bench/bin/activate
python -m pip install -r requirements-bench.txt
python benchmark.py /tmp/longmemeval_s_cleaned.json --fetch --verify
```
