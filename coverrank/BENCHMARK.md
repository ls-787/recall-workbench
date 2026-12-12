# How often does a hit hide missing evidence?

On [LongMemEval-S, cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f), our fixed lexical run returned a supporting session for **452** of 470 answerable questions at rank five. Just **393** had every annotated session by that depth. The remaining 59 are candidates for investigation before increasing the generator's context limit.

| Depth | Any hit | All labeled sessions | Partial hits | Mean session recall | MRR |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 409 | 141 | 268 | 0.557624 | 0.870213 |
| 3 | 443 | 362 | 81 | 0.862837 | 0.902482 |
| 5 | 452 | 393 | 59 | 0.911915 | 0.906844 |
| 10 | 460 | 423 | 37 | 0.946667 | 0.909311 |
| 20 | 468 | 447 | 21 | 0.977376 | 0.910510 |

Moving from five to ten adds 30 complete cases. At depth five the named multi-session category accounts for 36 partial hits, temporal reasoning for 21 and updates for two. The broader subset with multiple labeled IDs has 300 questions. It includes other categories. [Counts by question type](results.json).

## Recorded judgments, new rankings

Use every remaining question after excluding the 30 abstention examples marked `_abs` from the 500-question file. Each question has its own candidate sessions. Concatenate the messages in their recorded order, lowercase and tokenize both question and session with `[a-z0-9]+`. Use [BM25Okapi](https://github.com/dorianbrown/rank_bm25) defaults from 0.2.2 and break equal scores by the original session position. Twelve included queries have repeated session IDs. A repeated hit consumes a position and provides no additional independent source.

For this experiment treat **each** answer session as required. This may be stricter than the minimum sufficient evidence in a particular conversation. No human reannotation, LLM call or generation score is involved. An unannotated session may contain an equivalent answer. This is a diagnostic on one retrieval strategy.

## Independent controls

We call [LlamaIndex's retrieval metrics](https://github.com/run-llama/llama_index/blob/abf5e30743f8c2c46fce69c9a935091e10423fb9/llama-index-core/llama_index/core/evaluation/retrieval/metrics.py) through `llama-index-core==0.14.26`. HitRate, Recall and MRR give zero disagreements in **7,050** scalar checks at 1e−12. The script independently finds when the final required ID first appears in each list. Standard recall equal to one already detects completeness for this single-ID-per-requirement case. The advantage here is the first sufficient rank, explicit missing requirements and extension to alternative sources.

A separate synthetic study generates 700 graphs with overlapping acceptable documents and shared origins, seed 407. A [SciPy maximum assignment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html) with binary edge weights agrees on all 700 cardinalities. The script verifies each returned neighborhood and deficit. Reusing a source would mark 369 complete. Requiring distinct sources blocks 236 of those. This is deliberate stress, with no estimate of real-world duplicate prevalence. The unit suite also enumerates all assignments on small random cases.

## Reproduce

Use Python 3.13, curl and space for a 272 MiB JSON file plus its parsed contents. The compressed transfer size may differ. The script checks SHA-256, never replaces an existing input, and prints aggregate results. No conversation data ships in the package.

```sh
python -m venv .bench
. .bench/bin/activate
python -m pip install -r requirements-bench.txt
python benchmark.py /tmp/longmemeval_s_cleaned.json --fetch --verify
```

For native LlamaIndex retrieval evaluation keep its built-in metrics. Use Coverrank where completeness depends on alternatives, a provenance constraint or the rank at which a partial result becomes usable.
