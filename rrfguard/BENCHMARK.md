# Can we stop fetching yet?

At depth 20 per channel, **403 of 470** top-five sets were provably stable under arbitrary prefix-preserving extensions. All 403 matched the full rankings. The other 67 needed more evidence. In 31 of those cases, the complete set actually changed.

| Raw slots per channel | Certified | Certified but wrong | Uncertain and changed | Uncertain but unchanged |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 4 | 0 | 355 | 111 |
| 10 | 102 | 0 | 236 | 132 |
| 20 | 403 | 0 | 31 | 36 |
| 40 | 467 | 0 | 0 | 3 |

The comparison concerns membership only. An uncertain case may already be correct. The inequality is deliberately conservative.

## Scoring repeated parents

Run [LangChain's EnsembleRetriever](https://github.com/langchain-ai/langchain/blob/f2904444fb3cb8fed68116f858ccfff21c9f152f/libs/langchain/langchain_classic/retrievers/ensemble.py) using `langchain-classic==1.1.0` and parent as `id_key`. Its expected input has unique documents per list. A turn retriever can yield multiple turns from the same session. At depth ten, 468 queries have repeated parents. The native output matches the all-occurrence calculation on all 470 top-five lists. With parents deduplicated **before** ranking, both implementations also agree on all 470 prepared lists. The harness passes real Document objects through both methods.

| Method at depth 10 unless noted | Queries with a hit | Queries with all labeled sessions | Labeled sessions retrieved |
| --- | ---: | ---: | ---: |
| Native on repeated IDs | 451 | **386** | 765 |
| Native after compacting the lists | 451 | 385 | 765 |
| One vote at original position | 451 | 385 | 765 |
| One vote, full lists | 451 | 385 | 765 |

Switching from repeated votes to first occurrences changed 155 first-place IDs and 31 top-five sets. **One question lost complete coverage and none gained it.** Repeated turns may signal real relevance. Use explicit one-vote semantics when multiple excerpts should not increase a parent's score. This run offers no accuracy advantage for that choice.

## Cost of stopping

Starting at five slots per list and extending by ten up to 35 certifies 466 queries. Of four still uncertain, one would have the wrong set if accepted anyway. The final observed lists occupy 18,100 slots. Re-fetching complete prefixes actually transfers 29,320 slots in 2,280 requests, compared with 32,888 slots in 940 requests at fixed depth 35. Extra round trips can cost more than the saved records. These are offline counts without server latency or a deployed ANN index.

## Reproduction

The [cleaned LongMemEval-S file](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f) supplies conversation histories and 890 labeled sessions. Exclude all 30 `_abs` queries. For each of the remaining questions, build a fresh BM25Okapi list over nonempty turns, using lowercase ASCII words, and a cosine list over session TF-IDF vectors with sublinear term frequency. Both channels use lexical features. The second channel represents one whole session per vector. These are locally generated rankings. Keep scores above 1e−10 and order by score rounded to ten decimal places with input order as the tiebreaker. The lists use equal weights and a rank constant of 60. No answer labels influence ranking. The judgments and question set overlap the Coverrank study.

Use Python 3.13 and curl. The input is about 272 MiB. The script checks the file digest and reuses it when available.

```sh
python -m venv .bench
. .bench/bin/activate
python -m pip install -r requirements-bench.txt
python benchmark.py /tmp/longmemeval_s_cleaned.json --fetch --verify
```

[Machine-readable results](results.json) · [Prefix assumption and failure behavior](README.md)
