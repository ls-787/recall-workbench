# A broader shortlist can miss the exact message

On [LongMemEval-S, cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f), keeping five turns with at most three adjacent swaps reached **724 labeled sessions**, up from 712. It surfaced **572 answer-marked turns**, down from 575. If the next step loads a full parent session, reaching that session can help. If only the returned turns reach the reader, the unmodified ranking had the highest marked-turn count here.

We compared [LangChain's maximal marginal relevance implementation](https://github.com/langchain-ai/langchain/blob/4ff349f6f030ec4b6aefb0813f65077980d0b283/libs/core/langchain_core/vectorstores/utils.py#L112) with the same candidate identities and TF-IDF vectors. With λ = 0.9, MMR reached 710 labeled sessions and selected 551 marked turns. Its output needed more than three adjacent swaps on 82 queries. We also gave MMR a separate three-swap constraint to compare shortlists at the same maximum movement.

## What was measured

The [dataset description](https://github.com/xiaowu0162/LongMemEval#-dataset-format) provides separate labels for turns and sessions. Across the 470 questions remaining after excluding 30 abstentions ending in `_abs`, we counted 231,606 turns. There are **886** marked turns and **890** distinct question–session labels. Only 845 question–session pairs contain an explicit turn marker. The two session label sets differ on 32 questions.

- **Sessions** counts distinct selected session IDs in `answer_session_ids` per question, summed across questions. Any selected message from a labeled session counts.
- **Turns** counts selected messages carrying `has_answer: true`. Only 733 marked turns appear in the original pools of 20. No reranker can recover the rest from those pools.
- **Terms** counts distinct matched query facets per question, summed over 1,880 requested terms. A term match can be irrelevant or negated.
- **Dropped** counts queries where at least one originally represented term disappears. **Moves** counts adjacent swaps needed to put each prefix in its exact returned order while leaving the remainder in original order.

| Method | Sessions | Turns | Terms | Dropped | Total moves |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original cosine order | 712 | 575 | 1,393 | 0 | 0 |
| First per source, backfill | 749 | 454 | 1,430 | 62 | 5,315 |
| LangChain MMR 0.50 | 603 | 356 | 1,549 | 63 | 11,096 |
| LangChain MMR 0.75 | 679 | 492 | 1,496 | 24 | 3,593 |
| LangChain MMR 0.90 | 710 | 551 | 1,448 | 6 | 989 |
| LangChain MMR 1.00 | 712 | 575 | 1,393 | 0 | 0 |
| MMR 0.50 projected to three swaps | 705 | 555 | 1,446 | 14 | 597 |
| MMR 0.75 projected to three swaps | 704 | 545 | 1,448 | 13 | 609 |
| MMR 0.90 projected to three swaps | 713 | 557 | 1,433 | 5 | 391 |
| Mosaicrank, three swaps | 724 | 572 | 1,503 | 0 | 434 |

The projected variants are our controls. After running LangChain MMR, enumerate all stable five-item subsets that preserve rank one and cost at most three adjacent swaps. Choose the largest overlap with MMR's selected set. Break ties by retaining earlier MMR choices, then fewer swaps, then original ranks. The grouping baseline chooses each source's earliest result in order and fills any remaining slots from the highest unused ranks. Its selected items return in original rank order.

## Cost and sensitivity

| Variant | Sessions | Turns | Terms | Queries gaining / losing marked turns | Subsets checked |
| --- | ---: | ---: | ---: | ---: | ---: |
| One swap | 715 | 572 | 1,437 | 5 / 8 | 940 |
| Three swaps | 724 | 572 | 1,503 | 11 / 14 | 3,290 |
| Six swaps | 726 | 554 | 1,567 | 11 / 32 | 12,690 |
| Twelve swaps | 727 | 530 | 1,654 | 10 / 53 | 72,850 |
| Three swaps, sources alone | 735 | 563 | 1,433 | 10 / 22 | 3,290 |
| Three swaps, terms alone | 716 | 573 | 1,503 | 7 / 9 | 3,290 |

At three swaps, 217 queries changed. Of all 470 questions, 18 gained and six lost labeled sessions. Eleven gained and 14 lost marked turns. More lexical coverage did not guarantee more evidence. Removing facets made the scorer favor any new source. Collapsing all sources to one neutralized the source preference. Both variants were scored against the original source IDs and terms.

Choose the combined policy when retaining existing query facets and limiting movement matter alongside source variety. If only broad parent discovery matters, the simple grouping baseline reached more labeled sessions. If the first hit is poor, pinning it can be costly. The counts describe this offline lexical run. They do not establish answer correctness, latency or performance with learned embeddings.

## Reproduce

1. For each question, use one LangChain Document per recorded message, with a positional document ID and its session ID as the source. Only text and IDs reach retrieval. Answer markers and session judgments stay in the scorer.
2. Normalize strings with NFKC and case folding. Use scikit-learn's TF-IDF vectorizer fitted on the question's history with `\w+` tokens, sublinear term frequency and no norm. Round weights times 1,000 to integers before cosine similarity. Take the first 20 by descending cosine, breaking ties by recorded position. Drop vector dimensions zero across all 20 candidates and the query before MMR.
3. Use the four highest-IDF distinct question terms in the history vocabulary as query facets, breaking ties by first occurrence. The same terms are used to evaluate every output. Run the adapter, the reranker and each control on every question. These are fixed comparisons on one public benchmark. No model was trained or deployed.

Use Python 3.13, curl and space for a 272 MiB JSON file and parsed contents. The script verifies SHA-256, checks movements and preservation constraints independently, and publishes [aggregate counts](results.json) only. The standard-library tests compare the full budget frontier with exhaustive subsets in 500 additional random cases.

```sh
python -m venv .bench
. .bench/bin/activate
python -m pip install -r requirements-bench.txt
python benchmark.py /tmp/longmemeval_s_cleaned.json --fetch --verify
python -O benchmark.py /tmp/longmemeval_s_cleaned.json --verify
```
