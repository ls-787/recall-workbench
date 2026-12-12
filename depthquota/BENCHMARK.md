# When equal branch limits spend the budget twice

At six requested slots per question, the three role-based searches recover **260 of 326** labeled pairs with equal limits. Calibration selects six slots on the complete conversation and skips both role-specific searches. That recovers **291**. The same result is available from the strongest single branch. In this case a simpler service can keep one index.

These are held-out candidate counts on [LongMemEval-S, cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f). We ran the actual [LangChain MergerRetriever](https://github.com/langchain-ai/langchain/blob/46707462845632924d7f262f80ca8eac9cd3a557/libs/langchain/langchain_classic/retrievers/merger_retriever.py) with replay retrievers that return the requested prefixes. Equal limits are our baseline configuration. The merger interleaves documents. It does not select the limits. Every policy below uses the same merger and judgments.

## Measured role-based retrieval

Each branch runs [BM25Okapi](https://github.com/dorianbrown/rank_bm25) 0.2.2 with defaults. Index each question's sessions using all messages, assistant messages alone or user messages alone. Lowercase and tokenize with `[a-z0-9]+`. Resolve score ties by original session order. Duplicate session IDs consume positions. The denominator is the sum of distinct answer session IDs per held-out question.

| Requested slots | Equal | Additive | Best single | Depthquota | Queries won / lost vs equal |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 194 | 194 | 259 | 259 | 65 / 4 |
| 6 | 260 | 260 | 291 | 291 | 28 / 3 |
| 9 | 282 | 282 | 298 | 298 | 15 / 2 |
| 12 | 293 | 295 | 308 | 308 | 17 / 3 |

At six slots both policies return 1,074 positions. Equal limits spend 544 of these on repeated IDs within a question. The selected single branch has zero repeats at this depth. **Three queries lose labeled evidence** even though total recovered pairs increase. These are offline rankings. No production latency or answer accuracy was measured.

## A simulated deployment with partial overlap

We also filter each complete-conversation ranking into three simulated replicas by the big-endian SHA-256 integer of the session ID modulo five. A receives buckets 0–2, B receives 2–3 and C receives 4. The replicas share global BM25 statistics. This is a controlled topology, introduced to test the case where no one branch can reach every record. It uses the same labels and question split.

| Slots | Equal | Additive | Best single | Depthquota | A / B / C | Queries won / lost |
| ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 3 | 223 | 223 | 179 | 223 | 1 / 1 / 1 | 0 / 0 |
| 6 | 275 | 274 | 193 | 275 | 2 / 2 / 2 | 0 / 0 |
| 9 | 292 | 294 | 200 | 294 | 4 / 3 / 2 | 4 / 2 |
| 12 | 298 | 301 | 205 | 301 | 6 / 3 / 3 | 5 / 2 |

At 12 slots the selected policy and additive policy coincide. They fetch 2,147 positions versus 2,145 for the equal policy because some replicas run out. They also spend **more** slots on repeated IDs, 263 versus 228. Optimizing useful coverage can leave duplicate traffic. The three-pair gain is small. A fixed equal split may be sufficient.

## Controls and leakage precautions

- Exclude all 30 abstention questions ending in `_abs`. Connect questions sharing a positive session ID or identical positive dialogue, comparing the ordered role and content pairs. Use the smallest question ID in each connected component as the group. A big-endian SHA-256 integer of this group modulo three equal to zero assigns the component to evaluation.
- Calibration contains 291 questions in 281 groups with 564 positive pairs. Evaluation contains 179 questions in 171 groups with 326 positive pairs. Grouping uses labels only to separate related records. No question type, answer annotation or query-specific routing enters retrieval. Distractors and semantically similar questions can still recur.
- Every requested slot costs one, with zero startup cost. Equal divides the budget evenly. Best single selects the highest-coverage one-branch policy on calibration. Additive optimizes the sum of branch hit counts on calibration, ignoring cross-branch overlap. Depthquota optimizes their union. Each chooses **one static allocation** per budget. The same held-out questions are used for all budgets, so do not treat these comparisons as independent trials.
- The script independently enumerates 20, 84, 220 and 455 feasible allocations for each topology using Python sets. It checks the fitted policy, confirms that holdout scoring leaves it unchanged and compares counts against merger output. [Exact counts and depths](results.json) include ties, returned positions and calibration results.
- The budget is a request model. These traces do not establish that fewer requested slots reduce service cost. If the best single branch performs equally well, or changing a search limit changes the returned prefix, favor a direct backend experiment.

## Reproduce

Use Python 3.13, curl and space for a 272 MiB input file and its in-memory representation. The script verifies SHA-256 for both downloaded and existing inputs. It emits aggregate results only.

```sh
python -m venv .bench
. .bench/bin/activate
python -m pip install -r requirements-bench.txt
python benchmark.py /tmp/longmemeval_s_cleaned.json --fetch --verify
python -O benchmark.py /tmp/longmemeval_s_cleaned.json --verify
```
