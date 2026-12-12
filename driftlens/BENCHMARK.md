# How much apparent drift can tie order explain?

Reversing only the order of equal scores changed **305 of 487** top-five sets at two-decimal precision. Driftlens found a common attainable set for every query and zero strict score reversals. Switching the lexical representation changed 475 sets at that precision. Of these, **436** necessarily lost at least one ID under every allowed tie resolution. Investigate those first when a change in membership matters.

| Comparison at five | Observed changes | Forced changes | Changed but compatible | Mean observed Jaccard |
| --- | ---: | ---: | ---: | ---: |
| Reverse tie order, six decimals | 0 | 0 | 0 | 1.000000 |
| Reverse tie order, two decimals | 305 | 0 | 305 | 0.739904 |
| Change representation, six decimals | 471 | 471 | 0 | 0.415884 |
| Change representation, two decimals | 475 | 436 | 39 | 0.401340 |
| Swap first and second, six decimals | 0 | 0 | 0 | 1.000000 |

The last row is a synthetic control. All 487 queries had strictly decreasing first, second and third scores. Exchanging the top two IDs while leaving the scores at their original positions triggered strict reversal evidence on all 487. A set-only check sees no difference. If only five TREC rows are retained per query, all 487 boundaries remain open at k = 5. No exact tie bounds are reported in that case.

## Data and procedure

Use all 500 questions in [LongMemEval-S, cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f). Exclude 13 containing duplicate session IDs, which would make alignment ambiguous. We include abstention questions because this comparison needs stable identities and scores only. Each query uses its own candidate sessions. Concatenate a session's message contents in their original order. No answers, labels or private logs are needed.

For each query fit scikit-learn's default [TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html) on the sessions. Compare with [HashingVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.HashingVectorizer.html) using 16,384 columns and `alternate_sign=False`. Score the normalized vectors by dot product. These two representations differ in weighting and feature mapping. The experiment does not isolate a single cause or measure neural embedding quality.

Round the scores to integer units of one millionth or one hundredth before sorting. Use ascending ID to break ties. The controlled repeat reverses that tie order on the baseline. At two decimals, 298 of 487 queries have a minimum change above the repeat’s maximum at five. This is a conservative comparison with one designed control. Rounded logs can conceal actual strict differences, including the 39 visibly changed sets compatible with some common tie resolution. Retain full precision whenever possible.

## Independent checks

- [scikit-learn Jaccard](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.jaccard_score.html) compares binary membership in the top-k union. [SciPy Kendall tau-b](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kendalltau.html) compares aligned score vectors on shared IDs across the full export. There are **8,766** scalar checks and zero disagreements at 1e−12. See [results.json](results.json) for the runs at one, five and ten.
- In a separate synthetic test, seed 792 generates 600 paired queries with variable document pools and three score levels. Enumerating all 4,437 possible top-set pairs yields the same minimum and maximum counts as the direct method. The test suite separately enumerates score-optimal subsets and verifies both witness sets, mandatory losses and gains.
- The experiment reuses public questions but constructs new rankings and controlled tie orders. It does not reproduce an OpenSearch deployment, attribute drift to the index, or assess relevance or downstream answers. For ordinary set overlap or inference on ordinal agreement use the reference libraries directly.

## Reproduce

Use Python 3.13, curl and enough memory for the parsed 272 MiB input. The script checks a pinned SHA-256, skips download when the requested file exists and prints aggregate results. Omit `--fetch` for offline replay with a local copy.

```sh
python -m venv .bench
. .bench/bin/activate
python -m pip install -r requirements-bench.txt
data_dir=$(mktemp -d)
python benchmark.py "$data_dir/longmemeval_s_cleaned.json" --fetch --verify
python -O benchmark.py "$data_dir/longmemeval_s_cleaned.json" --verify
```
