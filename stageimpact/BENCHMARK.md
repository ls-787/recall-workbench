# Which setting can recover the lost documents?

Across **300** queries from [BEIR SciFact](https://huggingface.co/datasets/BeIR/scifact), sending a wider list to the reader without changing its order left Recall@5 unchanged. Reranking five candidates could change their order but never which five would be read. Only the run that widened the handoff **and** reordered the candidates increased Recall@5 in this experiment.

| Observed configuration | Hits at five | Mean Recall@5 | MRR@5 | Handoff ceiling | Rerank slots |
| --- | ---: | ---: | ---: | ---: | ---: |
| Top five titles | 140 | 0.450667 | 0.363944 | 0.450667 | 0 |
| Pass fifty titles | 140 | 0.450667 | 0.363944 | 0.649833 | 0 |
| Reorder five | 140 | 0.450667 | 0.415944 | 0.450667 | 1,500 |
| Reorder fifty | 177 | 0.565778 | 0.497889 | 0.649833 | 15,000 |

The combined intervention improved recall on **49** queries, hurt **11** and tied on **240**. A reader that values first position could still benefit from reordering five. That setting increases mean reciprocal rank by 0.052 at one tenth of the candidate count of the widest rerank. The additional candidates are a cost proxy. They say nothing about wall time or GPU usage.

## Where the ceiling comes from

Use all 5,183 corpus documents, the test split and its 339 [positive judgments](https://huggingface.co/datasets/BeIR/scifact-qrels). Fit a scikit-learn TF-IDF vectorizer on titles, and another on titles joined with body text. Use dot products rounded to ten decimal places. The first pass keeps 50 titles per query in descending order, with corpus order for ties. Pass either 5 or 50 forward. The optional second scorer reorders the handoff by title and body similarity, preserving previous order for ties. Only the top five count. For reproducibility the script precomputes the second score matrix. Slot counts describe the logged handoff to the scorer, not the precomputation.

- 116 relevant IDs never appear in the top fifty. No downstream permutation can recover them.
- Narrowing to five drops another 78. Passing all fifty with no reranking leaves those same 78 below the cutoff. Looking at the final five alone conceals this distinction.
- With both switches on, 36 retrieved positives still fall below the cutoff. The maximum feasible mean recall is 0.649833 given this pool, even with perfect ordering and knowledge of the labels.

Here the 0.115111 recall improvement is entirely an interaction. Both isolated effects are zero. Averaging each setting's marginal changes over the two possible activation orders assigns 0.057556 to each. These numbers describe the four captured configurations. They are not estimates of general causal effects.

## Independent checks and limits

The benchmark captures [LlamaIndex NodeWithScore](https://github.com/run-llama/llama_index/blob/main/llama-index-core/llama_index/core/schema.py) objects and verifies that their ordered IDs survive projection. It checks each query's recall, success and reciprocal rank at five with [ir_measures](https://ir-measur.es/en/latest/measures.html), using scores equal to negative rank so tie handling cannot affect the comparison. All 3,600 scalar values agree within 1e−12. A missing joint run causes attribution to be withheld. Unit tests compare the decomposition with complete order enumeration on 110 random grids and compare attainable ceilings with exhaustive rerankings on 80 more cases.

The data is public and the rankings are offline lexical runs. This is a retrieval experiment, independent of the specific Mem0 installation in the motivation. It measures neither a deployed memory service nor generated answers. Missing relevance annotations can understate the value of an unjudged record. A single deterministic run per setting cannot measure stochastic variation.

## Reproduce

Run in this directory with Python 3.13. The script checks SHA-256 before reading the [BEIR archive](https://github.com/beir-cellar/beir). No source text is published here. The [dataset terms](https://huggingface.co/datasets/BeIR/scifact) are separate from the code license.

```sh
python -m venv .bench
. .bench/bin/activate
python -m pip install -r requirements-bench.txt
python benchmark.py scifact.zip --fetch --verify
python -O benchmark.py scifact.zip --verify
```

Use `--verify` alone with an existing archive. [Full recorded metrics](results.json) · [Trace format](README.md)
