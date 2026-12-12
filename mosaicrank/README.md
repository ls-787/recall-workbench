# Mosaicrank

Keep the first hit and promote overlooked query facets and sources with a hard limit on adjacent rank swaps.

[中文入口](../README.zh-CN.md) · [Comparison and trade-offs](BENCHMARK.md) · [Compatibility](../CHANGELOG.md)

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python mosaicrank.py example.json
```

Selected output from the bundled example, using dotted paths and zero-based array indices.

```json
{
  "original": [
    "memo-a",
    "memo-b",
    "booking"
  ],
  "selected": [
    "memo-a",
    "booking",
    "signoff"
  ],
  "swaps": 2,
  "before.covered": [
    "date",
    "desk"
  ],
  "after.covered": [
    "approval",
    "date",
    "desk"
  ],
  "after.sources": [
    "calendar",
    "facilities",
    "notice"
  ]
}
```

Install only this tool in a virtual environment. The installed command includes the sample files. [Pinned installation](../INSTALL.md) is available for reproducible runs.

```sh
python -m pip install 'git+https://github.com/ls-787/recall-workbench.git#subdirectory=mosaicrank'
mosaicrank --demo
```

## Keep the memo, recover the approval

The first result contains the date and desk. Another chunk from the same notice uses a second slot. The calendar adds a source, while the approval sits at rank four. The example keeps three results.

| Allowed adjacent swaps | Selected IDs | Requested facets | Matching sources |
| ---: | --- | ---: | ---: |
| 0 | memo-a, memo-b, booking | 2 | 2 |
| 1 | memo-a, memo-b, signoff | 3 | 2 |
| 2 | memo-a, booking, signoff | 3 | 3 |

```python
import json
from pathlib import Path
from mosaicrank import rerank

spec = json.loads(Path("example.json").read_text())
result = rerank(spec)
assert result["selected"] == ["memo-a", "booking", "signoff"]
assert result["displaced"] == ["memo-b"]
assert result["frontier"][1]["swaps"] == 1
```

The planner can move rank three into position two and then rank four into position three. Apply `promotions` in the reported order with one-based ranks. The selected passages keep their original relative order. Unselected passages can follow in their original order.

## Connect a retriever

Use an ordered list of LangChain Documents with unique string IDs and a stable parent ID such as a session or paper in metadata. Supply facet names and phrases **from the request**. The [comparison](benchmark.py) runs this adapter with real LangChain objects. The helper below returns the original documents for the next stage.

```python
from mosaicrank import from_documents


def choose_passages(documents):
    docs = list(documents)
    spec = from_documents(
        docs,
        {
            "date": ["move date"],
            "desk": ["desk", "workstation"],
            "approval": ["approved", "signed off"],
        },
        source_key="session_id",
        k=3,
        max_swaps=2,
    )
    lookup = {doc.id: doc for doc in docs}
    return [lookup[key] for key in rerank(spec)["selected"]]
```

The adapter applies NFKC normalization and case folding, then matches contiguous sequences of Python `\w+` tokens. Hyphens separate words. Underscores stay inside identifiers. For example, `move date` matches `move-date`. Add `move_date` as a second alias to match both `move_date` and `move＿date` (full-width underscore). It discards page content and unrelated metadata. A phrase such as “never approved” still matches “approved”. Use verified metadata tags in the JSON format for negation, languages requiring segmentation or domain-specific meanings. Keep identifiers, source names and query facets private when they reveal sensitive information.

## Ranking rule

Pass `k` from 1 to 64, `max_swaps` from 0 to 32, distinct requested `facets`, and an ordered `candidates` array. Each entry has a unique `id`, a parent `source`, and a list of matching facet names drawn from the request. All names are nonblank strings. When facets are requested, only sources with at least one matching passage count toward diversity. Empty request and candidate facet arrays enable source-only selection.

Every feasible prefix keeps rank one, all originally covered facets and at least the original **count** of matching sources. Specific source identities can change. Among feasible prefixes, maximize the number of covered facets, then matching sources. Break ties by fewer adjacent swaps and finally earlier original ranks. The `frontier` lists cheaper solutions when the objective changes. A higher budget can replace a previously promoted item.

If the retained original ranks are r₁ through rₖ in increasing order, moving them to the front costs the sum of rᵢ − i. Each displacement counts the omitted items that passage must cross. Displacements are nondecreasing, so the search can enumerate their positive suffixes under the budget. Nothing below rank k + budget can enter. With S feasible rank tuples before coverage checks and F requested facets, allow O(S k (F + 1)) work after parsing, plus sorting and materializing the reported frontier. The search stores one best tuple per cost. The CLI also holds the loaded candidates and facet sets in memory.

## Check failures before increasing the budget

```sh
python mosaicrank.py example-gap.json --require-coverage
```

The command exits 1. The approval lies inside the window, but admitting it would lose the desk. The policy falls below the window and expiry is absent from the entire pool. The three `missing` lists distinguish these locations. A facet in the window can lose a tie or violate a constraint. Increase retrieval depth only if the needed material could be outside the pool.

Ordinary analysis exits 0. Malformed input exits 2. A short pool returns all available candidates and an `unfilled` count. Strict coverage checks only requested facets. A match is a retrieval signal. Confirm claims against the selected text before using them.

## When to use Mosaicrank

Use this when ranking retrieved passages for a question with several parts. LangChain users describe redundant chunks, query rewriting and narrowing a broad result list as related retrieval problems. [Source and motivation](https://github.com/langchain-ai/docs/issues/4721).

Embedding dissimilarity does not tell you which requested topic a new source covers. Mosaicrank preserves the first hit and spends a limited number of adjacent swaps to surface more requested facets and sources.

Choose it when a trusted first result and existing query matches must survive. Across 470 memory questions the three-swap policy reached 724 labeled sessions versus 713 for our similarly constrained MMR control. The original order kept three more answer-marked turns than Mosaicrank. [Reproduce the comparison](BENCHMARK.md).

Prefer LangChain MMR when you have useful vectors but no reliable facets or parent identifiers. Prefer server-side grouping for a simple per-document limit. Lexical matches can be misleading and one session can contain several useful passages.

## Background and tests

A LangChain documentation request describes redundant chunks, multi-part queries and the need to narrow a broad shortlist. [Read the source context](https://github.com/langchain-ai/docs/issues/4721).

```sh
python -m unittest -v test_mosaicrank.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
