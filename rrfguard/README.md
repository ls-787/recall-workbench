# RRFGuard

Fuse hybrid results with one vote per parent per channel and check if deeper retrieval could change the top k.

[中文入口](../README.zh-CN.md) · [Comparison and trade-offs](BENCHMARK.md) · [Compatibility](../CHANGELOG.md)

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python rrfguard.py example.json --brief
```

Selected output from the bundled example, using dotted paths and zero-based array indices.

```json
{
  "top": [
    "ticket"
  ],
  "naive_top": [
    "memo"
  ],
  "summary.repeated_slots": 2,
  "certificate.status": "can_change",
  "certificate.challenger": "memo"
}
```

Install only this tool in a virtual environment. The installed command includes the sample files. [Pinned installation](../INSTALL.md) is available for reproducible runs.

```sh
python -m pip install 'git+https://github.com/ls-787/recall-workbench.git#subdirectory=rrfguard'
rrfguard --demo
```

## The same parent turns up three times

`memo` occupies the first three keyword positions. Counting each occurrence puts it first. One vote per channel puts `ticket` first. But the keyword list stops at rank five and the vector list at rank two. If `memo` appears next in the vector list, its score rises to 0.167832 and overtakes `ticket` at 0.157576.

```python
import json
from rrfguard import fuse, resolve

with open("example.json", encoding="utf-8") as f:
    request = json.load(f)
first = fuse(request)
assert first["naive_top"] == ["memo"]
assert first["top"] == ["ticket"]
assert first["certificate"]["status"] == "can_change"
assert first["certificate"]["next_occurrences"] == [{"channel": "vector", "rank": 3}]

# Replace this frozen snapshot with an adapter to your retrievers.
snapshot = {
    "keyword": request["channels"][0]["ids"],
    "vector": ["ticket", "calendar", "memo", "notes"],
}


def fetch(name, limit):
    ranked = snapshot[name]
    return ranked[:limit], len(ranked) <= limit


resolved = resolve(request, fetch, page=2, max_rounds=2)
assert resolved["result"]["top"] == ["memo"]
assert resolved["result"]["certificate"]["stable"]
```

The extension is a possible ranking, not a prediction of what a particular search engine will return. Check the actual source before keeping or discarding a result.

## Connect ranked lists

Pass a JSON object with `k`, an optional nonnegative integer `constant` (default 60) and a nonempty array of channels. Supply a unique `name`, ranked `ids` of canonical parent records, an explicit boolean `complete` and optional positive `weight` in [1e−12, 1e12]. Weights default to one. Keep all raw positions. A page of five results from a much longer list is incomplete. Use `complete=true` only when the eligible list is exhausted.

```python
from rrfguard import from_documents

docs = [{"page_content": "private", "metadata": {"session": "s42"}}]
channel = from_documents("semantic", docs, key="session", complete=False)
assert channel["ids"] == ["s42"] and "private" not in str(channel)
```

The adapter also accepts LangChain Document objects. Set the same canonical key in every retriever and scope it to the correct account, revision and collection. Missing keys fail. This API consumes ranked records without computing embeddings. `resolve` asks for a **full prefix** with a larger limit on each unfinished branch, stops on a sufficient bound and returns the depth history. It rejects changes to an earlier prefix. Use snapshot reads or a local prefix cache around paginated APIs. A backend that changes its earlier results with search depth violates the assumption even if a particular replay looks stable.

## Interpret the stopping test

For rank *r*, a channel adds weight / (constant + r) once at the first occurrence of a parent. Other occurrences still occupy positions. The observed sum is a lower bound. For an unfinished list of depth *d* where that parent is missing, its extra contribution is at most weight / (constant + d + 1). Sum those terms over missing lists. For a completely new parent all unfinished lists count. Compare the strongest outside upper bound with the observed kth score.

| Status | What follows |
| --- | --- |
| `separated` | The same IDs must remain in the top k. Their internal order can change. |
| `exhausted` | All rankings are final, even if there are fewer than k parents. |
| `can_change` | The named challenger can enter by occupying its next listed positions. Null means one hypothetical new parent. |
| `tie_possible` | The strict inequality failed. Collect more or review the tie. |
| `too_few` | At least one channel is open and the result set is short. |

The CLI reads decimal weights directly into `Decimal` and compares exact fractions, including when display scores round to a tie. For example, with constant 1 a new parent at ranks 2 and 1 can beat 1/2 when weights are 1 and 0.33333333333333334. A binary float conversion can reverse that decision. For Python use `json.loads(raw, parse_float=Decimal)` from the standard `decimal` module to keep all supplied digits. Python floats use their displayed decimal representation. Both `fuse` and `resolve` keep the same precision. If you supply Decimal weights, the returned channel snapshot keeps Decimal objects. Scores and margins in the report are display floats. Equal scores preserve first appearance in channel order. Run `python rrfguard.py example.json --brief --check` for a compact report and exit 1 when uncertified. Invalid data exits 2. A complete result exits 0. Use `-` for stdin.

Processing S raw slots and U unique parents takes O(S + U log U) arithmetic operations and O(S + U) storage. Exact fractions can grow with the number of channels. The callback budget limits extensions, not network traffic. [See measured full-prefix costs](BENCHMARK.md).

## When to use RRFGuard

Use this when a lexical search and a vector search return several chunks with the same parent ID. LangChain users have reported inflated votes for within-list duplicates. [Source and motivation](https://github.com/langchain-ai/langchain/issues/37046).

Weighted reciprocal rank fusion normally expects distinct results in each list. Deduplicating only after addition lets repeated chunks vote more than once. Even after correcting that, stopping every list early may still change which parents enter the context.

Choose RRFGuard when you can provide stable ranked prefixes and need per-channel evidence for a stop decision. A strict separation certifies set membership. A feasible extension that changes the set identifies a risk worth investigating. [Reproduce the comparison](BENCHMARK.md).

Keep the framework's native fusion for distinct, complete rankings or when repeated occurrences are intended votes. Exact bounds use rational arithmetic and require stable prefixes. They cannot certify approximate searches that reorder previous hits.

## Background and tests

The working example reproduces a reported within-list duplicate under a shared metadata key. [Read the source context](https://github.com/langchain-ai/langchain/issues/37046).

```sh
python -m unittest -v test_rrfguard.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
