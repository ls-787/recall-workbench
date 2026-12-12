# Spanmerge

Pack overlapping retrieval chunks into verifiable source spans and flag similar passages without losing version-specific citations.

[中文入口](../README.zh-CN.md) · [Comparison and trade-offs](BENCHMARK.md) · [Compatibility](../CHANGELOG.md)

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python spanmerge.py example.json
```

Selected output from the bundled example, using dotted paths and zero-based array indices.

```json
{
  "summary.input_chars": 93,
  "summary.packed_chars": 83,
  "summary.repaired_offsets": 1,
  "summary.unresolved": 1,
  "blocks.0.ids": [
    "opening",
    "old"
  ],
  "pairs.0.kind": "similar"
}
```

Install only this tool in a virtual environment. The installed command includes the sample files. [Pinned installation](../INSTALL.md) is available for reproducible runs.

```sh
python -m pip install 'git+https://github.com/ls-787/recall-workbench.git#subdirectory=spanmerge'
spanmerge --demo
```

## Why two nearly identical quotes stay separate

The old desk note says B-17. A later note says B-19. These short passages share 20 of 24 distinct trigrams, yet collapsing them would hide the change. The example packs the two overlapping quotes from the **old** snapshot only. The later revision and the unverified badge record remain separate.

```python
import json
from pathlib import Path
from spanmerge import pack

request = json.loads(Path("example.json").read_text())
report = pack(request, include_text=True)
assert report["summary"]["saved_chars"] == 10
assert report["citations"]["old"]["status"] == "repaired"
assert report["citations"]["pending"]["reason"] == "no_snapshot"
for row in request["chunks"]:
    c = report["citations"][row["id"]]
    text = report["blocks"][c["block"]]["text"]
    assert text[c["left"] : c["right"]] == row["text"]
```

Blocks follow the best input rank of their members. Text inside each block follows source order. Block numbers, `start`, `left` and `right` are zero-based Python character offsets or indices. Ends are exclusive. `rank` starts at one. A citation's `left:right` is relative to its block. An unresolved chunk still round-trips from its own block, with a null source position. No gap is filled with previously unretrieved text.

## Bring a ranked export

Pass `chunks` in retrieval order, each with a unique string `id` and a nonempty `text`. Both chunks and optional `sources` use string `source` and `revision`. Bind each pair to one immutable snapshot with its exact original `text`. Use separate source keys per tenant. The optional `start` is an offset hint. A splitter's −1 is accepted as an unknown position. A unique recovered position becomes `derived` if no hint was supplied, `confirmed` when equal, or `repaired` otherwise.

```python
from spanmerge import from_documents

# Use the same metadata on LangChain Document objects, or pass their JSON exports.
docs = [
    {
        "page_content": "Badge active.",
        "metadata": {
            "source": "badge",
            "revision": "v3",
            "chunk_id": f"badge-{i}",
            "start_index": 0,
            "order": i,
        },
    }
    for i in [1, 0]
]
source = {"source": "badge", "revision": "v3", "text": "Badge active.\n\nBadge active."}
trial = pack({"chunks": from_documents(docs), "sources": [source]})
assert trial["citations"]["badge-1"]["start"] == 15
assert trial["citations"]["badge-0"]["start"] == 0
```

The adapter takes `metadata.chunk_id` or the Document ID. Attach a unique, nonnegative `order` at ingestion only if the splitter produces **strictly increasing starts** within each revision. Ordinals can skip values. Use them for all rows in a revision or none. Retrieval rank is never used to infer placement.

| Condition | Decision |
| --- | --- |
| Exactly one occurrence, or the same position in every valid ordered assignment | Join touching or overlapping verified intervals within the snapshot. |
| Repeated phrase without sufficient ordering evidence | Keep the chunk separate as `ambiguous`, even when the advertised slice matches. |
| Missing snapshot or no literal match | Keep the chunk as `no_snapshot` or `no_match`. Check whitespace, normalization and version. |
| No feasible ordered assignment | Leave the whole ordered group unresolved. Check ordinals and export completeness. |

An earliest forward scan and latest reverse scan bound every valid assignment. Both scans are feasible whenever any placement exists, so an equal lower and upper bound fixes that occurrence. No amount of string matching can recover an incorrectly labeled snapshot.

## Significant differences can be tiny

The review list is independent of compaction. It compares sets of character shingles after NFC normalization, case folding and collapsing whitespace. Short strings use the whole normalized value as a single shingle. `width` defaults to 5 and ranges from 1 to 32. `threshold` defaults to 0.8 and ranges from 1e−30 to 1 inclusive. Only byte-for-byte equal text is labeled `identical`. A pair labeled `similar` might differ in punctuation, a quantity or an important fact. No similarity chains are collapsed.

Each set of size n needs at least ceil(threshold × n) common shingles. After globally ordering by frequency and then text, any qualifying pair shares its first common shingle in both prefixes of length n − ceil(threshold × n) + 1. Surviving pairs get an exact set comparison. Repeated boilerplate can still require quadratic work. Source matching scans for every literal occurrence of each chunk. The tool stops on excess work rather than silently truncating a review. Defaults allow up to 5,000 chunks, two million input chunk characters, 500,000 occurrences and 100,000 candidate comparisons. Split large reviews by query. Cross-batch pairs will be absent.

Use `python spanmerge.py example.json --check` to exit 1 for unresolved anchors. Invalid input or exceeded limits exits 2. Normal inspection exits 0. Use `-` for stdin. Text is omitted unless `--include-text` is supplied. IDs and offsets can themselves be sensitive. Replaying a request does not modify the input, snapshots or index.

## When to use Spanmerge

Use this between retrieval and prompt assembly when overlapping chunks consume context and you need citations back to the original records. A LangChain report shows a repeated line getting the earlier occurrence’s offset. [Source and motivation](https://github.com/langchain-ai/langchain/issues/41190).

Matching a substring at the advertised offset can still select the wrong occurrence. Spanmerge checks every compatible placement against the exact source revision, using ingestion order only when supplied. It preserves a reverse map from packed blocks to each input.

Choose it if you have immutable source snapshots and want to remove repeated coverage without losing a citation. Inspect pairs to decide whether similar passages need human review. Even an exact cross-revision match keeps both records. [Reproduce the comparison](BENCHMARK.md).

Keep the native splitter when you only need chunks. Prefer an embedding search for paraphrases or a scalable similarity index for collection-wide discovery. This local check needs source text for compaction and does extra work to avoid silently changing a quote.

## Background and tests

A LangChain issue describes repeated short chunks being assigned an incorrect occurrence. The separate synthetic control in the comparison checks that behavior. [Read the source context](https://github.com/langchain-ai/langchain/issues/41190).

```sh
python -m unittest -v test_spanmerge.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
