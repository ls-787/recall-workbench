# Removing overlap while keeping every citation

[Two releases of the Python documentation](https://github.com/python/cpython/tree/v3.14.0/Doc/library) contain many identical chunks. A reader comparing releases may need the source version of each one. We checked whether each passage can be reconstructed byte for byte after overlapping intervals are combined.

| Input | Ranked characters | Packed characters | Quotes restored |
| --- | ---: | ---: | ---: |
| All four snapshots | 177,529 | 151,209 | 543 / 543 |
| Twelve keyword queries, twelve results each | 46,525 | 44,208 | 144 / 144 |

The full inventory measures a high-overlap case. Each of the four originals is fully covered. A set of covered (source, revision, character position) tuples independently verifies the union. The smaller workload uses twelve fixed **synthetic** keyword queries, default scikit-learn TF-IDF and dot products rounded to twelve places. Ties follow input order. Nine queries saved space. Discarding exact repeated text across releases would use only **29,408** characters in that workload. If cross-version provenance is irrelevant, exact deduplication is much cheaper and can save more space. Packed lengths count Python characters before formatting, separators and citation markup. They cannot predict token usage or answer quality.

## Native splitter and control

[LangChain's recursive character splitter](https://docs.langchain.com/oss/python/integrations/splitters/recursive_text_splitter) produced 543 chunks with a target size of 420, overlap 140, original whitespace and `add_start_index=True`. The benchmark attaches the source, immutable release and splitter ordinal before ranking. Every public chunk's native offset matched. No repairs were needed on these documents.

A separate short **synthetic** control uses two identical badge lines and a different final line. With size 21, overlap 14 and default stripping in langchain-text-splitters 1.2.0, the offsets were `[0, 0, 30]`. Both slices at offset zero match the requested words. Ordered placement recovers `[0, 15, 30]`. With the ordinal removed, two positions remain unresolved. Keep those passages separate or request more metadata.

## Similarity check

At character width 5 and Jaccard threshold 0.75, an exhaustive [scikit-learn multi-label matrix](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MultiLabelBinarizer.html) checks all 147,153 pairs. The prefix index required 3,056 exact set comparisons and returned the same 262 pairs. Of those pairs, 252 cross a snapshot boundary and 28 of the cross-snapshot pairs have different raw text. Across the entire review, 38 pairs have different text. A high similarity value cannot tell which changes matter. Candidate counts exclude index construction, sorting, occurrence searches and the independent oracle. They are not speed measurements.

## Reproduce

Use Python 3.13 in this directory. The script fetches `asyncio-task.rst` and `concurrent.futures.rst` from the [3.13.0](https://github.com/python/cpython/tree/v3.13.0/Doc/library) and [3.14.0](https://github.com/python/cpython/tree/v3.14.0/Doc/library) tags and checks four SHA-256 values. The [Python license](https://docs.python.org/3/license.html) applies to those external texts. Data stays in your chosen folder. For offline runs, leave off `--fetch` after downloading once.

```sh
python -m venv .bench
. .bench/bin/activate
python -m pip install -r requirements-bench.txt
python benchmark.py ./snapshots --fetch --verify
python -O benchmark.py ./snapshots --verify
```

[Recorded output](results.json) · [Run the tests](README.md#background-and-tests)
