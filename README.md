# Recall Workbench · Coverrank

[中文](README.zh-CN.md) · [Install a pinned version](INSTALL.md) · [Compatibility and changes](CHANGELOG.md) · [MIT](LICENSE)

Your memory retriever finds a relevant session at rank one for every question. Why are two answers still missing evidence at rank two?

Run the local example with Python 3.9 or later.

```sh
git clone https://github.com/ls-787/recall-workbench.git
cd recall-workbench
python walkthrough.py
```

```console
Top 2    3 hits, 1 complete
Top 3    3 hits, 2 complete
move-date needs a second source at rank 3
return-policy is missing exception at every depth
```

This synthetic example requires independent sources. A complete evidence set cannot establish that the generated answer is correct. [Walkthrough and integration](GUIDE.md)

## One hit can conceal a missing record

```text
Rank 1    memo summary   ─┐
Rank 2    memo copy      ─┴─ one origin, two requirements
Rank 3    calendar       ─── second origin, both requirements covered
```

On a [LongMemEval-S lexical run](coverrank/BENCHMARK.md), 452 of 470 questions had a hit in the first five results. Only 393 had every labeled session. [Run Coverrank on your own TREC ranking](GUIDE.md#use-an-existing-run).

## Find the failure

| What went wrong? | Start with | Reproduce |
| --- | --- | --- |
| Top-k hits one supporting session but misses the rest | [Coverrank](coverrank/) | [Comparison](coverrank/BENCHMARK.md) |

## Install only the tool you need

From the checkout root, in a virtual environment. The command includes its own synthetic input and runs from any directory.

```sh
python -m pip install ./coverrank
coverrank --demo
```

Every project is independently installable and uses the Python standard library at runtime. Benchmark packages are optional. Run `python verify.py` for the offline suites. In a disposable environment, `python smoke.py --install` installs every command and checks results and failure paths from empty directories.

For a bug report include the version, expected result and a minimal synthetic input. Remove secrets and private transcripts. Add a regression test when contributing a fix.
