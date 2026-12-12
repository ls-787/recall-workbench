# Recall Workbench

[中文](README.zh-CN.md) · [Install a pinned version](INSTALL.md) · [Compatibility and changes](CHANGELOG.md) · [MIT](LICENSE)

Your agent cites the same memo twice and misses the calendar entry. Can you recover both independent sources with four retrieval slots and two places in the prompt?

Run the local example with Python 3.9 or later.

```sh
git clone https://github.com/ls-787/recall-workbench.git
cd recall-workbench
python walkthrough.py
```

```console
09:00  Excluded digest -> card -> correction
Baseline      summary + copy        1/2 independent sources
Shift only    summary + copy        1/2 independent sources
Promote only  summary + copy        1/2 independent sources
Both          summary + calendar    2/2 independent sources
Calendar Recall@2 interaction +1.0 on one synthetic query
```

One synthetic query. Moving a fetch slot and promoting a different source work together here. Evidence coverage cannot establish answer quality. [Walkthrough and integration](GUIDE.md)

In the example, **Shift** moves one slot from notes to tickets. **Promote** spends one adjacent swap on a different source. The 09:00 replay also excludes a digest derived from a correction that became available later.

```text
2 notes + 2 tickets  →  summary, copy            →  one memo
1 note  + 3 tickets  →  summary, copy, calendar  →  memo + calendar after one swap
```

## Find the failure

| What went wrong? | Start with | Reproduce |
| --- | --- | --- |
| Top-k hits one supporting session but misses the rest | [Coverrank](coverrank/) | [Comparison](coverrank/BENCHMARK.md) |
| A historical hit comes from a summary built with later evidence | [AsOfGuard](asofguard/) | [Comparison](asofguard/BENCHMARK.md) |
| A repeated chunk promotes one memory or a short hybrid list changes the winners | [RRFGuard](rrfguard/) | [Comparison](rrfguard/BENCHMARK.md) |
| Equal fetch depths spend the budget on the same evidence twice | [Depthquota](depthquota/) | [Comparison](depthquota/BENCHMARK.md) |
| A corrected fact wins once and the old one returns | [ChangeRecall](changerecall/) | [Comparison](changerecall/BENCHMARK.md) |
| A strong first hit is followed by more chunks from the same source | [Mosaicrank](mosaicrank/) | [Comparison](mosaicrank/BENCHMARK.md) |
| The same queries return different IDs after a rebuild | [Driftlens](driftlens/) | [Comparison](driftlens/BENCHMARK.md) |
| Repeated passages waste context and a changed sentence looks almost identical | [Spanmerge](spanmerge/) | [Comparison](spanmerge/BENCHMARK.md) |
| A worker caught up but an old memory still appears | [Indexfront](indexfront/) | [Comparison](indexfront/BENCHMARK.md) |
| Reranking seems ineffective, but a narrow handoff may hide its effect | [Stageimpact](stageimpact/) | [Comparison](stageimpact/BENCHMARK.md) |

## Start with your logs

- **One ranking and labels** — [Load a TREC run](GUIDE.md#use-an-existing-run) and check which evidence is missing. A [LongMemEval-S replay](coverrank/BENCHMARK.md) found a hit in the first five results on 452 of 470 questions. Only 393 had every labeled session.
- **An old fact came back** — Run `python walkthrough.py --case revision` to [trace a desk correction](GUIDE.md#when-the-old-desk-returns). Check the point read separately from the search result. Keep both quotes when versions differ.
- **An experiment changed several settings** — [Inspect all four variants](GUIDE.md#what-the-four-runs-measure). On an [offline BEIR experiment](stageimpact/BENCHMARK.md), the joint change improved recall on 49 queries and hurt 11. Logs from the intermediate stages show where to look.

Each tool has an input example, an importable API, a command and a separate comparison with reproducible controls. The tools never update your vector store or call a hosted model.

## Install only the tool you need

From the checkout root, in a virtual environment. The command includes its own synthetic input and runs from any directory.

```sh
python -m pip install ./coverrank
coverrank --demo
```

Every project is independently installable and uses the Python standard library at runtime. Benchmark packages are optional. Run `python verify.py` for the offline suites. In a disposable environment, `python smoke.py --install` installs every command and checks results and failure paths from empty directories.

For a bug report include the version, expected result and a minimal synthetic input. Remove secrets and private transcripts. Add a regression test when contributing a fix.
