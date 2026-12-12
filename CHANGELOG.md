# Compatibility and changes

[English home](README.md) · [中文首页](README.zh-CN.md) · [Pin a commit](INSTALL.md)

## Ten independently installable packages

The nine new distributions start at 0.2.0 alongside the existing Coverrank 0.2.0. The code commit in [INSTALL.md](INSTALL.md) identifies the complete collection. Version numbers refer to individual distributions.

- **Eligibility and ranking** — AsOfGuard traces source clocks. RRFGuard checks duplicate votes and finite-depth stability. Depthquota evaluates frozen retrieval limits. Mosaicrank selects a shortlist under a swap budget.
- **Updates and evidence** — ChangeRecall measures switching and relapse. Driftlens separates tied cutoffs from forced changes. Spanmerge checks overlapping passages. Indexfront compares writes with point and ranked reads.
- **Experiments** — Stageimpact traces the first loss of each labeled document and decomposes measured combinations of switches.
- **Examples** — The new default walkthrough replays a missing calendar entry. Use `python walkthrough.py --case coverage` to run the original three-question scenario or `--case revision` to trace the desk correction. Existing Coverrank code and data are unchanged.

### Boundaries checked in this edition

The Qdrant adapter matches UUID aliases by value while the general trace preserves literal IDs. Decimal weight and score files preserve their supplied precision. The Driftlens Python API compares floats at their actual binary values. Mosaicrank preserves underscores in identifier tokens. Tests cover these decisions, incomplete experiment grids and the difference between an unsuccessful check and a malformed request.

## Runtime

Python 3.9+ with only the standard library for each core module, its command and the walkthrough. CI runs on Linux with Python 3.9, 3.11 and 3.14. It verifies the examples, importable interfaces, README output and separate failure paths. Native adapters accept the documented fields from supported exports. Client versions exercised are pinned in each directory's `requirements-bench.txt`. The benchmarks use dedicated Python 3.13 environments and optional external datasets. Compatibility with other client versions, hosted stores, distributed snapshots and Windows has not been established.

## Initial release

[Coverrank 0.2.0](https://github.com/ls-787/recall-workbench/tree/7f5fb22b1cb1a3dc7b16b26b8e33e2a083d74870/coverrank) introduced independent-source matching, TREC runs and LongMemEval input.

## 中文摘要

新增九个独立安装包，版本均为 0.2.0。原 Coverrank 保持不变。默认演示改为检索额度与重排的配对实验，`--case coverage` 仍可运行原示例。运行只需 Python 3.9 或更高版本。重型基准依赖另装，具体对照版本和限制见各项目报告。
