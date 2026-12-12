# Follow a missing record through retrieval

[中文说明](#中文说明) · [English home](README.md) · [Pin a version](INSTALL.md) · [Walkthrough source](walkthrough.py)

Run from the checkout root with Python 3.9 or later. The walkthrough reads small synthetic records and never contacts a service. All ten packages are independent. The two cases below pass results between them so you can see how one decision changes the next.

```sh
python walkthrough.py
python walkthrough.py --case revision
python walkthrough.py --case coverage
python walkthrough.py --case all --json
```

## What the four runs measure

A relocation question requires an announcement and independent confirmation. An agent can read two passages. Its retrievers may supply four eligible positions across notes and tickets. The reader sees two versions of a single memo. Why did the calendar entry disappear?

```text
                    records available at 09:00
                       notes       tickets
                         │           │
            choose limits before issuing the request
                         └─────┬─────┘
                  fuse by document ID
                               │
                optional one-swap promotion
                               │
                  two passages for the reader
                               │
          check distinct origins and the calendar ID
```

1. [AsOfGuard](asofguard/) follows `digest → card → correction`. The last record has a knowledge time of 11:05, so the digest cannot support the 09:00 replay. The eligible notes are `summary, copy`. Tickets contain `summary, copy, calendar`. Filtering these full synthetic logs precedes the budget in this exercise. A live store might need extra reads to filter. An unknown calendar time is a stop condition for using that record.
2. [Depthquota](depthquota/) fits one split on a [separate calibration sample](depthquota/example.json). It proposes one note and three tickets, keeping the four-slot budget. No labels from the walkthrough query are used in fitting. This is a controlled example, far too small for deploying the split.
3. [RRFGuard](rrfguard/) fuses the observed prefixes. IDs are document versions here. A matching ID across branches can receive one vote from each. The summary and copy have different document IDs but one origin for evidence. Inspect `retrieval.policies[3].fusion` in JSON. Its status is `can_change` because only the first note was requested. The analysis uses the observed shortlist. It does not assume the unconstrained top two are fixed.
4. [Mosaicrank](mosaicrank/) keeps the leading result and allows one adjacent move. The supplied annotations are date and booking. They are separate from the judgments used afterward. Without the third ticket it cannot promote the calendar.
5. [Coverrank](coverrank/) tests whether two requirements can be assigned to separate sources. [Stageimpact](stageimpact/) checks the calendar ID specifically, across all four configurations. A calendar hit alone would be insufficient evidence for the entire answer.

| Configuration | Note + ticket limits | Calendar location | Reader | Independent sources |
| --- | --- | --- | --- | ---: |
| Baseline | 2 + 2 | Dropped at handoff | summary, copy | 1 |
| Shift only | 1 + 3 | Rank 3 | summary, copy | 1 |
| Promote only | 2 + 2 | Dropped at handoff | summary, copy | 1 |
| Both | 1 + 3 | Rank 2 | summary, calendar | 2 |

The interaction is 1 − 0 − 0 + 0 for one labeled query. The two individual changes both leave calendar recall at zero. The joint change reaches one. This says nothing about the rate of improvement on new requests. Inspect an [independent 300-query experiment](stageimpact/BENCHMARK.md) before deciding which ablations to collect.

## When the old desk returns

```sh
python walkthrough.py --case revision
```

```console
Old and new desk records
v1  Mira works at desk B-17.
v2  Mira works at desk B-19.
Forced top-one changes 1
Retrieval relapses 1
Next point read old
```

These are synthetic millisecond ticks for a separate trace. The store uses immutable version IDs `old` and `new`.

| Tick | Observation | Action |
| ---: | --- | --- |
| 10 | The correction is written and the new record leads. | Start a [ChangeRecall](changerecall/) episode. |
| 11 | The source requests deletion of the old record. | Keep its tombstone in the source log. |
| 12 | Direct reads return only the corrected record. | [Indexfront](indexfront/) records agreement with both writes. |
| 13 | A ranked search returns the old record first. | Check the old ID again. [Driftlens](driftlens/) sees strict scores at rank one, so ties cannot explain the swap. |

[Spanmerge](spanmerge/) receives the two IDs from the last search. The passages are similar but differ at a desk number. They remain separately citable. In a real incident restrict source access to authorized snapshots. Do not surface deleted content in a live prompt. This synthetic trace only illustrates offline investigation.

A later matching direct read clears the outstanding index check. It cannot erase the recorded ranking regression. The following example calls both paths without writing to an index.

```python
from walkthrough import revision

incident = revision()
checked = revision(later_read=True)
assert incident["index"]["next_fetch"] == [{"namespace": "desks", "ids": ["old"]}]
assert checked["index"]["next_fetch"] == []
assert checked["changes"]["summary"]["relapses"] == 1
```

## Use an existing run

Start with one non-sensitive query and its ranked IDs. Replace one sample at a time. All commands below run from the repository root.

```sh
python coverrank/coverrank.py coverrank/example-lme.json --format longmemeval --run coverrank/example.trec --k 2
python coverrank/coverrank.py coverrank/example-lme.json --format longmemeval --run coverrank/example.trec --k 3 --require-complete
python asofguard/asofguard.py asofguard/example-manifest.json --run asofguard/example.trec --summary
python driftlens/driftlens.py driftlens/example-before.trec --after driftlens/example-after.trec --k 2
python changerecall/changerecall.py changerecall/example-manifest.json --scores changerecall/example-scores.json --summary
python stageimpact/stageimpact.py stageimpact/example.json --query move --check
```

Replace the first JSON with annotated questions and the ranking with your six-column TREC file. A row looks like `move Q0 calendar 3 1.1 demo`. Keep one run tag, explicit ranks starting at one, and document IDs matching the annotation namespace. The first two commands show the same query incomplete at two and complete at three. Missing queries count as misses in Coverrank. Use `--format qrels` for four-column judgments when every positive document is required. For alternatives, use [needs and lineage](coverrank/example.json). Only use `--allow-shared` if a single origin can legitimately support multiple requirements.

| Data you have | Capture before replay | Start here |
| --- | --- | --- |
| One ranking and binary labels | Actual ranks, version IDs, groups of alternative documents and shared origins | [Coverrank](coverrank/) |
| Dated summaries and provenance | Event and knowledge clocks, explicit source version IDs, query cutoff | [AsOfGuard](asofguard/) |
| Several retrieval branches | Deep, stable per-branch prefixes and disjoint calibration groups | [Depthquota](depthquota/) |
| Truncated lists with repeated parent IDs | Ordered hits, canonical parent key and explicit exhaustion status | [RRFGuard](rrfguard/) |
| Overlapping or similar chunks | Exact source revision, original text and ingestion ordinal where valid | [Spanmerge](spanmerge/) |
| Several query facets | Parent keys, requested facets and permitted movement | [Mosaicrank](mosaicrank/) |
| Two scored runs | Same queries, unrounded scores and enough depth to close the cutoff tie | [Driftlens](driftlens/) |
| Repeated probes after a change | Initial and revised evidence sets, version times and captured results | [ChangeRecall](changerecall/) |
| Writes and search responses | Source sequences, tombstones, successful point reads and ranked hits | [Indexfront](indexfront/) |
| A pipeline experiment | Frozen judgments, snapshot ID, candidate IDs before and after each stage | [Stageimpact](stageimpact/) |

Use stable opaque IDs. A document ID, an underlying source and a version can all be different. Avoid dropping a revision suffix when comparing edits. Keep raw logs and snapshot text local. Record an observed empty search explicitly. A failed read supplies no evidence of absence.

## Original coverage example

The three questions in `--case coverage` all have a hit at rank one. Only one is fully covered at two. A third result supplies the missing calendar confirmation, while a return-policy exception never enters the exported list. Inspect `blocker` when all labels have some candidate but origins collide. A null `first_complete` means deeper reading of **this export** cannot solve the problem. It cannot establish what exists in the entire index.

## Reproduce the checks

`python verify.py` runs the offline tests and scenarios. In a disposable virtual environment, `python smoke.py --install` installs each command, checks its packaged example and runs the documented Python snippets. It exercises distinct exit codes for an unmet check (1) and invalid input (2). The heavier [comparisons](README.md#find-the-failure) provide separate scripts, direct dependency pins and saved results. Use a fresh Python 3.13 environment for each one. Keep downloaded data outside the checkout.

## 中文说明

在仓库根目录运行 `python walkthrough.py`。用 `python walkthrough.py --case all --json` 查看中间结果。两个演示使用合成数据，全部在本地运行。

### 四组配对实验

搬迁日期需要公告与独立确认。上午九点的回放排除了一份摘要，因为沿来源追溯到的修订在 11:05 才获知。这里先用完整日志判断哪些记录可用，再按四个名额模拟取数。在线过滤可能有额外读取成本。

- 原配置从笔记和工单各取两条。展示的两条记录来自同一份备忘录。
- 单独调整为一条笔记、三条工单，日历进入第三名，仍在提示词之外。单独重排时，日历根本没有进入候选。
- 两项改动同时启用，日历前移一位，补齐两份独立证据。在 JSON 中查看 `retrieval.policies` 和 `retrieval.impact`。有限前缀下的融合结果仍可能随取数深度改变。

### 工位修订

运行 `python walkthrough.py --case revision`。Mira 的新工位 B-19 先排在首位，旧工位 B-17 被删除，随后按 ID 读取也未见旧记录。但下一次检索又把旧工位排到首位。此时只需再次点查 `old`。即使再次读取确认旧版本已消失，历史检索回退仍要保留。两个相似片段涉及不同版本，不应因相似度高就把差异抹掉。

### 替换成自己的记录

从[排名导入命令](#use-an-existing-run)中选相应格式。只有排名和标注时先用 Coverrank。将 TREC 文件的查询 ID、文档 ID 和从 1 开始的名次与标注对齐。`lineage` 用来指向同一原始来源。`needs` 描述每个要求有哪些替代文档。需要比较历史时点时，再为版本补上事件时间、实际获知时间和来源关系。只有汇总指标时不能还原这些信息。

`--case coverage` 可以运行原有的三个问题。首位命中不保证来源独立。`first_complete` 为空时，增加当前列表的阅读深度也不够。请查看 `absent_from_run` 与 `blocker`，区分缺失证据和来源冲突。对照实验均附样本、复现方式、负例和限制，入口见[按症状查找](README.zh-CN.md#按症状查找)。
