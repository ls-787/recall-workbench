# Locate a missing premise

[中文](README.zh-CN.md) · [Full input contract](coverrank/) · [Experiment](coverrank/BENCHMARK.md)

Run `python walkthrough.py` from this checkout. All three questions have a hit at rank one. Only one is complete at depth two. This controlled example distinguishes cases where deeper retrieval can help from ones where the evidence never entered the list.

| Question | Top two | Third result | Decision |
| --- | --- | --- | --- |
| move-date | A memo summary and a copy of that memo | A calendar entry | Increase depth if this extra source fits the budget. |
| assigned-desk | A correction and a booking | None needed | Inspect the answer if it is still wrong. |
| return-policy | The same return record twice | An unrelated record | Search the index for the missing exception. |

## Use an existing run

```sh
cd coverrank
python coverrank.py example-lme.json --format longmemeval --run example.trec --k 2
python coverrank.py example-lme.json --format longmemeval --run example.trec --k 3 --require-complete
```

Replace the JSON file with your annotated questions and the run with your six-column TREC file. Each row looks like `move Q0 calendar 3 1.1 demo`. The query ID comes first, the document ID third and the explicit rank fourth. Use session IDs from your annotations. Keep one run tag, starting at rank one for each query. Missing queries count as misses. Use `--summary` to omit individual names.

Use `--format qrels` for four-column judgments if every positive document is required. For multiple alternative records per need, author a JSON request like [example.json](coverrank/example.json). Map documents from the same source to one canonical ID. Only enable `--allow-shared` when one source legitimately covers multiple needs. A judgment about provenance should be made before viewing the ranking.

## Interpret a failure

`blocker` identifies requirements with fewer available sources than necessary. If `first_complete` is finite, inspect the documents through that rank. When it is null, inspect `absent_from_run`. A missing label may mean the recorded list was truncated before the experiment. If all labels have candidate documents, check shared origins and the requirements themselves. Exhaustive coverage is only as meaningful as the labels.

## 中文说明

在仓库根目录运行 `python walkthrough.py`。前两位中，搬迁日期的摘要与副本都来自同一份备忘录，需要第三位日历才能补齐。工位问题已有两份独立记录。退货规则的例外从未出现，继续放宽现有列表的截断位置没有帮助。

使用自己的数据时，把查询和会话 ID 与 TREC 排名文件对齐。独立性取决于 `lineage` 中的原始来源。标注有多个可替代文档时，使用 JSON 的 `needs`，避免把所有正相关项错误地当成必需证据。
