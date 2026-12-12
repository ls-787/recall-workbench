# Recall Workbench

[English](README.md) · [安装固定版本](INSTALL.md) · [兼容范围与版本变化](CHANGELOG.md) · [MIT](LICENSE)

Agent 重复引用同一份备忘录，却漏了日历。检索只能取四条，提示词只能放两条，怎样才能找齐两份独立证据？

用 Python 3.9 或以上版本在本地运行示例。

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

这是单条合成查询。挪一个取数名额，再把不同来源的记录提前一位，才能补齐证据。覆盖完整不代表回答正确。 [演示与接入说明](GUIDE.md)

示例里的 Shift 把一个取数名额从笔记移到工单。Promote 只允许相邻交换一次，把另一来源提前。09:00 回放时，系统还会排除引用了稍后修订的摘要。

```text
2 条笔记 + 2 条工单  →  摘要、副本        →  只有一份备忘录
1 条笔记 + 3 条工单  →  摘要、副本、日历  →  交换一次后得到备忘录和日历
```

## 按症状查找

| 遇到的问题 | 从这里开始 | 实验与局限 |
| --- | --- | --- |
| 命中一段会话，解题证据仍不完整 | [Coverrank](coverrank/) | [对照实验](coverrank/BENCHMARK.md) |
| 历史回放命中了引用后续记录的摘要 | [AsOfGuard](asofguard/) | [对照实验](asofguard/BENCHMARK.md) |
| 重复片段把一条记忆推到首位，混合检索是否该继续取数 | [RRFGuard](rrfguard/) | [对照实验](rrfguard/BENCHMARK.md) |
| 多路检索重复命中，取数配额不够用 | [Depthquota](depthquota/) | [对照实验](depthquota/BENCHMARK.md) |
| 更正后新证据一度领先，随后旧证据又排到前面 | [ChangeRecall](changerecall/) | [对照实验](changerecall/BENCHMARK.md) |
| 首条命中正确，随后多条来自同一来源 | [Mosaicrank](mosaicrank/) | [对照实验](mosaicrank/BENCHMARK.md) |
| 重建索引后，相同查询的前几名发生变化 | [Driftlens](driftlens/) | [对照实验](driftlens/BENCHMARK.md) |
| 片段重叠挤占上下文，相似段落中还夹着不同版本的事实 | [Spanmerge](spanmerge/) | [对照实验](spanmerge/BENCHMARK.md) |
| 同步进度已追平，旧记忆却仍然出现 | [Indexfront](indexfront/) | [对照实验](indexfront/BENCHMARK.md) |
| 打开重排却没有改善，需要区分上游截断与组件组合效应 | [Stageimpact](stageimpact/) | [对照实验](stageimpact/BENCHMARK.md) |

## 从自己的日志开始

- **只有排名和标注**　[读入 TREC 文件](GUIDE.md#中文说明)，检查哪条证据始终缺失。[LongMemEval-S 词法回放](coverrank/BENCHMARK.md) 中，470 道题有 452 道在前五位命中，只有 393 道找齐了所有标注会话。
- **旧事实又排到了前面**　运行 `python walkthrough.py --case revision` [追踪 Mira 的工位修订](GUIDE.md#工位修订)。分别检查按 ID 点查和排序结果。相似内容涉及不同版本时，保留原文以便核对。
- **一次改了多个参数**　[查看四种配置](GUIDE.md#四组配对实验) 在哪一步丢失证据。[BEIR 离线实验](stageimpact/BENCHMARK.md) 中，组合变更让 49 个查询的召回改善、11 个退化。

每个工具都附输入示例、可导入的 Python 接口、命令行和可复跑的对照实验。工具只读日志，不会改写向量库或调用托管模型。

## 单独安装与验证

在虚拟环境中从仓库根目录安装。命令自带合成样例，安装后可从任意目录运行。

```sh
python -m pip install ./coverrank
coverrank --demo
```

每个子项目独立安装，核心运行时只需要 Python 标准库。对照实验依赖另装。用 `python verify.py` 跑离线测试。在临时虚拟环境中运行 `python smoke.py --install`，会安装所有命令并从空目录验证输出与失败路径。

反馈问题时请注明版本、预期结果与最小合成输入，去除密钥和私人记录。提交修复请附回归测试。
