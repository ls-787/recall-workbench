# Recall Workbench · Coverrank

[English](README.md) · [安装固定版本](INSTALL.md) · [兼容范围与版本变化](CHANGELOG.md) · [MIT](LICENSE)

记忆检索每道题都在第一位命中，为什么看到前两位仍有两道题证据不全？

用 Python 3.9 或以上版本在本地运行示例。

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

合成示例要求来源独立。即使找齐全部标注证据，也无法据此确认生成答案正确。 [演示与接入说明](GUIDE.md)

## 一次命中还缺什么

```text
第 1 位　备忘录摘要 ─┐
第 2 位　备忘录副本 ─┴ 同一来源，无法独立支持两项要求
第 3 位　日历记录   ── 补齐第二份独立证据
```

在 [LongMemEval-S 词法检索实验](coverrank/BENCHMARK.md) 中，470 道题里有 452 道在前五位命中，393 道找齐了标注会话。[接入自己的排名文件](GUIDE.md#中文说明)。

## 按症状查找

| 遇到的问题 | 从这里开始 | 实验与局限 |
| --- | --- | --- |
| 命中一段会话，解题证据仍不完整 | [Coverrank](coverrank/) | [对照实验](coverrank/BENCHMARK.md) |

## 单独安装与验证

在虚拟环境中从仓库根目录安装。命令自带合成样例，安装后可从任意目录运行。

```sh
python -m pip install ./coverrank
coverrank --demo
```

每个子项目独立安装，核心运行时只需要 Python 标准库。对照实验依赖另装。用 `python verify.py` 跑离线测试。在临时虚拟环境中运行 `python smoke.py --install`，会安装所有命令并从空目录验证输出与失败路径。

反馈问题时请注明版本、预期结果与最小合成输入，去除密钥和私人记录。提交修复请附回归测试。
