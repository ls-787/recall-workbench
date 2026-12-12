# Reproduce this version · 固定版本安装

Use a fresh Python 3.9+ virtual environment with Git available. Pick one command pair below. Each wheel carries its own synthetic fixtures. The first command installs only the selected tool from [this code commit](https://github.com/ls-787/recall-workbench/tree/7f5fb22b1cb1a3dc7b16b26b8e33e2a083d74870).

使用安装了 Git 的 Python 3.9 以上虚拟环境。从下方选择需要的一项即可。每个安装包都自带示例。复现实验所需的额外依赖见各项目单独的说明。

### [coverrank](coverrank/)

```sh
python -m pip install 'git+https://github.com/ls-787/recall-workbench.git@7f5fb22b1cb1a3dc7b16b26b8e33e2a083d74870#subdirectory=coverrank'
coverrank --demo
```

## Reproduce the complete local walkthrough

```sh
git clone https://github.com/ls-787/recall-workbench.git
cd recall-workbench
git checkout --detach 7f5fb22b1cb1a3dc7b16b26b8e33e2a083d74870
python walkthrough.py
python verify.py
```

Only the last two commands are offline. [Compatibility notes](CHANGELOG.md) · [Home](README.md)
