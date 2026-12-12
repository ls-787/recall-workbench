# Reproduce this version · 固定版本安装

Use a fresh Python 3.9+ virtual environment with Git available. Pick one command pair below. Each wheel carries its own synthetic fixtures. The first command installs only the selected tool from [this code commit](https://github.com/ls-787/recall-workbench/tree/727fa7753bae401847fd7bb4ecad36081453ea9b).

使用安装了 Git 的 Python 3.9 以上虚拟环境。从下方选择需要的一项即可。每个安装包都自带示例。复现实验所需的额外依赖见各项目单独的说明。

### [coverrank](coverrank/)

```sh
python -m pip install 'git+https://github.com/ls-787/recall-workbench.git@727fa7753bae401847fd7bb4ecad36081453ea9b#subdirectory=coverrank'
coverrank --demo
```

### [asofguard](asofguard/)

```sh
python -m pip install 'git+https://github.com/ls-787/recall-workbench.git@727fa7753bae401847fd7bb4ecad36081453ea9b#subdirectory=asofguard'
asofguard --demo
```

### [rrfguard](rrfguard/)

```sh
python -m pip install 'git+https://github.com/ls-787/recall-workbench.git@727fa7753bae401847fd7bb4ecad36081453ea9b#subdirectory=rrfguard'
rrfguard --demo
```

### [depthquota](depthquota/)

```sh
python -m pip install 'git+https://github.com/ls-787/recall-workbench.git@727fa7753bae401847fd7bb4ecad36081453ea9b#subdirectory=depthquota'
depthquota --demo
```

### [changerecall](changerecall/)

```sh
python -m pip install 'git+https://github.com/ls-787/recall-workbench.git@727fa7753bae401847fd7bb4ecad36081453ea9b#subdirectory=changerecall'
changerecall --demo
```

### [mosaicrank](mosaicrank/)

```sh
python -m pip install 'git+https://github.com/ls-787/recall-workbench.git@727fa7753bae401847fd7bb4ecad36081453ea9b#subdirectory=mosaicrank'
mosaicrank --demo
```

### [driftlens](driftlens/)

```sh
python -m pip install 'git+https://github.com/ls-787/recall-workbench.git@727fa7753bae401847fd7bb4ecad36081453ea9b#subdirectory=driftlens'
driftlens --demo
```

### [spanmerge](spanmerge/)

```sh
python -m pip install 'git+https://github.com/ls-787/recall-workbench.git@727fa7753bae401847fd7bb4ecad36081453ea9b#subdirectory=spanmerge'
spanmerge --demo
```

### [indexfront](indexfront/)

```sh
python -m pip install 'git+https://github.com/ls-787/recall-workbench.git@727fa7753bae401847fd7bb4ecad36081453ea9b#subdirectory=indexfront'
indexfront --demo
```

### [stageimpact](stageimpact/)

```sh
python -m pip install 'git+https://github.com/ls-787/recall-workbench.git@727fa7753bae401847fd7bb4ecad36081453ea9b#subdirectory=stageimpact'
stageimpact --demo
```

## Reproduce the complete local walkthrough

```sh
git clone https://github.com/ls-787/recall-workbench.git
cd recall-workbench
git checkout --detach 727fa7753bae401847fd7bb4ecad36081453ea9b
python walkthrough.py
python verify.py
```

Only the last two commands are offline. [Compatibility notes](CHANGELOG.md) · [Home](README.md)
