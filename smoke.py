"""Check installation, first README example, selected output and error handling."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(args, directory, *, expect_error=False):
    p = subprocess.run(
        args,
        cwd=directory,
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "PYTHONPATH": "", "PYTHONDONTWRITEBYTECODE": "1"},
    )
    if (
        p.returncode != 0
    ) != expect_error or "Traceback (most recent call last)" in p.stderr:
        raise RuntimeError(f"{args} returned {p.returncode} {p.stderr[-1200:]}")
    return p.stdout


def check(project, cli):
    name = project.name
    text = (project / "README.md").read_text(encoding="utf-8")
    command = shlex.split(re.findall(r"^```sh\n([^\n]+)", text, re.M)[0])
    if command[:2] != ["python", name + ".py"]:
        raise ValueError(f"{name} unexpected example")
    expected = json.loads(re.findall(r"^```json\n(.*?)^```", text, re.S | re.M)[0])
    reference = json.loads(run([sys.executable, *command[1:]], project))
    with tempfile.TemporaryDirectory() as d:
        wd = Path(d)
        run([cli, "--help"], wd)
        actual = json.loads(run([cli, "--demo"], wd))
        if any(wd.iterdir()):
            raise RuntimeError(f"{name} left files in the working directory")
        if actual != reference:
            raise ValueError(f"{name} wheel and source outputs disagree")
        for key, value in expected.items():
            obj = actual
            for part in key.split("."):
                obj = obj[int(part)] if isinstance(obj, list) else obj[part]
            if json.dumps(obj, sort_keys=True) != json.dumps(value, sort_keys=True):
                raise ValueError(f"{name} changed {key}")
        run([cli, *command[2:]], wd, expect_error=True)
        if any(wd.iterdir()):
            raise RuntimeError(f"{name} failed input left output files")
    print(f"{name} installed example and error path OK", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--install",
        action="store_true",
        help="install each project in the current test environment",
    )
    a = p.parse_args()
    for config in sorted(HERE.glob("*/pyproject.toml")):
        project = config.parent
        if a.install:
            run([sys.executable, "-m", "pip", "install", "--no-deps", str(project)], HERE)
        exe = shutil.which(project.name)
        if exe is None:
            raise SystemExit(
                f"Install {project.name} or use --install in a test environment"
            )
        check(project, exe)
        # Exercise the public Python examples using only wheel imports and sample files.
        snippets = re.findall(
            r"^```python\n(.*?)^```",
            (project / "README.md").read_text(encoding="utf8"),
            re.S | re.M,
        )
        if not snippets:
            raise RuntimeError(f"{project.name} has no Python example")
        with tempfile.TemporaryDirectory() as temp:
            wd = Path(temp)
            for sample in project.glob("example*"):
                shutil.copy2(sample, wd / sample.name)
            run([sys.executable, "-I", "-B", "-c", "\n".join(snippets)], wd)
    from test_integration import check_decisions

    check_decisions(lambda slug: [shutil.which(slug)])
    print("Installed Python examples and decision exit codes passed")
    for f in ("README.md", "README.zh-CN.md"):
        data = (HERE / f).read_text(encoding="utf-8")
        chunks = re.findall(r"^```console\n(.*?)^```", data, re.S | re.M)
        if (HERE / "walkthrough.py").exists():
            if not chunks:
                raise RuntimeError("missing documented walkthrough output")
            if run([sys.executable, "walkthrough.py"], HERE).strip() != chunks[0].strip():
                raise ValueError(f"walkthrough drift in {f}")
    print("README output checks passed")


if __name__ == "__main__":
    main()
