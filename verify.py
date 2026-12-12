"""Run local test suites in separate processes without installing the tools."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
projects = sorted(path.parent for path in ROOT.glob("*/pyproject.toml"))
failed = []
for project in projects:
    print(f"== {project.name} ==", flush=True)
    suite = f"test_{project.name}.py"
    run = subprocess.run([sys.executable, "-B", "-m", "unittest", suite], cwd=project)
    if run.returncode:
        failed.append(project.name)
if (ROOT / "test_integration.py").is_file() and not failed:
    checks = subprocess.run([sys.executable, "-B", "-m", "unittest", "test_integration.py"],cwd=ROOT)
    if checks.returncode:
        failed.append("integration")
if (ROOT / "walkthrough.py").is_file() and not failed:
    demo = subprocess.run([sys.executable, "-B", "walkthrough.py"], cwd=ROOT)
    if demo.returncode:
        failed.append("walkthrough")
print(f"{len(projects) - len(failed)}/{len(projects)} projects passed")
if failed:
    print("Failed:", ", ".join(failed), file=sys.stderr)
sys.exit(int(bool(failed) or not projects))
