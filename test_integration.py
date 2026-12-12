import json
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from walkthrough import fixture, retrieval, revision, scenario

ROOT = Path(__file__).resolve().parent / "coverrank"


class RetrievalExample(unittest.TestCase):
    def test_deeper_cutoff_repairs_only_one_partial_answer(self):
        first, second = scenario()
        self.assertEqual(first["summary"]["mrr"], 1)
        self.assertEqual(first["summary"]["complete"], 1)
        self.assertEqual(second["summary"]["complete"], 2)
        self.assertEqual(first["queries"][0]["blocker"]["sources"], ["memo"])
        self.assertEqual(second["queries"][2]["absent_from_run"], ["exception"])

    def test_external_run_from_an_empty_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            for k, code in [(2, 1), (3, 0)]:
                command = [
                    sys.executable,
                    "-B",
                    str(ROOT / "coverrank.py"),
                    str(ROOT / "example-lme.json"),
                    "--format",
                    "longmemeval",
                    "--run",
                    str(ROOT / "example.trec"),
                    "--k",
                    str(k),
                    "--require-complete",
                    "--summary",
                ]
                run = subprocess.run(command, cwd=tmp, capture_output=True, text=True)
                self.assertEqual(run.returncode, code, run.stderr)
                self.assertEqual(json.loads(run.stdout)["complete"], int(k == 3))
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_four_observed_variants_use_the_same_budget(self):
        r = retrieval()
        self.assertEqual(
            r["clock"]["queries"][0]["flags"][0]["witnesses"][0]["path"],
            ["digest", "card", "correction"],
        )
        self.assertEqual([p["slots"] for p in r["policies"]], [4] * 4)
        self.assertEqual([p["coverage"]["matched"] for p in r["policies"]], [1, 1, 1, 2])
        self.assertEqual(r["policies"][1]["coverage"]["first_complete"], 3)
        self.assertEqual(r["policies"][-1]["reader"], ["summary", "calendar"])
        self.assertEqual(r["policies"][-1]["fusion"]["status"], "can_change")
        self.assertEqual(
            r["impact"]["attribution"]["recall"]["effects"], {"shift": 0.5, "promote": 0.5}
        )
        self.assertEqual(
            r["impact"]["runs"][0]["traces"][0]["losses"][0]["stage"], "handoff"
        )
        self.assertEqual(
            r["impact"]["runs"][1]["traces"][0]["losses"][0]["reason"], "below_cutoff"
        )

    def test_missing_or_future_clock_does_not_supply_a_booking(self):
        for when in (None, "2025-03-05T09:00:00.000001Z"):
            r = retrieval(calendar_known=when)
            self.assertTrue(all("calendar" not in ids for ids in r["eligible"].values()))
            self.assertEqual(r["policies"][-1]["coverage"]["status"], "shared_origin")
            self.assertEqual(r["impact"]["attribution"]["recall"]["delta"], 0)
        self.assertEqual(
            retrieval(calendar_known="2025-03-05T09:00:00Z")["policies"][-1]["coverage"][
                "matched"
            ],
            2,
        )

    def test_index_contradiction_and_rank_relapse_have_separate_evidence(self):
        a, b = revision(), revision(later_read=True)
        self.assertEqual(a["index"]["next_fetch"], [dict(namespace="desks", ids=["old"])])
        self.assertEqual(b["index"]["next_fetch"], [])
        self.assertEqual(a["drift"]["summary"]["forced_changes"], 1)
        self.assertEqual(a["changes"]["summary"]["relapses"], 1)
        self.assertEqual(a["changes"], b["changes"])
        self.assertEqual(a["quotes"]["summary"]["blocks"], 2)
        self.assertIn("B-17", a["quotes"]["blocks"][0]["text"])
        self.assertIn("B-19", a["quotes"]["blocks"][1]["text"])
        self.assertFalse(a["quotes"]["pairs"][0]["same_snapshot"])

    def test_all_cases_from_outside_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            cli = [sys.executable, "-B", str(ROOT.parent / "walkthrough.py")]
            run = subprocess.run(
                [*cli, "--case", "all", "--json"],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            reports = json.loads(run.stdout)
            self.assertEqual(reports["retrieval"], retrieval())
            self.assertEqual(reports["revision"], revision())
            self.assertEqual(reports["coverage"], list(scenario()))
            invalid = subprocess.run(
                [*cli, "--case", "unknown"], cwd=tmp, capture_output=True, text=True
            )
            self.assertEqual(invalid.returncode, 2)
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_guide_commands_cover_real_formats_and_match_revision_output(self):
        root = ROOT.parent
        guide = (root / "GUIDE.md").read_text(encoding="utf8")
        commands = re.findall(r"^```sh\n(.*?)^```", guide, re.S | re.M)
        expected = re.findall(r"^```console\n(.*?)^```", guide, re.S | re.M)
        self.assertEqual(len(expected), 1)
        self.assertEqual(len(commands), 3)
        outputs = []
        for block in commands:
            for line in block.strip().splitlines():
                cmd = shlex.split(line)
                self.assertEqual(cmd[0], "python")
                self.assertIn(
                    cmd[1],
                    {
                        "walkthrough.py",
                        "coverrank/coverrank.py",
                        "asofguard/asofguard.py",
                        "driftlens/driftlens.py",
                        "changerecall/changerecall.py",
                        "stageimpact/stageimpact.py",
                    },
                )
                result = subprocess.run(
                    [sys.executable, "-B", *cmd[1:]],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                if line == "python walkthrough.py --case revision":
                    self.assertEqual(result.stdout.strip(), expected[0].strip())
                if cmd[1] != "walkthrough.py":
                    outputs.append(json.loads(result.stdout))
        self.assertEqual(len(outputs), 6)
        self.assertEqual([r["summary"]["complete"] for r in outputs[:2]], [0, 1])
        self.assertEqual(outputs[-1]["attribution"]["recall"]["delta"], 1)

    def test_distinguish_a_failed_check_from_an_invalid_export(self):
        check_decisions(
            lambda name: [sys.executable, "-B", str(ROOT.parent / name / (name + ".py"))]
        )


def check_decisions(command):
    """Exercise the documented stop conditions using real fixtures and fresh working directories."""
    flags = {
        "coverrank": "--require-complete",
        "asofguard": "--require-clean",
        "rrfguard": "--check",
        "depthquota": "--require-gain",
        "mosaicrank": "--require-coverage",
        "stageimpact": "--check",
        "changerecall": "--require-stable",
        "indexfront": "--require-confirmed",
        "spanmerge": "--check",
        "driftlens": "--require-compatible",
    }
    for slug, flag in flags.items():
        sample = fixture(slug)
        with tempfile.TemporaryDirectory() as files, tempfile.TemporaryDirectory() as wd:
            path = Path(files) / "request.json"
            args = [*command(slug), str(path), flag]
            if slug == "stageimpact":
                sample["runs"].pop()
            if slug == "mosaicrank":
                sample["max_swaps"] = 0
            if slug == "depthquota":
                holdout = json.loads(
                    (ROOT.parent / slug / "example-holdout.json").read_text()
                )
                hold = Path(files) / "holdout.json"
                hold.write_text(json.dumps(holdout[-1:]))
                args.extend(["--holdout", str(hold)])
            for data, expected in [(sample, 1), ({}, 2)]:
                path.write_text(json.dumps(data), encoding="utf8")
                p = subprocess.run(args, cwd=wd, capture_output=True, text=True, timeout=40)
                if (
                    p.returncode != expected
                    or "Traceback" in p.stderr
                    or list(Path(wd).iterdir())
                ):
                    raise RuntimeError(
                        f"{slug} expected {expected}, got {p.returncode} {p.stderr[-500:]}"
                    )
                if expected == 1 and not isinstance(json.loads(p.stdout), dict):
                    raise RuntimeError(f"{slug} missing diagnosis")


if __name__ == "__main__":
    unittest.main()
