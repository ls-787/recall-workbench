import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from walkthrough import scenario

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
                command = [sys.executable, "-B", str(ROOT / "coverrank.py"),
                           str(ROOT / "example-lme.json"), "--format", "longmemeval",
                           "--run", str(ROOT / "example.trec"), "--k", str(k),
                           "--require-complete", "--summary"]
                run = subprocess.run(command, cwd=tmp, capture_output=True, text=True)
                self.assertEqual(run.returncode, code, run.stderr)
                self.assertEqual(json.loads(run.stdout)["complete"], int(k == 3))
            self.assertFalse(list(Path(tmp).iterdir()))


if __name__ == "__main__":
    unittest.main()
