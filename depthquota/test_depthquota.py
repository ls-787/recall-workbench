import io
import itertools
import json
import random
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from depthquota import capture, main, plan

HERE = Path(__file__).resolve().parent


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads((HERE / "example.json").read_text())
        self.test = json.loads((HERE / "example-holdout.json").read_text())

    def test_frozen_holdout_and_no_mutation(self):
        original = deepcopy(self.spec)
        fit = plan(self.spec)
        held = plan(self.spec, self.test)
        self.assertEqual(fit["policy"], {"notes": 1, "tickets": 3})
        self.assertEqual(fit["calibration"]["baseline"]["recovered"], 3)
        self.assertEqual(fit["calibration"]["policy"]["recovered"], 5)
        self.assertEqual(held["holdout"]["lost"], 1)
        self.assertEqual(held["holdout"]["won"], 2)
        self.assertEqual(held["holdout"]["policy"]["recovered"], 5)
        for item in self.test:
            item["relevant"] = [item["runs"]["notes"][1]]
        different = plan(self.spec, self.test)
        different.pop("holdout")
        self.assertEqual(different, fit)
        self.assertEqual(self.spec, original)

    def test_repeats_are_spent_slots(self):
        row = self.spec["calibration"][0]
        self.spec["calibration"] = [row]
        row["runs"]["notes"] = ["memo", "memo", "booking"]
        row["runs"]["tickets"] = ["memo", "memo", "override"]
        old = plan(self.spec)["calibration"]["baseline"]
        self.assertEqual(old["recovered"], 1)
        self.assertEqual(old["duplicate_slots"], 3)
        self.assertEqual(old["repeated_positives"], 3)
        self.assertEqual(old["fetched"], 4)

    def test_exact_tie_retains_current_policy(self):
        row = self.spec["calibration"][0]
        row.update(
            relevant=["x", "y", "z", "w"],
            runs=dict(notes=["x", "y", "w"], tickets=["z", "w", "y"]),
        )
        self.spec["calibration"] = [row]
        self.assertEqual(plan(self.spec)["policy"], self.spec["baseline"])
        row.update(relevant=["x", "z"])
        self.assertEqual(plan(self.spec)["policy"], {"notes": 1, "tickets": 1})

    def test_infeasible_cost_or_malformed_inputs(self):
        for change in [
            {"budget": 3},
            {"budget": True},
            {"budget": 5.0},
            {"baseline": {"notes": 1}},
            {"baseline": {"notes": True, "tickets": 2}},
            {"calibration": []},
            {"extra": 1},
            {"channels": {"notes": {"max": 999}, "tickets": {"max": 2, "unit": 0}}},
            {"channels": {"notes": {"max": 4097}, "tickets": {"max": 3}}},
            {"channels": {"notes": {"max": 3, "start": -1}, "tickets": {"max": 3}}},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                plan({**self.spec, **change})

    def test_training_and_holdout_require_supported_depths(self):
        row = self.spec["calibration"][0]
        row["runs"]["tickets"] = []
        with self.assertRaisesRegex(ValueError, "short trace"):
            plan(self.spec)
        row["exhausted"] = ["tickets"]
        self.assertEqual(plan(self.spec)["calibration"]["baseline"]["fetched"], 6)
        self.test[0]["runs"]["notes"] = []
        with self.assertRaisesRegex(ValueError, "short trace"):
            plan(self.spec, self.test)

    def test_missing_branch_or_shared_ids_are_rejected(self):
        for change in (
            {"group": "a"},
            {"id": "desk"},
            {"group": " "},
            {"runs": {}},
            {"relevant": []},
            {"relevant": ["q", "q"]},
            {"exhausted": ["bogus"]},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                plan(self.spec, [{**self.test[0], **change}])
        with self.assertRaises(ValueError):
            plan(self.spec, self.test * 2)

    def test_no_signal_preserves_baseline(self):
        for row in self.spec["calibration"]:
            row["relevant"] = ["unknown"]
        result = plan(self.spec)
        self.assertEqual(result["status"], "no_signal")
        self.assertEqual(result["policy"], self.spec["baseline"])

    def test_exhaustion_caps_and_startup_cost(self):
        self.spec["budget"] = 5
        self.spec["channels"] = {
            "notes": {"max": 100, "start": 8},
            "tickets": {"max": 100, "unit": 2},
        }
        self.spec["baseline"] = dict(notes=0, tickets=1)
        rows = self.spec["calibration"]
        for r in rows:
            r["runs"]["notes"] = []
        result = plan(self.spec)
        self.assertEqual(result["feasible_plans"], 3)
        self.assertEqual(result["policy"], {"notes": 0, "tickets": 2})
        self.assertEqual(result["calibration"]["policy"]["cost_per_request"], 4)

    def test_plan_limit_is_explicit(self):
        self.spec["budget"] = 1000
        for c in self.spec["channels"].values():
            c["max"] = 500
        for r in self.spec["calibration"]:
            r["exhausted"] = ["notes", "tickets"]
        with self.assertRaisesRegex(ValueError, "feasible policies"):
            plan(self.spec)

    def test_documents_export_ids_only(self):
        doc = SimpleNamespace(
            id="r", page_content="private text", metadata={"password": "private"}
        )
        data = capture("q", "g", ["r"], {"x": [doc, doc]})
        self.assertEqual(data["runs"]["x"], ["r", "r"])
        self.assertNotIn("private", json.dumps(data))
        with self.assertRaises(ValueError):
            capture("q", "g", ["r"], {"x": [SimpleNamespace(id=None)]})

    def test_cli_and_negative_paths(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d) / "case"
            test = Path(d) / "held"

            def run(*extra):
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    return main([str(data), *extra])

            self.assertEqual(run(), 2)
            data.write_text(json.dumps(self.spec))
            test.write_text(json.dumps(self.test))
            self.assertEqual(run("--require-gain"), 2)
            self.assertEqual(run("--holdout", str(test), "--require-gain"), 0)
            test.write_text(json.dumps(self.test[-1:]))
            self.assertEqual(run("--holdout", str(test), "--require-gain"), 1)
            test.write_text("null")
            self.assertEqual(run("--holdout", str(test)), 2)
            data.write_text(json.dumps(self.spec).replace('"max": 3', '"max": 3,"max": 3'))
            self.assertEqual(run(), 2)
            for row in self.spec["calibration"]:
                row["relevant"] = ["missing"]
            data.write_text(json.dumps(self.spec))
            self.assertEqual(run(), 1)

    def test_randomized_against_direct_set_search(self):
        rng = random.Random(795)
        for _ in range(250):
            names = [chr(97 + i) for i in range(rng.randint(2, 4))]
            channels = {
                n: dict(
                    min=rng.randint(0, 1),
                    max=rng.randint(1, 4),
                    unit=rng.randint(1, 4),
                    start=rng.randint(0, 2),
                )
                for n in names
            }
            baseline = {n: rng.randint(c["min"], c["max"]) for n, c in channels.items()}

            def cost(alloc, config=channels):
                return sum(
                    config[n]["unit"] * d + config[n]["start"]
                    for n, d in alloc.items()
                    if d
                )

            budget = cost(baseline) + rng.randint(1, 4)
            cases = [
                dict(
                    id=str(i),
                    group="g",
                    relevant=rng.sample(["a", "b", "c", "d"], rng.randint(1, 3)),
                    runs={n: rng.choices("abcdeg", k=4) for n in names},
                )
                for i in range(4)
            ]
            result = plan(
                dict(calibration=cases, channels=channels, baseline=baseline, budget=budget)
            )
            choices = [range(k["min"], k["max"] + 1) for k in channels.values()]
            all_plans = []
            for depths in itertools.product(*choices):
                current = {n: depths[i] for i, n in enumerate(names)}
                if cost(current) > budget:
                    continue
                count = 0
                for item in cases:
                    returned = {d for n, k in current.items() for d in item["runs"][n][:k]}
                    count += len(returned & set(item["relevant"]))
                all_plans.append(
                    (-count, cost(current), current != baseline, depths, current)
                )
            best = min(all_plans)
            self.assertEqual(result["feasible_plans"], len(all_plans))
            self.assertEqual(result["policy"], best[-1] if best[0] else baseline)
            for p in result["frontier"]:
                correct = min(item for item in all_plans if item[1] <= p["cost"])
                self.assertEqual((p["depths"], p["recovered"]), (correct[-1], -correct[0]))


if __name__ == "__main__":
    unittest.main()
