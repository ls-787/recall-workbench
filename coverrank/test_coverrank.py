import io
import itertools
import json
import random
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from coverrank import assemble, audit, coverage, longmemeval, main, qrels, runfile


def q(needs=None, ranked=None, lineage=None):
    return dict(
        id="q",
        needs={"a": ["x", "y"], "b": ["x"]} if needs is None else needs,
        ranked=["x", "y"] if ranked is None else ranked,
        lineage={} if lineage is None else lineage,
    )


def brute(row, k):
    available = set(row["ranked"][:k])
    options = [
        {row["lineage"].get(d, d) for d in choices if d in available} | {None}
        for choices in row["needs"].values()
    ]
    return max(len(set(choice) - {None}) for choice in itertools.product(*options))


class Coverage(unittest.TestCase):
    def test_reassign(self):
        result = coverage(q(), 2)
        self.assertEqual(result["assignment"]["a"]["document"], "y")
        self.assertEqual(result["assignment"]["b"]["rank"], 1)
        self.assertEqual(result["first_complete"], 2)

    def test_short_cutoff(self):
        r = coverage(q(), 1)
        self.assertEqual(r["status"], "below_cutoff")
        self.assertEqual(r["first_complete"], 2)
        self.assertEqual(r["blocker"], dict(needs=["a", "b"], sources=["x"], shortfall=1))

    def test_alias(self):
        r = coverage(q(lineage={"y": "x"}), 2)
        self.assertEqual(r["status"], "shared_origin")
        self.assertEqual(r["coverage"], 0.5)
        self.assertIsNone(r["first_complete"])

    def test_explicit_reuse(self):
        r = coverage(q(), 1, distinct=False)
        self.assertEqual(r["first_complete"], 1)
        self.assertEqual(r["coverage"], 1)
        self.assertIsNone(r["blocker"])

    def test_multiple_missing(self):
        r = coverage(q(ranked=[]), 4)
        self.assertFalse(r["hit"])
        self.assertIsNone(r["first_complete"])
        self.assertEqual(r["blocker"]["shortfall"], 2)
        self.assertEqual(r["absent_from_run"], ["a", "b"])

    def test_duplicate_positions_cost_real_slots(self):
        r = coverage(q(ranked=["x", "x", "y"]), 2)
        self.assertEqual((r["duplicates_at_k"], r["first_complete"]), (1, 3))
        self.assertEqual(r["matched"], 1)

    def test_irrelevant_before_first(self):
        r = coverage(q(ranked=["f", "f", "y"]), 3)
        self.assertAlmostEqual(r["reciprocal_rank"], 1 / 3)
        self.assertEqual(r["absent_from_run"], ["b"])

    def test_validation(self):
        for invalid in [
            q({}),
            q(ranked="x"),
            q({"a": []}),
            q({"a": ["b", "b"]}),
            q(lineage={"x": " "}),
            dict(q(), id=""),
            dict(q(), extra=1),
            q({"a": ["x", False]}),
        ]:
            with self.subTest(row=invalid), self.assertRaises(ValueError):
                coverage(invalid, 2)
        for limit in [0, -1, True, 1.5, None]:
            with self.assertRaises(ValueError):
                coverage(q(), limit)

    def test_exhaustive_alternatives(self):
        rng = random.Random(4417)
        for _ in range(200):
            ids = list("abcdef")
            row = q(
                {
                    str(i): rng.sample(ids, rng.randint(1, 3))
                    for i in range(rng.randint(1, 5))
                },
                rng.choices(ids, k=7),
                {d: rng.choice("pqrs") for d in ids},
            )
            complete = None
            for k in range(1, 8):
                n = brute(row, k)
                if complete is None and n == len(row["needs"]):
                    complete = k
                got = coverage(row, k)
                self.assertEqual(got["matched"], n)
                assignment = got["assignment"]
                self.assertEqual(len(set(v["source"] for v in assignment.values())), n)
                witness = got["blocker"]
                if witness:
                    neighbors = {
                        row["lineage"][d]
                        for x in witness["needs"]
                        for d in row["needs"][x]
                        if d in row["ranked"][:k]
                    }
                    self.assertEqual(sorted(neighbors), witness["sources"])
                    self.assertEqual(
                        len(witness["needs"]) - len(neighbors), len(row["needs"]) - n
                    )
            self.assertEqual(coverage(row, 1)["first_complete"], complete)

    def test_long_augmenting_path(self):
        n = 1200
        needs = {str(i): [str(i), str(i + 1)] for i in range(n)}
        needs["last"] = ["0"]
        self.assertEqual(
            coverage(q(needs, list(map(str, range(n + 1)))), n + 1)["matched"], n + 1
        )

    def test_query_identity(self):
        for bad in [[], [q(), q()]]:
            with self.assertRaises(ValueError):
                audit(bad, 2)

    def test_assignment_stays_inside_cutoff(self):
        row = q(ranked=["x", "irrelevant", "y"])
        self.assertEqual(coverage(row, 1)["assignment"], coverage(row, 2)["assignment"])

    def test_run_and_qrels(self):
        r = runfile(["q Q0 b 2 3 first", "q Q0 a 1 4 first"])
        self.assertEqual(r, {"q": ["a", "b"]})
        truth = qrels(["q 0 a 1", "q 0 b 0", "m 0 c 2"])
        self.assertEqual(audit(assemble(truth, r), 2)["summary"]["complete"], 1)

    def test_invalid_run(self):
        for case in [
            ["x"],
            ["q Q0 a 1 nan t"],
            ["q Q0 a 1 1 t", "q Q0 b 1 2 t"],
            ["q Q0 a 2 1 t"],
            ["q Q0 a 1 1 t", "q Q0 b 2 2 other"],
        ]:
            with self.assertRaises(ValueError):
                runfile(case)

    def test_qrels_reject_ambiguous(self):
        for case in [["q 0 a 0"], ["q 0 a 1", "q 0 a 1"], ["bad"]]:
            with self.assertRaises(ValueError):
                qrels(case)

    def test_official_format(self):
        truth, skipped = longmemeval(json.loads(Path("example-lme.json").read_text()))
        self.assertEqual(skipped, {"other_abs"})
        self.assertEqual(truth["move"], ["memo", "calendar"])
        self.assertEqual(len(assemble(truth, {"other_abs": ["y"]}, skipped)), 1)
        with self.assertRaises(ValueError):
            assemble(truth, {"bad": ["x"]})

    def test_missing_gold(self):
        with self.assertRaises(ValueError):
            longmemeval(
                [dict(question_id="x", answer_session_ids=["y"], haystack_session_ids=[])]
            )

    def test_cli(self):
        for fmt, path, expected in [
            ("qrels", "example.qrels", 1),
            ("longmemeval", "example-lme.json", 0),
        ]:
            with redirect_stdout(io.StringIO()) as out:
                code = main(
                    [
                        path,
                        "--format",
                        fmt,
                        "--run",
                        "example.trec",
                        "--k",
                        "3",
                        "--require-complete",
                        "--summary",
                    ]
                )
            self.assertEqual(code, expected)
            self.assertEqual(json.loads(out.getvalue())["complete"], 1)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            main(["example.json", "--k", "0"])


if __name__ == "__main__":
    unittest.main()
