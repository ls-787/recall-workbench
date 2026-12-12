import contextlib
import io
import json
import math
import random
import tempfile
import unittest
from collections import Counter
from itertools import combinations, product
from pathlib import Path

from driftlens import compare, main, read_trec

ROOT = Path(__file__).parent


def ranking(labels, scores=None, q="q", complete=True):
    if scores is None:
        scores = range(len(labels), 0, -1)
    return dict(
        id=q, hits=[(d, scores[i]) for i, d in enumerate(labels)], exhaustive=complete
    )


def compare_one(left, right, k):
    return compare([left], [right], k)["queries"][0]


def possibilities(row, k):
    # Exhaustive oracle independent of fixed and cutoff group partitioning.
    choices = list(combinations(row["hits"], k))
    best = max(sum(v for _, v in choice) for choice in choices)
    return [
        set(d for d, _ in choice) for choice in choices if sum(v for _, v in choice) == best
    ]


class DriftTests(unittest.TestCase):
    def test_mixed_integer_and_float_are_distinct_before_display_rounding(self):
        x, y = 1000000000000000128.0, 1000000000000000100
        self.assertGreater(x, y)
        row = compare_one(ranking("AB", [x, y]), ranking("BA", [2, 1]), 1)
        self.assertEqual(row["status"], "forced")
        self.assertEqual(row["bounds"]["min_replacements"], 1)
        with self.assertRaises(ValueError):
            compare_one(ranking("AB", [y, x]), ranking("BA", [2, 1]), 1)

    def test_demo(self):
        content = json.loads((ROOT / "example.json").read_text())
        report = compare(**content)
        self.assertEqual(
            [r["status"] for r in report["queries"]],
            ["unchanged", "tie_compatible", "forced", "open"],
        )
        self.assertEqual(report["summary"]["order_reversals"], 2)
        self.assertEqual(report["summary"]["mean_observed_jaccard"], 0.5)
        self.assertEqual(report["summary"]["beyond_control"], 1)
        self.assertEqual(report["queries"][2]["bounds"]["always_lost"], ["n"])

    def test_disjoint_pools_have_no_comparable_pairs(self):
        result = compare_one(ranking("ab"), ranking("cd"), 2)
        self.assertEqual(result["observed"]["jaccard"], 0)
        self.assertEqual(result["bounds"]["min_replacements"], 2)
        self.assertIsNone(result["order"]["tau_b"])
        self.assertEqual(result["only_before_in_export"], ["a", "b"])

    def test_no_id_is_mandatory_but_some_change_is_forced(self):
        result = compare_one(ranking("abc", [1] * 3), ranking("cde", [8] * 3), 2)
        limits = result["bounds"]
        self.assertEqual(limits["min_replacements"], 1)
        self.assertEqual(limits["max_replacements"], 2)
        self.assertEqual(limits["always_lost"], [])
        self.assertEqual(limits["always_gained"], [])

    def test_cutoff_closed_when_lower_score_is_visible(self):
        a = ranking("abcd", [5, 4, 4, 2], complete=False)
        b = ranking("acbd", [50, 40, 40, 20], complete=False)
        result = compare_one(a, b, 2)
        self.assertEqual(result["status"], "tie_compatible")
        self.assertEqual(result["order"]["tau_b"], 1)
        self.assertEqual(result["order"]["reversals"], 0)
        self.assertEqual(result["bounds"]["closest"]["replacements"], 0)
        self.assertEqual(result["bounds"]["furthest"]["replacements"], 1)

    def test_open_and_short_are_distinct(self):
        old = ranking("abc", [9, 4, 4], complete=False)
        new = ranking("adc")
        r = compare_one(old, new, 2)
        self.assertEqual(r["status"], "open")
        self.assertIsNone(r["bounds"])
        self.assertEqual(r["observed"]["replacements"], 1)
        self.assertTrue(r["cutoff"]["after"]["closed"])
        self.assertFalse(r["cutoff"]["before"]["closed"])
        old["exhaustive"] = True
        self.assertIsNotNone(compare_one(old, new, 2)["bounds"])
        short = compare_one(old, ranking(""), 2)
        self.assertEqual(short["status"], "short")
        self.assertIsNone(short["observed"])
        self.assertIsNone(short["bounds"])

    def test_missing_and_empty_queries(self):
        before = [ranking("", q="a"), ranking("b", q="b")]
        after = [ranking("d", q="d"), ranking("", q="a")]
        r = compare(before, after, 1, control=[ranking("e", q="e")])
        self.assertEqual(r["summary"]["paired"], 1)
        self.assertEqual(r["before_only"], ["b"])
        self.assertEqual(r["after_only"], ["d"])
        self.assertEqual(r["control_missing"], ["a"])
        self.assertEqual(r["control_unpaired"], ["e"])
        self.assertIsNone(r["summary"]["mean_observed_jaccard"])
        self.assertEqual(compare(before, [], 1)["summary"]["paired"], 0)

    def test_control_requires_strictly_larger_minimum(self):
        a = [ranking("abcd", [5, 4, 4, 4])]
        b = [ranking("edcb", [5, 4, 4, 4])]
        r = compare(a, b, 2, control=a)
        self.assertEqual(r["queries"][0]["bounds"]["min_replacements"], 1)
        self.assertEqual(r["queries"][0]["control"]["max_replacements"], 1)
        self.assertEqual(r["summary"]["beyond_control"], 0)
        c = [ranking("ab", complete=False)]
        self.assertIsNone(
            compare(a, b, 2, control=c)["queries"][0]["control"]["excess_lower_bound"]
        )

    def test_order_reversal_even_when_all_members_agree(self):
        r = compare_one(ranking("abcd"), ranking("dcba"), 4)
        self.assertEqual(r["observed"]["jaccard"], 1)
        self.assertEqual(r["order"]["tau_b"], -1)
        self.assertEqual(r["order"]["reversals"], 6)
        self.assertEqual(r["order"]["example"], dict(before=["a", "b"], after=["b", "a"]))

    def test_score_transform_and_flat_scores(self):
        r = compare_one(ranking("abc"), ranking("abc", [0, -100, -10000]), 1)
        self.assertEqual(r["order"]["tau_b"], 1)
        flat = compare_one(ranking("abc", [2, 2, 2]), ranking("acb"), 2)
        self.assertEqual(flat["order"]["tied_before_only"], 3)
        self.assertIsNone(flat["order"]["tau_b"])
        self.assertIsNone(flat["order"]["example"])

    def test_reordering_queries_does_not_repair_missing_ids(self):
        rows = [ranking("abc", q="p"), ranking("def", q="q")]
        self.assertEqual(compare(rows, rows, 2), compare(rows[::-1], rows, 2))
        self.assertEqual(compare(rows, rows[::-1], 2)["summary"]["unchanged"], 2)

    def test_exact_decimal_and_high_integer_ties(self):
        info = read_trec(["q Q0 a 1 1.00000000000000001 t", "q Q0 b 2 1.0 t"])
        self.assertTrue(compare(info, info, 1)["queries"][0]["cutoff"]["before"]["closed"])
        large = ranking("ab", [2**70 + 1, 2**70], complete=False)
        self.assertEqual(compare_one(large, large, 1)["status"], "unchanged")

    def test_trec_explicit_rank_and_rejections(self):
        old = read_trec((ROOT / "example-before.trec").read_text().splitlines())
        new = read_trec((ROOT / "example-after.trec").read_text().splitlines())
        self.assertEqual(compare(old, new, 2)["summary"]["tie_compatible"], 1)
        head = "q Q0 a 1 8 x"
        for bad in (
            "q Q0 b 3 4 x",
            "q Q0 b 2 9 x",
            "q Q0 b 2 1 y",
            "q Q0 a 2 4 x",
            "q Q0 b 1 1 x",
            "q Q0 b 2 nan x",
            "q Q0 b 2 ? x",
            "q Q0 b 2 5",
        ):
            with self.subTest(row=bad), self.assertRaises(ValueError):
                read_trec([head, bad])

    def test_bad_json_shaped_inputs(self):
        a = ranking("a")
        for rows in (
            [a, a],
            [ranking("aa")],
            [ranking("ab", [1, 2])],
            [ranking("a", [True])],
            [ranking("a", [math.inf])],
            [ranking("a", [math.nan])],
            [ranking("a", ["4"])],
            [ranking(" ")],
            [dict(a, id="")],
            [dict(a, extra="x")],
            [dict(a, hits=None)],
            [dict(a, exhaustive=1)],
            [dict(a, hits=["aa"])],
            ["bad"],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                compare([a], rows, 1)
        for k in (None, True, 0, -1, 1.1):
            with self.assertRaises(ValueError):
                compare([a], [a], k)
        with self.assertRaises(ValueError):
            compare([], [], 1)

    def test_extremes_and_witnesses_against_brute_force(self):
        rng = random.Random(232)
        for _ in range(420):
            k = rng.randrange(1, 6)
            rows = []
            for _side in range(2):
                docs = rng.sample("abcdefghij", rng.randint(k, 8))
                rows.append(
                    ranking(docs, sorted((rng.randrange(4) for _ in docs), reverse=True))
                )
            a, b = rows
            match = compare_one(a, b, k)
            low = match["bounds"]
            left, right = possibilities(a, k), possibilities(b, k)
            swaps = [len(x - y) for x, y in product(left, right)]
            self.assertEqual(low["min_replacements"], min(swaps))
            self.assertEqual(low["max_replacements"], max(swaps))
            self.assertEqual(
                set(low["always_lost"]), set.intersection(*left) - set.union(*right)
            )
            self.assertEqual(
                set(low["always_gained"]), set.intersection(*right) - set.union(*left)
            )
            for field, expected in (("closest", min(swaps)), ("furthest", max(swaps))):
                x, y = set(low[field]["before"]), set(low[field]["after"])
                self.assertIn(x, left)
                self.assertIn(y, right)
                self.assertEqual(len(x - y), expected)
            rev = compare_one(b, a, k)["bounds"]
            self.assertEqual(rev["min_replacements"], min(swaps))
            self.assertEqual(rev["max_replacements"], max(swaps))

    def test_fenwick_counts_against_all_shared_pairs(self):
        rng = random.Random(126)
        for _ in range(260):
            args = []
            for _side in range(2):
                docs = rng.sample("abcdefghijklmnopqrstuvwxyz", rng.randint(1, 26))
                scores = sorted((rng.randint(-3, 9) for _ in docs), reverse=True)
                args.append(ranking(docs, scores))
            row = compare_one(*args, 1)["order"]
            a, b = [dict(r["hits"]) for r in args]
            expected = Counter()
            for x, y in combinations(a.keys() & b.keys(), 2):
                da, db = a[x] - a[y], b[x] - b[y]
                expected[
                    "reversals"
                    if da * db < 0
                    else "concordant"
                    if da * db > 0
                    else "tied_before_only"
                    if db
                    else "tied_after_only"
                    if da
                    else "tied_both"
                ] += 1
            for key in (
                "reversals",
                "concordant",
                "tied_before_only",
                "tied_after_only",
                "tied_both",
            ):
                self.assertEqual(row[key], expected[key])
            self.assertEqual(row["example"] is None, expected["reversals"] == 0)
            if row["example"]:
                x, y = row["example"]["before"]
                self.assertGreater(a[x], a[y])
                self.assertLess(b[x], b[y])

    def test_cli_gate_privacy_and_duplicate_keys(self):
        with (
            tempfile.TemporaryDirectory() as root,
            contextlib.redirect_stderr(io.StringIO()),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            options = ["--summary", "--require-compatible"]
            self.assertEqual(main([str(ROOT / "example.json"), *options]), 1)
            self.assertNotIn("route", out.getvalue())
            self.assertEqual(
                main(
                    [
                        str(ROOT / "example-before.trec"),
                        "--after",
                        str(ROOT / "example-before.trec"),
                        "--k",
                        "2",
                        *options,
                    ]
                ),
                0,
            )
            path = Path(root) / "p.json"
            row = ranking("a", q="q")
            valid = json.dumps(dict(before=[row], after=[row], k=1))
            for text in (
                valid.replace('"k": 1', '"k": 2, "k": 1'),
                valid.replace('"k": 1', '"k": 1, "k": 2'),
                "null",
                "{",
                "{}",
            ):
                path.write_text(text)
                with self.assertRaises(SystemExit) as exc:
                    main([str(path)])
                self.assertEqual(exc.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
