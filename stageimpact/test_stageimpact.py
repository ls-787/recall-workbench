import contextlib
import io
import itertools
import json
import random
import unittest
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from stageimpact import analyze, from_nodes, main


def fixture():
    return json.loads(Path("example.json").read_text())


def grid(count, values):
    names = [str(i) for i in range(count)]
    return dict(
        snapshot="a",
        k=1,
        stages=["found", "provided"],
        factors=names,
        queries=[dict(id="q", relevant=["yes"])],
        runs=[
            dict(
                snapshot="a",
                enabled=[n for n in names if (1 << int(n)) & mask],
                traces=[
                    dict(
                        id="q",
                        stages=dict(
                            found=["yes", "no"], provided=["yes" if include else "no"]
                        ),
                    )
                ],
            )
            for mask, include in enumerate(values)
        ],
    )


class Experiment(unittest.TestCase):
    def test_first_loss_and_joint_effect(self):
        data = fixture()
        original = deepcopy(data)
        out = analyze(data)
        self.assertEqual(out["status"], "complete")
        self.assertEqual(data, original)
        self.assertEqual(
            out["runs"][0]["traces"][0]["losses"],
            [dict(id="booking", reason="removed", stage="handoff", previous_rank=3)],
        )
        self.assertEqual(
            out["runs"][1]["traces"][0]["losses"],
            [dict(id="booking", reason="below_cutoff", stage="ranked", rank=3)],
        )
        self.assertEqual(out["runs"][0]["stages"][1]["locked"], 2)
        self.assertEqual(
            out["attribution"]["recall"]["standalone"], dict(wide=0.0, rerank=0.0)
        )
        self.assertEqual(
            out["attribution"]["recall"]["effects"], dict(wide=0.25, rerank=0.25)
        )
        self.assertEqual(out["paired"]["gains"], 1)

    def test_mrr_cost_and_query_selection(self):
        out = analyze(fixture(), query="badge")
        self.assertEqual(out["queries"], 1)
        self.assertEqual(out["attribution"]["mrr"]["effects"]["rerank"], -0.5)
        self.assertEqual(out["attribution"]["cost"]["delta"], 3.0)
        self.assertEqual(out["attribution"]["recall"]["delta"], 0)
        self.assertEqual(out["paired"]["unchanged"], 1)
        with self.assertRaises(ValueError):
            analyze(fixture(), query="lost")

    def test_incomplete_grid_does_not_impute(self):
        data = fixture()
        del data["runs"][0], data["runs"][1]
        r = analyze(data)
        self.assertEqual(r["missing"], [[], ["rerank"]])
        self.assertEqual(r["status"], "incomplete")
        self.assertIsNone(r["paired"])
        self.assertIsNone(r["attribution"])
        self.assertEqual(len(r["runs"]), 2)

    def test_incomplete_queries_fail_even_in_filtered_view(self):
        data = fixture()
        data["runs"][0]["traces"].pop()
        with self.assertRaisesRegex(ValueError, "missing"):
            analyze(data, query="move")

    def test_cost_units_consistent(self):
        data = fixture()
        for t in [False, 1.2, -1, 2**63]:
            data["runs"][0]["traces"][0]["cost"] = t
            with self.assertRaises(ValueError):
                analyze(data)
        del data["runs"][0]["traces"][0]["cost"]
        with self.assertRaises(ValueError):
            analyze(data)

    def test_observed_empty_is_an_answer(self):
        d = grid(1, [1, 0])
        d["runs"][1]["traces"][0]["stages"] = dict(found=[], provided=[])
        report = analyze(d)
        self.assertEqual(report["runs"][1]["losses"], {"absent": 1})
        self.assertEqual(report["paired"]["losses"], 1)
        self.assertEqual(report["runs"][1]["mrr"], 0)
        self.assertNotIn("cost", report["attribution"])

    def test_denominator_includes_unretrieved_positives(self):
        d = grid(1, [1, 0])
        d["queries"][0]["relevant"] = ["yes", "no", "third"]
        report = analyze(d)
        self.assertAlmostEqual(report["runs"][0]["stages"][0]["recall_ceiling"], 1 / 3)
        self.assertEqual(report["runs"][0]["losses"], {"absent": 1, "removed": 1})
        self.assertEqual(report["runs"][0]["stages"][0]["first_missing"], 1)

    def test_order_and_manifest(self):
        d = fixture()
        result = analyze(d)
        d["runs"].reverse()
        for arm in d["runs"]:
            arm["enabled"].reverse()
            arm["traces"].reverse()
        self.assertEqual(analyze(d), result)

    def test_only_full_combination_can_win(self):
        result = analyze(grid(3, [0] * 7 + [1]))["attribution"]["recall"]
        self.assertEqual(result["effects"], {"0": 1 / 3, "1": 1 / 3, "2": 1 / 3})
        self.assertEqual([it["delta"] for it in result["interactions"]], [0, 0, 0, 1])

    def test_redundant_switches(self):
        result = analyze(grid(2, [0, 1, 1, 1]))["attribution"]["recall"]
        self.assertEqual(result["interactions"][0]["delta"], -1.0)
        self.assertEqual(result["effects"], {"0": 0.5, "1": 0.5})

    def test_permutations_match_decomposition(self):
        g = random.Random(831)
        for _ in range(110):
            n = g.randint(1, 5)
            scores = [g.randint(0, 1) for _ in range(2**n)]
            expected = [0] * n
            orders = list(itertools.permutations(range(n)))
            for order in orders:
                mask = 0
                for f in order:
                    new = mask | (1 << f)
                    expected[f] += scores[new] - scores[mask]
                    mask = new
            actual = analyze(grid(n, scores))["attribution"]["recall"]["effects"]
            for i, v in enumerate(expected):
                self.assertAlmostEqual(actual[str(i)], float(Fraction(v, len(orders))))

    def test_ceiling_against_every_permutation(self):
        g = random.Random(62)
        for _ in range(80):
            data = grid(1, [1, 0])
            ids = list("abcde")
            positives = g.sample(ids + ["never"], g.randint(1, 6))
            data["queries"][0]["relevant"] = positives
            k = data["k"] = g.randint(1, 7)
            for arm in data["runs"]:
                arm["traces"][0]["stages"] = dict(found=ids, provided=ids[1:])
            report = analyze(data)
            best = max(
                len(set(p[:k]) & set(positives)) for p in itertools.permutations(ids)
            )
            self.assertEqual(
                report["runs"][0]["stages"][0]["recall_ceiling"], best / len(positives)
            )

    def test_reintroduced_ids_rejected(self):
        data = fixture()
        trace = data["runs"][0]["traces"][0]
        trace["stages"]["ranked"].append("booking")
        with self.assertRaisesRegex(ValueError, "reintroduced"):
            analyze(data)

    def test_invalid_schemas(self):
        d = fixture()
        for args in [
            dict(k=True),
            dict(k=0),
            dict(queries=[]),
            dict(runs=[]),
            dict(stages=["only"]),
            dict(factors=[]),
            dict(snapshot=""),
            dict(factors=list("abcdefghi")),
            dict(extra=True),
        ]:
            with self.assertRaises(ValueError):
                analyze(dict(d, **args))
        for key in ["queries", "runs", "factors", "stages"]:
            with self.assertRaises(ValueError):
                analyze(dict(d, **{key: d[key] * 2}))
        for change in [
            dict(enabled=["unknown"]),
            dict(snapshot="elsewhere"),
            dict(traces=[{"id": "move"}]),
        ]:
            duplicate = deepcopy(d)
            duplicate["runs"][0].update(change)
            with self.assertRaises(ValueError):
                analyze(duplicate)

    def test_invalid_ranks_and_judgments(self):
        for values in [["a", "a"], [" "], {}, [False], None]:
            d = fixture()
            d["runs"][0]["traces"][0]["stages"]["ranked"] = values
            with self.assertRaises(ValueError):
                analyze(d)
        d = fixture()
        d["queries"][0]["relevant"] = []
        with self.assertRaises(ValueError):
            analyze(d)

    def test_llamaindex_projection(self):
        node = SimpleNamespace(node_id="v1", text="sensitive")
        dump = {"node": {"id_": "v1", "text": "sensitive"}, "score": 42}
        self.assertEqual(from_nodes([node]), ["v1"])
        self.assertEqual(from_nodes([dump]), ["v1"])
        for values in [[node, dump], [{"node": {}}], [{}], [None]]:
            with self.assertRaises(ValueError):
                from_nodes(values)

    def test_cli_query_and_brief(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(
                main(["example.json", "--query", "move", "--brief", "--check"]), 0
            )
            self.assertNotIn("booking", out.getvalue())
            self.assertNotIn("traces", json.loads(out.getvalue())["runs"][0])

    def test_cli_incomplete_and_malformed(self):
        data = fixture()
        data["runs"].pop()
        with (
            patch("sys.stdin", io.StringIO(json.dumps(data))),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(["-", "--check"]), 1)
        for body in ["[]", '{"a":1,"a":2}', "not JSON"]:
            with (
                patch("sys.stdin", io.StringIO(body)),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(main(["-"]), 2)
