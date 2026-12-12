import io
import itertools
import json
import random
import unittest
from contextlib import redirect_stderr, redirect_stdout
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rrfguard import from_documents, fuse, main, resolve


def request(left, right, *, k=1, constant=0, complete=False):
    return dict(
        k=k,
        constant=constant,
        channels=[
            dict(name=name, ids=ids, complete=complete)
            for name, ids in [("first", left), ("second", right)]
        ],
    )


def read_example():
    return json.loads(Path("example.json").read_text())


class WeightedFusion(unittest.TestCase):
    def test_duplicate_is_not_an_additional_vote(self):
        out = fuse(read_example())
        self.assertEqual(out["naive_top"], ["memo"])
        self.assertEqual(out["top"], ["ticket"])
        self.assertEqual(out["repeated"][0]["rank"], 2)
        self.assertEqual(out["summary"]["repeated_slots"], 2)
        self.assertAlmostEqual(out["ranking"][0]["score"], 1 / 15 + 1 / 11)
        self.assertEqual(out["certificate"]["status"], "can_change")
        self.assertEqual(out["certificate"]["challenger"], "memo")

    def test_witness_changes_set(self):
        cfg = read_example()
        cfg["channels"][1]["ids"].append("memo")
        self.assertEqual(fuse(cfg)["top"], ["memo"])

    def test_same_source_different_channels(self):
        report = fuse(request(["x", "y"], ["x", "p"]))
        self.assertEqual(report["top"], ["x"])
        self.assertEqual(report["ranking"][0]["score"], 2.0)
        self.assertEqual(report["certificate"]["status"], "separated")

    def test_no_initial_hits(self):
        state = fuse(request([], []))
        self.assertEqual(state["top"], [])
        self.assertEqual(state["certificate"]["status"], "too_few")
        self.assertEqual(state["certificate"]["unseen_upper"], 2)

    def test_empty_completed(self):
        cert = fuse(request([], [], complete=True))["certificate"]
        self.assertEqual(cert["status"], "exhausted")
        self.assertTrue(cert["stable"])

    def test_unseen_candidate(self):
        cert = fuse(request(["a"], [], constant=60))["certificate"]
        self.assertIsNone(cert["challenger"])
        self.assertEqual(len(cert["next_occurrences"]), 2)
        self.assertEqual(cert["status"], "can_change")

    def test_equal_bounds_conservative(self):
        cfg = request(["a", "z"], ["b", "x"], constant=0)
        cfg["channels"][0]["complete"] = True
        self.assertEqual(fuse(cfg)["certificate"]["status"], "tie_possible")

    def test_ties_preserve_first_appearance(self):
        r = fuse(request(["z", "a"], ["a", "z"], constant=60, complete=True))
        self.assertEqual(r["top"], ["z"])
        self.assertTrue(r["certificate"]["stable"])

    def test_decimal_boundary_cli(self):
        body = '{"k":1,"constant":1,"channels":[{"name":"left","ids":["A"],"complete":false},{"name":"right","ids":[],"weight":WEIGHT,"complete":false}]}'
        for text, code, state in [
            ("0.33333333333333334", 1, "can_change"),
            ("0.33333333333333333", 0, "separated"),
        ]:
            with (
                patch("sys.stdin", io.StringIO(body.replace("WEIGHT", text))),
                redirect_stdout(io.StringIO()) as out,
            ):
                self.assertEqual(main(["-", "--check"]), code)
                self.assertEqual(json.loads(out.getvalue())["certificate"]["status"], state)

    def test_resolve_preserves_decimal_weights(self):
        cfg = request(["A"], [], constant=1)
        w = Decimal("0.33333333333333334")
        cfg["channels"][1]["weight"] = w
        result = resolve(
            cfg,
            lambda channel, depth: (["A", "B"] if channel == "first" else ["B"], True),
            page=1,
        )
        self.assertEqual(result["history"][0]["status"], "can_change")
        self.assertEqual(result["result"]["top"], ["B"])
        self.assertEqual(result["channels"][1]["weight"], w)
        self.assertEqual(fuse(cfg)["certificate"]["status"], "can_change")

    def test_weights(self):
        cfg = request(["a"], ["b"], complete=True)
        cfg["channels"][1]["weight"] = 2.5
        self.assertEqual(fuse(cfg)["top"], ["b"])

    def test_no_float_equality_for_boundary_decision(self):
        cfg = request(["a"], ["b"], constant=999999999)
        cfg["channels"][0]["complete"] = True
        cfg["channels"][1]["weight"] = 0.999999999
        self.assertEqual(fuse(cfg)["certificate"]["status"], "separated")

    def test_comparison_against_direct_scoring(self):
        rng = random.Random(341)
        for _ in range(300):
            c = rng.choice([0, 1, 60])
            cfg = request(
                rng.choices("abcde", k=10),
                rng.choices("abcde", k=7),
                k=4,
                constant=c,
                complete=True,
            )
            docs = list(dict.fromkeys(doc for ch in cfg["channels"] for doc in ch["ids"]))
            scores = {
                doc: sum(
                    Fraction(1, c + ch["ids"].index(doc) + 1)
                    for ch in cfg["channels"]
                    if doc in ch["ids"]
                )
                for doc in docs
            }
            out = fuse(cfg)
            self.assertEqual(out["top"], sorted(docs, key=scores.get, reverse=True)[:4])

    def test_exhaustive_small_extensions(self):
        prefixes = [[], ["a"], ["a", "a"], ["a", "b"], ["b", "a"], ["a", "b", "c"]]
        tails = [[], ["a"], ["b"], ["c"], ["x"], ["x", "a"], ["c", "x"]]
        checked = 0
        for left, right in itertools.product(prefixes, repeat=2):
            for k in (1, 2):
                res = fuse(request(left, right, k=k))
                if res["certificate"]["stable"]:
                    for l, r in itertools.product(tails, repeat=2):
                        expanded = fuse(request(left + l, right + r, k=k, complete=True))
                        self.assertEqual(set(res["top"]), set(expanded["top"]))
                        checked += 1
        self.assertGreater(checked, 100)

    def test_counterexample_construction_random(self):
        rng = random.Random(44)
        for _ in range(200):
            cfg = request(
                rng.choices("abc", k=rng.randrange(7)),
                rng.choices("abc", k=rng.randrange(7)),
                constant=rng.choice([0, 60]),
            )
            observed = fuse(cfg)
            cert = observed["certificate"]
            if cert["status"] != "can_change":
                continue
            for ch in cfg["channels"]:
                if any(item["channel"] == ch["name"] for item in cert["next_occurrences"]):
                    ch["ids"].append(cert["challenger"] or "new")
                ch["complete"] = True
            self.assertNotEqual(fuse(cfg)["top"], observed["top"])

    def test_documents_require_keys_and_omit_content(self):
        value = from_documents(
            "vec",
            [
                {"metadata": {"parent": "a"}, "page_content": "private"},
                SimpleNamespace(metadata={"parent": "b"}),
            ],
            key="parent",
            complete=True,
        )
        self.assertEqual(value["ids"], ["a", "b"])
        self.assertNotIn("private", json.dumps(value))
        for doc in [{}, {"metadata": {"parent": None}}, {"page_content": "a"}]:
            with self.assertRaises(ValueError):
                from_documents("vec", [doc], key="parent", complete=False)

    def test_explicit_completion(self):
        for invalid in [
            dict(ids=["x"]),
            dict(ids="x", complete=True),
            dict(ids=["x"], complete=1),
            dict(ids=[" "], complete=False),
            dict(ids=[], weight=False, complete=False),
            dict(ids=[], weight=float("nan"), complete=False),
            dict(ids=[], weight=0, complete=True),
        ]:
            with self.assertRaises(ValueError):
                fuse(dict(channels=[dict(name="text", **invalid)], k=1))

    def test_invalid_config(self):
        for cfg in [
            dict(k=2, channels=[]),
            dict(request([], []), k=True),
            dict(request([], []), constant=-1),
            dict(request([], []), unknown=True),
        ]:
            with self.assertRaises(ValueError):
                fuse(cfg)
        cfg = request([], [])
        cfg["channels"][1]["name"] = "first"
        with self.assertRaises(ValueError):
            fuse(cfg)

    def test_resolve_stops_as_soon_as_certified(self):
        calls = []

        def fetch(name, limit):
            calls.append((name, limit))
            return ["a", "b"], False

        out = resolve(request([], []), fetch, page=2, max_rounds=4)
        self.assertTrue(out["result"]["certificate"]["stable"])
        self.assertEqual(calls, [("first", 2), ("second", 2)])

    def test_resolve_no_retry(self):
        out = resolve(request(["a"], []), lambda *_: self.fail(), page=1, max_rounds=0)
        self.assertFalse(out["result"]["certificate"]["stable"])

    def test_changed_prefix_or_no_progress(self):
        for response in [
            (["y"], False),
            (["x"], False),
            (["x", "y", "z"], True),
            (["x"], None),
        ]:
            with self.assertRaises(ValueError):
                resolve(request(["x"], []), lambda *_, v=response: v, page=1)

    def test_cli_exit_codes_and_privacy(self):
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["example.json", "--check", "--brief"]), 1)
            self.assertNotIn("ranking", json.loads(out.getvalue()))
        with (
            redirect_stderr(io.StringIO()),
            patch("sys.stdin", io.StringIO('{"k":1,"k":2}')),
            self.assertRaises(SystemExit) as err,
        ):
            main(["-"])
        self.assertEqual(err.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
