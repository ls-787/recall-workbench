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

from mosaicrank import from_documents, main, rerank

HERE = Path(__file__).resolve().parent


def item(name, source, *facets):
    return dict(id=name, source=source, facets=list(facets))


class RerankTests(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads((HERE / "example.json").read_text())

    def test_identifier_boundaries_under_nfkc(self):
        docs = [
            SimpleNamespace(id=str(i), page_content=s, metadata={"source": "x"})
            for i, s in enumerate(["move-date", "move_date", "move＿date", "Move Date"])
        ]
        plan = from_documents(
            docs, {"words": ["move date"], "field": ["move_date"]}, k=2, max_swaps=1
        )
        self.assertEqual(
            [c["facets"] for c in plan["candidates"]],
            [["words"], ["field"], ["field"], ["words"]],
        )

    def test_demonstration_frontier(self):
        fixture = deepcopy(self.spec)
        result = rerank(self.spec)
        self.assertEqual(self.spec, fixture)
        self.assertEqual(result["selected"], ["memo-a", "booking", "signoff"])
        self.assertEqual(result["swaps"], 2)
        self.assertEqual(result["displaced"], ["memo-b"])
        self.assertEqual([r["swaps"] for r in result["frontier"]], [0, 1, 2])
        self.assertEqual(result["frontier"][1]["selected"], ["memo-a", "memo-b", "signoff"])
        self.assertEqual(len(result["after"]["sources"]), 3)
        self.assertEqual(len(result["after"]["covered"]), 3)

    def test_first_hit_is_pinned(self):
        result = rerank({**self.spec, "k": 1, "max_swaps": 32})
        self.assertEqual(result["selected"], ["memo-a"])
        self.assertEqual(result["missing"]["within_window"], ["approval"])
        self.assertEqual(result["explored"], 1)

    def test_no_swap_and_partial_shortlist(self):
        result = rerank({**self.spec, "max_swaps": 0})
        self.assertEqual(result["selected"], result["original"])
        self.assertEqual(result["missing"]["below_window"], ["approval"])
        self.assertEqual(result["promotions"], [])
        small = rerank({**self.spec, "k": 64})
        self.assertEqual(small["unfilled"], 59)
        empty = rerank({**self.spec, "candidates": []})
        self.assertEqual(empty["unfilled"], 3)
        self.assertEqual(empty["selected"], [])
        self.assertEqual(empty["missing"]["absent"], sorted(self.spec["facets"]))

    def test_protect_original_facets_even_if_more_can_replace_them(self):
        raw = dict(
            k=2,
            max_swaps=5,
            facets=list("abcd"),
            candidates=[
                item("1", "first", "a"),
                item("2", "first", "b"),
                item("3", "second", "c", "d"),
            ],
        )
        result = rerank(raw)
        self.assertEqual(result["selected"], ["1", "2"])
        self.assertEqual(result["missing"]["within_window"], ["c", "d"])

    def test_protect_match_source_count(self):
        raw = dict(
            k=2,
            max_swaps=5,
            facets=["x", "y"],
            candidates=[
                item("a", "first", "x"),
                item("b", "other", "x"),
                item("c", "first", "x", "y"),
            ],
        )
        result = rerank(raw)
        self.assertEqual(result["selected"], ["a", "b"])
        self.assertEqual(result["missing"]["within_window"], ["y"])

    def test_unmatched_source_cannot_buy_diversity(self):
        raw = dict(
            k=2,
            max_swaps=5,
            facets=["x"],
            candidates=[
                item("a", "first", "x"),
                item("b", "first", "x"),
                item("c", "other"),
            ],
        )
        self.assertEqual(rerank(raw)["selected"], ["a", "b"])
        raw["facets"] = []
        for row in raw["candidates"]:
            row["facets"] = []
        self.assertEqual(rerank(raw)["selected"], ["a", "c"])

    def test_one_swap_cannot_replace_the_second_and_third_at_once(self):
        raw = dict(
            k=3,
            max_swaps=1,
            facets=list("abc"),
            candidates=[
                item("a", "first", "a"),
                item("b", "first", "a"),
                item("c", "second", "b"),
                item("d", "third", "c"),
            ],
        )
        self.assertEqual(rerank(raw)["selected"], ["a", "b", "c"])
        self.assertEqual(rerank({**raw, "max_swaps": 2})["selected"], ["a", "c", "d"])

    def test_phrase_adapter_handles_case_punctuation_and_word_boundaries(self):
        aliases = dict(move=["desk move", "relocation"], yes=["ok"], note=["note"])
        documents = [
            SimpleNamespace(
                id="d",
                page_content="Private desk—ＭＯＶＥ, NOTED. Ok!",
                metadata={"parent": "p", "secret": "personal"},
            )
        ]
        spec = from_documents(documents, aliases, k=1, max_swaps=2, source_key="parent")
        self.assertEqual(spec["candidates"], [item("d", "p", "move", "yes")])
        self.assertNotIn("Private", json.dumps(spec))
        self.assertNotIn("personal", json.dumps(spec))
        with self.assertRaises(ValueError):
            from_documents(documents, aliases, k=1, max_swaps=2)
        with self.assertRaises(ValueError):
            from_documents(documents * 2, aliases, k=1, max_swaps=2, source_key="parent")
        for bad in ({1: ["a"]}, {"a": []}, {"a": ["!?"]}, {"a": "hello"}):
            with self.assertRaises(ValueError):
                from_documents([], bad, k=1, max_swaps=2)

    def test_input_errors(self):
        for change in [
            {"k": False},
            {"k": 0},
            {"k": 65},
            {"max_swaps": 33},
            {"max_swaps": -1},
            {"max_swaps": 1.0},
            {"facets": ["date", "date"]},
            {"candidates": {}},
            {"extra": 1},
            {"candidates": [item("x", "s", "typo")]},
            {"candidates": [item("x", "s", "date", "date")]},
            {"candidates": [item("a", "s"), item("a", "t")]},
            {"candidates": [item("a", "")]},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                rerank({**self.spec, **change})

    def test_cli_codes_and_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "query"

            def run(*extra):
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    return main([str(path), *extra])

            self.assertEqual(run(), 2)
            path.write_text(json.dumps(self.spec))
            self.assertEqual(run("--require-coverage"), 0)
            path.write_text(json.dumps({**self.spec, "max_swaps": 0}))
            self.assertEqual(run(), 0)
            self.assertEqual(run("--require-coverage"), 1)
            path.write_text(json.dumps(self.spec).replace('"id":', '"id":"x","id":'))
            self.assertEqual(run(), 2)

    def test_all_small_random_subsets_and_movements(self):
        rng = random.Random(704)
        for _ in range(500):
            n = rng.randint(0, 10)
            k = rng.randint(1, 6)
            budget = rng.randint(0, 8)
            requested = list("abcd")[: rng.randint(0, 4)]
            candidates = [
                item(
                    str(i),
                    rng.choice("XYZ"),
                    *[t for t in requested if rng.randrange(3) == 0],
                )
                for i in range(n)
            ]
            spec = dict(k=k, max_swaps=budget, facets=requested, candidates=candidates)
            result = rerank(spec)
            size = min(k, n)
            base = candidates[:size]
            labels = {f for row in base for f in row["facets"]}
            sources = {row["source"] for row in base if row["facets"] or not requested}
            checks = []
            eligible = 0
            for ranks in itertools.combinations(range(n), size):
                if ranks and ranks[0]:
                    continue
                # Count crossed unselected pairs directly.
                cost = sum(i not in ranks for j in ranks for i in range(j))
                if cost > budget:
                    continue
                eligible += 1
                facets = {f for i in ranks for f in candidates[i]["facets"]}
                distinct = {
                    candidates[i]["source"]
                    for i in ranks
                    if candidates[i]["facets"] or not requested
                }
                if facets >= labels and len(distinct) >= len(sources):
                    checks.append((-len(facets), -len(distinct), cost, ranks))
            optimum = min(checks)
            self.assertEqual(result["selected"], list(map(str, optimum[-1])))
            self.assertEqual(result["swaps"], optimum[-2])
            self.assertEqual(result["explored"], eligible)
            for limit in range(budget + 1):
                expected = min(x for x in checks if x[2] <= limit)
                offered = [p for p in result["frontier"] if p["swaps"] <= limit][-1]
                self.assertEqual(offered["selected"], list(map(str, expected[-1])))
            ids = [r["id"] for r in candidates]
            for step in result["promotions"]:
                record = ids.pop(step["from"] - 1)
                self.assertEqual(record, step["id"])
                ids.insert(step["to"] - 1, record)
            self.assertEqual(ids[:k], result["selected"])


if __name__ == "__main__":
    unittest.main()
