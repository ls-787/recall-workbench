import contextlib
import io
import itertools
import json
import random
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from spanmerge import from_documents, main, pack


def request(source, parts, order=False):
    snap = dict(source="history", revision="1")
    chunks = [
        dict(snap, text=text, id=str(i), **({"order": i} if order else {}))
        for i, text in enumerate(parts)
    ]
    return dict(sources=[dict(snap, text=source)], chunks=chunks)


class Packed(unittest.TestCase):
    def test_demo(self):
        req = json.loads(Path("example.json").read_text())
        r = pack(req, include_text=True)
        self.assertEqual(r["summary"]["saved_chars"], 10)
        self.assertEqual(r["blocks"][0]["ids"], ["opening", "old"])
        self.assertEqual(r["citations"]["old"]["status"], "repaired")
        self.assertEqual(r["citations"]["pending"]["reason"], "no_snapshot")
        self.assertEqual(r["pairs"][0]["ids"], ["new", "old"])
        self.assertFalse(r["pairs"][0]["same_snapshot"])
        self.assertIn("B-17", r["blocks"][0]["text"])
        self.assertIn("B-19", r["blocks"][1]["text"])
        self.assertNotIn("B-17", json.dumps(pack(req)))

    def test_no_materialization_unless_explicit(self):
        with self.assertRaises(ValueError):
            pack(request("a", ["a"]), include_text="no")

    def test_same_text_different_source(self):
        req = request("memo", ["memo", "memo"])
        req["chunks"][0]["source"] = "copy"
        req["sources"].append(dict(source="copy", text="memo", revision="1"))
        report = pack(req)
        self.assertEqual(report["summary"]["saved_chars"], 0)
        self.assertEqual(report["pairs"][0]["kind"], "identical")

    def test_overlapping_occurrences(self):
        r = request("aaaa", ["aa", "aa", "aa"], True)
        r["chunks"].reverse()
        for row in r["chunks"]:
            row["start"] = 0
        result = pack(r)
        self.assertEqual([c["start"] for c in result["citations"].values()], [2, 1, 0])
        self.assertEqual(result["summary"]["repaired_offsets"], 2)

    def test_repeated_is_ambiguous_even_with_valid_hint(self):
        req = request("echo echo", ["echo"])
        req["chunks"][0]["start"] = 0
        r = pack(req)
        self.assertEqual(r["citations"]["0"]["reason"], "ambiguous")
        self.assertIsNone(r["blocks"][0]["start"])

    def test_some_positions_forced_others_ambiguous(self):
        req = request("aaba", ["a", "b", "a"], True)
        row = pack(req)["citations"]
        self.assertEqual([x["start"] for x in row.values()], [None, 2, 3])

    def test_no_valid_order(self):
        req = request("abc", ["c", "a"], True)
        self.assertEqual(pack(req)["citations"]["0"]["reason"], "inconsistent_order")
        req["chunks"][1]["text"] = "unknown"
        self.assertEqual(pack(req)["citations"]["1"]["reason"], "no_match")
        self.assertEqual(pack(req)["summary"]["unresolved"], 2)

    def test_no_gaps_and_no_private_separators(self):
        r = pack(request("aoSECRETpqr", ["pq", "a", "r", "o"]), include_text=True)
        self.assertEqual([b["text"] for b in r["blocks"]], ["pqr", "ao"])
        self.assertNotIn("SECRET", json.dumps(r))

    def test_nesting_without_order(self):
        r = pack(request("01234567", ["234", "01234567", "45", "45"]), include_text=True)
        self.assertEqual(r["summary"]["packed_chars"], 8)
        self.assertEqual(r["citations"]["1"]["right"], 8)
        self.assertEqual(len(r["citations"]), 4)

    def test_short_and_unicode(self):
        r = pack(request("é É e\u0301  ", ["é", "É", "e\u0301", " "]), include_text=True)
        self.assertEqual(len(r["pairs"]), 3)
        self.assertEqual(r["blocks"][2]["chars"], 2)
        self.assertEqual(r["summary"]["unresolved"], 1)

    def test_threshold_is_inclusive_with_decimal_input(self):
        raw = json.dumps(dict(request("ab", ["a", "ab"]), threshold=0.5, width=1))
        for token, count in [("0.5", 1), ("0.500000000000000001", 0)]:
            with (
                patch("sys.stdin", io.StringIO(raw.replace("0.5", token))),
                contextlib.redirect_stdout(io.StringIO()) as f,
            ):
                self.assertEqual(main(["-"]), 0)
                self.assertEqual(len(json.loads(f.getvalue())["pairs"]), count)

    def test_empty_and_missing_source(self):
        self.assertEqual(pack({"chunks": []})["blocks"], [])
        req = request("alpha", ["alpha", "alpha"])
        req.pop("sources")
        r = pack(req)
        self.assertEqual(r["summary"]["unresolved"], 2)
        self.assertEqual(len(r["pairs"]), 1)

    def test_boundaries(self):
        for override in [
            dict(threshold=float("nan")),
            dict(threshold=0),
            dict(width=True),
            dict(width=33),
            dict(unknown=True),
        ]:
            with self.assertRaises(ValueError):
                pack(dict(request("a", ["a"]), **override))
        for bad in [
            dict(id=""),
            dict(start=-2),
            dict(revision=None),
            dict(order=False),
            dict(text=""),
            dict(text=1),
            dict(extra=True),
        ]:
            req = request("abc", ["abc"])
            req["chunks"][0].update(bad)
            with self.assertRaises(ValueError):
                pack(req)

    def test_invalid_duplicate_metadata(self):
        for field in ["sources", "chunks"]:
            req = request("abc", ["a"])
            req[field] *= 2
            with self.assertRaises(ValueError):
                pack(req)
        req = request("aa", ["a", "a"], True)
        req["chunks"][1]["order"] = 0
        with self.assertRaises(ValueError):
            pack(req)
        req["chunks"][1].pop("order")
        with self.assertRaises(ValueError):
            pack(req)

    def test_budget_failures_no_partial_results(self):
        with self.assertRaisesRegex(ValueError, "occurrence limit"):
            pack(request("abcabc", ["abc"]), occurrence_limit=1)
        with self.assertRaisesRegex(ValueError, "candidate limit"):
            pack(request("x", ["x"] * 5), candidate_limit=3)

    def test_langchain_adapter(self):
        doc = dict(
            metadata=dict(source="s", revision="a", order=2, start_index=-1),
            id="a",
            page_content="entry",
        )
        self.assertEqual(from_documents([doc]), from_documents([SimpleNamespace(**doc)]))
        self.assertEqual(from_documents([doc])[0]["start"], -1)
        doc["metadata"]["chunk_id"] = "override"
        self.assertEqual(from_documents([doc])[0]["id"], "override")
        with self.assertRaises(ValueError):
            from_documents([{"metadata": {}}])

    def test_placements_match_enumeration(self):
        g = random.Random(718)
        for _ in range(350):
            s = "".join(g.choices("abc", k=g.randint(2, 9)))
            parts = [g.choice(["a", "b", "c", "ab", "aa"]) for _ in range(g.randint(1, 5))]
            possibilities = [
                p
                for p in itertools.combinations(range(len(s)), len(parts))
                if all(s.startswith(item, i) for item, i in zip(parts, p))
            ]
            report = pack(request(s, parts, True))
            for i, c in enumerate(report["citations"].values()):
                values = {v[i] for v in possibilities}
                self.assertEqual(
                    c["start"], next(iter(values)) if len(values) == 1 else None
                )

    def test_prefix_matches_exhaustive_jaccard(self):
        g = random.Random(278)
        for _ in range(100):
            parts = ["".join(g.choices("abcd", k=g.randint(1, 13))) for _ in range(15)]
            w = g.randint(1, 4)
            limit = g.choice([1, 2, 3, 4])
            grams = [{s[i : i + w] for i in range(max(1, len(s) - w + 1))} for s in parts]
            wanted = {
                (str(i), str(j))
                for i, j in itertools.combinations(range(15), 2)
                if 4 * len(grams[i] & grams[j]) >= limit * len(grams[i] | grams[j])
            }
            r = pack(dict(request("", parts), threshold=limit / 4, width=w))
            self.assertEqual(wanted, {tuple(p["ids"]) for p in r["pairs"]})

    def test_random_interval_union_and_recovery(self):
        g = random.Random(426)
        s = "".join(chr(0x4E00 + i) for i in range(60))
        for _ in range(80):
            edges = [sorted(g.sample(range(len(s) + 1), 2)) for _ in range(15)]
            original = [s[a:b] for a, b in edges]
            req = request(s, original)
            r = pack(req, include_text=True)
            self.assertEqual(r["summary"]["packed_chars"], len(set("".join(original))))
            for i, part in enumerate(original):
                c = r["citations"][str(i)]
                self.assertEqual(
                    r["blocks"][c["block"]]["text"][c["left"] : c["right"]], part
                )

    def test_cli(self):
        with contextlib.redirect_stdout(io.StringIO()) as f:
            self.assertEqual(main(["example.json", "--check"]), 1)
            self.assertNotIn("B-17", f.getvalue())
        with contextlib.redirect_stderr(io.StringIO()):
            for raw in ['{"chunks":[],"chunks":[42]}', "[]", '{"chunks":["x"]}']:
                with patch("sys.stdin", io.StringIO(raw)):
                    self.assertEqual(main(["-"]), 2)
