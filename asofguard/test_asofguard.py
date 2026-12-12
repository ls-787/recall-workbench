import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path

from asofguard import audit, longmemeval, main, trec

HERE = Path(__file__).resolve().parent


def stamp(h):
    return f"2025-01-01T{h:02d}:00:00Z"


def record(event=1, known=1, *parents):
    return dict(
        event_at=stamp(event) if event is not None else None,
        known_at=stamp(known) if known is not None else None,
        sources=list(parents),
    )


def case(docs, ranked, *, k=2, as_of=None, **extra):
    return dict(
        k=k,
        documents=docs,
        queries=[dict(id="q", as_of=as_of or stamp(4), ranked=ranked, **extra)],
    )


class AuditTests(unittest.TestCase):
    def test_reference_and_inline_run(self):
        data = json.loads((HERE / "example.json").read_text())
        saved = deepcopy(data)
        report = audit(data)
        self.assertEqual(data, saved)
        self.assertEqual(report["summary"]["metrics"]["refilled"]["mrr"], 0.75)
        self.assertEqual(report["summary"]["blocked_at_k"], 2)
        self.assertEqual(report["summary"]["unknown_at_k"], 1)
        first, noon, other = report["queries"]
        self.assertEqual(first["depth_for_k"], 4)
        self.assertEqual(first["refilled_from"], [3, 4])
        self.assertEqual(
            first["flags"][0]["witnesses"][0]["path"], ["digest", "card", "correction"]
        )
        self.assertEqual(first["flags"][1]["witnesses"][0]["field"], "known_at")
        self.assertFalse(noon["flags"])
        self.assertIsNone(other["first_hit"])
        self.assertIsNone(other["depth_for_k"])
        run = trec((HERE / "example.trec").read_text().splitlines())
        with self.assertRaises(ValueError):
            audit(data, run=run)
        for q in data["queries"]:
            del q["ranked"]
        self.assertEqual(audit(data, run=run), report)
        for bad in (dict(run, extra=[]), {}):
            with self.assertRaises(ValueError):
                audit(data, run=bad)

    def test_no_rank_compression_in_retained(self):
        data = case({"a": record(5, 6), "b": record()}, ["a", "b", "b"], relevant=["b"])
        result = audit(data)["queries"][0]
        self.assertEqual(result["first_hit"], {"observed": 2, "retained": 2, "refilled": 1})
        self.assertEqual(result["refilled_from"], [2, 3])
        self.assertEqual(audit(data, k=3)["queries"][0]["repeats_at_k"], 1)

    def test_empty_and_unretrieved_positive(self):
        out = audit(case({}, [], relevant=["missing"]))
        self.assertEqual(out["summary"]["flagged_queries"], 1)
        self.assertEqual(out["summary"]["queries_with_flagged_labels"], 1)
        self.assertEqual(out["summary"]["blocked_at_k"], 0)
        self.assertEqual(out["summary"]["metrics"]["observed"]["mrr"], 0)
        self.assertIsNone(audit(case({}, []))["summary"]["metrics"]["observed"]["mrr"])

    def test_multiple_branches_and_unknowns(self):
        docs = {
            "root": record(1, 1, "a", "b", "absent"),
            "a": record(6, 3),
            "b": record(2, 7),
        }
        q = audit(case(docs, ["root", "absent"]))["queries"][0]
        f = q["flags"][0]
        self.assertEqual(f["status"], "blocked")
        self.assertEqual([w["path"][-1] for w in f["witnesses"]], ["a", "b", "absent"])
        self.assertEqual(q["flags"][1]["status"], "unknown")
        for field in ["event_at", "known_at", "sources"]:
            doc = record()
            del doc[field]
            hit = audit(case({"a": doc}, ["a"]))["queries"][0]["flags"][0]
            self.assertEqual(hit["status"], "unknown")
            self.assertEqual(hit["witnesses"][0]["field"], "missing_" + field)

    def test_clocks_and_ties(self):
        d = case({"a": record(1, 4)}, ["a"], as_of="2025-01-01T12:00:00+08:00")
        self.assertEqual(audit(d)["summary"]["blocked_at_k"], 0)
        self.assertEqual(audit(d, exclusive=True)["summary"]["blocked_at_k"], 1)
        d["documents"]["a"]["known_at"] = "2025-01-01T04:00:00.000001Z"
        self.assertEqual(audit(d)["summary"]["blocked_at_k"], 1)
        d["queries"][0]["as_of"] = "2025-01-01T03:00:00.1-01:00"
        self.assertEqual(audit(d)["summary"]["blocked_at_k"], 0)
        for value in [
            "2025-01-01",
            "2025-01-01T05:00:00",
            "2025-02-30T05:00:00Z",
            "2025-01-01T05:00:00+00:61",
            "2025-01-01T05:00:00-00:00",
            "2025-01-01T05:00:00.0000001Z",
            "2025-01-01T05:00:60Z",
            None,
            4,
        ]:
            d["queries"][0]["as_of"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                audit(d)

    def test_deep_lineage_and_cycle(self):
        docs = {"0": record(8, 8)}
        for n in range(1, 3001):
            docs[str(n)] = record(1, 1, str(n - 1))
        d = case(docs, ["3000"])
        self.assertEqual(
            len(audit(d)["queries"][0]["flags"][0]["witnesses"][0]["path"]), 3001
        )
        docs["0"]["sources"] = ["3000"]
        with self.assertRaisesRegex(ValueError, "cycle"):
            audit(d)

    def test_bad_inputs(self):
        d = case({}, [])
        for item in [
            dict(d, queries=[]),
            dict(d, queries=d["queries"] * 2),
            dict(d, unknown=True),
            dict(d, k=True),
            dict(d, k=0),
            dict(d, k=2.1),
            case({"a": record(1, 2, "b", "b")}, []),
            case({}, [""]),
            case({"a": {"source": []}}, []),
            case({}, [], relevant=[]),
            case({}, [], relevant=["a", "a"]),
            case({}, [], mistake=0),
        ]:
            with self.subTest(item=item), self.assertRaises(ValueError):
                audit(item)

    def test_external_run_rejects_ambiguous_order(self):
        for lines in [
            ["q Q0 a 1 nan t"],
            ["q Q0 a 2 4 t"],
            ["q Q0 a 0 4 t"],
            ["q 1"],
            ["q Q0 a 1 4 t", "q Q0 b 1 3 t"],
            ["q Q0 a 1 4 t", "r Q0 a 1 4 z"],
        ]:
            with self.assertRaises(ValueError):
                trec(lines)

    def test_longmemeval_positional_ids_and_no_clock_guess(self):
        row = dict(
            question_id="p",
            haystack_session_ids=["x", "x"],
            haystack_dates=["2025/01/01 (Wed) 01:00", "2025/01/01 (Wed) 09:00"],
            question_date="2025/01/01 (Wed) 03:00",
            answer_session_ids=["x"],
        )
        default = audit(longmemeval(row, [1, 0], 2))
        self.assertEqual(default["summary"]["unknown_at_k"], 1)
        self.assertEqual(default["summary"]["blocked_at_k"], 1)
        assumed = audit(longmemeval(row, [1, 0], 2, assume_immediate=True))
        self.assertEqual(
            assumed["queries"][0]["first_hit"], dict(observed=1, retained=2, refilled=1)
        )
        row["question_id"] = "p_abs"
        self.assertEqual(audit(longmemeval(row, [1], 2))["summary"]["judged"], 0)
        for order in [[2], [-1], [True]]:
            with self.assertRaises(ValueError):
                longmemeval(row, order, 1)
        with self.assertRaises(ValueError):
            longmemeval(dict(row, question_date="2025/01/01 (Thu) 03:00"), [], 1)
        with self.assertRaises(ValueError):
            longmemeval(dict(row, haystack_dates=[]), [], 1)

    def test_command_gate_and_private_summary(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(
                main([str(HERE / "example.json"), "--require-clean", "--summary"]), 1
            )
        self.assertNotIn("digest", out.getvalue())
        self.assertEqual(json.loads(out.getvalue())["judged"], 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "case.json"
            path.write_text(json.dumps(case({"a": record()}, ["a"])))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(path), "--require-clean"]), 0)
            for data in ('{"a":{"x":true,"x":false}}', '{"a":{"x":false,"x":true}}', "["):
                path.write_text(data)
                with (
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as raised,
                ):
                    main([str(path)])
                self.assertEqual(raised.exception.code, 2)

    def test_seeded_dags_against_explicit_reachability(self):
        rng = random.Random(107)
        for _ in range(300):
            docs = {}
            for i in range(rng.randint(1, 20)):
                parents = rng.sample(list(docs), rng.randint(0, min(3, i)))
                if rng.random() < 0.05:
                    parents.append("absent")
                docs[str(i)] = record(
                    rng.randint(0, 5), rng.choice([1, 2, 3, 4, 5, None]), *parents
                )
            ranking = rng.choices(list(docs), k=rng.randint(0, 18))
            labels = rng.sample(list(docs), rng.randint(1, len(docs)))
            k = rng.randint(1, 10)
            strict = bool(rng.getrandbits(1))
            row = audit(case(docs, ranking, k=k, relevant=labels), exclusive=strict)[
                "queries"
            ][0]
            valid = []
            expected_flags = []
            for rank, doc in enumerate(ranking, 1):
                todo = [doc]
                seen = set()
                while todo:
                    part = todo.pop()
                    if part not in seen:
                        seen.add(part)
                        todo.extend(docs.get(part, {}).get("sources", []))
                times = [
                    docs.get(a, {}).get(key)
                    for a in seen
                    for key in ("event_at", "known_at")
                ]
                blocked = any(
                    t and (t > stamp(4) or (strict and t == stamp(4))) for t in times
                )
                if not blocked and None not in times:
                    valid.append(rank)
                elif rank <= k:
                    expected_flags.append((rank, "blocked" if blocked else "unknown"))
            self.assertEqual(
                [(f["rank"], f["status"]) for f in row["flags"]], expected_flags
            )
            self.assertEqual(row["refilled_from"], valid[:k])
            self.assertEqual(row["depth_for_k"], valid[k - 1] if len(valid) >= k else None)
            selected = [i for i in valid if i <= k and ranking[i - 1] in labels]
            self.assertEqual(row["first_hit"]["retained"], min(selected, default=None))
            projected = [j for j, i in enumerate(valid[:k], 1) if ranking[i - 1] in labels]
            self.assertEqual(row["first_hit"]["refilled"], min(projected, default=None))


if __name__ == "__main__":
    unittest.main()
