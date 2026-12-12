import contextlib
import copy
import io
import json
import random
import tempfile
import unittest
from pathlib import Path

from indexfront import audit, main, qdrant_probe


def write(seq=1, time=0, op="upsert", ns="n", doc="a"):
    return dict(namespace=ns, at_ms=time, id=doc, seq=seq, op=op)


def probe(time, seq, kind="fetch", ns="n", doc="a", **extras):
    return dict(
        namespace=ns,
        at_ms=time,
        kind=kind,
        ids=[doc],
        seen=[] if seq == "absent" else [dict(id=doc, seq=seq)],
        **extras,
    )


def trace(*probes, writes=None):
    return dict(
        until_ms=100, writes=[write()] if writes is None else writes, probes=list(probes)
    )


def result(*probes, writes=None):
    return audit(trace(*probes, writes=writes))["revisions"][-1]


class IndexfrontTests(unittest.TestCase):
    def test_qdrant_spelling_must_not_hide_deleted_return(self):
        doc = "F47AC10B-58CC-4372-A567-0E02B2C3D479"
        empty = qdrant_probe("n", 2, "fetch", [doc], [])
        stale = qdrant_probe("n", 3, "topk", [doc], {"points": [{"id": doc.lower()}]})
        report = result(empty, stale, writes=[write(time=1, op="delete", doc=doc)])
        self.assertEqual(report["decision"], "mismatch")
        self.assertEqual(report["observations"][-1]["verdict"], "deleted_returned")
        self.assertEqual(stale["seen"], [{"id": doc, "seq": None}])
        for alias in (
            doc.lower(),
            doc.replace("-", ""),
            "urn:uuid:" + doc.lower(),
            "{" + doc + "}",
        ):
            direct = qdrant_probe("n", 2, "fetch", [doc], [{"id": alias}])
            self.assertEqual(direct["seen"][0]["id"], doc)

    def test_qdrant_rejects_alias_duplicates(self):
        key = "F47AC10B-58CC-4372-A567-0E02B2C3D479"
        with self.assertRaises(ValueError):
            qdrant_probe("n", 3, "fetch", [key, key.lower()], [])
        with self.assertRaises(ValueError):
            qdrant_probe(
                "n",
                3,
                "topk",
                [key],
                {"points": [{"id": key}, {"id": key.replace("-", "")}]},
            )

    def test_generic_ids_keep_original_case(self):
        doc = "F47AC10B-58CC-4372-A567-0E02B2C3D479"
        data = trace(
            probe(2, 1, doc=doc), writes=[write(doc=doc), write(2, doc=doc.lower())]
        )
        self.assertEqual(
            audit(data)["next_fetch"], [dict(namespace="n", ids=[doc.lower()])]
        )
        self.assertEqual(
            qdrant_probe("n", 2, "topk", ["A"], {"points": [{"id": "a"}]})["seen"], []
        )

    def test_demo(self):
        data = json.loads(Path(__file__).with_name("example.json").read_text())
        row = audit(data)
        self.assertEqual(row["next_fetch"], [dict(namespace="notes", ids=["a", "d"])])
        self.assertEqual(row["summary"]["mismatches_after_checkpoint"], 1)
        self.assertEqual(row["summary"]["mismatches_before_checkpoint"], 2)
        self.assertEqual(row["summary"]["confirmed"], 2)
        self.assertEqual(
            row["revisions"][2]["fetch"],
            dict(
                status="regressed",
                first_match_ms=30,
                last_mismatch_before_match_ms=10,
                censored_after_ms=None,
                regressions=1,
            ),
        )

    def test_omission_never_proves_presence_or_absence(self):
        for op in ("delete", "upsert"):
            current = result(probe(70, "absent", "topk"), writes=[write(op=op)])
            self.assertEqual(current["decision"], "unverified")
            self.assertEqual(current["observations"][0]["verdict"], "not_ranked")
            self.assertEqual(current["fetch"]["status"], "unobserved")
        self.assertEqual(result(probe(10, 1, "topk"))["decision"], "unverified")
        self.assertEqual(
            result(probe(10, 1), probe(20, "absent", "topk"))["decision"], "confirmed"
        )
        self.assertEqual(
            result(probe(1, "absent"), probe(2, 1, "topk"))["decision"], "mismatch"
        )

    def test_delete_can_reappear_and_clear(self):
        logs = [probe(30, "absent"), probe(40, None, "topk")]
        writes = [write(), write(2, 20, "delete")]
        self.assertEqual(result(*logs, writes=writes)["decision"], "mismatch")
        self.assertEqual(
            result(*logs, probe(50, "absent"), writes=writes)["decision"], "confirmed"
        )
        self.assertEqual(
            result(probe(30, None), writes=writes)["observations"][0]["verdict"],
            "deleted_returned",
        )

    def test_clock_ties_and_late_delivery(self):
        writes = [write(3, 5), write(), write(2, 5, "delete")]
        timeline = trace(probe(6, 1), probe(0, 1), probe(5, 3), writes=writes)
        history = copy.deepcopy(timeline)
        a = audit(timeline)
        self.assertEqual(history, timeline)
        self.assertEqual([len(v["observations"]) for v in a["revisions"]], [1, 0, 2])
        self.assertEqual(a["revisions"][2]["fetch"]["first_match_ms"], 0)
        self.assertEqual(a["summary"]["fetch_regressions"], 1)
        self.assertEqual(a["summary"]["mismatch"], 1)
        self.assertEqual(result(probe(9, 1), probe(9, 2, "topk"))["decision"], "mismatch")

    def test_updated_after_confirmation_needs_new_probe(self):
        data = trace(probe(1, 1), writes=[write(), write(2, 2)])
        self.assertEqual(audit(data)["summary"]["unverified"], 1)
        self.assertEqual(result(probe(5, 1), probe(6, None))["decision"], "unverified")

    def test_censored_measured_at_negative_probe(self):
        row = result(
            probe(19, "absent"),
            probe(30, "absent", "topk"),
            probe(50, None),
            writes=[write(2, 7)],
        )
        self.assertIsNone(row["fetch"]["first_match_ms"])
        self.assertEqual(row["fetch"]["censored_after_ms"], 12)
        self.assertEqual(row["fetch"]["status"], "censored")
        self.assertEqual(result()["fetch"]["status"], "unobserved")

    def test_checkpoint_is_per_observation(self):
        data = trace(
            probe(1, "absent", through_seq=0),
            probe(2, 4, through_seq=1),
            probe(3, "absent"),
        )
        summary = audit(data)["summary"]
        self.assertEqual(summary["observations"]["ahead"], 1)
        for stage in ("after_checkpoint", "before_checkpoint", "without_checkpoint"):
            self.assertEqual(summary["mismatches_" + stage], 1)
        self.assertEqual(summary["mismatch"], 1)

    def test_repeated_regressions(self):
        data = trace(
            *(probe(i, seq) for i, seq in enumerate([1, None, "absent", "absent", 1, 2, 1]))
        )
        summary = audit(data)["summary"]
        self.assertEqual(summary["fetch_regressions"], 2)
        self.assertEqual(summary["confirmed"], 1)

    def test_namespaces_and_freshness_limit(self):
        data = trace(probe(90, 1), probe(95, 1, ns="b"), writes=[write(), write(ns="b")])
        self.assertEqual(
            audit(data, max_age_ms=5)["next_fetch"], [dict(namespace="n", ids=["a"])]
        )
        self.assertEqual(audit(data, max_age_ms=10)["summary"]["expired_check"], 0)

    def test_qdrant_projection_and_disjoint_hits(self):
        doc = {
            "id": 7,
            "payload": {"source_seq": 4, "secret": "sensitive"},
            "vector": [0.1],
            "version": 99,
        }
        point = qdrant_probe(
            "n", 5, "fetch", [7, 8], dict(status="ok", result=[doc]), through_seq=6
        )
        self.assertEqual(point["seen"], [dict(id="7", seq=4)])
        self.assertNotIn("secret", json.dumps(point))
        self.assertEqual(qdrant_probe("n", 5, "topk", [8], {"points": [doc]})["seen"], [])
        self.assertEqual(
            qdrant_probe("n", 5, "fetch", [7], [dict(id=7, version=9)])["seen"],
            [dict(id="7", seq=None)],
        )
        self.assertEqual(
            audit(trace(point, writes=[write(4, doc="7"), write(6, op="delete", doc="8")]))[
                "summary"
            ]["confirmed"],
            2,
        )

    def test_malformed_response_never_certifies_a_deletion(self):
        for response in (
            None,
            {},
            dict(status="error", result=[]),
            dict(result=[]),
            dict(status="ok"),
            {"points": []},
            [dict(id=7, score=0.5)],
            [dict(id=8)],
            [dict(id=7), dict(id=7)],
            [dict(id=7, payload={"source_seq": True})],
            [dict(id=7, payload=[])],
            [None],
        ):
            with self.subTest(response=response), self.assertRaises(ValueError):
                qdrant_probe("n", 50, "fetch", [7], response)
        with self.assertRaises(ValueError):
            qdrant_probe("n", 5, "fetch", [7, "7"], [])
        with self.assertRaises(ValueError):
            qdrant_probe("n", 5, "topk", [7], [])

    def test_validation(self):
        cases = [
            trace(writes=[]),
            trace(writes=[write(), write()]),
            trace(writes=[write(0)]),
            trace(writes=[write(1, 5), write(2, 4)]),
            trace(writes=[write(1, 101)]),
            trace(probe(0, 1), writes=[write(1, 2)]),
            trace(probe(2, 1, ns="other")),
            trace(probe(1, True)),
            trace(probe(1, 0)),
            trace(probe(101, 1)),
            trace(probe(2, 1, "error")),
            trace(probe(1, 1), probe(1, 1)),
            trace(probe(0, 1, through_seq=-1)),
            trace(dict(probe(1, 1), ids=["a", "a"])),
            trace(dict(probe(1, 1), seen=[dict(id="b", seq=1)])),
            trace(dict(probe(1, 1), seen=[dict(id="a", seq=1)] * 2)),
            trace(dict(probe(1, 1), seen=[dict(id="a")])),
            trace(probe(1, 1, extra=1)),
        ]
        for data in cases:
            with self.subTest(data=data), self.assertRaises(ValueError):
                audit(data)
        for value in (False, -1, 1.5):
            with self.assertRaises(ValueError):
                audit(trace(), max_age_ms=value)

    def test_random_replay_against_scan(self):
        rng = random.Random(5409)
        for _ in range(180):
            writes = [
                write(
                    i + 1, i // 2, rng.choice(["delete", "upsert"]), "n", rng.choice("abc")
                )
                for i in range(24)
            ]
            probes = []
            expected = {}
            memberships = {}
            for t in range(30):
                for doc in "abc":
                    valid = [w for w in writes if w["id"] == doc and w["at_ms"] <= t]
                    if not valid or not rng.randrange(4):
                        continue
                    w = valid[-1]
                    value = rng.choice(["absent", None, 1, w["seq"], 31])
                    p = probe(t, value, doc=doc)
                    probes.append(p)
                    memberships[(doc, t)] = w["seq"]
                    expected[(doc, w["seq"])] = (
                        "confirmed"
                        if (value == "absent" if w["op"] == "delete" else value == w["seq"])
                        else "mismatch"
                        if value is not None
                        or w["op"] == "delete"
                        or expected.get((doc, w["seq"])) == "mismatch"
                        else "unverified"
                    )
            rng.shuffle(writes)
            rng.shuffle(probes)
            raw = trace(*probes, writes=writes)
            out = audit(raw)
            for row in out["revisions"]:
                if row["decision"] != "superseded":
                    self.assertEqual(
                        row["decision"], expected.get((row["id"], row["seq"]), "unverified")
                    )
                for sample in row["observations"]:
                    self.assertEqual(memberships[(row["id"], sample["at_ms"])], row["seq"])
            raw["probes"].reverse()
            self.assertEqual(out, audit(raw))

    def test_cli_privacy_error_and_gate(self):
        with (
            tempfile.TemporaryDirectory() as td,
            contextlib.redirect_stdout(io.StringIO()) as buf,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            path = Path(td) / "input.json"
            path.write_text(json.dumps(trace(writes=[write(doc="private-id")])))
            self.assertEqual(main([str(path), "--summary", "--require-confirmed"]), 1)
            self.assertNotIn("private-id", buf.getvalue())
            path.write_text(json.dumps(trace(probe(0, 1))))
            self.assertEqual(main([str(path), "--require-confirmed"]), 0)
            valid = json.dumps(trace(probe(0, 1)))
            for bad in (
                valid.replace('"seq": 1', '"seq": 1, "seq": 2'),
                valid.replace('"seq": 1', '"seq": 2, "seq": 1'),
                "[]",
                "{",
            ):
                path.write_text(bad)
                with self.assertRaises(SystemExit) as e:
                    main([str(path)])
                self.assertEqual(e.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
