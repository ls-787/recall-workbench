import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path

from changerecall import longmemeval_update, main, replay

HERE = Path(__file__).resolve().parent


def example(name="example.json"):
    return json.loads((HERE / name).read_text(encoding="utf8"))


def case(ranks, *, current=None, initial=None, **options):
    return dict(
        k=2,
        streams=[
            dict(
                id="s",
                initial=["old"] if initial is None else initial,
                changes=[
                    dict(id="c", at=10, current=["new"] if current is None else current)
                ],
                probes=[
                    dict(id="p" + str(i), at=10 + i, ranked=order)
                    for i, order in enumerate(ranks)
                ],
            )
        ],
        **options,
    )


class EpisodeTests(unittest.TestCase):
    def test_close_scores_cannot_certify_obsolete_leader(self):
        data = case([[]], confirm=1)
        data["k"] = 1
        data["streams"][0]["probes"] = [dict(id="p", at=11)]
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            scores = Path(tmp) / "scores.json"
            manifest.write_text(json.dumps(data))
            scores.write_text('{"p":{"new":18014398509481986.1,"old":18014398509481987}}')
            with redirect_stdout(io.StringIO()) as buf:
                code = main([str(manifest), "--scores", str(scores), "--require-stable"])
                self.assertEqual(code, 1)
                self.assertEqual(
                    json.loads(buf.getvalue())["summary"]["states"], {"old_only": 1}
                )
            for token in ["NaN", "Infinity", "-Infinity", "1e999999999999999999999999999"]:
                scores.write_text('{"p":{"new":' + token + "}}")
                with self.assertRaises(SystemExit) as err, redirect_stderr(io.StringIO()):
                    main([str(manifest), "--scores", str(scores)])
                self.assertEqual(err.exception.code, 2)

    def test_demo_replay_and_score_join(self):
        data = example()
        saved = deepcopy(data)
        out = replay(data)
        self.assertEqual(data, saved)
        self.assertEqual(
            out,
            replay(example("example-manifest.json"), scores=example("example-scores.json")),
        )
        move, cancel, restore = out["episodes"]
        self.assertEqual(move["first_pass"], dict(probe="p2", delay=4))
        self.assertEqual(move["first_confirmation"], dict(probe="p3", delay=6))
        self.assertEqual(move["relapse_probes"], ["p4"])
        self.assertEqual(move["status"], "regressed")
        self.assertEqual(cancel["probes"][0]["at"], 30)
        self.assertEqual(cancel["probes"][0]["witnesses"]["old"]["last_change"], "move")
        self.assertEqual(cancel["status"], "confirmed")
        self.assertEqual(restore["status"], "unobserved")
        self.assertIsNone(restore["last_observed"])
        self.assertEqual(out["summary"]["ever_confirmed"], 2)
        self.assertEqual(out["summary"]["confirmed_at_end"], 1)

    def test_same_distribution_different_ending(self):
        win, loss = ["new", "old"], ["old", "new"]
        delayed = replay(case([loss, loss, win, win]))
        reversal = replay(case([win, loss, loss, win]))
        self.assertEqual(delayed["summary"]["states"], reversal["summary"]["states"])
        self.assertEqual(delayed["episodes"][0]["status"], "confirmed")
        self.assertEqual(reversal["episodes"][0]["status"], "pending")
        self.assertEqual(reversal["episodes"][0]["relapse_probes"], ["p1"])
        self.assertEqual(
            reversal["episodes"][0]["end_streak_start"], dict(probe="p3", delay=3)
        )

    def test_repeated_loss_is_one_relapse_and_recovery(self):
        w, l = ["new"], ["old"]
        data = case([w, w, l, l, w, l, w, w, w])
        result = replay(data)["episodes"][0]
        self.assertEqual(result["relapse_probes"], ["p2", "p5"])
        self.assertEqual(result["end_streak"], 3)
        self.assertEqual(result["first_confirmation"]["delay"], 1)
        self.assertEqual(result["end_streak_start"]["delay"], 6)
        self.assertEqual(result["status"], "confirmed")
        self.assertEqual(replay(data, confirm=4)["episodes"][0]["status"], "pending")

    def test_cutoffs_alternatives_repeats(self):
        d = case(
            [["alias", "old"], ["other", "alias"], ["x", "x", "new"]],
            current=["new", "alias"],
        )
        self.assertEqual(replay(d)["summary"]["passes"], 2)
        self.assertEqual(replay(d, k=1)["summary"]["passes"], 1)
        self.assertEqual(replay(d, policy="clean")["summary"]["passes"], 1)
        self.assertEqual(replay(d, k=3)["summary"]["passes"], 3)
        self.assertEqual(replay(d)["episodes"][0]["probes"][2]["repeats"], 1)

    def test_missing_unrelated_empty_and_stale_are_distinct(self):
        d = case([["old"], ["misc"], [], []], current=[])
        ep = replay(d)["episodes"][0]
        self.assertEqual(
            [p["state"] for p in ep["probes"]],
            ["old_only", "unjudged", "abstained", "abstained"],
        )
        self.assertEqual(ep["first_pass"]["delay"], 2)
        self.assertEqual(replay(case([]))["summary"]["unobserved"], 1)
        self.assertEqual(replay(case([[]]))["summary"]["no_pass"], 1)
        self.assertEqual(
            replay(case([["new"]], initial=[]), confirm=1)["summary"]["confirmed_at_end"], 1
        )

    def test_reactivating_a_previous_version_and_premature_evidence(self):
        data = case([["new", "third"], ["third", "old"], ["old", "new"], ["third", "old"]])
        data["streams"][0]["changes"] += [
            dict(id="c2", at=11, current=["third"]),
            dict(id="c3", at=12, current=["old"]),
        ]
        first, second, third = replay(data, confirm=1)["episodes"]
        self.assertEqual(first["probes"][0]["state"], "premature")
        self.assertIsNone(first["first_pass"])
        self.assertEqual(second["probes"][0]["state"], "current_first")
        self.assertEqual(third["probes"][0]["state"], "current_first")
        self.assertEqual(third["probes"][0]["witnesses"]["old"]["last_change"], "c")
        self.assertEqual(third["probes"][1]["witnesses"]["old"]["last_change"], "c2")
        self.assertEqual(third["status"], "regressed")

    def test_no_confirmation_across_revisions(self):
        data = case([["new"], ["third"]])
        data["streams"][0]["changes"].append(dict(id="c2", at=11, current=["third"]))
        result = replay(data)
        self.assertEqual(result["summary"]["pending"], 2)
        self.assertEqual(result["summary"]["relapses"], 0)
        self.assertEqual(result["summary"]["ever_confirmed"], 0)

    def test_score_ties_and_incomplete_exports(self):
        d = case([["new"]])
        del d["streams"][0]["probes"][0]["ranked"]
        for extra in (
            {"a": 1, "b": 1},
            {"a": 2, "b": 1, "c": 1},
            {"a": float("nan")},
            {"a": float("inf")},
            {"a": True},
            {"a": "1"},
            [],
            None,
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                replay(d, scores={"p0": extra})
        for rows in ({}, {"p0": {}, "unknown": {}}):
            with self.assertRaises(ValueError):
                replay(d, scores=rows)
        self.assertEqual(replay(d, scores={"p0": {}})["summary"]["abstentions"], 1)
        scores = dict(p0={"old": 1, "new": 2, "c": 0, "d": 0})
        self.assertEqual(replay(d, scores=scores)["summary"]["passes"], 1)
        with self.assertRaises(ValueError):
            replay(case([["new"]]), scores=scores)

    def test_ambiguous_streams(self):
        base = case([["new"]])
        stream = base["streams"][0]
        probe = stream["probes"][0]
        change = stream["changes"][0]
        for update in (
            dict(initial=["new"]),
            dict(initial=["old", "old"]),
            dict(changes=[]),
            dict(changes=[dict(change, at=-1)]),
            dict(changes=[dict(change, at=True)]),
            dict(changes=[change, dict(change, id="other", current=["x"])]),
            dict(changes=[change, dict(change, at=11, current=["x"])]),
            dict(changes=[change, dict(id="q", at=11, current=["new", "also"])]),
            dict(probes=[probe, dict(probe, id="second")]),
            dict(probes=[probe, dict(probe, at=12)]),
            dict(probes=[dict(probe, at=9)]),
            dict(probes=[dict(probe, ranked=[None])]),
            dict(probes=[dict(probe, extra=True)]),
            dict(id=" "),
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                replay(dict(base, streams=[dict(stream, **update)]))
        with self.assertRaises(ValueError):
            replay(dict(base, streams=[stream, dict(stream, id="other")]))
        with self.assertRaises(ValueError):
            replay(dict(base, streams=[stream, dict(stream, probes=[])]))
        for kwargs in (
            dict(policy="anything"),
            dict(k=True),
            dict(k=0),
            dict(confirm=0),
            dict(confirm=1.2),
        ):
            with self.assertRaises(ValueError):
                replay(base, **kwargs)

    def test_real_format_adapter(self):
        row = dict(
            question_id="x",
            question_type="knowledge-update",
            answer_session_ids=["m_1", "m_2"],
            haystack_session_ids=["m_1", "f", "m_2", "f"],
        )
        stream = longmemeval_update(row, {4: [2, 0], 3: [0, 2]})
        self.assertEqual(stream["changes"][0]["at"], 3)
        self.assertEqual(stream["probes"][0]["ranked"], ["0", "2"])
        ep = replay(dict(k=2, streams=[stream]))["episodes"][0]
        self.assertEqual(ep["first_pass"], dict(probe="x/4", delay=1))
        for ranks in ({3: [3]}, {3: [True]}, {2: []}, {5: []}, {3.0: []}):
            with self.assertRaises(ValueError):
                longmemeval_update(row, ranks)
        for kw in (
            dict(question_id="x_abs"),
            dict(haystack_session_ids=["m_2", "m_1"]),
            dict(answer_session_ids=["m_1", "n_2"]),
            dict(haystack_session_ids=["m_1", "m_2", "m_2"]),
        ):
            with self.assertRaises(ValueError):
                longmemeval_update(dict(row, **kw), {})

    def test_command_and_failures(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(
                main(
                    [
                        str(HERE / "example-manifest.json"),
                        "--scores",
                        str(HERE / "example-scores.json"),
                        "--summary",
                        "--require-stable",
                    ]
                ),
                1,
            )
        self.assertNotIn("seat-a", out.getvalue())
        self.assertEqual(json.loads(out.getvalue())["confirmed_at_end"], 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.json"
            path.write_text(json.dumps(case([["new"], ["new"]])))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(path), "--require-stable"]), 0)
            for raw in ('{"p":{"x":0,"x":1}}', '{"p":{"x":1,"x":0}}', "[", "null"):
                path.write_text(raw)
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
                    main([str(path)])
                self.assertEqual(err.exception.code, 2)

    def test_seeded_exhaustive_recomputation(self):
        rng = random.Random(715)
        for _ in range(300):
            current = ["a"]
            events = []
            for i in range(rng.randint(1, 8)):
                choice = rng.choice([v for v in [["a"], ["b"], ["c"], []] if v != current])
                events.append(dict(id="c" + str(i), at=i * 5, current=choice))
                current = choice
            probes = []
            for i in range(len(events) * 5):
                if rng.random() < 0.6:
                    probes.append(
                        dict(
                            id=str(i),
                            at=i,
                            ranked=rng.choices(["a", "b", "c", "f"], k=rng.randrange(5)),
                        )
                    )
            stream = dict(id="s", initial=["a"], changes=events, probes=probes)
            k, confirm = rng.randint(1, 3), rng.randint(1, 4)
            policy = rng.choice(["clean", "leading"])
            result = replay(dict(k=k, confirm=confirm, streams=[stream]), policy=policy)
            for i, ep in enumerate(result["episodes"]):
                active = set(events[i]["current"])
                prev = {"a"}.union(*(set(e["current"]) for e in events[:i]))
                later = (
                    set().union(*(set(e["current"]) for e in events[i + 1 :]))
                    - prev
                    - active
                )
                obs = [p for p in probes if p["at"] // 5 == i]
                expected = []
                for p in obs:
                    selected = p["ranked"][:k]
                    matches = [d for d in selected if d in active or d in prev]
                    if not active:
                        win = not selected
                    else:
                        win = bool(
                            matches and matches[0] in active
                        ) and not later.intersection(selected)
                        if policy == "clean" and (prev - active).intersection(selected):
                            win = False
                    expected.append(win)
                self.assertEqual([p["passed"] for p in ep["probes"]], expected)
                streak = max(
                    j for j in range(len(obs) + 1) if all(expected[len(obs) - j :])
                )
                self.assertEqual(ep["end_streak"], streak)
                rel = [
                    obs[j]["id"]
                    for j in range(1, len(obs))
                    if expected[j - 1] and not expected[j]
                ]
                self.assertEqual(ep["relapse_probes"], rel)
                windows = [
                    obs[j]["id"]
                    for j in range(confirm - 1, len(obs))
                    if all(expected[j - confirm + 1 : j + 1])
                ]
                self.assertEqual(
                    (ep["first_confirmation"] or {}).get("probe"),
                    windows[0] if windows else None,
                )
                self.assertEqual(ep["status"] == "confirmed", streak >= confirm)


if __name__ == "__main__":
    unittest.main()
