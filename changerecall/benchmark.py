"""Replay a fixed question as LongMemEval sessions arrive, then test order in isolation."""

import argparse
import hashlib
import json
import math
import re
import subprocess
import tempfile
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytrec_eval
from llama_index.core.evaluation.retrieval.metrics import MRR, HitRate
from rank_bm25 import BM25Okapi

from changerecall import longmemeval_update, replay

URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json"
SHA = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        target = Path(temp) / "input"
        subprocess.run(
            ["curl", "-fsSL", "--max-time", "240", "--retry", "2", URL, "-o", target],
            check=True,
        )
        if checksum(target) != SHA:
            raise ValueError("checksum mismatch")
        path.hardlink_to(target)


def tokens(text):
    return re.findall("[a-z0-9]+", text.lower())


def inspect_order():
    """Two equal static score distributions with different switch histories."""
    result = {}
    for name, wins in (("delayed", [0, 0, 1, 1]), ("relapse", [1, 0, 0, 1])):
        orders = [["new", "old"] if win else ["old", "new"] for win in wins]
        probes = [dict(id=str(i), at=i, ranked=order) for i, order in enumerate(orders)]
        stream = dict(
            id=name,
            initial=["old"],
            changes=[dict(id="c", at=0, current=["new"])],
            probes=probes,
        )
        episode = replay(dict(k=2, streams=[stream]))["episodes"][0]
        metrics = [
            math.fsum(
                scorer.compute(expected_ids=["new"], retrieved_ids=order).score
                for order in orders
            )
            / len(orders)
            for scorer in (HitRate(), MRR())
        ]
        result[name] = dict(
            hit_rate=metrics[0],
            mrr=metrics[1],
            first_pass_delay=episode["first_pass"]["delay"],
            relapses=len(episode["relapse_probes"]),
            status=episode["status"],
        )
    return result


def build(rows):
    streams = []
    scores = {}
    boundary_ties = 0
    for row in rows:
        query = tokens(row["question"])
        sessions = [
            tokens(" ".join(m["content"] for m in s)) for s in row["haystack_sessions"]
        ]
        update = row["haystack_session_ids"].index(row["answer_session_ids"][1])
        ranks = {}
        for size in range(update + 1, len(sessions) + 1):
            values = BM25Okapi(sessions[:size]).get_scores(query)
            order = sorted(range(size), key=lambda i: (-values[i], i))
            if size > 5 and values[order[4]] == values[order[5]]:
                boundary_ties += 1
                if any(
                    values[row["haystack_session_ids"].index(label)] == values[order[4]]
                    for label in row["answer_session_ids"]
                ):
                    raise ValueError("cutoff tie includes an evaluated label")
            if any(
                values[left] == values[right]
                for left, right in zip(order[:4], order[1:5], strict=False)
            ):
                raise ValueError("tie inside exported top five")
            ranks[size] = order[:5]
            key = f"{row['question_id']}/{size}"
            scores[key] = {str(i): float(values[i]) for i in ranks[size]}
        streams.append(longmemeval_update(row, ranks))
    return streams, scores, boundary_ties


def metric_checks(manifest, scores, output):
    k = manifest["k"]
    cropped = {pid: dict(list(values.items())[:k]) for pid, values in scores.items()}
    hit, rr = HitRate(), MRR()
    total = 0
    current_rr = []
    current_hits = 0
    for side in ("current", "old"):
        truth = {}
        for stream in manifest["streams"]:
            doc = (
                stream["changes"][0]["current"] if side == "current" else stream["initial"]
            )[0]
            for probe in stream["probes"]:
                truth[probe["id"]] = {doc: 1}
        evaluator = pytrec_eval.RelevanceEvaluator(truth, {"recip_rank", f"recall.{k}"})
        trec = evaluator.evaluate(cropped)
        for episode in output["episodes"]:
            for probe in episode["probes"]:
                pid = probe["id"]
                position = probe["witnesses"].get(side, {}).get("rank")
                context = dict(
                    expected_ids=list(truth[pid]), retrieved_ids=list(cropped[pid])
                )
                observed = [
                    hit.compute(**context).score,
                    rr.compute(**context).score,
                    trec[pid][f"recall_{k}"],
                    trec[pid]["recip_rank"],
                ]
                target = [float(bool(position)), 1 / position if position else 0.0]
                if any(
                    abs(x - y) > 1e-12 for x, y in zip(observed, target * 2, strict=True)
                ):
                    raise ValueError("per-probe retrieval metric disagreement")
                if side == "current":
                    current_rr.append(observed[1])
                    current_hits += int(observed[0])
                total += 4
    return dict(
        checks=total,
        disagreements=0,
        current_hits=current_hits,
        current_mrr=round(math.fsum(current_rr) / len(current_rr), 6),
    )


def verify_transitions(report):
    """Independent window enumeration on the sequence of accepted observations."""
    statuses = Counter()
    for ep in report["episodes"]:
        probes = ep["probes"]
        wins = [p["passed"] for p in probes]
        required = report["summary"]["confirm"]
        finishes = [
            i for i in range(required - 1, len(wins)) if all(wins[i - required + 1 : i + 1])
        ]
        relapses = [
            probes[j]["id"] for j in range(1, len(wins)) if wins[j - 1] and not wins[j]
        ]
        if relapses != ep["relapse_probes"]:
            raise ValueError("relapse mismatch")
        earliest = next((i for i, success in enumerate(wins) if success), None)
        for field, idx in (
            ("first_pass", earliest),
            ("first_confirmation", finishes[0] if finishes else None),
        ):
            expected = (
                None
                if idx is None
                else {"probe": probes[idx]["id"], "delay": probes[idx]["at"] - ep["at"]}
            )
            if expected != ep[field]:
                raise ValueError("first observation mismatch")
        if bool(finishes and finishes[-1] == len(wins) - 1) != (
            ep["status"] == "confirmed"
        ):
            raise ValueError("terminal state mismatch")
        statuses[ep["status"]] += 1
    s = report["summary"]
    return dict(
        passes=s["passes"],
        ever_passed=sum(e["first_pass"] is not None for e in report["episodes"]),
        first_pass_after_update=sum(
            bool(e["first_pass"] and e["first_pass"]["delay"] > 0)
            for e in report["episodes"]
        ),
        ever_confirmed=s["ever_confirmed"],
        episodes_with_relapse=s["episodes_with_relapse"],
        relapses=s["relapses"],
        end_statuses=dict(statuses),
    )


def run(path):
    if checksum(path) != SHA:
        raise ValueError("checksum mismatch")
    with path.open(encoding="utf8") as f:
        data = json.load(f)
    updates = [r for r in data if r["question_type"] == "knowledge-update"]
    rows = [r for r in updates if not r["question_id"].endswith("_abs")]
    streams, scores, boundary_ties = build(rows)
    external = deepcopy(streams)
    for stream in external:
        for probe in stream["probes"]:
            del probe["ranked"]
    curves = {}
    for k in (1, 3, 5):
        manifest = dict(k=k, streams=streams, confirm=2)
        report = replay(manifest)
        if report != replay(dict(manifest, streams=external), scores=scores):
            raise ValueError("score-run replay disagrees with logged order")
        curves[str(k)] = dict(
            reference=metric_checks(manifest, scores, report),
            states=report["summary"]["states"],
            leading=verify_transitions(report),
            clean=verify_transitions(replay(manifest, policy="clean")),
        )
    return dict(
        sha256=SHA,
        records=len(data),
        update_rows=len(updates),
        excluded_abstentions=len(updates) - len(rows),
        streams=len(streams),
        probes=len(scores),
        distractor_ties_at_fifth_boundary=boundary_ties,
        streams_with_only_one_probe=sum(len(s["probes"]) == 1 for s in streams),
        cutoffs=curves,
        synthetic_order=inspect_order(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        fetch(args.path)
    result = run(args.path)
    if (
        args.verify
        and json.loads(Path(__file__).with_name("results.json").read_text()) != result
    ):
        raise SystemExit("reference results changed")
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
