"""Check immutable CPython source intervals, native splitter offsets and all Jaccard pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer

from spanmerge import from_documents, pack

HASHES = {
    "asyncio-task-3.13.0": "f3cbb9d7f174f152127bb4eaea37784484f4a8c2db866d21aaf31edfce7ec7a1",
    "asyncio-task-3.14.0": "01af79f446bff7cd18a466bf8abc1d6e0a6c6038c10b01a0ac5ce0cb96ce0959",
    "concurrent.futures-3.13.0": "b7badfc7248121ef632865bcecec4ce344fdd79818adeb94a65f5859376512f8",
    "concurrent.futures-3.14.0": "ec446948198e8376eb0d806296e2c055397f9fb3eac8c5ee4bf4a2566dfd5da4",
}
QUERIES = [
    "cancel task timeout",
    "executor shutdown wait",
    "create task name",
    "gather return exceptions",
    "future result exception",
    "map chunksize buffersize",
    "when does taskgroup raise",
    "cancel futures pending",
    "event loop thread",
    "cancelled error shield",
    "process pool executor workers",
    "iterator timeout error",
]


def validate(name, content):
    if hashlib.sha256(content).hexdigest() != HASHES[name]:
        raise ValueError(f"wrong digest for {name}")


def fetch(path):
    path.mkdir(parents=True, exist_ok=True)
    for name in HASHES:
        page, release = name.rsplit("-", 1)
        dest = path / (name + ".rst")
        if dest.exists():
            validate(name, dest.read_bytes())
            continue
        url = f"https://raw.githubusercontent.com/python/cpython/v{release}/Doc/library/{page}.rst"
        with urlopen(url, timeout=45) as f:
            data = f.read()
        validate(name, data)
        dest.write_bytes(data)


def check_request(rows, sources):
    doc = {(s["source"], s["revision"]): s["text"] for s in sources}
    res = pack(
        dict(sources=sources, chunks=rows, width=5, threshold=0.75), include_text=True
    )
    positions = set()
    for row in rows:
        key = (row["source"], row["revision"])
        i = row["start"]
        length = len(row["text"])
        if i < 0 or doc[key][i : i + length] != row["text"]:
            raise ValueError("invalid native slice in public data")
        positions.update((key, n) for n in range(i, i + length))
        cite = res["citations"][row["id"]]
        text = res["blocks"][cite["block"]]["text"]
        if text[cite["left"] : cite["right"]] != row["text"]:
            raise ValueError("lost quote")
    expected = len(positions)
    unresolved = res["summary"]["unresolved"]
    if not unresolved and expected != res["summary"]["packed_chars"]:
        raise ValueError("wrong character union")
    return res


def control(rows):
    def shingles(text):
        v = " ".join(unicodedata.normalize("NFC", text).casefold().split())
        return [v] if len(v) < 5 else list(zip(v, v[1:], v[2:], v[3:], v[4:]))

    features = MultiLabelBinarizer(sparse_output=True).fit_transform(
        ({"".join(s) for s in shingles(r["text"])} for r in rows)
    )
    common = (features @ features.T).toarray()
    sizes = common.diagonal()
    qualifies = 4 * common >= 3 * (sizes[:, None] + sizes[None, :] - common)
    return {
        (rows[j]["id"], rows[i]["id"]) for i, j in zip(*np.where(np.tril(qualifies, k=-1)))
    }


def repeated():
    text = "Badge active.\n\nBadge active.\n\nBadge suspended."
    snap = dict(source="badge", revision="one")
    docs = RecursiveCharacterTextSplitter(
        chunk_size=21, chunk_overlap=14, add_start_index=True
    ).create_documents([text], [snap])
    for i, d in enumerate(docs):
        d.metadata.update(chunk_id=str(i), order=i)
    rows = from_documents(docs)
    given = [row["start"] for row in rows]
    options = {"sources": [dict(snap, text=text)], "chunks": rows}
    found = pack(options)
    starts = [c["start"] for c in found["citations"].values()]
    if starts != [0, 15, 30]:
        raise ValueError("order failed to disambiguate")
    for r in rows:
        r.pop("order")
    return dict(
        native_starts=given,
        ordered_starts=starts,
        unresolved_without_order=pack(options)["summary"]["unresolved"],
    )


def run(path):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=420, chunk_overlap=140, add_start_index=True, strip_whitespace=False
    )
    rows = []
    snapshots = []
    for name in HASHES:
        raw = (path / (name + ".rst")).read_bytes()
        validate(name, raw)
        source, revision = name.rsplit("-", 1)
        meta = dict(source=source, revision=revision)
        text = raw.decode()
        snapshots.append(dict(meta, text=text))
        docs = splitter.create_documents([text], [meta])
        for i, d in enumerate(docs):
            d.metadata.update(chunk_id=f"{name}/{i}", order=i)
        rows.extend(from_documents(docs))
    audit = check_request(rows, snapshots)
    oracle = control(rows)
    pairs = audit["pairs"]
    if oracle != {tuple(p["ids"]) for p in pairs}:
        raise ValueError("similarity filter missed a pair")
    # Separate synthetic keyword probes over real, versioned public documents.
    v = TfidfVectorizer()
    idx = v.fit_transform([r["text"] for r in rows])
    scores = (v.transform(QUERIES) @ idx.T).toarray()
    inputs = packed = exact = matches = unresolved = 0
    for score in scores:
        top = [rows[i] for i in np.argsort(-score.round(12), kind="stable")[:12]]
        trial = check_request(top, snapshots)["summary"]
        inputs += trial["input_chars"]
        exact += sum(map(len, {r["text"] for r in top}))
        packed += trial["packed_chars"]
        matches += int(trial["saved_chars"] > 0)
        unresolved += trial["unresolved"]
    return dict(
        inventory=audit["summary"],
        possible_pairs=len(rows) * (len(rows) - 1) // 2,
        changed_text_pairs=sum(p["kind"] == "similar" for p in pairs),
        different_snapshot_pairs=sum(not p["same_snapshot"] for p in pairs),
        different_snapshot_changed=sum(
            not p["same_snapshot"] and p["kind"] == "similar" for p in pairs
        ),
        pair_disagreements=0,
        synthetic_repeated_line=repeated(),
        keyword_probes=dict(
            queries=len(QUERIES),
            k=12,
            total_chars=inputs,
            exact_text_dedup_chars=exact,
            packed_chars=packed,
            queries_saving_space=matches,
            unresolved=unresolved,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("path", type=Path)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    if args.fetch:
        fetch(args.path)
    result = run(args.path)
    if (
        args.verify
        and json.loads(Path(__file__).with_name("results.json").read_text()) != result
    ):
        raise SystemExit("reference results changed")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
