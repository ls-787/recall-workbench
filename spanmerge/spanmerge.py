"""Pack verified overlapping source intervals and audit near copies without deleting them."""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

Key = tuple[str, str]


def _label(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty identifier")
    return value


def _number(n: Any, low: int = 0, high: int = 2**63 - 1) -> int:
    if type(n) is not int or not low <= n <= high:
        raise ValueError(f"expected an integer in [{low}, {high}]")
    return int(n)


def _key(row: Mapping[str, Any]) -> Key:
    return _label(row.get("source")), _label(row.get("revision"))


@dataclass(frozen=True)
class _Chunk:
    id: str
    key: Key
    text: str
    rank: int
    start: Optional[int]
    order: Optional[int]

    @classmethod
    def read(cls, row: Mapping[str, Any], rank: int) -> _Chunk:
        if not isinstance(row, Mapping) or set(row) - {
            "id",
            "source",
            "revision",
            "text",
            "start",
            "order",
        }:
            raise ValueError("invalid chunk fields")
        text = row.get("text")
        if not isinstance(text, str) or not text:
            raise ValueError("chunk text must be a nonempty string")
        start, order = row.get("start"), row.get("order")
        return cls(
            _label(row.get("id")),
            _key(row),
            text,
            rank,
            _number(start, -1) if start is not None else None,
            _number(order) if order is not None else None,
        )


def from_documents(documents: Sequence[Any]) -> list[dict[str, Any]]:
    """Read ranked LangChain documents. Preserve explicit ingest order, never infer it."""
    out = []
    for i, doc in enumerate(documents, 1):
        if isinstance(doc, Mapping):
            meta = doc.get("metadata")
            body = doc.get("page_content")
            identity = doc.get("id")
        else:
            meta = getattr(doc, "metadata", None)
            body = getattr(doc, "page_content", None)
            identity = getattr(doc, "id", None)
        if not isinstance(meta, Mapping):
            raise ValueError("missing document metadata")
        row = dict(
            id=meta.get("chunk_id", identity),
            source=meta.get("source"),
            revision=meta.get("revision"),
            text=body,
            start=meta.get("start_index"),
            order=meta.get("order"),
        )
        _Chunk.read(row, i)
        out.append(row)
    return out


def _parse(
    request: Mapping[str, Any],
) -> tuple[list[_Chunk], dict[Key, str], Fraction, int]:
    if not isinstance(request, Mapping) or set(request) - {
        "sources",
        "chunks",
        "threshold",
        "width",
    }:
        raise ValueError("expected sources, chunks, threshold and width")
    data = request.get("chunks")
    sources = request.get("sources", [])
    if not isinstance(data, list) or not isinstance(sources, list):
        raise ValueError("expected arrays")
    if len(data) > 5000:
        raise ValueError("split into smaller reviews (5000 chunks maximum)")
    chunks = [_Chunk.read(r, i) for i, r in enumerate(data, 1)]
    if len({c.id for c in chunks}) != len(chunks):
        raise ValueError("duplicate chunk id")
    texts = {}
    for row in sources:
        if (
            not isinstance(row, Mapping)
            or set(row) != {"source", "revision", "text"}
            or not isinstance(row["text"], str)
        ):
            raise ValueError("invalid source snapshot")
        key = _key(row)
        if key in texts:
            raise ValueError("duplicate source revision")
        texts[key] = row["text"]
    t = request.get("threshold", 0.8)
    if (
        type(t) not in (int, float, Decimal)
        or not Decimal(str(t)).is_finite()
        or not Decimal("1e-30") <= Decimal(str(t)) <= 1
    ):
        raise ValueError("threshold must be in [1e-30, 1]")
    return chunks, texts, Fraction(str(t)), _number(request.get("width", 5), 1, 32)


def _anchor(
    rows: list[_Chunk], text: Optional[str], limit: int
) -> tuple[dict[str, tuple[Optional[int], str]], int]:
    """Earliest and latest feasible starts bound every monotonically ordered placement."""
    ordered = any(r.order is not None for r in rows)
    if ordered:
        if any(r.order is None for r in rows) or len({r.order for r in rows}) != len(rows):
            raise ValueError(
                "supply distinct order for every chunk of a revision or omit all"
            )
        rows = sorted(rows, key=lambda r: r.order if r.order is not None else -1)
    if text is None:
        return {c.id: (None, "no_snapshot") for c in rows}, 0
    sites = []
    used = 0
    for c in rows:
        hits = []
        start = text.find(c.text)
        while start >= 0:
            used += 1
            if used > limit:
                raise ValueError("occurrence limit exceeded, split the review")
            hits.append(start)
            start = text.find(c.text, start + 1)
        sites.append(hits)
    if not ordered:
        return {
            c.id: (
                (h[0], "unique")
                if len(h) == 1
                else (None, "ambiguous" if h else "no_match")
            )
            for c, h in zip(rows, sites)
        }, used
    earliest = []
    prev = -1
    for h in sites:
        i = bisect_right(h, prev)
        if i == len(h):
            return {
                c.id: (None, "inconsistent_order" if locs else "no_match")
                for c, locs in zip(rows, sites)
            }, used
        prev = h[i]
        earliest.append(prev)
    latest = len(text)
    resolved: dict[str, tuple[Optional[int], str]] = {}
    for row, locs, first in zip(reversed(rows), reversed(sites), reversed(earliest)):
        latest = locs[bisect_left(locs, latest) - 1]
        if first == latest:
            resolved[row.id] = (first, "ordered" if len(locs) > 1 else "unique")
        else:
            resolved[row.id] = (None, "ambiguous")
    return resolved, used


def _grams(s: str, width: int) -> set[str]:
    normal = " ".join(unicodedata.normalize("NFC", s).casefold().split())
    return {normal[i : i + width] for i in range(max(1, len(normal) - width + 1))}


def _pairs(
    chunks: list[_Chunk], width: int, t: Fraction, limit: int
) -> tuple[list[dict[str, Any]], int]:
    """Index a frequency-ordered prefix. Any qualifying pair shares a prefix gram."""
    if sum(len(c.text) for c in chunks) > 2000000:
        raise ValueError("split into batches of at most two million characters")
    grams = [_grams(c.text, width) for c in chunks]
    frequency = Counter(g for items in grams for g in items)
    index: dict[str, list[int]] = defaultdict(list)
    pairs = []
    checks = 0
    for i, a in enumerate(grams):
        need = (len(a) * t.numerator + t.denominator - 1) // t.denominator
        prefix = sorted(a, key=lambda g: (frequency[g], g))[: len(a) - need + 1]
        candidates = set()
        for g in prefix:
            candidates.update(index[g])
            index[g].append(i)
        for j in sorted(candidates):
            b = grams[j]
            if min(len(a), len(b)) * t.denominator < max(len(a), len(b)) * t.numerator:
                continue
            checks += 1
            if checks > limit:
                raise ValueError("candidate limit exceeded, split the review")
            overlap = len(a & b)
            size = len(a) + len(b) - overlap
            if overlap * t.denominator >= size * t.numerator:
                x, y = chunks[j], chunks[i]
                pairs.append(
                    dict(
                        ids=[x.id, y.id],
                        kind="identical" if x.text == y.text else "similar",
                        same_snapshot=x.key == y.key,
                        intersection=overlap,
                        union=size,
                        jaccard=overlap / size,
                    )
                )
    return pairs, checks


def pack(
    request: Mapping[str, Any],
    *,
    include_text: bool = False,
    occurrence_limit: int = 500000,
    candidate_limit: int = 100000,
) -> dict[str, Any]:
    """Return ranked blocks and a lossless citation map. Similarity alone never merges rows."""
    chunks, texts, t, width = _parse(request)
    _number(occurrence_limit, 1)
    _number(candidate_limit, 1)
    if type(include_text) is not bool:
        raise ValueError("include_text must be boolean")
    pairs, checks = _pairs(chunks, width, t, candidate_limit)
    groups: dict[Key, list[_Chunk]] = defaultdict(list)
    for c in chunks:
        groups[c.key].append(c)
    citations: dict[str, dict[str, Any]] = {}
    # Keep the rank of the first retrieval hit, independent of the first source offset.
    blocks: list[dict[str, Any]] = []
    occurrences = 0
    for key, rows in groups.items():
        anchors, used = _anchor(rows, texts.get(key), occurrence_limit - occurrences)
        occurrences += used
        intervals = []
        for c in rows:
            location, reason = anchors[c.id]
            status = (
                "unresolved"
                if location is None
                else (
                    "derived"
                    if c.start is None
                    else ("confirmed" if c.start == location else "repaired")
                )
            )
            citations[c.id] = dict(
                rank=c.rank,
                reported_start=c.start,
                start=location,
                status=status,
                reason=reason,
            )
            if location is None:
                blocks.append(
                    dict(
                        source=key[0],
                        revision=key[1],
                        start=None,
                        end=None,
                        ids=[c.id],
                        rank=c.rank,
                    )
                )
            else:
                intervals.append((location, location + len(c.text), c.id, c.rank))
        block: dict[str, Any] = {}
        for start, end, cid, rank in sorted(intervals):
            if block and start <= block["end"]:
                block["end"] = max(end, block["end"])
                block["rank"] = min(rank, block["rank"])
                block["ids"].append(cid)
            else:
                block = dict(
                    source=key[0],
                    revision=key[1],
                    start=start,
                    end=end,
                    ids=[cid],
                    rank=rank,
                )
                blocks.append(block)
    by_id = {c.id: c for c in chunks}
    blocks.sort(key=lambda b: b["rank"])
    for i, b in enumerate(blocks):
        b["ids"].sort(key=lambda cid: by_id[cid].rank)
        segment = (
            by_id[b["ids"][0]].text
            if b["start"] is None
            else texts[b["source"], b["revision"]][b["start"] : b["end"]]
        )
        b["chars"] = len(segment)
        if include_text:
            b["text"] = segment
        for cid in b["ids"]:
            item = citations[cid]
            offset = 0 if b["start"] is None else item["start"] - b["start"]
            end = offset + len(by_id[cid].text)
            if segment[offset:end] != by_id[cid].text:
                raise RuntimeError("citation round-trip failed")
            item.update(block=i, left=offset, right=end)
    before = sum(len(c.text) for c in chunks)
    after = sum(b["chars"] for b in blocks)
    statuses = Counter(c["status"] for c in citations.values())
    return dict(
        summary=dict(
            inputs=len(chunks),
            blocks=len(blocks),
            input_chars=before,
            packed_chars=after,
            saved_chars=before - after,
            unresolved=statuses["unresolved"],
            repaired_offsets=statuses["repaired"],
            exact_intervals=occurrences,
            pair_checks=checks,
            pairs=len(pairs),
        ),
        blocks=blocks,
        citations={c.id: citations[c.id] for c in chunks},
        pairs=pairs,
    )


def _fields(items: list[tuple[str, Any]]) -> dict[str, Any]:
    if len(dict(items)) != len(items):
        raise ValueError("duplicate JSON field")
    return dict(items)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", help="JSON file or - for stdin")
    p.add_argument(
        "--include-text",
        action="store_true",
        help="also return full text for prompt assembly",
    )
    p.add_argument(
        "--check", action="store_true", help="exit 1 if an anchor could not be resolved"
    )
    a = p.parse_args(argv)
    try:
        raw = (
            sys.stdin.read()
            if a.request == "-"
            else Path(a.request).read_text(encoding="utf-8")
        )
        result = pack(
            json.loads(raw, object_pairs_hook=_fields, parse_float=Decimal),
            include_text=a.include_text,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
        return int(a.check and result["summary"]["unresolved"] > 0)
    except (ValueError, OSError, RecursionError, InvalidOperation) as err:
        print("spanmerge:", err, file=sys.stderr)
        return 2


def _entry() -> int:
    """Run the sample from source or from the installed wheel, independent of cwd."""
    import sys
    from pathlib import Path

    if sys.argv[1:] != ["--demo"]:
        if sys.argv[1:] in (["--help"], ["-h"]):
            print("Run the bundled example with spanmerge --demo.")
        return main()
    samples = Path(__file__).resolve().parent
    if (
        not (samples / "example.json").is_file()
        or not (samples / "pyproject.toml").is_file()
    ):
        from importlib.metadata import distribution

        dist = distribution("ls787-spanmerge")
        suffix = "share/ls787/spanmerge/example.json"
        match = next((f for f in dist.files or [] if f.as_posix().endswith(suffix)), None)
        if match is None:
            raise SystemExit(
                "Demo data unavailable. Install a wheel or use the source directory."
            )
        samples = Path(str(dist.locate_file(match))).parent
    return main([str(samples / "example.json")])


if __name__ == "__main__":
    raise SystemExit(_entry())
