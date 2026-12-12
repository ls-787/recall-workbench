"""Promote additional query facets and sources while bounding adjacent rank swaps."""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

Object = dict[str, Any]
Ranks = tuple[int, ...]


def _id(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError("identifiers must be nonempty strings without outer whitespace")
    value.encode("utf8")
    return value


def _check_keys(value: Any, fields: str) -> None:
    if not isinstance(value, dict) or set(value) != set(fields.split()):
        raise ValueError("expected fields " + fields)


def _names(items: Any) -> set[str]:
    if not isinstance(items, list):
        raise ValueError("expected a facet list")
    names = {_id(x) for x in items}
    if len(names) != len(items):
        raise ValueError("duplicate facet")
    return names


def _limit(value: Any, low: int, high: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name} must be an integer between {low} and {high}")
    return value


def _tokens(text: str) -> str:
    return (
        " "
        + " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))
        + " "
    )


def from_documents(
    documents: Iterable[Any],
    aliases: Mapping[str, Sequence[str]],
    *,
    k: int,
    max_swaps: int,
    source_key: str = "source",
) -> Object:
    """Project ordered LangChain Documents to IDs and exact word-sequence matches."""
    _id(source_key)
    _limit(k, 1, 64, "k")
    _limit(max_swaps, 0, 32, "max_swaps")
    if not isinstance(aliases, Mapping):
        raise ValueError("expected facet names mapped to lists of phrases")
    phrases: dict[str, list[str]] = {}
    for name, variants in aliases.items():
        if not isinstance(variants, (list, tuple)) or not variants:
            raise ValueError("each facet needs a nonempty list of phrases")
        patterns = [_tokens(_id(x)) for x in variants]
        if any(not p.strip() for p in patterns):
            raise ValueError("every phrase must contain word characters")
        phrases[_id(name)] = patterns
    items = []
    seen: set[str] = set()
    for doc in documents:
        key = _id(getattr(doc, "id", None))
        metadata = getattr(doc, "metadata", None)
        content = getattr(doc, "page_content", None)
        if key in seen or not isinstance(metadata, Mapping) or not isinstance(content, str):
            raise ValueError("need unique document IDs, text and source metadata")
        seen.add(key)
        text = _tokens(content)
        matched = [
            name for name, options in phrases.items() if any(p in text for p in options)
        ]
        items.append(dict(id=key, source=_id(metadata.get(source_key)), facets=matched))
    return dict(k=k, max_swaps=max_swaps, facets=list(phrases), candidates=items)


@dataclass(frozen=True)
class _Candidate:
    key: str
    source: str
    facets: frozenset[str]


def _parse(spec: Object) -> tuple[int, int, set[str], list[_Candidate]]:
    _check_keys(spec, "k max_swaps facets candidates")
    k = _limit(spec["k"], 1, 64, "k")
    budget = _limit(spec["max_swaps"], 0, 32, "max_swaps")
    requested = _names(spec["facets"])
    if not isinstance(spec["candidates"], list):
        raise ValueError("expected ordered candidates")
    seen: set[str] = set()
    items = []
    for raw in spec["candidates"]:
        _check_keys(raw, "id source facets")
        key = _id(raw["id"])
        matched = _names(raw["facets"])
        if key in seen or not matched <= requested:
            raise ValueError("duplicate candidate ID or unknown facet")
        seen.add(key)
        items.append(_Candidate(key, _id(raw["source"]), frozenset(matched)))
    return min(k, len(items)), budget, requested, items


def _subsets(size: int, k: int, budget: int) -> Iterator[tuple[int, Ranks]]:
    """Nondecreasing displacements, generated from the rightmost retained rank."""
    ranks = list(range(k))

    def visit(pos: int, cap: int, spent: int) -> Iterator[tuple[int, Ranks]]:
        yield spent, tuple(ranks)
        if pos <= 0:  # The first result is pinned, including when k is one.
            return
        for shift in range(1, min(cap, budget - spent) + 1):
            ranks[pos] = pos + shift
            yield from visit(pos - 1, shift, spent + shift)
        ranks[pos] = pos

    yield from visit(k - 1, size - k, 0)


def rerank(spec: Object) -> Object:
    """Choose a stable top-k subsequence, preserving existing coverage and source count."""
    k, budget, requested, items = _parse(spec)
    original = tuple(range(k))

    def support(ranks: Ranks) -> tuple[set[str], set[str]]:
        covered = {name for i in ranks for name in items[i].facets}
        sources = {items[i].source for i in ranks if not requested or items[i].facets}
        return covered, sources

    def names(ranks: Ranks) -> list[str]:
        return [items[i].key for i in ranks]

    def describe(ranks: Ranks) -> Object:
        facets, sources = support(ranks)
        return dict(covered=sorted(facets), sources=sorted(sources))

    base, origins = support(original)
    best: dict[int, tuple[int, int, Ranks]] = {}
    explored = 0
    for cost, ranks in _subsets(len(items), k, budget):
        explored += 1
        covered, sources = support(ranks)
        if not base <= covered or len(sources) < len(origins):
            continue
        key = (-len(covered), -len(sources), ranks)
        if cost not in best or key < best[cost]:
            best[cost] = key
    frontier = []
    winner = original
    spent = 0
    previous = (1, 1)
    for cost, (a, b, ranks) in sorted(best.items()):
        if (a, b) < previous:
            frontier.append(dict(swaps=cost, selected=names(ranks), **describe(ranks)))
            previous = (a, b)
            winner, spent = ranks, cost
    chosen = set(winner)
    final, _ = support(winner)
    available = {f for item in items for f in item.facets}
    nearby = {f for item in items[: k + budget] for f in item.facets}
    promotions = [
        {
            "id": items[i].key,
            "from": i + 1,
            "to": j + 1,
            "source": items[i].source,
            "facets": sorted(items[i].facets),
        }
        for j, i in enumerate(winner)
        if i != j
    ]
    return dict(
        original=names(original),
        selected=names(winner),
        displaced=[items[i].key for i in original if i not in chosen],
        promotions=promotions,
        swaps=spent,
        max_swaps=budget,
        before=describe(original),
        after=describe(winner),
        missing=dict(
            absent=sorted(requested - available),
            below_window=sorted(available - nearby),
            within_window=sorted(nearby - final),
        ),
        unfilled=spec["k"] - k,
        explored=explored,
        frontier=frontier,
    )


def _unique(items: list[tuple[str, Any]]) -> Object:
    if len(items) != len(dict(items)):
        raise ValueError("duplicate JSON key")
    return dict(items)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, help="ordered candidate records and requested facets")
    p.add_argument(
        "--require-coverage",
        action="store_true",
        help="exit 1 if a requested facet is missing",
    )
    args = p.parse_args(argv)
    try:
        spec = json.loads(args.path.read_text(encoding="utf8"), object_pairs_hook=_unique)
        result = rerank(spec)
        print(json.dumps(result, indent=2, allow_nan=False))
        return int(args.require_coverage and any(result["missing"].values()))
    except (ValueError, OSError, RecursionError) as exc:
        print(f"mosaicrank: {exc}", file=sys.stderr)
        return 2


def _entry() -> int:
    """Run the sample from source or from the installed wheel, independent of cwd."""
    import sys
    from pathlib import Path

    if sys.argv[1:] != ["--demo"]:
        if sys.argv[1:] in (["--help"], ["-h"]):
            print("Run the bundled example with mosaicrank --demo.")
        return main()
    samples = Path(__file__).resolve().parent
    if (
        not (samples / "example.json").is_file()
        or not (samples / "pyproject.toml").is_file()
    ):
        from importlib.metadata import distribution

        dist = distribution("ls787-mosaicrank")
        suffix = "share/ls787/mosaicrank/example.json"
        match = next((f for f in dist.files or [] if f.as_posix().endswith(suffix)), None)
        if match is None:
            raise SystemExit(
                "Demo data unavailable. Install a wheel or use the source directory."
            )
        samples = Path(str(dist.locate_file(match))).parent
    return main([str(samples / "example.json")])


if __name__ == "__main__":
    raise SystemExit(_entry())
