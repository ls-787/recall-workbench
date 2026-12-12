"""See why a first-place hit can still leave a question unsupported."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent / "coverrank"
sys.path.insert(0, str(HERE))

from coverrank import audit


def scenario():
    request = json.loads((HERE / "example.json").read_text(encoding="utf-8"))
    before = audit(request["queries"], request["k"])
    after = audit(request["queries"], 3)
    return before, after


def main():
    before, after = scenario()
    first, _, third = before["queries"]
    s = before["summary"]
    print(f"Top {s['k']}    {s['with_hit']} hits, {s['complete']} complete")
    print(f"Top 3    {after['summary']['with_hit']} hits, {after['summary']['complete']} complete")
    print(f"{first['id']} needs a second source at rank {first['first_complete']}")
    print(f"{third['id']} is missing {', '.join(third['absent_from_run'])} at every depth")


if __name__ == "__main__":
    main()
