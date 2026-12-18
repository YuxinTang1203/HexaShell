"""Compare geometry against independently scored CPU observations, both read orders."""

import argparse
import json
from collections import Counter
from pathlib import Path

from hexashell.runtime.placement import placement


def audit(root, tolerance):
    counts = Counter()
    xy = Counter()
    reasons = Counter()
    for i in range(20):
        ordered = []
        for reverse in (0, 1):
            record = json.loads((root / f"A-place-{i}-{reverse}.json").read_text())
            a, b, *final = record["reads"]
            result = placement((a, b), final if reverse else final[::-1], tolerance_m=tolerance)
            end = record["truth"][-3:]
            assert len(end) == 3
            truth = all(
                r["support_contact"]
                and r["base_on_table"]
                and not r["pads"]
                and min(r["up"], r["blue_up"]) > 0.98
                and max(r["speed"], r["blue_speed"]) < 0.01
                and r["margin_mm"] >= 0
                for r in end
            )
            ordered.append((result, truth, record["truth_hash"]))
        if ordered[0] != ordered[1]:
            raise ValueError(f"read order changed layout {i}")
        contained = all(r["margin_mm"] >= 0 for r in end)
        footprint = result["footprint"]
        xy["unknown" if footprint is None else "correct" if footprint == contained else "wrong"] += 1
        value = result["fit"]
        counts["unknown" if value is None else "correct" if value == truth else "wrong"] += 1
        reasons[result["reason"]] += 1
        yield dict(layout=i, contained=contained, stable_inside=truth, **result)
    print("XY", dict(xy), "combined", dict(counts), dict(reasons))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    for mm in (3, 5, 10):
        print(mm, "mm")
        for row in audit(args.raw, mm / 1000):
            if mm == 5:
                print(row)
