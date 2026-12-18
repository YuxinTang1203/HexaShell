"""Perturb XY readings independently at the corners of an error box."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path

from hexashell.runtime.grouping import grouping
from hexashell.runtime.shadow import replay


def sweep(batch, mm):
    counts = Counter()
    for offsets in product((-mm / 1000, mm / 1000), repeat=2 * len(batch)):
        trial = {}
        for i, (key, item) in enumerate(batch.items()):
            center = list(item["center"])
            center[0] += offsets[2 * i]
            center[1] += offsets[2 * i + 1]
            trial[key] = dict(item, center=center)
        result = grouping(trial, len(batch))
        counts[" ".join([result["status"], *result.get("isolated", [])])] += 1
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("cell", type=int)
    parser.add_argument("--size", type=int, choices=range(2, 7), required=True)
    args = parser.parse_args()
    row = next((r for r in replay(args.episode, group_size=args.size) if r["cell"] == args.cell), None)
    if not row or row["grouping"]["status"] == "unknown":
        parser.error("need a cell with an unambiguous group observation")
    keys = {k for group in row["grouping"]["groups"] for k in group}
    batch = {k: row["last_seen"][k] for k in sorted(keys)}
    print(json.dumps({mm: sweep(batch, mm) for mm in (3, 5, 10, 20)}, indent=2))
