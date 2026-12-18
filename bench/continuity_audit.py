"""Summarise passive per-call evidence from CPU7 placement trials."""

import json
import sys
from collections import Counter
from math import dist
from pathlib import Path

from hexashell.runtime.shadow import Shadow


def audit(folder):
    counts = Counter()
    paths = sorted(folder.glob("A-place-*.json"))
    for path in paths:
        shadow = Shadow()
        states = []
        for packet in json.loads(path.read_text()):
            row, _ = shadow.reduce(packet)
            grasp = row["grasps"].get("right")
            if grasp and (not states or states[-1] != grasp):
                states.append(grasp)
            for track in row["world"].values():
                if track["position"] != "observed" and track["position"] != "weak":
                    assert not track["attributes"]
        counts[str([(g["state"], g["handle"], g["shifted"]) for g in states])] += 1
        for track in row["world"].values():
            fields = track["attributes"]
            counts[(track["position"], fields.get("height"), fields.get("rgb"))] += 1
    print(len(paths), counts)
    assert len(paths) == 40
    # Simulator coordinates are consulted only after inference.
    for route in ("through", "lift"):
        for i in range(3):
            path = folder / f"A-{route}_{i}.json"
            shadow = Shadow()
            for packet in json.loads(path.read_text()):
                row, _ = shadow.reduce(packet)
            assert all(not track["attributes"] for track in row["world"].values())
            truth = json.loads((Path("raw") / path.name).read_text())["truth"]
            displacement = 1000 * dist(truth[0]["blue_xyz"], truth[-1]["blue_xyz"])
            print(path.stem, row["grasps"], "base displacement (mm)", round(displacement, 3))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
