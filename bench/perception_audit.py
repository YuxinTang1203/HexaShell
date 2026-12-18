"""Check final native centres against archived truth, only after inference.

The placement fixture measures the movable object as #1 and the base as #2.
Use one fixed order per layout to avoid counting the same physical run twice.
"""

import json
from math import dist
from pathlib import Path
from statistics import median

from hexashell.runtime.shadow import Shadow
from hexashell.runtime.world import sample


def audit(root):
    rows = []
    for path in sorted((root / "continuity").glob("A-place-*-0.json")):
        shadow = Shadow()
        for packet in json.loads(path.read_text()):
            row, _ = shadow.reduce(packet)
        truth = json.loads((root / "placement" / path.name).read_text())["truth"][-1]
        if truth["step"] != row["step"]:
            raise ValueError(f"Unaligned final step in {path}")
        for handle, label, field in ((1, "object", "xyz"), (2, "base", "blue_xyz")):
            observation = sample(row, handle, partial=True)
            item = {"layout": path.stem, "role": label, "position": row["world"][str(handle)]["position"]}
            if observation:
                xyz = observation["center"]
                target = truth[field]
                item.update(
                    xy_mm=1000 * dist(xyz[:2], target[:2]),
                    dz_mm=1000 * (xyz[2] - target[2]),
                    center_mm=1000 * dist(xyz, target),
                    reported_mm=observation["err_mm"],
                )
            rows.append(item)
    if not rows:
        raise ValueError("Missing placement archives")
    return rows


def summarize(rows):
    available = [r for r in rows if "center_mm" in r]
    result = {"total": len(rows), "measured": len(available)}
    if available:
        for field in ("xy_mm", "dz_mm", "center_mm"):
            result[field + "_median_abs"] = round(median(abs(r[field]) for r in available), 2)
        scored = [r for r in available if r["reported_mm"] is not None]
        result.update(
            with_estimate=len(scored), above_estimate=sum(r["center_mm"] > r["reported_mm"] for r in scored)
        )
    return result


if __name__ == "__main__":
    data = audit(Path(__file__).resolve().parents[1] / "results")
    for role in ("object", "base"):
        group = [r for r in data if r["role"] == role]
        print(role, summarize(group))
        for state in sorted({r["position"] for r in group}):
            print(role, state, summarize([r for r in group if r["position"] == state]))
