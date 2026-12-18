"""Offline spatial evidence for an explicitly requested single group of objects.

Only compare measurements taken together. No inference of identity, contact,
ordering, task success or which action should come next.
"""

from __future__ import annotations

from itertools import combinations
from math import dist, isfinite


def grouping(sightings, expected):
    """Describe one measurement batch, using XY distances in object widths."""
    if type(expected) is not int or expected < 2:
        raise ValueError("expected group size must be an integer >= 2")
    if len(sightings) != expected:
        return dict(status="unknown", reason="coverage", observed=len(sightings))
    points = {}
    widths = {}
    warnings = []
    signatures = set()
    for key, item in sightings.items():
        center, size = item.get("center"), item.get("size")
        if not center or not size or len(center) < 2 or len(size) < 2:
            return dict(status="unknown", reason="missing_geometry")
        xy, footprint = tuple(center[:2]), tuple(size[:2])
        if not all(isinstance(x, (int, float)) and isfinite(x) for x in xy + footprint) or min(footprint) <= 0:
            return dict(status="unknown", reason="invalid_geometry")
        signature = (tuple(center), tuple(size))
        if signature in signatures:
            return dict(status="unknown", reason="duplicate_geometry")
        signatures.add(signature)
        points[key] = xy
        widths[key] = max(footprint)
        if item.get("warning"):
            warnings.append(key)

    # A connected set of near neighbours can form a chain. Never promote
    # proximity to support. Require a margin before reporting separation.
    groups = {key: {key} for key in points}
    ratios = {}
    for a, b in combinations(points, 2):
        ratio = dist(points[a], points[b]) / max(widths[a], widths[b])
        ratios[a, b] = ratio
        if ratio <= 0.65:
            merged = groups[a] | groups[b]
            for key in merged:
                groups[key] = merged
    components = sorted({tuple(sorted(g)) for g in groups.values()}, key=lambda g: (-len(g), g))
    cross = [r for (a, b), r in ratios.items() if groups[a] != groups[b]]
    result = dict(groups=components, warnings=warnings, min_gap_widths=round(min(cross), 3) if cross else None)
    if not cross:
        return dict(result, status="nearby")
    if min(cross) < 0.8:
        return dict(result, status="unknown", reason="borderline")
    isolated = []
    if len(components) == 2 and len(components[0]) > 1 and len(components[1]) == 1:
        isolated = list(components[1])
    return dict(result, status="separated", isolated=isolated)


class GroupObserver:
    """Evaluate only the latest uninterrupted batch in each cell."""

    def __init__(self, expected):
        self.expected = expected
        self.batch = {}

    def event(self, e):
        if e.get("dry_run"):
            return
        if e["kind"] in ("goto", "both", "gripper", "home", "wait", "carry") or e.get("dropped"):
            self.batch.clear()
        elif e["kind"] == "measure" and e.get("id"):
            key = str(e["id"])
            if e.get("found"):
                self.batch[key] = e
            else:
                self.batch.pop(key, None)

    def snapshot(self):
        row = grouping(self.batch, self.expected)
        self.batch.clear()
        return row
