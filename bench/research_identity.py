"""Adapted from the research OpenVL identity challenge. Same native measurements for both arms of comparison."""

import math
import sys
from pathlib import Path

import numpy as np

from hexashell.runtime.evidence import measure
from hexashell.runtime.queries import Queries
from hexashell.runtime.world import Track
from hexashell.state import parse_obs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_vision import FakeTable, OutlinesByColour, Scene, _Host, _hover_q, on_table

CASES = (
    "static",
    "small_move",
    "large_move",
    "absent",
    "swap",
    "replace_blue",
    "replace_similar",
)


class TwinOutlines(OutlinesByColour):
    """Separate disconnected instances of exactly the same RGB in this fixture."""

    def segment(self, image, *, points=None, **kwargs):
        import cv2
        from test_vision import Segment

        matches = super().segment(image, points=points, **kwargs)
        if not matches:
            return []
        m = matches[0]
        _, labels, stats, _ = cv2.connectedComponentsWithStats(m.mask.astype(np.uint8))
        return [
            Segment(
                mask=labels == i,
                score=m.score,
                box=(x, y, x + w - 1, y + h - 1),
                area=n,
            )
            for i, (x, y, w, h, n) in enumerate(stats[1:], 1)
            if n >= 30
            and (
                points is None or labels[round(points[0][1]), round(points[0][0])] == i
            )
        ]


def trial(key):
    angle, case = key
    target = on_table(
        (0.05, 0.02), (0.05, 0.035, 0.05), angle, "red block", (200, 40, 40)
    )
    similar = case in (
        "replace_similar",
        "swap_similar",
        "swap_twin",
        "static_similar",
        "static_twin",
    )
    other = on_table(
        (-0.055, 0.02),
        target.size,
        angle,
        "red block" if similar else "blue block",
        target.color
        if case.endswith("_twin")
        else (195, 45, 45)
        if similar
        else (40, 60, 200),
    )
    table = FakeTable(
        [target] if case == "replace_similar" else [target, other],
        start_q={"left": _hover_q("left", target.center[:2]), "right": np.zeros(6)},
    )
    scene = Scene(
        "http://fake",
        client=(TwinOutlines if case.endswith("_twin") else OutlinesByColour)(table),
    )
    scene.bind(_Host(table))
    try:
        first = scene.measure("red block")
        q = Queries("openvl")
        q.observe(first, scene.host.snap, scene)
        before = measure(first, scene.host.snap, scene)
        if (
            first.found
            and case in ("swap_similar", "swap_twin", "static_similar", "static_twin")
            and first.center[0] < 0
        ):
            target, other = other, target
        assert first.found and math.dist(first.center[:2], target.center[:2]) < (
            0.015 if case.endswith("_twin") else 0.008
        ), (case, angle, first)
        if case in ("small_move", "large_move"):
            target.center = (
                target.center[0] + (0.012 if case == "small_move" else 0.070),
                *target.center[1:],
            )
        if case == "absent":
            table.boxes = []
        if case.startswith("swap"):
            target.center, other.center = other.center, target.center
        if case.startswith("replace"):
            other.center = target.center
            table.boxes = [other]
        table.step += 1
        scene.host.snap = parse_obs(table.obs(), 2)
        again = scene.measure(first)
        q.observe(again, scene.host.snap, scene)
        live = q.ask(scene.host.snap, "openvl", first.id)
        after = measure(again, scene.host.snap, scene)
        track = Track()
        track.observe(before, False, openvl=True)
        track.observe(after, False, openvl=True)
        review = track.review or {}
        assert not again.found or again.seq > first.seq
        colours = {}
        for cam, m in again.masks.items():
            pixels = scene.host.snap.images[cam][m.pixels]
            colours[cam] = float(np.mean(np.all(pixels == target.color, axis=1)))
        actual = target in table.boxes
        if not again.found:
            kind = "miss" if actual else "correct_missing"
        elif (
            actual
            and math.dist(again.center[:2], target.center[:2]) < 0.015
            and colours
            and min(colours.values()) > 0.9
            and again.id == first.id
        ):
            kind = "correct"
        else:
            kind = "false_match"
        return {
            "case": case,
            "yaw": angle,
            "native": kind,
            "legacy": track.visual,
            "live": live,
            "status": review.get("status"),
            "reason": review.get("reason"),
        }
    finally:
        scene.close()


def run():
    return [trial((yaw, case)) for yaw in (0, 20, 45, 75) for case in CASES]


if __name__ == "__main__":
    import json

    rows = run() + [
        trial((yaw, case))
        for case in ("swap_similar", "swap_twin", "static_similar", "static_twin")
        for yaw in (0, 20, 45, 75)
    ]
    print(json.dumps(rows, indent=2))
