"""Fixed objects, two time-separated wrist views, shared head and a joint-fit reference."""

import argparse
import json
from math import atan2, degrees, hypot

import cv2
import numpy as np
from fakes import FakeTable
from test_vision import on_table
from view_geometry import wrist

from hexashell.vision import hull


def capture(table, box, cameras):
    sights = []
    for camera in cameras:
        pixels = table.render(camera)
        mask = np.all(pixels == box.color, axis=2)
        if not mask.any():
            return None
        sights.append(hull.Sight(camera.name, camera, mask))
    fit = hull.shape(sights)
    if fit.center is None:
        return None
    framing = {}
    for s in sights:
        x, y, z = s.camera.position - np.array(fit.center)
        framing[s.cam] = {
            "edges": [] if s.whole else ["edge"],
            "from_vertical_deg": round(degrees(atan2(hypot(x, y), z)), 1),
        }
    return {
        "views": fit.views,
        "framing": framing,
        "center": np.round(fit.center, 4).tolist(),
        "size": np.round(fit.size, 4).tolist(),
        "err_mm": round(fit.err_mm, 1),
        "round": bool(fit.round),
        "yaw": fit.yaw,
        "explained": fit.explained,
    }


def run(offset=False):
    cv2.setNumThreads(1)
    table = FakeTable([])
    head = table.cameras()["head"]
    dimensions = [(60, 40, 25), (105, 55, 35), (55, 40, 75), (85, 65, 50)]
    angles = [(0, 45, 20), (12, 60, 100)]
    if offset:
        dimensions = [(75, 35, 30), (90, 50, 65), (70, 55, 20), (100, 70, 45)]
        angles = [(8, 50, 135), (15, 55, 235)]
    for dims in dimensions:
        for yaw in range(7, 180, 30):
            box = on_table((0.13, -0.055), tuple(x / 1000 for x in dims), yaw)
            table.boxes = [box]
            point = np.asarray(box.center)
            if offset:
                point += np.array([0.018, -0.011, 0.006])
            for tilt, oblique, azimuth in angles:
                top = wrist(point, tilt, azimuth, 0.32)
                side = wrist(point, oblique, azimuth, 0.32)
                joint = wrist(point, oblique, azimuth, 0.32, "left_wrist")
                yield {
                    "truth_mm": dims,
                    "yaw": yaw,
                    "angles": [tilt, oblique],
                    "top": capture(table, box, [head, top]),
                    "side": capture(table, box, [head, side]),
                    "joint": capture(table, box, [head, top, joint]),
                }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offset", action="store_true")
    for row in run(parser.parse_args().offset):
        print(json.dumps(row, allow_nan=False), flush=True)
