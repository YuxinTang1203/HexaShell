"""Paired pinhole experiment on native silhouette fitting, without IK or model calls.

Run with PYTHONPATH=.:tests OPENBLAS_NUM_THREADS=1 python bench/view_geometry.py
"""

import csv
import math
import sys
from statistics import median

import cv2
import numpy as np
from fakes import FakeTable
from test_vision import _hover_q, on_table

from hexashell.vision import hull
from hexashell.vision.cameras import WRIST_FOCAL, Camera


def wrist(point, tilt, azimuth, distance, name="right_wrist"):
    # Local +z points from object towards the camera, local +y is image up.
    t, a = map(math.radians, (tilt, azimuth))
    z = np.array([math.cos(a) * math.sin(t), math.sin(a) * math.sin(t), math.cos(t)])
    x = np.array([-math.sin(a), math.cos(a), 0])
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    pose[:3, 3] = point + distance * z
    return Camera(name, WRIST_FOCAL, pose)


def configurations(table, center):
    cams = table.cameras()
    head, native = cams["head"], cams["right_wrist"]
    yield "default", [head, native]
    # Even padding keeps every original pixel ray, focal length and pose fixed.
    yield "expanded", [head, Camera(native.name, native.focal, native.pose, height=native.height + 256)]
    delta = native.position - center
    az = math.degrees(math.atan2(delta[1], delta[0]))
    distance = np.linalg.norm(delta)
    native_tilt = math.degrees(math.acos(delta[2] / distance))
    centered = wrist(center, native_tilt, az, distance)
    yield "centered", [head, centered]
    # Preserve the native image x direction projected on the new image plane.
    pose = centered.pose.copy()
    y = np.cross(pose[:3, 2], native.pose[:3, 0])
    pose[:3, 1] = y / np.linalg.norm(y)
    pose[:3, 0] = np.cross(pose[:3, 1], pose[:3, 2])
    yield "centered-native-roll", [head, Camera(native.name, native.focal, pose)]
    for angle in (0, 15, 19, 20, 21, 25, 30, 45, 60):
        for rotation in (0, 90):
            yield f"{angle}deg-turn{rotation}", [head, wrist(center, angle, az + rotation, distance)]
    yield "pair45", [wrist(center, 45, az, distance), wrist(center, 45, az + 90, distance, "left_wrist")]


def trial(table, box, cams):
    sights = []
    for camera in cams:
        # Crop the *same* full rendering for the default comparison.
        if camera.name == "right_wrist" and camera.height == 480:
            full = Camera(camera.name, camera.focal, camera.pose, height=736)
            pixels = table.render(full)[128:-128]
        else:
            pixels = table.render(camera)
        mask = np.all(pixels == box.color, axis=2)
        if not mask.any():
            return {}
        sights.append(hull.Sight(camera.name, camera, mask))
    fit = hull.shape(sights)
    if fit.center is None:
        return {}
    return {
        "edge": any(not s.whole for s in sights),
        "xy": 1000 * math.dist(fit.center[:2], box.center[:2]),
        "z": 1000 * abs(fit.center[2] - box.center[2]),
        "length": 1000 * abs(fit.size[0] - box.size[0]),
        "width": 1000 * abs(fit.size[1] - box.size[1]),
        "height": 1000 * abs(fit.size[2] - box.size[2]),
        "yaw": None if fit.round or fit.yaw is None else abs((fit.yaw - box.yaw_deg + 90) % 180 - 90),
    }


def run():
    cv2.setNumThreads(1)
    table = FakeTable([], start_q={"right": _hover_q("right", (0.28, -0.14)), "left": np.zeros(6)})
    for yaw in range(0, 180, 15):
        box = on_table((0.18, -0.08), (0.095, 0.075, 0.035), yaw)
        table.boxes = [box]
        for name, cams in configurations(table, np.array(box.center)):
            yield dict(config=name, rotation=yaw, **trial(table, box, cams))


if __name__ == "__main__":
    rows = list(run())
    metrics = ["xy", "z", "length", "width", "height", "yaw"]
    writer = csv.DictWriter(sys.stdout, ["config", "rotation", "edge", *metrics])
    writer.writeheader()
    writer.writerows(rows)
    for name in dict.fromkeys(r["config"] for r in rows):
        group = [r for r in rows if r["config"] == name]
        summary = {}
        for key in metrics:
            values = [r[key] for r in group if r.get(key) is not None]
            summary[key] = round(median(values), 2) if values else None
            if len(values) != len(group):
                summary[key + "_missing"] = len(group) - len(values)
        print(name, summary, file=sys.stderr)
