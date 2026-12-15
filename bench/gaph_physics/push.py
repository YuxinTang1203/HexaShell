"""Offline scripted pushes with independent MuJoCo scoring. No grasp or binding."""

import json
import math
import os
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import median
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "results/gaph_push"
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
from table import PhysicsTable, mj
from test_research_gaph import native
from test_vision import OutlinesByColour, Scene

from hexashell.kernel.host import Kernel

PLAN = """
import math
import json
import numpy as np

o = robot.measure('red block')
assert o.found and o.grip_yaw is not None and o.on_z is not None
w = robot.agp(o)
delta = np.asarray(goal) - o.center[:2]
travel = float(np.linalg.norm(delta))
u = np.array([*delta, 0.]) / travel
# Probe the rear contour at a low height in the requested push direction.
height = o.on_z + .016
section = w.grip_section([*o.center[:2],height], math.degrees(math.atan2(u[1],u[0])))
assert section["status"] == "estimated", section
origin = np.asarray(section["centered_xyz"]) - u * (section["projected_width_m"]/2)
trials = []
path = None
for pitch in [55,60,65,70,50]:
    c, s = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    # Tool X points along the stroke and Y down. The tool origin is on
    # the front corners of the two parallel pads (13 mm distal, 11 mm side).
    tool = [[c,s,0,.013], [0,0,1,0], [s,-c,0,.011], [0,0,0,1]]
    push = w.operation_path('push',origin,u,distance_m=travel,approach_m=.018,
                            tangent=[0,0,-1],steps=4,T_hand_tool=tool)
    stroke = push["waypoints"]
    def shift(leg, offset):
        return dict(leg, xyz=(np.asarray(leg["xyz"])+offset).tolist())
    above = shift(stroke[0],[0,0,.095])
    above['grip'] = .26
    back = shift(stroke[-1],-.018*u)
    retreat = shift(back,[0,0,.095])
    candidate = [above,*stroke,back,retreat]
    # Check the achieved tool positions after IK, including both ends of the stroke.
    rules=[dict(kind="point", point=(origin+t*u).tolist(), tolerance_m=.006, when=i)
           for i,t in [(2,0.), (len(candidate)-3,travel)]]
    preview = robot.check_path('right', candidate, target=o,T_hand_tool=tool,constraints=rules)
    trials.append(dict(pitch=pitch,status=preview['status'],reason=preview['reason'],leg=preview.get('leg')))
    if preview['status']=='estimated':
        path = candidate
        break
print(json.dumps(dict(measured=o.center, axis=u.tolist(), distance=travel, origin=origin.tolist(),
                      trials=trials, waypoints=path,preview=preview)))
"""
MOVE = """
if path:
    for i,leg in enumerate(path):
        move=robot.goto('right', **leg, contact=(2<=i<len(path)-1), gentle=True)
        assert move.ok, move
    robot.wait(6)
"""


def one(
    xy=(0.23, -0.19), yaw=0.0, direction=0.0, distance=0.06, size=(0.065, 0.052, 0.045)
):
    table = PhysicsTable(xy=xy, yaw=yaw, size=size)
    goal = [
        xy[i] + distance * f(math.radians(direction))
        for i, f in enumerate([math.cos, math.sin])
    ]
    scene = Scene("http://fake", client=OutlinesByColour(table))
    robot, host, _, _ = native.__wrapped__((scene, table))
    data = {
        "xy": xy,
        "goal": goal,
        "direction": direction,
        "yaw": yaw,
        "size": size,
        "distance": distance,
        "errors": [],
        "calls": Counter(),
        "legs": [],
    }
    # PhysicsTable normally samples pads only every 40 ms. Also count short
    # impulses at the 1 ms physics rate, without modifying any solver state.
    contact_ms = []
    step_physics = mj.mj_step

    def observe(model, state):
        step_physics(model, state)
        if any(
            table.block in c.geom and any(g in table.ids for g in c.geom)
            for c in state.contact
        ):
            contact_ms[-1] += 1

    def act(action):
        contact_ms.append(0)
        table.apply(action)
        return table.step + 1, table.obs()

    host.bridge.act = act

    def dispatch(name, args, kwargs):
        data["calls"][name] += 1
        assert name not in ("gripper", "both")
        if name == "goto":
            assert kwargs.get("grip") in (None, 0.26)
        value = robot._call(name, args, kwargs)
        if name == "goto":
            data["legs"].append(
                {
                    "at": value.at,
                    "step": table.step,
                    "contact": kwargs.get("contact"),
                    "ok": bool(value.ok),
                }
            )
        return value

    with tempfile.TemporaryDirectory() as temp, patch.object(mj, "mj_step", observe):
        k = Kernel(Path(temp) / "cells", dispatch, research="gaph")
        try:
            k.start()
            for stage, code in [("plan", f"goal={goal!r}\n" + PLAN), ("motion", MOVE)]:
                res = k.run(code)
                if res.error:
                    data["errors"].append([stage, res.error])
                    break
                if stage == "plan":
                    data["plan"] = json.loads(res.output)
        finally:
            k.close()
            scene.close()
    hist = table.history
    data["history"] = hist
    data["end"] = list(table.red.center)
    data["steps"] = table.step
    data["contact_steps"] = sum(bool(h["pads"]) for h in hist)
    data["final_mm"] = round(math.dist(table.red.center[:2], goal) * 1000, 3)
    data["contact_ms"] = contact_ms
    data["start"] = table.initial.tolist()
    data["success"] = bool(
        not data["errors"]
        and sum(contact_ms)
        and len(hist) >= 3
        and all(
            not h["pads"]
            and h["up"] > 0.98
            and abs(h["xyz"][2] - table.initial[2]) < 0.002
            and h["speed"] < 0.01
            and math.dist(h["xyz"][:2], goal) < 0.01
            for h in hist[-3:]
        )
    )
    return data


LAYOUTS = [
    ((0.23, -0.19), 0.0, (0.065, 0.052, 0.045)),
    ((0.28, -0.14), 20.0, (0.05, 0.035, 0.05)),
    ((0.25, -0.17), -35.0, (0.06, 0.04, 0.05)),
    ((0.30, -0.11), 55.0, (0.07, 0.045, 0.055)),
]
DIRECTIONS = list(range(0, 360, 45))


def trial(key):
    index, angle = key
    xy, yaw, size = LAYOUTS[index]
    r = one(xy=xy, yaw=yaw, direction=angle, size=size)
    rad = math.radians(angle)
    dx, dy = [(a - b) * 1000 for a, b in zip(r["end"], r["goal"])]
    r["layout"] = index
    r["along_mm"] = round(dx * math.cos(rad) + dy * math.sin(rad), 3)
    r["lateral_mm"] = round(dy * math.cos(rad) - dx * math.sin(rad), 3)
    r["yaw_offset_deg"] = round(abs((yaw - angle + 45) % 90 - 45), 3)
    if r["success"]:
        category = "passed"
    elif r["errors"]:
        category = "error_" + r["errors"][0][0]
    elif not r["plan"]["waypoints"]:
        category = "path_rejected"
    elif not sum(r["contact_ms"]):
        category = "no_contact"
    elif any(h["up"] <= 0.98 for h in r["history"][-3:]):
        category = "tipped"
    elif abs(r["lateral_mm"]) > abs(r["along_mm"]):
        category = "lateral"
    elif r["along_mm"] < 0:
        category = "short"
    else:
        category = "overshoot"
    r["outcome"] = category
    print(
        index,
        angle,
        category,
        r["final_mm"],
        r["along_mm"],
        r["lateral_mm"],
        sum(r["contact_ms"]),
        flush=True,
    )
    return r


def summary(rows):
    return {
        "cases": len(rows),
        "passes": sum(r["success"] for r in rows),
        "outcomes": Counter(r["outcome"] for r in rows),
        "median_final_mm": round(median(r["final_mm"] for r in rows), 3),
    }


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        rows = list(
            pool.map(trial, [(i, d) for i in range(len(LAYOUTS)) for d in DIRECTIONS])
        )
    assert all(len(r["history"]) == r["steps"] == len(r["contact_ms"]) for r in rows)
    report = {
        "summary": summary(rows),
        "by_layout": {
            i: summary([r for r in rows if r["layout"] == i])
            for i in range(len(LAYOUTS))
        },
        "by_direction": {
            d: summary([r for r in rows if r["direction"] == d]) for d in DIRECTIONS
        },
        "rows": rows,
        "mujoco": mj.__version__,
        "source_sha256": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__), HERE / "table.py"]
        },
    }
    print(report["summary"])
    (OUT / "push.json").write_text(json.dumps(report, allow_nan=False) + "\n")
