"""Short native PoS checks with a real SAM3 server on synthetic RGB images."""

import json
import os
import tempfile
from types import SimpleNamespace

import numpy as np
from test_vision import FakeTable, Scene, _Host, _hover_q, on_table

from hexashell.robot.query_proxy import PoS, Robot
from hexashell.runtime.queries import Queries
from hexashell.runtime.records import _plain
from hexashell.state import parse_obs
from hexashell.xpl.session import RoboDojoSession

URL = os.getenv("SAM3_URL", "http://127.0.0.1:18300")


def stack(angle, noun, hover=False):
    base = on_table(
        (0.05, -0.05), (0.10, 0.08, 0.04), angle, "green block", (40, 190, 40)
    )
    top = on_table(
        (0.05, -0.05), (0.05, 0.04, 0.04), angle, "blue block", (40, 60, 200)
    )
    floor = top.center
    top.center = (*floor[:2], floor[2] + base.size[2])
    table = FakeTable(
        [top, base],
        start_q={"right": _hover_q("right", floor[:2]), "left": np.zeros(6)}
        if hover
        else None,
    )
    scene = Scene(URL)
    scene.bind(_Host(table))
    q = Queries("openvl,pos")
    pos = PoS(Robot(lambda name, args, kw: q.ask(scene.host.snap, *args, **kw)))

    def read(x):
        a = scene.measure(x)
        q.observe(a, scene.host.snap, scene)
        return a

    try:
        b = read("green" + noun)
        a = read("blue" + noun)
        if not (a.found and b.found and a.id != b.id):
            return {"angle": angle, "initial": "missing or merged"}
        start = pos.remember("stack", objects=[a, b])
        near = pos.remember("near", relation="near", objects=[a, b], radius=0.1)
        table.step += 1
        base.center = (-0.105, -0.05, base.center[2])
        top.center = floor
        scene.host.snap = parse_obs(table.obs(), 2)
        stale = pos.check("stack")
        br = read(b)
        ar = read(a)
        return {
            "angle": angle,
            "prompt": noun,
            "hover": hover,
            "top": [a.id, a.center_xyz, a.size],
            "base": [b.id, b.center_xyz, b.size],
            "initial": start,
            "near_before": near,
            "near_after": pos.check("near"),
            "stale": stale,
            "after": pos.check("stack"),
            "found": [br.found, ar.found],
            "native_on": [a.on, ar.on],
        }
    finally:
        scene.close()


def attempts(tmp):
    from recovery_pair import fixture

    c = fixture(0, tmp)
    t = c["t"]
    scene = Scene(URL)
    s = RoboDojoSession(None, {})
    events = []
    s.rec = SimpleNamespace(event=events.append)
    s.host = c["RobotHost"](
        c["NS"](over=False, act=c["act"]),
        parse_obs(t.obs(), 1),
        scene=scene,
        speed=c["ik"].speed_named("v2"),
    )
    s.queries = Queries("openvl,gaph,pos")
    robot = Robot(s.dispatch)
    pos = PoS(robot)
    try:
        a = robot.measure("red block")
        plan = robot.query("gaph", a, operation="grasp", arm="right")
        if plan["status"] != "candidate":
            return {"plan": plan}
        for dz in (0.02, 0.01, 0):
            p = dict(plan["pregrasp"])
            x, y, z = p["xyz"]
            p["xyz"] = (x, y, z + dz)
            robot.goto(**p, dry_run=True)
            robot.goto(**p)
            robot.gripper("right", "close")
        return {
            "center": a.center_xyz,
            "closes": pos.history(action="gripper"),
            "history": pos.history(),
            "errors": [e for e in events if e["kind"] == "query_capture_error"],
        }
    finally:
        scene.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print(
            json.dumps(
                _plain(
                    {
                        "stack": [
                            stack(a, n, h)
                            for n, h in (
                                (" block", False),
                                ("", False),
                                (" block", True),
                            )
                            for a in (0, 20, 45)
                        ],
                        "attempts": attempts(tmp),
                    }
                ),
                indent=2,
            )
        )
