"""Fixed native GAPH stacking script; simulator truth is used only for scoring."""

import argparse
import json
import math
import tempfile

import mujoco as mj
import numpy as np
from policy import CONTACT, FAST, PICKUP
from run import ROOT, Kernel, OutlinesByColour, Scene, native
from table import TABLE_Z, PhysicsTable, RigidBox

OUT = ROOT / "results" / "gaph_stack"


class StackTable(PhysicsTable):
    def __init__(
        self,
        base_xy=(0.18, -0.08),
        base_size=(0.095, 0.075, 0.035),
        base_yaw=20.0,
        **opts,
    ):
        super().__init__(**opts)
        self.instruction = "Stack the red block on top of the blue block."
        center = (*base_xy, TABLE_Z + base_size[2] / 2)
        # Extend the original contact rig without fixing the second block to the table.
        with tempfile.TemporaryDirectory(dir=OUT) as folder:
            path = folder + "/rig.xml"
            mj.mj_saveLastXML(path, self.model)
            spec = mj.MjSpec.from_file(path)
        angle = math.radians(base_yaw) / 2
        b = spec.worldbody.add_body(
            name="blue", pos=center, quat=[math.cos(angle), 0, 0, math.sin(angle)]
        )
        b.add_freejoint()
        b.add_geom(
            name="blue",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=np.array(base_size) / 2,
            mass=0.45,
        )
        finger_names = {self.model.geom(i).name: v for i, v in self.ids.items()}
        self.model = spec.compile()
        old = self.data
        self.data = mj.MjData(self.model)
        self.data.qpos[:16] = old.qpos
        self.data.ctrl[:] = old.ctrl
        self.ids = {self.model.geom(name).id: v for name, v in finger_names.items()}
        self.block = self.model.geom("red").id
        self.support = self.model.geom("blue").id
        self.blue = RigidBox("blue block", center, base_size, color=(30, 50, 220))
        self.boxes.append(self.blue)
        self.refresh()

    def refresh(self):
        row = super().refresh()
        if not hasattr(self, "blue"):
            return row
        d = self.data
        blue = d.body("blue")
        self.blue.center = tuple(blue.xpos)
        self.blue.rotation = blue.xmat.copy().reshape(3, 3)
        local = (self.red.corners() - blue.xpos) @ self.blue.rotation
        margin = np.min(
            np.asarray(self.blue.size[:2]) / 2 - np.max(abs(local[:, :2]), axis=0)
        )
        contacts = [set(map(int, c.geom)) for c in d.contact]
        angle = self.blue.rotation.T @ self.red.rotation
        dyaw = (math.degrees(math.atan2(angle[1, 0], angle[0, 0])) + 90) % 180 - 90
        row.update(
            angle_error_deg=dyaw,
            offset_mm=1000 * math.dist(self.red.center[:2], self.blue.center[:2]),
            support_gap_mm=1000 * float(local[:, 2].min() - self.blue.size[2] / 2),
            blue_xyz=self.blue.center,
            blue_speed=float(np.linalg.norm(d.qvel[14:17])),
            blue_up=float(self.blue.rotation[2, 2]),
            margin_mm=float(margin * 1000),
            support_contact={self.block, self.support} in contacts,
            base_on_table={self.support, self.model.geom("table").id} in contacts,
        )
        return row


MEASURE = """
import math,json
o=robot.measure('red')
b=robot.measure('blue')
details=robot.task_geometry(o,'stack',reference=b)
print(json.dumps(dict(geometry=details, target_on=o.on, base_on=b.on, warnings=[o.warning,b.warning])))
"""
TRANSFER = """
assert details["status"]=="estimated" and details["placement_margin_m"] > details["tolerance_m"]
goal=details["placement_center_xyz"]
dyaw=details.get('axis_correction_deg',0)
dx,dy=[a-b for a,b in zip(m2.at[:2],o.center[:2])]
c,s=math.cos(math.radians(dyaw)),math.sin(math.radians(dyaw))
target=[goal[0]+c*dx-s*dy,goal[1]+s*dx+c*dy]
target[0]+=bias_m*math.cos(math.radians(yaw+dyaw))
target[1]+=bias_m*math.sin(math.radians(yaw+dyaw))
height=goal[2]+m2.at[2]-o.center[2]+.004
carry=robot.goto('right',[*target,lifted.at[2]],yaw=yaw+dyaw,path='line')
lower=robot.goto('right',[*target,height],path='line')
robot.gripper('right','open')
robot.wait(4)
robot.goto('right',by=(0,0,.105),path='line')
robot.wait(6)
print(json.dumps(dict(target=target,height=height,carry=carry.reached,lower=lower.reached)))
"""
VERIFY = """
b=robot.measure(b)
o=robot.measure(o)

v=robot.task_geometry(o,'verify_placement',reference=b)
print(json.dumps(dict(geometry=v, target_on=o.on, base_on=b.on, warnings=[o.warning,b.warning])))
"""


def run(bias_mm=0, view=None, **opts):
    OUT.mkdir(parents=True, exist_ok=True)
    table = StackTable(**opts)
    scene = Scene("http://fake", client=OutlinesByColour(table))
    robot, host, _, _ = native.__wrapped__((scene, table))

    def act(action):
        table.apply(action)
        return table.step + 1, table.obs()

    host.bridge.act = act
    result = {"opts": opts, "bias_mm": bias_mm, "phases": {}}
    verify = VERIFY
    if view is not None:
        result["view"] = view
        x, y, z, pitch, yaw = view
        verify = f"robot.goto('right',{[x, y, z]!r},pitch={pitch},yaw={yaw})\n" + VERIFY
    stages = (
        ("measure", MEASURE),
        ("contact", FAST + CONTACT),
        ("lift", PICKUP),
        ("transfer", f"bias_m={bias_mm / 1000!r}\n" + TRANSFER),
        ("verify", verify),
    )
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        kernel = Kernel(tmp, robot._call, research="gaph")
        try:
            kernel.start()
            for name, code in stages:
                cell = kernel.run(code)
                result["phases"][name] = table.step
                if cell.error:
                    result["error"] = cell.error
                    break
                if cell.output:
                    result[name] = json.loads(cell.output.strip().splitlines()[-1])
        finally:
            kernel.close()
            scene.close()
    result["history"] = hist = table.history
    p = result["phases"].get("lift", 0)
    result["lifted"] = bool(
        p >= 3
        and all(
            h["xyz"][2] > table.initial[2] + 0.075 and len(h["pads"]) == 2
            for h in hist[p - 3 : p]
        )
    )
    result["stacked"] = (
        result["lifted"]
        and "transfer" in result
        and all(
            not h["pads"]
            and h["up"] > 0.98
            and h["blue_up"] > 0.98
            and h["speed"] < 0.01
            and h["blue_speed"] < 0.01
            and h["support_contact"]
            and h["base_on_table"]
            and abs(h["support_gap_mm"]) < 2
            and h["tcp"][2] > h["xyz"][2] + 0.07
            for h in hist[-5:]
        )
    )
    result["full_support"] = result["stacked"] and all(
        h["margin_mm"] > 0 for h in hist[-5:]
    )
    result["aligned"] = result["full_support"] and all(
        h["offset_mm"] < 10 and abs(h["angle_error_deg"]) < 5 for h in hist[-5:]
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--suite", action="store_true")
    options.add_argument("--views", action="store_true")
    args = parser.parse_args()
    runs = [{}]
    if args.suite:
        runs += [
            {"base_yaw": 0},
            {"base_yaw": 35},
            {"base_size": (0.11, 0.09, 0.04)},
            {"base_size": (0.13, 0.105, 0.035), "base_xy": (0.17, -0.075)},
            {"base_size": (0.12, 0.08, 0.03), "base_yaw": 0},
            {"bias_mm": 28},
            {"bias_mm": 70},
        ]
    if args.views:
        runs = [
            {"view": v}
            for v in [
                [0.18, -0.08, 1.0, 90, -70],
                [0.25, -0.08, 0.97, 90, -70],
                [0.16, -0.16, 0.96, 90, 0],
                [0.18, -0.08, 0.97, 90, 20],
                [0.18, -0.17, 0.94, 60, 0],
                [0.18, -0.14, 0.97, 70, 0],
                [0.28, -0.14, 0.98, 90, -70],
            ]
        ]
    rows = []
    for settings in runs:
        r = run(**settings)
        rows.append(r)
        g = r.get("measure", {}).get("geometry", {})
        v = r.get("verify", {}).get("geometry", {})
        f = r["history"][-1] if r["history"] else {}
        print(
            settings,
            g.get("status"),
            round(g.get("placement_margin_m", 0) * 1000, 1),
            round(g.get("axis_correction_deg", 0), 1),
            r["stacked"],
            r["full_support"],
            r["aligned"],
            round(f.get("margin_mm", 0), 1),
            v.get("placement_consistent"),
            v.get("reason"),
            r.get("error", "")[-120:],
            flush=True,
        )
    path = OUT / (
        "suite.json" if args.suite else "views.json" if args.views else "smoke.json"
    )
    path.write_text(
        json.dumps(rows if args.suite or args.views else rows[0], allow_nan=False)
        + "\n"
    )
