"""CPU contact rig. Prescribed wrist tracking, finite-force pads, free rigid block."""

import numpy as np
import mujoco as mj
from fakes import FakeTable, Box, TABLE_Z
from test_vision import _hover_q
from hexashell.research.gaph.validation import _FINGER


def vec(values):
    return " ".join(map(str, values))


class RigidBox(Box):
    def corners(self):
        return (super().corners() - self.center) @ self.rotation.T + self.center


def build(size, mass, friction, force):
    fingers = []
    motors = []
    for name, side in [("a", 1), ("b", -1)]:
        shapes = []
        for j, (lo, hi, w, h) in enumerate(_FINGER):
            shapes.append(
                f'<geom name="{name}{j}" type="box" pos="{(lo + hi) / 2} {side * w / 2} 0" size="{(hi - lo) / 2} {w / 2} {h}" mass=".0162" friction="{friction} .001 .0001" priority="1"/>'
            )
        fingers.append(
            f'<body name="{name}" gravcomp="1"><joint name="{name}" type="slide" axis="0 {side} 0" range="0 .04435" damping="0"/>{"".join(shapes)}</body>'
        )
        motors.append(f'<position joint="{name}" kp="2300" kv="100" forcerange="-{force} {force}"/>')
    return mj.MjModel.from_xml_string(f"""
    <mujoco>
      <option timestep=".001" cone="elliptic" integrator="implicitfast" iterations="60" impratio="10"/>
      <default><geom solref=".004 1" solimp=".95 .99 .001" condim="4" friction=".6 .001 .0001"/></default>
      <worldbody>
        <geom type="plane" friction=".8 .001 .0001" size="1 1 .05" pos="0 0 {TABLE_Z}" name="table"/>
        <body name="tcp" gravcomp="1">
          <freejoint/><inertial pos="0 0 0" mass="1000" diaginertia="100 100 100"/>
          {"".join(fingers)}
        </body>
        <body name="red"><freejoint/><geom name="red" type="box" size="{vec(np.asarray(size) / 2)}" mass="{mass}"/></body>
      </worldbody>
      <contact><exclude body1="a" body2="b"/></contact>
      <actuator>{"".join(motors)}</actuator>
    </mujoco>""")


def hand(pose):
    q = np.zeros(7)
    q[:3] = pose[:3, 3]
    mj.mju_mat2Quat(q[3:], pose[:3, :3].flatten())
    return q


class PhysicsTable(FakeTable):
    def __init__(
        self, xy=(0.28, -0.14), size=(0.05, 0.035, 0.05), yaw=20.0, mass=0.20, friction=0.8, force=100.0
    ):
        self.red = RigidBox("red block", (*xy, TABLE_Z + size[2] / 2), size)
        super().__init__([self.red], start_q={"right": _hover_q("right", xy), "left": np.zeros(6)})
        self.model = build(size, mass, friction, force)
        self.data = d = mj.MjData(self.model)
        self.initial = np.array(self.red.center)
        self.goal = 0.04435
        self.history = []
        self.ids = {self.model.geom(f"{s}{i}").id: s for s in "ab" for i in range(len(_FINGER))}
        self.block = self.model.geom("red").id
        d.qpos[:7] = hand(self.tcp())
        d.qpos[7:9] = self.goal
        d.ctrl[:] = self.goal
        d.qpos[9:12] = self.initial
        angle = np.deg2rad(yaw) / 2
        d.qpos[12:16] = [np.cos(angle), 0, 0, np.sin(angle)]
        self.refresh()

    def tcp(self):
        return self.chains["right"].grasp_pose(self.q["right"])

    def refresh(self):
        d = self.data
        mj.mj_forward(self.model, d)
        self.red.center = tuple(d.qpos[9:12])
        self.red.rotation = d.body("red").xmat.copy().reshape(3, 3)
        contacts = set()
        for c in d.contact:
            if self.block in c.geom:
                contacts.update(self.ids[i] for i in c.geom if i in self.ids)
        return dict(
            step=self.step,
            xyz=list(self.red.center),
            pads=sorted(contacts),
            up=float(self.red.rotation[2, 2]),
            speed=float(np.linalg.norm(d.qvel[8:11])),
            gap=float(d.qpos[7:9].sum()),
            tcp=self.tcp()[:3, 3].tolist(),
        )

    def apply(self, action):
        d, m = self.data, self.model
        start = hand(self.tcp())
        super().apply(action)
        end = hand(self.tcp())
        command = float(action["right_ee_joint_state"][0])
        closing = command <= 0.05
        target = -0.00965 + 0.054 * command
        n = 40
        dt = m.opt.timestep
        vel = np.empty(6)
        vel[:3] = (end[:3] - start[:3]) / (n * dt)
        mj.mju_subQuat(vel[3:], end[3:], start[3:])
        vel[3:] /= n * dt
        frame = start.copy()
        d.ctrl[:] = np.clip(target, d.qpos[7:9] - 0.0108, d.qpos[7:9] + 0.0108)
        for _ in range(n):
            d.qpos[:7] = frame
            d.qvel[:6] = vel
            mj.mj_step(m, d)
            frame[:3] += dt * vel[:3]
            mj.mju_quatIntegrate(frame[3:], vel[3:], dt)
        d.qpos[:7] = end
        sample = self.refresh()
        self.history.append(sample)
        gap = sample["gap"]
        reading = (gap - 0.0023) / 0.1091 if closing else (gap + 0.0193) / 0.108
        self.grip["right"] = float(np.clip(reading, 0, 1))
