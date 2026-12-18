from types import SimpleNamespace

import numpy as np
import pytest

from hexashell.robot.results import Move, Status, Thing
from hexashell.runtime.inline import annotate
from hexashell.runtime.queries import Queries


def measurement(q, i, center, review=None):
    q.shadow.event(
        {
            "id": i,
            "kind": "measure",
            "found": True,
            "center": center,
            "size": (0.04, 0.04, 0.04),
            "step": 3,
            "seq": 4,
            "views": ["head", "right_wrist"],
            "on": "table",
            "err_mm": 2,
            "yaw": 0,
            "identity_review": review,
            "visual_reference": 2,
        }
    )


def test_identity_and_progress_share_evidence():
    q = Queries("openvl,pos", inline=True)
    host = SimpleNamespace(snap=SimpleNamespace(seq=4, step=3, pictures_behind=0))
    t = Thing(1, "red", True, (0, 0, 0.90), top=0.92, step=3, seq=4)
    measurement(
        q,
        1,
        t.center,
        {
            "status": "unverified",
            "reason": "peer_observation_gap",
            "displacement_mm": 4,
            "baseline_seq": 2,
        },
    )
    measurement(q, 2, (0, 0, 0.86))
    annotate(q, host, "measure", t, {})
    assert (t.identity, t.identity_reason, t.displacement) == (
        "unverified",
        "peer_observation_gap",
        4,
    )
    assert "delta=4mm" in str(t)
    q.ask(host.snap, "pos", 1, 2, operation="remember", goal="pair")
    status = Status(3, 100, {})
    annotate(q, host, "state", status, {})
    assert status.progress[0]["current"] == "unknown"
    assert status.progress[0]["reason"] == "identity disputed"
    assert "identity disputed" in str(status)
    assert status.progress[0]["candidate"] == {
        "on": "table",
        "xy_mm": 0.0,
        "weak": False,
    }
    # The next frame must not present the old candidate as current.
    host.snap.seq += 1
    annotate(q, host, "state", status, {})
    assert status.progress[0]["current"] == "unknown"
    assert "candidate" not in status.progress[0]


@pytest.mark.parametrize("height,clear", [(0.83, False), (0.94, True)])
def test_preview_is_conditional_and_never_blocks(height, clear):
    q = Queries("gaph", inline=True)
    start = (0.0, 0.0, height)
    measurement(q, 1, start)
    measurement(q, 2, (0.1, 0.0, 0.83))
    pose = np.eye(4)
    pose[:3, 3] = start
    host = SimpleNamespace(
        snap=SimpleNamespace(step=5, seq=6, pictures_behind=0),
        driver=SimpleNamespace(holding=lambda a: True, grasp_pose=lambda a: pose),
        scene=SimpleNamespace(
            carried={"right": {1: pose}},
            records={1: object()},
            _carrier=lambda k: "right",
            _solid_now=lambda k, r: np.array([start]),
        ),
    )

    def run(**kwargs):
        m = Move(
            "right",
            True,
            False,
            (0.2, 0.0, height),
            (90.0, 0.0, 0.0),
            start,
            (90.0, 0.0, 0.0),
            dry_run=True,
        )
        annotate(q, host, "goto", m, dict(dry_run=True, path="line", **kwargs))
        return m

    m = run()
    assert m.reachable and m.clearance_stale and m.clearance_sources == {"2": 3}
    assert (m.clearance > 0) == clear
    assert "historical" in str(m)
    assert run(yaw=20).clearance is None
    host.scene.carried["right"] = {}
    assert run().clearance is None


def test_inline_list_entry_refreshes_without_modifying_measurement_history(tmp_path):
    from hexashell.kernel.host import Kernel
    from hexashell.robot.results import ThingList
    from hexashell.xpl.session import RoboDojoSession

    s = RoboDojoSession(None, {})
    s.inline = True
    snap = SimpleNamespace(seq=1, step=0, pictures_behind=0)
    identity = ["consistent"]

    def dispatch(name, args, kwargs):
        if name == "things":
            return ThingList(
                [Thing(1, "red", True, (0.1, 0.2, 0.8), 0.82, seq=1, step=0)]
            )
        assert name == "measure"
        snap.seq += 1
        snap.step += 1
        return Thing(
            1,
            "red",
            True,
            (snap.seq / 10, 0.2, 0.8),
            0.82,
            seq=snap.seq,
            step=snap.step,
            identity=identity[0],
        )

    s.host = SimpleNamespace(dispatch=dispatch, snap=snap)
    k = Kernel(tmp_path, s.dispatch, observation_frame=s.observation_frame)
    try:
        result = k.run("""obj = robot.things[0]
before = obj.snapshot()
robot.measure(obj)
assert obj.current and obj.center[0] == .2
assert not before.current and before.center[0] == .1
first = robot.measure(obj)
robot.measure(obj)
assert obj.center[0] == .4 and first.center[0] == .3 and not first.current""")
        assert not result.error, result.error
        identity[0] = "unverified"
        result = k.run("""robot.measure(obj)
assert obj.current and obj.center[0] == .5 and obj.identity == 'unverified'
assert before.center[0] == .1""")
        assert not result.error, result.error
        identity[0] = "conflict"
        result = k.run("""candidate = robot.measure(obj)
assert candidate.current and candidate.identity == 'conflict'
assert candidate.center[0] == .6 and obj.center[0] == .5 and not obj.current""")
        assert not result.error, result.error
    finally:
        k.close()


def test_native_note_consumed_once_and_no_extra_calls():
    from hexashell.robot.results import Grip
    from hexashell.xpl.session import RoboDojoSession

    s = RoboDojoSession(None, {})
    calls = []

    def dispatch(name, args, kwargs):
        calls.append(name)
        return Grip("right", 0, 0, False, goal=0)

    s.host = SimpleNamespace(dispatch=dispatch)
    s.dispatch("gripper", ("right", 0), {})
    assert s.cell_note() is None
    s.inline = True
    s.dispatch("gripper", ("right", 0), {})
    assert "holding=False" in s.cell_note()
    assert s.cell_note() is None
    assert calls == ["gripper", "gripper"]


def test_overflight_with_grasp_offset_and_uncertainty():
    from hexashell.runtime.research.gaph import overflight

    obstacle = {"center": (0, 0, 0.8), "size": (0.04, 0.04, 0.04), "err_mm": 2}
    limits = overflight({"err_mm": 1}, 0.78, 0.81, {"base": obstacle})
    assert limits == {"base": 0.853}
