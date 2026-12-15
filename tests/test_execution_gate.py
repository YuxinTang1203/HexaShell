"""The execution gate checks actual arm receipts and never issues native actions."""

from types import SimpleNamespace

import pytest

from hexashell.geometry import homogeneous
from hexashell.kernel.host import CallFailed
from hexashell.motion.pose import rotation_of
from hexashell.research.execution_gate import ExecutionGate
from hexashell.research.operation import Operations


def call(name="goto", stateful=False, **summary):
    return {"name": name, "stateful": stateful, "summary": summary, "error": None}


@pytest.fixture
def scene():
    log = []
    poses = {
        a: homogeneous(rotation_of(90, 0, 0), (x, 0.0, 0.8)) for a, x in (("left", -0.2), ("right", 0.2))
    }
    driver = SimpleNamespace(
        grasp_pose=poses.get,
        holding=lambda arm: True,
        carrying=lambda arm: False,
        alias=dict.fromkeys(poses),
        aim=dict.fromkeys(poses),
        asked=dict.fromkeys(poses, (90, 0, 0)),
    )
    host = SimpleNamespace(driver=driver, snap=SimpleNamespace(step=13, seq=22))
    operations = Operations(log.append)
    state = SimpleNamespace(host=host, log=log.append, operations=operations, loaded={}, held_pose=None)
    gate = ExecutionGate(state)

    def grip(arm="left", actual=2, target=1, reference=None):
        operations.select(
            {
                "arm": arm,
                "instance_id": target,
                "reference": reference,
                "operation": "place" if reference else "grasp",
            },
            explicit=True,
        )
        operations.effect(
            {"arm": arm, "step": host.snap.step, "instance_id": actual, "outcome": "holding"}
        )
        state.loaded[arm] = actual
        gate.after(call("gripper", True))

    return SimpleNamespace(gate=gate, state=state, poses=poses, grip=grip, log=log)


def denied(gate, name="goto", **kwargs):
    with pytest.raises(CallFailed) as error:
        gate.before(name, kwargs)
    assert error.value.kind == "RobotError"
    assert "before motion" in error.value.text and "confirm_action" in error.value.text


def test_conflict_is_arm_local_and_probe_is_bounded_across_commands(scene):
    gate = scene.gate
    scene.grip()
    assert gate.status("left")["reason"] == "target_mismatch"
    gate.before("look", {})
    gate.before("wait", {"n": 1})
    gate.before("goto", {"arm": "right", "by": (0.3, 0, 0)})
    gate.before("goto", {"arm": "left", "by": (0.3, 0, 0), "dry_run": True, "grip": "open"})
    gate.before("goto", {"arm": "left", "by": (0, 0, 0.04), "pitch": 90, "yaw": 0})
    scene.poses["left"][2, 3] += 0.04
    gate.after(call("goto", True))
    denied(gate, arm="left", by=(0, 0, 0.04))
    denied(gate, arm="left", by=(0, 0, 0.001), pitch=45)
    denied(gate, arm="left", xyz=(-0.19, 0, 0.8), by=(0.04, 0, 0), contact=True)
    denied(gate, arm="left", by=(0, 0, -0.01), grip="open")
    denied(gate, "gripper", arm="left", opening=0.15)
    denied(gate, "home")
    gate.before("home", {"arm": "right"})
    gate.before("goto", {"arm": "left", "by": (0, 0, -0.04)})
    gate.before("gripper", {"arm": "left", "opening": "shut"})
    scene.state.operations.select({"arm": "left", "instance_id": 2}, explicit=True)
    assert not gate.status("left")["restricted"]
    gate.before("goto", {"arm": "left", "by": (0.2, 0, 0.1)})


def test_known_holds_without_follow_and_non_grasp_actions_are_not_restricted(scene):
    gate = scene.gate
    scene.grip(target=2)
    assert not gate.status("left")["restricted"]
    gate.before("goto", {"arm": "left", "by": (0, 0.3, 0)})
    gate.before("gripper", {"arm": "left", "opening": "open"})
    scene.state.operations.failure("empty_grasp", step=13)
    scene.state.loaded.clear()
    gate.before("goto", {"arm": "left", "by": (0.25, 0, 0), "contact": True})
    gate.before("gripper", {"arm": "left", "opening": "open"})
    assert gate.report()["refused"] == 0


def test_probe_with_omitted_angles_checks_last_commanded_rotation(scene):
    scene.grip()
    driver = scene.state.host.driver
    driver.asked["left"] = (45, 0, 0)
    driver.aim["left"] = rotation_of(*driver.asked["left"])
    denied(scene.gate, arm="left", by=(0, 0, 0.01))
    scene.gate.before("goto", {"arm": "left", "by": (0, 0, 0.01), "pitch": 90})


def test_driver_catch_without_a_separate_grip_receipt(scene):
    scene.state.host.driver.carrying = lambda arm: arm == "left"
    scene.gate.after(call("goto", True))
    denied(scene.gate, arm="left", by=(0.3, 0, 0))
    assert not scene.gate.status("right")["restricted"]
    scene.gate.view_delivered()
    scene.gate.confirm("left", "release", evidence=scene.gate.status("left")["evidence"])
    scene.gate.before("gripper", {"arm": "left", "opening": "open"})


def test_unknown_hold_and_slip_risk_allow_explicit_release_only(scene):
    gate = scene.gate
    scene.grip(actual=None)
    assert gate.status("left")["reason"] == "identity_lost"
    denied(gate, "gripper", arm="left", opening="open")
    with pytest.raises(ValueError):
        gate.confirm("left", "transport", emergency=True)
    with pytest.raises(ValueError):
        gate.confirm("left", "release", emergency="false")
    gate.confirm("left", "release", emergency=True)
    denied(gate, "both", left={"grip": 1.0})
    denied(gate, arm="left", grip="open", by=(0.15, 0, 0))
    gate.before("gripper", {"arm": "left", "opening": "open"})
    denied(gate, "gripper", arm="left", opening="open")
    assert gate.report()["emergency"] == 1
    scene.grip("right", target=2)
    scene.state.held_pose = SimpleNamespace(view=lambda arm: {"risk": "high"})
    denied(gate, arm="right", by=(0.15, 0, 0))
    assert gate.status("right")["reason"] == "high_carry_risk"
    scene.state.held_pose = None
    scene.state.host.driver.holding = lambda arm: False
    assert gate.status("right")["reason"] == "grip_lost"


def test_evidence_is_matching_current_and_bound_to_revision_and_one_call(scene):
    gate = scene.gate
    scene.grip()
    with pytest.raises(ValueError):
        gate.confirm("left", "transport")
    for identity, current in ((1, True), (2, False)):
        gate.after(call("measure", id=identity, found=True, current_at_measurement=current))
        assert gate.status("left")["evidence"] is None
    gate.after(call("measure", id=2, found=True, current_at_measurement=True))
    evidence = gate.status("left")["evidence"]
    assert evidence["instance_id"] == 2
    gate.confirm("left", "transport", evidence=evidence)
    denied(gate, "gripper", arm="left", opening=1.0)
    gate.before("goto", {"arm": "left", "by": (0.3, 0, 0), "dry_run": True})
    assert gate.status("left")["permitted"] == "transport"
    gate.before("goto", {"arm": "left", "by": (0.3, 0, 0)})
    denied(gate, arm="left", by=(0.3, 0, 0))
    with pytest.raises(ValueError):
        gate.confirm("left", "transport", evidence=evidence)
    assert scene.state.operations.view("left")["instance_id"] == 1
    gate.view_delivered()
    token = gate.status("left")["evidence"]
    gate.confirm("left", "transport", evidence=token)
    scene.state.operations.arms["left"]["revision"] += 1
    denied(gate, arm="left", by=(0.3, 0, 0))
    with pytest.raises(ValueError):
        gate.confirm("left", "release", evidence=token)
    gate.view_delivered()
    gate.after(call("wait", True))
    assert gate.status("left")["evidence"] is None


def test_both_is_atomic_and_disallows_cross_arm_evidence(scene):
    gate = scene.gate
    scene.grip()
    scene.grip("right", actual=4, target=3)
    gate.view_delivered()
    left = gate.status("left")["evidence"]
    with pytest.raises(ValueError):
        gate.confirm("right", "transport", evidence=left)
    gate.confirm("left", "transport", evidence=left)
    both = {"left": {"by": (0.15, 0, 0)}, "right": {"by": (0.15, 0, 0)}}
    denied(gate, "both", **both)
    assert gate.status("left")["permitted"] == "transport"
    gate.confirm("right", "transport", evidence=gate.status("right")["evidence"])
    gate.before("both", both)
    assert all(gate.status(a)["permitted"] is None for a in ("left", "right"))
    assert gate.report()["used"] == 2


def test_dependency_on_unchecked_support_survives_reuse_of_same_arm(scene):
    gate = scene.gate
    scene.grip(target=2)
    scene.state.loaded.clear()
    scene.state.operations.effect({"arm": "left", "step": 15, "instance_id": 2, "outcome": "release"})
    gate.after(call("gripper", True))
    scene.state.host.snap.step = 17
    scene.grip(target=3, actual=3, reference=2)
    assert gate.status("left")["reason"] == "unverified_dependency"
    denied(gate, arm="left", by=(0.1, 0, 0))
    gate.after(call("measure", id=3, found=True, current_at_measurement=True))
    assert gate.status("left")["evidence"] is None
    gate.after(call("measure", id=2, found=True, current_at_measurement=True))
    gate.confirm("left", "release", evidence=gate.status("left")["evidence"])
    gate.before("gripper", {"arm": "left", "opening": "open"})


def test_verified_release_uses_action_step_and_is_not_reset_by_reading_an_old_receipt(scene):
    gate = scene.gate
    scene.grip(target=2)
    scene.state.loaded.clear()
    ops = scene.state.operations
    ops.effect({"arm": "left", "step": 15, "instance_id": 2, "outcome": "release"})
    gate.after(call("gripper", True))
    scene.state.host.snap.step = 17
    scene.grip("right", target=3, actual=3, reference=2)
    assert gate.status("right")["reason"] == "unverified_dependency"
    ops.check(
        {
            "left": {
                "instance_id": 2,
                "outcome": "release",
                "status": "consistent",
                "action_step": 15,
                "step": 17,
            }
        }
    )
    gate.after(call("measure"))
    assert not gate.status("right")["restricted"]
    ops.arms["left"].pop("verification")
    gate.after(call("look"))
    assert not gate.status("right")["restricted"]
    ops.effect({"arm": "left", "step": 20, "instance_id": 2, "outcome": "release"})
    gate.after(call("gripper", True))
    assert gate.status("right")["reason"] == "unverified_dependency"
