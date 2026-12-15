"""Measurements describe a scene. Explicit focus and grip evidence determine each arm's operation."""

import fakes
import pytest
import test_adaptive_association as fixtures
import test_research_episode as episodes
from test_vision import on_table

from hexashell.research.operation import Operations

scene_and_table = fixtures.scene_and_table
run = episodes.run


@pytest.mark.parametrize("profile", ["adaptive", "adaptive_no_pos", "adaptive_no_gaph", "adaptive_no_openvl"])
def test_inspection_while_holding_does_not_request_a_second_grasp(run, scene_and_table, profile):
    _, table = scene_and_table
    table.boxes.append(on_table((0.12, -0.08), (0.04, 0.03, 0.04), label="blue", color=(40, 40, 200)))
    _, _, events, _ = run(
        [
            [
                fakes.python_call("""
a = robot.measure('red')
assert a.guidance['role'] == 'candidate'
x,y,z = a.center_xyz
robot.goto('left',(x,y,z+.10),pitch=90,yaw=0,roll=0,grip=1.)
robot.goto('left',(x,y,z),pitch=90,yaw=0,roll=0)
assert robot.gripper('left','close').holding
grip = robot.operation('left')
assert grip['instance_id'] == a.id and grip['phase'] == 'holding',grip
assert robot.operation() == grip
""")
            ],
            [
                fakes.python_call("""
b = robot.measure('blue')
assert b.found and a.id != b.id
assert b.guidance['role'] == 'observation' and b.guidance['operation_id'] is None,b.guidance
assert 'geometry' not in b.guidance and 'operation' not in b.guidance
assert robot.operation() == grip and not robot.operation('right'),robot.operation()
missing = robot.measure('unseen')
assert robot.operation() == grip
assert robot.gripper('left','close').holding
assert robot.operation()['operation_id'] == grip['operation_id']
""")
            ],
            [
                fakes.python_call("""
robot.focus(a,reference=b,operation='place',arm='left')
placing = robot.operation()
assert placing['operation_id'] != grip['operation_id']
assert placing['result']['instance_id'] == a.id and placing['phase'] == 'holding'
b = robot.measure(b)
assert b.guidance['role'] == 'reference' and b.guidance['operation_id'] == placing['operation_id']
assert robot.operation()['reference_source']['version'] > 0
assert robot.operation()['instance_id'] == a.id
robot.gripper('left','open')
assert robot.operation()['phase'] == 'released'
assert robot.operation()['operation_id'] == placing['operation_id']
""")
            ],
            [fakes.finish_call()],
        ],
        profile=profile,
        pos_budget_fraction=0,
    )
    effects = [e for e in events if e["kind"] == "object_effect"]
    assert effects[0]["operation_id"] == effects[1]["operation_id"] != effects[2]["operation_id"]
    assert all(e["instance_id"] == effects[0]["instance_id"] for e in effects)
    held_route = [
        e
        for e in events
        if e["kind"] == "adaptive_route" and e.get("operation", {}).get("phase") == "holding"
    ]
    assert held_route and all("candidate" not in e for e in held_route)


def hold(ops, side, identity, *, step=9):
    return ops.effect(
        {"arm": side, "instance_id": identity, "outcome": "holding", "step": step, "basis": "native_carry"}
    )


@pytest.mark.parametrize("identity", [None, 3])
def test_mismatched_candidate_is_not_intent(identity):
    ops = Operations(lambda _: None)
    ops.select({"instance_id": 2, "arm": "right", "provisional": True})
    prev = ops.view()["operation_id"]
    actual = hold(ops, "right", identity)
    assert actual != prev and ops.view()["operation_id"] == actual
    row = ops.view("right")
    assert row["instance_id"] == identity and "intended_instance_id" not in row["result"]
    if identity is None:
        assert row["recovery"]["reason"] == "identity_lost"
    else:
        assert not row["recovery"]


def test_other_arm_does_not_take_foreground_receipt_or_temporary_measurement():
    ops = Operations(lambda _: None)
    left = hold(ops, "left", 1)
    before = ops.view()
    ops.select({"instance_id": 2, "provisional": True})
    assert ops.view() == before
    right = hold(ops, "right", None, step=20)
    assert right != left and ops.view() == before
    assert ops.view("right")["instance_id"] is None
    assert ops.view("right")["recovery"]["reason"] == "identity_lost"
    ops.rebound("right", {"instance_id": 3, "close_step": 20, "basis": "rebound_measurement"}, 22)
    assert ops.view("right")["instance_id"] == 3 and ops.view("right")["operation_id"] == right
    assert ops.view("left") == before
    result = ops.effect({"arm": "right", "instance_id": 3, "outcome": "release", "step": 31})
    assert result == right and ops.view() == before


def test_foreground_reference_also_updates_the_other_hands_observation():
    ops = Operations(lambda _: None)
    left = hold(ops, "left", 1)
    right = hold(ops, "right", 2, step=14)
    ops.select({"instance_id": 2, "arm": "right", "operation": "place", "reference": 1}, explicit=True)
    placing = ops.view()["operation_id"]
    assert len({left, right, placing}) == 3
    assert ops.role(1) == ("reference", placing)
    assert ops.role(2) == ("target", placing)
    assert ops.role(3) == ("observation", None)
    ops.measured(
        {"instance_id": 1, "current": True, "version": 7, "step": 16, "source": {"measurement_id": "m7"}}
    )
    assert ops.view()["reference_source"]["version"] == 7
    assert ops.view("left")["source"]["version"] == 7
    assert ops.view("left")["operation_id"] == left
    assert ops.view()["result"]["instance_id"] == 2
    assert ops.view("left")["result"]["instance_id"] == 1


@pytest.mark.parametrize("explicit", [False, True])
def test_second_arm_starts_its_own_operation_without_borrowing_a_held_goal(run, scene_and_table, explicit):
    from test_vision import _hover_q

    _, table = scene_and_table
    xy = (0.15, -0.15)
    table.q["right"] = _hover_q("right", xy)
    table.boxes.append(on_table(xy, (0.04, 0.03, 0.04), label="blue", color=(40, 40, 200)))
    _, _, events, _ = run(
        [
            [
                fakes.python_call(f"""
a = robot.measure('red')
if {explicit}:
    robot.focus(a)
x,y,z = a.center_xyz
robot.goto('left',(x,y,z+.10),pitch=90,yaw=0,roll=0)
robot.goto('left',(x,y,z),pitch=90,yaw=0,roll=0)
assert robot.gripper('left','close').holding
before = robot.operation('left')
""")
            ],
            [
                fakes.python_call("""
b = robot.measure('blue')
assert b.guidance['role']=='observation' and len(b.views)>1,b
x,y,z=b.center_xyz
robot.goto('right',(x,y,z+.10),pitch=90,yaw=0,roll=0)
robot.goto('right',(x,y,z),pitch=90,yaw=0,roll=0)
assert robot.gripper('right','close').holding
r=robot.operation('right')
assert r['result']['instance_id']==b.id and r['instance_id']==b.id, r
assert r['operation_id']!=before['operation_id'] and not r['recovery']
assert 'intended_instance_id' not in r['result']
assert robot.operation('left')['operation_id']==before['operation_id']
assert robot.operation()['instance_id']==a.id
robot.gripper('right','open')
robot.gripper('left','open')
""")
            ],
            [fakes.finish_call()],
        ],
        profile="adaptive_no_gaph",
        pos_budget_fraction=0,
    )
    effects = [e for e in events if e["kind"] == "object_effect"]
    assert [e["instance_id"] for e in effects] == [1, 2, 2, 1]
    assert effects[0]["operation_id"] == effects[3]["operation_id"]
    assert effects[1]["operation_id"] == effects[2]["operation_id"]


@pytest.mark.parametrize("order", [("left", "right"), ("right", "left")])
def test_unscoped_focus_is_not_assigned_by_iteration_order(order):
    ops = Operations(lambda _: None)
    ops.select({"instance_id": 3}, explicit=True)
    intent = ops.view()
    for arm in order:
        ops.effect(
            {
                "arm": arm,
                "outcome": "holding",
                "instance_id": None,
                "step": 77,
                "simultaneous": True,
                "basis": "other_arm",
            }
        )
    assert ops.view() == intent
    ids = {ops.view(side)["operation_id"] for side in order}
    assert len(ids) == 2 and intent["operation_id"] not in ids
    for side in order:
        row = ops.view(side)
        assert row["instance_id"] is None and "intended_instance_id" not in row["result"]


def test_acceptance_and_new_grip_get_distinct_operation_numbers():
    ops = Operations(lambda _: None)
    ops.select({"instance_id": 1, "arm": "left"}, explicit=True)
    first = hold(ops, "left", 2)
    assert ops.view()["recovery"]["reason"] == "target_mismatch"
    ops.select({"instance_id": 2, "arm": "left"}, explicit=True)
    accepted = ops.view()
    assert accepted["prior_operation_id"] == first and accepted["result"]["intended_instance_id"] == 1
    release = ops.effect({"arm": "left", "instance_id": 2, "outcome": "release", "step": 11})
    assert release == accepted["operation_id"]
    later = hold(ops, "left", 2, step=16)
    assert len({first, release, later}) == 3
    assert "intended_instance_id" not in ops.view()["result"]


@pytest.mark.parametrize("source", ["ranked", "fast"])
def test_free_arm_preview_cannot_transfer_a_grip_receipt(source):
    ops = Operations(lambda _: None)
    hold(ops, "left", 1)
    before = ops.view()
    proposal = {"instance_id": 1, "best": {"contact": {"arm": "right"}, "pregrasp": {"arm": "right"}}}
    ops.proposed(proposal, source=source)
    assert ops.view("left") == ops.view() == before
    assert ops.view("right") is None and ops.plan is None
    ops.select({"instance_id": 1, "arm": "right"}, explicit=True)
    ops.proposed(proposal, source=source)
    assert ops.view("left") == before and not ops.view("right").get("waypoint")
    assert ops.plan is None
