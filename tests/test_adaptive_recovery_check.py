"""Same-cell and cross-cell recovery with native actions and no evaluator signals."""

import fakes
import pytest
from test_adaptive_association import scene_and_table  # noqa: F401
from test_research_episode import run  # noqa: F401
from test_vision import on_table

from hexashell.research.operation import Operations
from hexashell.research.recovery_check import route_check, select_check
from hexashell.world import TABLE_Z


def test_hidden_arm_conflict_takes_priority_until_release():
    book = Operations(lambda _: None)
    book.select(dict(instance_id=1, arm="left"), explicit=True)
    book.effect(
        dict(
            outcome="holding",
            arm="right",
            step=9,
            instance_id=None,
            basis="focus_carry_conflict",
            unverified_carry_ids=[2],
        )
    )
    book.failure("unreachable", book.arms["right"], step=9)
    current = book.view("right")
    assert current["result"]["instance_id"] is None
    data = dict(
        next=dict(reason="test_lift"),
        held_lift={},
        geometry={},
        operation=book.view(),
        arm_operations={"right": current},
    )
    check = select_check(book, {"right": None}, 9)
    route_check(data, check)
    assert data["next"]["reason"] == "identity_lost" and data["next"]["check"][
        "targets"
    ] == [2]
    assert "held_lift" not in data and "geometry" not in data
    assert not select_check(book, {"right": None}, 9, ambiguous=True)
    assert select_check(book, {"right": None, "left": 2}, 9)["kind"] == "look"
    link = dict(
        instance_id=2, intended_instance_id=1, close_step=9, basis="rebound_measurement"
    )
    book.rebound("right", link, 11)
    assert book.view("right")["result"]["close_step"] == 9
    assert book.view("left")["instance_id"] == 1
    book.effect(
        dict(
            outcome="release",
            arm="right",
            step=13,
            instance_id=2,
            basis="rebound_measurement",
        )
    )
    book.rebound("right", link, 15)
    assert book.view("right")["phase"] == "released"
    assert not select_check(book, {}, 15)


def test_wrong_object_keeps_goal_separate_until_explicit_acceptance(
    run, scene_and_table
):
    _, table = scene_and_table
    table.boxes.append(
        on_table((0.09, -0.08), (0.04, 0.03, 0.04), label="blue", color=(40, 40, 200))
    )
    _, _, events, _ = run(
        [
            [
                fakes.python_call("""
a=robot.measure('blue')
b=robot.measure('red')
assert a.found and b.found and a.id != b.id
robot.focus(a,arm='left')
x,y,z=b.center_xyz
robot.goto('left',(x,y,z+.10),pitch=90,yaw=0,roll=0,grip=1.)
robot.goto('left',(x,y,z),pitch=90,yaw=0,roll=0)
grip=robot.gripper('left','close')
assert grip.holding and 'check_recovery' in str(grip)
op=robot.operation()
assert op['instance_id']==a.id and op['result']['instance_id']==b.id,op
assert op['recovery']['reason']=='target_mismatch'
assert op['result']['provisional']
""")
            ],
            [
                fakes.python_call("""
step=robot.state().step
r=robot.check_recovery()
assert robot.state().step==step and r['check']['targets']==[b.id]
assert r['operation']['instance_id']==a.id
robot.focus(b,arm='left')
now=robot.operation()
assert now['phase']=='holding' and now['instance_id']==b.id and not now.get('recovery'),now
assert now['result']['intended_instance_id']==a.id
assert now['result']['step']==op['result']['step']
robot.gripper('left','open')
assert robot.operation()['result']['instance_id']==b.id
""")
            ],
            [fakes.finish_call()],
        ],
        profile="adaptive",
        pos_budget_fraction=0,
    )
    route = [e for e in events if e["kind"] == "adaptive_route"][1]
    assert route["next"]["reason"] == "target_mismatch"
    assert "held_lift" not in route and "geometry" not in route
    assert sum(e["kind"] == "adaptive_check_requested" for e in events) == 1


@pytest.mark.parametrize(
    "profile", ["adaptive_no_pos", "adaptive_no_openvl", "adaptive_no_gaph"]
)
def test_native_alternative_is_dry_only_and_preview_does_not_clear_failure(
    run, profile
):
    _, _, events, _ = run(
        [
            [
                fakes.python_call(f"""
try:
    robot.goto('left',(-.45,-.25,{TABLE_Z + 0.15}),pitch=0,yaw=-90,roll=0,path='line',gentle=True)
except NotExecuted:
    pass
""")
            ],
            [
                fakes.python_call("""
op=robot.operation('left')
assert op['recovery']['reason']=='unreachable',op
r=robot.check_recovery('left')
assert r['preview'].dry_run and not r['preview'].moved
assert 'grip' not in r['check']['preview']
assert not robot.state().step and r['operation']==op
""")
            ],
            [fakes.finish_call()],
        ],
        profile=profile,
        pos_budget_fraction=0,
    )
    routes = [e for e in events if e["kind"] == "adaptive_route"]
    assert "check" not in routes[-1]["next"]
    route = routes[-2]
    assert route["next"]["check"]["kind"] == "preview"
    assert "preview" not in route["next"]["check"]


def test_release_remeasurement_is_not_a_new_grasp_request(run):
    _, _, events, _ = run(
        [
            [
                fakes.python_call("""
a=robot.measure('red')
robot.focus(a,arm='left')
x,y,z=a.center_xyz
robot.goto('left',(x,y,z+.10),pitch=90,yaw=0,roll=0,grip=1.)
robot.goto('left',(x,y,z),pitch=90,yaw=0,roll=0)
assert robot.gripper('left','close').holding
robot.gripper('left','open')
robot.goto('left',(x,y,z+.12),pitch=90,yaw=0,roll=0)
""")
            ],
            [
                fakes.python_call("""
o=robot.remeasure(a.id)
op=robot.operation()
assert o.found and op['phase']=='released' and not op.get('waypoint'),op
assert 'geometry' not in o.guidance
""")
            ],
            [
                fakes.python_call("""
robot.focus(o,arm='left')
op2=robot.operation()
assert op2['operation_id']!=op['operation_id'] and op2['phase']!='released'
""")
            ],
            [fakes.finish_call()],
        ],
        profile="adaptive",
        pos_budget_fraction=0,
    )
    routes = [e for e in events if e["kind"] == "adaptive_route"]
    assert routes[2]["next"]["reason"] != "ranked_grasp"
    assert "geometry" not in routes[2]


def test_unresolved_effect_preserves_receipt_and_support_checks_both_ids():
    book = Operations(lambda _: None)
    book.select(
        dict(instance_id=3, reference=4, operation="place", arm="left"), explicit=True
    )
    book.effect(
        dict(
            arm="left", instance_id=3, outcome="release", step=7, basis="explicit_focus"
        )
    )
    book.check(
        {
            "left": dict(
                status="inconsistent",
                instance_id=3,
                outcome="release",
                step=9,
                action_step=7,
            )
        }
    )
    data = dict(next=dict(reason="effect_mismatch"), operation=book.view())
    route_check(data, select_check(book, {}, 9))
    assert data["next"]["check"]["targets"] == [3, 4]
    assert data["next"]["reason"] == "placement_mismatch"
    assert book.view()["result"]["step"] == 7
    book.check(
        {
            "left": dict(
                status="consistent",
                instance_id=3,
                outcome="release",
                step=12,
                action_step=7,
            )
        }
    )
    assert not select_check(book, {}, 12)


@pytest.mark.parametrize("holding", [True, False])
def test_withdrawn_identity_cannot_survive_in_current_receipt(holding):
    book = Operations(lambda _: None)
    book.select(dict(instance_id=9, arm="right"), explicit=True)
    book.effect(
        dict(
            arm="right", instance_id=9, outcome="holding", step=4, basis="native_carry"
        )
    )
    book.revoke("right", 5, holding=holding)
    assert book.view()["result"]["instance_id"] is None
    check = select_check(book, {"right": None} if holding else {}, 5)
    assert check["reason"] == ("identity_lost" if holding else "dropped")
    assert check["kind"] == ("look" if holding else "measure")


def test_same_step_refusals_follow_call_order_across_arms():
    """Rejected commands spend no steps, and the older operation can fail last."""
    book = Operations(lambda _: None)
    book.select(dict(instance_id=1, arm="left"), explicit=True)

    def refuse(side, height):
        alternate = dict(
            arm=side, xyz=(0.1, 0, height), pitch=90.0, yaw=0.0, roll=0.0, dry_run=True
        )
        record = dict(
            name="goto",
            kwargs=dict(arm=side),
            summary=dict(alternative_preview=alternate),
            error="NotExecuted: IK",
            stateful=False,
        )
        book.action(record, {}, 30)
        check = select_check(book, {}, 30)
        assert check["arm"] == side and check["preview"] == alternate

    refuse("right", 0.89)
    refuse("left", 0.88)
    assert book.view("left")["operation_id"] < book.view("right")["operation_id"]
    refuse("right", 0.86)
    assert select_check(book, {}, 30, arm="left")["preview"]["xyz"][2] == 0.88
    assert select_check(book, {}, 31)["kind"] != "preview"
