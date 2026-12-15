"""Exercise the foreground operation through the real Episode proxy and native driver."""

import json

import fakes
import pytest
from test_adaptive_geometry import scene_and_table  # noqa: F401
from test_research_episode import run  # noqa: F401

from hexashell.research.operation import Operations


def test_same_cell_pregrasp_and_no_implicit_execution(run):
    result, _, events, _ = run(
        [
            [
                fakes.python_call("""
o=robot.measure('red block')
a=robot.operation()
assert a==o.guidance['operation'] and a['phase']=='planned'
assert a['waypoint']['stage']=='pregrasp'
pre=a['waypoint']['preview']
assert robot.goto(**pre, dry_run=True).dry_run
assert robot.operation()==a
assert robot.goto(**pre).ok
b=robot.operation()
assert b['phase']=='pregrasp' and b['waypoint']['stage']=='contact', b
assert b['operation_id']==a['operation_id'] and b['revision']>a['revision']
assert robot.action_status('right')['operation']==b
b['waypoint']['preview']['xyz'][2]=20
assert robot.operation()['waypoint']['preview']['xyz'][2]<2
""")
            ],
            [
                fakes.python_call("""
b=robot.operation('right')
assert robot.goto(**b['waypoint']['preview']).ok
c=robot.operation()
assert c['phase']=='contact' and not c['waypoint']
assert c['arrival']['status']=='matched'
assert not robot.gripper('right','close').holding
d=robot.operation()
assert d['recovery']['reason']=='empty_grasp' and d['result']['outcome']=='empty_grasp'
assert d['operation_id']==a['operation_id']
""")
            ],
            [fakes.finish_call()],
        ],
        profile="adaptive",
        pos_budget_fraction=0,
    )
    assert sum(e["kind"] == "goto" and e.get("steps", 0) > 0 for e in events) == 2
    contexts = [
        json.loads(e["context"].splitlines()[1])["adaptive"]
        for e in events
        if e["kind"] == "research_context"
    ]
    assert contexts[1]["operation"]["phase"] == "pregrasp"
    assert contexts[2]["operation"]["recovery"]["action"] == "remeasure"
    assert result["research"]["maintenance_calls"] == 0


@pytest.mark.parametrize("profile", ["adaptive", "adaptive_no_pos", "adaptive_no_openvl"])
def test_refresh_same_frame_reuses_source_but_invalidates_on_weak_measurement(run, profile):
    _, _, events, _ = run(
        [
            [
                fakes.python_call("""
o=robot.measure('red block')
a=robot.operation()
o=robot.measure(o)
b=robot.operation()
assert a['operation_id']==b['operation_id'] and b['source']['version']>a['source']['version']
assert b['revision_mode']=='reuse', b
assert o.guidance['geometry']['best']['pregrasp']==b['waypoint']['preview']
o=robot.measure(o,cams=['head'])
assert not robot.operation().get('waypoint')
assert robot.operation()['recovery']['reason']=='localization'
assert not robot.state().step
""")
            ],
            [fakes.finish_call()],
        ],
        profile=profile,
        pos_budget_fraction=0,
    )
    assert sum(e["kind"] == "gaph_revision" for e in events) == 1


def test_post_pregrasp_remeasurement_does_not_blindly_repeat_a_leg(run):
    _, _, events, _ = run(
        [
            [
                fakes.python_call("""
o=robot.measure('red block')
a=robot.operation()
robot.goto(**a['waypoint']['preview'])
o=robot.remeasure(o.id)
b=robot.operation()
assert b['operation_id']==a['operation_id']
assert b['source']['step']==robot.state().step
assert b['revision_mode']=='refine' and b['waypoint']['stage']=='contact'
assert o.guidance['geometry']['resume_contact'] and b['waypoint']['preview']==o.guidance['geometry']['best']['contact']
assert robot.goto(**b['waypoint']['preview'],dry_run=True).reached
""")
            ],
            [fakes.finish_call()],
        ],
        profile="adaptive",
        pos_budget_fraction=0,
    )
    assert len([e for e in events if e["kind"] == "goto" and e.get("steps")]) == 1
    row = [e["operation"] for e in events if e["kind"] == "adaptive_route" and e.get("operation")][-1]
    assert row["phase"] == "pregrasp" and row["plan_revision"] == 2


def test_arm_isolation_release_evidence_and_drop():
    log = []
    book = Operations(log.append)

    def intent(i, arm):
        book.select(dict(instance_id=i, arm=arm), explicit=True)
        book.effect(dict(outcome="holding", arm=arm, instance_id=i, step=i, basis="native_carry"))

    intent(1, "left")
    intent(2, "right")
    assert book.view("left")["instance_id"] == 1
    book.effect(dict(outcome="dropped", arm="left", instance_id=1, step=6, basis="native_carry"))
    assert book.view("left")["recovery"]["action"] == "relocate"
    assert book.view()["phase"] == "holding" and book.view()["instance_id"] == 2
    book.effect(dict(outcome="release", arm="right", instance_id=2, step=8, basis="native_carry"))
    assert not book.view().get("recovery")
    book.check(dict(right=dict(instance_id=2, outcome="release", step=10, status="inconsistent")))
    assert book.view()["recovery"]["reason"] == "placement_mismatch"
    book.check(dict(right=dict(instance_id=2, outcome="release", step=12, status="consistent")))
    assert not book.view()["recovery"]


def test_failure_and_preview_are_distinct(run):
    _, _, events, _ = run(
        [
            [
                fakes.python_call("""
o=robot.measure('red block')
try:
    robot.goto('right',(2.,0.,.9),pitch=90,yaw=0,dry_run=True)
except Exception:
    pass
assert robot.operation()['phase']=='planned'
try:
    robot.goto('right',(2.,0.,.9),pitch=90,yaw=0)
except Exception:
    pass
s=robot.operation()
assert s['recovery']['reason']=='unreachable' and not s.get('waypoint'), s
assert not robot.state().step
""")
            ],
            [fakes.finish_call()],
        ],
        profile="adaptive",
        pos_budget_fraction=0,
    )
    assert sum(e["kind"] == "adaptive_recovery" and e["reason"] == "unreachable" for e in events) == 1
    last = [event for event in events if event["kind"] == "adaptive_route"][-1]
    assert "geometry" not in last and last["geometry_skip"] == "refresh_before_retry"


def test_operation_scope_and_release_of_focus(run):
    _, _, _, _ = run(
        [
            [
                fakes.python_call("""
a=robot.measure('red block')
before=robot.operation()
b=robot.measure('blue block')
assert not robot.operation()
robot.focus(b,arm="left")
assert robot.operation()['instance_id']==b.id
assert robot.operation()['operation_id']!=before['operation_id']
robot.focus()
assert not robot.operation() and not robot.operation('left')
""")
            ],
            [fakes.finish_call()],
        ],
        profile="adaptive_no_gaph",
        pos_budget_fraction=0,
    )


def test_operation_cannot_leave_a_waypoint_on_a_previous_arm():
    book = Operations(lambda _: None)
    book.select(dict(instance_id=1, provisional=True))
    for side in ("right", "left"):
        best = {"contact": dict(arm=side), "pregrasp": dict(arm=side)}
        book.proposed(dict(instance_id=1, best=best))
        assert book.view(side)["waypoint"]["preview"]["arm"] == side
    assert book.view("right") is None
    book.effect(dict(arm="right", instance_id=1, outcome="holding", basis="native_carry", step=4))
    assert book.view("left") is None
    assert book.view("right")["phase"] == "holding"
    assert not book.view().get("waypoint")


def test_explicit_focus_and_refusal_do_not_lose_actual_pregrasp(run):
    _, _, events, _ = run(
        [
            [
                fakes.python_call("""
o=robot.measure("red block")
robot.focus(o,arm="right")
op=robot.operation()
assert op["phase"]=="planned" and not op["provisional"]
assert robot.goto(**op["waypoint"]["preview"]).ok
try:
    robot.gripper("right","close")
except Blocked:
    pass
else:
    raise AssertionError("missed descent accepted")
op=robot.operation()
assert op["recovery"]["reason"]=="missing_descent" and op["waypoint"]["stage"]=="contact",op
assert robot.goto(**op["waypoint"]["preview"]).ok
assert not robot.operation()["recovery"]
""")
            ],
            [fakes.finish_call()],
        ],
        profile="adaptive",
        pos_budget_fraction=0,
    )
    assert not any(e["kind"] == "gripper" for e in events)


def test_check_missed_descent_rejects_stale_checks_and_recovers_empty_grip(run):
    _, _, events, _ = run([
        [fakes.python_call("""
o=robot.measure('red block')
robot.focus(o,arm='right')
assert robot.goto(**robot.operation()['waypoint']['preview']).ok
try:
    robot.gripper('right','close')
except Blocked:
    pass
op=robot.operation()
step=robot.state().step
r=robot.check_recovery()
assert r['preview'].dry_run and r['preview'].reached
assert robot.state().step==step and r['operation']==op
token={k:v for k,v in r['check'].items() if k!='preview'}
assert robot.goto(**op['waypoint']['preview']).ok
assert robot.gripper('right','close').holding is False
try:
    robot.check_recovery(expected=token)
except Exception as exc:
    assert 'Recovery changed' in str(exc)
else:
    raise AssertionError('stale preview accepted')
step=robot.state().step
r=robot.check_recovery('right')
assert r['check']['reason']=='empty_grasp' and r['measurements'][0].id==o.id
assert robot.state().step==step
""")],
        [fakes.finish_call()],
    ], profile="adaptive", pos_budget_fraction=0)
    checks = [e["check"]["kind"] for e in events if e["kind"]=="adaptive_check_requested"]
    assert checks == ["preview", "measure"]
    assert sum(e["kind"] == "goto" and e.get("steps", 0) > 0 for e in events) == 2
