"""Check the public Python bridge with the real worker and a simulated RGB grasp."""

import fakes
import pytest
from test_adaptive_association import scene_and_table  # noqa: F401
from test_research_episode import run  # noqa: F401
from test_vision import _hover_q, on_table


_GRIP = """
o=robot.measure('red')
x,y,z=o.center_xyz
robot.goto('left',(x,y,z+.10),pitch=90,yaw=0,roll=0,grip=1.)
robot.goto('left',(x,y,z),pitch=90,yaw=0,roll=0)
assert robot.gripper('left','close').holding
"""


@pytest.mark.parametrize(
    "profile", ["adaptive", "adaptive_no_pos", "adaptive_no_openvl", "adaptive_no_gaph"]
)
def test_carry_pose_is_conditional_and_preview_has_no_effect(run, profile):
    result, _, events, _ = run(
        [
            [
                fakes.python_call(
                    _GRIP
                    + f"""
s=robot.action_status('left')
assert not s['gate']['restricted'],s
assert hasattr(robot,'held_pose')=={profile != "adaptive_no_openvl"}
assert hasattr(robot,'carry_preview')=={profile in ("adaptive", "adaptive_no_pos")}
if hasattr(robot,'held_pose'):
    p=robot.held_pose('left')
    assert p==s['held_pose']==robot.held_pose()['left']
    assert p['instance_id']==o.id and p['status']=='predicted' and p['risk']=='tentative',p
    assert p['uncertainty_m']>0 and not robot.held_pose('right')
    p['center_xyz'][0]=20
    assert robot.held_pose('left')['center_xyz'][0]<1
"""
                )
            ],
            [
                fakes.python_call("""
if hasattr(robot,'carry_preview'):
    q=robot.carry_preview('left',(x,y,z+.027),instance_id=o)
    assert q['status']=='preview' and 'grip' not in q['suggestion'],q
    assert robot.carry_preview('left',(x,y,z+.027),instance_id=999)['status']=='needs_observation'
    assert robot.carry_preview('left')['status']=='needs_observation'
    assert robot.state().step==s['step']
    assert robot.goto(**q['suggestion']).ok
    assert abs(robot.held_pose('left')['center_xyz'][2]-z-.027)<.005
robot.gripper('left','open')
if hasattr(robot,'held_pose'):
    assert not robot.held_pose()
""")
            ],
            [fakes.finish_call()],
        ],
        profile=profile,
        pos_budget_fraction=0,
    )
    adaptive = result["research"]["adaptive"]
    assert not adaptive["execution_gate"]["refused"]
    assert any(e["kind"] == "held_pose" for e in events) == (
        profile != "adaptive_no_openvl"
    )
    assert any(e["kind"] == "adaptive_carry_preview" for e in events) == (
        profile in ("adaptive", "adaptive_no_pos")
    )


@pytest.mark.parametrize("profile", ["adaptive", "adaptive_no_pos"])
def test_conflict_requires_delivered_current_evidence_and_one_permit(
    run, scene_and_table, profile
):
    _, table = scene_and_table
    table.boxes.append(
        on_table((0.09, -0.08), (0.04, 0.03, 0.04), label="blue", color=(40, 40, 200))
    )
    result, _, events, _ = run(
        [
            [
                fakes.python_call(
                    "a=robot.measure('blue')\nrobot.focus(a,arm='left')\n"
                    + _GRIP
                    + """
def expect_refused():
    before=robot.state().step
    try:
        robot.goto('left',by=(0,0,.085),pitch=90,yaw=0,roll=0)
    except RobotError as exc:
        assert 'before motion' in str(exc),str(exc)
    else:
        raise AssertionError('unexpected transfer')
    assert robot.state().step==before
assert robot.action_status('left')['gate']['reason']=='target_mismatch'
expect_refused()
robot.look()
assert robot.action_status('left')['gate']['evidence'] is None
"""
                )
            ],
            [
                fakes.python_call("""
s=robot.action_status('left')
proof=s['gate']['evidence']
assert proof and proof['source']=='raw_view',s
robot.confirm_action('left','transport',evidence=proof)
assert robot.goto('left',by=(0,0,.08),pitch=90,yaw=0,roll=0,dry_run=True).dry_run
assert robot.goto('left',by=(0,0,.08),pitch=90,yaw=0,roll=0).ok
expect_refused()
assert robot.action_status('left')['gate']['evidence'] is None
try:
    robot.confirm_action('left','release',evidence=proof)
except Exception:
    pass
else:
    raise AssertionError('stale evidence authorized release')
robot.focus(o,arm='left')
assert not robot.action_status('left')['gate']['restricted']
""")
            ],
            [fakes.finish_call()],
        ],
        profile=profile,
        pos_budget_fraction=0,
    )
    stats = result["research"]["adaptive"]["execution_gate"]
    assert stats["refused"] == 2 and stats["used"] == stats["confirmed"] == 1
    assert any("execution_checks" in e for e in events if e["kind"] == "adaptive_route")


def test_release_displacement_uses_only_a_new_multiview_measurement(run):
    _, _, events, _ = run(
        [
            [
                fakes.python_call(
                    _GRIP
                    + """
robot.goto('left',by=(0,0,.06),pitch=90,yaw=0,roll=0)
assert robot.held_pose('left')['uncertainty_m']>0
robot.gripper('left','open')
robot.goto('left',by=(0,0,.08),pitch=90,yaw=0,roll=0)
s=robot.remeasure(o.id,cams=['head'])
assert 'placement_check' not in s.guidance
m=robot.remeasure(o.id)
assert m.guidance['placement_check']['status']=='inspect_displacement',m.guidance
assert robot.action_status('left')['placement_check']==m.guidance['placement_check']
robot.wait(1)
assert 'placement_check' not in robot.action_status('left')
"""
                )
            ],
            [fakes.finish_call()],
        ],
        profile="adaptive",
        pos_budget_fraction=0,
    )
    checks = [e for e in events if e["kind"] == "adaptive_release_displacement"]
    assert len(checks) == 1 and checks[0]["displacement_m"] > 0.04


def test_support_requires_fresh_reliable_measurement_and_explicit_intent(
    run, scene_and_table
):
    _, table = scene_and_table
    table.q["right"] = _hover_q("right", (0.22, -0.12))
    table.boxes.append(
        on_table((0.22, -0.12), (0.04, 0.03, 0.04), label="blue", color=(40, 40, 200))
    )
    _, _, events, _ = run(
        [
            [
                fakes.python_call(
                    _GRIP
                    + """
b=robot.measure("blue")
assert robot.carry_preview("left")['status']=='needs_observation'
robot.focus(o,reference=b,operation='stack',arm='left')
q=robot.carry_preview('left')
assert q['status'] in ('preview','unreachable'),(q,b)
robot.wait(1)
assert robot.carry_preview("left")['status']=='needs_observation'
"""
                )
            ],
            [fakes.finish_call()],
        ],
        profile="adaptive",
        pos_budget_fraction=0,
    )
    assert len([e for e in events if e["kind"] == "adaptive_carry_preview"]) == 3
