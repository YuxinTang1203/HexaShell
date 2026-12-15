"""Exercise native action vetoes in the worker using local synthetic camera frames."""

import fakes
import test_adaptive_association as fixtures
import test_research_episode as episodes
from test_vision import on_table

scene_and_table = fixtures.scene_and_table
run = episodes.run


def test_unverified_reference_requires_separate_one_shot_release(run, scene_and_table):
    _, table = scene_and_table
    table.boxes.append(on_table((-0.25, -0.15), (0.04, 0.03, 0.04), label="blue", color=(40, 40, 200)))
    result, _, events, _ = run(
        [
            [
                fakes.python_call("""
def pick(o):
    x,y,z=o.center_xyz
    robot.focus(o, arm='left')
    robot.goto('left',(x,y,z+.10),pitch=90,yaw=0,roll=0,grip=1.)
    robot.goto('left',(x,y,z),pitch=90,yaw=0,roll=0)
    assert robot.gripper('left','close').holding
base = robot.measure('red')
pick(base)
robot.gripper('left','open')
robot.goto('left',by=(0,0,.10))
""")
            ],
            [
                fakes.python_call("""
other = robot.measure('blue')
pick(other)
assert not robot.action_status('left')['gate']['restricted']
robot.focus(other, reference=base, operation='stack', arm='left')
g = robot.action_status('left')['gate']
assert g['reason'] == 'unverified_dependency',g
try:
    robot.gripper('left','open')
except RobotError as exc:
    assert 'unverified_dependency' in str(exc)
else:
    raise AssertionError('unchecked release ran')
assert robot.state().step == g['step']
robot.look()
""")
            ],
            [
                fakes.python_call("""
ev = robot.action_status('left')['gate']['evidence']
assert ev['source'] == 'raw_view'
robot.confirm_action('left', 'release', evidence=ev)
try:
    robot.goto('left',by=(0,0,.10),grip='open')
except RobotError:
    pass
else:
    raise AssertionError('release grant allowed a combined transport')
assert robot.state().step == g['step']
robot.gripper('left', 'open')
after = robot.action_status('left')
assert not after['holding'] and not after['gate']['permitted']
""")
            ],
            [fakes.finish_call()],
        ],
        profile="adaptive_no_pos",
        pos_budget_fraction=0,
    )
    stats = result["research"]["adaptive"]["execution_gate"]
    assert stats["refused"] == 2 and stats["confirmed"] == stats["used"] == 1
    assert [e["outcome"] for e in events if e["kind"] == "object_effect"] == [
        "holding",
        "release",
        "holding",
        "release",
    ]


def test_grip_while_moving_needs_a_receipt_before_transfer(run):
    result, _, _, _ = run(
        [
            [
                fakes.python_call("""
o = robot.measure("red")
x,y,z = o.center_xyz
robot.goto("left", (x, y, z + .1), pitch=90, yaw=0, roll=0)
robot.goto("left", (x, y, z), pitch=90, yaw=0, roll=0)
robot.goto("left", (x, y, z), grip="close")
state = robot.action_status("left")
assert state["holding"] and state["gate"]["restricted"], state
try:
    robot.goto("left", by=(0, 0, .1))
except RobotError as exc:
    assert "before motion" in str(exc)
else:
    raise AssertionError("combined close bypassed grip check")
assert robot.state().step == state["step"]
robot.confirm_action("left", "release", emergency=True)
robot.gripper("left", "open")
assert not robot.action_status("left")["gate"]["restricted"]
""")
            ],
            [fakes.finish_call()],
        ],
        profile="adaptive",
        pos_budget_fraction=0,
    )
    stats = result["research"]["adaptive"]["execution_gate"]
    assert stats["emergency"] == stats["used"] == stats["refused"] == 1


def test_unnamed_grip_without_independent_receipt_has_live_look_check(run):
    result, _, events, _ = run([
        [fakes.python_call("""
o=robot.measure("red")
x,y,z=o.center_xyz
robot.goto("left", (x,y,z+.1),pitch=90,yaw=0,roll=0)
robot.goto("left", (x,y,z),pitch=90,yaw=0,roll=0)
robot.goto("left", (x,y,z), grip="close")
before=robot.state().step
try:
    robot.goto("left",by=(0,0,.08))
except RobotError:
    pass
else:
    raise AssertionError("unbound carry")
""")],
        [fakes.python_call("""
r=robot.check_recovery("left")
assert r["check"]["kind"]=="look" and r["check"]["source"]=="execution_gate",r
assert robot.state().step==before
""")],
        [fakes.python_call("""
assert robot.action_status("left")["gate"]["evidence"]["source"]=="raw_view"
assert robot.state().step==before
""")],
        [fakes.finish_call()]], profile="adaptive", pos_budget_fraction=0)
    assert result["research"]["adaptive"]["execution_gate"]["refused"] == 1
    assert any(e["kind"]=="adaptive_attempt" and e["attempt"]["outcome"]=="execution_check" for e in events)
    assert any(e["kind"]=="adaptive_route" and e["next"]["reason"]=="execution_check"
               and e["next"].get("check",{}).get("kind")=="look" for e in events)
