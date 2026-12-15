"""Native worker continuity with scripted tool calls and the deterministic RGB grip table.

The fake table carries a nearby box rigidly and snaps a released box to the
table. These tests exercise API, evidence and receipt continuity, not friction,
physical placement success or the model's willingness to follow suggestions.
"""

import fakes
import pytest
from test_adaptive_association import scene_and_table  # noqa: F401
from test_research_episode import run  # noqa: F401
from test_vision import _hover_q, on_table


@pytest.mark.parametrize(
    "lower", [False, True], ids=["release_above_table", "lower_before_release"]
)
def test_two_sequential_native_objects_across_python_cells(run, scene_and_table, lower):  # noqa: F811
    _, table = scene_and_table
    xy = (0.15, -0.15)
    table.q["right"] = _hover_q("right", xy)
    table.boxes.append(
        on_table(xy, (0.04, 0.03, 0.04), label="blue block", color=(40, 40, 200))
    )
    commands = [
        """
masks = robot.find('head', 'block')
assert len(masks)==2, masks
left, right = sorted(masks, key=lambda mask: mask.centroid[0])
a = robot.measure(left)
b = robot.measure(right)
assert a.found and b.found and a.id != b.id and not robot.state().step
""",
        """
m = robot.approach(a, arm='left')
s = robot.action_status(m.arm)
assert m.ok and not s['holding'] and s['arrival']['plan_check']['status']=='matched', s
first = s['operation']
assert first['instance_id']==a.id and first['phase']=='contact', first
""",
        """
g = robot.gripper(m.arm, 'close')
assert g.holding, g
s = robot.action_status(m.arm)
assert s['operation']['operation_id']==first['operation_id']
assert s['operation']['result']['instance_id']==a.id
assert s['held_pose']['instance_id']==a.id, s
""",
        """
assert robot.goto(m.arm, by=(0,0,.032)).ok
s = robot.action_status(m.arm)
assert s['holding'] and not s['gate']['restricted'], s
assert s['effect']['instance_id']==a.id and s['effect']['outcome']=='holding', s
assert s['effect']['status']=='unknown', s
p = robot.held_pose(m.arm)
assert p['status']=='predicted' and p['risk']=='tentative', p
robot.look('head')
""",
        """
# A preplanned small transfer for this deterministic fixture only.
step = robot.state().step
x,y,z = p['center_xyz']
q = robot.carry_preview(m.arm, (x+.02, y, z), instance_id=a)
assert q['status']=='preview' and 'grip' not in q['suggestion'], q
assert robot.state().step==step and robot.action_status(m.arm)['holding']
assert robot.goto(**q['suggestion']).ok
p2 = robot.held_pose(m.arm)
assert p2['instance_id']==a.id and abs(p2['center_xyz'][0]-x-.02)<.005, p2
""",
        f"""
if {lower}:
    x2,y2,z2 = p2["center_xyz"]
    down = robot.carry_preview(m.arm, (x2, y2, z2-.028), instance_id=a.id)
    assert down['status']=='preview', down
    assert robot.goto(**down['suggestion']).ok
assert not robot.gripper(m.arm, 'open').holding
assert not robot.held_pose(m.arm)
assert robot.action_status(m.arm)['operation']['phase']=='released'
assert robot.goto(m.arm, by=(0,0,.08), pitch=90, yaw=0, roll=0).ok
robot.look('head')
""",
        """
fresh = robot.remeasure(a.id, cams=['head','left_wrist'])
assert fresh.found and fresh.id==a.id and fresh.guidance['current'], fresh
check = robot.action_status(m.arm)['placement_check']
assert check['instance_id']==a.id and check['status'] in ('unverified', 'inspect_displacement'), check
assert check['release_step']<check['step']
assert not robot.object_memory(b.id)['current']
""",
        """
robot.wait(1)
later = robot.remeasure(a.id, cams=['head', 'left_wrist'])
support = robot.action_status(m.arm)['effect']
assert later.found and support['status']=='consistent', support
assert support['outcome']=='release' and support['reason']=='post_release_displacement', support
""",
        """
b2 = robot.measure(b)
assert b2.found and b2.id==b.id and b2.guidance['current']
n = robot.approach(b2, arm='right')
second = robot.operation(n.arm)
assert n.ok and second['instance_id']==b.id and second['phase']=='contact', second
assert first['operation_id']!=second['operation_id']
assert robot.gripper(n.arm, 'close').holding
assert robot.action_status(n.arm)['operation']['result']['instance_id']==b.id
""",
    ]
    _, _, events, cells = run(
        [[fakes.python_call(code)] for code in commands] + [[fakes.finish_call()]],
        profile="adaptive",
        pos_budget_fraction=0,
    )
    assert len(cells) == len(commands)
    effects = [e for e in events if e["kind"] == "object_effect"]
    assert [e["outcome"] for e in effects] == ["holding", "release", "holding"]
    assert (
        effects[0]["operation_id"]
        == effects[1]["operation_id"]
        != effects[2]["operation_id"]
    )
    assert (
        effects[0]["instance_id"]
        == effects[1]["instance_id"]
        != effects[2]["instance_id"]
    )
    assert [
        e["stage"]
        for e in events
        if e["kind"] == "adaptive_plan_check" and e["status"] == "matched"
    ] == ["pregrasp", "contact"] * 2
    assert [e["status"] for e in events if e["kind"] == "adaptive_carry_preview"] == [
        "preview"
    ] * (2 if lower else 1)
    displacement = [e for e in events if e["kind"] == "adaptive_release_displacement"]
    assert len(displacement) == 2
    expected = "unverified" if lower else "inspect_displacement"
    assert all(e["status"] == expected for e in displacement), displacement


def test_minimal_native_uses_only_explicit_fast_and_native_motion(run, scene_and_table):  # noqa: F811
    """Scripted hands on the same RGB table, without adaptive tools or action gates."""
    _, table = scene_and_table
    xy = (0.15, -0.15)
    table.q["right"] = _hover_q("right", xy)
    table.boxes.append(on_table(xy, (0.04, 0.03, 0.04), label="blue block", color=(40, 40, 200)))
    cells = [
        """
for name in ('approach', 'focus', 'task_geometry', 'action_status', 'confirm_action', 'carry_preview'):
    assert not hasattr(robot, name), name
masks = sorted(robot.find('head', 'block'), key=lambda m: m.centroid[0])
a, b = [robot.measure(mask) for mask in masks]
assert a.found and b.found and a.id != b.id
assert a.guidance is None and b.guidance is None
def pick(o):
    plan = robot.fast_grasp(o)
    assert plan
    for leg in ('pregrasp', 'contact'):
        assert robot.goto(**plan[leg], dry_run=True).ok
        m = robot.goto(**plan[leg])
        assert m.ok and m.reached and not m.blocked, m
    assert robot.gripper(m.arm, 'close').holding
    return m.arm
side = pick(a)
assert side == 'left'
""",
        """
assert robot.goto(side, by=(0,0,.032)).ok
robot.look('head')
""",
        """
assert robot.goto(side, by=(.02,0,0)).ok
assert robot.goto(side, by=(0,0,-.028)).ok
assert not robot.gripper(side, 'open').holding
assert robot.goto(side, by=(0,0,.08)).ok
robot.look('head')
""",
        """
placed = robot.remeasure(a.id, cams=['head','left_wrist'])
assert placed.found and placed.id==a.id
fresh = robot.measure(b)
assert fresh.found and fresh.id==b.id
assert pick(fresh)=='right'
"""]
    result, _, events, _ = run(
        [[fakes.python_call(code)] for code in cells] + [[fakes.finish_call()]],
        profile="minimal_native", budget_s=480, request_timeout_s=90, paired_request_limit=32,
    )
    assert result["research"]["gaph"] == dict(fast_calls=2, fast_plans=2, agp_opened=0, hints=0)
    assert [e["holding"] for e in events if e["kind"] == "gripper"] == [True, False, True]
    assert not any(e["kind"].startswith("adaptive_") or e["kind"] in ("gaph_query", "gaph_hint") for e in events)
