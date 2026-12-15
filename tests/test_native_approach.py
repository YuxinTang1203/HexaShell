"""Actual Python cells, native scene/driver, scripted model requests."""

import fakes
import pytest
from test_research_episode import run  # noqa: F401
from test_adaptive_geometry import scene_and_table  # noqa: F401


def episode(run, cells, profile="adaptive"):
    return run(
        [[fakes.python_call(c)] for c in cells] + [[fakes.finish_call()]],
        profile=profile,
        pos_budget_fraction=0,
    )


@pytest.mark.parametrize(
    "profile", ["adaptive", "adaptive_no_pos", "adaptive_no_openvl"]
)
def test_explicit_choice_resolves_multiple_observations_and_reaches_contact(
    run, profile
):
    _, _, events, _ = episode(
        run,
        [
            """o=robot.measure('red block')
b=robot.measure('blue block')
assert not robot.operation().get('waypoint') and not robot.state().step
""",
            """m=robot.approach(o,arm='right')
assert m.ok and not m.dry_run
s=robot.action_status(m.arm)
assert not s['holding'] and s['operation']['instance_id']==o.id
assert s['operation']['phase']=='contact' and not s['operation']['provisional']
assert s['arrival']['plan_check']['status']=='matched'
""",
        ],
        profile,
    )
    legs = [
        e["stage"]
        for e in events
        if e["kind"] == "adaptive_plan_check" and e["status"] == "matched"
    ]
    assert legs == ["pregrasp", "contact"]
    assert not [e for e in events if e["kind"] == "gripper"]
    assert sum(e["kind"] == "adaptive_approach" for e in events) == 1


def test_resume_current_pregrasp_once_and_reject_old_observation(run):
    _, _, events, _ = episode(
        run,
        [
            """
o=robot.measure('red block')
fresh=robot.measure(o)
try:
    robot.approach(o)
except ValueError:
    pass
else:
    raise AssertionError("replaced observation")
assert robot.state().step==0
assert robot.goto(**robot.operation()['waypoint']['preview']).ok
""",
            """
m=robot.approach(fresh)
assert m.ok
step=robot.state().step
try:
    robot.approach(fresh.id)
except ValueError:
    pass
else:
    raise AssertionError("repeated contact")
assert robot.state().step==step
""",
        ],
    )
    assert [x["stage"] for x in events if x["kind"] == "adaptive_approach"] == [
        "contact"
    ]
    assert sum(e["kind"] == "goto" and e.get("steps", 0) > 0 for e in events) == 2


def test_no_plan_or_partial_observation_cannot_trigger_motion(run):
    result, _, _, _ = episode(
        run,
        [
            """
o=robot.measure('red block',cams=['head'])
try:
    robot.approach(o)
except ValueError:
    pass
else:
    raise AssertionError("unverified approach")
"""
        ],
    )
    assert result["step"] == 0


def test_no_approach_when_geometry_disabled(run):
    episode(run, ["assert not hasattr(robot, 'approach')"], "adaptive_no_gaph")


def test_interrupted_contact_cannot_resume_from_a_saved_waypoint(run):
    _, _, events, _ = episode(
        run,
        [
            """
o=robot.measure("red block")
robot.focus(o)
assert robot.goto(**robot.operation()["waypoint"]["preview"]).ok
s=robot.state().step
robot.measure("blue block")
try:
    robot.approach(o)
except ValueError:
    pass
else:
    raise AssertionError("retired pregrasp")
assert robot.state().step==s
"""
        ],
    )
    assert not [e for e in events if e["kind"] == "adaptive_approach"]


def test_clear_choice_sees_native_notes_and_next_action(run):
    _, _, events, _ = episode(
        run,
        [
            """
o=robot.measure("red block")
assert "robot.approach(" in str(o),o
""",
            """
m=robot.approach(o)
assert "contact matched" in str(m) and m.ok,m
""",
        ],
    )
    contexts = [e["context"] for e in events if e["kind"] == "research_context"]
    assert "NEXT ACTION\nOnly if" in contexts[1] and "robot.approach(" in contexts[1]
    assert "robot.approach(" not in contexts[-1]
