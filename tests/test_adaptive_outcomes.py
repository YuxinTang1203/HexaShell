"""Tests for checks on observed effects, independent of model or task names."""

from types import SimpleNamespace

import fakes
import numpy as np
import pytest
from test_adaptive_association import scene_and_table  # noqa: F401
from test_research_episode import run  # noqa: F401
from test_vision import head

from hexashell.research.openvl.outcomes import OutcomeChecks
from hexashell.research.openvl.silhouette import boundary_vote


@pytest.mark.parametrize(
    "motion,expected",
    [
        ("moved", "consistent"),
        ("static", "inconsistent"),
        ("blocked", "unknown"),
        ("blank", "unknown"),
        ("both", "unknown"),
    ],
)
def test_silhouette_uses_registered_contrast_when_texture_is_sparse(motion, expected):
    camera = head()
    close = np.eye(4)
    close[:3, 3] = (0.0, 0.0, 0.80)
    now = close.copy()
    now[0, 3] -= 23 * camera.to_camera(close[:3, 3])[0, 2] / camera.fx
    start = np.zeros((480, 640), dtype=np.uint8)
    start[200:256, 286:304] = 180
    mask = start > 0
    end = start.copy()
    shifted = np.roll(start, 23, axis=1)
    if motion == "moved":
        end = shifted
    if motion == "both":
        end += shifted
    if motion == "blank":
        start[:] = 0
    result = boundary_vote(
        start,
        end,
        mask,
        np.full_like(mask, motion == "blocked"),
        camera,
        close,
        now,
        dict(status="unknown"),
        mask,
    )
    assert result["status"] == expected


def test_release_requires_distinct_fresh_observations_and_clearance():
    events = []
    checks = OutcomeChecks(events.append)
    checks.begin(dict(outcome="release", arm="left", instance_id=7, step=5), (0, 0, 0))
    state = SimpleNamespace(arms={"left": SimpleNamespace(at=(0, 0, 0))})

    def observe(step, x, **changes):
        row = dict(
            step=step,
            current=True,
            instance_id=7,
            views=["head", "left_wrist"],
            source={"measurement_id": str(step)},
            geometry=dict(err_mm=1, center_xyz=[x, 0, 0]),
            relations={"on": "support"},
        )
        checks.observe(dict(row, **changes), state, None)
        return checks.context(step)["left"]

    assert observe(6, 0)["reason"] == "need_later_view"
    assert observe(6, 0)["status"] == "unknown"
    assert observe(7, 0)["reason"] == "hand_near_release"
    state.arms["left"].at = (0, 0, 0.1)
    assert observe(8, 0, warning="occluded")["status"] == "unknown"
    assert observe(9, 0.002)["status"] == "consistent"
    assert observe(10, 0, instance_id=8)["status"] == "unknown"
    assert observe(11, 0.04)["status"] == "inconsistent"
    assert checks.context(12)["left"]["status"] == "unknown"
    checks.begin(
        dict(outcome="holding", arm="right", instance_id=7, step=12), (0, 0, 0)
    )
    assert "left" not in checks.context(12)
    checks.retire("right")
    assert not checks.context(12)


def test_contradiction_overrides_weak_motion_match():
    checks = OutcomeChecks(lambda e: None)
    checks.begin(dict(outcome="holding", arm="left", instance_id=1, step=0), (0, 0, 0))
    checks.follow(2, {"left": dict(status="inconsistent", instance_id=1)})
    checks.observe(
        dict(step=2, current=True, instance_id=1),
        None,
        dict(status="consistent", residual_m=0.002),
    )
    assert checks.context(2)["left"]["reason"] == "conflicting_motion_evidence"
    assert checks.context(2)["left"]["status"] == "inconsistent"


@pytest.mark.parametrize(
    "profile", ["adaptive", "adaptive_no_pos", "adaptive_no_openvl", "adaptive_no_gaph"]
)
def test_action_status_in_same_sandbox_cell(run, profile):
    _, _, events, _ = run(
        [
            [
                fakes.python_call(f"""
o = robot.measure('red block')
x,y,z = o.center_xyz
robot.goto('left', (x,y,z+.10), pitch=90, yaw=0, roll=0, grip=1.)
a = robot.action_status('left')
assert a['arrival']['reached'] and a['step'] == robot.state().step
robot.goto('left', (x,y,z), pitch=90, yaw=0, roll=0)
assert robot.gripper('left','close').holding
a = robot.action_status('left')
assert a['holding'] and ('effect' in a) == {profile != "adaptive_no_openvl"}
if 'effect' in a:
    assert a['effect']['outcome']=='holding' and a['effect']['status']=='unknown'
robot.goto('left', by=(0,0,.04))
assert robot.gripper('left','close').holding
b = robot.action_status('left')
if 'effect' in a:
    assert a['effect']['action_step'] == b['effect']['action_step']
""")
            ],
            [fakes.finish_call()],
        ],
        profile=profile,
        pos_budget_fraction=0,
    )
    effects = [e for e in events if e["kind"] == "object_effect"]
    assert len(effects) == 2
    if profile != "adaptive_no_openvl":
        assert (
            effects[-1]["continued"]
            and effects[0]["instance_id"] == effects[1]["instance_id"] == 1
        )
