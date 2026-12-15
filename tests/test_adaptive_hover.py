"""Fresh ranked grasp previews can start from a measured, aligned open hover."""

from copy import deepcopy

import fakes
import numpy as np
import pytest
from test_adaptive_geometry import scene_and_table  # noqa: F401
from test_adaptive_incremental import _arrive
from test_research_episode import run  # noqa: F401
from test_research_gaph import native  # noqa: F401

from hexashell.research.gaph import query


@pytest.fixture
def hovering(native):  # noqa: F811
    robot, host, gaph, _ = native
    gaph.adaptive = True
    target = robot.measure("red block")
    plan = robot.task_geometry(target, limit=1)["candidates"][0]
    hover = deepcopy(plan["pregrasp"])
    hover["xyz"][0] += 0.004
    hover["xyz"][2] += 0.015
    _arrive(host.driver, hover)
    return robot, host.driver, gaph, target, hover


def test_fresh_hover_starts_at_real_joints_and_only_previews(hovering, monkeypatch):
    robot, driver, gaph, target, hover = hovering
    side = hover["arm"]
    initial = driver.now.arms[side].joints.copy()
    starts = []
    original = query.ik.line_path

    def record(chain, start, *rest):
        starts.append(start.copy())
        return original(chain, start, *rest)

    monkeypatch.setattr(query.ik, "line_path", record)
    row = robot.task_geometry(target, limit=1)
    assert row["resume_contact"] and row["revision_check"]["basis"] == "measured_hover"
    assert row["revision_check"]["xy_error_m"] == pytest.approx(0.004, abs=0.001)
    best = row["candidates"][0]
    assert best["preview"]["pregrasp_steps"] == 0
    assert best["preview"]["contact_steps"] > 0 and best["contact"]["grip"] == "open"
    assert best["min_side_margin_m"] > row["uncertainty_m"]
    np.testing.assert_array_equal(initial, starts[-3])
    assert robot.goto(**best["contact"], dry_run=True).ok
    assert not driver.actions
    gaph.adaptive = False
    assert "resume_contact" not in robot.task_geometry(target, limit=1)


@pytest.mark.parametrize(
    "fault",
    [
        "offset",
        "angle",
        "low",
        "high",
        "blocked",
        "short",
        "tight",
        "goal",
        "error",
        "path",
        "margin",
    ],
)
def test_hover_never_replaces_full_route_without_evidence(hovering, monkeypatch, fault):
    robot, driver, _, target, hover = hovering
    side = hover["arm"]
    if fault in {"offset", "angle", "low", "high"}:
        if fault == "offset":
            hover["xyz"][1] += 0.016
        elif fault == "angle":
            hover["yaw"] += 15.0
        elif fault == "low":
            hover["xyz"][2] = target.top + 0.03
        elif fault == "high":
            hover["xyz"][2] = target.top + 0.14
        _arrive(driver, hover)
    elif fault == "blocked":
        driver.blocked[side] = True
    elif fault == "short":
        driver.short[side] = 5.0
    elif fault == "tight":
        driver.now.arms[side].gripper = 0.30
    elif fault == "goal":
        driver.grip_goal[side] = 0.30
    elif fault == "error":
        target.err_mm = 11.0
    else:
        preview = query._preview

        def reject(*args, **kwargs):
            plan, reason = preview(*args, **kwargs)
            if kwargs.get("resume_contact"):
                if fault == "path":
                    return None, "contact_path"
                plan["preview"]["closing_offset_m"] = 0.05
            return plan, reason

        monkeypatch.setattr(query, "_preview", reject)
    row = robot.task_geometry(target, limit=1)
    assert not row.get("resume_contact")
    assert row["candidates"][0]["preview"]["pregrasp_steps"] > 0
    assert not driver.actions


def test_native_observation_after_hover_suggests_contact_without_fake_arrival(run):  # noqa: F811
    _, _, events, _ = run(
        [
            [
                fakes.python_call("""
o = robot.measure("red block")
p = o.guidance["geometry"]["best"]["pregrasp"]
p["xyz"][2] += .015
assert robot.goto(**p).ok
robot.focus()
""")
            ],
            [
                fakes.python_call("""
o = robot.remeasure(o.id)
s = robot.operation()
assert s["phase"]=="pregrasp" and s["waypoint"]["stage"]=="contact",o.guidance
assert o.guidance["geometry"]["resume_contact"]
o = robot.remeasure(o.id)
assert o.guidance["geometry"]["resume_contact"]
s = robot.operation()
assert s["waypoint"]["stage"]=="contact"
assert robot.goto(**s["waypoint"]["preview"],dry_run=True).ok
""")
            ],
            [
                fakes.python_call("""
assert robot.goto(**s["waypoint"]["preview"]).ok
assert robot.action_status("right")["arrival"]["plan_check"]["stage"]=="contact"
""")
            ],
            [fakes.finish_call()],
        ],
        profile="adaptive",
        pos_budget_fraction=0,
    )
    checks = [e for e in events if e["kind"] == "adaptive_plan_check"]
    assert (
        len(checks) == 1
        and checks[0]["stage"] == "contact"
        and checks[0]["status"] == "matched"
    )
    assert not checks[0]["follows_pregrasp"]
    assert sum(e["kind"] == "goto" and not e.get("dry_run") for e in events) == 2
