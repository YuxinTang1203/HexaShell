"""Exercise task_geometry against the native RGB Scene, proxy and ARX X5 IK."""

import json
from dataclasses import replace

import numpy as np
import pytest
from test_research_gaph import native  # noqa: F401
from test_vision import FakeTable, OutlinesByColour, Scene, _hover_q, on_table

from hexashell.kernel.host import CallFailed
from hexashell.research.gaph.query import _relation


@pytest.fixture
def scene_and_table():
    point = (.28, -.14)
    red = on_table(point, (.05, .035, .05), 20., "red block", (200, 40, 40))
    blue = on_table((-.12, .08), (.04, .04, .04), 0., "blue block", (40, 60, 200))
    table = FakeTable([red, blue], start_q={"right": _hover_q("right", point), "left": np.zeros(6)})
    return Scene("http://fake", client=OutlinesByColour(table)), table


def test_two_leg_native_ik_and_failure_ranking(native):
    robot, host, gaph, log = native
    target = robot.measure("red block")
    first = robot.task_geometry(target)
    assert first["status"] == "estimated"
    assert len(first["candidates"]) == 3
    assert json.loads(json.dumps(first, allow_nan=False)) == first
    pick = first["candidates"][0]
    assert pick["preview"]["contact_steps"] > 0 and pick["preview"]["pregrasp_steps"] > 0
    assert pick["projected_width_m"] > 0 and pick["min_side_margin_m"] > first["uncertainty_m"]
    assert robot.goto(**pick["pregrasp"], dry_run=True).reached
    assert pick["contact"]["xyz"][:2] == pick["pregrasp"]["xyz"][:2]
    assert pick["contact"]["xyz"][2] < target.top < pick["pregrasp"]["xyz"][2]

    def failures(instance, arm):
        assert (instance, arm) == (target.id, "right")
        return [{"xyz": pick["contact"]["xyz"], "yaw": pick["contact"]["yaw"] + 180}]

    gaph.failure_history = failures
    reranked = robot.task_geometry(target.id, limit=6)
    assert reranked["candidates"][0]["contact"] != pick["contact"]
    assert reranked["candidates"][-1]["previous_failures"] == 1
    assert log[-1]["kind"] == "gaph_query"
    assert host.driver.actions == 0


def test_uncertainty_and_held_guards(native):
    robot, host, _, _ = native
    target = robot.measure("red block", cams=["head"])
    assert robot.task_geometry(target)["status"] == "needs_observation"
    target = robot.measure(target)
    target.err_mm = 100.
    result = robot.task_geometry(target)
    assert result["candidates"] == [] and result["rejections"]["margin_below_uncertainty"]
    target.on = "held by left"
    assert robot.task_geometry(target)["status"] == "no_candidate"
    assert host.driver.actions == 0


def test_freshness_and_input_validation(native):
    robot, host, gaph, _ = native
    t, b = robot.measure("red block"), robot.measure("blue block")
    for kwargs in (dict(limit=0), dict(limit=True), dict(arm="other"), dict(operation="drag"),
                   dict(operation="stack"), dict(operation="place", reference=t),
                   dict(operation="compare_size", reference=b, metric="pixels")):
        with pytest.raises(CallFailed):
            robot.task_geometry(t, **kwargs)
    gaph.measured(replace(b, found=False))
    with pytest.raises(CallFailed, match="current view"):
        robot.task_geometry(t, "stack", reference=b)
    host.snap.seq += 1
    with pytest.raises(CallFailed, match="current view"):
        robot.task_geometry(t)
    assert host.driver.actions == 0


def test_stack_overlap_and_measurement_limits(native):
    robot, host, _, _ = native
    t, b = robot.measure("red block"), robot.measure("blue block")
    q = robot.task_geometry(t, "stack", reference=b)
    assert q["reference_id"] == b.id and q["overlap_fraction"] == 0.
    assert q["support_consistent"] is not True
    assert q["placement_center_xyz"][2] == pytest.approx(b.top + t.size[2] / 2)
    assert host.driver.actions == 0

    # A hypothetical second, smaller block with the same center placed on t.
    placed = replace(t, id=33, size=(.02, .02, .02), top=t.top + .02, on=f"Thing#{t.id}",
                     center_xyz=tuple([*t.center[:2], t.top + .01]))
    aligned = _relation(placed, t, "stack", "height", {})
    assert aligned["support_consistent"] is True
    assert aligned["overlap_fraction"] == pytest.approx(1., abs=1.e-5)
    assert aligned["alignment_error_m"] == 0.
    held = _relation(replace(placed, on="held by right"), t, "stack", "height", {})
    assert held["support_consistent"] is None
    too_high = _relation(replace(placed, top=t.top + .05), t, "stack", "height", {})
    assert too_high["support_consistent"] is False


def test_size_comparison_reports_ambiguous_intervals(native):
    robot, _, _, _ = native
    t, b = robot.measure("red block"), robot.measure("blue block")
    assert robot.task_geometry(t, "compare_size", reference=b)["operation"] == "compare_size"
    for metric in ("height", "volume", "length", "width"):
        small = replace(t, id=33, size=(.01, .01, .01))
        assert _relation(small, t, "compare_size", metric, {})["size_order"] == "smaller"
        assert _relation(t, small, "compare_size", metric, {})["size_order"] == "larger"
        assert _relation(t, replace(t, id=33), "compare_size", metric, {})["size_order"] == "unknown"


def test_round_object_and_measurement_warning(native):
    robot, host, _, _ = native
    target = robot.measure("red block")
    target.round, target.grip_yaw = True, None
    assert robot.fast_grasp(target) is None
    result = robot.task_geometry(target, limit=1)
    assert result["status"] == "estimated" and len(result["candidates"]) == 1
    target.warning = "partly hidden"
    result = robot.task_geometry(target)
    assert result["status"] == "needs_observation" and not result["candidates"]
    assert host.driver.actions == 0


def test_alignment_is_not_support_evidence(native):
    robot, _, _, _ = native
    t = robot.measure("red block")
    other = replace(t, id=77, grip_yaw=t.grip_yaw + 135., on=f"Thing#{t.id}", top=t.top + t.size[2])
    result = _relation(other, t, "align", "height", {})
    assert result["status"] == "estimated" and result["support_consistent"] is None
    assert result["axis_correction_deg"] == pytest.approx(45.)
