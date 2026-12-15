"""Exercise task_geometry against the native RGB Scene, proxy and ARX X5 IK."""

import json
from dataclasses import replace
from itertools import pairwise

import fakes
import numpy as np
import pytest
from test_research_episode import run  # noqa: F401
from test_research_gaph import native  # noqa: F401
from test_vision import FakeTable, OutlinesByColour, Scene, _hover_q, on_table

from hexashell.kernel.host import CallFailed
from hexashell.research.gaph import query
from hexashell.research.gaph.query import _contact_check, _relation


@pytest.fixture
def scene_and_table():
    point = (.28, -.14)
    red = on_table(point, (.05, .035, .05), 20., "red block", (200, 40, 40))
    blue = on_table((-.12, .08), (.04, .04, .04), 0., "blue block", (40, 60, 200))
    table = FakeTable([red, blue], start_q={"right": _hover_q("right", point), "left": np.zeros(6)})
    return Scene("http://fake", client=OutlinesByColour(table)), table


def test_automatic_ranked_grasp_is_advisory_and_replaced_by_new_measurement(run):
    result, _, events, _ = run([
        [fakes.python_call("o=robot.measure('red block')")],
        [fakes.python_call("o=robot.measure(o, cams=['head'])")],
        [fakes.finish_call()],
    ], profile="adaptive", pos_budget_fraction=0)
    routes = [event for event in events if event["kind"] == "adaptive_route"]
    first, second = routes[1:]
    assert first["candidate"]["provisional"] and not first["focus"]
    assert first["next"]["reason"] == "ranked_grasp" and "Confirm" in first["next"]["advice"]
    assert first["geometry"]["best"]["contact"]["arm"] == "right"
    assert second["geometry"]["status"] == "needs_observation"
    assert "best" not in second["geometry"]
    assert second["object"]["version"] > first["object"]["version"]
    assert result["step"] == 0 and result["research"]["adaptive"]["events"]["automatic_queries"] == 2


def test_native_ik_and_failure_ranking(native):
    robot, host, gaph, log = native
    target = robot.measure("red block")
    first = robot.task_geometry(target)
    assert first["status"] == "estimated"
    assert len(first["candidates"]) == 3
    assert json.loads(json.dumps(first, allow_nan=False)) == first
    pick = first["candidates"][0]
    assert first["lift_source"] == "clearance_probe" and first["lift_m"] == .10
    assert pick["lift_status"] == "full"
    assert pick["trial_lift"]["xyz"][2] == pytest.approx(pick["contact"]["xyz"][2] + .03)
    assert pick["lift"]["xyz"][2] == pytest.approx(pick["contact"]["xyz"][2] + .10)
    assert "grip" not in pick["trial_lift"] and "grip" not in pick["lift"]
    assert pick["contact"]["yaw"] == pick["trial_lift"]["yaw"] == pick["lift"]["yaw"]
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
    assert reranked["last_contact_check"]["inspect"] == "inconclusive"
    assert reranked["candidates"][0]["contact"] != pick["contact"]
    assert reranked["candidates"][-1]["previous_failures"] == 1
    assert log[-1]["kind"] == "gaph_query"
    assert host.driver.actions == 0


def test_each_leg_continues_from_previous_path_end(native, monkeypatch):
    robot, host, _, _ = native
    target = robot.measure("red block")
    paths = []
    original = query.ik.line_path

    def record(chain, start, *args):
        path, reason = original(chain, start, *args)
        if path:
            paths.append((start.copy(), path.waypoints[-1].copy()))
        return path, reason

    monkeypatch.setattr(query.ik, "line_path", record)
    result = robot.task_geometry(target, lift_m=.070, limit=1)
    assert result["lift_source"] == "requested" and result["lift_m"] == .070
    pick = result["candidates"][0]
    assert pick["lift"]["xyz"][2] == pytest.approx(pick["contact"]["xyz"][2] + .070)
    assert len(paths) == 4
    for previous, current in pairwise(paths):
        np.testing.assert_array_equal(previous[1], current[0])
    paths.clear()
    short = robot.task_geometry(target, lift_m=.02, limit=1)["candidates"][0]
    assert len(paths) == 3 and short["preview"]["lift_steps"] == 0
    assert short["trial_lift"] == short["lift"]
    assert short["trial_lift"]["xyz"] is not short["lift"]["xyz"]
    assert host.driver.actions == 0


def test_unreachable_full_lift_retains_verified_short_path_only(native):
    robot, host, _, _ = native
    target = robot.measure("red block")
    result = robot.task_geometry(target, arm="right", lift_m=.9, limit=1)
    pick, = result["candidates"]
    assert pick["lift_status"] == "trial_only" and pick["lift"] is None
    assert pick["trial_lift"]["arm"] == "right" and "grip" not in pick["trial_lift"]
    assert pick["lift_reason"] == "lift_ik" and result["rejections"]["lift_ik"]
    assert result["arms_checked"] == ["right"] and host.driver.actions == 0


def test_approach_fallback_and_arm_restriction(native, monkeypatch):
    robot, host, _, _ = native
    target = robot.measure("red block")
    original = query._preview
    calls = []

    def limited(driver, arm, xyz, yaw, pre_z, lift_m):
        calls.append((arm, round(pre_z - target.top, 3)))
        if arm == "right":
            return None, "trial_lift_path"
        if pre_z > target.top + .065:
            return None, "pregrasp_ik"
        # Force fallback while exercising native IK on the known reachable side.
        plan, reason = original(driver, "right", xyz, yaw, pre_z, lift_m)
        if plan:
            for key in ("pregrasp", "contact", "trial_lift", "lift"):
                plan[key]["arm"] = arm
        return plan, reason

    monkeypatch.setattr(query, "_preview", limited)
    right = robot.task_geometry(target, arm="right")
    assert not right["candidates"] and right["reason"] == "trial_lift_unreachable"
    assert len(calls) <= 6 and set(calls) == {("right", .09)}
    calls.clear()
    both = robot.task_geometry(target, limit=1)
    assert both["arm"] == "left" and both["arms_checked"] == ["right", "left"]
    assert calls[-2:] == [("left", .09), ("left", .06)]
    assert both["candidates"][0]["pregrasp"]["xyz"][2] == pytest.approx(target.top + .06)
    assert both["rejections"]["pregrasp_ik"] and both["rejections"]["trial_lift_path"]
    assert host.driver.actions == 0


def test_adaptive_wrist_pose_and_grasp_require_empty_arm(native, monkeypatch):
    robot, host, gaph, _ = native
    target = robot.measure("red block", cams=["head"])
    gaph.adaptive = True
    pose = gaph.dispatch("gaph_view_pose", (target.id,), {})
    assert pose["arm"] in host.rig.arms
    for state in (True, None):
        monkeypatch.setattr(host.driver, "holding", lambda arm, state=state: state)
        with pytest.raises(CallFailed, match="empty arm"):
            gaph.dispatch("gaph_view_pose", (target.id,), {})
        result = robot.task_geometry(target)
        assert not result["arms_checked"] and result["reason"] == "target_held_or_arm_not_empty"
    assert host.driver.actions == 0


def test_prior_contact_is_checked_against_fresh_geometry(native):
    robot, host, gaph, _ = native
    target = robot.measure("red block")
    failed = dict(step=4, xyz=[*target.center[:2], target.top + .05], yaw=0.)
    gaph.failure_history = lambda instance, arm: [failed]
    check = robot.task_geometry(target)["last_contact_check"]
    assert check["inspect"] == "height" and check["step"] == 4
    failed["xyz"] = [target.center[0] + .3, target.center[1], target.top - .015]
    check = robot.task_geometry(target)["last_contact_check"]
    assert check["inspect"] == "position_or_visibility"
    assert host.driver.actions == 0


@pytest.mark.parametrize(("opening_margin", "side_margin", "inspect"), [
    (-.001, -.004, "jaw_axis_or_width"),
    (.030, -.002, "centering"),
    (.030, .009, "inconclusive"),
])
def test_contact_check_separates_width_from_centering(opening_margin, side_margin, inspect):
    from types import SimpleNamespace

    target = SimpleNamespace(top=.9, size=(.1, .05, .06), err_mm=3.)
    contact = dict(step=3, xyz=[0., 0., .88], yaw=30.)
    section = dict(status="estimated", centered_xyz=[.005, 0., .88],
                   opening_margin_m=opening_margin, min_side_margin_m=side_margin)
    workspace = SimpleNamespace(grip_section=lambda point, yaw: section)
    assert _contact_check(workspace, target, contact)["inspect"] == inspect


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
                   dict(lift_m=0), dict(lift_m=-1), dict(lift_m=True), dict(lift_m=float("nan")),
                   dict(lift_m=float("inf")), dict(operation="stack", reference=b, lift_m=.1),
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
    assert result["reason"] == "review_measurement_warning"
    assert result["section"]["status"] == "estimated"
    assert result["section"]["projected_width_m"] > 0
    assert "centered_xyz" not in result["section"]
    assert host.driver.actions == 0


def test_alignment_is_not_support_evidence(native):
    robot, _, _, _ = native
    t = robot.measure("red block")
    other = replace(t, id=77, grip_yaw=t.grip_yaw + 135., on=f"Thing#{t.id}", top=t.top + t.size[2])
    result = _relation(other, t, "align", "height", {})
    assert result["status"] == "estimated" and result["support_consistent"] is None
    assert result["axis_correction_deg"] == pytest.approx(45.)


def test_held_lift_fallback_preserves_actual_orientation_and_closure(native, monkeypatch):
    from types import SimpleNamespace
    from hexashell.research.gaph.query import held_lift
    from hexashell.motion import ik

    _, host, _, _ = native
    driver = host.driver
    actual = host._state().arms["right"]
    state = replace(actual, holding=True)
    close = (*state.at[:2], state.at[2] - .025)
    probes = []

    def solve(side, target, start, flip):
        probes.append(target[:3, 3])
        assert not flip and side == "right"
        answer = SimpleNamespace(reached=len(probes) == 2, clear=True, q=start)
        return (None, "", target, answer), []

    monkeypatch.setattr(driver, "_solve", solve)
    monkeypatch.setattr(ik, "line_path", lambda *args: (object(), None))
    assert held_lift(driver, "right", replace(state, holding=None), close, .1)["status"] == "verify_hold"
    assert held_lift(driver, "right", state, close, .02)["status"] == "verify_displacement"
    assert not probes
    result = held_lift(driver, "right", state, close, .1)
    assert result["status"] == "preview" and result["inward_m"] == .02
    next_move = result["suggestion"]
    assert next_move["xyz"][2] == pytest.approx(close[2] + .1)
    assert tuple(next_move[k] for k in ("pitch", "yaw", "roll")) == state.angles
    assert "grip" not in next_move and np.linalg.norm(probes[1] - probes[0]) == pytest.approx(.02)
    assert held_lift(driver, "right", state, close, .1)["status"] == "no_fixed_wrist_path"
    assert driver.actions == 0


def test_thin_target_reports_clearance_without_fabricating_grasp(native):
    from hexashell.research.adaptive import geometry_summary
    from hexashell.research.gaph.query import task_geometry

    robot, host, gaph, _ = native
    block = robot.measure("red block")
    thin = replace(block, top=host.rig.table_z + .010, size=(.05, .03, .010))
    info = geometry_summary(task_geometry(gaph, thin))
    assert info["reason"] == "no_vertical_contact_below_top" and "best" not in info
    assert info["contact_floor_m"] > info["estimated_top_m"] == thin.top


def test_lift_tilt_from_predicted_and_real_joints_is_only_a_preview(native):
    from hexashell.motion.pose import rotation_of
    from hexashell.geometry import homogeneous

    _, host, _, _ = native
    driver = host.driver
    arm = "right"
    q = driver.now.arms[arm].joints
    point = [.065, -.100, .870]
    target = homogeneous(rotation_of(60., 0., 0.), [*point[:2], .989])
    (_, _, _, start), _ = driver._solve(arm, target, q, flip=False)
    assert start.reached
    q[:] = start.q
    plan, reason = query._preview(driver, arm, point, 58., .930, .1)
    assert reason is None and plan["lift_status"] == "trial_only" and plan["lift"] is None
    alt = plan["tilt_preview"]
    assert alt["pitch"] in (70., 80.) and alt["yaw"] == 58.
    assert "grip" not in alt and alt["gentle"] and alt["xyz"] == pytest.approx([.065, -.100, .970])
    for name in ("pregrasp", "contact", "trial_lift"):
        pose = plan[name]
        target = homogeneous(rotation_of(90., pose["yaw"], 0.), pose["xyz"])
        (_, _, _, sol), _ = driver._solve(arm, target, q, flip=False)
        assert sol.reached
        q[:] = sol.q
    actual = driver.chains[arm].grasp_pose(q)
    from hexashell.motion.pose import angles_of
    state = replace(host._state().arms[arm], holding=True, at=actual[:3, 3], angles=angles_of(actual[:3, :3]))
    held = query.held_lift(driver, arm, state, point, .1)
    assert held["status"] == "no_fixed_wrist_path" and "suggestion" not in held
    assert held["tilt_preview"]["pitch"] in (70., 80.)
    assert held["tilt_preview"]["xyz"][:2] == list(state.at[:2])
    assert driver.actions == 0


def test_adaptive_preserves_rechecked_fast_axis_unless_failed_or_shifted(native, monkeypatch):
    robot, host, gaph, _ = native
    gaph.adaptive = True
    o = robot.measure("red block")
    fast = robot.fast_grasp(o)["contact"]
    assert fast["yaw"] == o.grip_yaw and o.err_mm > 0
    delta = 0.
    # Both synthetic sections still have to pass the native path checks.
    def alternatives(workspace, t, geometry, rejected):
        for angle, width, shift in ((o.grip_yaw + 90., .025, 0.), (o.grip_yaw, .04, delta)):
            x, y, z = fast["xyz"]
            yield dict(xyz=[x + shift, y, z], yaw=angle, projected_width_m=width,
                       min_side_margin_m=(host.rig.gripper.open_gap_m - width) / 2, center_offset_m=shift)
    monkeypatch.setattr(query, "_sections", alternatives)
    def first():
        return robot.task_geometry(o, limit=1)["candidates"][0]["contact"]
    assert first()["yaw"] == fast["yaw"]
    gaph.failure_history = lambda *args: [fast]
    assert first()["yaw"] != fast["yaw"]
    gaph.failure_history = None
    delta = o.err_mm / 1000 + .001
    assert first()["yaw"] != fast["yaw"]
    assert host.driver.actions == 0
