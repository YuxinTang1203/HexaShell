"""Offline automatic grasp revisions against the native RGB Scene and ARX X5 IK."""

import json

import numpy as np
import pytest
from test_adaptive_geometry import scene_and_table  # noqa: F401
from test_research_gaph import native  # noqa: F401
from test_vision import FakeTable, OutlinesByColour, Scene, _hover_q, on_table

from hexashell.geometry import homogeneous
from hexashell.motion.pose import rotation_of
from hexashell.research.adaptive import geometry_summary
from hexashell.research.gaph import query
from hexashell.research.gaph.incremental import IncrementalGrasp
from hexashell.research.gaph.workspace import GeometryWorkspace
from hexashell.vision.robotmask import robot_mask


@pytest.fixture
def saved(native):  # noqa: F811
    robot, host, gaph, _ = native
    t = robot.measure("red block")
    raw = robot.task_geometry(t)
    summary = dict(geometry_summary(raw), best=raw["candidates"][0])
    cache = IncrementalGrasp()
    cache.remember(gaph, t.id, summary, None, None)
    return robot, host, gaph, t, cache, summary


def _arrive(driver, waypoint):
    arm = waypoint["arm"]
    state = driver.now.arms[arm]
    target = homogeneous(rotation_of(90., waypoint["yaw"], 0.), waypoint["xyz"])
    (_, _, _, sol), _ = driver._solve(arm, target, state.joints.copy(), flip=False)
    assert sol.reached and sol.clear
    state.joints = sol.q.copy()
    state.flange = driver.chains[arm].flange(sol.q)
    return state


def _watch_paths(monkeypatch):
    starts = []
    original = query.ik.line_path

    def record(chain, start, *args):
        starts.append(start.copy())
        return original(chain, start, *args)

    monkeypatch.setattr(query.ik, "line_path", record)
    monkeypatch.setattr(query, "_sections", lambda *a: pytest.fail("Full candidate scan"))
    return starts


def test_same_frame_reuses_detached_preview_and_never_changes_explicit_query(saved, monkeypatch):
    robot, host, gaph, t, cache, summary = saved
    summary["best"]["contact"]["xyz"][0] = -99
    # A distinct measurement of the exact same pixels, frame and arm.
    again = robot.measure(t)
    with monkeypatch.context() as patch:
        patch.setattr(query, "_preview", lambda *a, **k: pytest.fail("Repeated IK"))
        patch.setattr(GeometryWorkspace, "grip_section", lambda *a: pytest.fail("Repeated section"))
        first = cache.refresh(gaph, again.id, None, None)
        assert first["revision_mode"] == "reuse" and not first["resume_contact"]
        assert first["revision_check"]["basis"] == "exact"
        first["candidates"][0]["contact"]["xyz"][0] = -22
        second = cache.refresh(gaph, again.id, None, None)
    explicit = robot.task_geometry(again)
    assert "revision_mode" not in explicit and "resume_contact" not in explicit
    assert second["candidates"] == explicit["candidates"][:1]
    assert len(explicit["candidates"]) == 3
    cache.clear()
    assert cache.refresh(gaph, again.id, None, None) is None
    assert not host.driver.actions


def test_small_change_checks_one_new_center_width_and_four_paths(saved, monkeypatch):
    _, host, gaph, t, cache, summary = saved
    previous = summary["best"]["contact"]
    t.top += .002
    t.center_xyz = (t.center[0] + .002, *t.center[1:])
    t.grip_yaw += 182.  # The short axis is unoriented.
    sections = []
    original = GeometryWorkspace.grip_section

    def record(workspace, point, yaw):
        section = original(workspace, point, yaw)
        sections.append(section)
        return section

    monkeypatch.setattr(GeometryWorkspace, "grip_section", record)
    starts = _watch_paths(monkeypatch)
    revised = cache.refresh(gaph, t.id, None, None)
    assert revised["revision_mode"] == "refine" and not revised["resume_contact"]
    assert revised["revision_check"]["basis"] == "local"
    assert len(starts) == 4 and len(sections) == len(revised["candidates"]) == 1
    plan = revised["candidates"][0]
    assert plan["pregrasp"]["xyz"][2] == pytest.approx(t.top + .09)
    assert plan["contact"]["xyz"][2] == pytest.approx(previous["xyz"][2] + .002)
    assert plan["contact"]["xyz"] == sections[0]["centered_xyz"]
    assert plan["contact"]["xyz"][:2] != previous["xyz"][:2]
    assert plan["contact"]["yaw"] == pytest.approx(previous["yaw"] + 2.)
    assert plan["projected_width_m"] == sections[0]["projected_width_m"]
    margin = sections[0]["opening_margin_m"] / 2 - plan["preview"]["closing_offset_m"]
    assert plan["min_side_margin_m"] == pytest.approx(margin)
    assert margin > revised["uncertainty_m"] and not host.driver.actions
    assert json.loads(json.dumps(revised, allow_nan=False)) == revised


def test_resume_only_at_revised_pregrasp_starts_from_measured_joints(saved, monkeypatch):
    _, host, gaph, t, cache, summary = saved
    state = _arrive(host.driver, summary["best"]["pregrasp"])
    t.top += .002
    starts = _watch_paths(monkeypatch)
    revised = cache.refresh(gaph, t.id, None, None, at_pregrasp=True)
    assert revised["revision_mode"] == "refine" and revised["resume_contact"]
    plan = revised["candidates"][0]
    assert plan["pregrasp"]["xyz"][2] == pytest.approx(t.top + .090)
    assert plan["preview"]["pregrasp_steps"] == 0
    assert len(starts) == 3
    np.testing.assert_array_equal(starts[0], state.joints)
    assert not host.driver.actions


@pytest.mark.parametrize("mismatch", ["position", "angle"])
def test_hint_alone_does_not_skip_revised_pregrasp(saved, monkeypatch, mismatch):
    _, host, gaph, t, cache, summary = saved
    waypoint = summary["best"]["pregrasp"]
    if mismatch == "position":
        # Within 1cm of the old pose, outside 1cm of the new one.
        waypoint["xyz"][2] -= .007
        t.top += .006
    else:
        waypoint["yaw"] += 12.
    _arrive(host.driver, waypoint)
    starts = _watch_paths(monkeypatch)
    revised = cache.refresh(gaph, t.id, None, None, at_pregrasp=True)
    assert not revised["resume_contact"]
    assert len(starts) == 4
    assert revised["candidates"][0]["preview"]["pregrasp_steps"] > 0


def test_mask_pixel_change_forces_new_preview_even_with_same_box(saved, monkeypatch):
    _, _, gaph, t, cache, _ = saved
    t.masks["head"].pixels[0, 0] ^= True
    starts = _watch_paths(monkeypatch)
    assert cache.refresh(gaph, t.id, None, None)["revision_mode"] == "refine"
    assert len(starts) == 4


def test_constraint_change_and_partial_or_failed_prior_are_ineligible(saved):
    robot, _, gaph, t, cache, _ = saved
    args = (gaph, t.id, "right", .060)
    summary = geometry_summary(robot.task_geometry(t, arm="right", lift_m=.060))
    cache.remember(*args[:2], summary, *args[2:])
    assert cache.refresh(*args)["lift_m"] == .060
    assert cache.refresh(gaph, t.id + 1, "right", .060) is None
    assert cache.refresh(gaph, t.id, None, .060) is None
    assert cache.refresh(gaph, t.id, "right", None) is None
    for overrides in ({"previous_failures": 1}, {"lift_status": "trial_only"}):
        prior = dict(summary, best=dict(summary["best"], **overrides))
        cache.remember(*args[:2], prior, *args[2:])
        assert cache.refresh(*args) is None


@pytest.mark.parametrize("reason", [
    "warning", "failure", "blocked", "translation", "yaw", "size", "single_view", "stale",
    "support", "uncertain", "mask", "ik", "margin", "holding",
])
def test_rejects_unreliable_or_no_longer_feasible_grasp(saved, monkeypatch, reason):
    robot, host, gaph, t, cache, _ = saved
    if reason == "warning":
        t.warning = "measurement uncertain"
    elif reason == "failure":
        gaph.failure_history = lambda identity, arm: [{"step": 0}]
    elif reason == "blocked":
        host.driver.blocked["right"] = True
    elif reason == "translation":
        t.center_xyz = (t.center[0] + .020, *t.center[1:])
    elif reason == "yaw":
        t.grip_yaw += 18
    elif reason == "size":
        t.size = (t.size[0] + .030, *t.size[1:])
    elif reason == "single_view":
        t = robot.measure(t, cams=["head"])
    elif reason == "stale":
        host.snap.seq += 1
    elif reason == "support":
        t.on = "Thing#42"
    elif reason == "uncertain":
        t.err_mm = 30
    elif reason == "mask":
        t.masks["head"].pixels[:] = False
    elif reason == "ik":
        t.top += .001
        monkeypatch.setattr(query.ik, "line_path", lambda *a: (None, "unreachable"))
    elif reason == "margin":
        t.top += .001
        monkeypatch.setattr(GeometryWorkspace, "grip_section",
                            lambda *a: {"status": "estimated", "opening_margin_m": .002})
    else:
        monkeypatch.setattr(host.driver, "holding", lambda arm: True)
    assert cache.refresh(gaph, t.id, None, None) is None
    assert not host.driver.actions


class TestNoisyMeasurements:
    """Two recorded box fits, with synthetic visible outlines, not a replay of the physical grasp."""

    @pytest.fixture(name="scene_and_table")
    def thin_scene(self):
        xy = (.164, -.0835)
        obj = on_table(xy, (.078, .056, .024), -16., "red block", (200, 40, 40))
        table = FakeTable([obj], start_q={"right": _hover_q("right", xy), "left": np.zeros(6)})
        return Scene("http://fake", client=OutlinesByColour(table)), table

    @pytest.fixture
    def thin(self, native):  # noqa: F811
        robot, host, gaph, log = native
        t = robot.measure("red block", cams=["head", "right_wrist"])
        # operation_1215, measurements 9 and 12. Both contact heights are support-limited.
        t.center_xyz, t.top = (.1636, -.0824, .7784), .7918
        t.size, t.grip_yaw, t.err_mm = (.0784, .0564, .0268), 73.6, 2.7
        first = geometry_summary(robot.task_geometry(t))
        assert "best" in first, (t, first)
        cache = IncrementalGrasp()
        cache.remember(gaph, t.id, first, None, None)
        _arrive(host.driver, first["best"]["pregrasp"])
        t.center_xyz, t.top = (.1643, -.0835, .7755), .786
        t.size, t.grip_yaw = (.0828, .0588, .021), 75.2
        return cache, gaph, t, log, first["best"]

    def test_resolution_overlap_retains_only_the_slice(self, thin, monkeypatch):
        cache, gaph, t, _, prior = thin
        starts = _watch_paths(monkeypatch)
        result = cache.refresh(gaph, t.id, None, None, at_pregrasp=True)
        assert result["revision_mode"] == "refine" and result["resume_contact"]
        check = result["revision_check"]
        assert check["basis"] == "uncertainty_overlap"
        assert check["max_size_change_m"] == pytest.approx(.0058)
        assert check["required_margin_m"] == pytest.approx(.0054)
        assert check["edge_shift_m"] < check["required_margin_m"] < check["available_margin_m"]
        plan = result["candidates"][0]
        assert plan["pregrasp"]["xyz"][2] == pytest.approx(.876)
        assert plan["contact"]["xyz"][:2] != prior["contact"]["xyz"][:2]
        assert plan["contact"]["xyz"][2] == prior["contact"]["xyz"][2] == .780
        assert plan["contact"]["yaw"] == pytest.approx(75.2)
        assert len(starts) == 3 and not gaph.host.driver.actions

    @pytest.mark.parametrize(("issue", "reason"), [
        ("precise", "inconsistent_measurements"),
        ("coarse", "ineligible_observation_or_arm"),
        ("shift", "inconsistent_measurements"),
        ("height", "inconsistent_measurements"),
        ("clipped", "edge_clipped_or_occluded"),
        ("width", "unstable_section"),
        ("aperture", "insufficient_realized_margin"),
    ])
    def test_height_change_alone_never_authorizes_reuse(self, thin, monkeypatch, issue, reason):
        cache, gaph, t, log, _ = thin
        if issue == "precise":
            # The same discrepancy exceeds the resolution of better measurements.
            t.err_mm = 1.
        elif issue == "coarse":
            t.err_mm = 7.
        elif issue == "shift":
            t.center_xyz = (t.center[0] + .006, *t.center[1:])
        elif issue == "height":
            t.top -= .002
            t.size = (*t.size[:2], t.size[2] - .002)
        elif issue == "clipped":
            # The approaching arm can hide an edge from the fixed camera
            # even when the target centre and the wrist view remain clear.
            view = gaph.host.scene.mask_and_view(t.masks["head"])[1]
            view.blind[:] = robot_mask(view.camera, gaph.host.driver.now.arms)
        elif issue == "width":
            # A slimmer, apparently easy grasp on a substantially *different* slice.
            monkeypatch.setattr(GeometryWorkspace, "grip_section",
                                lambda _, xyz, yaw: {"status": "estimated", "centered_xyz": xyz,
                                                     "projected_width_m": .035, "opening_margin_m": .054})
        else:
            # Enough for the latest error alone, insufficient for the paired uncertainty.
            gaph.host.driver.now.arms["right"].gripper = .804
        assert cache.refresh(gaph, t.id, None, None, at_pregrasp=True) is None
        assert log[-1]["kind"] == "gaph_revision_fallback" and log[-1]["reason"] == reason
        assert not gaph.host.driver.actions
