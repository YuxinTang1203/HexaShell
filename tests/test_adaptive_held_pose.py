"""Offline native X5 holds and conditional object-frame previews. No model or bridge."""

import json
from dataclasses import replace

import numpy as np
import pytest
import test_adaptive_association as fixtures
from test_adaptive_rebind import conflicting_close, held_row
from test_carry import DOWN

from hexashell.geometry import homogeneous, rot_y
from hexashell.motion.pose import rotation_of
from hexashell.research.held_pose import HeldPose

scene_and_table = fixtures.scene_and_table
setup = fixtures.setup


def close(s, *, offset=.008):
    events = []
    tracker = HeldPose(s.host, events.append)
    tracker.observe(s.thing, s.objects.query(s.thing.id))
    x, y, z = s.block.center
    s.act("goto", (x + offset, y, z), **DOWN)
    tracker.after({"name": "goto"}, {}, {})
    grip, link = s.act("gripper", "close", effect="holding")
    assert grip.holding
    tracker.after({"name": "gripper"}, {"left": "holding"}, {"left": link})
    assert not tracker.view("right")
    json.dumps(events, allow_nan=False)
    return tracker


def test_offset_and_yaw_goal_round_trip_native_dry_run_and_actual_carry(setup, monkeypatch):
    tracker = close(setup)
    before = tracker.view("left")
    assert before["risk"] == "tentative" and before["height_m"] == setup.thing.size[2]
    assert before["center_xyz"] == pytest.approx(setup.thing.center_xyz)
    assert before["status"] == "predicted"
    calls = []
    original = setup.host._goto

    def check(**kwargs):
        calls.append(kwargs)
        assert kwargs["dry_run"] and "grip" not in kwargs
        return original(**kwargs)

    goal = (-.13, -.16, .865)
    step = setup.host.snap.step
    with monkeypatch.context() as patch:
        patch.setattr(setup.host, "_goto", check)
        preview = tracker.suggest("left", goal, yaw=before["yaw"] + 205., instance_id=1)
    assert preview["status"] == "preview" and len(calls) == 1
    assert setup.host.snap.step == step and tracker.view("left") == before
    json.dumps(preview, allow_nan=False)
    command = preview["suggestion"]
    assert command["arm"] == "left" and command["yaw"] == pytest.approx(25, abs=.2)
    assert np.linalg.norm(np.subtract(command["xyz"], goal)) > .006
    rotation = rotation_of(command["pitch"], command["yaw"], command["roll"])
    pose = homogeneous(rotation, command["xyz"]) @ preview["T_hand_object"]
    np.testing.assert_allclose(pose[:3, 3], goal, atol=.0001)
    result, _ = setup.act("goto", **{k: v for k, v in command.items() if k != "arm"})
    assert result.ok
    tracker.after({"name": "goto"}, {}, {})
    current = tracker.view("left")
    assert current["center_xyz"] == pytest.approx(goal, abs=.003)
    assert current["yaw"] == pytest.approx(before["yaw"] + 25, abs=1.)
    assert current["source_step"] == before["source_step"]
    # Detached output and a repeated close cannot reset the original offset.
    preview["T_hand_object"][0][3] = 99
    before["center_xyz"][0] = 99
    _, link = setup.act("gripper", "close", effect="holding")
    tracker.after({"name": "gripper"}, {"left": "holding"}, {"left": link})
    assert tracker.view("left")["center_xyz"] == pytest.approx(current["center_xyz"], abs=.003)


@pytest.mark.parametrize("shape", ["round", "square", "no_axis"])
def test_unobservable_yaw_still_allows_fixed_wrist_translation(setup, shape):
    if shape == "square":
        setup.thing.size = (.04, .039, .04)
    elif shape == "round":
        setup.thing.round = True
    else:
        setup.thing.grip_yaw = None
    tracker = close(setup)
    assert tracker.view("left")["yaw"] is None
    target = (-.15, -.15, .855)
    assert tracker.suggest("left", target, 10)["reason"] == "ambiguous_yaw"
    preview = tracker.suggest("left", target)
    assert preview["status"] == "preview" and preview["T_hand_object"] is None
    assert "grip" not in preview["suggestion"]


def test_tilt_cancels_upright_height_and_heading(setup):
    tracker = close(setup)
    state = setup.host.driver.now.arms["left"]
    state.flange = state.flange.copy()
    state.flange[:3, :3] = rot_y(.3) @ state.flange[:3, :3]
    assert "height_m" not in tracker.view("left")
    assert tracker.suggest("left", (-.15, -.15, .855), 0)["reason"] == "ambiguous_yaw"


def test_weak_remeasurement_or_finger_occlusion_cannot_replace_pose(setup):
    tracker = close(setup, offset=0.)
    initial = tracker.view("left")
    row = held_row(setup)
    fresh = setup.scene.records[1].thing
    tracker.observe(fresh, row)
    occluded = tracker.view("left")
    assert occluded["status"] == "predicted" and occluded["reason"] == "occluded_fit"
    assert occluded["source_step"] == initial["source_step"]
    assert occluded["uncertainty_m"] > initial["uncertainty_m"]
    tracker.observe(replace(fresh, found=False), {"current": False})
    missing = tracker.view("left")
    assert missing["reason"] == "weak_observation"
    assert missing["center_xyz"] == initial["center_xyz"]
    assert missing["risk"] != "observed"


def test_clear_multiview_refresh_can_correct_the_offset_but_only_for_that_frame(setup):
    tracker = close(setup, offset=0.)
    row = held_row(setup)
    fresh = setup.scene.records[1].thing
    fresh.warning = None
    x, y, z = fresh.center_xyz
    fresh.center_xyz = (x + .002, y, z)
    tracker.observe(fresh, row)
    view = tracker.view("left")
    assert view["status"] == "observed" and view["center_xyz"] == pytest.approx(fresh.center_xyz)
    setup.act("goto", by=(0., 0., .03), **DOWN)
    tracker.after({"name": "goto"}, {}, {})
    assert tracker.view("left")["status"] == "predicted"


@pytest.mark.parametrize("cause", ["center", "axis", "gap", "follow"])
def test_contradiction_withdraws_suggestion_even_during_continued_hold(setup, cause):
    tracker = close(setup, offset=0.)
    if cause in ("center", "axis"):
        row = held_row(setup)
        fresh = setup.scene.records[1].thing
        fresh.warning = None
        if cause == "center":
            fresh.center_xyz = (fresh.center[0] + .014, *fresh.center[1:])
        else:
            fresh.grip_yaw += 35
        tracker.observe(fresh, row)
    elif cause == "gap":
        setup.host.driver.now.arms["left"].gripper -= .15
    else:
        vote = {"instance_id": 1, "seq": setup.host.snap.seq, "status": "inconsistent"}
        tracker.after({}, {}, {}, follow={"left": dict(vote, seq=0)})
        assert tracker.view("left")["risk"] != "high"
        tracker.after({}, {}, {}, follow={"left": vote})
    suspect = tracker.view("left")
    assert suspect["risk"] == "high" and "center_xyz" not in suspect
    assert "suggestion" not in tracker.suggest("left", (-.15, -.15, .86))
    tracker.after({}, {"left": "holding"}, {"left": {"instance_id": 1, "continued": True}})
    assert tracker.view("left")["status"] == "suspect"


def test_revoke_drop_and_release_discard_anchor_per_arm(setup):
    tracker = close(setup)
    before = tracker.view("left")
    tracker.after({"kwargs": {"dry_run": True}}, {"left": "release"}, {})
    tracker.after({"name": "both"}, {"right": "dropped"}, {})
    assert tracker.view() == {"left": before}
    tracker.revoke("left", "carry_conflict")
    assert tracker.view("left")["instance_id"] is None
    assert tracker.suggest("left", (-.15, -.15, .86))["reason"] == "carry_conflict"
    tracker.after({}, {"left": "release"}, {})
    assert not tracker.view()


def test_rebind_requires_in_hand_measurement_and_never_supplies_preclose_height(setup):
    tracker = HeldPose(setup.host, lambda e: None)
    unknown = conflicting_close(setup, "stale")
    tracker.after({}, {"left": "holding"}, {"left": unknown})
    assert tracker.view("left")["risk"] == "unknown"
    row = held_row(setup)
    tracker.observe(setup.scene.records[1].thing, row)
    link = setup.contacts.rebind(row)["left"]
    tracker.rebind("left", dict(link, measurement_id="wrong"))
    assert tracker.view("left")["instance_id"] is None
    tracker.rebind("left", link)
    view = tracker.view("left")
    assert view["instance_id"] == 1 and view["risk"] == "tentative" and "height_m" not in view
    setup.host.driver.caught["left"] = (np.zeros(3), 900)
    assert "center_xyz" not in tracker.view("left")


def test_native_refusal_does_not_move_or_offer_a_fallback_target(setup):
    tracker = close(setup)
    before = setup.host.snap.step
    failure = tracker.suggest("left", (-.15, -.15, .72))
    assert failure["status"] == "unreachable" and "suggestion" not in failure
    assert tracker.suggest("left", (-.15, -.15, .86), instance_id=2)["reason"] == "identity_mismatch"
    with pytest.raises(ValueError):
        tracker.suggest("left", (np.nan, 0, 1))
    assert before == setup.host.snap.step


@pytest.mark.parametrize("mode", ["follow", "stationary", "gap", "duplicate", "one_view", "part", "competing"])
def test_suspect_needs_two_independent_matching_in_hand_fits_across_motion(setup, mode):
    tracker = close(setup, offset=0.)
    # Real observed aperture readings at close and after a probe, in native
    # normalized units. Driver still reports a hold at either aperture.
    setup.host.driver.now.arms["left"].gripper = .06537
    assert tracker.view("left")["reason"] == "aperture_changed"
    first = held_row(setup)
    thing = setup.scene.records[1].thing
    tracker.observe(thing, first)
    tracker.observe(thing, first)
    current = tracker.view("left")
    assert current["status"] == "suspect" and current["recheck"] == "probe_then_remeasure"
    before = thing.center_xyz
    # A native probe with stable aperture and synthetic multiview measurements.
    setup.act("goto", by=(0., 0., .017), **DOWN)
    setup.host.driver.now.arms["left"].gripper = .06002 if mode != "gap" else .16
    tracker.after({"name": "goto"}, {}, {})
    second = held_row(setup)
    fresh = setup.scene.records[1].thing
    if mode != "duplicate":
        second["source"]["measurement_id"] = "m3"
    if mode != "stationary":
        fresh.center_xyz = setup.block.center
    else:
        fresh.center_xyz = before
    if mode == "part":
        fresh.size = tuple(n / 2 for n in fresh.size)
    if mode == "one_view":
        fresh.views = ["head"]
    if mode == "competing":
        setup.scene.carried["right"][1] = np.eye(4)
    tracker.observe(fresh, second)
    view = tracker.view("left")
    if mode == "follow":
        assert view["reason"] == "tracked_multiview" and view["risk"] == "tentative", view
        assert view["center_xyz"] == pytest.approx(fresh.center_xyz, abs=1e-5)
        assert "height_m" not in view
        assert tracker.suggest("left", (-.15, -.15, .855))["status"] == "preview"
    else:
        assert view["risk"] == "high" and "center_xyz" not in view


@pytest.mark.parametrize("mode", ["fragment", "on_table", "detached", "entire", "conflict"])
def test_partial_geometry_cannot_supply_an_independent_lift_vote(setup, mode):
    # Recorded public box sizes and centre offset after a vertical lift. Only
    # the lower strip was measured. Re-use the native host and registered masks.
    setup.thing.size = (.0505, .0499, .0518)
    setup.thing.err_mm = 3.1
    tracker = close(setup, offset=0.)
    setup.act("goto", by=(0., 0., .045), **DOWN)
    tracker.after({"name": "goto"}, {}, {})
    before = tracker.view("left")
    row = held_row(setup)
    record = setup.scene.records[1]
    fresh = record.thing
    record.held_by = None
    fresh.warning = None
    fresh.on = "table" if mode == "on_table" else "something at z 0.809"
    fresh.err_mm = 2.7
    if mode != "entire":
        fresh.size = (.0546, .0172, .0115)
    x, y, z = before["center_xyz"]
    fresh.center_xyz = (x + (.08 if mode == "detached" else .01402), y, z - .02334)
    if mode == "conflict":
        setup.host.driver.now.arms["left"].gripper -= .15
    tracker.observe(fresh, row)
    view = tracker.view("left")
    vote = tracker.check_lift("left", {"status": "inconsistent", "residual_m": .027184})
    if mode == "fragment":
        assert view["center_xyz"] == before["center_xyz"]
        assert view["uncertainty_m"] > before["uncertainty_m"]
        assert view["status"] == "predicted" and view["reason"] == "partial_fit"
        assert vote["status"] == "unknown" and vote["reason"] == "partial_fit"
    else:
        assert view["risk"] == "high" and vote["status"] == "inconsistent"
