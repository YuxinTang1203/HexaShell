"""Holds continue or end on the evidence for the particular arm, not on the next tool name."""

import numpy as np
import pytest
import fakes
from test_research_episode import run  # noqa: F401

from test_adaptive_association import scene_and_table, setup  # noqa: F401
from test_carry import DOWN


def motion(setup, arm, name, *args, outcome=None, multiple=False, **kwargs):
    start = setup.host.snap.step
    value = setup.host.dispatch(name, (arm, *args), kwargs)
    end = setup.host.snap.step
    summary = dict(steps_used=end - start)
    if name == "gripper":
        summary.update(goal=value.goal, holding=value.holding)
    record = dict(name=name, kwargs=dict(arm=arm), error=None, step=end, summary=summary)
    outcomes = {arm: outcome} if outcome else {}
    links = setup.contacts.update(record, outcomes, candidate=None if multiple else setup.candidate,
                                  focus={}, multiple=multiple)
    link = links.get(arm, {})
    setup.objects.motion(step=end, arm=arm, outcome=outcome, instance_id=link.get("instance_id"), association=link)
    return link


@pytest.mark.parametrize("interleaved", [False, True])
def test_partial_aperture_and_fine_adjustment_keep_source_until_close(setup, interleaved):
    x, y, z = setup.block.center
    motion(setup, "left", "goto", (x, y, z + .09), multiple=True, **DOWN)
    motion(setup, "left", "goto", (x, y, z + .01), multiple=True, **DOWN)
    motion(setup, "left", "gripper", .45, multiple=True)
    if interleaved:
        motion(setup, "right", "gripper", .55, multiple=True)
    motion(setup, "left", "goto", (x, y, z), multiple=True, **DOWN)
    linked = motion(setup, "left", "gripper", "close", outcome="holding", multiple=True)
    assert linked["instance_id"] == 1 and linked["provisional"]
    assert linked["measurement_id"] == "measure_1"
    assert setup.objects.query(1)["geometry"] is None
    assert motion(setup, "left", "gripper", "open", outcome="release") == linked


def test_reclose_keeps_original_lift_anchor_despite_failed_measurement(setup):
    setup.act("goto", setup.block.center, **DOWN)
    _, initial = setup.act("gripper", "close", effect="holding")
    review = setup.objects.query(1)["review"]
    track = setup.contacts._tracks["left"]
    setup.scene.carried["left"].clear()  # a missing match alone cannot prove a slip
    assert not setup.contacts.reconcile()
    _, again = setup.act("gripper", "close", effect="holding")
    assert again == dict(initial, continued=True)
    assert setup.objects.query(1)["review"] == review
    assert setup.contacts._tracks["left"] is track
    _, release = setup.act("gripper", "open", effect="release")
    assert release == initial


@pytest.mark.parametrize("cause", ["hold_lost", "carry_conflict", "other_arm_carry", "new_close"])
def test_contradiction_revokes_held_link_and_future_release_credit(setup, cause):
    setup.act("goto", setup.block.center, **DOWN)
    setup.act("gripper", "close", effect="holding")
    if cause == "hold_lost":
        setup.host.driver.grip_goal["left"] = 1.
    elif cause == "carry_conflict":
        setup.scene.carried["left"] = {2: np.eye(4)}
    elif cause == "other_arm_carry":
        setup.scene.carried["right"] = {1: np.eye(4)}
    else:
        setup.host.driver.caught["left"] = (np.zeros(3), 900)
    assert setup.contacts.reconcile() == {"left": cause}
    assert setup.objects.query(1)["review"]["outcome"] == "unverified"
    assert not setup.contacts.reconcile()
    record = dict(name="gripper", kwargs=dict(arm="left"), summary={}, error=None, step=50)
    links = setup.contacts.update(record, {"left": "release"}, candidate=None, focus={})
    assert links["left"]["instance_id"] is None
    assert "left" not in setup.contacts._tracks


def test_other_hand_motion_cannot_hide_a_loss_or_reset_an_unchanged_hold(setup):
    setup.act("goto", setup.block.center, **DOWN)
    _, link = setup.act("gripper", "close", effect="holding")
    motion(setup, "right", "gripper", .70)
    assert not setup.contacts.revoked and setup.contacts._held["left"] == link
    setup.host.driver.grip_goal["left"] = 1.
    motion(setup, "right", "gripper", .90)
    assert setup.contacts.revoked == {"left": "hold_lost"}
    assert not setup.contacts.follow


def test_measurement_in_same_hand_without_new_close_does_not_revoke(setup):
    setup.act("goto", setup.block.center, **DOWN)
    _, link = setup.act("gripper", "close", effect="holding")
    # Observing a second segment of a held object can add a carry hypothesis.
    setup.scene.carried["left"][99] = np.eye(4)
    assert not setup.contacts.reconcile()
    del setup.scene.carried["left"][99]
    _, repeat = setup.act("gripper", "close", effect="holding")
    assert repeat == dict(link, continued=True)
    assert setup.contacts.follow["left"]["seq"] == setup.host.snap.seq


def test_new_hold_after_release_uses_current_measurement(setup):
    setup.act("goto", setup.block.center, **DOWN)
    setup.act("gripper", "close", effect="holding")
    setup.act("gripper", "open", effect="release")
    assert not setup.contacts._held
    setup.act("goto", (*setup.block.center[:2], setup.block.center[2] + .18), **DOWN)
    fresh = setup.host.dispatch("measure", (setup.thing,), {})
    observation = setup.objects.observe(fresh, current=True, source=dict(setup.source, measurement_id="measure_2"))
    assert observation["current"]
    setup.candidate.update(setup.objects.single_candidate(observation))
    setup.act("goto", setup.block.center, **DOWN)
    _, latest = setup.act("gripper", "close", effect="holding")
    assert latest.get("measurement_id") == "measure_2" and "continued" not in latest


def test_repeated_hold_in_episode_keeps_the_first_close_reference(run):
    _, _, events, _ = run([
        [fakes.python_call("""
o = robot.measure('red block')
x, y, z = o.center_xyz
robot.goto('left', (x, y, z+.10), pitch=90, yaw=0, roll=0)
robot.goto('left', (x, y, z+.01), pitch=90, yaw=0, roll=0)
robot.gripper('left', .45)
robot.goto('left', (x, y, z), pitch=90, yaw=0, roll=0)
assert robot.gripper('left','close').holding
first = robot.object_memory(o)['review']
""")],
        [fakes.python_call("""
robot.goto('left', by=(0,0,.025), pitch=90, yaw=0, roll=0)
assert robot.gripper('left','close').holding
assert first['step'] == robot.object_memory(o)['review']['step']
""")],
        [fakes.python_call("robot.gripper('left','open')")],
        [fakes.finish_call()],
    ], profile="adaptive", pos_budget_fraction=0)
    effects = [e for e in events if e["kind"] == "object_effect"]
    assert [(e["outcome"], e["instance_id"]) for e in effects] == [("holding", 1), ("holding", 1), ("release", 1)]
    assert effects[1]["continued"] and "continued" not in effects[2]


def test_disputed_hold_revokes_release_attribution(setup):  # noqa: F811
    setup.act("goto", setup.block.center, **DOWN)
    setup.act("gripper", "close", effect="holding")
    setup.contacts.disputed.add(1)
    assert setup.contacts.reconcile() == {"left": "identity_conflict"}
    assert setup.objects.query(1)["review"]["outcome"] == "unverified"
    _, link = setup.act("gripper", "open", effect="release")
    assert not link.get("instance_id")


def test_ambiguous_transfer_does_not_credit_either_release(setup):  # noqa: F811
    setup.act("goto", setup.block.center, **DOWN)
    _, first = setup.act("gripper", "close", effect="holding")
    assert first["instance_id"] == 1
    # Inject a competing carrier at the receiving hand. The fixture only
    # simulates one physical grasp, so test the association boundary directly.
    setup.scene.carried["right"] = {1: np.eye(4)}
    record = dict(name="gripper", kwargs=dict(arm="right"), summary={}, error=None, step=50)
    links = setup.contacts.update(record, {"right": "holding"}, candidate=None,
                                  focus=dict(instance_id=1, arm="right"))
    assert setup.contacts.revoked == {"left": "other_arm_carry"}
    assert links["right"]["instance_id"] is None
    record.update(name="both", kwargs={})
    released = setup.contacts.update(record, {"left": "release", "right": "release"},
                                     candidate=None, focus={})
    assert all(not link["instance_id"] for link in released.values())


def test_disputed_close_cannot_seed_a_future_rebind(setup):  # noqa: F811
    setup.act("goto", setup.block.center, **DOWN)
    setup.contacts.disputed.add(1)
    _, link = setup.act("gripper", "close", effect="holding")
    assert link["basis"] == "identity_conflict"
    assert not setup.contacts._unresolved


def test_late_dispute_cancels_preexisting_anonymous_grip(setup):  # noqa: F811
    from test_adaptive_rebind import conflicting_close, held_row

    assert conflicting_close(setup, "stale")["instance_id"] is None
    assert setup.contacts._unresolved["left"]["instance_id"] == 1
    setup.contacts.disputed.add(1)
    setup.contacts.reconcile()
    setup.contacts.disputed.clear()
    assert not setup.contacts.rebind(held_row(setup))
