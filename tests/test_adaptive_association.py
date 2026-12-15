"""Provisional attribution with native carry handling, no simulator or remote model."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import fakes
from test_research_episode import run  # noqa: F401
from test_carry import A_XY, DOWN, _GripTable, _TableHost, _two_red_blocks
from test_vision import OutlinesByColour, _hover_q, head
from hexashell.research.openvl.association import ContactAssociation, _vote
from hexashell.research.openvl.objects import ObjectMemory
from hexashell.vision.scene import Scene


@pytest.fixture
def scene_and_table():
    block, _ = _two_red_blocks()
    table = _GripTable([block], start_q={"left": _hover_q("left", A_XY), "right": np.zeros(6)})
    scene = Scene("http://fake", client=OutlinesByColour(table))
    try:
        yield scene, table
    finally:
        scene.close()


@pytest.fixture
def setup(scene_and_table):
    scene, table = scene_and_table
    block, = table.boxes
    host = _TableHost(table, scene)
    objects = ObjectMemory(scene)
    contacts = ContactAssociation(host, objects)
    thing = host.dispatch("measure", ("red block",), {})
    source = dict(measurement_id="measure_1", source_image_id="frame_1")
    row = objects.observe(thing, current=True, source=source)
    candidate = objects.single_candidate(row)
    assert candidate and len(row["views"]) >= 2 and not row["warning"]

    def act(name, *args, effect=None, **kwargs):
        start = host.snap.step
        result = host.dispatch(name, ("left", *args), kwargs)
        record = dict(name=name, kwargs=dict(arm="left"), error=None, step=host.snap.step,
                      summary=dict(steps_used=host.snap.step - start))
        outcomes = {"left": effect} if effect else {}
        links = contacts.update(record, outcomes, candidate=candidate, focus={})
        link = links.get("left", {})
        objects.motion(step=host.snap.step, arm="left", outcome=effect,
                       instance_id=link.get("instance_id"), association=link)
        return result, link

    return SimpleNamespace(block=block, table=table, thing=thing, source=source, host=host, scene=scene,
                           objects=objects, contacts=contacts, candidate=candidate, act=act)


def test_native_carry_and_release_follow_the_same_unconfirmed_instance(setup):
    x, y, z = setup.block.center
    setup.act("goto", (x, y, z + .10), grip=1., **DOWN)
    assert setup.objects.query(1)["geometry"] is None
    setup.act("goto", (x, y, z), **DOWN)
    grip, link = setup.act("gripper", "close", effect="holding")
    assert grip.holding and set(setup.scene.carried["left"]) == {1}
    assert link == dict(instance_id=1, basis="native_carry", measurement_id="measure_1", provisional=True)
    assert setup.objects.query(1)["review"]["association"] == link
    setup.act("goto", (x, y, z + .025), **DOWN)
    follow = setup.contacts.follow["left"]
    # One untextured synthetic block gives no reliable correspondence.
    assert follow["status"] == "unknown" and follow["seq"] == setup.host.snap.seq
    again = replace(setup.thing, found=False, why_missing="occluded")
    setup.objects.observe(again, current=True, source=dict(setup.source, measurement_id="measure_2"))
    # A missing remeasurement cannot be silently promoted into a 3-D comparison.
    assert not again.found and setup.objects.query(1)["comparison"] is None
    assert setup.contacts.follow["left"] == follow
    _, release = setup.act("gripper", "open", effect="release")
    assert release == link and not setup.contacts.follow
    assert setup.objects.query(1)["review"]["outcome"] == "release"
    json.dumps(setup.objects.query(1), allow_nan=False)


@pytest.mark.parametrize("cause", ["wait", "replacement", "far", "selection", "conflict", "warning"])
def test_automatic_link_abstains_without_matching_approach(setup, cause):
    if cause == "wait":
        setup.objects.motion(step=setup.host.snap.step)
    elif cause == "replacement":
        setup.host.dispatch("measure", (setup.thing,), {})
    elif cause == "selection":
        setup.candidate["measurement_id"] = "another"
    elif cause == "warning":
        setup.thing.warning = "the cameras disagree"
    if cause != "far":
        setup.act("goto", setup.block.center, **DOWN)
    if cause == "conflict":
        setup.host.driver.held_thing["left"] = (2, "other")
        # Conflicting driver and Scene hypotheses must not produce a binding.
        setup.scene.carried["left"][1] = np.eye(4)
        link = setup.contacts._close("left", "holding", setup.thing, setup.candidate, {}, False)
    else:
        _, link = setup.act("gripper", "close", effect="holding" if cause != "far" else "empty_grasp")
    assert link["instance_id"] is None
    assert setup.objects.query(1)["review"] is None


def test_empty_close_tied_to_actual_contact_only_once(setup):
    setup.act("goto", setup.block.center, **DOWN)
    setup.table.boxes.clear()
    grip, link = setup.act("gripper", "close", effect="empty_grasp")
    assert not grip.holding and link["instance_id"] == 1 and link["provisional"]
    assert link["basis"] == "close_position"
    setup.act("gripper", "open")
    _, again = setup.act("gripper", "close", effect="empty_grasp")
    assert again["instance_id"] is None


def test_drop_preserves_prior_link_despite_new_focus(setup):
    setup.act("goto", setup.block.center, **DOWN)
    _, link = setup.act("gripper", "close", effect="holding")
    record = dict(name="goto", kwargs=dict(arm="left"), error="Dropped:", step=30, summary={})
    assert link["instance_id"] == 1
    for expected in (link["instance_id"], None):
        links = setup.contacts.update(record, {"left": "dropped"}, candidate=None,
                                      focus=dict(instance_id=2, arm="left"))
        assert links["left"]["instance_id"] == expected


def test_follow_compares_actual_motion_with_stationary_and_carried_hypotheses():
    camera = head()
    close = np.eye(4)
    close[:3, 3] = (0., 0., .80)
    now = close.copy()
    now[0, 3] -= 9 * camera.to_camera(close[:3, 3])[0, 2] / camera.fx
    image = np.random.default_rng(7).integers(0, 256, size=(480, 640), dtype=np.uint8)
    region = np.zeros_like(image, bool)
    region[150:220, 280:360] = True
    for shift, blocked, status in [(9, False, "consistent"), (0, False, "inconsistent"), (9, True, "unknown")]:
        report = _vote(image, np.roll(image, shift, axis=1), region, np.full_like(region, blocked),
                       camera, close, now)
        assert report["status"] == status
    assert _vote(image, image, region, region, camera, close, close)["reason"] == "short_motion"


def test_follow_evidence_requires_matching_frame_and_held_side(setup):
    memory = ObjectMemory()
    memory.observe(setup.thing, current=True, source=setup.source)
    memory.motion(step=4, arm="left", outcome="holding", instance_id=1)
    later = replace(setup.thing, seq=8, masks={}, step=7, on="held by left")
    memory.observe(later, current=True, source={})
    memory.note_follow("right", dict(seq=8, status="consistent"))
    assert "visual_follow" not in memory.query(1)["comparison"]
    memory.note_follow("left", dict(seq=7, status="inconsistent"))
    assert "visual_follow" not in memory.query(1)["comparison"]
    memory.note_follow("left", dict(seq=8, status="consistent"))
    data = memory.query(1)
    assert data["comparison"]["visual_follow"] == dict(seq=8, status="consistent")
    assert data["comparison"]["before_reliable"]
    memory.motion(step=8, arm="left", outcome="dropped")
    assert memory.query(1)["comparison"] is None


def test_native_episode_preserves_contact_without_manual_focus(run):
    _, _, events, _ = run([
        [fakes.python_call("""
o = robot.measure('red block')
x, y, z = o.center_xyz
robot.goto('left', (x, y, z+.10), pitch=90, yaw=0, roll=0, grip=1.)
robot.goto('left', (x, y, z), pitch=90, yaw=0, roll=0)
assert robot.gripper('left','close').holding
""")],
        [fakes.python_call("robot.goto('left', (x, y, z+.025), pitch=90, yaw=0, roll=0)")],
        [fakes.python_call("robot.gripper('left','open')")],
        [fakes.finish_call()],
    ], profile="adaptive", pos_budget_fraction=0)
    effects = [e for e in events if e["kind"] == "object_effect"]
    assert [(e["outcome"], e["instance_id"]) for e in effects] == [("holding", 1), ("release", 1)]
    routes = [e for e in events if e["kind"] == "adaptive_route"]
    assert not routes[1]["focus"] and routes[1]["attempt"]["instance_id"] == 1
    assert routes[2]["visual_follow"]["left"]["instance_id"] == 1
    assert "visual_follow" not in routes[3]


def test_image_processing_fault_does_not_discard_an_executed_grip(setup, monkeypatch):
    import cv2

    def failed(*args, **kwargs):
        raise cv2.error("no texture")

    x, y, z = setup.block.center
    setup.act("goto", (x, y, z), **DOWN)
    _, link = setup.act("gripper", "close", effect="holding")
    monkeypatch.setattr(cv2, "goodFeaturesToTrack", failed)
    setup.act("goto", (x, y, z + .05), **DOWN)
    assert setup.contacts.follow["left"]["reason"] == "tracking_failed"
    _, released = setup.act("gripper", "open", effect="release")
    assert released == link


def test_lift_uses_realized_pose_and_does_not_repeat_after_release(run, scene_and_table):
    _, table = scene_and_table
    table.instruction = "Pick up the red block by 5 cm."
    result, _, events, _ = run([
        [fakes.python_call("""
o = robot.measure('red block')
robot.focus(o, arm='left', lift_m=.05)
x, y, z = o.center_xyz
robot.goto('left', (x, y, z+.10), pitch=90, yaw=0, roll=0, grip=1.)
robot.goto('left', (x, y, z), pitch=90, yaw=0, roll=0)
assert robot.gripper('left','close').holding
""")],
        [fakes.python_call("robot.goto('left', by=(0,0,.025), pitch=90, yaw=0, roll=0)")],
        [fakes.python_call("robot.state()")],
        [fakes.python_call("robot.gripper('left','open')")],
        [fakes.finish_call()],
    ], profile="adaptive", pos_budget_fraction=0)
    routes = [e for e in events if e["kind"] == "adaptive_route"]
    assert routes[1]["held_lift"]["status"] == "verify_hold"
    lift = routes[2]["held_lift"]
    assert lift == routes[3]["held_lift"] and lift["status"] == "preview"
    assert .01 < lift["jaw_rise_m"] < .05 and lift["requested_rise_m"] == .05
    assert "grip" not in lift["suggestion"] and lift["suggestion"]["gentle"]
    assert "held_lift" not in routes[4] and routes[4]["next"]["reason"] == "release"
    assert sum(e["kind"] == "adaptive_held_lift" for e in events) == 2
    assert sum(e["kind"] == "goto" for e in events) == 3
    assert not result["research"]["maintenance_calls"]
