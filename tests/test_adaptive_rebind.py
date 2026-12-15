"""A native grip can disagree with an earlier goal. Never rewrite that goal."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import test_adaptive_association as fixtures
from test_adaptive_identity import second
from test_carry import DOWN

from hexashell.research.openvl.association import ContactAssociation
from hexashell.research.openvl.objects import ObjectMemory
from hexashell.robot.host import RobotHost
from hexashell.robot.results import Thing

scene_and_table = fixtures.scene_and_table
setup = fixtures.setup


@pytest.mark.parametrize(
    "arm,start,center,size,yaw,at,measurement",
    [
        (
            "right",
            72,
            (0.0717, -0.0078, 0.7796),
            (0.0422, 0.0405, 0.0292),
            -90.0,
            (0.072, -0.008, 0.7799),
            "measure_36",
        ),
        (
            "left",
            128,
            (-0.1539, -0.072, 0.7836),
            (0.0397, 0.0395, 0.0373),
            -88.6,
            (-0.156, -0.068, 0.7839),
            "measure_56",
        ),
    ],
)
def test_recorded_contact_preserves_both_goal_and_provisional_carry(
    arm, start, center, size, yaw, at, measurement
):
    # Extracted from operation_1215/regression. Reproduce the public geometry
    # and gripper telemetry only. The replay makes no visual or task-success claim.
    thing = Thing(
        2,
        "",
        True,
        center,
        round(center[2] + size[2] / 2, 4),
        size,
        yaw,
        on_z=0.765,
        views=["head", arm + "_wrist"],
        step=start,
        seq=start + 1,
        err_mm=3.0,
    )
    snap = SimpleNamespace(step=start, seq=start + 1, pictures_behind=0)
    scene = SimpleNamespace(carried={"left": {}, "right": {}}, things=lambda: [thing])
    pose = np.eye(4)
    pose[:3, 3] = at
    driver = SimpleNamespace(
        held_thing={}, caught={}, grasp_pose=lambda side: pose, holding=lambda side: bool(scene.carried[side])
    )
    host = scene.host = SimpleNamespace(snap=snap, driver=driver, scene=scene)
    host._solids = lambda: RobotHost._solids(host)
    memory = ObjectMemory(scene)
    contacts = ContactAssociation(host, memory)
    memory.observe(thing, current=True, source={"measurement_id": measurement, "source_image_id": "head"})
    focus = {"instance_id": 1, "arm": None}

    def act(name, steps, outcome=None):
        snap.step += steps
        snap.seq += steps
        record = {
            "name": name,
            "kwargs": {"arm": arm},
            "summary": {"steps_used": steps},
            "step": snap.step,
            "error": None,
        }
        links = contacts.update(record, {arm: outcome} if outcome else {}, candidate=None, focus=focus)
        link = links.get(arm, {})
        memory.motion(
            step=snap.step, arm=arm, outcome=outcome, instance_id=link.get("instance_id"), association=link
        )
        return link

    act("goto", 6)
    scene.carried[arm][2] = pose
    driver.caught[arm] = (pose[:3, 3], start + 11)
    driver.held_thing[arm] = (2, "")
    result = act("gripper", 5, "holding")
    assert result == {
        "instance_id": 2,
        "provisional": True,
        "basis": "rebound_carry",
        "measurement_id": measurement,
        "intended_instance_id": 1,
    }
    assert focus["instance_id"] == 1 and memory.query(2)["geometry"] is None
    act("goto", 20)
    scene.carried[arm].clear()
    assert act("gripper", 5, "release") == result


def conflicting_close(setup, cause):
    if cause == "overlap":
        second(setup, size=(0.02, 0.02, 0.025))
    setup.act("goto", setup.block.center, **DOWN)
    if cause == "stale":
        setup.contacts.clear_approach()
    if cause == "warning":
        setup.thing.warning = "inconsistent"
    step = setup.host.snap.step
    assert setup.host.dispatch("gripper", ("left", "close"), {}).holding
    if cause == "old_token":
        setup.host.driver.caught["left"] = (np.zeros(3), step)
    if cause == "other_carrier":
        setup.scene.carried["right"][1] = np.eye(4)
    if cause == "missing_pick":
        setup.host.driver.held_thing["left"] = None
    if cause == "distant":
        setup.thing.center_xyz = (0.4, 0.2, 0.8)
    record = {
        "name": "gripper",
        "kwargs": {"arm": "left"},
        "step": setup.host.snap.step,
        "summary": {"steps_used": setup.host.snap.step - step},
        "error": None,
    }
    focus = {"instance_id": 3, "arm": "right" if cause == "other_arm" else None}
    link = setup.contacts.update(record, {"left": "holding"}, candidate=None, focus=focus)["left"]
    setup.objects.motion(
        step=setup.host.snap.step, arm="left", outcome="holding", instance_id=link["instance_id"], association=link
    )
    return link


@pytest.mark.parametrize(
    "cause", ["other_arm", "other_carrier", "old_token", "stale", "warning", "overlap", "missing_pick", "distant"]
)
def test_conflict_without_unique_contact_abstains(setup, cause):
    assert conflicting_close(setup, cause)["instance_id"] is None
    assert setup.objects.query(1)["review"] is None
    assert setup.act("gripper", "open", effect="release")[1]["instance_id"] is None


def test_real_scene_repeated_close_preserves_discrepancy_until_release(setup):
    linked = conflicting_close(setup, None)
    assert linked["instance_id"] == 1 and linked["intended_instance_id"] == 3 and linked["provisional"]
    assert setup.act("gripper", "close", effect="holding")[1] == dict(linked, continued=True)
    assert setup.act("gripper", "open", effect="release")[1] == linked


def held_row(setup):
    # Simulate a fresh, registered two-view in-hand fit. Occlusion is tested
    # separately, the synthetic table itself cannot segment through the fingers.
    scene = setup.scene
    masks = {}
    for camera, old in setup.thing.masks.items():
        view = scene.view(camera)
        view = SimpleNamespace(
            cam=camera, seq=view.seq, camera=view.camera, image=view.image, robot=np.zeros_like(view.robot)
        )
        masks[camera] = scene.register(view, old.pixels, "", 0.97, {})
    thing = replace(
        setup.thing,
        masks=masks,
        step=setup.host.snap.step,
        seq=setup.host.snap.seq,
        on="held by left",
        on_z=None,
        warning="held by left: the fingers hide part of it",
    )
    scene.records[1] = replace(scene.records[1], thing=thing, held_by="left")
    return setup.objects.observe(thing, current=True, source={"measurement_id": "m2", "source_image_id": "f2"})


def test_in_hand_remeasurement_starts_new_reference_and_never_credits_previous_motion(setup):
    assert conflicting_close(setup, "stale")["instance_id"] is None
    step = setup.host.snap.step
    row = held_row(setup)
    link = setup.contacts.rebind(row)["left"]
    assert link == {
        "instance_id": 1,
        "intended_instance_id": 3,
        "close_step": step,
        "provisional": True,
        "basis": "rebound_measurement",
        "measurement_id": "m2",
    }
    assert not setup.contacts.rebind(row)
    assert setup.objects.query(1)["comparison"] is None
    assert setup.objects.query(1)["review"]["before_version"] is None
    assert setup.act("gripper", "close", effect="holding")[1] == dict(link, continued=True)
    assert setup.act("gripper", "open", effect="release")[1] == link
    assert not setup.contacts.rebind(row)


@pytest.mark.parametrize("cause", ["new_grip", "other_hand", "one_view", "unregistered", "release", "stale_row"])
def test_late_measurement_requires_the_same_continuous_hold(setup, cause):
    assert conflicting_close(setup, "stale")["instance_id"] is None
    row = held_row(setup)
    thing = setup.scene.records[1].thing
    if cause == "new_grip":
        setup.host.driver.caught["left"] = (np.zeros(3), 987)
    elif cause == "other_hand":
        setup.scene.carried["right"][1] = np.eye(4)
    elif cause == "one_view":
        thing.views = ["head"]
    elif cause == "unregistered":
        setup.scene.masks.clear()
    elif cause == "release":
        setup.act("gripper", "open", effect="release")
    elif cause == "stale_row":
        held_row(setup)
    assert not setup.contacts.rebind(row)
    assert setup.objects.query(1)["review"] is None
