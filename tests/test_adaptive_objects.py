"""ObjectMemory only indexes already measured public evidence."""

import json
from dataclasses import replace

import pytest

from test_vision import scene_and_table  # noqa: F401

from hexashell.research.openvl.objects import ObjectMemory
from hexashell.robot.results import Thing


def block(identity=1, step=0, z=.79, **changes):
    return replace(Thing(identity, "block", True, step=step, seq=1 + step, views=["head", "left_wrist"],
                         center_xyz=(.11, -.09, z), top=z + .02, err_mm=3, size=(.04, .04, .04)), **changes)


def test_real_scene_registered_pixels_and_source_handles(scene_and_table):  # noqa: F811
    scene, table = scene_and_table
    thing = scene.measure("red block")
    memory = ObjectMemory(scene)
    source = dict(instance_id=thing.id, measurement_id="measure_1", binding_id="red", candidate_number=2,
                  source_image_id="frame_0001", view_image_ids={"head": "frame_0001"}, private="not_public")
    calls = len(scene.sam.calls)
    snapshot = memory.observe(thing, current=True, source=source)
    assert snapshot["current"] and snapshot["new_info"]
    assert snapshot["appearance"] == {"camera": "head", "median_rgb": [200, 40, 40]}
    source["view_image_ids"]["head"] = "changed"
    snapshot["geometry"]["center_xyz"][0] = 99
    result = memory.query(thing.id)
    assert result["geometry"]["center_xyz"][0] == thing.center[0]
    assert "private" not in result["source"]
    assert result["source"]["view_image_ids"]["head"] == "frame_0001"
    assert result["history"][-1]["mask_ids"]["head"] == thing.masks["head"].id
    assert "pixels" not in json.dumps(result, allow_nan=False)
    assert len(scene.sam.calls) == calls and table.step == 0
    # Replacement at the same simulation step invalidates the previous handle immediately.
    again = scene.measure(thing)
    assert memory.query(thing.id)["geometry"] is None
    updated = memory.observe(again, current=True, source={"measurement_id": "measure_2"})
    assert updated["version"] > result["version"] and not updated["new_info"]
    assert updated["source"] == {"measurement_id": "measure_2"}
    assert memory.query(thing.id)["comparison"]["rgb_distance"] == 0


def test_single_candidate_requires_live_version_and_traceable_source():
    memory = ObjectMemory()
    source = dict(measurement_id="measure_1", source_image_id="frame_1", selection="automatic")
    for incomplete in ({}, {"measurement_id": "measure_1"}, source):
        assert memory.single_candidate(memory.observe(block(), current=True, source=incomplete)) is None
    source["candidate_number"] = 1
    row = memory.observe(block(), current=True, source=source)
    assert memory.single_candidate(row)["provisional"]
    updated = memory.observe(block(), current=True, source=dict(source, measurement_id="measure_2"))
    assert memory.single_candidate(row) is None
    other = memory.observe(block(identity=2), current=True, source=dict(source, measurement_id="measure_3"))
    assert memory.single_candidate(other) is memory.single_candidate(updated) is None
    memory.motion(step=1)
    assert memory.single_candidate(updated) is None


def test_observation_after_motion_requires_fresh_matching_sources():
    mem = ObjectMemory()
    first = mem.observe(block(), current=True, source={})
    mem.motion(step=4, arm="left")
    stale = mem.query(1)
    assert stale["status"] == "stale" and stale["geometry"] is stale["comparison"] is None
    assert stale["last_seen_size"] == first["geometry"]["size"] and stale["relations"] == {}
    assert mem.suggest(1)["action"] == "remeasure"
    for obj, current, source in (
        (block(), True, {}),
        (block(step=4), False, {}),
        (block(step=4), True, {"source_seq": 3}),
        (block(step=4), True, {"instance_id": 2}),
        (block(step=4), True, {"current_eligible": False}),
        (block(step=4), True, {"pictures_behind": 1}),
        (block(step=4), True, {"source_step": 2}),
    ):
        got = mem.observe(obj, current=current, source=source)
        assert not got["current"] and got["geometry"] is None
        assert got["last_seen_version"] == first["version"]
    assert mem.observe(block(step=4), current=True, source={})["current"]


def test_failed_refresh_supersedes_last_good_without_erasing_appearance(scene_and_table):  # noqa: F811
    scene, _ = scene_and_table
    thing = scene.measure("blue block")
    mem = ObjectMemory(scene)
    good = mem.observe(thing, current=True, source={})
    missing = Thing(thing.id, thing.label, False, why_missing="hidden")
    failed = mem.observe(missing, current=True, source={})
    assert failed["status"] == "missing" and failed["appearance"] == good["appearance"]
    assert failed["last_seen_version"] == good["version"]
    assert failed["geometry"] is None and failed["warning"] == "hidden"
    assert mem.suggest(thing.id)["action"] == "inspect_identity"
    assert mem.observe(Thing(0, "?", False), current=False, source={})["status"] == "unknown"
    assert len(mem.query()["objects"]) == 1


def test_grasp_lift_release_compare_only_no_success_inference():
    mem = ObjectMemory()
    for identity in (1, 2):
        mem.observe(block(identity), current=True, source={})
    mem.motion(step=3, arm="left", outcome="holding", instance_id=1)
    mem.motion(step=4, arm="right", outcome="empty_grasp", instance_id=2)
    assert mem.query(1)["review"]["phase"] == "need_view"
    assert mem.query(2)["review"]["outcome"] == "empty_grasp"
    mem.motion(step=8, arm="left")
    mem.observe(block(step=8, z=.84, on="held by left"), current=True, source={})
    lift = mem.query(1)
    assert lift["comparison"]["delta_xyz_m"] == [0, 0, .05]
    assert lift["comparison"]["combined_err_mm"] == 6
    assert lift["review"]["phase"] == "compare"
    assert mem.suggest(1)["action"] == "verify_lift"
    mem.motion(step=10, arm="left", outcome="release")
    mem.motion(step=15, arm="left")
    assert mem.query(1)["review"]["phase"] == "need_view"
    mem.observe(block(step=15, z=.83, on="Thing#2"), current=True, source={})
    placed = mem.query(1)
    assert placed["relations"] == {"on": "Thing#2"}
    assert placed["comparison"]["before_version"] == lift["version"]
    assert placed["comparison"]["delta_xyz_m"] == [0, 0, -.01]
    assert mem.suggest(1)["action"] == "verify_placement"
    assert "success" not in json.dumps(placed)
    assert mem.query(2)["relations"] == {}


def test_unattributed_grasp_does_not_bind_last_seen_object():
    mem = ObjectMemory()
    mem.observe(block(), current=True, source={})
    mem.motion(step=3, arm="left", outcome="holding")
    mem.motion(step=4, arm="left", outcome="release")
    assert mem.query(1)["review"] is None
    mem.motion(step=5, arm="left", outcome="holding", instance_id=1)
    mem.motion(step=7, arm="left", outcome="dropped")
    mem.motion(step=8, arm="left", outcome="release")
    assert mem.query(1)["review"]["outcome"] == "dropped"


def test_bounded_detached_index_and_observation_routing():
    mem = ObjectMemory(max_objects=2, history=2)
    assert mem.suggest()["action"] == "ground"
    for i in (1, 2, 3, 3, 3):
        mem.observe(block(i), current=True, source={})
    assert len(mem.query()["objects"]) == 2 and len(mem.query(3)["history"]) == 2
    assert mem.query(1)["status"] == "unknown"
    with pytest.raises(ValueError):
        mem.query(True)
    for gap, action in (("identity", "inspect_identity"), ("size", "compare_size"),
                        ("grasp", "inspect_contact"), ("", "reuse")):
        assert mem.suggest(3, gap=gap)["action"] == action
    mem.observe(block(3, views=["head"], err_mm=float("nan")), current=True, source={})
    assert mem.suggest(3)["action"] == "change_view"
    json.dumps(mem.query(3), allow_nan=False)


def test_missing_visibility_in_a_live_grip_is_distinct_from_an_identity_conflict():
    mem = ObjectMemory()
    mem.observe(block(), current=True, source={})
    mem.motion(step=43, arm="right", outcome="holding", instance_id=1)
    mem.motion(step=49, arm="right")
    mem.observe(Thing(1, "block", False, why_missing="occluded"), current=True, source={})
    for step in (49, 57, 60, 61, 62, 64):
        mem.motion(step=step, arm="right")
        suggestion = mem.suggest(1, gap="task")
        assert suggestion["action"] == "verify_lift" and "right" in suggestion["reason"]
        assert mem.query(1)["status"] == "missing" and not mem.query(1)["geometry"]
        assert mem.suggest(1, gap="identity")["action"] == "inspect_identity"
        assert mem.suggest(1, gap="ambiguous")["action"] == "inspect_identity"
    mem.revoke("right", "carry_conflict")
    assert mem.suggest(1, gap="task")["action"] == "inspect_identity"
    assert mem.query(1)["review"]["outcome"] == "unverified"
    mem.motion(step=70, arm="right", outcome="holding", instance_id=1,
               association={"intended_instance_id": 2})
    assert mem.suggest(1, gap="task")["action"] == "inspect_identity"
