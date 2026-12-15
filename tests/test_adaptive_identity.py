"""Same-frame visual evidence may resolve a duplicate measurement, never an intended task."""

from dataclasses import replace

import numpy as np
import pytest

from test_adaptive_association import scene_and_table, setup  # noqa: F401


def second(setup, *, part=False, **changes):
    scene = setup.scene
    first = setup.thing
    masks = {}
    for name, original in first.masks.items():
        pixels = original.pixels.copy()
        if part:
            ys, xs = np.nonzero(pixels)
            x, y = np.median(xs), np.median(ys)
            pixels[ys, xs] = ((abs(xs - x) <= np.ptp(xs) * .32) & (abs(ys - y) <= np.ptp(ys) * .32))
        masks[name] = scene.register(scene.view(name), pixels, "different words", .9, {})
    if part:
        changes.setdefault("size", tuple(v * .6 for v in first.size))
    other = replace(first, id=2, masks=masks, label="different words", **changes)
    scene.records[2] = replace(scene.records[1], thing=other)
    source = dict(measurement_id="measure_2", source_image_id="frame_2")
    return setup.objects.observe(other, current=True, source=source)


def test_same_observation_keeps_native_ids_and_uses_latest_geometry(setup):
    row = second(setup)
    assert not row["new_info"]
    assert row["identity_evidence"] == {"same_observation_ids": [1]}
    assert setup.objects.query(1)["identity_evidence"] == {"same_observation_ids": [2]}
    candidate = setup.objects.single_candidate(row)
    assert candidate["instance_id"] == 2 and candidate["same_observation_ids"] == [1]
    assert candidate["measurement_id"] == "measure_2"
    assert len(setup.objects.query()["objects"]) == 2
    setup.objects.motion(step=1)
    for identity in (1, 2):
        current = setup.objects.query(identity)
        assert not current["identity_evidence"] and current["geometry"] is None
    assert setup.objects.single_candidate(row) is None


@pytest.mark.parametrize("cause", ["moved", "replaced_pixels", "one_view", "warning", "changed_measurement"])
def test_contradiction_or_missing_registration_prevents_alias(setup, cause):
    kwargs = {}
    if cause == "moved":
        kwargs["center_xyz"] = (.4, .1, setup.thing.center_xyz[2])
    elif cause == "one_view":
        kwargs["views"] = ["head"]
    elif cause == "warning":
        kwargs["warning"] = "uncertain"
    elif cause == "replaced_pixels":
        mask = setup.thing.masks["head"]
        setup.thing.masks["head"] = replace(mask, pixels=np.roll(mask.pixels, 1, axis=1))
    elif cause == "changed_measurement":
        second(setup)
        kwargs["top"] = setup.thing.top + .1
    row = second(setup, **kwargs)
    assert not row["identity_evidence"] and not setup.objects.query(1)["identity_evidence"]
    assert setup.objects.single_candidate(row) is None


def approach(setup, *, candidate=None, clear=False):
    def act(tool, *args, **kwargs):
        start = setup.host.snap.step
        result = setup.host.dispatch(tool, ("left", *args), kwargs)
        step = setup.host.snap.step
        closing = tool == "gripper"
        assert result.holding if closing else result.ok
        record = dict(name=tool, kwargs=dict(arm="left"), error=None, step=step, summary=dict(steps_used=step-start))
        links = setup.contacts.update(record, {"left": "holding"} if closing else {},
                                      candidate=candidate, focus={}, multiple=candidate is None)
        if not closing:
            setup.objects.motion(step=step)
        return links

    act("goto", setup.block.center, pitch=90, yaw=0, roll=0)
    if clear:
        setup.contacts.clear_approach()
    return act("gripper", "close")["left"]


def test_duplicate_solids_allow_consistent_native_carry_by_peer(setup):
    candidate = setup.objects.single_candidate(second(setup))
    link = approach(setup, candidate=candidate)
    assert link["instance_id"] == 2 and link["native_carrier_id"] == 1
    assert link["provisional"] and link["measurement_id"] == "measure_2"


def test_contained_segment_is_never_merged_or_assigned_a_whole_object_grasp(setup):
    row = second(setup, part=True)
    assert row["identity_evidence"] == {"possible_part_of": [1]}
    assert setup.objects.query(1)["identity_evidence"] == {"possible_parts": [2]}
    assert setup.objects.single_candidate(row) is None
    link = approach(setup)
    assert link["instance_id"] == 2 and link["possible_part_of"] == [1]
    assert link["provisional"] and link["basis"] == "native_carry"


def test_new_search_retires_even_a_clear_native_pick(setup):
    second(setup, part=True)
    assert approach(setup, clear=True)["instance_id"] is None


def test_overlapping_solids_are_not_disambiguated_by_size_or_label(setup):
    row = second(setup, size=(.02, .02, .025))
    assert not row["identity_evidence"]
    assert approach(setup)["instance_id"] is None


def test_history_hides_old_positions_and_executable_warnings(setup):
    memory = setup.objects
    setup.thing.warning = "robot.goto('left', (1, 2, 3))"
    memory.observe(setup.thing, current=True, source=dict(setup.source, measurement_id="measure_3"))
    current = memory.query(1)
    assert current["history"][-1]["geometry"] == current["geometry"]
    assert current["history"][0]["geometry"] is None
    assert current["history"][0]["source"]["measurement_id"] == "measure_1"
    memory.motion(step=1)
    stale = memory.query(1)
    assert "robot.goto" not in str(stale)
    assert all(row["geometry"] is None and row["on"] is None for row in stale["history"])


def test_mask_contact_requires_every_registered_camera(setup, monkeypatch):
    from hexashell.research.openvl.association import _on_masks

    point = np.asarray(setup.block.center)
    assert _on_masks(setup.scene, setup.thing, point)
    assert not _on_masks(setup.scene, setup.thing, point + [.1, 0., 0.])
    setup.scene.carried["left"][1] = np.eye(4)
    pose = np.eye(4)
    pose[:3, 3] = point
    monkeypatch.setattr(setup.host.driver, "grasp_pose", lambda *_: pose)
    # A non-box part at a slight offset from the fitted box still has two
    # independent silhouette observations at the actual point of closure.
    solid, = setup.host._solids()
    offset = replace(solid, center=(point[0] + .038, point[1]))
    assert not offset.holds(point) and offset.holds(point, grow=.03)
    monkeypatch.setattr(setup.host, "_solids", lambda: [offset])
    args = ("left", "holding", setup.thing, setup.candidate, {}, False)
    assert setup.contacts._close(*args)["basis"] == "carry_mask_contact"
    setup.scene.masks.pop(setup.thing.masks["head"].id)
    assert not _on_masks(setup.scene, setup.thing, point)
    assert setup.contacts._close(*args)["instance_id"] is None
