"""Exercise the actual OpenVL, Scene and worker with synthetic, independently changed objects."""

import json
import numpy as np
import pytest

import fakes
from test_vision import scene_and_table  # noqa: F401
from test_research_openvl import native  # noqa: F401
from test_research_episode import run  # noqa: F401
from hexashell.research.openvl.identity import compare, Sample


def sample(rgb, *, cameras=("head", "left"), size=(0.03, 0.05, 0.05), center=(0, 0, 0), spread=0):
    return Sample(
        {name: (np.array(rgb, dtype=float), spread) for name in cameras}, size, center, 1, "measure_1"
    )


@pytest.mark.parametrize(
    "colour,options,status",
    [
        ((40, 60, 200), {}, "conflict"),
        ((40, 60, 200), dict(cameras=["right"]), "uncertain"),
        ((200, 40, 40), dict(cameras=["right"]), "unverified"),
        ((200, 40, 40), dict(size=(0.03, 0.05, 0.12)), "uncertain"),
        ((100, 20, 20), {}, "consistent"),
        ((195, 45, 45), {}, "uncertain"),
        ((195, 45, 45), dict(center=(0, 0, 0.014)), "uncertain"),
        ((195, 45, 45), dict(center=(0.09, 0, 0)), "unverified"),
        ((195, 45, 45), dict(spread=10), "consistent"),
        ((200, 40, 40), dict(center=(0.09, 0.06, 0.02)), "consistent"),
    ],
)
def test_identity_cues(colour, options, status):
    assert compare(sample((200, 40, 40)), sample(colour, **options))["status"] == status


def swap(table):
    red, blue = table.boxes
    blue.size, blue.yaw_deg = red.size, red.yaw_deg
    red.center, blue.center = blue.center, red.center


@pytest.mark.parametrize("kind", ["swap", "replace", "similar"])
def test_repeated_conflict_never_becomes_the_reference(native, kind):  # noqa: F811
    r, v, t = native.robot, native.v, native.table
    red, blue = t.boxes
    v.before_tool()
    original = r.measure("red block")
    prior = v.after_tool()["measurement_evidence"][0]
    swap(t)
    if kind != "swap":
        t.boxes = [blue]
        if kind == "similar":
            blue.color = (195, 45, 45)
            blue.label = "red block"
    r.wait(1)
    for target in (original, original.id, None):
        v.before_tool()
        obj = (
            r.measure(target)
            if not isinstance(target, int) and target is not None
            else r.remeasure(original.id)
        )
        evidence = v.after_tool()["measurement_evidence"][-1]
        assert not obj.found and obj.center_xyz is None and not obj.masks
        assert "Identity" in obj.why_missing
        assert evidence["identity_conflict"] and not evidence["current_eligible"]
        assert evidence["identity_check"]["baseline"] == prior["measurement_id"]
        assert evidence["view_image_ids"]["head"]
        assert native.scene.records[original.id].thing is original
        assert native.scene.identity_review is None
    t.boxes = [red, blue]
    swap(t)
    r.wait(1)
    v.before_tool()
    back = r.remeasure(original.id)
    evidence = v.after_tool()["measurement_evidence"][0]
    assert back.found and back.id == original.id and evidence["current_eligible"]
    assert evidence["identity_check"]["status"] == "consistent"


def test_shifted_original_can_be_selected_again(native):  # noqa: F811
    r, t = native.robot, native.table
    original = r.measure("red block")
    swap(t)
    r.wait(1)
    assert not r.remeasure(original.id).found
    fresh = r.measure("red block")
    assert fresh.found and np.linalg.norm(np.array(fresh.center[:2]) - t.boxes[0].center[:2]) < 0.01
    assert fresh.id != original.id


def test_same_cell_swap_blocks_geometry_and_approach(run, scene_and_table, monkeypatch):  # noqa: F811
    _, table = scene_and_table
    apply = table.apply

    def move(action):
        if not table.step:
            swap(table)
        apply(action)

    monkeypatch.setattr(table, "apply", move)
    result, _, events, _ = run(
        [
            [fakes.python_call("o=robot.measure('red block'); robot.focus(o,arm='left')")],
            [
                fakes.python_call("""
robot.wait(1)
p=robot.remeasure(o.id)
assert not p.found and not p.center_xyz
info=robot.object_memory(o.id)
assert not info["current"] and not info["geometry"]
assert info["source"]["identity_check"]["status"]=="conflict"
assert info["appearance"]["median_rgb"]==[200,40,40]
for fn in (robot.task_geometry,robot.fast_grasp,robot.approach):
    try:
        fn(o.id)
    except (ValueError,RuntimeError):
        pass
    else:
        raise AssertionError("accepted a disputed instance")
""")
            ],
            [fakes.finish_call()],
        ],
        profile="adaptive",
        pos_budget_fraction=0,
    )
    last = [json.loads(e["context"].splitlines()[1]) for e in events if e["kind"] == "research_context"][-1]
    assert last["adaptive"]["next"]["reason"] == "identity"
    assert not last["adaptive"].get("geometry")
    assert last["local"]["active_question"]["reason"] == "identity"
    assert not last["local"].get("recent_measurements")
    assert result["step"] == 1


def test_unfocused_conflict_routes_to_comparison(run, scene_and_table, monkeypatch):  # noqa: F811
    _, table = scene_and_table
    apply = table.apply

    def move(action):
        if not table.step:
            swap(table)
        apply(action)

    monkeypatch.setattr(table, "apply", move)
    _, _, events, _ = run(
        [
            [fakes.python_call("o=robot.measure('red block')")],
            [fakes.python_call("robot.wait(1); assert not robot.remeasure(o.id).found")],
            [fakes.finish_call()],
        ],
        profile="adaptive",
        pos_budget_fraction=0,
    )
    last = [json.loads(e["context"].splitlines()[1]) for e in events if e["kind"] == "research_context"][-1][
        "adaptive"
    ]
    assert last["next"]["reason"] == "identity"
    assert last["identity_check"]["status"] == "conflict"
    assert not last.get("candidate") and not last.get("geometry")


def test_disappearance_then_substitution_and_anchor_eviction(native):  # noqa: F811
    r, t = native.robot, native.table
    old = r.measure("red block")
    red, blue = t.boxes
    t.boxes = []
    r.wait(12)
    assert not r.remeasure(old.id).found
    blue.center, blue.size, blue.yaw_deg = red.center, red.size, red.yaw_deg
    t.boxes = [blue]
    r.wait(1)
    assert "Identity" in r.remeasure(old.id).why_missing
    native.v._measurements.identity.anchors.clear()
    assert "Identity" in r.remeasure(old.id).why_missing


def test_visible_again_after_gap_is_not_proof_of_continuity(native):  # noqa: F811
    r, t, v = native.robot, native.table, native.v
    old = r.measure("red block")
    boxes, t.boxes = t.boxes, []
    r.wait(1)
    assert not r.remeasure(old.id).found
    t.boxes = boxes
    r.wait(1)
    for _ in range(2):
        v.before_tool()
        assert r.remeasure(old.id).found
        evidence = v.after_tool()["measurement_evidence"][0]
        assert evidence["current_eligible"]
        assert evidence["identity_check"]["status"] == "unverified"
        assert evidence["identity_check"]["reason"] == "observation_gap"


@pytest.mark.parametrize(
    "shade,expected",
    [
        ((206, 44, 40), "uncertain"),
        ((200, 40, 40), "unverified"),
    ],
)
def test_peer_exchange_requires_independent_views(shade, expected):
    old, new = sample((200, 40, 40)), sample(shade)
    new.seq += 1
    for cam in old.views:
        old.peers[cam] = [new.views[cam][0]]
        new.peers[cam] = [old.views[cam][0]]
    assert compare(old, new)["status"] == expected
    del old.peers["left"]
    assert compare(old, new)["status"] == "consistent"


def test_peer_regions_exclude_robot_and_target():
    from types import SimpleNamespace
    from hexashell.research.openvl.identity import peer_colours

    image = np.zeros((60, 80, 3), dtype=np.uint8)
    rgb = np.array([200.0, 40.0, 40.0])
    image[5:15, 5:15] = rgb
    image[25:35, 5:15] = rgb
    visible = np.zeros(image.shape[:2], dtype=bool)
    visible[5:15, 5:15] = True
    view = SimpleNamespace(image=image, robot=np.zeros_like(visible))
    assert len(peer_colours(view, visible, rgb, 0)) == 1
    view.robot[25:35, 5:15] = True
    assert not peer_colours(view, visible, rgb, 0)
