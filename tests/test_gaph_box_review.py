"""Conditional pair review against native RGB masks; no simulator access from GAPH."""

import pytest
from test_research_gaph import native  # noqa: F401
from test_vision import on_table, scene_and_table  # noqa: F401

from hexashell.kernel.host import CallFailed
from hexashell.state import parse_obs


@pytest.fixture
def pair(native, scene_and_table):  # noqa: F811
    _, table = scene_and_table
    robot, host, gaph, _ = native
    table.boxes[1] = on_table((0.15, -0.075), (0.095, 0.075, 0.035), 20.0, "blue block", (30, 50, 220))
    host.snap = host.driver.now = parse_obs(table.obs(), 1)
    o, b = robot.measure("red"), robot.measure("blue")
    r = robot.task_geometry(o, "stack", reference=b, rigid_boxes=True)
    assert r["box_review"]["status"] == "calibrated"
    assert r["box_review"]["target"]["min_iou"] > 0.95

    def observe(stacked):
        red, blue = table.boxes
        if stacked:
            red.center = (*blue.center[:2], blue.center[2] + (blue.size[2] + red.size[2]) / 2)
        table.step += 1
        host.snap = host.driver.now = parse_obs(table.obs(), 2)
        assert robot.measure(b).found and robot.measure(o).found

    def verify():
        return robot.task_geometry(o, "verify_placement", reference=b, rigid_boxes=True)

    return robot, gaph, o, b, observe, verify


def test_box_review_resolves_duplicate_masks_without_altering_scene(pair):
    robot, gaph, o, b, observe, verify = pair
    observe(True)
    target, base = gaph._current(o.id), gaph._current(b.id)
    # A click at the center of the remembered base found the top object.
    base.masks["head"] = target.masks["head"]
    raw = robot.task_geometry(o, "verify_placement", reference=b)
    result = verify()
    assert result["raw_observation"] == raw
    assert result["support_consistent"] is result["placement_consistent"] is True
    assert abs(result["support_gap_m"]) < 0.002
    assert result["support_margin_m"] > result["tolerance_m"]
    assert result["box_review"]["colour_recovered_views"] == ["cam_head"]
    assert base.masks["head"] is target.masks["head"]
    prior = gaph.box_priors[o.id, b.id]
    prior["colours"] = (prior["colours"][0],) * 2
    assert verify()["reason"] == "ambiguous_box_masks"


def test_box_review_requires_fresh_pair_and_rejects_missed_stack(pair):
    robot, gaph, o, b, observe, verify = pair
    assert verify()["reason"] == "need_pre_move_box_pair"
    with pytest.raises(CallFailed, match="rigid_boxes"):
        robot.task_geometry(o, "align", reference=b, rigid_boxes=True)
    observe(False)
    result = verify()
    assert result["status"] == "estimated"
    assert result["placement_consistent"] is result["support_consistent"] is False
    base = gaph._current(b.id)
    base.on = "held by right"
    assert verify()["placement_consistent"] is None
    base.on = "table"
    base.views = ["head"]
    base.masks = {"head": base.masks["head"]}
    assert verify()["reason"] == "need_two_visible_views"
    base.size = None
    assert verify()["reason"] == "incomplete_or_held_boxes"
    gaph.box_priors.clear()
    assert verify()["placement_consistent"] is None
