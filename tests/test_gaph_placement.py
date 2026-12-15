"""Relative geometry, conditional fit and carry checks against native measurements."""

import json
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_adaptive_association import scene_and_table, setup  # noqa: F401
from test_adaptive_held_pose import close
from test_research_gaph import native  # noqa: F401

from hexashell.geometry import homogeneous, rot_z
from hexashell.kernel.host import CallFailed
from hexashell.research.gaph.placement import carry_envelope
from hexashell.research.gaph.query import _relation


@pytest.fixture
def pair(native):  # noqa: F811
    robot, _, _, _ = native
    red = robot.measure("red block")
    base = replace(
        red,
        id=44,
        size=(0.16, 0.08, 0.07),
        grip_yaw=90.0,
        round=False,
        center_xyz=(0.2, 0.1, 0.835),
        top=0.87,
        err_mm=1.0,
    )
    target = replace(
        base,
        id=45,
        size=(0.06, 0.03, 0.04),
        grip_yaw=0.0,
        on="Thing#44",
        center_xyz=(0.2, 0.1, 0.89),
        top=0.91,
    )
    return target, base


def test_reference_frame_and_post_release_verification(pair):
    target, base = pair
    target = replace(target, center_xyz=(0.19, 0.105, 0.89))
    result = _relation(target, base, "verify_placement", "height", {})
    assert result["placement_consistent"] is True
    assert result["support_margin_m"] == pytest.approx(0.005, abs=1e-7)
    assert result["placement_margin_m"] == pytest.approx(0.025, abs=1e-7)
    assert result["placement_yaw_deg"] == 90.0
    assert result["offset_reference_xyz_m"] == pytest.approx([0.005, 0.01, 0.02])
    world = np.array(result["T_world_reference_top"]) @ result["T_reference_target"]
    assert world[:3, 3] == pytest.approx(target.center)
    assert result["axis_correction_deg"] == -90.0
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("offset,expected", [(0.01, None), (0.015, False)])
def test_overhang_is_separate_from_center_supported(pair, offset, expected):
    target, base = pair
    moved = replace(target, center_xyz=(0.2, 0.1 + offset, 0.89))
    check = _relation(moved, base, "verify_placement", "height", {})
    assert check["support_consistent"] is True
    assert check["placement_consistent"] is expected
    assert check["status"] == (
        "estimated" if expected is False else "needs_observation"
    )


@pytest.mark.parametrize(
    "weak", [{"views": ["head"]}, {"warning": "hidden"}, {"on": "held by right"}]
)
def test_weak_observation_cannot_certify_support(pair, weak):
    target, base = pair
    check = _relation(replace(target, **weak), base, "verify_placement", "height", {})
    assert check["status"] == "needs_observation"
    assert check["placement_consistent"] is None


def opening(**kwargs):
    return dict(
        {
            "shape": "box",
            "size_m": [0.12, 0.06, 0.06],
            "center_xyz": [0.2, 0.1, 0.87],
            "yaw": 90.0,
        },
        **kwargs,
    )


def test_containment_separates_fit_and_observed_position(pair):
    target, base = pair
    relation = _relation(target, base, "contain", "height", {})
    assert (
        relation["reason"] == "need_inner_opening"
        and relation["fit_consistent"] is None
    )
    assert "placement_center_xyz" not in relation
    above = _relation(target, base, "contain", "height", {}, opening=opening())
    assert above["fit_consistent"] is True and above["contained_consistent"] is False
    assert above["fit_margin_m"] == pytest.approx(0.015, abs=1e-7)
    assert above["placement_center_xyz"] == pytest.approx([0.2, 0.1, 0.83])
    inside = replace(target, center_xyz=(0.2, 0.1, 0.84), grip_yaw=90.0, top=0.86)
    result = _relation(
        inside, base, "contain", "height", {}, opening=opening(shape="ellipse")
    )
    assert result["contained_consistent"] is True
    assert result["rim_gap_m"] == pytest.approx(0.01)
    assert result["floor_gap_m"] == pytest.approx(0.01)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "size,expected", [([0.12, 0.03, 0.06], None), ([0.12, 0.05, 0.02], False)]
)
def test_uncertain_and_shallow_opening(pair, size, expected):
    target, base = pair
    relation = _relation(
        target, base, "contain", "height", {}, opening=opening(size_m=size)
    )
    assert relation["fit_consistent"] is expected
    assert "placement_center_xyz" not in relation


def test_conflicting_or_invalid_opening(pair):
    target, base = pair
    relation = _relation(
        target,
        base,
        "contain",
        "height",
        {},
        opening=opening(center_xyz=[0.5, 0.1, 0.87]),
    )
    assert relation["reason"] == "opening_conflicts_with_reference"
    for spec in (
        opening(yaw=float("nan")),
        opening(shape="other"),
        opening(size_m=[0.02, 0.06, 0.04]),
    ):
        with pytest.raises(ValueError):
            _relation(target, base, "contain", "height", {}, opening=spec)


def test_proxy_enforces_current_target_and_reference(native):  # noqa: F811
    robot, host, gaph, _ = native
    target = robot.measure("red block")
    # Install a second measured instance at this frame, preserving the native freshness checks.
    base = replace(
        target,
        id=2,
        grip_yaw=90.0,
        round=False,
        size=(0.16, 0.08, 0.07),
        top=0.87,
        center_xyz=(0.2, 0.1, 0.835),
    )
    host.scene.records[base.id] = SimpleNamespace(thing=base)
    result = robot.task_geometry(target, "contain", reference=base, opening=opening())
    assert result["opening_source"] == "caller"
    assert "placement_consistent" in robot.task_geometry(
        target, "verify_placement", reference=base
    )
    with pytest.raises(CallFailed, match="only for contain"):
        robot.task_geometry(target, "align", reference=base, opening=opening())
    gaph.measured(replace(base, found=False))
    with pytest.raises(CallFailed, match="current view"):
        robot.task_geometry(target, "contain", reference=base)
    assert host.driver.actions == 0


def test_sweep_checks_intermediate_rotated_volume():
    hand = homogeneous(np.eye(3), [0.0, 0.0, 0.1])
    goal = homogeneous(rot_z(math.pi / 2), [0.2, 0.0, 0.1])
    relative = homogeneous(np.eye(3), [0.02, 0.0, 0.0])
    obstacle = SimpleNamespace(
        center=(0.11, 0.0, 0.1), size=(0.02, 0.02, 0.02), yaw=None, error=0.001
    )
    out = carry_envelope(
        hand,
        goal,
        relative,
        (0.04, 0.02, 0.04),
        oriented=True,
        error=0.002,
        table_z=0.0,
        obstacles={5: obstacle},
    )
    assert out["status"] == "inspect_overlap" and out["overlaps"][0]["instance_id"] == 5
    assert 0 < out["overlaps"][0]["first_segment"] < out["segments"] - 1
    assert out["goal_min_xyz"] == pytest.approx([0.178, 0.008, 0.078])
    assert out["goal_max_xyz"] == pytest.approx([0.222, 0.032, 0.122])
    assert out["min_table_margin_m"] <= 0.078
    json.dumps(out, allow_nan=False)


def test_native_carry_reports_envelope_without_action(setup):  # noqa: F811
    tracker = close(setup)
    step = setup.host.snap.step
    preview = tracker.suggest("left", (-0.13, -0.16, 0.865))
    assert preview["status"] == "preview"
    report = preview["occupancy"]
    assert report["axis_known"] and report["checked_ids"] == []
    assert report["goal_min_xyz"][2] < 0.865 < report["goal_max_xyz"][2]
    assert setup.host.snap.step == step
    json.dumps(preview, allow_nan=False)
