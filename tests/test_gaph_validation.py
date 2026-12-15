"""Projection and swept OBB checks with native registered RGB views."""

import json

import numpy as np
import pytest
from test_adaptive_geometry import scene_and_table  # noqa: F401
from test_research_gaph import native  # noqa: F401

from hexashell.kernel.host import CallFailed, Kernel
from hexashell.research.gaph.validation import _hand, validate_grasp
from hexashell.vision.robotmask import load_model


@pytest.fixture
def grasp(native):  # noqa: F811
    robot, host, _, _ = native
    t = robot.measure("red block")
    p = robot.task_geometry(t)["candidates"][0]["contact"]
    w = robot.agp(t)
    return w, np.asarray(p["xyz"]), (p["pitch"], p["yaw"], 0.0), robot, host, t


def test_real_views_read_only_and_detached(grasp):
    w, xyz, angles, robot, host, thing = grasp
    first = w.validate_grasp(xyz, angles)
    assert first["status"] == "estimated", first
    assert first["bilateral_samples"] >= 4
    assert first["remaining_margin_m"] > 0
    assert json.loads(json.dumps(first, allow_nan=False)) == first
    flipped = w.validate_grasp(xyz, (90.0, angles[1] + 180, 0.0))
    assert flipped["min_side_margin_m"] == pytest.approx(first["min_side_margin_m"])
    first["status"] = "corrupt"
    assert w.validate_grasp(xyz, angles)["status"] == "estimated"
    assert host.driver.actions == 0
    robot.measure(thing)
    with pytest.raises(CallFailed):
        w.validate_grasp(xyz, angles)


def test_rechecks_opening_height_and_tilt(grasp):
    w, xyz, angles, _, host, t = grasp
    assert w.validate_grasp(xyz, angles, gap_m=0.01)["reason"] == "insufficient_margin"
    floor = host.rig.table_z
    low = [*xyz[:2], floor + 0.014]
    assert w.validate_grasp(low, angles)["reason"] == "support_clearance"
    assert (
        w.validate_grasp([*xyz[:2], t.top], angles)["reason"]
        == "outside_contact_height"
    )
    assert (
        w.validate_grasp([*xyz[:2], floor + 0.016], (70.0, 0.0, 45.0))["reason"]
        == "support_clearance"
    )
    with pytest.raises(ValueError):
        w.validate_grasp(xyz, (90.0, np.nan, 0.0))


def test_sweep_catches_obstacle_between_clear_endpoints(grasp):
    w, xyz, _, _, _, _ = grasp
    obs = [
        {
            "center": xyz + [0.046, 0.093, 0.0],
            "size": [0.002, 0.001, 0.002],
            "yaw": 37.0,
            "instance_id": 3,
        }
    ]
    angles = (90.0, 0.0, 0.0)
    assert w.validate_grasp(xyz, angles, obstacles=obs)["status"] == "estimated"
    result = w.validate_grasp(
        xyz, angles, start_xyz=xyz + [0.0, 0.2, 0.0], obstacles=obs
    )
    assert result["reason"] == "obstacle_overlap"
    assert result["obstacle_id"] == "3" and result["collision_phase"] == "approach"
    obs[0]["center"] = xyz + [0.032, 0.0, 0.0]
    assert w.validate_grasp(xyz, angles, obstacles=obs)["collision_phase"] == "closure"


def test_abstain_on_missing_geometry_and_hidden_boundary(grasp):
    w, xyz, angles, _, host, t = grasp
    missing = validate_grasp(
        w,
        xyz,
        angles,
        gap_m=0.089,
        error_m=None,
        support_z=host.rig.table_z,
        top_z=t.top,
    )
    assert missing["status"] == "needs_observation"
    assert json.loads(json.dumps(missing, allow_nan=False)) == missing
    for _, mask, robot in w._frames.values():
        robot[~mask] = True
    assert w.validate_grasp(xyz, angles)["reason"] == "edge_clipped_or_occluded"
    w._pairs.clear()
    assert w.validate_grasp(xyz, angles)["reason"] == "no_stereo_pair"


def test_x5_boxes_contain_cad_vertices():
    model = load_model()
    center, half, _ = _hand(0.088, 0.013)
    for part in model.parts:
        if part.link in model.finger_origins:
            origin = model.finger_origins[part.link]
            pts = (part.verts.T + 0.044 * model.finger_axes[part.link]) @ origin[
                :3, :3
            ].T + origin[:3, 3]
        elif part.link == "link6":
            pts = part.verts.T.copy()
        else:
            continue
        pts[:, 0] -= 0.145
        inside = np.all(np.abs(pts[:, None, :] - center) <= half + 1e-8, axis=2)
        assert inside.any(axis=1).all(), pts[~inside.any(axis=1)][:8]


def test_uncertainty_reserve_and_recentering(grasp):
    w, xyz, angles, _, _, _ = grasp
    first = w.validate_grasp(xyz, angles)
    width = first["projected_width_m"]
    angle = np.deg2rad(angles[1])
    edited = xyz + 0.005 * np.array([np.cos(angle), np.sin(angle), 0.0])
    changed = w.validate_grasp(edited, angles)
    assert changed["min_side_margin_m"] < first["min_side_margin_m"] - 0.002
    tight = w.validate_grasp(xyz, angles, gap_m=width + 0.0005)
    assert tight["reason"] == "insufficient_margin"
    assert tight["remaining_margin_m"] <= 0


def test_sandbox_validates_fast_and_edited_grips(native, tmp_path):  # noqa: F811
    robot, host, _, _ = native
    kernel = Kernel(tmp_path / "cells", robot._call, research="gaph")
    try:
        kernel.start()
        result = kernel.run("""
o = robot.measure("red block")
g = robot.agp(o)
p = robot.fast_grasp(o)
c = p["contact"]
angles = (c["pitch"], c["yaw"], c.get("roll", 0.))
v = g.validate_grasp(c["xyz"], angles, start_xyz=p["pregrasp"]["xyz"])
assert v["status"] == "estimated", v
print(g.validate_grasp(c["xyz"], angles, gap_m=.012)["reason"])
""")
        assert result.error is None and "insufficient_margin" in result.output, result
        assert host.driver.actions == 0
    finally:
        kernel.close()
