"""Tests of tool-frame strokes, geometric acceptance and read-only sandbox behavior."""

import json

import numpy as np
import pytest
from test_research_gaph import native  # noqa: F401
from test_vision import scene_and_table  # noqa: F401

from hexashell.geometry import homogeneous, rot_z
from hexashell.kernel.host import Kernel
from hexashell.motion.pose import rotation_of
from hexashell.research.gaph.constraints import check_constraints, operation_path


def test_insert_with_combined_line_axis_gap_and_rim_contact():
    o, down = [0.0, 0.0, 0.9], [0.0, 0.0, -1.0]
    rules = [
        {"kind": "line", "point": o, "axis": down, "tolerance_m": 0.003},
        {"kind": "axis", "axis": down, "tolerance_deg": 2.0},
        {
            "kind": "contact",
            "point": o,
            "normal": down,
            "radius_m": 0.01,
            "tolerance_m": 0.002,
            "when": 1,
        },
        {
            "kind": "gap",
            "min_m": 0.008,
            "max_m": 0.10,
            "point": [0.0, 0.0, 0.86],
            "normal": [0.0, 0.0, 1.0],
        },
        {
            "kind": "point",
            "point": [0.0, 0.0, 0.87],
            "tolerance_m": 0.003,
            "when": "end",
        },
    ]
    result = operation_path(
        "insert",
        o,
        down,
        tangent=[-1.0, 0.0, 0.0],
        distance_m=0.03,
        approach_m=0.02,
        constraints=rules,
        error_m=0.001,
        error_deg=0.5,
    )
    assert result["status"] == "satisfied" and result["contact_index"] == 1
    assert result["waypoints"][0]["xyz"] == pytest.approx([0.0, 0.0, 0.92])
    assert result["waypoints"][-1]["xyz"] == pytest.approx([0.0, 0.0, 0.87])
    assert result["waypoints"][1]["pitch"] == 90.0
    assert result["validation"]["checks"][3]["margin"] == pytest.approx(0.001)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("op,direction", [("push", 1), ("pull", -1), ("tool", 1)])
def test_hand_tool_round_trip_rotated_offset(op, direction):
    hand_tool = homogeneous(rot_z(0.7), [0.06, -0.02, 0.008])
    q = operation_path(
        op, [0.1, 0.2, 0.9], [0.0, 5.0, 0.0], distance_m=0.07, T_hand_tool=hand_tool
    )
    assert q["status"] == "unchecked"
    expected = np.asarray(q["tool_poses"])
    np.testing.assert_allclose(
        np.asarray(q["hand_poses"]) @ hand_tool, expected, atol=1e-10
    )
    np.testing.assert_allclose(expected[-1, :3, 3], [0.1, 0.2 + direction * 0.07, 0.9])
    for row, pose in zip(q["waypoints"], q["hand_poses"]):
        np.testing.assert_allclose(
            rotation_of(row["pitch"], row["yaw"], row["roll"]),
            np.array(pose)[:3, :3],
            atol=0.00015,
        )


def test_pour_keeps_local_spout_fixed_during_rotation():
    spout = np.array([0.1, 0.2, 0.9])
    hand_tool = homogeneous(np.eye(3), [0.2, 0.0, 0.0])
    q = operation_path(
        "pour",
        spout,
        [0.0, 1.0, 0.0],
        tangent=[1.0, 0.0, 0.0],
        angle_deg=90.0,
        T_hand_tool=hand_tool,
        constraints=[{"kind": "point", "point": spout, "tolerance_m": 0.002}],
    )
    assert q["status"] == "satisfied"
    hands = np.array(q["hand_poses"])
    np.testing.assert_allclose(
        (hands @ hand_tool)[:, :3, 3], np.tile(spout, (len(hands), 1)), atol=1e-9
    )
    np.testing.assert_allclose(hands[0, :3, 3], [-0.1, 0.2, 0.9])
    np.testing.assert_allclose(hands[-1, :3, 3], [0.1, 0.2, 1.1])


def test_clearance_detects_obstacle_between_two_samples():
    path = operation_path("push", [0.0, 0.0, 0.0], [1, 0, 0], distance_m=0.2, steps=1)
    rule = {"kind": "clearance", "center": [0.1, 0.01, 0.0], "radius_m": 0.012}
    check = check_constraints(path["tool_poses"], [rule])
    assert check["status"] == "needs_revision"
    assert check["checks"][0]["margin"] == pytest.approx(-0.002)
    assert (
        check_constraints(path["tool_poses"], [dict(rule, when="end")])["status"]
        == "satisfied"
    )


def test_region_vertices_uncertainty_rotation_and_contact():
    frame = homogeneous(rot_z(np.pi / 2), [0.1, 0.2, 0.3])
    pose = homogeneous(np.eye(3), [0.1, 0.2, 0.3])
    region = {"kind": "region", "frame": frame, "half_size_m": [0.05, 0.1, 0.02]}
    contain = dict(region, kind="contain", local=[[0.099, 0, 0], [-0.099, 0, 0]])
    q = check_constraints(pose, [region, contain], error_deg=1.0)
    assert q["status"] == "needs_observation"
    assert q["checks"][0]["status"] == "satisfied"
    assert q["checks"][1]["nominal_margin"] == pytest.approx(0.001)
    assert q["checks"][1]["margin"] < 0.0
    plane = {
        "kind": "plane",
        "point": [0.1, 0.21, 0.3],
        "normal": [0, 0, 1],
        "tolerance_m": 0.001,
    }
    contact = dict(plane, kind="contact", radius_m=0.005)
    q = check_constraints(pose, [plane, contact])
    assert q["checks"][0]["status"] == "satisfied"
    assert q["checks"][1]["status"] == "needs_revision"


def test_undirected_axis():
    rule = {"kind": "axis", "axis": [-1, 0, 0], "tolerance_deg": 0.1}
    assert check_constraints(np.eye(4), [rule])["status"] == "needs_revision"
    assert (
        check_constraints(np.eye(4), [dict(rule, directed=False)])["status"]
        == "satisfied"
    )


@pytest.mark.parametrize(
    "rule",
    [
        {"kind": "axis", "axis": [0, 0, 0], "tolerance_deg": 1},
        {"kind": "point", "point": [0, 0, 0]},
        {"kind": "point", "point": [0, 0, 0], "tolerance_m": 0.01, "unexpected": True},
        {
            "kind": "gap",
            "point": [0, 0, 0],
            "normal": [1, 0, 0],
            "min_m": 1.0,
            "max_m": 0.0,
        },
        {"kind": "contain", "frame": np.eye(4), "half_size_m": [0.1, 0.2, 0.3]},
        {"kind": "axis", "axis": [1, 0, 0], "tolerance_deg": 1, "when": 3},
    ],
)
def test_reject_malformed_constraint(rule):
    with pytest.raises(ValueError):
        check_constraints(np.eye(4), [rule])


def test_reject_invalid_path_and_transforms():
    with pytest.raises(ValueError):
        operation_path("pull", [0] * 3, [1, 0, 0], distance_m=0.1, steps=129)
    with pytest.raises(ValueError):
        operation_path(
            "insert",
            [0] * 3,
            [1, 0, 0],
            distance_m=0.1,
            T_hand_tool=np.diag([-1, 1, 1, 1]),
        )
    with pytest.raises(ValueError):
        operation_path("pour", [0] * 3, [1, 0, 0], angle_deg=180, steps=1)
    with pytest.raises(ValueError):
        check_constraints(np.eye(4), [{}] * 65)


def test_geometry_workspace_worker_rejects_replaced_observation(native, tmp_path):  # noqa: F811
    robot, host, _, _ = native
    kernel = Kernel(tmp_path / "cells", robot._call, research="gaph")
    try:
        kernel.start()
        response = kernel.run("""
o = robot.measure("red block")
w = robot.agp(o)
p = w.operation_path("push", o.center, [1,0,0], distance_m=.03)
rule = dict(kind="line", point=o.center, axis=[1,0,0], tolerance_m=.002)
assert w.check_constraints(p["tool_poses"], [rule])["status"] == "satisfied"
""")
        assert response.error is None, response
        response = kernel.run(
            "o=robot.measure(o)\nw.check_constraints(p['tool_poses'], [rule])"
        )
        assert "Measurement replaced" in response.error
        response = kernel.run(
            "w.operation_path('push',o.center,[1,0,0],distance_m=.03)"
        )
        assert "Measurement replaced" in response.error
        assert host.driver.actions == 0
    finally:
        kernel.close()
