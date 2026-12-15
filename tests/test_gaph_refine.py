"""Bound lateral re-localization while retaining the strict original mask check."""

import numpy as np
import pytest
from test_research_gaph import native  # noqa: F401
from test_adaptive_geometry import scene_and_table  # noqa: F401
from hexashell.kernel.host import CallFailed


@pytest.mark.parametrize("bias", [-0.024, 0.024])
def test_off_mask_seed(native, bias):  # noqa: F811
    robot, host, _, _ = native
    o = robot.measure("red block")
    plan = robot.fast_grasp(o)
    point = np.array(plan["contact"]["xyz"])
    pre = np.array(plan["pregrasp"]["xyz"])
    a = np.deg2rad(o.grip_yaw)
    delta = bias * np.array([np.cos(a), np.sin(a), 0])
    w = robot.agp(o)
    assert w.grip_section(point + delta, o.grip_yaw)["status"] == "unknown"
    assert w.refine_grasp(point + delta, o.grip_yaw, max_shift_m=0.010)["reason"] == "correction_limit"
    r = w.refine_grasp(point + delta, o.grip_yaw, start_xyz=pre + delta)
    assert r["revised"] and r["after"]["status"] == "estimated"
    np.testing.assert_allclose(r["xyz"], point, atol=0.002)
    np.testing.assert_allclose(np.subtract(r["start_xyz"], r["xyz"]), pre - point)
    assert not w.refine_grasp(point + delta, o.grip_yaw, gap_m=0.012)["revised"]
    assert not w.refine_grasp(point, o.grip_yaw)["revised"]
    assert host.snap.step == 0
    robot.measure(o)
    with pytest.raises(CallFailed):
        w.refine_grasp(point, o.grip_yaw)


def test_plan_recovers_default_station_only(native):  # noqa: F811
    robot, host, _, _ = native
    o = robot.measure("red block")
    a = np.deg2rad(o.grip_yaw)
    o.center_xyz = tuple(np.asarray(o.center) + 0.024 * np.array([np.cos(a), np.sin(a), 0]))
    xyz = robot.fast_grasp(o)["contact"]["xyz"]
    p = robot.plan_grasps(o, arm="right", limit=1)
    assert p["refinement"]["revised"] and p["candidates"]
    custom = robot.plan_grasps(o, arm="right", stations=[xyz], limit=1)
    assert "refinement" not in custom
    assert all(row["contact"]["xyz"] == xyz for row in custom["candidates"])
    assert robot.fast_grasp(o)["contact"]["xyz"] == xyz and host.snap.step == 0


@pytest.mark.parametrize(
    "block,expected", [(True, "occluded_search_interval"), (False, "disconnected_or_occluded")]
)
def test_recovery_requires_one_visible_interval(native, block, expected):  # noqa: F811
    robot, _, _, _ = native
    o = robot.measure("red block")
    w = robot.agp(o)
    point = np.array(robot.fast_grasp(o)["contact"]["xyz"])
    a = np.deg2rad(o.grip_yaw)
    seed = point + 0.024 * np.array([np.cos(a), np.sin(a), 0])
    cam = w.cameras[0]
    rc = w.project(cam, seed if block else point)["rc"][0]
    r, c = np.rint(rc).astype(int)
    _, mask, robot_mask = w._frames[cam]
    if block:
        robot_mask[r, c] = True
    else:
        mask[r - 2 : r + 3, c - 2 : c + 3] = False
    report = w.refine_grasp(seed, o.grip_yaw)
    assert not report["revised"] and report["reason"] == expected


@pytest.mark.parametrize("offset", [(0.0, 0.012), (0.012, -0.012), (-0.012, 0.012)])
def test_two_axis_alignment_is_opt_in(native, offset):  # noqa: F811
    robot, _, _, _ = native
    o = robot.measure("red block")
    w = robot.agp(o)
    a = np.deg2rad(o.grip_yaw)
    along = np.array([-np.sin(a), np.cos(a), 0.0])
    across = np.array([np.cos(a), np.sin(a), 0.0])
    point = np.array(robot.fast_grasp(o)["contact"]["xyz"])
    seed = point + offset[0] * across + offset[1] * along
    first = w.refine_grasp(seed, o.grip_yaw)
    assert (first["xyz"] - point) @ along == pytest.approx(offset[1])
    result = w.refine_grasp(seed, o.grip_yaw, center_along=True)
    assert result["revised"] and result["after"]["status"] == "estimated"
    np.testing.assert_allclose(result["xyz"], point, atol=0.003)
