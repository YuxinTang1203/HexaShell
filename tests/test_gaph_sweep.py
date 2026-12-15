"""X5 continuous envelopes. Adversarial cases have clear endpoints."""

import json

import numpy as np
import pytest
from test_adaptive_geometry import scene_and_table  # noqa: F401
from test_research_gaph import native  # noqa: F401

from hexashell.kernel.host import Kernel
from hexashell.motion.chain import arm_chain
from hexashell.research.gaph import sweep
from hexashell.research.gaph.arm_sweep import _arm, validate_arm_trajectory
from hexashell.research.gaph.sweep import validate_trajectory


def _pose(yaw=0.0, gap=0.08, **kwargs):
    return {"xyz": [0.0, 0.0, 0.1], "angles": (90.0, yaw, 0.0), "gap_m": gap, **kwargs}


def _box(x, y, z=0.1):
    return {
        "center": [x, y, z],
        "size": [0.001, 0.001, 0.001],
        "yaw": 15.0,
        "instance_id": 3,
    }


@pytest.mark.parametrize(
    ("points", "obs"),
    [
        ([_pose(), _pose(90)], _box(0.031, 0.031)),
        ([_pose(), _pose(90)], _box(0.045, 0.021, 0.094)),
        ([_pose(), _pose(gap=0.0)], _box(0.025, 0.0)),
        ([_pose(), _pose(xyz=[0, 0.2, 0.1])], _box(0.042, 0.127)),
    ],
)
def test_hand_sweeps_rotation_translation_and_gripper_between_clear_endpoints(
    points, obs
):
    for p in points:
        assert validate_trajectory([p], obstacles=[obs])["status"] == "estimated"
    result = validate_trajectory(points, obstacles=[obs], support_z=0.0)
    assert result["reason"] == "obstacle_overlap"
    assert result["obstacle_id"] == "3" and result["part"].startswith("finger")
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_opening_and_orientation_combined_midpath_collision():
    w = [_pose(gap=0.08), _pose(90, gap=0.04, xyz=[0.2, 0.03, 0.1])]
    obstacle = _box(0.122, 0.037)
    assert validate_trajectory(w, obstacles=[obstacle])["reason"] == "obstacle_overlap"
    assert validate_trajectory(w, obstacles=[_box(0.122, 0.4)])["status"] == "estimated"
    # Going by the shorter arc across the angle wrap must not rotate through 90.
    assert (
        validate_trajectory([_pose(-177), _pose(177)], obstacles=[_box(0, 0.042)])[
            "status"
        ]
        == "estimated"
    )


def test_support_and_discretization_budget_cannot_silently_pass(monkeypatch):
    assert (
        validate_trajectory([_pose()], support_z=0.086)["reason"] == "support_clearance"
    )
    monkeypatch.setattr(sweep, "_MAX_CHECKS", 1)
    result = validate_trajectory(
        [_pose(), _pose(90)], obstacles=[_box(0.045, 0.021, 0.094)]
    )
    assert (
        result["status"] == "needs_observation"
        and result["reason"] == "subdivision_limit"
    )
    with pytest.raises(ValueError):
        validate_trajectory([])
    with pytest.raises(ValueError):
        validate_trajectory([_pose(gap=-0.03)])
    with pytest.raises(ValueError):
        validate_trajectory([_pose(angles=(0, 90, np.nan))])


@pytest.fixture
def chains():
    return {arm: arm_chain(arm) for arm in ("left", "right")}


def test_dual_motion_catches_interarm_collision_at_intermediate_joint_angles(chains):
    q = np.array([[0.8, 0.0, 1.5, 0.0, 0.0, 0.0], [2.3, 0.0, 1.5, 0.0, 0.0, 0.0]])
    paths = {"left": q, "right": q * [-1, 1, 1, 1, 1, 1]}
    gaps = {"left": 0.089, "right": 0.089}
    for i in (0, 1):
        endpoint = {arm: [path[i]] for arm, path in paths.items()}
        assert validate_arm_trajectory(chains, endpoint, gaps)["status"] == "estimated"
    report = validate_arm_trajectory(chains, paths, gaps)
    assert report["reason"] == "arm_overlap"
    assert report["part"].startswith("left/") and report["obstacle_id"].startswith(
        "right/"
    )
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_measured_link_against_obstacle_and_stationary_other_arm(chains):
    q = np.zeros((2, 6))
    q[:, 0] = [-0.8, 0.8]
    still = np.zeros((1, 6))
    obstacle = _box(*chains["right"].frames(still[0])[2][:3, 3])
    paths = {"left": still, "right": q}
    gaps = {"left": 0.089, "right": [0.0, 0.089]}
    for pos in q:
        assert (
            validate_arm_trajectory(
                chains, {"right": [pos]}, {"right": 0.089}, obstacles=[obstacle]
            )["status"]
            == "estimated"
        )
    result = validate_arm_trajectory(chains, paths, gaps, obstacles=[obstacle])
    assert result["reason"] == "obstacle_overlap" and result["part"] in (
        "right/link2",
        "right/link3",
    )
    assert validate_arm_trajectory(chains, paths, gaps)["status"] == "estimated"
    with pytest.raises(ValueError, match="synchronized"):
        validate_arm_trajectory(chains, {"left": q, "right": np.zeros((3, 6))}, gaps)


def test_motion_bound_dominates_every_sampled_corner(chains):
    # Validate the bound independently of the midpoint separating-axis tests.
    rng = np.random.default_rng(47)
    signs = np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T
    for arm in chains.values():
        for _ in range(8):
            q0 = rng.uniform(arm.low, arm.high)
            q1 = rng.uniform(arm.low, arm.high)
            pose = _arm(arm, q0, q1, 0.089, 0.0)
            mid = pose(0.3, 0.08)

            def corners(box):
                return box.centers[:, None, :] + (
                    box.half[:, None, :] * signs
                ) @ box.rotations.transpose(0, 2, 1)

            for t in (0.22, 0.269, 0.375, 0.38):
                difference = np.linalg.norm(
                    corners(pose(t, 0.0)) - corners(mid), axis=2
                )
                assert (difference <= mid.travel[:, None] + 1e-10).all()


def test_worker_trajectory_uses_calibrated_support_without_motion(native, tmp_path):  # noqa: F811
    robot, host, _, _ = native
    kernel = Kernel(tmp_path / "sweep", robot._call, research="gaph")
    try:
        kernel.start()
        result = kernel.run("""
o = robot.measure("red block")
w = robot.agp(o)
p = robot.fast_grasp(o)
def sample(leg):
    cmd=p[leg]
    return dict(xyz=cmd['xyz'], angles=[cmd['pitch'],cmd['yaw'],0.], gap_m=.08)
wp=[sample("pregrasp"),sample("contact")]
assert w.validate_trajectory(wp)["status"] == "estimated"
wp[-1]["xyz"][2] -= .04
print(w.validate_trajectory(wp)["reason"])
""")
        assert result.error is None and "support_clearance" in result.output, result
        assert host.driver.actions == 0
    finally:
        kernel.close()


def _cargo():
    relative = np.eye(4)
    relative[0, 3] = 0.08
    return {
        "instance_id": 8,
        "relative": relative,
        "oriented": True,
        "size": [0.18, 0.019, 0.018],
        "error_m": 0.002,
    }


def test_carried_box_turn_hits_object_clear_of_empty_fingers(chains):
    path = np.zeros((2, 6))
    path[1, 5] = np.pi / 2
    pose = chains["right"].grasp_pose(path.mean(axis=0))
    obs = _box(*(pose @ [0.08, 0.07, 0.0, 1.0])[:3])
    gaps = {"right": 0.019}
    cargo = {"right": _cargo()}

    def check(q, held):
        return validate_arm_trajectory(
            chains, {"right": q}, gaps, obstacles=[obs], carried=held
        )

    assert check(path, None)["status"] == "estimated"
    for q in path:
        assert check([q], cargo)["status"] == "estimated"
    result = check(path, cargo)
    assert result["part"] == "right/carried" and result["reason"] == "obstacle_overlap"
    assert result["carried_ids"] == {"right": 8}
    start = chains["right"].grasp_pose(path[0])
    obs["center"] = (start @ [0.14, 0.0, 0.0, 1.0])[:3]
    assert check(path[:1], cargo)["status"] == "estimated"
    cargo["right"]["oriented"] = False
    assert check(path[:1], cargo)["reason"] == "obstacle_overlap"


def test_carried_volume_against_opposite_hand_and_support(chains):
    q = np.zeros(6)
    paths = {"right": [q], "left": [q]}
    gaps = {"left": 0.089, "right": 0.02}
    item = _cargo()
    pose = chains["right"].grasp_pose(q)
    left = chains["left"].grasp_pose(q)

    def check():
        return validate_arm_trajectory(chains, paths, gaps, carried={"right": item})

    item["relative"][:3, 3] = pose[:3, :3].T @ (left[:3, 3] - pose[:3, 3])
    result = check()
    assert result["reason"] == "arm_overlap"
    assert "right/carried" in (result["part"], result["obstacle_id"])
    item["relative"][2, 3] = -0.16
    result = check()
    assert result["reason"] == "support_clearance" and result["part"] == "right/carried"
    item["relative"][0, 0] = -1
    with pytest.raises(ValueError, match="rotation"):
        check()


def test_unknown_carry_abstains_but_does_not_hide_arm_overlap(chains):
    q = np.array([1.5, 0.0, 1.5, 0.0, 0.0, 0.0])
    kwargs = {
        "chains": chains,
        "paths": {"left": [q]},
        "gaps": {"left": 0.04},
        "carried": {"left": None},
    }
    result = validate_arm_trajectory(**kwargs)
    assert result["reason"] == "unknown_carried_geometry" and result[
        "unknown_carried_arms"
    ] == ["left"]
    kwargs["paths"]["right"] = [q * [-1, 1, 1, 1, 1, 1]]
    kwargs["gaps"]["right"] = 0.089
    assert validate_arm_trajectory(**kwargs)["reason"] == "arm_overlap"
