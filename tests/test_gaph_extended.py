"""Exercise the real RGB fixtures, worker, driver and geometry integration together."""

from functools import partial
import numpy as np
import pytest
from test_research_gaph import native  # noqa: F401
from test_adaptive_geometry import scene_and_table  # noqa: F401
from test_research_episode import run  # noqa: F401
from test_native_approach import episode
from hexashell.kernel.host import CallFailed


def test_search_and_transformed_ik(native):  # noqa: F811
    robot, host, _, _ = native
    o = robot.measure("red block")
    p = robot.plan_grasps(o, arm="right", limit=1)
    assert p["candidates"], p
    best = p["candidates"][0]
    assert 0 < best["opening_control"] < 1 and best["achieved_fit"]["status"] == "estimated"
    assert best["preview"]["status"] == "estimated" and best["contact"]["pitch"] != 90
    leg = best["pregrasp"]
    t = np.eye(4)
    t[0, 3] = 0.03
    expected = (np.asarray(best["preview"]["achieved_poses"][0]) @ t)[:3, 3]
    rule = dict(kind="point", point=expected.tolist(), tolerance_m=0.002)
    check = robot.check_path("right", [leg], target=o, constraints=[rule], T_hand_tool=t)
    assert check["constraints"]["status"] == "satisfied"
    fail = robot.check_path("right", [leg], target=o, constraints=[rule])
    assert fail["status"] == "needs_revision" and fail["reason"] == "constraints"
    assert robot.check_path("right", [dict(leg, xyz=[1.0, 1.0, 2.0])])["reason"] == "ik_or_clearance"
    with pytest.raises(CallFailed, match="absolute"):
        robot.check_path("right", [dict(by=[0.0, 0.0, 0.1])])
    assert host.snap.step == 0


def test_dense_grid_and_bounded_search(native):  # noqa: F811
    robot, _, _, _ = native
    o = robot.measure("red block")
    w = robot.agp(o)
    stations = [[*o.center[:2], o.top - z] for z in np.linspace(0.01, 0.03, 20)]
    p = w.search_grasps(stations=stations, angles=[(75, y, 3) for y in range(0, 180, 15)])
    assert p["evaluated"] == 240 and p["feasible"] + sum(p["rejections"].values()) == 240
    assert p["feasible"] > 0 and p["candidates"][0]["retreat"]["roll"] == 3
    with pytest.raises(ValueError, match="2048"):
        w.search_grasps(stations=stations, yaws=range(180))


def test_scene_audit(run):  # noqa: F811
    _, _, events, _ = episode(
        run,
        [
            """o=robot.measure("red block")
b=robot.measure("blue block")
p=o.guidance["geometry"]["best"]
before=robot.geometry_scene()
assert len(before["objects"])==2 and not before["refresh_ids"]
before["objects"].clear()
assert len(robot.geometry_scene()["objects"])==2
m=robot.goto(**p["pregrasp"],dry_run=True)
assert m.path_review["checked_ids"]==[b.id] and not robot.geometry_scene()["refresh_ids"]
m=robot.goto(**p["pregrasp"])
assert m.ok and m.path_review
assert robot.geometry_scene(b)["objects"][0]["state"]=="retained"
assert robot.geometry_scene(o)["objects"][0]["state"]=="unknown"
b=robot.measure(b)
assert robot.geometry_scene(b)["objects"][0]["state"]=="measured"
r=robot.goto(**p["contact"],dry_run=True).geometry_review
assert r["reason"]=="stale_geometry" and o.id in r["refresh_ids"],r
"""
        ],
    )
    assert any(e["kind"] == "gaph_arm_sweep" for e in events)


def test_executed_search_and_edited_contact(run):  # noqa: F811
    _, _, events, _ = episode(
        run,
        [
            """o=robot.measure("red block")
p=robot.plan_grasps(o,arm="right",limit=1)["candidates"][0]
assert robot.state().step==0
m=robot.goto(**p["pregrasp"])
assert m.ok and m.geometry_review["candidate"]=="search_right_1", m.geometry_review
""",
            """c=p["contact"]
c["xyz"][2]-=.002
m=robot.goto(**c)
assert m.ok and m.geometry_review["basis"]=="prior_hover",m.geometry_review
assert m.geometry_review["arrival"]["status"]=="estimated",m.geometry_review
assert m.path_review["status"]=="estimated"
""",
        ],
    )
    logs = [e for e in events if e["kind"] == "gaph_arrival"]
    assert len(logs) == 2 and logs[1]["delta_mm"] == pytest.approx(2)


def test_synchronized_pair(run):  # noqa: F811
    _, _, events, _ = episode(
        partial(run, two_hands=True),
        [
            """a=robot.measure("red block")
b=robot.measure("blue block")
r=dict(robot.fast_grasp(a,arm="right")["pregrasp"])
l=dict(robot.fast_grasp(b,arm="left")["pregrasp"])
del r["arm"],l["arm"]
l["pitch"]=60
m=robot.both(left=l,right=r,together=True)
assert m.left.path_review==m.right.path_review and m.left.path_review
"""
        ],
    )
    sweeps = [e for e in events if e["kind"] == "gaph_arm_sweep"]
    assert len(sweeps) == 1 and sweeps[0]["arms"] == ["left", "right"]


def test_scene_predictions_never_become_observations(native):  # noqa: F811
    robot, _, gaph, _ = native
    o = robot.measure("red block")
    scene = gaph.map
    record = {"stateful": True, "summary": {}}
    scene.begin()
    scene.advance(
        record,
        {
            "right": dict(
                instance_id=o.id, center_xyz=[0.2, -0.1, 0.94], status="predicted", uncertainty_m=0.006
            )
        },
        {"right": o.id},
    )
    row = robot.geometry_scene(o)["objects"][0]
    assert row["state"] == "carried" and row["requires_measurement"] and row["center"][2] == 0.94
    assert not scene.obstacles()
    scene.begin()
    scene.advance(record, {}, {})
    row = robot.geometry_scene(o)["objects"][0]
    assert row["state"] == "unknown" and row["reason"] == "release_or_lost_hold"
    assert not scene.obstacles()


def test_unreachable_and_unobserved_scenes_do_not_authorize_a_plan(native):  # noqa: F811
    robot, host, gaph, _ = native
    o = robot.measure("red block")
    result = robot.plan_grasps(
        o, angles=[(75, 0, 0)], constraints=[dict(kind="point", point=[0, 0, 0], tolerance_m=0.001)]
    )
    assert (
        not result["candidates"] and result["rejections"]["constraint_needs_revision"] == result["evaluated"]
    )
    host.snap.step += 1
    with pytest.raises(CallFailed, match="current view"):
        robot.plan_grasps(o)
