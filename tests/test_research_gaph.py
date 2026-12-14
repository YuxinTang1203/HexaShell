"""Minimal GAPH against native RoboDojo vision, driver and sandbox. No external services."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from test_vision import scene_and_table  # noqa: F401

from hexashell.kernel.host import CallFailed, Kernel
from hexashell.motion import ik, pose
from hexashell.research.gaph import Gaph
from hexashell.research.gaph.proxy import Robot
from hexashell.research.gaph.workspace import GeometryWorkspace
from hexashell.robot.host import RobotHost
from hexashell.robot.results import Thing
from hexashell.state import parse_obs


@pytest.fixture
def native(scene_and_table):  # noqa: F811
    scene, table = scene_and_table
    host = RobotHost(SimpleNamespace(over=False), parse_obs(table.obs(), 1), scene=scene, speed=ik.speed_named("v2"))
    log = []
    gaph = Gaph(host, log.append)

    def dispatch(name, args, kwargs):
        if name.startswith("gaph_"):
            return gaph.dispatch(name, args, kwargs)
        result = host.dispatch(name, args, kwargs)
        gaph.measured(result)
        return result

    return Robot(dispatch), host, gaph, log


def test_fast_detached_plan_and_dry_run(native):
    robot, host, _, log = native
    o = robot.measure(robot.find("head", "red block")[0])
    assert o.found
    altered = deepcopy(o)
    altered.center_xyz = [99., 99., 99.]
    p = robot.fast_grasp(altered)
    assert p["pregrasp"] == dict(arm="right", xyz=[*o.center[:2], o.top + .090],
                                pitch=90., yaw=o.grip_yaw, grip="open")
    assert p["contact"]["path"] == "line"
    assert p["contact"]["xyz"] == [*o.center[:2], max(o.top - .020, host.rig.table_z + .015)]
    p["pregrasp"]["xyz"][0] = -1
    q = robot.fast_grasp(str(o.id), arm="left")
    assert q["pregrasp"]["xyz"][0] == o.center[0]
    assert q["contact"]["arm"] == "left"
    q["pregrasp"]["pitch"] = 45.
    assert robot.goto(**q["pregrasp"], dry_run=True).dry_run
    assert [r["kind"] for r in log].count("minimal_fast") == 2
    with pytest.raises(CallFailed, match="arm must"):
        robot.fast_grasp(o.id, arm="both")
    with pytest.raises(CallFailed, match="Measure"):
        robot.agp(999999)
    o.grip_yaw = None  # host record lacks a meaningful gripper axis
    assert robot.fast_grasp(o.id) is None
    assert host.driver.actions == 0


def test_three_camera_geometry_and_measurement_invalidation(native):
    robot, host, gaph, log = native
    o = robot.measure("red block")
    w = robot.agp(o)
    another = robot.agp(str(o.id))
    assert set(w.cameras) == {"cam_head", "cam_left_wrist", "cam_right_wrist"}
    assert w.snapshot_id == (o.id, o.step)
    w.mask("head")[:] = False
    assert w.mask("cam_head").any()
    assert another.mask("head").any()
    assert w.sources == {}
    pair, (a, b) = next(iter(w.pairs.items()))
    rc_a, rc_b = [w.project(c, o.center)["rc"] for c in (a, b)]
    fit = w.triangulate(pair, rc_a, rc_b)
    assert fit["valid"].all()
    np.testing.assert_allclose(fit["xyz"][0], o.center, atol=1e-8)
    assert fit["conditional_std_m"].max() <= .02
    assert fit["ray_angle_deg"][0] >= 5
    assert not w.triangulate(pair, [-1, -1], rc_b)["valid"].any()
    with pytest.raises(ValueError, match="aligned_pixel_pairs"):
        w.triangulate(pair, np.zeros((65, 2)), np.zeros((65, 2)))
    with pytest.raises(ValueError, match="legal_pair"):
        w.triangulate("bad", rc_a, rc_b)
    same = robot.measure(o)
    assert same.id == o.id and same.step == o.step
    with pytest.raises(CallFailed, match="Measurement replaced"):
        w.mask("head")
    fresh = robot.agp(same)
    assert fresh.pixels("head").any()
    with pytest.raises(CallFailed, match="Measurement replaced"):
        another.fit_plane(np.eye(3))
    gaph.measured(Thing(id=o.id, label=o.label, found=False))
    with pytest.raises(CallFailed, match="Measure"):
        fresh.pixels("head")
    with pytest.raises(CallFailed, match="Measure"):
        robot.fast_grasp(same.id)
    assert robot.fast_grasp(robot.measure(same))
    assert host.driver.actions == 0 and sum(e["kind"] == "minimal_agp" for e in log) == 3


def test_one_camera_and_motion_expiry(native):
    robot, host, gaph, _ = native
    o = robot.measure("red block", cams=["head"])
    w = robot.agp(o)
    assert w.cameras == ("cam_head",)
    assert w.pairs == {}
    host.snap.step += 1
    with pytest.raises(CallFailed, match="Measure"):
        robot.fast_grasp(o)
    with pytest.raises(CallFailed, match="Measure"):
        w.mask("head")
    with pytest.raises(CallFailed, match="Unknown GAPH"):
        gaph.dispatch("gaph_goto", (), {})
    host.scene = None
    with pytest.raises(CallFailed, match="Enable perception"):
        robot.agp(o)


def test_agp_in_real_worker(native, tmp_path):
    robot, host, _, _ = native
    kernel = Kernel(tmp_path / "cells", robot._call, research="gaph")
    try:
        kernel.start()
        result = kernel.run("""
o = robot.measure("red block")
p = robot.fast_grasp(o)
p['pregrasp']['pitch'] = 45
assert robot.goto(**p['pregrasp'], dry_run=True).dry_run
w = robot.agp(o.id)
assert w.grip_section()['status'] == 'estimated'
xy = w.pixels('head')
h = w.on_plane('head', xy, o.top)
xyz = h['xyz'][h['valid']]
assert len(xyz) == len(xy) and len(xy) > 100
assert w.fit_plane(xyz)['status'] == 'OK'
assert w.fit_axis(xyz)['status'] == 'OK'
assert w.extent(xyz, [1,0,0])['span_m'] > 0
assert len(w.slice_points(xyz, [1,0,0], 0.2, 0.8)['indices']) < len(xy)
a = w.project('head', xyz, expected_rc=xy)
assert a['error_px'].max() < 1e-9
print('works')
""")
        assert result.error is None and "works" in result.output, result
        result = kernel.run("new=robot.measure(o)\nw.pixels('head')")
        assert "ValueError: Measurement replaced" in result.error
        assert host.driver.actions == 0
    finally:
        kernel.close()


def test_projection_diagnostics_and_free_space():
    k = [[288.1325, 0, 319.5], [0, 288.1325, 239.5], [0, 0, 1]]
    c = np.sqrt(3) / 2
    pose = np.array([[1, 0, 0, 0], [0, c, -0.5, -0.41], [0, 0.5, c, 1.308], [0, 0, 0, 1]])
    mask = np.ones((480, 640), bool)
    mask[50, 51] = False
    blind = np.zeros_like(mask)
    blind[50, 52] = True
    frames = {"cam_head": dict(k=k, pose=pose, mask=mask, robot=blind)}
    w = GeometryWorkspace(frames, None, (1, 0), check_current=lambda: None)
    rc = [[233, 358], [50, 51], [50, 52], [np.inf, 2], [0, -1]]
    h = w.on_plane("head", rc, .775)
    np.testing.assert_allclose(h["xyz"][0], [.08332180694, -.08602876679, .775], atol=1e-9)
    assert h["reason"].tolist() == ["", "outside_mask", "robot_occluded", "nonfinite", "outside_image"]
    assert np.isnan(h["xyz"][1:]).all()
    assert w.rays("head", rc, require_mask=False)["valid"].tolist() == [True, True, False, False, False]
    assert w.project("head", [])["rc"].shape == (0, 2)
    assert w.fit_axis([[1, 1, 1]] * 4)["status"] == "DEGENERATE"


def test_lagged_snapshot_does_not_pass_current_guard(native):
    robot, host, _, _ = native
    target = robot.measure("red block")
    w = robot.agp(target)
    host.snap.pictures_behind = 1
    with pytest.raises(CallFailed, match="current view"):
        robot.fast_grasp(target)
    with pytest.raises(CallFailed, match="current view"):
        w.pixels("head")


def test_thin_target_uses_the_native_driver_floor(native):
    robot, host, gaph, _ = native
    o = robot.measure("red block")
    # Archived thin-target geometry. The model once replaced the proposed
    # contact height with top - 20 mm, below the table.
    o.center_xyz = (.3428, .0501, .7724)
    o.grip_yaw = 88.6
    o.top = .7797
    o.size = (.0978, .0373, .0147)
    assert gaph.is_current(o) and "fast_grasp" in gaph.hint(o)
    p = robot.fast_grasp(o)
    floor = ik.lowest_z(pose.rotation_of(90., o.grip_yaw, 0.), host.rig)
    assert floor == .780
    assert p["contact"]["xyz"] == [*o.center[:2], floor]
    # These are independent previews from the current pose, not a motion sequence.
    for leg in ("pregrasp", "contact"):
        trial = robot.goto(**p[leg], dry_run=True)
        assert trial.dry_run and trial.reached and not trial.moved
        assert trial.target == pytest.approx(p[leg]["xyz"])
        assert trial.arm == "right" and trial.target_angles[1] == o.grip_yaw
    p["contact"]["xyz"][2] = .762
    rejected = robot.goto(**p["contact"], dry_run=True)
    assert not rejected.reached and rejected.alternatives
    assert any("table" in note for note in rejected.notes)
    assert host.driver.actions == 0


def test_advice_is_optional_current_and_geometry_specific(native):
    robot, host, gaph, log = native
    first = robot.measure("red block")
    assert "dry_run=True" in gaph.hint(first)
    assert not gaph.is_current(deepcopy(first))
    assert gaph.hint(None) == ""
    second = robot.measure(first)
    assert second.id == first.id and second.step == first.step
    assert gaph.is_current(second) and not gaph.is_current(first)
    assert gaph.hint(first) == ""
    second.size = (.1652, .1414, .0277)
    assert "width" in gaph.hint(second) and "agp" in gaph.hint(second)
    assert [event["kind"] for event in log] == ["gaph_initialized"]
    # An oversized box does not prove that the local grasp is too wide.
    assert robot.fast_grasp(second) is not None
    second.grip_yaw = None
    assert robot.fast_grasp(second) is None
    assert "no grip yaw" in gaph.hint(second) and "agp" in gaph.hint(second)
    assert robot.agp(second).pixels("head").any()
    host.snap.pictures_behind = 1
    assert not gaph.is_current(second) and gaph.hint(second) == ""
    assert host.driver.actions == 0


def test_elevated_support_and_invalid_measurement(native):
    robot, host, gaph, _ = native
    o = robot.measure("red block")
    o.center_xyz = (-.2, -.05, .810)
    o.top = .82
    o.on_z = .8
    p = robot.fast_grasp(o)
    assert p["contact"]["arm"] == "left"
    assert p["contact"]["xyz"] == pytest.approx([-.2, -.05, .815])
    assert p["pregrasp"]["xyz"] == pytest.approx([-.2, -.05, .91])
    assert "roll" not in p["pregrasp"] and "roll" not in p["contact"]
    for attr, bad in (("on_z", np.nan), ("top", .7), ("top", None), ("grip_yaw", np.inf),
                      ("center_xyz", (0, 0, np.nan)), ("center_xyz", None)):
        previous = getattr(o, attr)
        setattr(o, attr, bad)
        assert robot.fast_grasp(o) is None
        assert "agp" in gaph.hint(o)
        setattr(o, attr, previous)
    assert host.driver.actions == 0


def test_section_reuses_native_views_and_expires(native):
    robot, host, _, log = native
    o = robot.measure("red block")
    w = robot.agp(o)
    section = w.grip_section()
    assert section["status"] == "estimated"
    assert section["camera_count"] == 3
    assert section["grade"] == "CONDITIONAL_MASK_SECTION"
    assert section["projected_width_m"] == pytest.approx(o.size[1], abs=.005)
    assert section["opening_margin_m"] == pytest.approx(host.rig.gripper.open_gap_m - section["projected_width_m"])
    assert not [r for r in log if r["kind"] == "minimal_fast"]
    p = robot.fast_grasp(o)
    contact = p["contact"]
    assert w.grip_section(contact["xyz"], contact["yaw"]) == section
    section["centered_xyz"][0] = 1000
    assert w.grip_section()["centered_xyz"][0] < 1
    with pytest.raises(ValueError, match="finite"):
        w.grip_section(yaw=np.nan)
    robot.measure(o)
    with pytest.raises(CallFailed, match="Measurement replaced"):
        w.grip_section()
    assert host.driver.actions == 0


def test_section_distinguishes_width_orientation_and_clipped_masks():
    # Downward pinhole: 1 mm per pixel at z=0. Offset the mask to check recentering.
    pose = np.eye(4)
    pose[2, 3] = 1.
    k = [[1000, 0, 100], [0, 1000, 100], [0, 0, 1]]
    mask = np.zeros((201, 201), bool)
    mask[50:151, 90:131] = True
    blind = np.zeros_like(mask)

    def workspace():
        frame = dict(k=k, pose=pose, mask=mask, robot=blind)
        return GeometryWorkspace({"cam_head": frame}, [0., 0., 0.], (1, 0), check_current=lambda: None,
                                 section=dict(open_gap_m=.089, xyz=[0., 0., 0.], yaw=None))

    w = workspace()
    assert w.grip_section()["reason"] == "supply_xyz_and_yaw"
    narrow = w.grip_section(yaw=0.)
    assert narrow["projected_width_m"] == pytest.approx(.041, abs=.0005)
    assert narrow["centered_xyz"] == pytest.approx([.01, 0., 0.], abs=.0005)
    assert narrow["min_side_margin_m"] == pytest.approx(.014, abs=.0005)
    broad = w.grip_section(yaw=90.)
    assert broad["projected_width_m"] == pytest.approx(.101, abs=.0005 + 1e-12)
    assert broad["opening_margin_m"] < 0
    assert w.grip_section([1., 0., 0.], 0.)["status"] == "unknown"
    blind[:, 110:140] = True
    cropped = workspace().grip_section(yaw=0.)
    assert cropped["reason"] == "edge_clipped_or_occluded"
    assert "robot_occluded" in cropped["rejected_views"]["cam_head"]
    assert cropped["projected_width_m"] is None and cropped["centered_xyz"] is None
    blind[:] = False
    mask[:, 110:115] = False
    assert workspace().grip_section(yaw=0.)["reason"] == "disconnected_or_occluded"


def test_hints_differentiate_lift_and_local_width(native):
    robot, host, gaph, _ = native
    o = robot.measure("red block", cams=["head"])
    o.grip_yaw = 0.
    o.top = host.rig.table_z + .020
    hint = gaph.hint(o)
    assert "Single view" in hint and "z=0.7800" in hint
    o.size = (.15, .10, .02)
    hint = gaph.hint(o)
    assert "grip_section()" in hint and "100 mm" in hint
    o.on = "held by right"
    hint = gaph.hint(o)
    assert "retention" in hint and "fast_grasp(" not in hint
    assert host.driver.actions == 0


def test_hint_uses_registered_section_without_opening_or_changing_workspace(native):
    robot, host, gaph, log = native
    block = robot.measure("red block")
    hint = gaph.hint(block)
    assert "Conditional mask slice" in hint and "minimum side margin" in hint
    assert not gaph._versions and [e["kind"] for e in log] == ["gaph_initialized"]
    section = robot.agp(block).grip_section()
    assert f"width {section['projected_width_m']*1000:.1f} mm" in hint
    assert f"margin {section['min_side_margin_m']*1000:.1f} mm" in hint
    assert host.driver.actions == 0
