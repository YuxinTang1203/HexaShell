"""Programmatic geometry over the native, read-only GAPH snapshot."""

import numpy as np
import pytest
from test_research_gaph import native  # noqa: F401
from test_vision import scene_and_table  # noqa: F401

from hexashell.kernel.host import CallFailed, Kernel
from hexashell.research.gaph.workspace import GeometryWorkspace, MinimalWorkspace


def observation(check=lambda: None, *, baseline=0.2, hide=False):
    frames = {}
    y, x = np.indices((401, 401))
    for name, dx in (("left", 0.0), ("right", baseline)):
        pose = np.eye(4)
        pose[:3, 3] = [dx, 0.0, 1.0]
        k = [[500, 0, 200], [0, 500, 200], [0, 0, 1]]
        mask = (abs(x - 200 + 500 * dx) <= 10) & (abs(y - 200) <= 15)
        blind = (y >= 200) & (name == "right") & hide
        frames[name] = {"k": k, "pose": pose, "mask": mask, "robot": blind}
    return GeometryWorkspace(
        frames,
        [0, 0, 0],
        (2, 7),
        check_current=check,
        section={"xyz": [0.0, 0.0, 0.0], "yaw": 0.0, "open_gap_m": 0.09},
    )


def test_visual_hull_known_silhouettes_and_occlusion():
    w = observation()
    box = ([-0.05, -0.05, -0.01], [0.05, 0.05, 0.01])
    h = w.visual_hull(*box, spacing=0.002)
    assert h["status"] == "estimated" and h["clipped"]
    assert h["shape"] == (50, 50, 10) and h["unknown_count"] == 0
    assert 0 < len(h["surface"]) < len(h["points"])
    for cam in w.cameras:
        assert w.project(cam, h["points"])["valid"].all()
    assert w.sources == {}
    with_occlusion = observation(hide=True).visual_hull(*box, spacing=0.002)
    assert with_occlusion["unknown_count"] > 0
    assert (with_occlusion["points"][:, 1] > 0).all()
    # No artificial surface normal at the interior edge of a blind region.
    assert np.linalg.norm(with_occlusion["surface"][:, :2], axis=1).min() > 0.012
    assert (
        observation(baseline=0.001).visual_hull(*box)["reason"]
        == "insufficient_parallax"
    )
    entirely_outside = w.visual_hull([0.1, 0.1, 0.1], [0.11, 0.11, 0.11])
    assert entirely_outside["status"] == "unknown" and not len(
        entirely_outside["points"]
    )
    with pytest.raises(ValueError, match="grid_exceeds"):
        w.visual_hull(*box, spacing=1e-15)
    with pytest.raises(ValueError):
        w.visual_hull(*box, spacing=np.nan)


def test_surface_frame_keypoints_and_box_relations():
    w = observation()
    points = np.array([[1, -2, 3], [1, -2, 5], [1, 2, 5], [1, 2, 3]])
    frame = w.surface_frame(points, toward=[0, 0, 4], tangent=[0, 0, 1])
    assert frame["rms_m"] == pytest.approx(0)
    np.testing.assert_allclose(frame["axes"], [[0, 0, -1], [0, 1, 0], [1, 0, 0]])
    result = w.keypoints(points, frame=frame)
    np.testing.assert_allclose(result["center"], [1, 0, 4])
    np.testing.assert_allclose(result["span_m"], [2, 4, 0])
    assert all(any(np.array_equal(p, q) for p in points) for q in result["maxima"])
    r = w.relation(points + [1, 0, 0.5], points, frame=frame)
    np.testing.assert_allclose(r["local_delta_m"], [0.5, 0, -1])
    np.testing.assert_allclose(r["overlap_m"], [1.5, 4, -1])
    np.testing.assert_allclose(r["containment_margin_m"], [-0.5, 0, -1])
    assert w.surface_frame(points[:2])["status"] == "DEGENERATE"
    with pytest.raises(ValueError, match="parallel"):
        w.surface_frame(points, tangent=[1, 0, 0])
    with pytest.raises(ValueError, match="right_handed"):
        w.keypoints(points, frame=dict(frame, axes=-frame["axes"]))


def test_fit_rim_and_tilted_barrel():
    w = observation()
    center = np.array([0.11, -0.04, 0.79])
    axis = np.array([0.0, 0.8, 0.6])
    theta = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    rim = center + 0.02 * np.column_stack(
        [np.cos(theta), 0.6 * np.sin(theta), -0.8 * np.sin(theta)]
    )
    fit = w.fit_circle(rim)
    np.testing.assert_allclose(fit["center"], center, atol=1e-9)
    assert fit["radius_m"] == pytest.approx(0.02) and fit["coverage_deg"] > 350
    assert w.fit_circle(rim[:4])["status"] == "DEGENERATE"
    assert w.fit_cylinder(rim)["status"] == "DEGENERATE"
    for half in [0.005, 0.12]:
        wall = np.vstack([rim + z * axis for z in np.linspace(-half, half, 8)])
        for given in (None, axis):
            barrel = w.fit_cylinder(wall, axis=given)
            assert barrel["status"] == "OK" and barrel["rms_m"] < 1e-8
            assert barrel["span_m"] == pytest.approx(2 * half)
            assert barrel["radius_m"] == pytest.approx(0.02)
            np.testing.assert_allclose(barrel["center"], center)
            assert abs(barrel["direction"] @ axis) == pytest.approx(1)


def test_section_search_is_bounded_and_preserves_probe_diagnostics():
    calls = []
    w = observation(lambda: calls.append("checked"))
    batch = w.search_sections(yaws=[90, 0], stations=[[0.06, 0, 0], [0, 0, 0]], limit=1)
    assert calls == ["checked"]  # one host freshness check for the entire pure batch
    assert batch["indices"] == [3] and batch["hypotheses"][0]["yaw"] == 0.0
    assert batch["checks"][0]["reason"] == "center_not_visible_in_all_masks"
    assert batch["checks"] == w.check_sections(batch["probes"])
    assert (
        len(
            w.search_sections(
                stations=[[0, 0, 0], [0.02, 0.01, 0]],
                yaws=[0],
                target_region=[[-0.01] * 3, [0.01] * 3],
            )["checks"]
        )
        == 1
    )
    with pytest.raises(ValueError, match="128"):
        w.search_sections(yaws=range(129))
    with pytest.raises(ValueError, match="vertical"):
        w.search_sections(pitches=[60])
    with pytest.raises(ValueError, match="requires_grasp_query"):
        MinimalWorkspace({}, None, None, check_current=lambda: None).search_sections()


def test_sandbox_and_same_step_replacement(native, tmp_path):  # noqa: F811
    robot, host, _, _ = native
    kernel = Kernel(tmp_path / "cells", robot._call, research="gaph")
    try:
        kernel.start()
        result = kernel.run("""
import numpy as np
o = robot.measure("red block")
w = robot.agp(o)
c = np.asarray(o.center)
h = w.visual_hull(c - .06, c + .06)
assert len(h["surface"]) > 0
b = w.search_sections(limit=2)
assert b["hypotheses"] and w.check_sections(b["hypotheses"])[0]["status"] == "estimated"
p = b["hypotheses"][0]
review = w.validate_grasp(p["xyz"], (90, p["yaw"], 0))
assert review["status"]
print(w.fit_circle([[1, 0, 0], [0, 1, 0], [-1, 0, 0]])["status"])
""")
        assert result.error is None and "OK" in result.output, result
        result = kernel.run("again=robot.measure(o)\nw.visual_hull(c-.06,c+.06)")
        assert "Measurement replaced" in result.error
        assert host.driver.actions == 0
    finally:
        kernel.close()


def test_all_operations_reject_stale(native):  # noqa: F811
    robot, _, _, _ = native
    o = robot.measure("red block")
    w = robot.agp(o)
    robot.measure(o)
    for operation in [
        lambda: w.search_sections(),
        lambda: w.check_sections([]),
        lambda: w.fit_circle([]),
        lambda: w.fit_cylinder([]),
        lambda: w.visual_hull([], []),
        lambda: w.surface_frame([]),
        lambda: w.keypoints([]),
        lambda: w.relation([], []),
    ]:
        with pytest.raises(CallFailed, match="Measurement replaced"):
            operation()
