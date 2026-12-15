"""Function hypotheses from observed silhouettes and caller-supplied samples."""

import numpy as np
import pytest
from test_research_gaph import native  # noqa: F401
from test_vision import scene_and_table  # noqa: F401

from hexashell.kernel.host import CallFailed, Kernel
from hexashell.research.gaph.workspace import GeometryWorkspace


def mug(*, hidden=False, baseline=0.12):
    frames = {}
    i, j = np.indices((501, 501))
    for cam, dx in [("left", 0.0), ("right", baseline)]:
        pose = np.eye(4)
        pose[:3, 3] = [dx, 0.0, 1.0]
        x, y = j - 250 + 1000 * dx, 250 - i
        body = (x >= -60) & (x <= 10) & (abs(y) < 55)
        loop = (x >= 10) & (x <= 57) & (abs(y) <= 33)
        aperture = (x > 18) & (x < 47) & (abs(y) < 23)
        spout = (x < -52) & (x >= -104) & (abs(y) < 7)
        frames[cam] = {
            "pose": pose,
            "mask": (body | loop | spout) & ~aperture,
            "k": [[1000, 0, 250], [0, 1000, 250], [0, 0, 1]],
            "robot": (x > 30) & hidden & (cam == "right"),
        }
    return GeometryWorkspace(
        frames, [0.0, 0.0, 0.0], (1, 2), check_current=lambda: None
    )


def test_supported_mug_geometry_and_unknown_regions():
    box = ([-0.12, -0.08, -0.001], [0.12, 0.08, 0.001])
    result = mug().features(*box, spacing=0.002)
    rows = {r["kind"]: r for r in result["candidates"]}
    assert rows.keys() >= {"hole", "handle", "entrance", "protrusion"}
    assert rows["hole"]["inscribed_radius_m"] == pytest.approx(0.014, abs=0.002)
    assert rows["entrance"]["center"][2] == pytest.approx(0.001)
    assert rows["entrance"]["rim_clipped"]
    assert rows["handle"]["center"][0] == pytest.approx(0.052, abs=0.002)
    assert rows["protrusion"]["center"][0] < -0.06
    volume = mug().features([-0.12, -0.08, -0.01], [0.12, 0.08, 0.01], spacing=0.002)
    assert {row["kind"] for row in volume["candidates"]} == rows.keys()
    blocked = mug(hidden=True).features(*box, spacing=0.002)
    assert blocked["unknown_columns"] > 0
    assert not any(
        r["kind"] in ("hole", "handle", "entrance") for r in blocked["candidates"]
    )
    assert mug(baseline=0.01).features(*box)["reason"] == "insufficient_parallax"
    with pytest.raises(ValueError):
        mug().features(*box, spacing=0.0001)


def test_relief_along_world_x_and_absent_samples():
    w = mug()
    a, b = (np.indices((40, 40)).reshape(2, -1) - 19.5) * 0.002
    groove = (abs(a) < 0.021) & (abs(b) < 0.005)
    bump = (abs(a) < 0.009) & (abs(b - 0.02) < 0.009)
    p = np.column_stack([-0.009 * groove + 0.007 * bump, a, b])
    box = ([-0.04, -0.04, -0.015], [0.04, 0.04, 0.015])

    def extract(samples, error=0.001):
        r = w.features(
            *box, axis=[1, 0, 0], points=samples, spacing=0.002, error_m=error
        )
        return {row["kind"]: row for row in r["candidates"]}

    r = extract(p)
    assert r["groove"]["relief_m"] == pytest.approx(0.009)
    assert abs(r["groove"]["major_direction"][1]) == pytest.approx(1)
    assert r["groove"]["sample_surface_xyz"][0] == pytest.approx(-0.009)
    assert r["protrusion"]["relief_m"] == pytest.approx(0.007)
    assert extract(p, 0.005) == {}
    assert extract(p[~groove & ~bump]) == {}


def test_motion_axis_and_tool_ends():
    w = mug()
    a = np.linspace(0, 1, 15)
    path = np.column_stack([0.08 * np.cos(a), 0.08 * np.sin(a), np.ones_like(a)])
    rot = w.motion_axis(path)
    assert rot["kind"] == "rotation" and rot["travel_deg"] == pytest.approx(
        np.rad2deg(1)
    )
    np.testing.assert_allclose(rot["origin"], [0, 0, 1], atol=1e-9)
    track = np.column_stack([-a, 0.001 * np.sin(9 * a), np.zeros_like(a)])
    linear = w.motion_axis(track)
    assert linear["kind"] == "translation" and linear["direction"][0] < -0.99
    assert w.motion_axis(track[:3])["status"] == "unknown"
    assert w.motion_axis(np.repeat(path[:3], 5, axis=0))["status"] == "unknown"
    path[4, 2] += 0.03
    assert w.motion_axis(path)["status"] == "unknown"
    tool = w.tool_ends(track)
    assert tool["length_m"] == pytest.approx(1.0, abs=0.002)
    assert sorted(e["tip"][0] for e in tool["ends"]) == [-1.0, 0.0]
    assert w.tool_ends(np.eye(3))["status"] == "unknown"


def test_feature_calls_in_native_sandbox(native, tmp_path):  # noqa: F811
    robot, host, _, _ = native
    kernel = Kernel(tmp_path / "cells", robot._call, research="gaph")
    try:
        kernel.start()
        result = kernel.run("""
import numpy as np
o=robot.measure("red block")
w=robot.agp(o)
c=np.asarray(o.center)
r=w.features(c-.06,c+.06)
print(r['status'])
assert w.tool_ends([[0,0,0],[.1,0,0]])["status"]=="estimated"
""")
        assert result.error is None, result
    finally:
        kernel.close()
    o = robot.measure("red block")
    w = robot.agp(o)
    robot.measure(o)
    for f in [
        lambda: w.motion_axis([]),
        lambda: w.tool_ends([]),
        lambda: w.features([], []),
    ]:
        with pytest.raises(CallFailed, match="Measurement replaced"):
            f()
    assert host.driver.actions == 0
