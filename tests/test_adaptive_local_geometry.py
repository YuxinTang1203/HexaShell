"""Directional, non-executable feedback from the native registered silhouettes."""

import json

import fakes
import numpy as np
import pytest
from test_research_episode import run  # noqa: F401
from test_research_gaph import native  # noqa: F401
from test_vision import FakeTable, OutlinesByColour, Scene, _hover_q, on_table

from hexashell.research.gaph.local_geometry import edge_advice
from hexashell.research.gaph.workspace import GeometryWorkspace


@pytest.fixture
def scene_and_table():
    xy = (0.28, -0.14)
    shape = on_table(xy, (0.141, 0.118, 0.046), 8.0, "red", (200, 40, 40))
    table = FakeTable(
        [shape], start_q={"right": _hover_q("right", xy), "left": np.zeros(6)}
    )
    return Scene("http://fake", client=OutlinesByColour(table)), table


def _workspace(angle, *, clip=False, hide=False, count=2):
    frames = {}
    a = np.radians(angle)
    for i in range(count):
        pose = np.eye(4)
        pose[:3, 3] = [0.12 * i, 0.0, 1.0]
        k = [[1000, 0, 300], [0, 1000, 300], [0, 0, 1]]
        y, x = np.indices((601, 601))
        x = x - 300 + 120 * i
        y = 300 - y
        mask = (abs(x * np.cos(a) + y * np.sin(a)) < 80) & (
            abs(-x * np.sin(a) + y * np.cos(a)) < 61
        )
        blind = np.zeros_like(mask)
        if i and hide:
            blind[y > 45] = True
        if i and clip:
            mask, blind = mask[:, :252], blind[:, :252]
        frames[f"cam_{i}"] = dict(k=k, pose=pose, mask=mask, robot=blind)
    return GeometryWorkspace(
        frames, [0.0, 0.0, 0.0], (1, 0), check_current=lambda: None
    )


def _advice(w, error=0.002):
    return edge_advice(w, (0.0, 0.0, 0.11, 0.0, 0.0), (0.16, 0.122, 0.06), error)


@pytest.mark.parametrize("angle", [0.0, 15.0, -20.0])
def test_edge_normal_matches_world_closing_axis(angle):
    data = _advice(_workspace(angle))
    assert data["grade"] == "conditional_mask_edges"
    assert set(data) == {"grade", "scope", "z_m", "edge_normal_yaw_deg"}
    axes = data["edge_normal_yaw_deg"]
    for side, base in (("+x", 0.0), ("-x", 0.0), ("+y", 90.0), ("-y", 90.0)):
        assert abs((axes[side] - base - angle + 90) % 180 - 90) < 3
    assert len(json.dumps(data, allow_nan=False)) < 500


def test_clipping_blindness_parallax_and_error():
    assert _advice(_workspace(0.0, count=1)) is None
    assert _advice(_workspace(0.0), error=0.012) is None
    axes = _advice(_workspace(0.0, clip=True, hide=True))["edge_normal_yaw_deg"]
    assert set(axes) == {"-x", "-y"}


def test_registered_workspace_only_when_no_candidates(native):  # noqa: F811
    robot, host, gaph, _ = native
    target = robot.measure("red")
    assert target.found and len(target.views) > 1 and not target.warning
    assert "local_geometry" not in robot.task_geometry(target)
    gaph.adaptive = True
    row = robot.task_geometry(target)
    assert not row["candidates"] and "best" not in row
    assert row["local_geometry"]["edge_normal_yaw_deg"]
    assert host.driver.actions == 0
    target.warning = "uncertain measurement"
    assert "local_geometry" not in robot.task_geometry(target)


def test_native_without_openvl(run):  # noqa: F811
    result, _, events, _ = run(
        [
            [
                fakes.python_call("""
o=robot.measure('red')
q=robot.task_geometry(o)
assert not q['candidates'] and q['local_geometry']['edge_normal_yaw_deg']
assert not robot.operation().get('waypoint')
""")
            ],
            [fakes.finish_call()],
        ],
        profile="adaptive_no_openvl",
        pos_budget_fraction=0,
    )
    assert result["step"] == 0
    assert not any(e["kind"].startswith("openvl_") for e in events)
    assert not any(e["kind"] in ("goto", "gripper") for e in events)
    assert any(e["kind"] == "gaph_query" and e.get("local_geometry") for e in events)
    routed = next(e for e in events if e["kind"] == "adaptive_route" and e.get("geometry"))
    assert routed["geometry"]["local_geometry"]["edge_normal_yaw_deg"]
    assert "best" not in routed["geometry"]
    assert any(e["kind"] == "research_context" and "yaw=0 closes along world X" in e["context"] for e in events)
