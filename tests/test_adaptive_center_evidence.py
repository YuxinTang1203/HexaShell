"""Actionable mask discrepancies are advisory, scoped and never carried across motion."""

import math

import fakes
import pytest
from test_adaptive_geometry import scene_and_table  # noqa: F401
from test_research_episode import run  # noqa: F401


@pytest.mark.parametrize(
    "profile,bias,expected",
    [
        ("adaptive", 0.013, True),
        ("adaptive", -0.013, True),
        ("adaptive", 0, False),
        ("adaptive_no_agp", 0.013, False),
        ("adaptive_no_openvl", 0.013, False),
    ],
)
def test_center_evidence(run, scene_and_table, monkeypatch, profile, bias, expected):  # noqa: F811
    scene, _ = scene_and_table
    measure = scene.measure

    def biased(*args, **kwargs):
        o = measure(*args, **kwargs)
        if o.found and o.grip_yaw is not None and len(o.views) >= 2:
            x, y, z = o.center_xyz
            a = math.radians(o.grip_yaw)
            o.center_xyz = x - bias * math.sin(a), y + bias * math.cos(a), z
        return o

    monkeypatch.setattr(scene, "measure", biased)
    result, _, events, cells = run(
        [
            [fakes.python_call("o=robot.measure('red block');print(o)")],
            [fakes.python_call("o=robot.measure(o,cams=['head']);print(o)")],
            [fakes.finish_call()],
        ],
        profile=profile,
        pos_budget_fraction=0,
    )
    assert result["step"] == 0
    assert not any(e["kind"] in ("adaptive_center_plan", "minimal_agp", "adaptive_approach") for e in events)
    routes = [e for e in events if e["kind"] == "adaptive_route"]
    geom = routes[1]["geometry"]
    evidence = geom.get("center_evidence")
    assert bool(evidence) == expected, geom
    assert ("center_along=True" in cells[0]["output"]) == expected
    context = [e["context"] for e in events if e["kind"] == "research_context"]
    assert ("center_along=True" in context[1]) == expected
    assert "center_evidence" not in context[2] and "center_along=True" not in cells[1]["output"]
    if expected:
        assert evidence["shift_m"] == pytest.approx(abs(bias), abs=0.004)
        assert routes[1]["operation"]["waypoint"]["preview"]["xyz"] == geom["best"]["pregrasp"]["xyz"]
