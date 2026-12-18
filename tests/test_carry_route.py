import numpy as np
import pytest
from test_motion import _Arms

from hexashell.runtime.research.gaph import carry_route


def test_only_intersected_boxes_set_height():
    item = {"size": [0.04] * 3, "yaw": 0}
    near = dict(item, center=[0.15, -0.12, 0.82])
    far = dict(item, center=[0.15, -0.3, 0.94])
    start = np.array([0.24, -0.12, 0.82])
    goal = np.array([0.045, -0.12, 0.82])
    obstacles = {"near": near, "far": far}
    route = carry_route(item, start, start, goal, obstacles, 0.01)
    assert route["direct_mm"] < 0 < route["gap_mm"]
    assert [p[2] for p in route["via"]] == pytest.approx([0.87, 0.87])
    assert not carry_route(item, start, start, goal, {"far": far}, 0.01)["via"]
    # Conservative endpoint overlap is still visible after rerouting.
    goal[0] = 0.112
    route = carry_route(item, start, start, goal, obstacles, 0.01)
    assert route["direct_mm"] < route["gap_mm"] < 0 < route["crossing_mm"]


def loaded():
    arms = _Arms()
    driver = arms.driver()
    assert driver.goto("right", (0.24, -0.13, 0.815), pitch=90, yaw=65).ok
    arms.grip_floor = 0.35
    assert driver.gripper("right", 0).holding

    def propose(arm, goal, margin, hit):
        start = driver.grasp_pose(arm)[:3, 3]
        via = [[*p[:2], 0.88] for p in (start, goal)]
        return {
            "via": via,
            "direct_mm": -30.0,
            "gap_mm": 10.0,
            "stale": True,
            "sources": {"2": 1},
        }

    driver.carry_route = propose
    return arms, driver


def test_dry_run_and_execution_use_identical_waypoints():
    arms, driver = loaded()
    goal = (0.045, -0.12, 0.815)
    before = arms.seq
    preview = driver.goto("right", goal, dry_run=True)
    assert arms.seq == before
    assert preview.path == "overflight" and preview.clearance_stale
    move = driver.goto("right", goal)
    assert move.reached and move.path == preview.path and move.route == preview.route
    assert move.target == goal


@pytest.mark.parametrize(
    "options",
    [
        {"path": "line"},
        {"path": "swing"},
        {"contact": True},
        {"grip": 1},
        {"yaw": 80},
        {"by": (0, 0, 0.02)},
    ],
)
def test_explicit_motion_bypasses_planner(options):
    _arms, driver = loaded()
    driver.carry_route = lambda *_: pytest.fail("overrode explicit motion")
    goal = None if "by" in options else (0.045, -0.12, 0.815)
    assert driver.goto("right", goal, dry_run=True, **options).route is None


def test_unreachable_candidate_keeps_original_plan():
    arms, driver = loaded()
    before = arms.seq
    propose = driver.carry_route
    driver.carry_route = lambda *args: dict(propose(*args), via=[[0.24, -0.13, 4.0]])
    preview = driver.goto("right", (0.045, -0.12, 0.815), dry_run=True)
    assert preview.path == "line" and preview.clearance == -30.0
    assert not preview.route["via"] and arms.seq == before


def test_tight_budget_keeps_native_path(monkeypatch):
    arms, driver = loaded()
    before = arms.seq
    monkeypatch.setattr(driver, "steps_left", lambda: 1)
    preview = driver.goto("right", (0.045, -0.12, 0.815), dry_run=True)
    assert preview.path == "line" and preview.route["via"] == []
    assert arms.seq == before


def test_broken_geometry_never_retries_a_motion():
    arms, driver = loaded()

    def broken(*args):
        raise ValueError("incomplete measurement")

    driver.carry_route = broken
    before = arms.seq
    move = driver.goto("right", (0.045, -0.12, 0.815))
    assert move.reached and move.path == "line" and move.route is None
    assert arms.seq - before == move.steps
    assert any("unavailable" in note for note in move.notes)
