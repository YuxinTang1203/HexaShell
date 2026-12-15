"""Same-cell checks through the native sandbox, Driver, and a simulated obstruction."""

from types import SimpleNamespace

import fakes
import pytest
from test_r4_motion import _rest
from test_research_episode import run  # noqa: F401
from test_stops import _above_a_floor
from test_vision import scene_and_table  # noqa: F401

from hexashell.kernel.host import CallFailed
from hexashell.research.guard import ActionGuard
from hexashell.research.integration import _summary
from hexashell.robot.host import MotionFailed, RobotHost
from hexashell.world import TABLE_Z


def test_caught_blocked_cannot_close_until_repositioned(run, scene_and_table):  # noqa: F811
    _, table = scene_and_table
    arms, _ = _above_a_floor()
    table.q, table.grip = arms.q, arms.grip

    def apply(action):
        arms.act(action)
        table.step += 1

    table.apply = apply
    out, _, events, _ = run(
        [
            [
                fakes.python_call("""
o = robot.measure('red block')
robot.focus(o, arm='left')
try:
    robot.goto('left', by=(0,0,-.19))
except Blocked as exc:
    assert "BLOCKED" in str(exc)
else:
    raise AssertionError("expected native halt")
blocked_step = robot.state().step
try:
    robot.gripper('left', 'close')
except Blocked as exc:
    assert 'close refused' in str(exc)
else:
    raise AssertionError("close ran after blocked approach")
assert robot.state().step == blocked_step
""")
            ],
            [
                fakes.python_call("""
assert robot.goto('left', by=(0,0,.04), grip='close', dry_run=True).dry_run
assert robot.state().step == blocked_step
robot.wait(1)
robot.gripper('right', 'close')
robot.gripper('left', 'open')
try:
    robot.goto('left', by=(0,0,.04), grip=0)
except Blocked as exc:
    assert 'close refused' in str(exc)
else:
    raise AssertionError("close on the way was allowed")
assert robot.goto('left', by=(0,0,.04)).ok
assert robot.gripper('left', 'close').holding is False
""")
            ],
            [fakes.finish_call()],
        ],
        profile="adaptive",
        pos_budget_fraction=0,
    )
    report = out["research"]["adaptive"]["guard"]
    assert report == {"arrivals": 2, "severe_descents": 1, "refused_closes": 2, "corrections": 1}
    rows = [e for e in events if e["kind"] == "adaptive_arrival"]
    first = rows[0]
    assert first["arm"] == "left" and first["blocked"] and first["close_blocked"]
    assert first["offset_mm"][2] > 25 and first["err_deg"] >= 0
    assert first["prior_measurement"]["step"] == 0 and not first["prior_measurement"]["provisional"]
    assert not rows[1]["close_blocked"]
    routes = [e for e in events if e["kind"] == "adaptive_route"]
    assert routes[1]["arrival"]["left"]["close_blocked"]
    assert [e["action"] for e in events if e["kind"] == "adaptive_guard"] == [
        "refused_close",
        "refused_close",
        "repositioned",
    ]


def test_halted_pair_uses_individual_receipts_and_veto_is_atomic():
    arms, driver = _above_a_floor()
    host = SimpleNamespace(driver=driver, two_hands=True, _solids=list, snap=driver.now)
    guard = ActionGuard(host, lambda _: None)
    right = {"xyz": (0.25, -0.15, TABLE_Z + 0.20), "pitch": 90, "yaw": 0, "roll": 0}
    assert driver.goto("right", **right).ok
    with pytest.raises(MotionFailed) as failure:
        RobotHost._both(host, left={"by": (0, 0, -0.19)}, right={"by": (0, 0.01, 0)})
    summary = _summary(failure.value.result, arrival=True)
    guard.after({"name": "both", "summary": summary, "stateful": True}, arms.seq)
    arrivals = guard.context()
    assert arrivals["left"]["close_blocked"] and not arrivals["right"]["close_blocked"]
    for grip in (" CLOSE ", "shut", "closed", 0.05):
        with pytest.raises(CallFailed, match="left close refused"):
            guard.before("both", {"left": {"grip": grip}, "right": {"by": (0, 0, -0.01)}})
    guard.before("both", {"right": {"grip": "close"}, "left": {"grip": 0.4}})
    guard.before("gripper", {"arm": "left", "opening": "invalid"})
    assert guard.report()["refused_closes"] == 4


@pytest.mark.parametrize("below,contact", [(0.014, False), (0.05, True)])
def test_mild_or_intentional_contact_preserves_native_recovery(below, contact):
    arms, driver, move, error = _rest(below, contact=contact)
    assert error is None and move.blocked
    guard = ActionGuard(SimpleNamespace(driver=driver), lambda _: None)
    guard.after({"name": "goto", "summary": _summary(move, arrival=True), "stateful": True}, arms.seq)
    assert not guard.context()["left"]["close_blocked"]
    guard.before("gripper", {"arm": "left", "opening": "close"})
    # The native one-time refusal for modest obstructions is still available.
    if not contact:
        assert driver.gripper("left", "close").refused
    assert not driver.gripper("left", "close").refused


def test_half_turn_keeps_same_jaw_axis_and_nearby_retry_stays_blocked():
    host = SimpleNamespace(driver=SimpleNamespace(short={"left": 30}))
    guard = ActionGuard(host, lambda _: None)
    target = {"id": 5, "step": 0, "current_at_measurement": True, "grip_yaw": 0, "center_xyz": (0, 0, 0.8)}
    guard.after({"name": "measure", "summary": target, "stateful": False}, 0)
    move = {
        "arm": "left",
        "target": (0, 0, 0.8),
        "at": (0, 0, 0.83),
        "angles": (90, 0, 0),
        "err_deg": 0,
        "blocked": True,
        "reached": False,
        "dropped": False,
        "lag_mm": 30,
    }
    record = {"name": "goto", "summary": move, "stateful": True}
    guard.after(record, 1)
    host.driver.short["left"] = None
    move.update(angles=(90, 180, 0), blocked=False, reached=True, at=(0.001, 0, 0.83), lag_mm=0)
    guard.after(record, 2, focus={"instance_id": 5, "provisional": True})
    arrival = guard.context()["left"]
    assert arrival["close_blocked"] and arrival["obstruction_step"] == 1
    assert arrival["prior_measurement"]["axis_delta_deg"] == 0
    assert arrival["prior_measurement"]["from_center_mm"] == [1.0, 0.0, 30.0]
    move.update(angles=(90, 165, 0))
    guard.after(record, 3)
    assert not guard.context()["left"]["close_blocked"]
