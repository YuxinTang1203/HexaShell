"""Native refusals retain one optional endpoint to preview from the current pose."""

from types import SimpleNamespace

import pytest
from test_motion import _Arms
from test_r4_motion import _holding_left

from hexashell.kernel.host import CallFailed
from hexashell.robot.host import RobotHost
from hexashell.world import TABLE_Z


def test_not_executed_keeps_native_text_and_one_dry_run_without_gripping():
    arms = _Arms()
    driver = arms.driver()
    host = RobotHost(SimpleNamespace(over=False), driver.now)
    host.driver = driver
    point = (-0.45, -0.25, TABLE_Z + 0.15)
    args = dict(pitch=0, yaw=-90, roll=0, path="line", gentle=True, grip="close", contact=True)
    with pytest.raises(CallFailed) as failure:
        host.dispatch("goto", ("left", point), args)
    error = failure.value
    move = error.result
    assert error.kind == "NotExecuted" and error.text == str(move) == str(error)
    assert not move.moved and not move.dry_run and move.steps == 0
    assert move.alternatives == ["yaw 0 at the same point and pitch"]
    assert move.alternative_preview == dict(arm="left", xyz=point, pitch=0, yaw=0, roll=0,
                                            path="line", gentle=True, dry_run=True)
    checked = host.dispatch("goto", (), move.alternative_preview)
    assert checked.ok and checked.dry_run and not checked.moved and checked.alternative_preview is None
    assert arms.seq == driver.actions == 0 and not driver.squeezing("left")


def test_carrying_preserves_target_angles_and_only_adjusts_height():
    driver = _holding_left()
    before = driver.actions
    move = driver.goto("left", (-0.30, -0.10, TABLE_Z + 0.25), pitch=90, yaw=0, roll=0, grip="open")
    preview = move.alternative_preview
    assert not move.moved and preview["dry_run"] and "grip" not in preview
    assert preview["arm"] == "left" and preview["xyz"][:2] == move.target[:2]
    assert driver.grasp_pose("left")[2, 3] < preview["xyz"][2] < move.target[2]
    assert (preview["pitch"], preview["yaw"], preview["roll"]) == move.target_angles
    checked = driver.goto(**preview)
    assert checked.dry_run and not checked.moved and "tilts what it holds" in str(checked)
    assert driver.actions == before and driver.carrying("left")


@pytest.mark.parametrize("x", [0.20, 0.30])
def test_carrying_never_turns_a_tilt_or_handover_into_preview(x):
    driver = _holding_left()
    move = driver.goto("left", (x, -0.10, TABLE_Z + 0.15), pitch=90, yaw=0, roll=0, dry_run=True)
    assert move.dry_run and not move.reached and move.alternatives
    assert move.alternative_preview is None


def test_path_only_refusal_never_promotes_a_swing():
    move = _Arms().driver().goto("left", (-0.05, 0.0, TABLE_Z + 0.05), pitch=90, yaw=0, roll=0)
    assert "path='swing'" in str(move) and not move.moved and move.alternative_preview is None
