"""Public PoS imports and the handoff across a paired stop and a later motion."""

import json

from hexashell.research.pos import Pos, ProgressLite, PublicCall


def _view(pos):
    return json.loads(pos.runtime_context().removeprefix("COMPOSITE_HANDOFF\n"))


def test_adaptive_review_preserves_both_arm_reports_without_replaying_pose():
    pos = Pos("Lift the block", {}, lambda _: None, adaptive=True)
    pos.effect_review = True
    assert isinstance(pos, ProgressLite)

    summary = {
        "left": {"dropped": True, "halt": "Dropped", "target": [1, 2, 3]},
        "right": {"holding": True, "goal": 0, "opening": 0.4},
        "steps_used": 4,
    }
    pos.begin_cell()
    pos.after_cell("", [{"name": "both", "stateful": True, "summary": summary, "error": "Dropped: stop"}])
    assert isinstance(pos.records[0], PublicCall)
    assert pos.schedule.manipulation_started
    assert pos.important_event
    (action,) = _view(pos)["latest_motion"]["action_outcomes"]
    assert action["feedback"] == {**summary, "left": {"dropped": True, "halt": "Dropped"}}
    assert pos.recent_actions[-1]["action_outcomes"][0]["feedback"] == summary

    pos.begin_cell()
    pos.after_cell("", [{"name": "goto", "stateful": True, "summary": {"steps_used": 1}}])
    view = _view(pos)
    previous = view["historical_gripper_report"]
    assert previous["feedback"] == action["feedback"]
    assert previous["motion_epoch"] < view["latest_motion"]["motion_epoch"]


def test_paired_motion_without_grips_does_not_trigger_gripper_review():
    pos = Pos("Lift the block", {}, lambda _: None)
    pos.begin_cell()
    pos.after_cell(
        "",
        [
            {
                "name": "both",
                "stateful": True,
                "summary": {"left": {"reached": True}, "right": {"reached": True}, "steps_used": 4},
            }
        ],
    )
    assert not pos.important_event
    assert not pos.schedule.manipulation_started
    assert pos.last_gripper is None
