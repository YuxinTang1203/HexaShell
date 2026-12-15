"""Adaptive reply planning stays advisory and subordinate to recovery."""

import json

import fakes
import pytest
from test_research_episode import run  # noqa: F401
from test_vision import scene_and_table  # noqa: F401

from hexashell.research.integration import _reply_budget


@pytest.mark.parametrize("profile,turns,requests", [("adaptive", 8, 3), ("adaptive_no_pos", 3, 8)])
def test_reply_bound_tracks_tighter_limit_without_moving(run, profile, turns, requests):  # noqa: F811
    result, _, events, _ = run(
        [[fakes.python_call("o = robot.measure('red block')")], [fakes.finish_call()]],
        profile=profile,
        pos_budget_fraction=0,
        max_turns=turns,
        paired_request_limit=requests,
    )
    budgets = [
        json.loads(e["context"].splitlines()[1])["reply_budget"]
        for e in events
        if e["kind"] == "research_context"
    ]
    assert [b["max_replies_including_this_one"] for b in budgets] == [3, 2]
    assert "latest returned Thing" in budgets[0]["planning"]
    assert result["step"] == 0


def test_held_hint_respects_verification_and_shared_request_budget():
    data = dict(next=dict(mode="verify", reason="verify_displacement"), held_pose={"right": {}})
    state = {"adaptive": data}
    assert "planning" not in _reply_budget(state, 5)
    state["requests_left_including_this_reply_and_reviews"] = 2
    budget = _reply_budget(state, 5)
    assert budget["max_replies_including_this_one"] == 2
    assert "If unclear, keep the grip" in budget["planning"]
    assert "confirming arrival and support" in budget["planning"]
    for key in ("release_check", "execution_feedback"):
        assert "planning" not in _reply_budget(dict(state, **{key: True}), 5)
    data["object"] = {"status": "missing"}
    assert "planning" not in _reply_budget(state, 5)
    del data["object"]
    data["execution_checks"] = ["gate"]
    assert "planning" not in _reply_budget(state, 5)
    del data["execution_checks"]
    data["next"]["check"] = {"kind": "look"}
    assert "planning" not in _reply_budget(state, 5)


@pytest.mark.parametrize("reason", ["identity", "dropped", "lift_mismatch", "release", "placement_check"])
def test_no_batching_on_unresolved_evidence(reason):
    data = dict(next=dict(mode="verify", reason=reason), held_pose={"right": {}})
    assert _reply_budget({"adaptive": data}, 1) == {"max_replies_including_this_one": 1}
