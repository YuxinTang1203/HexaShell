# Copyright 2026 PyRUA-Lean Contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted for HexaShell from PyRUA-Lean PoS and composition tests.
"""Offline transactional, evidence, scheduling and completion tests."""

import copy
import json

import pytest

from hexashell.research.pos import Pos
from hexashell.runtime.episode import TOOLS


class Script:
    """Supply raw model responses through the same callback as the gateway."""

    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def __call__(self, **request):
        self.calls.append(copy.deepcopy(request))
        return copy.deepcopy(next(self.responses))


def candidate(ref="obs-0-image-0"):
    return {
        "world": {
            "entities": [{"id": "block", "name": "red block", "evidence": [ref]}],
            "states": [
                {
                    "id": "position",
                    "entity": "block",
                    "property": "position",
                    "value": "on table",
                    "evidence": [ref],
                    "confidence": 0.8,
                    "status": "current",
                }
            ],
            "relations": [],
        },
        "epistemic": [],
        "achievement": [{"id": "pick", "target": "Lift block", "entities": ["block"]}],
        "active_gap": {"type": "achievement", "id": "pick"},
    }


def audit(accepted=True, completion=None):
    out = {
        "accepted": accepted,
        "issues": [] if accepted else ["Unsupported."],
        "progress": False,
        "progress_reason": "Necessary observation",
        "directive": {
            "goal_id": "pick",
            "mode": "act",
            "next_step": "Pick the block",
            "decision_critical_missing": None,
            "why_change": "Position available",
        },
    }
    if completion is not None:
        out["completion"] = completion
    return out


def final_review(ref, resolved=("pick",)):
    return audit(
        completion={
            "status": "satisfied",
            "reason": "Outcome visible",
            "evidence": [ref],
            "resolved_gaps": {"epistemic": [], "achievement": list(resolved)},
        }
    )


@pytest.fixture
def pos():
    return Pos("Pick and place", {"head": b"initial"}, lambda row: json.dumps(row))


def test_schema_repair_and_independent_audit(pos):
    bad = candidate()
    del bad["world"]["entities"][0]["evidence"]
    bad["world"]["epistemic"] = []
    script = Script(bad, candidate(), audit())
    result = pos.before_request(script)
    assert "POS_CONTEXT" in result and "TASK_PROGRESS_DIRECTIVE" in result
    assert [c["role"] for c in script.calls] == ["pos_belief", "pos_repair", "pos_sentinel"]
    assert all(c["images"] == [("obs-0-image-0", b"initial")] for c in script.calls)
    repair = script.calls[1]["payload"]
    assert repair["rejected_candidate"] == bad and len(repair["repair_issues"]) == 2
    assert pos.revision == 1 and pos.last_status == "committed"
    assert not pos.pending and pos.before_request(script) == ""
    assert pos.response_schema("pos_belief") == pos.response_schema("pos_repair")
    assert "directive" in pos.response_schema("pos_sentinel")["required"]
    assert pos.runtime_context().startswith("COMPOSITE_HANDOFF")
    assert pos.decision_context()["directive"]["mode"] == "act"


@pytest.mark.parametrize("bad", [{"invalid_state_report": "no JSON"}, {}, {"accepted": 1}, audit(False), None])
def test_audit_rejection_and_timeout_keep_pending(pos, bad):
    expected = list(pos.pending)
    pos.before_request(Script(candidate(), bad, None))
    assert not pos.revision and pos.pending == expected
    assert pos.belief["achievement"][0]["id"] == "a-root"
    pos.before_request(Script(candidate(), audit()))
    assert pos.revision == 1 and not pos.pending


def test_public_feedback_invalidation_and_context(pos):
    pos.before_request(Script(candidate(), audit()))
    pos.begin_cell(
        {"goal": "fake", "phase": "transport", "expected": 42, "previous_outcome": "observed_complete"}
    )
    assert pos.current_step["goal"] == "pick"
    assert pos.current_step["previous_outcome"] == "unknown"
    result = pos.after_cell(
        "gripper",
        [
            {
                "name": "gripper",
                "kwargs": {"opening": "close"},
                "stateful": True,
                "summary": {"holding": False, "steps_used": 2, "reward": 5, "success": True},
            }
        ],
    )
    assert "goal_rebound_to_audited_target" in result
    assert "empty_grasp" in result
    handoff = pos.decision_context()
    assert handoff["current_motion_epoch"] == 1 and handoff["directive"] is None
    assert handoff["historical_directive"]["mode"] == "act"
    assert not handoff["belief_updated_for_latest_feedback"]
    assert handoff["last_failure_source_sequence"] == 1
    assert pos.belief["world"]["states"][0]["status"] == "uncertain"
    assert "reward" not in pos.evidence["obs-1"]["text"]
    script = Script(candidate(), None)
    pos.before_request(script)
    assert pos.revision == 1
    assert "temporally eligible" in str(script.calls[1]["payload"]["repair_issues"])
    assert pos.pending == ["obs-1"]


def test_initial_image_does_not_refresh_on_dry_run(pos):
    pos.before_request(Script(candidate(), audit()))
    pos.begin_cell()
    pos.after_cell(
        "no solution",
        [
            {
                "name": "goto",
                "kwargs": {"dry_run": True},
                "stateful": True,
                "summary": {"reached": False, "steps_used": 0},
            }
        ],
    )
    assert pos.motion_epoch == 0 and pos.last_failure["type"] == "unreachable_or_path"
    pos.begin_cell({"previous_outcome": "observed_complete"})
    assert pos.current_step["previous_outcome"] == "uncertain"


def test_visual_links_and_motion_order(pos):
    pos.begin_cell()
    images = [
        ("head", b"before", {"call": 0, "current_camera_pixels": True}),
        ("head", b"after", {"call": 2, "current_camera_pixels": True}),
        ("zoom", b"crop", {"call": 2, "current_camera_pixels": False, "current_at_delivery": True}),
        ("unknown", b"other", {}),
    ]
    pos.after_cell(
        "test",
        [{"name": "look"}, {"name": "goto", "stateful": True}, {"name": "look"}],
        images=images,
        visual={
            "routed_perception": {"binding_id": "target"},
            "visual_geometry_context": [{"image_id": "plane"}],
        },
    )
    ids = [f"obs-1-image-{i}" for i in range(4)]
    assert [pos.evidence[r]["current_eligible"] for r in ids] == [False, True, False, False]
    assert pos.delivered_image_calls == {2}
    pos.begin_cell({"previous_outcome": "observed_complete"})
    assert pos.current_step["evidence_calls"] == [2]
    script = Script(candidate(ids[1]), audit())
    pos.before_request(script)
    assert pos.revision == 1
    for c in script.calls:
        packet = c["payload"]["openvl_pos_handoff"]["recent_packets"][-1]
        assert packet["current_image_evidence_ids"] == [ids[1]]
        assert packet["calibration_image_ids"] == ["plane"]
    pos.after_cell("motion", [{"name": "goto", "stateful": True}])
    assert pos.visual_handoff()["recent_packets"][-1]["current_image_evidence_ids"] == []
    assert not pos.delivered_image_calls


def test_native_tool_schema_without_openvl():
    pos = Pos("test", {}, lambda _: None, visual=False)
    original = copy.deepcopy(TOOLS)
    tools = {s["function"]["name"]: s["function"]["parameters"] for s in pos.tools(TOOLS)}
    assert TOOLS == original and tools["python"]["required"] == ["code"]
    assert "step" in tools["python"]["properties"]
    assert "success" in tools["finish"]["properties"]["status"]["enum"]
    assert "openvl_pos_handoff" not in pos.decision_context()
    pos.begin_cell("bad annotation")
    assert "invalid_metadata_object" in pos.after_cell("bad code", [], error="ValueError")
    assert pos.last_failure["type"] == "code_or_protocol"


def test_direct_openvl_tool_and_failed_update(pos):
    pos.after_cell(
        "two objects",
        [],
        images=[("overlaid", b"annotated", {"current_camera_pixels": False})],
        visual={"binding_ids": ["obj"], "candidates": [1, 2]},
        tool_name="grounding",
    )
    row = json.loads(pos.evidence["obs-1"]["text"])
    assert row["tool"] == "grounding" and row["openvl_evidence"]["delivered_visual_results"]["binding_ids"] == [
        "obj"
    ]
    pos.before_request(Script(None))
    assert pos.last_status == "update_unavailable"
    assert "obs-1-image-0" in pos.pending


def test_completion_after_prior_audit_resends_original_pixels(pos):
    pos.after_cell(
        "look",
        [{"name": "goto", "stateful": True}, {"name": "look"}],
        [("head", b"after", {"call": 1, "current_at_delivery": True})],
    )
    ref = "obs-1-image-0"
    pos.before_request(Script(candidate(ref), audit()))
    assert not pos.pending
    assert not pos.request_finish({"status": "success", "summary": "Done"})
    assert "completion" in pos.response_schema("pos_sentinel")["required"]
    script = Script(candidate(ref), final_review(ref))
    pos.before_request(script)
    assert script.calls[1]["images"] == [(ref, b"after")]
    assert pos.approved and not pos.finish_requested and pos.belief["active_gap"] is None
    assert pos.last_completion["status"] == "satisfied"
    pos.after_cell("motion", [{"name": "goto", "stateful": True}])
    assert not pos.approved


@pytest.mark.parametrize(
    "ref,resolution",
    [
        ("obs-0-image-0", ("pick",)),
        ("invented", ("pick",)),
        ("obs-1-image-0", ()),
        ("obs-1-image-0", ("pick", "pick")),
    ],
)
def test_only_current_pixels_and_explicit_resolution_allow_completion(pos, ref, resolution):
    pos.after_cell(
        "look",
        [{"name": "goto", "stateful": True}, {"name": "look"}],
        [("head", b"after", {"call": 1, "current_at_delivery": True})],
    )
    assert not pos.request_finish({"status": "success", "summary": "Done"})
    pos.before_request(Script(candidate("obs-1-image-0"), final_review(ref, resolution), None))
    assert not pos.approved and pos.last_completion["status"] == "unknown"
    assert pos.directive["mode"] == "observe"


def test_schedule_reserves_final_chain_and_refuses_overdraft(pos):
    limits = {"spent": 0, "remaining": 480, "total": 480, "auxiliary": 96, "round_limit": 48, "minimum": 32}
    plan = pos.maintenance_plan(**limits)
    assert plan["due"] and plan["trigger"] == "initial" and plan["reserve_s"] == 32
    pos.before_request(Script(candidate(), audit()))
    pos.after_cell("look", [])
    assert not pos.maintenance_plan(**limits)["due"]
    for _ in range(7):
        pos.after_cell("no progress", [])
    stale = pos.maintenance_plan(**dict(limits, spent=64))
    assert stale["due"] and stale["trigger"] == "stale_state_reserved_chain"
    assert not pos.request_finish({"status": "success", "summary": "done"})
    assert not pos.maintenance_plan(**dict(limits, spent=96))["due"]
    pos.cancel_finish()
    assert not pos.approved and not pos.finish_requested
    for status in ("no_budget", "failure", "stuck", "keep_partial"):
        assert pos.request_finish({"status": status, "summary": "cannot proceed"})
    for args in ({}, {"status": "fake"}, {"summary": "done"}, {"status": "success"}):
        with pytest.raises(ValueError):
            pos.request_finish(args)


def test_static_trapping_after_repeated_no_progress(pos):
    pos.before_request(Script(candidate(), audit()))
    for _ in range(4):
        pos.begin_cell()
        pos.after_cell("observation", [])
        pos.before_request(Script(candidate(), audit()))
    assert pos.health["trapped"] and pos.recovery["pattern"] == "static"
    assert pos.recovery["target"]["id"] == "pick" and pos.recovery["gap_type"] == "achievement"


def test_retirement_removes_source_and_invalidates_prior_claim():
    pos = Pos("task", {"head": b"image"}, lambda _: None, options={"max_evidence": 2})
    pos.before_request(Script(candidate(), audit()))
    pos.after_cell("one", [])
    pos.after_cell("two", [])
    assert "obs-0-image-0" not in pos.image_bytes
    row = pos.belief["world"]["states"][0]
    assert not row["evidence"] and row["status"] == "uncertain"


@pytest.mark.parametrize(
    "tool,detail,error,expected",
    [
        ("both", {"left": {"reached": True}, "right": {"reached": False}}, None, "motion_shortfall"),
        ("goto", {}, "Dropped: lost object", "dropped"),
        ("goto", {}, "Blocked: terminated early", "contact_or_motion_shortfall"),
        ("goto", {}, "NotExecuted: no path", "unreachable_or_path"),
        ("home", {"dropped": True}, None, "dropped"),
    ],
)
def test_motion_feedback_for_native_cell_stops(pos, tool, detail, error, expected):
    pos.begin_cell()
    pos.after_cell(
        "feedback",
        [
            {
                "name": tool,
                "stateful": not str(error).startswith("NotExecuted"),
                "error": error,
                "summary": detail,
            }
        ],
    )
    assert pos.last_failure["type"] == expected
    assert pos.latest_feedback["recovery_guidance"]


def test_lagging_camera_is_not_outcome_evidence(pos):
    pos.after_cell(
        "image",
        [{"name": "look"}],
        [("head", b"lag", {"call": 0, "pictures_behind": 1, "current_at_delivery": True})],
    )
    assert not pos.evidence["obs-1-image-0"]["current_eligible"]
    assert not pos.delivered_image_calls


def test_review_caveat_retained_on_subsequent_gateway_error(pos):
    reviewed = audit()
    reviewed["issues"] = ["Height is conditional on a plane assumption."]
    pos.before_request(Script(candidate(), reviewed))
    pos.after_cell("look", [])
    script = Script(candidate(), None)
    pos.before_request(script)
    assert pos.revision == 1 and "plane assumption" in json.dumps(script.calls[0]["payload"])
    snapshot = pos.decision_context()
    assert snapshot["maintenance_feedback"]["status"] == "audit_unavailable"
    assert snapshot["last_committed_review"]["issues"] == reviewed["issues"]
    snapshot["last_committed_review"]["issues"].clear()
    assert pos.decision_context()["last_committed_review"]["issues"]
