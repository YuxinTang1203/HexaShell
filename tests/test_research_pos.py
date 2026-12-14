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


def handoff(pos):
    return json.loads(pos.runtime_context().split("\n", 1)[1])


def test_executor_tracks_source_bound_measurements_without_rewriting_belief(pos):
    pos.before_request(Script(candidate(), audit()))
    prior = copy.deepcopy(pos.belief)
    report = {
        "name": "openvl_locate_candidate",
        "summary": {
            "id": 1,
            "found": True,
            "center_xyz": [0, 0, 0.8],
            "size": [0.04, 0.03, 0.02],
            "warning": "one camera",
        },
    }
    link = {
        "measurement_id": "measure_10",
        "instance_id": 1,
        "candidate_number": 2,
        "binding_id": "red",
        "source_image_id": "frame_7",
        "current_eligible": True,
        "found": True,
    }
    pos.after_cell("selected", [report], visual={"measurement_evidence": [link]})
    view = handoff(pos)
    assert view["latest_measurement"]["current_eligible"]
    assert view["latest_measurement"]["warning"] == "one camera"
    assert view["openvl_pos_handoff"]["recent_packets"][0]["measurement_evidence"] == [link]
    assert not pos.delivered_image_calls and pos.belief == prior
    # A second measurement at the same simulation step supersedes the first.
    second = dict(link, measurement_id="measure_11", selection="mask")
    pos.after_cell("remeasured", [report], visual={"measurement_evidence": [second]})
    for _ in range(5):
        pos.after_cell("bad code", [], visual={"error": "TypeError"}, error="TypeError")
    packets = pos.visual_handoff()["recent_packets"]
    assert [p["measurement_evidence"][0]["current_eligible"] for p in packets] == [False, True]
    assert link["current_eligible"] and "obs-1" in pos.evidence
    pos.after_cell("move", [{"name": "goto", "stateful": True, "summary": {"reached": True, "steps_used": 1}}])
    view = handoff(pos)
    assert "historical_directive" not in view and "directive" not in view
    assert "unfinished_goals" not in view and view["latest_motion"]["evidence_id"] == "obs-8"
    assert not view["latest_measurement"]["current_eligible"] and "center_xyz" not in view["latest_measurement"]
    assert all(
        not p["measurement_evidence"][0]["current_eligible"] for p in pos.visual_handoff()["recent_packets"]
    )
    assert not view["openvl_pos_handoff"]["recent_packets"]


def test_measurement_freshness_obeys_call_order_and_new_failures(pos):
    measure = {"name": "measure", "summary": {"id": 3, "found": True, "center_xyz": [0, 0, 0.8]}}
    move = {"name": "goto", "stateful": True, "summary": {"steps_used": 1, "reached": True}}
    pos.after_cell("before", [measure, move])
    assert not handoff(pos)["latest_measurement"]["current_eligible"]
    pos.after_cell("after", [move, measure])
    assert handoff(pos)["latest_measurement"]["current_eligible"]
    pos.after_cell("lost", [{"name": "measure", "summary": {"found": False}}])
    latest = handoff(pos)["latest_measurement"]
    assert not latest["found"] and "center_xyz" not in latest


def test_preserves_grip_report_as_historical_after_transport(pos):
    grip = {
        "name": "gripper",
        "stateful": True,
        "kwargs": {"opening": "close"},
        "summary": {"holding": True, "steps_used": 2},
    }
    pos.after_cell("close", [grip])
    pos.after_cell("lift", [{"name": "goto", "stateful": True, "summary": {"steps_used": 1, "reached": True}}])
    pos.after_cell("inspect", [{"name": "look"}])
    view = handoff(pos)
    assert view["historical_gripper_report"]["feedback"]["holding"]
    assert view["latest_motion"]["action_outcomes"][0]["tool"] == "goto"
    assert view["latest_motion"]["motion_epoch"] > view["historical_gripper_report"]["motion_epoch"]
    assert not pos.approved


def test_repeated_reviewer_annotations_deduplicated_only_in_projection(pos):
    review = audit()
    review["issues"] = ["Height depends on the assumed plane."]
    pos.before_request(Script(candidate(), review))
    for i in range(5):
        pos.after_cell(f"actual feedback {i}", [])
    raw = copy.deepcopy(pos.evidence)
    script = Script(None)
    pos.before_request(script)
    pending = script.calls[0]["payload"]["new_evidence"]
    assert pos.evidence == raw
    assert json.dumps(pending).count(review["issues"][0]) == 1
    assert "same_review_as" in pending[-1]["text"]
    assert all(f"actual feedback {i}" in item["text"] for i, item in enumerate(pending))


def test_native_remeasurement_invalidates_binding_even_without_a_new_source(pos):
    reading = {"id": 5, "found": True, "center_xyz": [0, 0, 0.8]}
    link = {"instance_id": 5, "found": True, "current_eligible": True}
    pos.after_cell("selected", [{"name": "openvl_locate_candidate", "summary": reading}],
                   visual={"measurement_evidence": [link]})
    pos.after_cell("renewed", [{"name": "measure", "summary": reading}])
    view = handoff(pos)
    packet, = view["openvl_pos_handoff"]["recent_packets"]
    assert not packet["measurement_evidence"][0]["current_eligible"]
    assert view["latest_measurement"]["current_eligible"]
    pos.after_cell("lagged", [{"name": "measure", "summary": dict(reading, current_at_measurement=False)}])
    view = handoff(pos)
    assert not view["latest_measurement"]["current_eligible"]
    assert "center_xyz" not in view["latest_measurement"]


def test_adaptive_retries_only_malformed_review_and_preserves_independence(pos):
    pos.adaptive = True
    script = Script(candidate(), {"invalid_state_report": "bad format"}, audit())
    pos.before_request(script)
    assert [c["role"] for c in script.calls] == ["pos_belief", "pos_sentinel", "pos_sentinel"]
    assert script.calls[1]["payload"]["candidate"] == script.calls[2]["payload"]["candidate"]
    assert pos.revision == 1
    pos.after_cell("another action", [])
    script = Script(candidate(), audit(False), candidate(), audit(False))
    pos.before_request(script)
    assert [c["role"] for c in script.calls] == ["pos_belief", "pos_sentinel", "pos_repair", "pos_sentinel"]
    assert pos.revision == 1 and pos.pending


@pytest.mark.parametrize("operation", ["openvl_locate_candidate", "openvl_visual_project", "gaph_fast", "gaph_agp"])
def test_native_geometry_not_completion_proof(pos, operation):
    pos.after_cell("estimated pose", [{"name": operation, "summary": {"center_xyz": [1, 2, 3]}}])
    pos.request_finish({"status": "success", "summary": "done"})
    script = Script(candidate(), final_review("obs-0-image-0"))
    pos.before_request(script)
    for request in script.calls:
        evidence = next(item for item in request["payload"]["new_evidence"] if item["id"] == "obs-1")
        assert "estimated pose" not in evidence["text"] and "center_xyz" not in evidence["text"]
        assert "completion_scope" in evidence


def test_nested_world_keeps_all_fields_and_still_needs_audit(pos):
    from hexashell.research.maintenance import unpack_world

    data = candidate()
    inner = {**data["world"], **{k: v for k, v in data.items() if k != "world"}}
    raw = {"world": inner}
    assert unpack_world(raw) == data and list(raw) == ["world"]
    for wrong in ({"world": {**inner, "extra": 1}}, {**raw, "active_gap": None}, {"world": {}}):
        assert unpack_world(wrong) is wrong
    invalid = copy.deepcopy(raw)
    invalid["world"]["states"][0]["evidence"] = ["missing-obs"]
    pos.adaptive = True
    pos.before_request(Script(unpack_world(invalid), None))
    assert pos.revision == 0 and pos.pending
    pos.before_request(Script(unpack_world(raw), audit(False), None))
    assert pos.revision == 0 and pos.pending
    pos.before_request(Script(unpack_world(raw), audit()))
    assert pos.revision == 1 and not pos.pending


def test_adaptive_tracks_unreviewed_evidence_and_intent_without_accepting_claims(pos):
    pos.adaptive = True
    seed = copy.deepcopy(pos.belief)
    first = pos.executor_state()["decision"]
    assert first["reviewed_through"] is None and first["goal"]["id"] == "task-root"
    assert first["unreviewed_images"] == ["obs-0-image-0"]
    pos.begin_cell({"phase": "observe", "missing": "Which side is clear?", "expected": "Right side clear"})
    pos.after_cell("measured", [{"name": "measure", "summary": {"id": 4, "found": True}}])
    decision = pos.executor_state()["decision"]
    assert decision["executor_intent"]["missing"] == "Which side is clear?"
    assert decision["latest_result"] == decision["unreviewed_measurement"] == "obs-1"
    assert pos.belief == seed and not pos.approved
    pos.after_cell("motion", [{"name": "goto", "stateful": True, "summary": {"reached": True}}])
    decision = pos.executor_state()["decision"]
    assert decision["unreviewed_images"] == [] and decision["unreviewed_motion"] == "obs-2"
    assert "unreviewed_measurement" not in decision and "executor_intent" not in decision
    assert pos.belief == seed and not pos.approved
    script = Script(None)
    pos.before_request(script)
    assert script.calls[0]["payload"]["decision"] == decision
    assert pos.executor_state()["decision"] == decision and pos.pending


def test_adaptive_review_redirects_future_attempts_and_new_feedback_retires_advice(pos):
    pos.adaptive = True
    pos.begin_cell({"goal": "task-root", "expected": "Inspect object"})
    pos.after_cell("look", [{"name": "look"}])
    state = candidate()
    state["epistemic"] = [{"id": "clear", "target": "Which side is clear?", "entities": ["block"]}]
    state["active_gap"] = {"type": "epistemic", "id": "clear"}
    state["achievement"].append({"id": "place", "target": "Place the block", "entities": ["block"]})
    review = audit()
    review["directive"].update(
        mode="observe", next_step="Check clearance", decision_critical_missing="Clearance"
    )
    pos.before_request(Script(state, review))
    decision = pos.executor_state()["decision"]
    assert decision["reviewed_question"] == "Which side is clear?"
    assert decision["reviewed_through"] == 1 and "executor_intent" not in decision
    assert decision["goal"]["id"] == "pick" and decision["open_goals"] == ["pick", "place"]
    assert handoff(pos)["directive"]["next_step"] == "Check clearance"
    assert pos.active == "task-root"  # the older attempt still owns its outcome
    pos.begin_cell()
    assert pos.active == "pick"
    pos.after_cell(
        "fresh", [{"name": "look"}], [("head", b"second", {"call": 0, "current_camera_pixels": True})]
    )
    assert "directive" not in handoff(pos) and "Check clearance" not in pos.runtime_context()
    assert pos.executor_state()["decision"]["unreviewed_images"] == ["obs-2-image-0"]
    assert pos.decision_context()["historical_directive"]["next_step"] == "Check clearance"
    review["directive"].update(goal_id="place", next_step="Check placement area")
    pos.before_request(Script(state, review))
    pos.after_cell("photo", [], tool_name="openvl_view")
    assert pos.executor_state()["decision"]["goal"]["id"] == "place"
    pos.begin_cell()
    assert pos.active == "place"


def test_adaptive_rejected_review_retains_question_after_malformed_repair(pos):
    pos.adaptive = True
    rejected = audit(False)
    rejected["issues"] = ["Identity not supported by this image"]
    pos.before_request(Script(candidate(), rejected, {"malformed": True}))
    decision = pos.executor_state()["decision"]
    assert decision["unverified_review_concern"]["issues"] == rejected["issues"]
    assert decision["goal"]["id"] == "task-root" and not pos.revision
    assert "Pick the block" not in pos.runtime_context() and "block" not in json.dumps(decision)
    pos.after_cell("fresh", [{"name": "look"}])
    assert pos.executor_state()["decision"]["unverified_review_concern"]["newer_feedback"]
    pos.before_request(Script(candidate(), audit()))
    assert "unverified_review_concern" not in pos.executor_state()["decision"]


def test_adaptive_review_sees_only_attached_images_and_no_measurement_as_completion_proof(pos):
    pos.adaptive = True
    pos.options["max_images"] = 1
    pos.begin_cell({"expected": "Geometry identifies candidate"})
    pos.after_cell(
        "estimate",
        [{"name": "measure", "summary": {"id": 2, "found": True}}, {"name": "look"}],
        [("wrist", b"wrist", {"call": 1, "current_camera_pixels": True})],
    )
    pos.request_finish({"status": "success", "summary": "done"})
    script = Script(None)
    pos.before_request(script)
    decision = script.calls[0]["payload"]["decision"]
    assert decision["unreviewed_images"] == ["obs-1-image-0"]
    assert "executor_intent" not in decision and "unreviewed_measurement" not in decision


@pytest.mark.parametrize("native,linked", [(True, False), (False, True), (True, True)])
def test_measurement_requires_native_and_latest_link_freshness(pos, native, linked):
    pos.adaptive = True
    record = {
        "name": "measure",
        "summary": {"id": 7, "found": True, "current_at_measurement": native, "center_xyz": [0, 0, 0.8]},
    }
    links = [{"instance_id": 7, "current_eligible": not linked}, {"instance_id": 7, "current_eligible": linked}]
    pos.after_cell("measure", [record], visual={"measurement_evidence": links})
    report = handoff(pos)["latest_measurement"]
    assert report["current_eligible"] is (native and linked)
    assert ("center_xyz" in report) is (native and linked)
    assert ("unreviewed_measurement" in pos.executor_state()["decision"]) is (native and linked)


def test_question_reference_never_substitutes_for_an_achievement_or_authorizes_an_action(pos):
    pos.adaptive = True
    state = candidate()
    state["epistemic"] = [{"id": "shape", "target": "Verify shape", "entities": ["block"]}]
    state["active_gap"] = {"type": "epistemic", "id": "shape"}
    review = audit()
    review["directive"].update(goal_id="shape", mode="observe", next_step="Do not forward this motion",
                               decision_critical_missing="Is the side unobstructed?")
    pos.before_request(Script(state, review))
    decision = pos.executor_state()["decision"]
    assert decision["observation_focus"] == "Is the side unobstructed?"
    assert decision["goal"]["id"] == "pick" and not pos.directive
    assert "Do not forward" not in pos.runtime_context()
    pos.begin_cell()
    pos.after_cell("updated", [{"name": "look"}])
    assert "observation_focus" not in pos.executor_state()["decision"]
    review["directive"]["goal_id"] = "unknown"
    pos.before_request(Script(state, review))
    assert "observation_focus" not in pos.executor_state()["decision"] and not pos.directive


def test_motion_hides_stale_world_but_keeps_goals_and_review_registry(pos):
    pos.adaptive = True
    pos.before_request(Script(candidate(), audit()))
    assert "world" in pos.executor_state()["belief"]
    pos.begin_cell()
    pos.after_cell("moved", [{"name": "goto", "stateful": True, "summary": {"reached": True}}])
    view = pos.executor_state()
    assert "world" not in view["belief"] and view["historical_world"]["entity_ids"] == ["block"]
    assert view["belief"]["achievement"] == pos.belief["achievement"]
    assert pos.belief["world"]["states"][0]["status"] == "uncertain"
    assert "obs-0-image-0" in pos.evidence


def test_explicit_refresh_is_not_completion_evidence(pos):
    pos.begin_cell()
    pos.after_cell("hidden estimate", [dict(name="openvl_remeasure", summary=dict(
        found=True, id=9, center_xyz=[.013, .25, .89], current_at_measurement=True))])
    assert pos.latest_measurement["id"] == 9
    pos.request_finish({"status":"success", "summary":"done"})
    script = Script(None)
    pos.before_request(script)
    body = json.dumps(script.calls[0]["payload"]["new_evidence"])
    assert "hidden estimate" not in body and "center_xyz" not in body
