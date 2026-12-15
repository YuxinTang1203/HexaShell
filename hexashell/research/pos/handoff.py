# Copyright 2026 PyRUA-Lean Contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted for the HexaShell native episode and robot feedback protocol.

"""Read-only views of the public evidence, current goals and review history."""

from __future__ import annotations

import copy
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .controller import Pos


def decision(pos: Pos, *, final=False, shown=None):
    """Link the last accepted gaps to public observations without inferring their meaning."""
    eligible = pos._eligible_goals()
    goal = pos._default_goal(eligible)
    decision = {
        "reviewed_through": pos.committed_sequence,
        "goal": {"id": goal, "target": eligible[goal][:240]},
        "open_goals": [row["id"] for row in pos.belief["achievement"]] if pos.revision else [goal],
        "motion_epoch": pos.motion_epoch,
    }
    gap = pos.belief["active_gap"]
    if gap and gap["type"] == "epistemic":
        decision["reviewed_question"] = next(
            row["target"] for row in pos.belief["epistemic"] if row["id"] == gap["id"]
        )
        # A reviewer may name the active question instead of an achievement.
        # Retain only its information need, never the misaddressed action.
        advice = pos.pending_directive or {}
        if (
            not final
            and pos.committed_sequence == pos.sequence
            and pos.last_status == "committed"
            and advice.get("mode") == "observe"
            and advice.get("goal_id") == gap["id"]
            and advice.get("decision_critical_missing")
        ):
            decision["observation_focus"] = advice["decision_critical_missing"]
    if pos.review_concern:
        decision["unverified_review_concern"] = {
            **copy.deepcopy(pos.review_concern),
            "newer_feedback": pos.review_concern["sequence"] != pos.sequence,
        }
    if not final and pos.last_intent and pos.last_intent["goal"] == goal:
        decision["executor_intent"] = copy.deepcopy(pos.last_intent)
    # pending is consumed during a maintenance call. Use registered source
    # times so repair and review still see the same delta as the executor.
    if pos.committed_sequence != pos.sequence:
        sources = {}
        for ref, entry in reversed(pos.evidence.items()):
            if pos.committed_sequence is not None and entry["sequence"] <= pos.committed_sequence:
                break
            if entry["motion_epoch"] != pos.motion_epoch:
                break
            if entry["type"] == "image":
                if entry["current_eligible"] and ref in pos.image_bytes and (shown is None or ref in shown):
                    sources.setdefault(entry["label"][:64], ref)
            elif entry["sequence"] == pos.sequence:
                decision["latest_result"] = ref
        decision["unreviewed_images"] = list(sources.values())[:4]
        for key, record in (
            ("motion", pos.recent_actions[-1] if pos.recent_actions else None),
            ("measurement", None if final else pos.latest_measurement),
        ):
            if not record or record["motion_epoch"] != pos.motion_epoch:
                continue
            entry = pos.evidence.get(record["evidence_id"])
            if (
                entry
                and record.get("current_eligible", True)
                and (pos.committed_sequence is None or entry["sequence"] > pos.committed_sequence)
            ):
                decision["unreviewed_" + key] = record["evidence_id"]
    return decision


def executor_state(pos: Pos):
    state = pos.context()
    if pos.adaptive:
        # The full delivery ledger is for the reviewer. Its IDs alone do
        # not establish a fact, and grow with every observation.
        state.pop("evidence_review", None)
        state["decision"] = pos._decision()
        if pos.committed_epoch is not None and pos.committed_epoch != pos.motion_epoch:
            # Keep the complete belief for independent review. In the
            # executor view even an entity name can encode a stale pose.
            world = state["belief"].pop("world")
            state["historical_world"] = {
                "motion_epoch": pos.committed_epoch,
                "entity_ids": [entity["id"] for entity in world["entities"]],
            }
        if not pos.revision and pos.last_status == "uninitialized":
            state["status"] = "local_tracking"
    return state


def decision_context(pos: Pos):
    gap = pos.belief.get("active_gap")
    target = (
        next((g["target"] for g in pos.belief.get(gap["type"], []) if g["id"] == gap["id"]), None)
        if gap
        else None
    )
    context = {
        "belief_revision": pos.revision,
        "observation_sequence": pos.sequence,
        "committed_sequence": pos.committed_sequence,
        "belief_updated_for_latest_feedback": pos.committed_sequence == pos.sequence
        and pos.last_status == "committed",
        "belief_reference": {
            "context": "POS_CONTEXT",
            "revision": pos.revision,
            "world_record_counts": {k: len(v) for k, v in pos.belief["world"].items()},
            "note": "Full belief remains in original PoS context; this handoff does not repeat it or re-audit it.",
        },
        "maintenance_feedback": copy.deepcopy(pos.review_feedback),
        "last_committed_review": copy.deepcopy(pos.committed_review_feedback),
        "active_gap": copy.deepcopy(gap),
        "gap_target": target,
        "unfinished_goals": copy.deepcopy(pos.belief["achievement"]),
        "decision_critical_missing": copy.deepcopy(pos.belief["epistemic"]),
        "directive": copy.deepcopy(pos.directive) if pos.directive_epoch == pos.motion_epoch else None,
        "historical_directive": copy.deepcopy(pos.last_audited_directive)
        if pos.directive_epoch != pos.motion_epoch or (pos.adaptive and not pos.directive)
        else None,
        "directive_source": {
            "sequence": pos.directive_sequence,
            "motion_epoch": pos.directive_epoch,
            "revision": pos.directive_revision,
            "same_observation_sequence": pos.directive_sequence == pos.sequence,
            "same_motion_epoch": pos.directive_epoch == pos.motion_epoch,
            "note": "Historical advisory output when versions differ; compare newer feedback before using it.",
        },
        "directive_motion_epoch": pos.directive_epoch,
        "current_motion_epoch": pos.motion_epoch,
        "latest_feedback": copy.deepcopy(pos.latest_feedback),
        "recent_action_feedback": copy.deepcopy(list(pos.recent_actions)),
        "task_progress": {
            "active": pos.active,
            "subgoals": {
                k: {
                    f: copy.deepcopy(v[f])
                    for f in ("status", "attempts", "last_phase", "current_evidence")
                    if f in v
                }
                for k, v in pos.goals.items()
            },
        },
        "last_failure": copy.deepcopy(pos.last_failure),
        "last_failure_source_sequence": pos.last_failure_sequence,
        "verification": "Public feedback and fallible component outputs; no new evidence, physical inference or action gate. Historical failures are not proof of current failure.",
    }

    if pos.visual_enabled:
        context["openvl_pos_handoff"] = pos.visual_handoff()

    return context


def visual_handoff(pos: Pos):
    packets = []
    for source in pos.delivered_visual_packets:
        row = copy.deepcopy(source)
        row["registered_observation"] = row["evidence_id"] in pos.evidence
        row["same_motion_epoch"] = row["motion_epoch"] == pos.motion_epoch
        # Delivery freshness is historical metadata. A new robot action
        # invalidates reuse; re-reading this handoff never refreshes it.
        row["current_image_evidence_ids"] = [
            link["pos_evidence_id"]
            for link in row["image_links"]
            if row["same_motion_epoch"]
            and link["eligible_at_delivery"]
            and link["pos_evidence_id"] in pos.evidence
            and pos.evidence[link["pos_evidence_id"]].get("current_eligible", False)
        ]
        packets.append(row)
    # Source links describe a measurement, never a delivered image. A new
    # measurement of the same object supersedes the earlier one, including
    # when no simulation step elapsed. Do not rewrite delivery-time records.
    seen = set()
    for packet in reversed(packets):
        for measurement in reversed(packet.get("measurement_evidence", [])):
            identity = measurement.get("instance_id")
            measurement["current_eligible"] = (
                packet["same_motion_epoch"]
                and packet["registered_observation"]
                and measurement.get("current_eligible") is True
                and measurement.get("found") is True
                and identity is not None
                and pos.measured_at.get(identity, packet["sequence"]) == packet["sequence"]
                and identity not in seen
            )
            seen.add(identity)
    return {
        "scope": "Delivered OpenVL metadata only; not an alternative belief or new observation.",
        "latest_motion_epoch": pos.motion_epoch,
        "recent_packets": packets,
        "retained_packet_limit": 4,
        "complete_history": False,
        "full_sources": "Registered obs/image IDs in POS_CONTEXT; omitted metadata is not absent evidence.",
        "semantics": {
            "candidate": "Region proposals and score gaps are hypotheses, not object identity or 3D targets. Retain alternatives until the model resolves the relevant ambiguity.",
            "projection": "visual_project/back_project on a supplied plane is conditional on that height and camera/source frame. It does not measure object height, contact, or seating. Preserve the supplied assumptions and source IDs when reporting geometry.",
            "calibration": "Camera metadata/calibration is not proof that image pixels were delivered or that an object was observed. Only registered delivered image IDs identify attached pixels.",
            "freshness": "same_motion_epoch is necessary, not sufficient. Eligibility at delivery never overrides source history, image inspection, original PoS validation, or independent review.",
            "action_result": "Arm reachability, holding and release describe different outcomes. Keep task obligations and epistemic gaps until relevant public evidence supports the claim.",
        },
        "coordination": "Start from the active audited gap and its evidence IDs. Use an existing OpenVL observation only for a decision-critical missing fact. If the available evidence supports an action, act and inspect its returned feedback; do not restart broad perception merely because a maintenance call failed. A conditional estimate remains conditional after audit.",
    }


def _compact_action(action):
    """Keep each arm's reported outcome without replaying commands or target poses."""
    fields = (
        "arm",
        "reached",
        "blocked",
        "dropped",
        "dropped_arms",
        "halt",
        "refused",
        "holding",
        "opening",
        "goal",
        "width_m",
        "steps_used",
        "release_report",
        "associations",
    )
    summary = action["feedback"]
    feedback = {k: v for k, v in summary.items() if k in fields}
    if action["tool"] == "both":
        for arm in ("left", "right"):
            part = summary.get(arm)
            if isinstance(part, dict):
                feedback[arm] = {k: v for k, v in part.items() if k in fields}
    return {
        "call": action["call"],
        "tool": action["tool"],
        "error": (action.get("error") or "")[:160],
        "feedback": feedback,
    }


def runtime_context(pos: Pos):
    """Project the latest public results alongside the reviewed task gaps."""
    view = pos.decision_context()
    handoff = {
        k: view[k]
        for k in (
            "observation_sequence",
            "committed_sequence",
            "belief_updated_for_latest_feedback",
            "current_motion_epoch",
            "task_progress",
        )
    }
    if pos.adaptive:
        progress = handoff["task_progress"]
        progress["last_executor_goal"] = progress.pop("active")
        eligible = pos._eligible_goals()
        progress["subgoals"] = {k: v for k, v in progress["subgoals"].items() if k in eligible}
    if pos.committed_sequence is None:
        handoff["update"] = "No audit committed yet. Use public evidence."
    elif pos.committed_sequence != pos.sequence:
        handoff["update"] = "The audited gaps predate newer feedback. Compare the public results below."
    if view["directive"]:
        handoff["directive"] = {**view["directive"], "source_sequence": pos.directive_sequence}
    for key in ("maintenance_feedback", "last_committed_review"):
        review = view[key]
        if (
            not review
            or not review["issues"]
            or (key == "last_committed_review" and review == pos.review_feedback)
        ):
            continue
        handoff[key] = {k: review[k] for k in ("sequence", "status", "issues", "omitted_issues")}

    if pos.recent_actions:
        motion = pos.recent_actions[-1]
        handoff["latest_motion"] = {k: motion[k] for k in ("evidence_id", "motion_epoch", "action_outcomes")}
    if pos.last_gripper and (not pos.recent_actions or pos.last_gripper["motion_epoch"] != pos.motion_epoch):
        report = pos.last_gripper
        if report["tool"] == "both":
            report = {
                "evidence_id": report["evidence_id"],
                "motion_epoch": report["motion_epoch"],
                **_compact_action(report),
            }
        handoff["historical_gripper_report"] = report
    if pos.last_failure:
        # A prior failure is not evidence that the latest attempt failed.
        handoff["last_failure"] = {
            "sequence": pos.last_failure_sequence,
            "type": pos.last_failure["type"],
            "call": pos.last_failure.get("call"),
        }
        if pos.last_failure_sequence == pos.sequence:
            handoff["recovery_guidance"] = pos.latest_feedback["recovery_guidance"]
    if pos.latest_feedback and pos.latest_feedback["strategy_review_required"]:
        handoff["cells_without_verified_progress"] = pos.no_progress_cells

    if pos.latest_measurement and pos.latest_measurement["evidence_id"] in pos.evidence:
        estimate = pos.latest_measurement.copy()
        if estimate["motion_epoch"] != pos.motion_epoch or not estimate["current_eligible"]:
            estimate = {
                k: estimate[k]
                for k in ("call", "evidence_id", "motion_epoch", "step", "label", "id", "error", "found")
                if k in estimate
            }
            estimate["current_eligible"] = False
        handoff["latest_measurement"] = estimate
    if pos.visual_enabled:
        packets = []
        for packet in view["openvl_pos_handoff"]["recent_packets"]:
            if not packet["same_motion_epoch"] or not packet["registered_observation"]:
                continue
            row = {"evidence_id": packet["evidence_id"]}
            for key in ("current_image_evidence_ids", "measurement_evidence", "calibration_image_ids"):
                if packet.get(key):
                    row[key] = packet[key]
            if len(row) > 1:
                packets.append(row)
        handoff["openvl_pos_handoff"] = {"recent_packets": packets}
    if pos.effect_review:
        # The adaptive route already states the next action. Keep source IDs,
        # actual outcomes and uncertainty here, without replaying old commands.
        handoff.pop("recovery_guidance", None)
        motion = handoff.get("latest_motion")
        if motion:
            motion["action_outcomes"] = [_compact_action(a) for a in motion["action_outcomes"][-4:]]
        if "latest_measurement" in handoff:
            handoff["latest_measurement"].pop("notes", None)
    return "COMPOSITE_HANDOFF\n" + json.dumps(handoff, ensure_ascii=False, default=str, separators=(",", ":"))
