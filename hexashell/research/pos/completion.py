# Copyright 2026 PyRUA-Lean Contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted for the HexaShell native episode and robot feedback protocol.

"""Whole-task completion review, image eligibility and explicit resolution of outstanding gaps."""

from __future__ import annotations

import copy
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .progress import ProgressLite


def reviewed_candidate(pos: ProgressLite, candidate, audit):
    completion = audit.get("completion", {})
    if not pos.finish_requested or completion.get("status") != "satisfied":
        return candidate
    resolution = completion.get("resolved_gaps", {})
    pending = {kind: {g["id"] for g in candidate[kind]} for kind in ("epistemic", "achievement")}
    if any(set(resolution.get(kind, [])) != ids for kind, ids in pending.items()):
        raise ValueError(
            "Satisfied completion must explicitly resolve every candidate gap using completion.resolved_gaps; retain unresolved obligations and return unknown or violated otherwise."
        )
    if pos.adaptive:
        # Save only gap records. On later motion do not resurrect a stale world.
        pos._completion_gaps = {
            name: copy.deepcopy(candidate[name]) for name in ("epistemic", "achievement", "active_gap")
        }
        if not any(pending.values()):
            pos._completion_gaps["achievement"] = [{"id": "a-root", "target": pos.task[:240], "entities": []}]
            pos._completion_gaps["active_gap"] = {"type": "achievement", "id": "a-root"}
    if not any(pending.values()):
        return candidate
    result = copy.deepcopy(candidate)
    for kind in pending:
        result[kind] = []
    result["active_gap"] = None
    pos._log(
        "completion_gap_resolution",
        sequence=pos.sequence,
        motion_epoch=pos.motion_epoch,
        previous_gaps={kind: candidate[kind] for kind in pending},
        resolved_gaps=resolution,
        evidence=completion.get("evidence", []),
        status=completion["status"],
    )
    return result


def verdict(pos: ProgressLite, report, payload):
    """Check delivery of current visual evidence, never infer physical success."""
    verdict = report.get("completion") or {}
    if (
        not isinstance(verdict, dict)
        or not isinstance(verdict.get("reason"), str)
        or not isinstance(verdict.get("evidence"), list)
    ):
        return {"status": "unknown", "evidence": [], "reason": "Malformed completion verdict."}
    if verdict.get("status") == "unknown":
        return copy.deepcopy(verdict)
    shown = set(payload.get("evidence_delivery", {}).get("attached_image_ids", []))
    refs = verdict.get("evidence", [])
    current = [
        r
        for r in refs
        if isinstance(r, str)
        and r in shown
        and r in pos.evidence
        and pos.evidence[r].get("current_eligible")
        and pos.evidence[r].get("motion_epoch") == pos.motion_epoch
    ]
    if verdict.get("status") in ("satisfied", "violated") and current:
        return verdict
    return {
        "status": "unknown",
        "evidence": [],
        "reason": "No decisive verdict supported by delivered current outcome images.",
    }


def observation(pos: ProgressLite, directive, completion):
    """Retain the auditor's concrete observation question, not a generic retry."""
    if isinstance(directive, dict) and directive.get("mode") == "observe":
        directive = copy.deepcopy(directive)
        # An epistemic gap describes the question, while the executor's goal stays
        # bound to the original outcome. No physical belief or verdict is changed.
        if (
            not isinstance(directive.get("goal_id"), str)
            or directive.get("goal_id") not in pos._eligible_goals()
        ):
            directive["goal_id"] = pos.active or "task-root"
        return directive
    return {
        "goal_id": pos.active or "task-root",
        "mode": "observe",
        "next_step": "Preserve the scene and inspect the unresolved outcome; do not repeat manipulation on missing evidence alone.",
        "decision_critical_missing": completion["reason"][:240],
        "why_change": "The completion review is inconclusive.",
    }


def outcome_payload(payload):
    """Keep localization for execution, but not as physical outcome evidence.

    Native localization assumes support geometry. Its public text can repeat
    the same estimates as its structured ledger summary, so exclude both copies
    from this review only. Camera pixels and native action feedback are retained.
    """
    payload = copy.deepcopy(payload)
    for key in ("new_evidence", "referenced_evidence"):
        for entry in payload.get(key, []):
            if not isinstance(entry.get("text"), str):
                continue
            try:
                body = json.loads(entry["text"])
            except (ValueError, TypeError):
                continue
            if not isinstance(body, dict):
                continue
            localized = False
            for action in body.get("actions", []):
                if action.get("tool") in (
                    "measure",
                    "locate_candidate",
                    "openvl_locate_candidate",
                    "openvl_remeasure",
                    "openvl_visual_project",
                    "gaph_fast",
                    "gaph_agp",
                    "gaph_query",
                    "adaptive_memory",
                    "adaptive_status",
                    "adaptive_held_pose",
                    "adaptive_confirm",
                    "adaptive_carry",
                    "adaptive_operation",
                    "adaptive_approach",
                    "adaptive_recovery_check",
                    "adaptive_focus",
                    "to_world",
                    "visual_project",
                    "gaph_fast_grasp",
                ):
                    localized = True
                    action["summary"] = {
                        "scope": "Localization estimate excluded from physical completion evidence; inspect current outcome images."
                    }
            if localized:
                preserved = {
                    k: v
                    for k, v in body.get("result", {}).items()
                    if k in ("interaction_perception", "image_provenance")
                }
                body["result"] = {
                    **preserved,
                    "scope": "Mixed localization text omitted; source-bound interaction reports retained as reports, not task verdicts.",
                }
                entry["text"] = json.dumps(body, ensure_ascii=False)
                entry["completion_scope"] = (
                    "Current images and action feedback; localization is not outcome evidence."
                )
    return payload


def finish(pos: ProgressLite, context, completion):
    """Apply a final review and fall back to an observation when the outcome is uncertain."""
    if pos.last_status != "committed":
        completion = {
            "status": "unknown",
            "evidence": [],
            "reason": "No validated independent audit of the whole task.",
        }
    pos.last_completion = copy.deepcopy(completion)
    fresh = any(
        e.get("type") == "image"
        and e.get("motion_epoch") == pos.motion_epoch
        and e.get("current_eligible")
        and e.get("inspected")
        for e in pos.evidence.values()
    )
    pos.completion_approved = (
        pos.sequence
        if pos.last_status == "committed"
        and not pos.belief["achievement"]
        and not pos.belief["epistemic"]
        and fresh
        and completion["status"] == "satisfied"
        else None
    )
    pos.finish_requested = False
    pos._log(
        "progress_completion_audit",
        approved=pos.completion_approved == pos.sequence,
        completion=completion,
    )
    if completion["status"] == "unknown":
        # Do not leave an older physical-recovery recommendation active after an
        # inconclusive final review, including a rejected or unavailable audit.
        pos.directive = pos._completion_observation(
            pos.pending_directive if pos.last_status == "committed" else None, completion
        )
        pos._log("progress_directive", directive=pos.directive)
        if "\nTASK_PROGRESS_DIRECTIVE\n" not in context:
            context += "\nTASK_PROGRESS_DIRECTIVE\n" + json.dumps(pos.directive, ensure_ascii=False)
    return context
