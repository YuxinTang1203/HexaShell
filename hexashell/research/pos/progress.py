# Copyright 2026 PyRUA-Lean Contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted for the HexaShell native episode and robot feedback protocol.

"""PoS + public task-progress/action feedback inspired by Inner Monologue.

Domain adaptation, not a reproduction: existing analytic robot API, no learned
pick/place primitive, no oracle scene predicates, no extra model allowance.
"""

import copy
import json

from ..execution import grip_reports
from .memory import BeliefMemory
from .schedule import FreshnessSchedule

PHASES = ["observe", "grasp", "transport", "place", "verify", "recover", "other_action"]
OUTCOMES = ["unknown", "attempted", "observed_complete", "failed", "uncertain"]
STEP_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "goal": {
            "type": "string",
            "minLength": 1,
            "maxLength": 160,
            "description": "ID of an audited PoS achievement gap, or task-root for the original task, from eligible_task_goals. Never invent an inspect/measure meta-goal.",
        },
        "phase": {"type": "string", "enum": PHASES},
        "expected": {
            "type": "string",
            "minLength": 1,
            "maxLength": 240,
            "description": "Observable result expected from this code.",
        },
        "missing": {
            "type": ["string", "null"],
            "maxLength": 240,
            "description": "For observation: the specific decision-critical uncertainty and how its answer changes the next action.",
        },
        "change": {
            "type": ["string", "null"],
            "maxLength": 240,
            "description": "After failure/stagnation: the changed hypothesis, arm, pose, path, observation, or justified stochastic retry.",
        },
        "previous_outcome": {
            "type": "string",
            "enum": OUTCOMES,
            "description": "Outcome of the PREVIOUS active subgoal; observed_complete requires fresh outcome image evidence.",
        },
        "evidence_calls": {"type": "array", "maxItems": 8, "items": {"type": "integer"}},
    },
    "required": ["goal", "phase", "expected"],
}


class ProgressLite(BeliefMemory):
    """Nonblocking intent annotations, action feedback and whole-task review."""

    def __init__(self, task, initial_images, log, options):
        super().__init__(task, initial_images, log, options)
        self.schedule = FreshnessSchedule()
        self.important_event = False
        self.error_event = False
        self.records = []
        self.metadata_warnings = []
        self.delivered_image_calls = set()
        self.last_completion = {"status": "unknown", "evidence": [], "reason": "No final review yet."}
        self.active = None
        self.goals = {}
        self.current_step = None
        self.no_progress_cells = 0
        self.no_execution_cells = 0
        self.failure_streak = 0
        self.last_failure = None
        self.last_action_call = -1
        self.finish_requested = False
        self.completion_approved = None
        self.directive = None
        self.pending_directive = None

    def response_schema(self, role):
        schema = super().response_schema(role)
        if role == "pos_sentinel":
            schema = copy.deepcopy(schema)
            schema["properties"]["directive"] = {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "goal_id": {"type": ["string", "null"], "maxLength": 160},
                    "mode": {"type": "string", "enum": ["act", "observe", "recover", "complete", "stuck"]},
                    "next_step": {"type": "string", "minLength": 1, "maxLength": 400},
                    "decision_critical_missing": {"type": ["string", "null"], "maxLength": 240},
                    "why_change": {"type": "string", "minLength": 1, "maxLength": 240},
                },
                "required": ["goal_id", "mode", "next_step", "decision_critical_missing", "why_change"],
            }
            schema["required"].append("directive")
            if self.finish_requested:
                schema["properties"]["completion"] = {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string", "enum": ["satisfied", "violated", "unknown"]},
                        "evidence": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
                        "reason": {"type": "string", "minLength": 1, "maxLength": 600},
                    },
                    "required": ["status", "evidence", "reason"],
                }
                schema["properties"]["completion"]["properties"]["resolved_gaps"] = {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        kind: {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1, "maxLength": 64},
                            "maxItems": self.options["max_gaps"],
                            "uniqueItems": True,
                        }
                        for kind in ("epistemic", "achievement")
                    },
                    "required": ["epistemic", "achievement"],
                    "description": "IDs from candidate gaps explicitly resolved by this final review. Required for satisfied when candidate still has gaps; do not close an unresolved original-task obligation.",
                }
                schema["required"].append("completion")
        return schema

    def reviewed_candidate(self, candidate, audit):
        completion = audit.get("completion", {})
        if not self.finish_requested or completion.get("status") != "satisfied":
            return candidate
        resolution = completion.get("resolved_gaps", {})
        pending = {kind: {g["id"] for g in candidate[kind]} for kind in ("epistemic", "achievement")}
        if any(set(resolution.get(kind, [])) != ids for kind, ids in pending.items()):
            raise ValueError(
                "Satisfied completion must explicitly resolve every candidate gap using completion.resolved_gaps; retain unresolved obligations and return unknown or violated otherwise."
            )
        if not any(pending.values()):
            return candidate
        result = copy.deepcopy(candidate)
        for kind in pending:
            result[kind] = []
        result["active_gap"] = None
        self._log(
            "completion_gap_resolution",
            sequence=self.sequence,
            motion_epoch=self.motion_epoch,
            previous_gaps={kind: candidate[kind] for kind in pending},
            resolved_gaps=resolution,
            evidence=completion.get("evidence", []),
            status=completion["status"],
        )
        return result

    def _bounded_advice(self, report):
        """Shorten advisory prose only; retain verdicts, identifiers and evidence."""
        directive = report.get("directive")
        if not isinstance(directive, dict):
            return report
        limits = self.response_schema("pos_sentinel")["properties"]["directive"]["properties"]
        shortened = {}
        for field in ("next_step", "decision_critical_missing", "why_change"):
            value = directive.get(field)
            limit = limits[field]["maxLength"]
            if isinstance(value, str) and len(value) > limit:
                if not shortened:
                    report = copy.deepcopy(report)
                report["directive"][field] = value[: limit - 1] + "…"
                shortened[field] = {"original_chars": len(value), "kept_chars": limit}
        completion = report.get("completion")
        schema = self.response_schema("pos_sentinel")["properties"].get("completion")
        if schema and isinstance(completion, dict) and isinstance(completion.get("reason"), str):
            value = completion["reason"]
            limit = schema["properties"]["reason"]["maxLength"]
            if len(value) > limit:
                if not shortened:
                    report = copy.deepcopy(report)
                report["completion"]["reason"] = value[: limit - 1] + "…"
                shortened["completion.reason"] = {"original_chars": len(value), "kept_chars": limit}
        if shortened:
            self._log("directive_text_truncated", fields=shortened)
        return report

    def _completion_verdict(self, report, payload):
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
            and r in self.evidence
            and self.evidence[r].get("current_eligible")
            and self.evidence[r].get("motion_epoch") == self.motion_epoch
        ]
        if verdict.get("status") in ("satisfied", "violated") and current:
            return verdict
        return {
            "status": "unknown",
            "evidence": [],
            "reason": "No decisive verdict supported by delivered current outcome images.",
        }

    def _completion_observation(self, directive, completion):
        """Retain the auditor's concrete observation question, not a generic retry."""
        if isinstance(directive, dict) and directive.get("mode") == "observe":
            directive = copy.deepcopy(directive)
            # An epistemic gap describes the question, while the executor's goal stays
            # bound to the original outcome. No physical belief or verdict is changed.
            if (
                not isinstance(directive.get("goal_id"), str)
                or directive.get("goal_id") not in self._eligible_goals()
            ):
                directive["goal_id"] = self.active or "task-root"
            return directive
        return {
            "goal_id": self.active or "task-root",
            "mode": "observe",
            "next_step": "Preserve the scene and inspect the unresolved outcome; do not repeat manipulation on missing evidence alone.",
            "decision_critical_missing": completion["reason"][:240],
            "why_change": "The completion review is inconclusive.",
        }

    def _completion_payload(self, payload):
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

    def _eligible_goals(self):
        return {"task-root": self.task, **{g["id"]: g["target"] for g in self.belief["achievement"]}}

    def _default_goal(self, eligible):
        return self.active if self.active in eligible else (self.directive or {}).get("goal_id")

    def _validate_step(self, raw):
        warnings = []

        def note(kind, **details):
            warnings.append({"kind": kind, **details})

        if raw is None:
            raw = {}
        elif not isinstance(raw, dict):
            note("invalid_metadata_object")
            raw = {}
        eligible = self._eligible_goals()
        fallback = self._default_goal(eligible)
        if fallback not in eligible:
            fallback = "task-root"
        goal = raw.get("goal", fallback)
        if not isinstance(goal, str) or goal not in eligible:
            note("goal_rebound_to_audited_target", requested=str(goal)[:160], selected=fallback)
            goal = fallback
        # The bounded table is bookkeeping; archive an inactive record rather than
        # wasting a robot call if a later audited goal uses a new identifier.
        if goal not in self.goals and len(self.goals) >= 24:
            retired = next((g for g in self.goals if g != self.active), next(iter(self.goals)))
            self._log("progress_goal_archived", goal=retired, record=self.goals[retired])
            del self.goals[retired]
        phase = raw.get("phase")
        if phase not in PHASES:
            phase = (
                "observe"
                if (self.directive or {}).get("mode") == "observe"
                else "recover"
                if (self.directive or {}).get("mode") == "recover"
                else self.goals.get(goal, {}).get("last_phase", "other_action")
            )
            if "phase" in raw:
                note("invalid_phase_replaced", selected=phase)

        def text(key, default=None):
            value = raw.get(key, default)
            if value is None:
                return None
            if not isinstance(value, str):
                note("invalid_text_ignored", field=key)
                return default
            value = value.strip()
            if len(value) > 240:
                note("annotation_truncated", field=key, original_length=len(value))
                value = value[:240]
            return value or default

        expected = text(
            "expected",
            (self.directive or {}).get("next_step", "Read actual tool feedback before judging this attempt."),
        )
        if expected is not None:
            expected = expected[:240]
        missing = text("missing")
        change = text("change")
        if phase == "observe" and not missing:
            note(
                "observation_question_not_declared",
                instruction="State the one decision-critical uncertainty if another observation is needed.",
            )
        if (self.failure_streak or self.no_progress_cells >= 6) and not change:
            note(
                "strategy_change_not_declared",
                instruction="Use failure/stagnation feedback to change the approach or justify a retry.",
            )
        outcome = raw.get("previous_outcome", "unknown" if self.active is None else "attempted")
        if outcome not in OUTCOMES:
            note("unknown_outcome", requested=str(outcome)[:80])
            outcome = "uncertain"
        if self.active is None and outcome != "unknown":
            note("no_prior_subgoal_claim_ignored")
            outcome = "unknown"
        indices = raw.get("evidence_calls", [])
        if not isinstance(indices, list):
            note("invalid_evidence_list_ignored")
            indices = []
        rows = {r.index: r for r in self.records}
        accepted = []
        for index in indices[:8]:
            if type(index) is int and index in rows and rows[index].ok:
                accepted.append(index)
            else:
                note("invalid_evidence_index_ignored", index=str(index)[:80])
        fresh = sorted(
            i for i in self.delivered_image_calls if i > self.last_action_call and i in rows and rows[i].ok
        )
        if outcome == "observed_complete":
            if fresh:
                accepted = list(dict.fromkeys(accepted + fresh))[-8:]
                note("current_delivered_image_associated", calls=fresh)
            else:
                outcome = "uncertain"
                note(
                    "completion_not_verified",
                    instruction="No delivered current outcome image after the latest action; retain unfinished/uncertain status. The requested code will still run.",
                )
        self.metadata_warnings = warnings
        for warning in warnings:
            self._log("progress_metadata_warning", warning=warning)
        return {
            "goal": goal,
            "phase": phase,
            "expected": expected,
            "missing": missing,
            "change": change,
            "previous_outcome": outcome,
            "evidence_calls": accepted,
        }

    def begin_cell(self, step=None):
        """Record intent only. A malformed annotation never blocks or retries a cell."""
        step = self._validate_step(step)
        if self.active:
            row = self.goals[self.active]
            row["status"] = step["previous_outcome"]
            row["evidence_calls"] = step["evidence_calls"]
            if step["previous_outcome"] == "observed_complete":
                row["observed_at_sequence"] = self.sequence
                row["current_evidence"] = True
            row["verification"] = "executor model assertion with evidence-delivery validation; not ground truth"
            if step["previous_outcome"] == "observed_complete":
                self.no_progress_cells = 0
        goal = step["goal"].strip()
        self.goals.setdefault(goal, {"status": "unknown", "attempts": 0, "evidence_calls": []})
        self.goals[goal]["target"] = self._eligible_goals()[goal]
        self.active = goal
        self.goals[goal]["attempts"] += 1
        self.current_step = step
        self._log("progress_step", step=step)

    def _call_index(self, limit=10):
        return [
            {"call": r.index, "tool": r.tool, "kwargs": r.kwargs, "summary": r.summary, "error": r.error}
            for r in self.records[-limit:]
        ]

    @staticmethod
    def _motion_failure(r):
        """Translate HexaShell motion results and native cell stops into PoS feedback."""
        msg = r.error or ""
        results = [r.summary] if r.tool != "both" else [r.summary.get(arm) or {} for arm in ("left", "right")]
        if r.summary.get("ik_error") or msg.startswith("NotExecuted:"):
            return "unreachable_or_path"
        if msg.startswith("Dropped:") or any(m.get("dropped") for m in results):
            return "dropped"
        if msg.startswith("Blocked:") or any(m.get("blocked") for m in results):
            return "contact_or_motion_shortfall"
        if msg:
            return "tool_error"
        if any(m.get("reached") is False for m in results):
            return "motion_shortfall"
        if any(closing and holding is False for _, closing, holding in grip_reports(r)):
            return "empty_grasp"
        return None

    def _feedback(self, error, records):
        public = []
        failure = None
        executed = False
        for r in records:
            if r.stateful:
                self.last_action_call = max(self.last_action_call, r.index)
                summary = copy.deepcopy(r.summary)
                public.append(
                    {
                        "call": r.index,
                        "tool": r.tool,
                        "parameters": r.kwargs,
                        "feedback": summary,
                        "error": r.error,
                    }
                )
                executed |= bool((summary.get("steps_used") or 0) > 0)

                kind = self._motion_failure(r)
                if kind:
                    failure = {"type": kind, "call": r.index, "detail": r.error or summary}
            elif r.error or r.summary.get("reached") is False:
                kind = (
                    "execution_check"
                    if r.error and r.summary.get("execution_check")
                    else "unreachable_or_path"
                    if r.kwargs.get("dry_run") or "NotExecuted" in str(r.error)
                    else "tool_error"
                )
                failure = {"type": kind, "call": r.index, "detail": r.error or r.summary}
                if kind == "execution_check":
                    failure["execution_check"] = r.summary["execution_check"].copy()
        if any(r.stateful for r in records):
            for row in self.goals.values():
                if row.get("status") == "observed_complete":
                    row["current_evidence"] = False
                    row["recheck"] = (
                        "Previously observed completion; later motion may disturb it. Reobserve if relevant."
                    )

        if error:
            failure = failure or {"type": "code_or_protocol", "detail": str(error)[-800:]}
        self.failure_streak = self.failure_streak + 1 if failure else 0
        if failure:
            self.last_failure = failure
            self.error_event = True
        if self.current_step:
            self.no_progress_cells += 1
            self.no_execution_cells = 0 if executed else self.no_execution_cells + 1
            self.goals[self.active]["status"] = "failed" if failure else "attempted"
            self.goals[self.active]["last_phase"] = self.current_step["phase"]
        suggestions = {
            "unreachable_or_path": "Use the reported reachable alternatives: change pose/orientation/path or arm; a fresh observation may be needed. Do not repeat an infeasible pose unchanged.",
            "contact_or_motion_shortfall": "Determine from fresh images whether contact is intended support or obstruction before choosing release, realignment, or retreat. reached=false alone does not decide that.",
            "motion_shortfall": "Compare final pose to target; inspect the relevant tolerance/geometry and change the approach if necessary.",
            "empty_grasp": "The gripper reports holding=false. Reobserve the target and adjust alignment/height/orientation before another grasp; do not count transport or placement.",
            "dropped": "The gripper lost its load. Inspect the current scene before deciding what to recover.",
            "execution_check": "No motion was dispatched. Check the affected arm and current evidence before transport or release.",
            "code_or_protocol": "Repair the specific code/schema error while keeping the existing target and unresolved obligations.",
            "tool_error": "Use the original tool error to choose a feasible next action.",
        }
        review_needed = self.no_progress_cells >= 6 or self.failure_streak >= 2 or self.no_execution_cells >= 4
        return {
            "active_subgoal": self.active,
            "eligible_task_goals": self._eligible_goals(),
            "controller_directive": self.directive,
            "step": self.current_step,
            "action_outcomes": public[-6:],
            "last_failure": failure,
            "recovery_guidance": suggestions.get((failure or {}).get("type")),
            "no_observed_subgoal_progress_cells": self.no_progress_cells,
            "no_executed_motion_cells": self.no_execution_cells,
            "strategy_review_required": review_needed,
            "next_decision": (
                "Choose one targeted observation that changes a decision, a feasible task action, a revised approach, or report stuck. State the concrete change in the next step; repeated measurements alone do not complete the task."
                if review_needed
                else "Use actual feedback to select the next phase; preserve all unfinished goals."
            ),
            "subgoals": copy.deepcopy(self.goals),
            "public_calls": self._call_index(),
            "verification": "Motion arrival is not grasp success. holding is not intended-object identity. Release is not placement completion. Subgoal claims are fallible; no task evaluator is consulted.",
        }

    def maintenance_plan(self, **kw):
        gap = json.dumps(self.belief.get("active_gap"), sort_keys=True)
        result = self.schedule.decide(
            sequence=self.sequence,
            epoch=self.motion_epoch,
            gap=gap,
            important=self.important_event,
            error=self.error_event,
            finish=self.finish_requested,
            **kw,
        )
        self._log(
            "schedule_decision",
            sequence=self.sequence,
            motion_epoch=self.motion_epoch,
            auxiliary_spent_s=kw["spent"],
            **result,
        )
        return result

    def before_request(self, model_call):
        final = self.finish_requested
        self.pending_directive = None

        self.schedule.attempted_at(
            self.sequence, self.motion_epoch, json.dumps(self.belief.get("active_gap"), sort_keys=True)
        )
        self.important_event = False
        self.error_event = False
        if final:
            self.completion_review_received = False
        completion = {"status": "unknown", "evidence": [], "reason": "Completion review unavailable."}

        def feedback_call(**kw):
            nonlocal completion
            if final:
                kw["payload"] = self._completion_payload(kw["payload"])
            kw["payload"] = {
                **kw["payload"],
                "task_progress": {
                    "active": self.active,
                    "subgoals": self.goals,
                    "last_failure": self.last_failure,
                    "claims_are_ground_truth": False,
                },
            }
            kw["prompt"] += (
                "\nKeep fields within the declared schema limits and gap descriptions concise. Task-progress claims are executor reports; independently check original task obligations against public outcome evidence."
            )
            if final:
                kw["prompt"] += (
                    "\nFINAL AUDIT: verify the ENTIRE ORIGINAL TASK, not just the active subgoal. Preserve incomplete or unobserved obligations. Partial placement or executor claims do not establish task completion."
                )
            if kw["role"] in ("pos_belief", "pos_repair"):
                kw["prompt"] += (
                    '\nJSON structure reminder: {"world":{"entities":[],"states":[],"relations":[]},"epistemic":[],"achievement":[],"active_gap":null}. Close world before epistemic. Populate the arrays using the real evidence and preserve unfinished requirements.\nAchievement gaps must describe original-task outcomes in the external world, not observing/measuring/estimating. When useful, expose one concrete next physical subgoal plus the remaining original obligations; epistemic gaps hold missing observations.'
                )
            if kw["role"] == "pos_sentinel":
                kw["prompt"] = kw["prompt"].replace(
                    "progress_reason: string.",
                    "progress_reason: string, directive: {goal_id, mode, next_step, decision_critical_missing, why_change}. Return every top-level field required by the supplied schema, including directive.",
                )
                kw["prompt"] += (
                    "\nAlso return directive per schema, a bounded actionable recommendation for the NEXT code cell. Ground it in delivered evidence and the candidate task gaps. Choose act when enough information exists for a feasible task action; observe only for a specific decision-critical missing fact; recover after failure. Repeated global remapping is not physical task progress. Do not invent poses or force action with missing essential geometry. goal_id must name a candidate achievement gap, or null only for complete/stuck. Give a concrete next_step, not a generic reminder. This is public control guidance, not hidden reasoning. Continue independently auditing the candidate; producing a directive never justifies accepting an unsupported state."
                )
                if final:
                    kw["prompt"] += (
                        "\nCompletion must separately report {status: satisfied|violated|unknown, evidence: [delivered current image IDs], reason, resolved_gaps: {epistemic: [candidate gap IDs], achievement: [candidate gap IDs]}}. Judge the requested physical relation using current outcome images together with source-bound before/after observations and native action feedback. Evaluate instance association, measured motion, and conflicting evidence; a reported confirmed label alone is not proof. A camera that cannot see the relation is uninformative, not evidence against another visible measurement. Do not demand visible contact on every camera. Old or single-view height assumptions are not measurements of current support or separation. Unknown, an occluded interface, or rejected belief is not evidence of a failed physical action. Use unknown when the available evidence cannot decide; identify the specific missing fact and recommend one targeted observation preserving the scene. Use violated only for an observed unmet requirement; satisfied requires all original requirements supported. Do not infer support solely from overlapping silhouettes or a release command. Explicitly review EACH candidate gap against the original task and supplied evidence. For satisfied, list every candidate gap in resolved_gaps only if it has been resolved; if any remains unresolved use unknown or violated. Judge tolerances against the original instruction, not a newly invented exact measurement requirement. Reporting/ending is performed by the pending finish call after approval and must not require an additional physical action. The host commits these explicit resolutions and the completion decision together; it will not guess resolutions from your prose."
                    )
            report = model_call(**kw)
            if (
                kw["role"] == "pos_sentinel"
                and isinstance(report, dict)
                and isinstance(report.get("completion"), str)
            ):
                try:
                    decoded = json.loads(report["completion"])
                except ValueError:
                    decoded = None
                if isinstance(decoded, dict):
                    report = copy.deepcopy(report)
                    report["completion"] = decoded
                    self._log("completion_json_string_decoded")
            if final and kw["role"] == "pos_sentinel" and isinstance(report, dict):
                completion = self._completion_verdict(report, kw["payload"])
                self.completion_review_received = True
                report = copy.deepcopy(report)
                report["completion"] = completion
                if completion["status"] == "unknown":
                    report["directive"] = self._completion_observation(report.get("directive"), completion)
            if kw["role"] == "pos_sentinel" and isinstance(report, dict):
                report = self._bounded_advice(report)
                self.pending_directive = report.get("directive")
            return report

        context = super().before_request(feedback_call)
        if (
            final
            and self.last_status == "committed"
            and completion["status"] == "satisfied"
            and not any(self.belief[k] for k in ("epistemic", "achievement"))
        ):
            self.pending_directive = {
                "goal_id": None,
                "mode": "complete",
                "next_step": "Commit the audited result and finish the pending request.",
                "decision_critical_missing": None,
                "why_change": "The whole-task review resolved all remaining obligations.",
            }
        if self.last_status == "committed" and isinstance(self.pending_directive, dict):
            target = self.pending_directive.get("goal_id")
            if (
                target in self._eligible_goals()
                or target is None
                and self.pending_directive.get("mode") in ("complete", "stuck")
            ):
                self.directive = copy.deepcopy(self.pending_directive)
                self._log("progress_directive", directive=self.directive)
                context += "\nTASK_PROGRESS_DIRECTIVE\n" + json.dumps(self.directive, ensure_ascii=False)
            else:
                self._log("progress_directive_rejected", reason="unknown achievement gap")
        if final:
            if self.last_status != "committed":
                completion = {
                    "status": "unknown",
                    "evidence": [],
                    "reason": "No validated independent audit of the whole task.",
                }
            self.last_completion = copy.deepcopy(completion)
            fresh = any(
                e.get("type") == "image"
                and e.get("motion_epoch") == self.motion_epoch
                and e.get("current_eligible")
                and e.get("inspected")
                for e in self.evidence.values()
            )
            self.completion_approved = (
                self.sequence
                if self.last_status == "committed"
                and not self.belief["achievement"]
                and not self.belief["epistemic"]
                and fresh
                and completion["status"] == "satisfied"
                else None
            )
            self.finish_requested = False
            self._log(
                "progress_completion_audit",
                approved=self.completion_approved == self.sequence,
                completion=completion,
            )
            if completion["status"] == "unknown":
                # Do not leave an older physical-recovery recommendation active after an
                # inconclusive final review, including a rejected or unavailable audit.
                self.directive = self._completion_observation(
                    self.pending_directive if self.last_status == "committed" else None, completion
                )
                self._log("progress_directive", directive=self.directive)
                if "\nTASK_PROGRESS_DIRECTIVE\n" not in context:
                    context += "\nTASK_PROGRESS_DIRECTIVE\n" + json.dumps(self.directive, ensure_ascii=False)
        return context

    @property
    def approved(self):
        return self.completion_approved == self.sequence

    def request_finish(self, args):
        """The native episode may end automatically. Only an agent claim needs review."""
        if not isinstance(args, dict) or args.get("status") not in (
            "no_budget",
            "stuck",
            "keep_partial",
            "failure",
            "success",
        ):
            raise ValueError("finish needs a recognized status")
        if not isinstance(args.get("summary"), str):
            raise ValueError("finish needs a string summary")  # noqa: TRY004 - report invalid tool arguments uniformly
        if args["status"] != "success" or self.approved:
            return True
        self.finish_requested = True
        self.after_cell(args["summary"], [], tool_name="completion_request")
        return False

    def cancel_finish(self, reason="No remaining budget for whole-task review."):
        self.finish_requested = False
        self.completion_approved = None
        self.last_completion = {
            "status": "unknown",
            "evidence": [],
            "reason": reason,
        }
        self._log("progress_completion_audit", approved=False, completion=self.last_completion)

    def tools(self, specs):
        result = copy.deepcopy(specs)
        for tool in result:
            fn = tool["function"]
            params = fn["parameters"]["properties"]
            if fn["name"] == "python":
                params["step"] = copy.deepcopy(STEP_SCHEMA)
                fn["description"] += (
                    " Optional step={goal,phase,expected} records intent. Metadata warnings do not require resubmission."
                )
            elif fn["name"] == "finish":
                params["status"]["enum"] = list(
                    dict.fromkeys([*params["status"]["enum"], "failure", "success"])
                )
                params["status"]["description"] += (
                    " failure: unable to finish. success: request a whole-task PoS audit using delivered current camera views."
                )
                fn["description"] += (
                    " Only success requests an evidence audit. Other statuses end the episode without claiming success."
                )
        return result
