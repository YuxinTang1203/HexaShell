# Copyright 2026 PyRUA-Lean Contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted for the HexaShell native episode and robot feedback protocol.

"""PoS + public task-progress/action feedback inspired by Inner Monologue.

Domain adaptation, not a reproduction: existing analytic robot API, no learned
pick/place primitive, no oracle scene predicates, no extra model allowance.
"""

import copy
import json

from ..execution import grip_reports, motion_parts
from . import completion as final_review
from . import gap_history, protocol, review
from .memory import BeliefMemory
from .protocol import OUTCOMES, PHASES, STEP_SCHEMA
from .schedule import FreshnessSchedule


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
        self._completion_gaps = None
        self.directive = None
        self.pending_directive = None

    def response_schema(self, role):
        schema = protocol.progress_schema(
            super().response_schema(role),
            role,
            final=self.finish_requested,
            max_gaps=self.options["max_gaps"],
        )

        if self.adaptive and role == "pos_sentinel":
            schema["properties"]["gap_changes"] = gap_history.change_schema(self.options["max_gaps"])
        return schema

    def _invalidate_completion(self):
        """Any subsequent interaction invalidates the previous whole-task approval."""
        if self._completion_gaps is None:
            return
        self.belief.update(self._completion_gaps)
        self._completion_gaps = None
        self.completion_approved = None
        self.directive = self.pending_directive = None
        self.last_completion = {"status": "unknown", "evidence": [], "reason": "New interaction after approval."}
        self._log("completion_reopened", active_gap=self.belief["active_gap"])

    def reviewed_candidate(self, candidate, audit):
        if self.adaptive:
            gap_history.check(self, candidate, audit)
        return final_review.reviewed_candidate(self, candidate, audit)

    def _bounded_advice(self, report):
        """Shorten advisory prose only; retain verdicts, identifiers and evidence."""
        directive = report.get("directive")
        if not isinstance(directive, dict):
            return report
        properties = self.response_schema("pos_sentinel")["properties"]
        limits = properties["directive"]["properties"]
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
        schema = properties.get("completion")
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
        return final_review.verdict(self, report, payload)

    def _completion_observation(self, directive, completion):
        return final_review.observation(self, directive, completion)

    def _completion_payload(self, payload):
        return final_review.outcome_payload(payload)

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
            row["verification"] = (
                "executor model assertion with evidence-delivery validation; not ground truth"
            )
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
        failures = {kind for _, _, kind in motion_parts(r) if kind}
        for kind in ("dropped", "unreachable_or_path", "blocked", "tool_error", "motion_shortfall"):
            if kind in failures:
                return "contact_or_motion_shortfall" if kind == "blocked" else kind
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
                # A refused close can be Blocked before the first driver step.
                # Keep its cause without counting the attempt as executed.
                if r.error and r.summary.get("execution_check"):
                    kind = "execution_check"
                elif r.kwargs.get("dry_run"):
                    kind = "unreachable_or_path"
                else:
                    kind = self._motion_failure(r) or "tool_error"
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
        review_needed = (
            self.no_progress_cells >= 6 or self.failure_streak >= 2 or self.no_execution_cells >= 4
        )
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
            kw["prompt"] = review.progress_prompt(kw["prompt"], kw["role"], final=final)
            if self.adaptive and final and kw["role"] in ("pos_belief", "pos_repair"):
                kw["prompt"] += (
                    " Keep previous gap IDs, targets and entities through this final proposal, "
                    "even if they appear satisfied. The independent review resolves them."
                )
            if self.adaptive and kw["role"] == "pos_sentinel":
                changes = gap_history.changed(self, kw["payload"]["candidate"])
                if changes:
                    kw["payload"]["changed_gaps"] = changes
                    kw["prompt"] += (
                        " Account for EACH changed_gaps pair [kind,previous] in gap_changes. "
                        "Cite one delivered current evidence ID and explain how same-kind candidate "
                        "successor IDs preserve the obligation. Empty successors mean resolved, "
                        "requiring a current outcome image for achievements. At final review retain "
                        "completed gaps in the candidate for resolved_gaps. Reject unsupported changes."
                    )
            report = model_call(**kw)
            if kw["role"] != "pos_sentinel" or not isinstance(report, dict):
                return report
            if isinstance(report.get("completion"), str):
                try:
                    decoded = json.loads(report["completion"])
                except ValueError:
                    decoded = None
                if isinstance(decoded, dict):
                    report = copy.deepcopy(report)
                    report["completion"] = decoded
                    self._log("completion_json_string_decoded")
            if final:
                completion = self._completion_verdict(report, kw["payload"])
                self.completion_review_received = True
                report = copy.deepcopy(report)
                report["completion"] = completion
                if completion["status"] == "unknown":
                    report["directive"] = self._completion_observation(report.get("directive"), completion)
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
            return final_review.finish(self, context, completion)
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
