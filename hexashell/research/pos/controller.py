# Copyright 2026 PyRUA-Lean Contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted for the HexaShell native episode and robot feedback protocol.


"""Evidence-linked ProgressLite integration for a single native HexaShell episode.

The driver, model gateway and budget are owned by the episode. This module
never reads a simulator, dispatches a robot call or instantiates a second loop.
"""

from __future__ import annotations

import copy
from collections import deque

from ..execution import executed_close
from . import evidence, handoff, instructions, prompts, repeated_evidence
from .local_health import LocalHealth
from .local_progress import FIELDS, LocalProgress
from .memory import _bounded_public
from .persistence import PendingCheck
from .progress import ProgressLite
from .reasoning import LocalReasoning
from .recovery_outcome import RecoveryOutcome


class Pos(ProgressLite):
    """Register only the public action trace and pictures delivered to the policy."""

    def __init__(self, task, initial_images, log, *, visual=True, options=None, adaptive=False):
        super().__init__(task, initial_images, log, options)
        self.adaptive = adaptive
        self.visual_enabled = visual
        self.delivered_visual_packets = deque(maxlen=4)
        self.directive_sequence = None
        self.directive_epoch = None
        self.directive_revision = None
        self.review_feedback = None
        self.committed_review_feedback = None
        self.latest_feedback = None
        self.last_audited_directive = None
        self.recent_actions = deque(maxlen=4)
        self.latest_measurement = None
        self.measured_at = {}
        self.current_measurements = {}
        self.last_gripper = None
        self.previous_warnings = set()
        self.last_failure_sequence = None
        self.committed_sequence = None
        self.committed_epoch = None
        self.review_goal = None
        self.attempt_revision = None
        self.last_intent = None
        self.local_progress = LocalProgress()
        self.reasoning = LocalReasoning()
        self.instruction_parts = instructions.spans(self.task) if adaptive else {}
        self.recovery_outcome = RecoveryOutcome()
        self.pending_check = PendingCheck()
        self.initial_views = repeated_evidence.initial_views(self) if adaptive else frozenset()
        self.local_health = LocalHealth()
        self._standalone_attempts = None
        self.external_attempts = False
        self.effect_review = False
        self.audited_effect = None
        self.review_concern = None
        self._log("composition_initialized", visual=visual, options=self.options)

    def prompt(self):
        text = prompts.prompt(super().prompt(), visual=self.visual_enabled, adaptive=self.adaptive)
        if self.adaptive:
            text += """
Use POS_CONTEXT.local for provisional progress between audits. On multi-part tasks you can add
step.requirements=[{id,target,kind}] once, kind event (happened) or condition (must still hold).
step.focus selects a local item. step.report={id,image} links your claim to a current raw image ID.
For explicit center tolerances, step.center_check={id,instance_id,target_m:[x,y],tolerance_m} tracks a condition
from current measurements (optionally include z). Inspect active_question and center_checks before reporting.
Recheck all original_instruction_parts even when a subgoal disappears. A changed tactic alone does not
establish recovery. Use recovery_outcome and current evidence to check the result.
These notes never replace the task or approve completion. Compare the last question and dated
grip reports to newer evidence. Local recovery is advisory. Respect current execution checks first.
"""
        return text

    def tools(self, specs):
        tools = super().tools(specs)
        if self.adaptive:
            for tool in tools:
                fn = tool["function"]
                if fn["name"] == "python":
                    step = fn["parameters"]["properties"]["step"]
                    step["properties"].update(copy.deepcopy(FIELDS))
        return tools

    def has_current_image(self):
        return any(
            item["type"] == "image"
            and item["motion_epoch"] == self.motion_epoch
            and item.get("current_eligible")
            and ref in self.image_bytes
            for ref, item in self.evidence.items()
        )

    def _default_goal(self, eligible):
        if not self.adaptive:
            return super()._default_goal(eligible)
        # Keep the previous attempt in self.active for outcome attribution.
        # A new review can redirect the next attempt without rewriting history.
        if self.committed_sequence is None:
            return "task-root"
        if self.attempt_revision == self.revision and self.active in eligible and self.active != "task-root":
            return self.active
        if self.review_goal in eligible:
            return self.review_goal
        gap = self.belief["active_gap"]
        if gap and gap["type"] == "achievement" and gap["id"] in eligible:
            return gap["id"]
        return next((row["id"] for row in self.belief["achievement"]), "task-root")

    def begin_cell(self, step=None):
        self._invalidate_completion()
        super().begin_cell(step)
        if self.adaptive:
            self.local_progress.begin(self, step)
            self.attempt_revision = self.revision
            # Preserve explicit intent only. The normalised step also contains
            # defaults copied from the previous directive.
            self.last_intent = None
            if isinstance(step, dict):
                intent = {
                    key: self.current_step[key]
                    for key in ("expected", "missing")
                    if isinstance(step.get(key), str) and step[key].strip()
                }
                if intent:
                    self.last_intent = {
                        "goal": self.current_step["goal"],
                        "for_sequence": self.sequence + 1,
                        **intent,
                    }

    def _decision(self, *, final=False, shown=None):
        return handoff.decision(self, final=final, shown=shown)

    def bind_review(self, intervention):
        """Expose a current, committed suggestion alongside an advisory route.

        Only the next executor message reads this text. It never supplies a
        command, overrides a native check or changes the operation phase.
        """
        decision = intervention["next"]
        decision.pop("review", None)
        if (
            not self.adaptive
            or self.last_status != "committed"
            or self.committed_sequence != self.sequence
            or self.committed_epoch != self.motion_epoch
            or self.directive_sequence != self.sequence
            or self.directive_epoch != self.motion_epoch
            or self.directive_revision != self.revision
            or not self.directive
            or self.directive["goal_id"] not in self._eligible_goals()
            or self.directive["mode"] not in ("act", "observe", "recover")
        ):
            return
        # A reviewer can suggest how to inspect an occluded hand, but
        # cannot authorize a transfer or choose a new object for it.
        inspect_hold = (
            decision["reason"] in ("identity", "verify_hold", "verify_lift")
            and self.directive["mode"] == "observe"
            and (intervention.get("operation") or {}).get("phase") == "holding"
            and (intervention.get("object") or {}).get("status") == "missing"
        )
        if (
            not inspect_hold
            and decision["reason"]
            not in (
                "native",
                "knowledge_gap",
                "static",
                "cycle",
                "drift",
                "exploration_stall",
                "preview_loop",
                "belief_trapping",
                "multiple_instances",
            )
            or decision.get("check")
            or intervention.get("execution_checks")
            or (
                not inspect_hold and (intervention.get("unverified_reports") or intervention.get("held_pose"))
            )
            or intervention.get("placement_check")
        ):
            return
        decision["review"] = {
            "revision": self.revision,
            "goal_id": self.directive["goal_id"],
            "mode": self.directive["mode"],
            "next_step": self.directive["next_step"],
        }

    def executor_state(self, *, intervention=None):
        state = handoff.executor_state(self)
        if self.adaptive:
            local = self.local_progress.context(self)
            local.update(self.reasoning.context(self, intervention))
            if check := self.pending_check.context(self):
                local["persistent_check"] = check
            if self.instruction_parts:
                local["original_instruction_parts"] = self.instruction_parts.copy()
            if outcome := self.recovery_outcome.context(self):
                local["recovery_outcome"] = outcome
            if warning := self.local_health.context():
                local["recovery"] = warning
            if local:
                state["local"] = local
            if len(self.task) > 240:
                state["original_task"] = self.task
        return state

    def _standalone_attempt(self, records, error):
        """PoS alone has no Adaptive target selection or per-instance novelty signals."""
        from .attempts import AttemptTracker

        if self._standalone_attempts is None:
            self._standalone_attempts = AttemptTracker()
        views = tuple(
            sorted(
                (entry["label"], entry["sha256"])
                for entry in self.evidence.values()
                if entry["sequence"] == self.sequence
                and entry["type"] == "image"
                and entry["current_eligible"]
                and entry["capture_source"].get("current_camera_pixels")
            )
        )
        calls = [
            {
                "name": r.tool,
                "kwargs": r.kwargs,
                "summary": r.summary,
                "error": r.error,
                "stateful": r.stateful,
            }
            for r in records
        ]
        attempt = self._standalone_attempts.update(
            calls, goal=self.active, step=self.motion_epoch, evidence={"views": views}, error=error
        )
        self.observe_attempt(calls, attempt, views)

    def observe_attempt(self, records, attempt, views, reference=None):
        if not self.adaptive:
            return
        local = self.local_progress
        local.update_attempt(attempt, self.sequence)
        if attempt["progress"]["physical"]:
            self.reasoning.outcome = attempt["outcome"]
        gap = self.belief.get("active_gap")
        if not self.revision:
            # An unreviewed task root does not specify the kind of blockage.
            gap = {"id": local.focus or "task-root"}
            if (
                local.question
                and local.question["focus"] == local.focus
                and local.question["goal"] == attempt["goal"]
            ):
                gap["type"] = "epistemic"
        self.local_health.observe(
            records, attempt=attempt, sequence=self.sequence, gap=gap, views=views, reference=reference
        )
        warning = self.local_health.context()
        self.recovery_outcome.observe(self, attempt, warning, reference=reference)
        if warning:
            self._log("pos_local_recovery", warning=warning)

    def reviewed_candidate(self, candidate, audit):
        if self.adaptive:
            instructions.check(self, audit)
            repeated_evidence.check(self, audit)
        return super().reviewed_candidate(candidate, audit)

    def response_schema(self, role):
        schema = super().response_schema(role)
        if self.adaptive and self.finish_requested and role == "pos_sentinel":
            if self.instruction_parts:
                schema["properties"]["instruction_review"] = instructions.schema(self.instruction_parts)
            if self.initial_views:
                schema["properties"]["unchanged_explanation"] = {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 320,
                }
        if self.effect_review and role == "pos_sentinel" and not self.finish_requested:
            schema["properties"]["effect"] = {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "goal": {"type": "string", "maxLength": 160},
                    "status": {"type": "string", "enum": ["satisfied", "violated", "unknown"]},
                    "evidence": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                    "reason": {"type": "string", "minLength": 1, "maxLength": 240},
                },
                "required": ["goal", "status", "evidence", "reason"],
            }
        return schema

    def _effect(self, report, shown):
        """Effects are optional, have no authority over finish, and do not remove any obligations."""
        if not isinstance(report, dict) or not report.get("accepted"):
            return None
        effect = report.get("effect")
        if not self.active or not isinstance(effect, dict) or effect.get("goal") != self.active:
            return None
        return dict(
            self._completion_verdict(
                {"completion": effect}, {"evidence_delivery": {"attached_image_ids": shown}}
            ),
            goal=self.active,
            epoch=self.motion_epoch,
        )

    def before_request(self, model_call):
        if not self.pending:
            return ""
        revision = self.revision
        previous_gap = self.belief["active_gap"]
        if self.adaptive:
            self.directive = None

        self.audited_effect = None
        pending_effect = None

        def contract_call(**kwargs):
            nonlocal pending_effect
            # The tool already carries the entire schema. Keep its cross-array
            # constraint explicit without rendering a second schema in prose.
            if self.adaptive:
                shown = kwargs["payload"]["evidence_delivery"]["attached_image_ids"]
                kwargs["payload"] = {
                    **kwargs["payload"],
                    "decision": self._decision(final=self.finish_requested, shown=shown),
                }
                instructions.annotate(self, kwargs)
                repeated_evidence.annotate(self, kwargs, shown)
                if self.local_progress.items:
                    kwargs["payload"]["executor_checklist_unverified"] = self.local_progress.context(self)[
                        "executor_requirements"
                    ]
                    kwargs["prompt"] += (
                        " Checklist items are executor hypotheses. Check the original task independently."
                    )
                kwargs["prompt"] += (
                    "\nDecision references link to delivered evidence only. Intent and reviewer concerns are "
                    "unverified. Reconcile the previous gaps with the actual observations."
                    f"\nTotal world records <= {self.options['max_records']}. Use the tool schema. "
                    "Prefer a few short task-relevant facts, gaps and evidence IDs. "
                    "Keep every unresolved obligation. Omit background objects."
                )
            else:
                kwargs["prompt"] += self.response_contract(kwargs["role"])
            if self.visual_enabled:
                # Same delivered evidence for belief, repair and independent
                # review. This is an input bridge, never a world-state rewrite.
                kwargs["payload"] = {**kwargs["payload"], "openvl_pos_handoff": self.visual_handoff()}
            assess = (
                self.adaptive
                and self.effect_review
                and not self.finish_requested
                and kwargs["role"] == "pos_sentinel"
            )
            if assess:
                kwargs["prompt"] += (
                    " Audit task_progress.active separately in effect={goal,status,evidence,reason}."
                    " Satisfied means that exact achievement is visibly established, including the whole"
                    " task for a root goal. Use only attached current raw image IDs. For ambiguous"
                    " identity, occlusion or projected geometry alone report unknown. Preserve open goals."
                )
            report = model_call(**kwargs)
            if assess:
                pending_effect = self._effect(report, shown)
            return report

        attempted_evidence = list(self.pending)
        try:
            context = super().before_request(contract_call)
        finally:
            if self.revision == revision:
                restored = [
                    eid for eid in attempted_evidence if eid in self.evidence and eid not in self.pending
                ]
                self.pending = restored + self.pending
                if restored:
                    self._log(
                        "fusion_uncommitted_evidence_retained",
                        evidence_ids=restored,
                        status=self.last_status,
                        sequence=self.sequence,
                        motion_epoch=self.motion_epoch,
                        original_ids_and_source_times_unchanged=True,
                    )
        if self.revision > revision:
            if self.adaptive:
                latest = self.transitions[-1] if self.transitions else {}
                if (
                    self.belief["active_gap"] != previous_gap
                    or latest.get("sequence") == self.sequence
                    and latest.get("progress")
                ):
                    self.local_health.reset()
                    self.local_progress.question = None
            if pending_effect and self.last_status == "committed":
                # A renamed or still open gap is not an independently achieved subgoal.
                open_ids = {row["id"] for row in self.belief["achievement"]}
                goal = pending_effect["goal"]
                if pending_effect["status"] == "satisfied" and (
                    goal in open_ids or goal in ("task-root", "a-root") and open_ids
                ):
                    pending_effect = None
                self.audited_effect = pending_effect
                if pending_effect and pending_effect["status"] == "satisfied":
                    self.reasoning.audit = dict(goal=goal, sequence=self.sequence, epoch=self.motion_epoch)
            self.committed_sequence = self.sequence
            self.committed_epoch = self.motion_epoch
            if self.adaptive:
                if (self.directive or {}).get("goal_id") not in (None, self.active):
                    self.local_health.reset()
                self.last_intent = None
                self.review_goal = (self.directive or {}).get("goal_id")
        return context

    def response_contract(self, role):
        return prompts.response_contract(role, self.response_schema(role), self.options["max_records"])

    def _log(self, event, **data):
        # These are existing component diagnostics, not new observations or facts.
        super()._log(event, **data)
        if event == "progress_directive":
            # A belief commit does not necessarily install a new directive.
            self.directive_sequence = self.sequence
            self.directive_epoch = self.motion_epoch
            self.directive_revision = self.revision
            self.last_audited_directive = copy.deepcopy(data.get("directive"))
        if self.adaptive and event == "audit_rejected":
            audit = data.get("audit")
            if (
                isinstance(audit, dict)
                and audit.get("accepted") is False
                and not self._protocol_issues(audit, "pos_sentinel")
            ):
                # A malformed repair must not bury the independent reviewer's
                # concern. Never publish the rejected proposal or directive.
                self.review_concern = {
                    "sequence": self.sequence,
                    "motion_epoch": self.motion_epoch,
                    "issues": [str(issue)[:300] for issue in audit["issues"][:2]],
                }
        if event in {"committed", "maintenance_degraded"}:
            audit = data.get("audit") or {}
            issues = (audit.get("issues") if event == "committed" else data.get("issues")) or []
            self.review_feedback = {
                "sequence": self.sequence,
                "motion_epoch": self.motion_epoch,
                "revision": self.revision,
                "status": "committed" if event == "committed" else data.get("status"),
                "issues": [str(x)[:800] for x in issues[:8]],
                "omitted_issues": max(0, len(issues) - 8),
                "verification": "Reviewer/validator diagnostics; not physical facts or a replacement belief.",
            }

            if event == "committed":
                self.committed_review_feedback = copy.deepcopy(self.review_feedback)
                self.review_concern = None

    def _feedback(self, result, records):
        # Motion is already recorded by the original PoS before this method.
        # Retain the auditor's output, but stop presenting it as the NEXT action.
        moved = self.directive_epoch != self.motion_epoch
        if self.directive is not None and (
            moved or (self.adaptive and self.directive_sequence != self.sequence)
        ):
            self.last_audited_directive = copy.deepcopy(self.directive)
            self.directive = None
            self._log(
                "directive_archived",
                source_epoch=self.directive_epoch,
                current_epoch=self.motion_epoch,
                reason="new_motion_feedback" if moved else "new_observation",
            )
        feedback = super()._feedback(result, records)
        feedback["historical_controller_directive"] = (
            copy.deepcopy(self.last_audited_directive)
            if moved or (self.adaptive and not self.directive)
            else None
        )
        feedback["controller_directive_source"] = {
            "sequence": self.directive_sequence,
            "motion_epoch": self.directive_epoch,
            "revision": self.directive_revision,
            "applicable_to_current_epoch": not moved and (not self.adaptive or bool(self.directive)),
        }
        return feedback

    def decision_context(self):
        return handoff.decision_context(self)

    def visual_handoff(self):
        return handoff.visual_handoff(self)

    def runtime_context(self):
        return handoff.runtime_context(self)

    def after_cell(self, text, records, images=(), *, error=None, visual=None, tool_name="python"):
        """Commit feedback once. Image source.call is local to this list of calls."""
        records = evidence.public_calls(records, len(self.records))
        self.records.extend(records)
        self._invalidate_completion()
        self.sequence += 1
        if self.last_intent and self.last_intent["for_sequence"] != self.sequence:
            self.last_intent = None
        latest = max((i for i, r in enumerate(records) if r.stateful), default=-1)
        if latest >= 0:
            self.motion_epoch += 1
            for kind in ("states", "relations"):
                for row in self.belief["world"][kind]:
                    if row["status"] == "current":
                        row["status"] = "uncertain"

        public = {"stdout": text}
        if error:
            public["error"] = error
        self.important_event |= any(evidence.has_gripper_report(r.tool, r.summary) for r in records)
        self.schedule.manipulation_started |= any(executed_close(r) for r in records)

        delivered = evidence.delivered_images(images, records, latest)
        actions = evidence.public_actions(records)
        self.last_actions = _bounded_public(actions)

        self._observe(tool_name, public, actions, delivered)
        self._log("observation", evidence_ids=list(self.pending), motion_epoch=self.motion_epoch)
        progress = self._feedback(error, records)
        self.delivered_image_calls = {
            item["capture_source"]["public_call"]
            for item in self.evidence.values()
            if item["type"] == "image"
            and item["motion_epoch"] == self.motion_epoch
            and item["current_eligible"]
            and "public_call" in item["capture_source"]
        }
        progress.update(
            metadata_warnings=self.metadata_warnings,
            current_outcome_image_calls=sorted(self.delivered_image_calls),
        )
        self._log("progress_feedback", feedback=progress)
        self.current_step = None
        self.metadata_warnings = []

        visual = visual or {}
        if self.visual_enabled:
            evidence.link_visual_evidence(self, visual)
        evidence.record_feedback(self, progress)
        evidence.record_reports(self, records, latest, visual)
        if self.adaptive:
            self.local_progress.observe(self, records)
            self.reasoning.observe(self, records)
            if not self.external_attempts:
                self._standalone_attempt(records, error)
        return evidence.progress_summary(self, progress)
