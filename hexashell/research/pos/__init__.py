# Copyright 2026 PyRUA-Lean Contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted for the HexaShell native episode and robot feedback protocol.


"""Evidence-linked ProgressLite integration for a single native HexaShell episode.

The driver, model gateway and budget are owned by the episode. This module
never reads a simulator, dispatches a robot call or instantiates a second loop.
"""

from __future__ import annotations

import copy
import json
from collections import deque
from dataclasses import dataclass

from .memory import _bounded_public
from .progress import ProgressLite

_PUBLIC_CALL_LIMIT = 40

VISUAL_KEYS = (
    "routed_perception",
    "source",
    "image_contexts",
    "visual_images",
    "visual_geometry_context",
    "binding_ids",
    "candidates",
    "error",
    "automatic_multiview_geometry",
    "measurement_evidence",
)


@dataclass(frozen=True)
class PublicCall:
    index: int
    tool: str
    kwargs: dict
    summary: dict
    error: str | None
    stateful: bool

    @property
    def ok(self):
        return not self.error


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
        self.effect_review = False
        self.audited_effect = None
        self.review_concern = None
        self._log("composition_initialized", visual=visual, options=self.options)

    def prompt(self):
        text = (
            super().prompt()
            + """
# Task progress and evidence
Read COMPOSITE_HANDOFF with the last POS_CONTEXT, active gap, recent actions and review feedback.
After motion an older directive is historical. Preserve unfinished task obligations. If a review
fails, use newer public feedback, retain uncertainty and avoid repeating an action blindly.
POS_CONTEXT is the last audited belief. Its gaps may predate later actions. COMPOSITE_HANDOFF
reports newer public results, including measurement estimates and gripper feedback. Use reports
only for their stated time and scope. A historical measurement cannot certify the current pose.
Optional python step={goal,phase,expected} records changes of intent. Use an achievement ID or
task-root as goal. Describe an unresolved observation as missing, and a new approach as change.
Moving does not verify grasping, holding does not identify the object, and release does not
verify placement. Check actual results before dependent actions. To support a claim, show a
current unannotated camera image with robot.look() after the last motion. A success claim needs
independent review of every original obligation. The benchmark controls automatic termination.
"""
        )
        if self.visual_enabled:
            text += """
Use openvl_pos_handoff to connect a decision to a delivered image. Candidate scores are hypotheses.
Crops retain source time. Projections on a plane are conditional on its height. Verify these
assumptions, preserve source IDs and inspect missing values before numerical calculations.
"""
        if self.adaptive:
            text += """
Local progress and evidence update after each tool. Start from the task and images.
Use task-root until a reviewed subgoal is available. An independent review may run
after a current measurement, failure or stalled progress. Use fresh action feedback.
After motion the executor view omits old world records. Keep the goal, but recheck
identities and relative placements before acting on old coordinates. A release_check
lists unverified releases by arm. For need_view, show a fresh unobstructed robot.look()
after withdrawal. For inspect_view, compare the intended instance and destination in
the listed images. If displaced, remeasure both before correction. If obscured, keep
the gap open and change view. A release or an image alone cannot establish placement.
When adaptive.next.review is present, compare that reviewed suggestion against
the native constraints before the next cell. It supplies no motion authorization.
Read decision with belief.
Compare the open goal and knowledge gaps with newer
results before choosing an action. Check the previous expectation against what
actually happened. Treat intent and reviewer concerns as questions, never as
evidence. If a critical fact is still missing, target that fact in your next
observation. A newer result supersedes any previous next-step advice.
"""
        return text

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
        super().begin_cell(step)
        if self.adaptive:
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
        """Link the last accepted gaps to public observations without inferring their meaning."""
        eligible = self._eligible_goals()
        goal = self._default_goal(eligible)
        decision = {
            "reviewed_through": self.committed_sequence,
            "goal": {"id": goal, "target": eligible[goal][:240]},
            "open_goals": [row["id"] for row in self.belief["achievement"]] if self.revision else [goal],
            "motion_epoch": self.motion_epoch,
        }
        gap = self.belief["active_gap"]
        if gap and gap["type"] == "epistemic":
            decision["reviewed_question"] = next(
                row["target"] for row in self.belief["epistemic"] if row["id"] == gap["id"]
            )
            # A reviewer may name the active question instead of an achievement.
            # Retain only its information need, never the misaddressed action.
            advice = self.pending_directive or {}
            if (
                not final
                and self.committed_sequence == self.sequence
                and self.last_status == "committed"
                and advice.get("mode") == "observe"
                and advice.get("goal_id") == gap["id"]
                and advice.get("decision_critical_missing")
            ):
                decision["observation_focus"] = advice["decision_critical_missing"]
        if self.review_concern:
            decision["unverified_review_concern"] = {
                **copy.deepcopy(self.review_concern),
                "newer_feedback": self.review_concern["sequence"] != self.sequence,
            }
        if not final and self.last_intent and self.last_intent["goal"] == goal:
            decision["executor_intent"] = copy.deepcopy(self.last_intent)
        # pending is consumed during a maintenance call. Use registered source
        # times so repair and review still see the same delta as the executor.
        if self.committed_sequence != self.sequence:
            sources = {}
            for ref, entry in reversed(self.evidence.items()):
                if self.committed_sequence is not None and entry["sequence"] <= self.committed_sequence:
                    break
                if entry["motion_epoch"] != self.motion_epoch:
                    break
                if entry["type"] == "image":
                    if (
                        entry["current_eligible"]
                        and ref in self.image_bytes
                        and (shown is None or ref in shown)
                    ):
                        sources.setdefault(entry["label"][:64], ref)
                elif entry["sequence"] == self.sequence:
                    decision["latest_result"] = ref
            decision["unreviewed_images"] = list(sources.values())[:4]
            for key, record in (
                ("motion", self.recent_actions[-1] if self.recent_actions else None),
                ("measurement", None if final else self.latest_measurement),
            ):
                if not record or record["motion_epoch"] != self.motion_epoch:
                    continue
                entry = self.evidence.get(record["evidence_id"])
                if (
                    entry
                    and record.get("current_eligible", True)
                    and (self.committed_sequence is None or entry["sequence"] > self.committed_sequence)
                ):
                    decision["unreviewed_" + key] = record["evidence_id"]
        return decision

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
        inspect_hold = (decision["reason"] in ("identity", "verify_hold", "verify_lift") and self.directive["mode"] == "observe"
                        and (intervention.get("operation") or {}).get("phase") == "holding"
                        and (intervention.get("object") or {}).get("status") == "missing")
        if (
            not inspect_hold and decision["reason"] not in (
                "native", "knowledge_gap", "static", "cycle", "drift",
                "exploration_stall", "preview_loop", "belief_trapping", "multiple_instances",
            )
            or decision.get("check")
            or intervention.get("execution_checks")
            or (not inspect_hold and (intervention.get("unverified_reports") or intervention.get("held_pose")))
            or intervention.get("placement_check")
        ):
            return
        decision["review"] = dict(
            revision=self.revision,
            goal_id=self.directive["goal_id"],
            mode=self.directive["mode"],
            next_step=self.directive["next_step"],
        )

    def executor_state(self):
        state = self.context()
        if self.adaptive:
            # The full delivery ledger is for the reviewer. Its IDs alone do
            # not establish a fact, and grow with every observation.
            state.pop("evidence_review", None)
            state["decision"] = self._decision()
            if self.committed_epoch is not None and self.committed_epoch != self.motion_epoch:
                # Keep the complete belief for independent review. In the
                # executor view even an entity name can encode a stale pose.
                world = state["belief"].pop("world")
                state["historical_world"] = {
                    "motion_epoch": self.committed_epoch,
                    "entity_ids": [entity["id"] for entity in world["entities"]],
                }
            if not self.revision and self.last_status == "uninitialized":
                state["status"] = "local_tracking"
        return state

    def response_schema(self, role):
        schema = super().response_schema(role)
        if self.effect_review and role == "pos_sentinel" and not self.finish_requested:
            schema["properties"]["effect"] = {
                "type": "object", "additionalProperties": False,
                "properties": {
                    "goal": {"type": "string", "maxLength": 160},
                    "status": {"type": "string", "enum": ["satisfied", "violated", "unknown"]},
                    "evidence": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                    "reason": {"type": "string", "minLength": 1, "maxLength": 240}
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
        return dict(self._completion_verdict({"completion": effect}, {
            "evidence_delivery": {"attached_image_ids": shown}
        }), goal=self.active, epoch=self.motion_epoch)

    def before_request(self, model_call):
        if not self.pending:
            return ""
        revision = self.revision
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
            assess = (self.adaptive and self.effect_review and not self.finish_requested
                      and kwargs["role"] == "pos_sentinel")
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
            if pending_effect and self.last_status == "committed":
                # A renamed or still open gap is not an independently achieved subgoal.
                open_ids = {row["id"] for row in self.belief["achievement"]}
                goal = pending_effect["goal"]
                if pending_effect["status"] == "satisfied" and (
                    goal in open_ids or goal in ("task-root", "a-root") and open_ids
                ):
                    pending_effect = None
                self.audited_effect = pending_effect
            self.committed_sequence = self.sequence
            self.committed_epoch = self.motion_epoch
            if self.adaptive:
                self.last_intent = None
                self.review_goal = (self.directive or {}).get("goal_id")
        return context

    def response_contract(self, role):
        """Render existing structural limits; do not normalize the returned report."""
        schema = self.response_schema(role)
        constraints = {}

        def visit(node, path):
            row = {
                key: copy.deepcopy(node[key])
                for key in ("required", "additionalProperties", "maxLength", "maxItems")
                if key in node
            }
            if row:
                constraints[path] = row
            for name, child in node.get("properties", {}).items():
                visit(child, path + "." + name)
            if "items" in node:
                visit(node["items"], path + "[]")

        visit(schema, "payload")
        return "\nCOMPOSITE_RESPONSE_CONTRACT\n" + json.dumps(
            {
                "role": role,
                "constraints": constraints,
                "combined_world_record_limit": self.options["max_records"],
                "instruction": "Submit exactly one submit_harness_state call with one payload object. "
                "Use every required field and no undeclared field. Keep bounded prose well below "
                "maxLength by summarizing before submission; do not emit a long narrative in target "
                "or directive. Preserve unresolved obligations, physical uncertainty and evidence IDs. "
                "These are the existing schema limits, not permission to omit facts, invent evidence "
                "or downgrade an unsupported physical claim silently. The original validator and "
                "independent audit still decide acceptance; no host-side truncation or coercion.",
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )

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
        gap = self.belief.get("active_gap")
        target = (
            next((g["target"] for g in self.belief.get(gap["type"], []) if g["id"] == gap["id"]), None)
            if gap
            else None
        )
        context = {
            "belief_revision": self.revision,
            "observation_sequence": self.sequence,
            "committed_sequence": self.committed_sequence,
            "belief_updated_for_latest_feedback": self.committed_sequence == self.sequence
            and self.last_status == "committed",
            "belief_reference": {
                "context": "POS_CONTEXT",
                "revision": self.revision,
                "world_record_counts": {k: len(v) for k, v in self.belief["world"].items()},
                "note": "Full belief remains in original PoS context; this handoff does not repeat it or re-audit it.",
            },
            "maintenance_feedback": copy.deepcopy(self.review_feedback),
            "last_committed_review": copy.deepcopy(self.committed_review_feedback),
            "active_gap": copy.deepcopy(gap),
            "gap_target": target,
            "unfinished_goals": copy.deepcopy(self.belief["achievement"]),
            "decision_critical_missing": copy.deepcopy(self.belief["epistemic"]),
            "directive": copy.deepcopy(self.directive) if self.directive_epoch == self.motion_epoch else None,
            "historical_directive": copy.deepcopy(self.last_audited_directive)
            if self.directive_epoch != self.motion_epoch or (self.adaptive and not self.directive)
            else None,
            "directive_source": {
                "sequence": self.directive_sequence,
                "motion_epoch": self.directive_epoch,
                "revision": self.directive_revision,
                "same_observation_sequence": self.directive_sequence == self.sequence,
                "same_motion_epoch": self.directive_epoch == self.motion_epoch,
                "note": "Historical advisory output when versions differ; compare newer feedback before using it.",
            },
            "directive_motion_epoch": self.directive_epoch,
            "current_motion_epoch": self.motion_epoch,
            "latest_feedback": copy.deepcopy(self.latest_feedback),
            "recent_action_feedback": copy.deepcopy(list(self.recent_actions)),
            "task_progress": {
                "active": self.active,
                "subgoals": {
                    k: {
                        f: copy.deepcopy(v[f])
                        for f in ("status", "attempts", "last_phase", "current_evidence")
                        if f in v
                    }
                    for k, v in self.goals.items()
                },
            },
            "last_failure": copy.deepcopy(self.last_failure),
            "last_failure_source_sequence": self.last_failure_sequence,
            "verification": "Public feedback and fallible component outputs; no new evidence, physical inference or action gate. Historical failures are not proof of current failure.",
        }

        if self.visual_enabled:
            context["openvl_pos_handoff"] = self.visual_handoff()

        return context

    def visual_handoff(self):
        packets = []
        for source in self.delivered_visual_packets:
            row = copy.deepcopy(source)
            row["registered_observation"] = row["evidence_id"] in self.evidence
            row["same_motion_epoch"] = row["motion_epoch"] == self.motion_epoch
            # Delivery freshness is historical metadata. A new robot action
            # invalidates reuse; re-reading this handoff never refreshes it.
            row["current_image_evidence_ids"] = [
                link["pos_evidence_id"]
                for link in row["image_links"]
                if row["same_motion_epoch"]
                and link["eligible_at_delivery"]
                and link["pos_evidence_id"] in self.evidence
                and self.evidence[link["pos_evidence_id"]].get("current_eligible", False)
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
                    and self.measured_at.get(identity, packet["sequence"]) == packet["sequence"]
                    and identity not in seen
                )
                seen.add(identity)
        return {
            "scope": "Delivered OpenVL metadata only; not an alternative belief or new observation.",
            "latest_motion_epoch": self.motion_epoch,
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

    def runtime_context(self):
        """Project the latest public results alongside the reviewed task gaps."""
        view = self.decision_context()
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
        if self.adaptive:
            progress = handoff["task_progress"]
            progress["last_executor_goal"] = progress.pop("active")
            eligible = self._eligible_goals()
            progress["subgoals"] = {k: v for k, v in progress["subgoals"].items() if k in eligible}
        if self.committed_sequence is None:
            handoff["update"] = "No audit committed yet. Use public evidence."
        elif self.committed_sequence != self.sequence:
            handoff["update"] = "The audited gaps predate newer feedback. Compare the public results below."
        if view["directive"]:
            handoff["directive"] = {**view["directive"], "source_sequence": self.directive_sequence}
        for key in ("maintenance_feedback", "last_committed_review"):
            review = view[key]
            if (
                not review
                or not review["issues"]
                or (key == "last_committed_review" and review == self.review_feedback)
            ):
                continue
            handoff[key] = {k: review[k] for k in ("sequence", "status", "issues", "omitted_issues")}

        if self.recent_actions:
            motion = self.recent_actions[-1]
            handoff["latest_motion"] = {
                k: motion[k] for k in ("evidence_id", "motion_epoch", "action_outcomes")
            }
        if self.last_gripper and (
            not self.recent_actions or self.last_gripper["motion_epoch"] != self.motion_epoch
        ):
            handoff["historical_gripper_report"] = self.last_gripper
        if self.last_failure:
            # A prior failure is not evidence that the latest attempt failed.
            handoff["last_failure"] = {
                "sequence": self.last_failure_sequence,
                "type": self.last_failure["type"],
                "call": self.last_failure.get("call"),
            }
            if self.last_failure_sequence == self.sequence:
                handoff["recovery_guidance"] = self.latest_feedback["recovery_guidance"]
        if self.latest_feedback and self.latest_feedback["strategy_review_required"]:
            handoff["cells_without_verified_progress"] = self.no_progress_cells

        if self.latest_measurement and self.latest_measurement["evidence_id"] in self.evidence:
            estimate = self.latest_measurement.copy()
            if estimate["motion_epoch"] != self.motion_epoch or not estimate["current_eligible"]:
                estimate = {
                    k: estimate[k]
                    for k in ("call", "evidence_id", "motion_epoch", "step", "label", "id", "error", "found")
                    if k in estimate
                }
                estimate["current_eligible"] = False
            handoff["latest_measurement"] = estimate
        if self.visual_enabled:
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
        if self.effect_review:
            # The adaptive route already states the next action. Keep source IDs,
            # actual outcomes and uncertainty here, without replaying old commands.
            handoff.pop("recovery_guidance", None)
            motion = handoff.get("latest_motion")
            if motion:
                motion["action_outcomes"] = [
                    dict(call=a["call"], tool=a["tool"], error=(a.get("error") or "")[:160],
                         feedback={k: v for k, v in a["feedback"].items()
                                   if k in ("arm", "reached", "blocked", "dropped", "holding", "opening",
                                            "goal", "width_m", "steps_used", "release_report", "associations")})
                    for a in motion["action_outcomes"][-4:]
                ]
            if "latest_measurement" in handoff:
                handoff["latest_measurement"].pop("notes", None)
        return "COMPOSITE_HANDOFF\n" + json.dumps(
            handoff, ensure_ascii=False, default=str, separators=(",", ":")
        )

    def _record_reports(self, records, last_motion, visual):
        """Expose measurements and actuation in call order without modifying audited world facts."""
        eid = f"obs-{self.sequence}"
        if last_motion >= 0:
            self.current_measurements.clear()
        for i, record in enumerate(records):
            if record.tool not in ("measure", "openvl_remeasure", "openvl_locate_candidate", "locate_candidate"):
                continue
            summary = record.summary
            if summary.get("id"):
                # A native Thing remeasurement may have no OpenVL binding.
                self.measured_at[summary["id"]] = self.sequence
            eligible = i > last_motion and record.ok and summary.get("found") is True
            links = [
                m for m in visual.get("measurement_evidence", []) if m.get("instance_id") == summary.get("id")
            ]
            if "current_at_measurement" in summary:
                eligible = eligible and summary["current_at_measurement"] is True
            # A successful native lookup cannot refresh an older OpenVL mask.
            if links:
                eligible = eligible and links[-1].get("current_eligible") is True
            self.latest_measurement = {
                "call": record.index,
                "evidence_id": eid,
                "motion_epoch": self.motion_epoch,
                "current_eligible": eligible,
                **{
                    k: summary[k]
                    for k in (
                        "id",
                        "found",
                        "label",
                        "size",
                        "center_xyz",
                        "top",
                        "on",
                        "on_z",
                        "grip_yaw",
                        "step",
                        "err_mm",
                        "warning",
                        "notes",
                    )
                    if k in summary
                },
            }
            if record.error:
                self.latest_measurement["error"] = record.error
            # A failed refresh revokes this ID only. Keep the call as well as
            # the observation ID: one Python cell can measure several Things.
            if self.adaptive and (identity := summary.get("id")):
                if eligible and i >= len(records) - _PUBLIC_CALL_LIMIT:
                    self.current_measurements[identity] = self.latest_measurement
                else:
                    self.current_measurements.pop(identity, None)
        for outcome in self.latest_feedback["action_outcomes"]:
            if outcome["tool"] == "gripper":
                self.last_gripper = {"evidence_id": eid, "motion_epoch": self.motion_epoch, **outcome}

    def after_cell(self, text, records, images=(), *, error=None, visual=None, tool_name="python"):
        """Commit feedback once. Image source.call is local to this list of calls."""
        base = len(self.records)
        trace = []
        for i, r in enumerate(records):
            params = _bounded_public(r.get("kwargs") or {})
            trace.append(
                PublicCall(
                    base + i,
                    r["name"],
                    params,
                    _bounded_public(r.get("summary") or {}),
                    r.get("error"),
                    bool(r.get("stateful")) and not params.get("dry_run", False),
                )
            )
        self.records.extend(trace)
        records = trace
        self.sequence += 1
        if self.last_intent and self.last_intent["for_sequence"] != self.sequence:
            self.last_intent = None
        moved = any(r.stateful for r in records)
        if moved:
            self.motion_epoch += 1
            for kind in ("states", "relations"):
                for row in self.belief["world"][kind]:
                    if row["status"] == "current":
                        row["status"] = "uncertain"

        public = {"stdout": text}
        if error:
            public["error"] = error
        self.important_event |= any(r.tool == "gripper" for r in records)
        self.schedule.manipulation_started |= any(
            r.stateful and r.kwargs.get("opening", r.kwargs.get("grip")) in ("close", 0) for r in records
        )

        latest = max((i for i, r in enumerate(records) if r.stateful), default=-1)
        delivered = []
        for label, data, source in images:
            meta = copy.deepcopy(source or {})
            meta.pop("public_call", None)
            call = meta.get("call")
            if call is not None:
                if type(call) is not int or call <= latest or call >= len(records) or not records[call].ok:
                    meta["current_at_delivery"] = False
                elif call >= 0:
                    meta["public_call"] = records[call].index
            delivered.append((label, data, meta))
        actions = [
            {
                "index": getattr(r, "index", None),
                "tool": r.tool,
                "kwargs": r.kwargs,
                "summary": r.summary,
                "error": getattr(r, "error", None),
            }
            for r in records
        ][-_PUBLIC_CALL_LIMIT:]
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
        if self.visual_enabled:
            self._link_visual_evidence(visual or {})
        # Copy only outcomes already published by the original ProgressLite.
        # Do not query the backend, inspect simulator state or manufacture gaps.
        if isinstance(progress, dict) and progress:
            feedback = {
                k: copy.deepcopy(progress[k])
                for k in (
                    "active_subgoal",
                    "action_outcomes",
                    "last_failure",
                    "recovery_guidance",
                    "strategy_review_required",
                    "no_observed_subgoal_progress_cells",
                )
                if k in progress
            }
            feedback.update(
                sequence=self.sequence, motion_epoch=self.motion_epoch, evidence_id="obs-" + str(self.sequence)
            )
            self.latest_feedback = feedback
            if feedback.get("action_outcomes"):
                self.recent_actions.append(
                    {
                        k: copy.deepcopy(feedback[k])
                        for k in ("sequence", "motion_epoch", "evidence_id", "action_outcomes", "last_failure")
                    }
                )
            if feedback.get("last_failure"):
                self.last_failure_sequence = self.sequence

        self._record_reports(records, latest, visual or {})
        entry = self.evidence.get("obs-" + str(self.sequence))
        if entry:
            payload = json.loads(entry["text"])
            payload["task_progress"] = {
                k: progress[k]
                for k in ("active_subgoal", "last_failure", "strategy_review_required", "subgoals")
            }
            if self.review_feedback:
                payload["component_review_feedback"] = self.review_feedback
                payload["last_committed_review"] = self.committed_review_feedback
            entry["text"] = json.dumps(payload, ensure_ascii=False, default=str)
        # Keep the full event in the trace. The detailed handoff is refreshed
        # independently for the next executor request.
        short = {
            key: progress[key]
            for key in (
                "active_subgoal",
                "last_failure",
                "recovery_guidance",
                "strategy_review_required",
                "metadata_warnings",
                "current_outcome_image_calls",
            )
        }
        # Metadata warnings are advisory. Keep the complete event log, but
        # avoid appending the same warning to every tool turn in the history.
        warnings = short["metadata_warnings"]
        short["metadata_warnings"] = [w for w in warnings if w["kind"] not in self.previous_warnings]
        self.previous_warnings = {w["kind"] for w in warnings}
        short = {key: value for key, value in short.items() if value}
        return "TASK_PROGRESS\n" + json.dumps(short, ensure_ascii=False, default=str, separators=(",", ":"))

    def _link_visual_evidence(self, visual):
        packet = {k: copy.deepcopy(visual[k]) for k in VISUAL_KEYS if k in visual}
        contexts = []
        for ref in self.pending:
            item = self.evidence[ref]
            if item["sequence"] != self.sequence or item["type"] != "image":
                continue
            source = item["capture_source"]
            if source:
                contexts.append({"pos_evidence_id": ref, "openvl_source": source})
        # A Python error alone is already in action feedback. It must not evict
        # a real measurement from the four-packet visual history.
        if packet.keys() - {"error"} or contexts:
            eid = "obs-" + str(self.sequence)
            # Keep small semantic links ahead of verbose metadata. Previously
            # only a potentially truncated observation text reached PoS; the
            # root handoff did not carry these visual/source links at all.
            kinds = []
            if packet.get("routed_perception"):
                kinds.append("candidate_or_routing_feedback")
            if packet.get("visual_geometry_context"):
                kinds.append("calibration_with_conditional_projection")
            if contexts:
                kinds.append("delivered_images")
            if packet.get("automatic_multiview_geometry"):
                kinds.append("automatic_calibrated_surface")
            compact = {
                "evidence_id": eid,
                "sequence": self.sequence,
                "motion_epoch": self.motion_epoch,
                "delivered_metadata_keys": list(packet),
                "evidence_kinds": kinds,
                "image_links": [
                    {
                        "pos_evidence_id": c["pos_evidence_id"],
                        "source": copy.deepcopy(c["openvl_source"]),
                        "eligible_at_delivery": self.evidence[c["pos_evidence_id"]].get(
                            "current_eligible", False
                        ),
                    }
                    for c in contexts
                ],
                "calibration_image_ids": [
                    c.get("image_id")
                    for c in packet.get("visual_geometry_context", [])
                    if isinstance(c, dict) and c.get("image_id")
                ],
                "calibration_ids_are_not_automatically_delivered_pixels": True,
                "automatic_geometry": [
                    {
                        k: copy.deepcopy(g[k])
                        for k in (
                            "measurement_id",
                            "status",
                            "reason",
                            "source_step",
                            "views",
                            "accepted_matches",
                            "matcher_inference_calls",
                            "current_eligible",
                            "geometry",
                            "median_conditioning_sigma_m",
                        )
                        if k in g
                    }
                    for g in packet.get("automatic_multiview_geometry", [])[-8:]
                ],
            }
            if packet.get("measurement_evidence"):
                compact["measurement_evidence"] = copy.deepcopy(packet["measurement_evidence"][-8:])
                kinds.append("measurement_source")
            self.delivered_visual_packets.append(compact)
            self._log("fusion_evidence_linked", **compact)
            entry = self.evidence.get(eid)
            bridge = {
                "delivered_visual_results": packet,
                "image_links": contexts,
                "interpretation": "Candidate regions are hypotheses. Crops retain source time and local pixels; they are not world targets. Executor reflections do not update world facts.",
            }
            # Bound the public metadata without losing the registered evidence ID.
            text = json.dumps(bridge, ensure_ascii=False, default=str)
            if len(text) > 10000:
                bridge = {"image_links": contexts, "visual_metadata_truncated": True, "details": text[:8000]}
            if entry:
                payload = json.loads(entry["text"])
                payload["openvl_evidence"] = bridge
                entry["text"] = json.dumps(payload, ensure_ascii=False, default=str)
            self._log("visual_evidence_linked", evidence_id=eid, **bridge)
