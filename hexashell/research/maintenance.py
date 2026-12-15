"""Budgeted PoS inference through the episode's existing model connection.

Adapted from PyRUA-Lean's openai_runtime. The state reviewer never receives
the executor's tools. Only validated belief updates enter the next decision.
"""

from __future__ import annotations

import base64
import copy
import json
import math
import re
import time

from ..runtime.llm import GatewayError
from . import request_limit

_EFFECT_REVIEWS = frozenset({"placement_check", "lift_mismatch", "effect_mismatch", "dropped", "empty_grasp",
                             "blocked", "blocked_descent", "missing_descent"})


def _repeated_check(intervention):
    """A precondition still blocking the same hand, not a Python exception."""
    attempt = intervention.get("attempt") or {}
    check = (intervention.get("execution_checks") or {}).get(attempt.get("arm"))
    return bool(check and attempt.get("outcome") == "execution_check" and attempt.get("failures", 0) >= 2
                and check["step"] == attempt["step"])


def _missing_hold(intervention):
    """One physical grip episode, even when observations and intent change."""
    op = intervention.get("operation") or {}
    result = op.get("result") or {}
    arm, identity = op.get("arm"), result.get("instance_id")
    if (intervention["next"]["reason"] in ("identity", "verify_hold", "verify_lift")
            and (intervention.get("object") or {}).get("status") == "missing"
            and not intervention.get("execution_checks")
            and not intervention["next"].get("check")
            and op.get("phase") == "holding" and result.get("outcome") == "holding"
            and arm and identity and identity == op.get("instance_id") and "revoked_step" not in result
            and result.get("step") is not None):
        return arm, identity, result.get("close_step", result["step"])
    return None


def _review_evidence(pos, intervention, reason):
    """Only count observations not already reviewed in this motion epoch."""
    attempt = intervention.get("attempt") or {}
    progress = attempt.get("progress", {})
    keys = set()
    if reason in _EFFECT_REVIEWS and reason != "placement_check":
        # An executed failure can merit immediate attention even without an image.
        keys.add(("effect", reason, attempt.get("arm"), attempt.get("step")))
    for ref in pos.pending:
        source = pos.evidence[ref]
        if (source["type"] == "image" and source["sequence"] > 0 and source.get("current_eligible")
                and source["motion_epoch"] == pos.motion_epoch and ref in pos.image_bytes):
            # A delivery label can contain a fresh frame number even if the
            # camera pixels are unchanged. Deduplicate by actual content.
            keys.add(("image", source["sha256"]))
    if reason == "object_selection":
        # A numbered list can contain one object twice, or its parts.
        # The most recent call may be a warning on an unrelated object.
        usable = set()
        for choice in intervention["choices"]:
            identity = choice["instance_id"]
            m = pos.current_measurements.get(identity)
            source = pos.evidence.get(choice.get("evidence_id"), {})
            if (not source.get("current_eligible") or source.get("type") != "tool"
                    or source.get("motion_epoch") != pos.motion_epoch
                    or not m or m.get("warning") or choice.get("warning") or choice.get("identity_evidence")
                    or choice["views"] < 2 or not choice.get("center_xyz") or not m.get("current_eligible")
                    or m["motion_epoch"] != pos.motion_epoch or m["evidence_id"] not in pos.pending
                    or (m["evidence_id"], m["call"]) != (choice.get("evidence_id"), choice.get("call"))
                    or not m.get("center_xyz")):
                continue
            usable.add(("measurement", identity, tuple(m["center_xyz"]), m.get("top"), m.get("grip_yaw")))
        return usable if len(usable) >= 2 else set()
    if reason == "held_identity":
        # A prediction or a measurement of a different object cannot establish
        # what is in the hand. Only inspect current, delivered raw views.
        return {k for k in keys if k[0] == "image"}
    if attempt.get("outcome") == "execution_check":
        # A refusal has no physical effect. Only new raw pixels can inform
        # this diagnostic. A nearby object's measurement is insufficient.
        return {k for k in keys if k[0] == "image"} if _repeated_check(intervention) else set()
    measurement = pos.latest_measurement or {}
    if (measurement.get("current_eligible") and measurement.get("motion_epoch") == pos.motion_epoch
            and measurement.get("evidence_id") in pos.pending and measurement.get("center_xyz") is not None):
        keys.add(("measurement", measurement.get("id"), tuple(measurement["center_xyz"]),
                  measurement.get("top"), measurement.get("grip_yaw")))
    if reason == "placement_check":
        # Only post-motion camera evidence can inform a placement review.
        return {key for key in keys if key[0] == "image"}
    # The cell that proves a loop cannot also have new info by definition.
    # A still-current, unreviewed observation from earlier in this epoch
    # can diagnose repeated previews or a pair of actual path refusals even
    # without a GAPH plan. Never infer a target from measurement order.
    stalled = (attempt.get("outcome") == "observed" and reason in ("preview_loop", "exploration_stall")
               and reason == attempt.get("pattern"))
    refused = (attempt.get("outcome") == "unreachable_or_path" and attempt.get("failures", 0) >= 2
               and reason in ("unreachable", "unreachable_or_path"))
    if stalled or refused:
        target = attempt.get("instance_id")
        return {k for k in keys if k[0] == "image" or
                (k[0] == "measurement" and k[1] is not None and target in (None, k[1])
                 and not measurement.get("warning"))}
    # Old measurements do not make arbitrary tool/code errors informative.
    if (reason not in _EFFECT_REVIEWS and reason != "relative_operation" and not progress.get("info")
            and (reason in ("tool_error", "unreachable_or_path") or not intervention.get("geometry"))):
        return set()
    return keys


def _stale_claims(data, pos, shown):
    """Downgrade a purely old physical reference. Keep IDs and values for independent audit."""
    world = data.get("world") if isinstance(data, dict) else None
    if not isinstance(world, dict):
        return data, []
    changed = []
    for kind in ("states", "relations"):
        rows = world.get(kind)
        if not isinstance(rows, list):
            continue
        for i, row in enumerate(rows):
            if not isinstance(row, dict) or row.get("status") != "current":
                continue
            refs = row.get("evidence")
            if not isinstance(refs, list) or not refs or not all(isinstance(r, str) and r in pos.evidence for r in refs):
                continue
            if not all(pos.evidence[r]["motion_epoch"] < pos.motion_epoch and pos.evidence[r]["current_eligible"]
                       and (pos.evidence[r]["type"] != "image" or r in shown or pos.evidence[r].get("inspected"))
                       for r in refs):
                continue
            if not changed:
                data = copy.deepcopy(data)
            data["world"][kind][i]["status"] = "uncertain"
            changed.append(row.get("id"))
    return data, changed


def state_report(reply):
    """Read a single structured submission or a plain JSON object, never run it."""
    try:
        if reply.calls:
            if len(reply.calls) != 1:
                return None
            fn = reply.calls[0]["function"]
            if fn["name"] != "submit_harness_state":
                return None
            raw = fn["arguments"]
            try:
                data = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                # Some endpoints omit only the final envelope brace.
                head = re.match(r'\s*\{\s*"payload"\s*:\s*', raw)
                if not head:
                    return None
                value, end = json.JSONDecoder().raw_decode(raw, head.end())
                if raw[end:].strip():
                    return None
                data = {"payload": value}
            if not isinstance(data, dict) or set(data) != {"payload"}:
                return None
            data = data["payload"]
            # Some compatible gateways serialize the nested object twice.
            # Never execute a second tool or infer missing fields. The full
            # schema, evidence and Sentinel checks still run on this object.
            if isinstance(data, str):
                data = json.loads(data)
        else:
            data = json.loads(reply.text)
            if isinstance(data, dict) and set(data) == {"payload"}:
                data = data["payload"]
        return data if isinstance(data, dict) else None
    except (ValueError, KeyError, TypeError, IndexError):
        return None


def unpack_world(data):
    """Decode the unambiguous extra nesting emitted by some tool callers.

    Keep all fields unchanged. A missing, conflicting or extra key is for
    the validator. This is never applied to a Sentinel response.
    """
    if not isinstance(data, dict) or data.keys() != {"world"}:
        return data
    inner = data["world"]
    physical = ("entities", "states", "relations")
    goals = ("epistemic", "achievement", "active_gap")
    if not isinstance(inner, dict) or inner.keys() != set(physical + goals):
        return data
    return {"world": {k: inner[k] for k in physical}, **{k: inner[k] for k in goals}}


def compact_evidence(payload):
    """Avoid sending full records twice and nested JSON as escaped prose.

    Only change the model-facing copy. Delivery, citations and validation
    still use the original evidence registry and its original timestamps.
    """
    out = dict(payload)
    provided = set()
    for key in ("new_evidence", "referenced_evidence"):
        rows = []
        for entry in payload.get(key, []):
            row = dict(entry)
            provided.add(row["id"])
            if row.get("type") == "tool" and row.get("text_complete", True):
                try:
                    value = json.loads(row["text"])
                except (KeyError, TypeError, ValueError):
                    pass  # Preserve partial or non-JSON text verbatim.
                else:
                    if isinstance(value, dict):
                        row["text"] = value
            rows.append(row)
        out[key] = rows
    out["available_evidence"] = [
        row for row in payload.get("available_evidence", []) if row["id"] not in provided
    ]
    return out


def messages_for(prompt, payload, images):
    named = list(images.items()) if isinstance(images, dict) else list(images)
    content = [
        {
            "type": "text",
            "text": json.dumps(payload, ensure_ascii=False, default=str, separators=(",", ":"))
            + "\nAttached image labels in order: "
            + json.dumps([label for label, _ in named]),
        }
    ]
    for _, data in named:
        mime = "png" if data.startswith(b"\x89PNG") else "jpeg"
        url = f"data:image/{mime};base64," + base64.b64encode(data).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": url}})
    return [
        {
            "role": "system",
            "content": prompt + "\nSubmit exactly one submit_harness_state call. "
            "Return the JSON object under payload. This is a review of public evidence. "
            "Keep it concise. Cite eligible_current_evidence for current physical claims. "
            "After motion, mark unsupported old states and relations uncertain. "
            "Keep unresolved obligations and distinguish previews from executed actions.",
        },
        {"role": "user", "content": content},
    ]


class Maintenance:
    def __init__(self, episode, pos, *, minimal=False):
        self.ep = episode
        self.pos = pos
        self.log = episode.rec.event
        s = episode.s
        self.limit = request_limit(getattr(s, "paired_request_limit", 0), s.research_max_requests, enabled=True)
        self.minimal = minimal
        self.adaptive = bool(pos and not minimal and getattr(s, "pos_adaptive", False))
        self.proactive_attempts = 0
        self.proactive_limit = None
        self.proactive = False
        self.round_cap = None
        self.review_epoch = None
        self.reviewed_inputs = set()
        self.reviewed_grips = set()
        self.follow = 0
        self.last_review_turn = 0
        self.review_input = {}
        self.attempts = self.calls = self.rounds = 0
        self.usage = dict.fromkeys(episode.tokens, 0)
        self.reserve = 0
        self.spent = 0.0
        if not (
            0 <= s.pos_budget_fraction <= 1
            and math.isfinite(s.pos_stage_s)
            and s.pos_stage_s >= 0
        ):
            raise ValueError("Invalid PoS budget fraction or stage duration")
        if self.adaptive and self.limit:
            # Reserve a belief + independent review for explicit completion.
            # A review replays many observations. Keep short runs unchanged,
            # but don't scale this repeated cost linearly at 20% on long runs.
            self.proactive_limit = min(max(4, self.limit // 10),
                                       max(0, int(self.limit * s.pos_budget_fraction) - 2))
        self.budget = 0.0 if s.script else s.budget_s * s.pos_budget_fraction
        # Permit an initial pair and a reserved final review even on short episodes.
        default_stage = s.budget_s * .1 if minimal else self.budget / 6
        self.stage = min(s.request_timeout_s, s.pos_stage_s or min(120.0, default_stage))
        self.stage_limit = s.pos_stage_s or s.request_timeout_s
        if pos and self.budget and (self.stage <= 0 or self.stage * 2 > self.budget):
            raise ValueError("PoS needs room for both a belief and a Sentinel call")
        episode.gateway.before_attempt = self.admit

    def admit(self):
        if not self.available(1 + self.reserve) or not self._room(1 + self.follow):
            raise GatewayError("Research request limit reached", "request_limit")
        self.attempts += 1
        if self.proactive:
            self.proactive_attempts += 1

    def available(self, count):
        return not self.limit or self.limit - self.attempts >= count

    def _room(self, count):
        """Reserve follow-up calls even when the gateway retries a failed request."""
        if self.proactive and self.round_cap is not None and self.proactive_attempts + count > self.round_cap:
            return False
        if self.proactive and self.proactive_limit is not None:
            return self.proactive_attempts + count <= self.proactive_limit
        return True

    def _trigger(self, signal=None):
        """Use driver feedback and elapsed executor turns, not the number of tool calls."""
        pos = self.pos
        turns = self.ep.turns - self.last_review_turn
        if not turns or not pos.pending:
            return None
        failure = (pos.latest_feedback or {}).get("last_failure") or {}
        if failure.get("type") in ("dropped", "empty_grasp"):
            return failure["type"]
        if signal:
            return signal["pattern"]
        if pos.failure_streak >= 2:
            # A negative feasibility preview may be intentional exploration.
            index = failure.get("call")
            if index is None or not pos.records[index].kwargs.get("dry_run"):
                return "repeated_failure"
        # Base the first review on the first usable target estimate. A new
        # motion in the same reply invalidates even a successful measurement.
        if not self.rounds:
            estimate = pos.latest_measurement or {}
            if (estimate.get("current_eligible") and estimate.get("motion_epoch") == pos.motion_epoch
                    and estimate.get("evidence_id") in pos.pending and estimate.get("center_xyz") is not None):
                return "first_measurement"
        if min(pos.no_execution_cells, turns) >= 6:
            return "observation_stall"
        if turns >= (20 if self.rounds else 12):
            return "long_interval"
        return None

    def _review_room(self, reason):
        if self.proactive_limit is None:
            return True
        left = self.proactive_limit - self.proactive_attempts
        # Leave room for a belief and an independent audit after a real
        # execution problem, in addition to the separate completion reserve.
        if reason in ("long_interval", "observation_stall") and self.rounds:
            return left >= 4
        return left >= 2

    def run(self, *, final=False, signal=None, hints=(), checks=(), intervention=None):
        if not self.pos or not self.budget:
            return False
        ep = self.ep
        start = time.monotonic()
        remaining = max(0.0, min(ep.deadline - start, ep.s.budget_s - ep._agent_seconds()))
        plan = self.pos.maintenance_plan(
            spent=self.spent,
            remaining=remaining,
            total=ep.s.budget_s,
            auxiliary=self.budget,
            round_limit=(2 if self.minimal else 3) * self.stage,
            minimum=2 * self.stage,
        )
        routine = self.adaptive and not final
        reason = self._trigger(signal) if routine else plan["trigger"]
        inputs, gate = set(), None
        ordinary = False
        if routine and intervention:
            decision = intervention["next"]
            # Use observed interaction and uncertainty, never task text
            # or elapsed turns alone, to spend a shared request on review.
            grip = _missing_hold(intervention)
            if grip:
                # Let a due PoS checkpoint diagnose a missing held instance
                # before the model loops. Retain cost, completion and evidence gates.
                reason = "held_identity" if grip not in self.reviewed_grips and self.pos.pending else None
            elif decision["request_review"] and self.pos.pending:
                reason = decision["reason"]
            elif (not self.rounds and self.pos.pending and not self.pos.revision
                  and decision["reason"] == "multiple_instances" and intervention.get("choices")
                  and not decision.get("check") and not intervention.get("execution_checks")
                  and plan["trigger"] in ("initial", "stale_state_checkpoint", "stale_state_reserved_chain")):
                reason = "object_selection"
            elif (not self.rounds and self.pos.pending and not self.pos.revision
                  and intervention.get("focus", {}).get("reference") and intervention.get("geometry")):
                reason = "relative_operation"
            else:
                reason = None
            if reason:
                if self.review_epoch != self.pos.motion_epoch:
                    self.review_epoch = self.pos.motion_epoch
                    self.reviewed_inputs.clear()
                inputs = _review_evidence(self.pos, intervention, reason)
                if not inputs - self.reviewed_inputs:
                    gate = "already_reviewed" if inputs else "no_new_evidence"
                ordinary = reason not in _EFFECT_REVIEWS and not _repeated_check(intervention)
        # The next execution request and a possible final chain stay available.
        planner = 0 if final else (3 if routine else 1)
        reserve_time = 2 * self.stage if routine else 0
        allowance = min(plan["allowance_s"], self.budget - self.spent - reserve_time,
                        remaining - planner * self.stage)
        room = not routine or self._review_room(reason)
        if ordinary:
            # Protect a second pair for a physical incident, in addition to the
            # final pair. A routine diagnostic cannot consume either on retries.
            planner += 2
            room = room and (self.proactive_limit is None or self.proactive_limit - self.proactive_attempts >= 4)
            allowance = min(allowance, 2 * self.stage, self.budget - self.spent - 4 * self.stage,
                            remaining - planner * self.stage)
        due = (plan["due"] and (not routine or reason is not None) and room and not gate
               and allowance >= (2 if final else 2 * self.stage) and self.available(2 + planner))
        self.log(dict(kind="pos_schedule", final=final, admitted=due, event=reason,
                      request_room=room, evidence_gate=gate, effective_allowance_s=max(0, allowance), **plan))
        if not due:
            return False
        self.until = start + allowance
        self.planner = planner
        self.proactive = routine
        if routine and intervention:
            self.reviewed_inputs.update(inputs)
            if reason == "held_identity":
                self.reviewed_grips.add(grip)
            if ordinary:
                self.round_cap = self.proactive_attempts + 2
        self.last_review_turn = ep.turns
        if routine:
            if intervention:
                self.review_input["attempt_feedback"] = intervention["attempt"]
                self.review_input["operation_context"] = {
                    key: intervention[key] for key in ("focus", "operation", "arm_operations", "candidate", "partial_opening", "geometry_skip", "next",
                                                        "arrival", "visual_follow", "effects", "unverified_reports", "choices",
                                                        "execution_checks", "placement_check")
                    if intervention.get(key)
                }
                # Give reviewers the execution receipt, never a proposed action as evidence.
                context = self.review_input["operation_context"]
                def receipt(row):
                    copy = {k: v for k, v in row.items() if k != "waypoint"}
                    if (recovery := row.get("recovery")) and "refusal" in recovery:
                        copy["recovery"] = dict(recovery, refusal={
                            k: v for k, v in recovery["refusal"].items() if k not in ("alternative_preview", "alternatives")
                        })
                    return copy

                if "operation" in context:
                    context["operation"] = receipt(context["operation"])
                if "arm_operations" in context:
                    context["arm_operations"] = {a: receipt(row) for a, row in context["arm_operations"].items()}
                geometry = intervention.get("geometry")
                if geometry:
                    self.review_input["operation_context"]["geometry"] = {
                        key: value for key, value in geometry.items() if key not in ("best", "placement_center_xyz")
                    }
            if signal:
                self.review_input["execution_feedback"] = signal
            if checks:
                # Each reviewer gets its own attachment set. Never cite a view
                # just because the executor saw it.
                self.review_input["release_check"] = checks
            if hints:
                self.review_input["grasp_guidance"] = hints
        try:
            self.pos.before_request(self._ask)
            self.rounds += 1
            return True
        finally:
            self.proactive = False
            self.round_cap = None
            self.review_input.clear()
            self.spent += time.monotonic() - start
            self.log(dict(kind="pos_budget", spent_s=self.spent, calls=self.calls, allowance_s=allowance))

    def _timeout(self, role, remaining):
        if self.minimal:
            return min(self.stage, remaining if role == "pos_sentinel" else remaining / 2)
        # A full belief or repair is usually longer than a review. In auto
        # mode share the admitted round, preserving at least 1/3 for review.
        # The explicit stage cap and the original total allowance still apply.
        if role == "pos_sentinel":
            return min(self.stage_limit, remaining)
        return min(self.stage_limit, remaining * 2 / 3)

    def _ask(self, *, role, prompt, payload, images=()):
        follow = self.pos.maintenance_requirements()["role_followup_calls"][role]
        ep = self.ep
        now = time.monotonic()
        timeout = self._timeout(role, self.until - now)
        if (ep.session.over or timeout <= 1 or not self.available(1 + follow + self.planner)
                or not self._room(1 + follow)):
            self.log(dict(kind="pos_skipped", role=role, reason="stage_budget_or_stop"))
            return None
        tool = {
            "type": "function",
            "function": {
                "name": "submit_harness_state",
                "description": "Submit the requested state JSON.",
                "parameters": {
                    "type": "object",
                    "properties": {"payload": self.pos.response_schema(role)},
                    "required": ["payload"],
                    "additionalProperties": False,
                },
            },
        }
        if self.adaptive:
            prompt += " available_evidence lists only IDs not already in new_evidence or referenced_evidence."
            if role in ("pos_belief", "pos_repair"):
                prompt += (
                    " Use only IDs in eligible_current_evidence to support a current state or relation. "
                    "After movement omit routine arm poses and stale coordinates. Keep uncertain "
                    "identities separate. Use one record per entity/property. State remaining task "
                    "outcomes without hard-coding an old grasp pose or a proposed action into the goal."
                )
            payload = compact_evidence(payload)
            if self.review_input:
                payload.update(self.review_input)
                if "release_check" in payload:
                    shown = payload["evidence_delivery"]["attached_image_ids"]
                    payload["release_check"] = [
                        dict(check, images=refs, phase="inspect_view" if refs else "need_view")
                        for check in payload["release_check"]
                        for refs in [[ref for ref in check["images"] if ref in shown]]
                    ]
                    prompt += " Release reports do not establish placement. Check the required relation in attached views."
                prompt += (" Grasp suggestions and execution patterns are advisory, never physical evidence. "
                           "Choose the next step for the active gap. Preserve uncertainty about target identity "
                           "or support when only an estimate is available. Use only available robot methods.")
                if "operation_context" in payload:
                    prompt += (" A provisional candidate is not a chosen target. A partial opening is not a grasp. "
                               "Focus on the blocking fact, not the motion history.")
        messages = messages_for(prompt, payload, images)
        self.follow = follow
        self.reserve = follow + self.planner
        self.calls += 1
        try:
            reply = ep.gateway.ask(messages, [tool], deadline=now + timeout, stop=lambda: ep.session.over)
        except GatewayError as exc:
            self.log(dict(kind="pos_gateway_error", role=role, reason=exc.kind, timeout_s=timeout))
            return None
        finally:
            self.reserve = self.follow = 0
        for key in self.usage:
            self.usage[key] += reply.usage.get(key, 0)
            ep.tokens[key] += reply.usage.get(key, 0)
        data = state_report(reply)
        if self.adaptive and role in ("pos_belief", "pos_repair"):
            decoded = unpack_world(data)
            if decoded is not data:
                self.log(dict(kind="pos_world_unpacked", role=role))
                data = decoded
        self.log(
            dict(
                kind="pos_response",
                role=role,
                usage=reply.usage,
                seconds=reply.seconds,
                timeout_s=timeout,
                finish_reason=reply.finish_reason,
                valid_envelope=data is not None,
                report=data,
            )
        )
        if role in ("pos_belief", "pos_repair") and "operation_context" in self.review_input:
            data, changed = _stale_claims(data, self.pos, payload["evidence_delivery"]["attached_image_ids"])
            if changed:
                self.log(dict(kind="pos_stale_claims", uncertain=changed, role=role))
        return data if data is not None else {"invalid_state_report": "malformed state submission"}

    def report(self):
        return dict(
            http_attempts=self.attempts,
            maintenance_calls=self.calls,
            maintenance_tokens=self.usage,
            maintenance_seconds=round(self.spent, 3),
            maintenance_rounds=self.rounds,
            proactive_attempts=self.proactive_attempts,
            proactive_limit=self.proactive_limit,
        )
