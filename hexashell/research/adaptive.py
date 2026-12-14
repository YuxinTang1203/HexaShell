"""Join an episode's public measurements, attempts and audits without controlling motion."""

from __future__ import annotations

import math
from collections import Counter
from types import SimpleNamespace

from ..kernel.host import CallFailed
from .execution import grip_reports
from .openvl.objects import ObjectMemory
from .pos.attempts import AttemptTracker
from .recovery import load_policy
from .routing import route

GUIDE = """
Adaptive control. Set robot.focus(o, operation='grasp', arm='left') with a measured Thing
or ID before manipulating it. For placement use robot.focus(o, reference=base, operation='stack').
Switch focus between targets, clear with robot.focus(). Focus expresses intent, never identity proof.
print(robot.object_memory(o)) shows current geometry, historical cues and before/after estimates.
Read POS_CONTEXT.adaptive for the next intervention. Resolve ambiguity first. Do not repeat an
empty grasp unchanged. Inspect the proposed plan before executing. A pose change or grip report
cannot close a goal. Show fresh unmarked views after trial lift and after release and withdrawal.
"""
OPS = ("grasp", "stack", "place", "align", "compare_size")


def lift_check(obj, close, now):
    """Compare object and jaw displacements. A match alone never confirms a hold."""
    c = obj["comparison"]
    err = c.get("combined_err_mm")
    jaw = [round(b - a, 6) for a, b in zip(close, now)]
    residual = math.dist(c["delta_xyz_m"], jaw)
    # Require a predominantly vertical probe bigger than the estimated visual error.
    status = "unknown"
    if (err is not None and jaw[2] > max(.01, err / 1000) and math.hypot(*jaw[:2]) < jaw[2]
            and not obj["warning"] and len(obj["views"]) >= 2):
        status = "consistent" if residual <= max(.005, err / 1000) else "inconsistent"
    return dict(status=status, jaw_delta_m=jaw, residual_m=round(residual, 6),
                scope="Displacement comparison only. Inspect identity, rotation and occlusion.")


def geometry_summary(value):
    """Keep calibration arrays and complete candidate lists out of recurring model context."""
    keys = ("status", "operation", "instance_id", "reference_id", "step", "seq", "reason",
            "uncertainty_m", "alignment_error_m", "support_gap_m", "overlap_fraction",
            "support_consistent", "size_order", "metric", "placement_center_xyz", "offset_xy_m")
    out = {k: value[k] for k in keys if k in value}
    if value.get("status") == "estimated" and value.get("candidates"):
        best = value["candidates"][0]
        out["best"] = {k: best[k] for k in ("pregrasp", "contact", "min_side_margin_m",
                                          "projected_width_m", "previous_failures") if k in best}
    return out


class Adaptive:
    def __init__(self, research):
        self.host = research.ep.session.host
        self.visual, self.pos, self.gaph = research.visual, research.pos, research.gaph
        self.pos.effect_review = True
        self.log = research.log
        self.objects = ObjectMemory(self.host.scene)
        self.attempts = AttemptTracker()
        self.gaph.failure_history = self.attempts.failures
        self.focus = {}
        self.loaded = {}
        self.close_points = {}
        self.pending = {}
        self.counts = Counter()
        self.choice = self.new_info = False
        self.geometry = None
        self.routes = Counter()
        self.latest_review = None
        self.policy = load_policy(research.ep.s.recovery_policy or None)
        self.log(dict(kind="adaptive_policy", enabled=self.policy.enabled, reason=self.policy.reason))

    def dispatch(self, name, args, kwargs):
        target, = args
        if name == "adaptive_memory":
            return self.read_object(target)
        if name != "adaptive_focus":
            raise ValueError("Unknown adaptive tool")
        ref, arm, op = kwargs.get("reference"), kwargs.get("arm"), kwargs.get("operation")
        if arm not in (None, "left", "right") or op not in OPS:
            raise ValueError("Use a valid arm and operation")
        if target is not None:
            if op == "grasp" and ref is not None:
                raise ValueError("Grasp needs just one target")
            if ref == target or (ref is None and op != "grasp"):
                raise ValueError("Relative queries need a different measured reference")
            for identity in (target, ref):
                if identity is not None and self.objects.query(identity)["status"] == "unknown":
                    raise ValueError("Use a measured Thing.id")
        self.latest_review = None
        self.focus = dict(instance_id=target, operation=op, reference=ref, arm=arm) if target else {}
        self.geometry = None
        self.log(dict(kind="adaptive_focus", focus=self.focus))
        return self.focus.copy()

    def read_object(self, target):
        obj = self.objects.query(target)
        comparison = obj.get("comparison")
        event = obj.get("review") or {}
        arm = event.get("arm")
        if (comparison and event.get("outcome") == "holding" and arm in self.close_points
                and self.loaded.get(arm) == target and obj["step"] > event["step"]):
            at = self.host._state().arms[arm].at
            obj["lift_check"] = lift_check(obj, self.close_points[arm], at)
        return obj

    def measured(self, thing, current):
        source = self.visual.measurement_source(thing)
        row = self.objects.observe(thing, current=current, source=source)
        if row["current"]:
            self.choice = False
            if not self.focus or thing.id in (self.focus["instance_id"], self.focus["reference"]):
                self.new_info |= row["new_info"]
        if thing.id in (self.focus.get("instance_id"), self.focus.get("reference")):
            self.geometry = None
        self.counts["measurements"] += 1
        self.log(dict(kind="object_observation", observation=row))

    def recorded(self, record, step):
        """Attribute actions only to an explicit focus or a previous carry on that arm."""
        name, summary = record["name"], record["summary"]
        arm = record["kwargs"].get("arm")
        target = self.focus.get("instance_id")
        if self.focus.get("arm") and arm != self.focus["arm"]:
            target = None
        if "PerceptionChoiceRequired" in (record["error"] or ""):
            self.choice = True
        if name == "gaph_query" and not record["error"]:
            if (summary.get("instance_id") == target and summary.get("reference_id") == self.focus.get("reference")
                    and summary.get("operation") == self.focus.get("operation")):
                self.geometry = summary
        if not record["stateful"]:
            return
        self.geometry = None
        self.new_info = self.choice = False
        self.latest_review = None
        record.update(step=step, instance_id=target)
        if name == "gripper" and arm in ("left", "right"):
            state = self.host._state().arms[arm]
            record["kwargs"].update(xyz=state.at, yaw=state.angles[1])
        outcomes = {}
        if (record["error"] or "").startswith("Dropped:") or summary.get("dropped"):
            for side in ([arm] if arm in ("left", "right") else list(self.loaded)):
                outcomes[side] = "dropped"
        if name == "both":
            for side in ("left", "right"):
                if (summary.get(side) or {}).get("dropped"):
                    outcomes[side] = "dropped"
        for side, close, held in grip_reports(SimpleNamespace(tool=name, **record)):
            if close and held is not None:
                outcomes[side] = "holding" if held else "empty_grasp"
            elif not close and held is False and side in self.loaded:
                outcomes[side] = "release"
        if not outcomes:
            self.objects.motion(step=step)
        for side, effect in outcomes.items():
            # A dual call has no implicit binding for the opposite gripper.
            identity = target
            if name == "both":
                identity = self.focus.get("instance_id") if self.focus.get("arm") == side else None
            if effect in ("release", "dropped"):
                identity = self.loaded.pop(side, None)
            elif effect == "holding":
                self.loaded[side] = identity
            else:
                self.loaded.pop(side, None)
            if effect == "holding":
                self.close_points[side] = self.host._state().arms[side].at
            else:
                self.close_points.pop(side, None)
            if name == "both":
                record.setdefault("arm_instances", {})[side] = identity
            if side == arm:
                record["instance_id"] = identity
            self.objects.motion(step=step, arm=side, outcome=effect, instance_id=identity)
            self.pending.pop(side, None)
            if effect != "empty_grasp":
                self.pending[side] = dict(arm=side, instance_id=identity, outcome=effect, step=step)
            self.counts[effect] += 1
            self.log(dict(kind="object_effect", arm=side, instance_id=identity, outcome=effect, step=step))

    def after_cell(self, records, error):
        attempt = self.attempts.update(records, goal=self.pos.active, step=self.host.snap.step,
                                       instance_id=self.focus.get("instance_id"),
                                       evidence={"info": self.new_info}, error=error)
        self.new_info = False
        self.log(dict(kind="adaptive_attempt", sequence=self.pos.sequence, attempt=attempt))

    def review(self, revision):
        """Only credit a committed, independently attested effect. No goal is removed here."""
        if self.pos.revision <= revision:
            return
        effect = self.pos.audited_effect
        if effect:
            self.latest_review = effect
            self.counts["audited_" + effect["status"]] += 1
            if effect["status"] == "satisfied":
                self.attempts.credit_goal(effect["goal"])
            self.log(dict(kind="adaptive_effect_review", sequence=self.pos.sequence, effect=effect))

    def decision(self, checks, budget_low):
        attempt = self.attempts.context()
        target = self.focus.get("instance_id")
        question = self.pos._decision().get("reviewed_question")
        # Only route on the last view, never on coordinates from an old measurement.
        obj = self.read_object(target) if target else {}
        obs = self.objects.suggest(target, gap=question or "task") if target else {}
        ref = self.focus.get("reference")
        if not obj.get("current") or (ref and not self.objects.query(ref)["current"]):
            self.geometry = None
        release = next((r for r in checks if r["phase"] == "need_view"), checks[0] if checks else None)
        event = next((p for p in self.pending.values() if p["outcome"] == "dropped"), None)
        if not event:
            event = next(iter(self.pending.values()), {})
        raw = self.pos.has_current_image()
        pending = event.get("outcome") if not raw else None
        if attempt.get("instance_id") != target:
            attempt = {}
        decision = route(attempt, choice=self.choice, release=release, observation=obs,
                         geometry=self.geometry, question=question, trapped=self.pos.recovery,
                         budget_low=budget_low, pending=pending)
        op = self.focus.get("operation")
        if target and obj["current"] and not self.choice and not self.geometry:
            # Compute on an explicit pair, or after a failed grasp. Never preview an
            # opening when a driver has already reported a hold on the intended arm.
            arm = self.focus.get("arm")
            carrying = arm in self.loaded if arm else bool(self.loaded)
            retry = attempt.get("failures") and (obj.get("review") or {}).get("outcome") == "empty_grasp"
            ref = self.focus["reference"]
            pair_ready = ref and self.objects.query(ref)["current"]
            check_grasp = (op == "grasp" and not carrying and not release and not pending
                           and decision["reason"] != "identity" and (retry or decision["compute"]))
            if check_grasp or pair_ready:
                try:
                    value = self.gaph.dispatch("gaph_query", (target,), dict(operation=op, reference=ref, arm=arm))
                except CallFailed as exc:
                    self.geometry = dict(status="needs_observation", reason=exc.text[:140], operation=op)
                else:
                    self.geometry = geometry_summary(value)
                self.counts["automatic_queries"] += 1
                self.log(dict(kind="adaptive_geometry", geometry=self.geometry))
                decision = route(attempt, release=release, geometry=self.geometry, observation=obs,
                                 question=question, trapped=self.pos.recovery, budget_low=budget_low, pending=pending)
            elif ref and not pair_ready and not pending and not release:
                decision.update(mode="observe", reason="reference_stale",
                                advice=f"Refresh reference Thing#{ref} in the same view.")
        if (obj.get("lift_check", {}).get("status") == "inconsistent" and not self.choice
                and not release and pending != "dropped"):
            decision.update(mode="verify", reason="lift_mismatch", request_review=not budget_low,
                            advice="Recheck identity, occlusion and grip before transport. Motion disagrees.")
        decision.pop("compute")
        data = dict(focus=self.focus, attempt=attempt, next=decision)
        if self.geometry and not self.choice:
            data["geometry"] = self.geometry
        if obj:
            data["object"] = {k: obj.get(k) for k in ("status", "version", "comparison", "warning", "lift_check")}
        if self.pending:
            data["unverified_reports"] = list(self.pending.values())
        if self.latest_review and self.latest_review["epoch"] == self.pos.motion_epoch:
            data["review"] = self.latest_review
        if decision["mode"] in ("observe", "repair", "compute") and not self.choice and not pending and not budget_low:
            suggestion = self.policy.suggest(attempt)
            if suggestion:
                data["historical_recovery"] = suggestion
        return data

    def delivered(self):
        # Showing a view retires a reminder only. It does not establish the effect.
        if self.pos.has_current_image():
            self.pending.clear()

    def report(self):
        return dict(policy_enabled=self.policy.enabled, events=dict(self.counts), routes=dict(self.routes),
                    attempts=self.attempts.report(), audited_goal_events=self.counts["audited_satisfied"])
