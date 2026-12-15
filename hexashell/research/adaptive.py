"""Join an episode's public measurements, attempts and audits without controlling motion."""

from __future__ import annotations

import math
import sys
from collections import Counter
from types import SimpleNamespace

from ..kernel.host import CallFailed
from .execution import grip_reports
from .guard import ActionGuard
from .operation import Operations
from .recovery import load_policy
from .recovery_check import check_key, route_check, select_check
from .routing import route

def guide(selected):
    context = "POS_CONTEXT.adaptive" if "pos" in selected else "ADAPTIVE_CONTEXT.adaptive"
    lines = [
        f"Read {context} for the next check and o.guidance for a measurement-time snapshot.",
        "robot.operation() gives current intent, arm, phase, latest result and recovery. "
        "Use robot.operation(arm) for separate hands. After refreshing a Thing read the new revision. "
        "When waypoint exists inspect clearance and preview with robot.goto(**waypoint['preview'], dry_run=True). "
        "Never repeat a completed leg blindly. Check the current operation again after any action.",
        "When next.check is present run robot.check_recovery() first. It only looks, remeasures or "
        "dry-runs one leg. Inspect the returned operation and evidence. A new association may differ "
        "from the intended target. After release select the next target with robot.focus(o).",
        "Read robot.action_status(arm) after a move or grip, even within one cell. Check actual arrival. "
        "For robot.measure use a Thing object, not a numeric ID. For pixel selection pass (camera, (x,y)) as one target.",
        "Only use current data. robot.focus(o, arm='left') records intent. robot.focus() clears it.",
        "Check actual arrival before closing. A pregrasp is above contact. Inspect the gap and descend "
        "if clear. A missed descent or severe obstruction may raise Blocked. Inspect before retrying.",
        "A partial opening is not a close. Check the grip report and verify object motion in fresh raw views. "
        "Grip reports, plans and pose changes cannot certify an outcome.",
        "robot.reobserve(o.id) MOVES an empty wrist to a suggested view and remeasures on arrival.",
    ]
    if "openvl" in selected:
        lines += [
            "effect reports evidence, never completion. After a short lift remeasure the same ID. "
            "After release compare clear views of that ID before and after withdrawal.",
            "Use robot.remeasure(o.id) after motion. A Thing ID is not an index into robot.things.",
            "robot.object_memory(o) shows evidence. identity_evidence lists possible same views or parts. "
            "Check masks before choosing. A tentative link or visual_follow does not confirm identity.",
        ]
    if "gaph" in selected:
        lines += [
            "Start from the current robot.measure result o. Check its masks, identity, views and warning. "
            "GAPH reuses this Thing. robot.fast_grasp(o) returns an optional editable grip or None. "
            "robot.agp(o) opens its calibrated masks even without Fast. Inspect w=robot.agp(o), "
            "w.pixels(cam) in (row,col) and w.grip_section(xyz=point, yaw=angle) for projected width only. "
            "At pitch=90 and roll=0 the fingers close along world X for yaw=0, Y for yaw=90. "
            "Reopen after a new measurement. Recheck after motion.",
            "For a clear multiview grasp, choose Thing o and call m=robot.approach(o) or robot.approach(o.id, arm=side). "
            "This MOVES the empty hand using the live ranked plan. It previews and verifies each native goto "
            "through contact and stops on mismatch. It never closes. Inspect m and use robot.gripper(m.arm, 'close') "
            "only if aligned. A partial opening will not grasp. Use explicit goto for a custom path.",
            "Use operation.waypoint for the current leg only. A refreshed contact can skip a confirmed "
            "pregrasp. Inspect arrival.plan_check for deviations before closing.",
            "geometry.best has editable waypoints. Check arrival at BOTH pregrasp and contact before closing.",
            "For a known vertical rise set robot.focus(o, lift_m=rise_in_metres) to recheck from the actual "
            "trial pose. For relative geometry use robot.focus(o, reference=base, operation='stack').",
        ]
    return "\n".join(lines)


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
            and c.get("before_reliable", True) and not obj["warning"] and len(obj["views"]) >= 2):
        status = "consistent" if residual <= max(.005, err / 1000) else "inconsistent"
    return dict(status=status, jaw_delta_m=jaw, residual_m=round(residual, 6),
                scope="Displacement comparison only. Inspect identity, rotation and occlusion.")


def geometry_summary(value):
    """Keep calibration arrays and complete candidate lists out of recurring model context."""
    keys = ("status", "operation", "arm", "instance_id", "reference_id", "step", "seq", "reason",
            "uncertainty_m", "alignment_error_m", "support_gap_m", "overlap_fraction",
            "support_consistent", "size_order", "metric", "placement_center_xyz", "offset_xy_m",
            "last_contact_check", "box_width_m", "open_gap_m", "section", "lift_m", "lift_source",
            "local_geometry", "arms_checked", "revision_mode", "revision_check", "resume_contact", "rejections", "axis_correction_deg", "contact_floor_m", "estimated_top_m")
    out = {k: value[k] for k in keys if k in value}
    if value.get("status") == "estimated" and value.get("candidates"):
        best = value["candidates"][0]
        out["best"] = {k: best[k] for k in ("pregrasp", "contact", "min_side_margin_m",
                                          "projected_width_m", "previous_failures", "trial_lift",
                                          "lift", "lift_status", "lift_reason", "tilt_preview") if k in best}
    return out


class Adaptive:
    def __init__(self, research):
        self.host = research.ep.session.host
        self.visual, self.pos, self.gaph = research.visual, research.pos, research.gaph
        self.lift_m = None
        self.log = research.log
        self.effects = None
        self.held_pose = self.gate = None
        if self.visual:
            from .openvl.outcomes import OutcomeChecks
            self.effects = OutcomeChecks(self.log)
            from .openvl.association import ContactAssociation
            from .openvl.objects import ObjectMemory
            self.objects = ObjectMemory(self.host.scene)
            self.contacts = ContactAssociation(self.host, self.objects)
        else:
            from .native_measurements import NativeMeasurements
            self.objects = NativeMeasurements(self.host.scene)
            self.contacts = None
        self.guard = ActionGuard(self.host, self.log)
        self.operations = Operations(self.log)
        self.last_check = None
        self.incremental = None
        if self.gaph:
            from .gaph.incremental import IncrementalGrasp
            self.incremental = IncrementalGrasp()
        self.attempts = None
        self.raw_view = False
        if self.pos:
            from .pos.attempts import AttemptTracker
            self.pos.effect_review = True
            self.attempts = AttemptTracker()
        self.agp_version = None
        self.workspace_version = None
        self.agp_cells = 0
        self.wrist_view = None
        if self.gaph and self.attempts:
            self.gaph.failure_history = self.attempts.failures
        self.focus = {}
        self.candidate = None
        self.partial_opening = None
        self.loaded = {}
        self.close_points = {}
        self.continuation = None
        self.pending = {}
        self.counts = Counter()
        self.choice = self.new_info = False
        self.multiple = False
        self.seen_cameras = set()
        self.geometry = None
        self.routes = Counter()
        self.latest_review = None
        self.policy = load_policy(research.ep.s.recovery_policy if self.pos else None)
        self.log(dict(kind="adaptive_policy", enabled=self.policy.enabled, reason=self.policy.reason))

    def dispatch(self, name, args, kwargs):
        target, = args
        if name == "adaptive_recovery_check":
            if target not in (None, "left", "right"):
                raise ValueError("Specify left, right or omit the arm")
            check = self._recovery_check(target)
            public = {k: v for k, v in check.items() if k != "preview"} if check else {}
            if kwargs.get("expected") is not None and public != kwargs["expected"]:
                raise ValueError("Recovery changed. Read the current operation before checking again.")
            if check:
                self.last_check = check_key(check)
                self.log(dict(kind="adaptive_check_requested", check=public))
                self.counts["recovery_checks"] += 1
            return check or {}
        if name == "adaptive_operation":
            if target not in (None, "left", "right"):
                raise ValueError("Specify left, right or omit the arm")
            if (self.focus and target in (None, self.focus.get("arm")) and not self.geometry
                    and self.operations.active and self.operations.active["phase"] == "measured"):
                obj = self.objects.query(self._target())
                obs = self.objects.suggest(self._target(), gap="task")
                self._geometry_stage(obj, obs, {}, None, self.pending)
            return self.operations.view(target) or {}
        if name == "adaptive_status":
            if target not in ("left", "right"):
                raise ValueError("Specify left or right")
            data = dict(arm=target, step=self.host.snap.step, holding=self.host.driver.holding(target),
                        arrival=self.guard.context().get(target), operation=self.operations.view(target))
            if self.effects:
                data["effect"] = self.effects.context(self.host.snap.step).get(target)
            return data
        if name == "adaptive_memory" and self.visual:
            return self.read_object(target)
        if name != "adaptive_focus":
            raise ValueError("Unknown adaptive tool")
        ref, arm, op = kwargs.get("reference"), kwargs.get("arm"), kwargs.get("operation")
        if arm not in (None, "left", "right") or op not in OPS:
            raise ValueError("Use a valid arm and operation")
        rise = kwargs.get("lift_m")
        if rise is not None:
            if (not self.gaph or target is None or op != "grasp" or type(rise) not in (int, float)
                    or not 0 < rise <= sys.float_info.max):
                raise ValueError("lift_m requires GAPH, a grasp target and a finite positive distance in metres")
        if target is not None:
            if op == "grasp" and ref is not None:
                raise ValueError("Grasp needs just one target")
            if ref == target or (ref is None and op != "grasp"):
                raise ValueError("Relative queries need a different measured reference")
            for identity in (target, ref):
                if identity is not None and self.objects.query(identity)["status"] == "unknown":
                    raise ValueError("Use a measured Thing.id")
        self.latest_review = None
        self.wrist_view = self.continuation = None
        if self.contacts and (target != self.focus.get("instance_id") or arm != self.focus.get("arm") or not target):
            self.contacts.clear_approach()
        self.focus = dict(instance_id=target, operation=op, reference=ref, arm=arm) if target else {}
        self.lift_m = rise
        if rise is not None:
            self.focus["lift_m"] = rise
        self.candidate = None
        self.multiple = False
        self.geometry = None
        if self.incremental:
            self.incremental.clear()
        self.operations.select(self.focus, explicit=True)
        if target:
            obj = self.objects.query(target)
            if obj["current"]:
                self.operations.measured(obj)
            if ref:
                base = self.objects.query(ref)
                if base["current"]:
                    self.operations.measured(base)
        self.log(dict(kind="adaptive_focus", focus=self.focus))
        return self.focus.copy()

    def _recovery_check(self, arm=None):
        check = select_check(self.operations, self.loaded, self.host.snap.step, ambiguous=self.choice, arm=arm)
        if self.gate:
            from .native_action import gated_check
            return gated_check(self.gate, check, arm)
        return check

    def read_object(self, target):
        obj = self.objects.query(target)
        comparison = obj.get("comparison")
        event = obj.get("review") or {}
        arm = event.get("arm")
        if (comparison and event.get("outcome") == "holding" and arm in self.close_points
                and self.loaded.get(arm) == target and obj["step"] > event["step"]):
            at = self.host._state().arms[arm].at
            obj["lift_check"] = lift_check(obj, self.close_points[arm], at)
            if self.held_pose:
                obj["lift_check"] = self.held_pose.check_lift(arm, obj["lift_check"])
        return obj

    def wrist_pose(self, target):
        if not self.objects.query(target)["current"]:
            raise ValueError("Measure this instance in the current view first")
        pose = self.host.scene.records[target].view_pose
        if not pose or self.host.driver.holding(pose["arm"]) is not False:
            raise ValueError("No current free wrist view for this measurement")
        return dict(pose, xyz=list(pose["xyz"]))

    def _revoke(self, revoked):
        for arm, reason in revoked.items():
            if self.held_pose:
                self.held_pose.revoke(arm, reason)
            identity = self.loaded.pop(arm, None)
            if self.host.driver.holding(arm) is True:
                self.loaded[arm] = None
            self.close_points.pop(arm, None)
            self.pending.pop(arm, None)
            self.effects.retire(arm)
            self.operations.revoke(arm, self.host.snap.step, holding=arm in self.loaded)
            self.continuation = None
            self.log(dict(kind="adaptive_identity_revoked", arm=arm, reason=reason,
                          instance_id=identity, step=self.host.snap.step))

    def _rebind(self, row):
        step = self.host.snap.step
        for arm, link in self.contacts.rebind(row).items():
            if self.held_pose:
                self.held_pose.rebind(arm, link)
            identity = link["instance_id"]
            self.loaded[arm] = identity
            self.close_points[arm] = self.host._state().arms[arm].at
            event = dict(link, arm=arm, step=step, outcome="holding")
            self.pending[arm] = event
            self.effects.begin(event, self.close_points[arm])
            self.operations.rebound(arm, link, step)
            self.counts["reassociations"] += 1
            self.log(dict(kind="adaptive_reassociated", **event))

    def measured(self, thing, current):
        self.continuation = None
        source = self.visual.measurement_source(thing) if self.visual else {}
        if self.contacts:
            self._revoke(self.contacts.reconcile())
        row = self.objects.observe(thing, current=current, source=source)
        if self.held_pose:
            self.held_pose.observe(thing, row)
        if self.effects and row["current"]:
            self._rebind(row)
            self.effects.observe(row, self.host._state(), self.read_object(thing.id).get("lift_check"))
        implicit = not self.focus and not self.loaded
        if row["current"]:
            self.choice = False
            if implicit or thing.id in (self._target(), self.focus.get("reference")):
                self.new_info |= row["new_info"]
        if implicit:
            self.candidate = self.objects.single_candidate(row)
            self.multiple = row["current"] and not self.candidate
            self.geometry = None
        elif thing.id in (self._target(), self.focus.get("reference")):
            self.geometry = None
        self.counts["measurements"] += 1

        resume = self.operations.pregrasp
        if implicit:
            if self.candidate:
                self.operations.select(self.candidate)
            elif self.multiple:
                self.operations.clear()
                if self.incremental:
                    self.incremental.clear()
        if not row["current"] and (implicit or not self.loaded and thing.id in (
                0, self.focus.get("instance_id"), self.focus.get("reference"))):
            if self.incremental:
                self.incremental.clear()
            self.operations.failure("localization", step=self.host.snap.step)
        else:
            self.operations.measured(row)
        if self.effects:
            self.operations.check(self.effects.context(self.host.snap.step))
        role, operation_id = self.operations.role(thing.id)
        self.log(dict(kind="object_observation", observation=row, role=role, operation_id=operation_id))

        # A cell can measure and act without yielding. Return a detached snapshot now,
        # then reuse the same result while its source and operation remain current.
        target = self._target()
        self.wrist_view = None
        info = dict(current=row["current"], instance_id=row["instance_id"], views=len(thing.views),
                    warning=thing.warning, err_mm=thing.err_mm, provisional=role == "candidate",
                    role=role, operation_id=operation_id, version=row.get("version"))
        if self.effects and row["current"]:
            evidence = {a: v for a, v in self.effects.context(self.host.snap.step).items()
                        if v["instance_id"] == thing.id}
            if evidence:
                info["effects"] = evidence
        if row.get("identity_evidence"):
            info["identity_evidence"] = row["identity_evidence"]
        if not row["current"] or target != thing.id or self.focus.get("operation", "grasp") != "grasp":
            if self.operations.active and self.operations.active["instance_id"] == thing.id:
                info["operation"] = self.operations.view()
            return info
        obs = self.objects.suggest(target, gap=(self.pos._decision().get("reviewed_question") if self.pos else None) or "task")
        skip = self._geometry_stage(row, obs, {}, None, self.pending, at_pregrasp=resume)
        if skip:
            info["geometry_skip"] = skip
        else:
            info["geometry"] = self.geometry
        if not self.loaded and (self.geometry or {}).get("status", "needs_observation") == "needs_observation":
            try:
                self.wrist_view = self.wrist_pose(target)
            except ValueError:
                pass
            if self.wrist_view:
                info["wrist_view"] = self.wrist_view
        info["operation"] = self.operations.view()
        return info

    def _target(self):
        if self.focus:
            return self.focus["instance_id"]
        if self.loaded:
            active = self.operations.active
            if active and active["phase"] == "holding":
                return self.loaded.get(active["arm"])
            return None
        return self.candidate["instance_id"] if self.candidate else None

    def _grip_focus(self):
        """Do not lend a goal already held in one hand to the other hand."""
        if not self.focus or self.focus.get("arm"):
            return self.focus
        active = self.operations.active
        if active and active["arm"] in self.loaded and active["phase"] in ("holding", "identity_lost"):
            return dict(self.focus, arm=active["arm"])
        return self.focus

    def recorded(self, record, step):
        """Associate actual outcomes with intent, native carry or a localized contact."""
        intent = self._grip_focus()
        self.guard.after(record, step, focus=intent or self.candidate, geometry=self.geometry,
                         ambiguous=self.choice or self.multiple)
        name, summary = record["name"], record["summary"]
        arm = record["kwargs"].get("arm")
        target = intent.get("instance_id")
        if intent.get("arm") and arm != intent["arm"]:
            target = None
            if arm in ("left", "right"):
                intent = {}
        if "PerceptionChoiceRequired" in (record["error"] or ""):
            self.choice = True
        if name == "find" or (record["error"] and name in ("measure", "openvl_remeasure", "openvl_locate_candidate")):
            self.cancel_candidate()
        if not self.loaded and record["error"] and name in ("measure", "openvl_remeasure", "openvl_locate_candidate"):
            self.operations.failure("localization", step=step)
        if name == "gaph_fast" and summary.get("suggestion") and self._target():
            if str(record["kwargs"]["instance_id"]) == str(self._target()):
                plan = summary["suggestion"]
                if self.focus.get("arm") in (None, plan["contact"]["arm"]):
                    self.operations.proposed(dict(instance_id=self._target(), best=plan), source="fast")
                    self.incremental.clear()
        if name == "gaph_agp" and not record["error"]:
            self.workspace_used(record["kwargs"]["instance_id"])
        if name == "gaph_query" and not record["error"]:
            query_target = self._target()
            if (summary.get("instance_id") == query_target and summary.get("reference_id") == self.focus.get("reference")
                    and (not self.focus.get("arm") or summary.get("arm", self.focus["arm"]) == self.focus["arm"])
                    and summary.get("operation") == self.focus.get("operation", "grasp")):
                self.geometry = dict(summary)
                self.operations.proposed(self.geometry)
                self.incremental.clear()
        self.operations.action(record, self.guard.context(), step)
        active = self.operations.active
        if (active and not record["stateful"] and not record["kwargs"].get("dry_run")
                and name in ("goto", "both", "gripper")
                and (active.get("recovery") or {}).get("reason") in ("unreachable", "obstruction")):
            # A rejected call does not change the scene, but invalidates this route.
            self.geometry = None
            self.guard.cancel_approach()
        if self.incremental and (record["stateful"] or record["error"] and name in ("goto", "both", "gripper")):
            if not self.operations.pregrasp:
                self.incremental.clear()
        if not record["stateful"]:
            return
        self.geometry = None
        self.new_info = self.choice = self.raw_view = False
        self.seen_cameras.clear()
        self.latest_review = None
        record.update(step=step, instance_id=target)
        if name == "gripper" and arm in ("left", "right"):
            state = self.host._state().arms[arm]
            record["kwargs"].update(xyz=state.at, yaw=state.angles[1])
        outcomes = {}
        if name != "both" and ((record["error"] or "").startswith("Dropped:") or summary.get("dropped")):
            for side in ([arm] if arm in ("left", "right") else list(self.loaded)):
                outcomes[side] = "dropped"
        if name == "both":
            for side in ("left", "right"):
                if (summary.get(side) or {}).get("dropped"):
                    outcomes[side] = "dropped"
        for side, close, held in grip_reports(SimpleNamespace(tool=name, **record)):
            if self.partial_opening and self.partial_opening["arm"] == side:
                self.partial_opening = None
            if close and held is not None:
                outcomes[side] = "holding" if held else "empty_grasp"
            elif not close and held is False and side in self.loaded:
                outcomes[side] = "release"
            elif not close and held is False and name == "gripper" and summary.get("goal", 1) < 1:
                self.partial_opening = dict(arm=side, goal=summary["goal"], opening=summary.get("opening"))
        self.wrist_view = None
        self.continuation = None
        if self.contacts:
            links = self.contacts.update(record, outcomes, candidate=self.candidate, focus=intent,
                                         multiple=self.multiple or bool(self.loaded) or bool(self.focus and not intent))
            self._revoke(self.contacts.revoked)
        else:
            # The native driver retains its ordinary carry bookkeeping. Do not
            # reconstruct visual history or assign identities from recency.
            links = {}
            for side, effect in outcomes.items():
                carried = self.host.scene.carried.get(side, {})
                identity = next(iter(carried)) if effect == "holding" and len(carried) == 1 else None
                if effect in ("release", "dropped"):
                    identity = self.loaded.get(side)
                links[side] = dict(instance_id=identity, provisional=identity is not None, basis="native_only")
                if effect == "holding" and side in self.loaded and self.loaded[side] == identity:
                    links[side]["continued"] = True
        if self.contacts and self.contacts.follow:
            self.effects.follow(step, {a: e for a, e in self.contacts.follow.items()
                                       if a not in outcomes and e["seq"] == self.host.snap.seq})
            self.log(dict(kind="adaptive_follow", step=step, evidence=self.contacts.follow.copy()))
        if self.effects:
            self.operations.check(self.effects.context(step))
        if not outcomes:
            self.objects.motion(step=step)
        for side, effect in outcomes.items():
            link = links[side]
            identity = link["instance_id"]
            if identity is not None:
                self.counts["provisional_effects" if link["provisional"] else "focused_effects"] += 1
            if effect == "holding":
                # Contact evidence lives on the arm. A pre-close candidate is
                # never an intent for the next grip or for the free hand.
                self.candidate = None
                self.multiple = False
                self.loaded[side] = identity
                if not link.get("continued"):
                    self.close_points[side] = self.host._state().arms[side].at
            else:
                self.loaded.pop(side, None)
                self.close_points.pop(side, None)
            if name == "both":
                record.setdefault("arm_instances", {})[side] = identity
            if side == arm:
                record["instance_id"] = identity
            self.objects.motion(step=step, arm=side, outcome=effect, instance_id=identity, association=link)
            summary.setdefault("associations", {})[side] = link
            if not link.get("continued"):
                self.pending.pop(side, None)
            event = dict(arm=side, instance_id=identity, outcome=effect, step=step,
                         basis=link["basis"], provisional=link["provisional"])
            if len(outcomes) > 1:
                event["simultaneous"] = True
            for key in ("possible_part_of", "native_carrier_id", "measurement_id", "continued",
                        "intended_instance_id", "close_step"):
                if key in link:
                    event[key] = link[key]
            if effect == "holding" and link["basis"] == "rebound_carry" and not link.get("continued"):
                self.counts["reassociations"] += 1
            if (effect == "holding" and identity is None and intent and not link.get("continued")
                    and (intent.get("arm") == side or name != "both" and not intent.get("arm"))):
                event["intended_instance_id"] = intent["instance_id"]
            if identity is None and effect == "holding":
                # Expose ambiguous native hints separately from the identity used for learning.
                event["unverified_carry_ids"] = list(self.host.scene.carried.get(side, {}))[:4]
            if not link.get("continued"):
                if effect != "empty_grasp":
                    self.pending[side] = event
                if self.effects:
                    self.effects.begin(event, self.host._state().arms[side].at)
            event["operation_id"] = self.operations.effect(event)
            self.counts[effect] += 1
            self.log(dict(kind="object_effect", **event))
        if self.held_pose:
            self.held_pose.after(record, outcomes, links, follow=self.contacts.follow)

    def cancel_candidate(self):
        self.guard.cancel_approach()
        if self.incremental:
            self.incremental.clear()
        if not self.focus and not self.loaded:
            self.operations.clear()
        elif self.operations.active and self.operations.active.get("waypoint"):
            self.operations.failure("localization", step=self.host.snap.step)
            self.geometry = None
        if self.contacts:
            self.contacts.clear_approach()
        self.multiple = False
        if self.candidate:
            self.candidate = None
            self.geometry = None

    def _current_views(self):
        """Use only raw camera pixels registered after the last motion in this cell."""
        views = set()
        for item in reversed(self.pos.evidence.values()):
            if item["sequence"] != self.pos.sequence:
                break
            if (item["type"] != "image" or not item["current_eligible"]
                    or item["motion_epoch"] != self.pos.motion_epoch):
                continue
            source = item["capture_source"]
            if source.get("camera") and source.get("current_camera_pixels"):
                views.add((source["camera"], item["sha256"]))
        return tuple(sorted(views))

    def workspace_used(self, identity):
        """A validated operation on a cached handle need not reopen the workspace."""
        target = self._target()
        if target and str(identity) == str(target) and self.workspace_version is None:
            self.workspace_version = target, self.objects.query(target).get("version")

    def after_cell(self, records, error):
        views = self._current_views()
        cameras = {camera for camera, _ in views}
        self.new_info |= bool(cameras - self.seen_cameras)
        self.seen_cameras.update(cameras)
        # Count once per cell, whether opening a workspace or querying a cached one.
        # A new measurement, additional view or motion breaks the run.
        target = self._target()
        version = (target, self.objects.query(target).get("version")) if target else None
        if version != self.agp_version or any(r["stateful"] for r in records) or self.new_info:
            self.agp_cells = 0
        self.agp_version = version
        if version and version == self.workspace_version:
            self.agp_cells += 1
        self.workspace_version = None
        attempt = self.attempts.update(records, goal=self.pos.active, step=self.host.snap.step,
                                       instance_id=target,
                                       evidence={"info": self.new_info, "views": views}, error=error)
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

    def _geometry_stage(self, obj, observation, attempt, release, pending, *, at_pregrasp=False):
        """Compute once per current measurement, or explain why the stage abstained."""
        if self.choice:
            return "ambiguity"
        if not obj:
            return "no_unique_target"
        if not obj["current"]:
            return "measurement_stale"
        if observation["action"] == "inspect_identity":
            return "identity"
        reference = self.focus.get("reference")
        operation = self.focus.get("operation", "grasp")
        arm = self.focus.get("arm")
        if reference and not self.objects.query(reference)["current"]:
            return "reference_stale"
        if not self.gaph:
            return "geometry_disabled"
        if operation == "grasp":
            active = self.operations.active or {}
            if active.get("phase") == "released":
                return "verify_effect"
            recovery = active.get("recovery") or {}
            if recovery.get("reason") in ("unreachable","obstruction","localization") and not self.geometry:
                return "refresh_before_retry"
            if (release or pending or attempt.get("outcome") in ("dropped", "held_unverified")
                    or observation["action"] in ("verify_lift", "verify_placement")):
                return "verify_effect"
            carrying = arm in self.loaded if arm else bool(self.loaded)
            if carrying or obj["instance_id"] in self.loaded.values():
                return "arm_loaded"
        if self.geometry is None:
            target = obj["instance_id"]
            try:
                args = dict(operation=operation, reference=reference, arm=arm)
                if operation == "grasp" and self.lift_m:
                    args["lift_m"] = self.lift_m
                value = None
                if operation == "grasp":
                    value = self.incremental.refresh(self.gaph, target, arm, self.lift_m, at_pregrasp=at_pregrasp)
                if value is None:
                    value = self.gaph.dispatch("gaph_query", (target,), args)
                else:
                    self.counts["incremental_" + value["revision_mode"]] += 1
                    self.log(dict(kind="gaph_revision", **value))
            except CallFailed as exc:
                self.incremental.clear()
                self.geometry = dict(status="needs_observation", reason=exc.text[:140], operation=operation, instance_id=target)
            else:
                self.geometry = geometry_summary(value)
                if operation == "grasp" and self.geometry.get("best"):
                    snapshot = dict(self.geometry, best=value["candidates"][0])
                    self.incremental.remember(self.gaph, target, snapshot, arm, self.lift_m)
                else:
                    self.incremental.clear()
            self.operations.proposed(self.geometry)
            self.counts["automatic_queries"] += 1
            self.log(dict(kind="adaptive_geometry", geometry=self.geometry, version=obj["version"],
                          provisional=bool(self.candidate), measurement_id=obj["source"].get("measurement_id")))
        return None

    def _held_lift(self, target):
        # Only use an associated, single held target and an explicit pickup extent.
        # Do not reuse a hypothetical approach plan after motion.
        if not self.gaph or not self.lift_m or not target or len(self.loaded) != 1 or self.focus.get("reference"):
            return None
        arm, identity = next(iter(self.loaded.items()))
        if target != identity or self.focus.get("arm") not in (None, arm):
            return None
        if self.continuation is None:
            from .gaph.query import held_lift

            state = self.host._state().arms[arm]
            value = held_lift(self.host.driver, arm, state, self.close_points[arm], self.lift_m)
            self.continuation = dict(value, instance_id=identity, arm=arm, step=self.host.snap.step)
            self.log(dict(kind="adaptive_held_lift", **self.continuation))
        return self.continuation

    def _choices(self):
        """Join current public Thing measurements to their own evidence, without choosing a target."""
        snap = self.host.snap
        if snap.pictures_behind:
            return []
        things = {t.id: t for t in self.host.scene.things()}
        choices = []
        for row in self.objects.query()["objects"]:
            identity = row["instance_id"]
            thing = things.get(identity)
            if (not row["current"] or not row["source"].get("measurement_id") or not thing or not thing.found
                    or (thing.step, thing.seq) != (snap.step, snap.seq)
                    or any(m.seq != snap.seq for m in thing.masks.values())):
                continue
            choice = dict(instance_id=identity, label=row["label"], measurement_id=row["source"]["measurement_id"],
                          views=len(set(thing.views)), identity_evidence=row.get("identity_evidence", {}))
            if thing.warning:
                choice["warning"] = thing.warning[:180]
            elif choice["views"] >= 2 and thing.center_xyz and all(map(math.isfinite, thing.center_xyz)):
                choice["center_xyz"] = [round(v, 4) for v in thing.center_xyz]
                if thing.size and all(map(math.isfinite, thing.size)):
                    choice["size"] = [round(v, 4) for v in thing.size]
                for key in ("top", "grip_yaw", "err_mm"):
                    value = getattr(thing, key)
                    if value is not None and math.isfinite(value):
                        choice[key] = round(value, 4 if key == "top" else 2)
            if self.pos and (record := self.pos.current_measurements.get(identity)):
                if (record["motion_epoch"] == self.pos.motion_epoch and record["evidence_id"] in self.pos.evidence
                        and record.get("step") == thing.step):
                    choice.update(evidence_id=record["evidence_id"], call=record["call"])
            choices.append(choice)
        return sorted(choices, key=lambda c: c["instance_id"])[:6]

    def decision(self, checks, budget_low):
        attempt = self.attempts.context() if self.attempts else {}
        target = self._target()
        question = self.pos._decision().get("reviewed_question") if self.pos else None
        # Only route on the last view, never on coordinates from an old measurement.
        obj = self.read_object(target) if target else {}
        obs = self.objects.suggest(target, gap=question or "task") if target else {}
        ref = self.focus.get("reference")
        release = next((r for r in checks if r["phase"] == "need_view"), checks[0] if checks else None)
        event = next((p for p in self.pending.values() if p["outcome"] == "dropped"), None)
        if not event:
            event = next(iter(self.pending.values()), {})
        raw = self.pos.has_current_image() if self.pos else self.raw_view
        pending = event.get("outcome") if not raw else None
        # A tilted/occluded image can leave the hold reminder pending after
        # a physical trial. Never prescribe repeated lifts with unknown identity.
        if pending == "holding" and event["arm"] in self.close_points:
            arm = event["arm"]
            if self.host._state().arms[arm].at[2] - self.close_points[arm][2] >= .01:
                pending = "lifted_unverified"
        if target and attempt.get("instance_id") not in (None, target):
            attempt = {}
        skipped = self._geometry_stage(obj, obs, attempt, release, pending)
        if skipped:
            self.geometry = None
        decision = route(attempt, choice=self.choice, release=release, observation=obs,
                         geometry=self.geometry, question=question, trapped=self.pos.recovery if self.pos else None,
                         budget_low=budget_low, pending=pending)
        if skipped == "reference_stale" and decision["reason"] not in ("release", "placement_check", "dropped", "test_lift"):
            decision.update(mode="observe", reason=skipped, advice=f"Refresh reference Thing#{ref} in the same view.")
        if self.candidate and decision["mode"] == "act" and self.geometry:
            decision["advice"] = "Confirm the candidate matches the requested object first. " + decision["advice"]
        if self.agp_cells >= 3 and target and obj["current"] and not (release or pending or self.choice or self.loaded):
            decision.update(mode="repair", reason="agp_stall", request_review=False,
                            advice="Repeated AGP on this measurement. Use native (row,col) mask pixels, never "
                                   "normalized coordinates. Choose a feasible approach or change the view.")
        if ((obj.get("lift_check", {}).get("status") == "inconsistent"
             or self.contacts and any(x["status"] == "inconsistent" and x["seq"] == self.host.snap.seq
                                      for x in self.contacts.follow.values())) and not self.choice
                and not release and pending != "dropped"):
            decision.update(mode="verify", reason="lift_mismatch", request_review=not budget_low,
                            advice="Recheck identity, occlusion and grip before transport. Motion disagrees.")
        decision.pop("compute")
        data = dict(focus=self.focus, attempt=attempt, next=decision)
        if skipped:
            data["geometry_skip"] = skipped
        if (skipped == "no_unique_target" and self.multiple and not self.loaded
                and decision["reason"] in ("native", "knowledge_gap")):
            choices = self._choices()
            if len(choices) > 1:
                data["choices"] = choices
                decision.update(mode="observe", reason="multiple_instances",
                                advice="Compare current labels and masks. A part and its parent can overlap. "
                                       "Use robot.focus(id) on the intended Thing or specify a reference for "
                                       "a relative operation. Do not infer identity from measurement order.")
        if not (self.choice or release or pending in ("release", "dropped") or decision["reason"] == "lift_mismatch"):
            missing_hold = (obj.get("status") == "missing" and obs.get("action") == "verify_lift"
                            and target in self.loaded.values())
            held = None if missing_hold else self._held_lift(target)
            if missing_hold and decision["reason"] in ("verify_lift", "test_lift", "native", "verify_displacement"):
                decision.update(mode="verify", reason="verify_hold", advice=obs["reason"])
            if held:
                data["held_lift"] = held
                if held["status"] == "preview":
                    decision.update(mode="verify", reason="held_lift",
                                    advice="Check that the object follows. If stable, inspect the fixed-wrist "
                                           "continuation from the actual pose and preview before moving.")
                elif held.get("tilt_preview"):
                    decision.update(mode="verify", reason="inspect_tilt",
                                    advice="Fixed wrist failed. Check identity, slip, tilt tolerance and obstacles. "
                                           "Only for a stable tilt-safe object, dry-run held_lift.tilt_preview first.")
                elif held["status"] == "no_fixed_wrist_path":
                    decision.update(mode="repair", reason="carry_path",
                                    advice="No tested fixed-wrist continuation. Preview a changed approach "
                                           "from the actual pose. Keep the grip and check for slip.")
                elif held["status"] == "verify_displacement":
                    decision.update(mode="verify", reason="object_displacement",
                                    advice="Jaw height alone is insufficient. Verify object displacement and grip.")
            if self.loaded and decision["reason"] in ("change_view", "remeasure", "native"):
                decision.update(mode="verify", reason="verify_hold",
                                advice="Check identity and slip in a raw view. Keep the grip while planning transport.")
        if self.candidate and not self.choice:
            data["candidate"] = dict(self.candidate, current=obj["current"])
        if self.partial_opening:
            data["partial_opening"] = dict(self.partial_opening,
                advice="This is an opening, not a closed grip or an empty grasp. Check alignment before a close.")
        if self.geometry and not self.choice:
            data["geometry"] = self.geometry
        if obj:
            keys = ("status", "version", "comparison", "warning", "lift_check", "identity_evidence") if obj["current"] else ("status", "version")
            data["object"] = {key: obj.get(key) for key in keys}
        if (self.wrist_view and obj.get("current")
                and (not self.gaph or (self.geometry or {}).get("status") == "needs_observation")):
            data["wrist_view"] = self.wrist_view
            if decision["mode"] == "observe" and decision["reason"] == "needs_observation":
                decision["advice"] = (f"Inspect wrist_view and clearance. robot.reobserve({target}) moves "
                                      "to this view and remeasures. Recheck identity before grasping.")
        if self.contacts and self.contacts.follow:
            current_follow = {a: e for a, e in self.contacts.follow.items() if e["seq"] == self.host.snap.seq}
            if current_follow:
                data["visual_follow"] = current_follow
        arrival = self.guard.context()
        if arrival:
            data["arrival"] = arrival
            stopped = [a for a, item in arrival.items() if item["close_blocked"]]
            if stopped and not (release or pending or self.choice or self.loaded):
                decision.update(mode="repair", reason="blocked_descent",
                                advice=f"Inspect the obstruction and reposition {', '.join(stopped)} before closing.",
                                request_review=not budget_low and attempt.get("failures", 0) >= 2)
                missed = [a for a in stopped if arrival[a].get("approach", {}).get("missing_descent")]
                if missed and len(missed) == len(stopped):
                    decision.update(reason="missing_descent", advice=arrival[missed[0]]["approach"]["advice"])
        if not self.visual and "robot.remeasure(o.id)" in (decision.get("advice") or ""):
            decision["advice"] = decision["advice"].replace("robot.remeasure(o.id)", "robot.measure(o)")
        if self.effects:
            evidence = self.effects.context(self.host.snap.step)
            if evidence:
                data["effects"] = evidence
            if (len(self.loaded) == 1 and obj.get("status") != "missing"
                    and decision["reason"] in ("verify_hold", "test_lift", "verify_displacement")
                    and not self.choice and not release):
                side = next(iter(self.loaded))
                check = evidence.get(side, {})
                if check.get("status") == "consistent" and check["outcome"] == "holding":
                    decision.update(mode="act", reason="motion_consistent", request_review=False,
                                    advice=f"Motion agrees with the {side} grip. Check clearance and identity "
                                           "before continuing. Do not infer completion.")
            if (not self.choice and any(e["status"] == "inconsistent" for e in evidence.values())
                    and decision["reason"] not in ("blocked_descent", "missing_descent", "dropped", "lift_mismatch")):
                data.pop("held_lift", None)
                decision.update(mode="verify", reason="effect_mismatch", request_review=not budget_low,
                                advice="Observed displacement disagrees. Recheck identity, grasp and support in current views.")
        operation = self.operations.view()
        if operation:
            data["operation"] = operation
            if (operation.get("waypoint") and operation["phase"] == "pregrasp"
                    and decision["reason"] in ("ranked_grasp","remeasure","native","missing_descent")):
                decision["advice"] = "Pregrasp reached. Check clearance and preview operation.waypoint for contact before closing."
        other = {arm: self.operations.view(arm) for arm,row in self.operations.arms.items()
                 if row is not self.operations.active}
        if other:
            data["arm_operations"] = other
        check = self._recovery_check()
        if not check or check.get("source") != "execution_gate":
            route_check(data, check, self.last_check)
        if self.pending:
            data["unverified_reports"] = list(self.pending.values())
        if self.latest_review and self.latest_review["epoch"] == self.pos.motion_epoch:
            data["review"] = self.latest_review
        if (decision["mode"] in ("observe", "repair", "compute") and not self.choice and not pending
                and not budget_low and not decision.get("check")):
            suggestion = self.policy.suggest(attempt)
            if suggestion:
                data["historical_recovery"] = suggestion
        return data

    def delivered(self):
        self.partial_opening = None
        # Showing a view retires a reminder only. It does not establish the effect.
        raw = self.pos.has_current_image() if self.pos else self.raw_view
        if raw:
            self.pending.clear()

    def report(self):
        return dict(guard=self.guard.report(), policy_enabled=self.policy.enabled,
                    events=dict(self.counts), routes=dict(self.routes),
                    attempts=self.attempts.report() if self.attempts else {"cells": 0}, audited_goal_events=self.counts["audited_satisfied"])
