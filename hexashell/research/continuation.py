"""Connect held-object estimates and per-action preconditions to native RoboDojo calls."""

from math import dist, isfinite

from ..motion.driver import REACH_M
from .execution_gate import ExecutionGate


def continuation_guide(selected):
    lines = [
        "Keep the object, reference and observation roles separate. Read o.guidance['role']. "
        "Use robot.focus(o, arm=side) to choose an object. Measuring a support does not choose it.",
        "If action_status reports gate.restricted, inspect robot.action_status(side)['gate'] and the actual grip. "
        "Use robot.look() and inspect the returned image before continuing. "
        "Only if the view or a matching measurement resolves the risk, use "
        "robot.confirm_action(side, 'transport', evidence=robot.action_status(side)['gate']['evidence']) "
        "for one move, or 'release' for one separate gripper call. Recheck after motion. "
        "Never claim success from a prediction or confirmation.",
    ]
    if "openvl" in selected:
        lines.append(
            "robot.held_pose(side) estimates the object center, orientation and uncertainty. "
            "A predicted center is not a measured point. Verify after release and withdrawal."
        )
        if "gaph" in selected:
            lines.append(
                "robot.carry_preview(side, center_xyz, instance_id=o.id) converts a desired world "
                "OBJECT center to a checked gripper suggestion. Optional yaw sets object short-axis degrees. "
                "Inspect status, clearance and uncertainty before moving. It does not release. "
                "Omit center_xyz only for an explicit stack relation with a current measured reference."
            )
    return "\n".join(lines)


class Continuation:
    def __init__(self, adaptive):
        self.a = adaptive
        if adaptive.visual:
            from .held_pose import HeldPose

            adaptive.held_pose = HeldPose(adaptive.host, adaptive.log)
        adaptive.gate = self.gate = ExecutionGate(adaptive)
        self.raw_pictures = set()
        self.visible = set()
        self.before = {}
        self.release_origins = {}
        self.checks = {}

    def before_request(self, messages):
        self.visible = self.raw_pictures.intersection(
            p["_picture"]
            for m in messages
            if isinstance(m.get("content"), list)
            for p in m["content"]
            if "_picture" in p
        )

    def delivered(self):
        if self.visible:
            self.gate.view_delivered()
            self.raw_pictures.difference_update(self.visible)
            self.visible.clear()

    def _support_center(self, arm, identity):
        """Use only an explicit support relation and the present, measured reference."""
        focus = self.a.focus
        if (
            not identity
            or focus.get("instance_id") != identity
            or focus.get("arm") not in (None, arm)
            or focus.get("operation") != "stack"
            or not focus.get("reference")
        ):
            return None
        base = self.a.objects.query(focus["reference"])
        pose = self.a.held_pose.view(arm)
        if (
            not base["current"]
            or base.get("warning")
            or len(set(base.get("views", ()))) < 2
            or pose.get("instance_id") != identity
            or not pose.get("height_m")
            or base.get("relations", {}).get("on", "").startswith("held by")
        ):
            return None
        g = base.get("geometry") or {}
        if (
            not g.get("center_xyz")
            or g.get("top") is None
            or g.get("err_mm") is None
            or not 0 <= g["err_mm"] / 1000 + pose["uncertainty_m"] <= REACH_M
            or focus["reference"] in self.a.loaded.values()
        ):
            return None
        return [*g["center_xyz"][:2], g["top"] + pose["height_m"] / 2]

    def _preview(self, arm, center_xyz, yaw=None, instance_id=None):
        if not self.a.held_pose or not self.a.gaph or arm not in self.a.host.rig.arms:
            raise ValueError("Carry preview requires a valid arm, OpenVL and GAPH")
        if self.gate.status(arm)["restricted"]:
            return dict(status="needs_observation", reason="check_grip_and_dependency")
        if center_xyz is None:
            center_xyz = self._support_center(arm, self.a.loaded.get(arm))
            if center_xyz is None:
                return dict(
                    status="needs_observation",
                    reason="need_object_center_or_current_support",
                )
        return self.a.held_pose.suggest(arm, center_xyz, yaw, instance_id=instance_id)

    def dispatch(self, name, args, kwargs):
        (arm,) = args
        if name == "adaptive_approach":
            from .native_action import prepare_approach
            return prepare_approach(self.a, arm, **kwargs)
        if name == "adaptive_confirm":
            return self.gate.confirm(arm, **kwargs)
        if name == "adaptive_held_pose" and self.a.held_pose:
            if arm is not None and arm not in self.a.host.rig.arms:
                raise ValueError("Specify left, right or omit the arm")
            return self.a.held_pose.view(arm)
        if name == "adaptive_carry":
            result = self._preview(arm, **kwargs)
            self.a.log(
                dict(
                    kind="adaptive_carry_preview",
                    arm=arm,
                    step=self.a.host.snap.step,
                    status=result["status"],
                    reason=result.get("reason"),
                )
            )
            return result
        data = self.a.dispatch(name, args, kwargs)
        if name == "adaptive_status":
            data["gate"] = self.gate.status(arm)
            if self.a.held_pose:
                data["held_pose"] = self.a.held_pose.view(arm)
            if arm in self.checks:
                data["placement_check"] = self.checks[arm].copy()
        return data

    def before_motion(self, name, params):
        self.gate.before(name, params)
        self.before = self.a.held_pose.view() if self.a.held_pose else {}

    def after(self, record, pictures, sources):
        if record["stateful"]:
            self.raw_pictures.clear()
            self.visible.clear()
            self.checks.clear()
            self.release_origins = {
                a: o
                for a, o in self.release_origins.items()
                if o["instance_id"] not in self.a.loaded.values()
            }
            for side in self.a.host.rig.arms:
                row = self.a.operations.view(side) or {}
                result = row.get("result") or {}
                if side in self.a.loaded:
                    self.release_origins.pop(side, None)
                if (
                    result.get("step") != self.a.host.snap.step
                    or result.get("outcome") != "release"
                ):
                    continue
                self.release_origins.pop(side, None)
                old = self.before.get(side) or {}
                identity = result.get("instance_id")
                if (
                    identity
                    and old.get("instance_id") == identity
                    and old.get("center_xyz")
                    and old.get("risk") in ("observed", "tentative")
                    and old.get("uncertainty_m") is not None
                    and record["name"] == "gripper"
                ):
                    self.release_origins[side] = dict(old, release_step=result["step"])
        self.raw_pictures.update(
            p.number for p in pictures if sources[p.number].get("current_at_delivery")
        )
        self.gate.after(record)

    def measured(self, thing, advice):
        """Check displacement from the last hand prediction without asserting support or success."""
        for arm, origin in list(self.release_origins.items()):
            if thing.id != origin["instance_id"]:
                continue
            self.checks.pop(arm, None)
            if thing.id in self.a.loaded.values():
                self.release_origins.pop(arm)
                continue
            if (
                not advice.get("current")
                or thing.warning
                or len(set(thing.views)) < 2
                or thing.step <= origin["release_step"]
                or not thing.center_xyz
                or thing.err_mm is None
                or not isfinite(thing.err_mm)
                or thing.err_mm < 0
            ):
                continue
            error = dist(thing.center_xyz, origin["center_xyz"])
            tolerance = max(0.005, thing.err_mm / 1000 + origin["uncertainty_m"])
            check = dict(
                arm=arm,
                instance_id=thing.id,
                release_step=origin["release_step"],
                step=thing.step,
                displacement_m=round(error, 5),
                tolerance_m=round(tolerance, 5),
                status="inspect_displacement"
                if error > 2 * tolerance
                else "unverified",
            )
            self.checks[arm] = check
            advice["placement_check"] = check.copy()
            self.a.log(dict(kind="adaptive_release_displacement", **check))

    def decision(self, checks, budget_low):
        data = self.a.decision(checks, budget_low)
        decision = data["next"]
        if self.a.held_pose and (poses := self.a.held_pose.view()):
            data["held_pose"] = poses
        if self.checks:
            data["placement_check"] = {a: c.copy() for a, c in self.checks.items()}
            if any(
                c["status"] == "inspect_displacement" for c in self.checks.values()
            ) and decision["reason"] in (
                "native",
                "placement_check",
                "verify_placement",
                "ranked_grasp",
            ):
                decision.update(
                    mode="verify",
                    reason="placement_mismatch",
                    advice="Object displaced from the predicted release pose. Verify support and identity.",
                )
        restrictions = {}
        for arm in self.a.host.rig.arms:
            state = self.gate.status(arm)
            if state["restricted"]:
                restrictions[arm] = {
                    k: state[k] for k in ("reason", "permitted", "step")
                }
        if restrictions:
            data["execution_checks"] = restrictions
            data.pop("held_lift", None)
            side = next(iter(restrictions))
            check = self.a._recovery_check()
            if check and check["arm"] in restrictions:
                side = check["arm"]
            if decision["reason"] not in ("identity_lost", "hold_mismatch", "target_mismatch", "dropped"):
                decision.pop("check", None)
                evidence = self.visible or self.gate.status(side)["evidence"]
                if not evidence and check and check.get("source") == "execution_gate":
                    decision["check"] = check
                action = f"Inspect robot.check_recovery({side!r}) and the actual grip before continuing."
                held = data.get("held_pose", {}).get(side, {})
                identity = held.get("instance_id")
                if identity and held.get("recheck") == "remeasure_in_hand":
                    action = f"Keep the grip. Check a raw view and robot.remeasure({identity}) from clear views."
                elif identity and held.get("recheck") == "probe_then_remeasure":
                    action = (f"Only if safe, try a small vertical probe and robot.remeasure({identity}) "
                              "again. Inspect actual motion and grip stability.")
                if evidence:
                    if not held.get("recheck"):
                        action = "Review the actual grip before continuing."
                    action += (f" Inspect the current evidence in robot.action_status({side!r})['gate']. "
                               "Only confirm one action if the evidence resolves the risk.")
                decision.update(mode="verify", reason="execution_check", advice=action)
        return data
