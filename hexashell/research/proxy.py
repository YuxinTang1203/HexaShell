"""Compose only requested cell tools, keeping the benchmark's native Robot base."""


def extend(base, modules):
    mixins = [AdaptiveMixin] if "adaptive" in modules else []
    if "adaptive" in modules and "gaph" in modules:
        mixins.append(ApproachMixin)
    if "adaptive" in modules and "openvl" in modules:
        mixins.append(MemoryMixin)
        if "gaph" in modules:
            mixins.append(CarryMixin)
    if modules & {"minimal", "adaptive"}:
        mixins.append(WristViewMixin)
    if "openvl" in modules:
        from .openvl.proxy import OpenVLMixin
        mixins.append(OpenVLMixin)
    if "gaph" in modules:
        from .gaph.proxy import GaphMixin, MinimalGaphMixin, TaskMixin
        extended = TaskMixin if "no_agp" in modules else GaphMixin
        mixins.append(MinimalGaphMixin if "minimal" in modules else extended)
    return type("Robot", (*mixins, base), {"__doc__": base.__doc__}) if mixins else base


def _id(target):
    from ..robot.results import Thing
    if isinstance(target, Thing):
        if not target.found:
            raise ValueError("Measure this instance in the current view first")
        return target.id
    return target


class WristViewMixin:
    def reobserve(self, target):
        """Move to the current native wrist suggestion and remeasure on arrival."""

        identity = _id(target)
        pose = self._call("wrist_view_pose", (identity,), {})
        native = not hasattr(self, "remeasure")
        if native:
            thing = next(o for o in self.things if o.id == identity)
        move = self.goto(**pose)
        measurement = None
        if move.ok:
            measurement = self.measure(thing) if native else self.remeasure(identity)
        return dict(move=move, measurement=measurement)


class AdaptiveMixin:
    """Object references are Scene IDs. Focus records intent only."""

    def operation(self, arm=None):
        """Read current intent, next preview and recovery. No motion or observation."""
        return self._call("adaptive_operation", (arm,), {})

    def check_recovery(self, arm=None, *, expected=None):
        """Check a current recovery via native measurements, a raw look or one dry run.

        Pass next["check"] as expected to reject a stale request. Never move or change focus.
        """
        check = self._call("adaptive_recovery_check", (arm,), {"expected": expected})
        if not check:
            return {"check": None, "operation": self.operation(arm)}
        result = {"check": check}
        side = check["arm"]
        if check["kind"] == "preview":
            params = dict(check["preview"], dry_run=True)
            result["preview"] = self.goto(**params)
        elif check["kind"] == "measure":
            observed = []
            for identity in check["targets"]:
                if hasattr(self, "remeasure"):
                    obj = self.remeasure(identity)
                else:
                    prior = next((o for o in self.things if o.id == identity), None)
                    if prior is None:
                        break
                    obj = self.measure(prior)
                observed.append(obj)
                if not obj.found:
                    break
            result["measurements"] = observed
            if not observed or not observed[-1].found:
                self.look()
        else:
            self.look()
        result["operation"] = self.operation(side)
        if side:
            result["status"] = self.action_status(side)
        return result

    def confirm_action(self, arm, action, *, evidence=None, emergency=False):
        """After visual inspection, acknowledge one transport or release. No motion."""
        return self._call("adaptive_confirm", (arm,), dict(action=action, evidence=evidence, emergency=emergency))

    def action_status(self, arm):
        """Read actual arrival and evidence of an effect. No movement or new image."""
        return self._call("adaptive_status", (arm,), {})

    def focus(self, target=None, *, reference=None, operation="grasp", arm=None, lift_m=None):
        """Bind future attempts to a measured Thing. Call without arguments to clear."""
        return self._call("adaptive_focus", (_id(target),),
                          dict(reference=_id(reference), operation=operation, arm=arm, lift_m=lift_m))


class ApproachMixin:
    def approach(self, target, *, arm=None, center_along=False):
        """Move the empty hand to a chosen Thing's checked contact. Never close.

        Use center_along=True only for a symmetric whole object whose center
        should also anchor the held pose. Requires a fresh vertical plan.
        This explicitly selects a target. Each leg is a native goto from the
        measured pose. A changed plan or missed arrival stops the cell.
        """
        from ..robot.proxy import RobotError
        from ..robot.results import Thing

        version = (target.guidance or {}).get("version") if isinstance(target, Thing) else None
        identity = _id(target)
        options = dict(arm=arm, version=version)
        if center_along is not False:
            options["center_along"] = center_along
        op = self._call("adaptive_approach", (identity,), options)
        side = op["arm"]
        token = op["operation_id"], op["plan_revision"]
        stages = ("pregrasp", "contact") if op["waypoint"]["stage"] == "pregrasp" else ("contact",)
        for stage in stages:
            leg = op.get("waypoint") or {}
            pose = leg.get("preview", {})
            if (leg.get("stage") != stage or pose.get("arm") != side or pose.get("grip") != "open"
                    or op.get("instance_id") != identity or op.get("arm") != side
                    or (op.get("operation_id"), op.get("plan_revision")) != token):
                raise RobotError("Approach changed. Inspect the current operation before moving")
            preview = self.goto(**pose, dry_run=True)
            if not preview.dry_run or not preview.ok:
                raise RobotError(f"Approach stopped before {stage}. Inspect the path: {preview}")
            sweep = preview.path_review or {}
            if sweep.get("status") in ("needs_revision", "needs_observation"):
                raise RobotError(f"Approach stopped before {stage}: {sweep['reason']}. {sweep['advice']}")
            review = preview.geometry_review or {}
            if review.get("status") in ("needs_revision", "needs_observation"):
                raise RobotError(f"Approach stopped before {stage}: {review['reason']}. {review['advice']}")
            move = self.goto(**pose)
            status = self.action_status(side)
            op = status["operation"] or {}
            receipt = op.get("arrival") or {}
            arrival_fit = (move.geometry_review or {}).get("arrival", {})
            if (arrival_fit.get("status") in ("needs_revision", "needs_observation")
                    or not move.ok or not move.moved or receipt.get("step") != status["step"]
                    or receipt.get("stage") != stage or receipt.get("status") != "matched"
                    or receipt.get("outside_projected_margin") or status["gate"]["restricted"]
                    or (stage == "contact" and (status["arrival"] or {}).get("close_blocked"))
                    or (status["arrival"] or {}).get("obstruction_step") is not None
                    or op.get("instance_id") != identity or op.get("arm") != side
                    or (op.get("operation_id"), op.get("plan_revision")) != token):
                raise RobotError(f"Approach stopped after {stage}. Check robot.action_status({side!r}) before closing")
        return move


class CarryMixin:
    def carry_preview(self, arm, center_xyz=None, *, yaw=None, instance_id=None):
        """Preview a gripper pose for the desired world object center. No motion or release."""
        return self._call("adaptive_carry", (arm,), dict(center_xyz=center_xyz, yaw=yaw, instance_id=_id(instance_id)))


class MemoryMixin:
    def held_pose(self, arm=None):
        """Read hand-relative tracking. A prediction is not an observed effect."""
        return self._call("adaptive_held_pose", (arm,), {})

    def object_memory(self, target=None):
        """Read one object's history or a summary of tracked objects."""
        return self._call("adaptive_memory", (_id(target),), {})
