"""Episode-local intent, plan revision and observed effects. Never dispatch a robot action."""

from copy import deepcopy
from types import SimpleNamespace

from .execution import motion_parts

# A recommendation is a request to inspect or preview, not permission to move.
_RECOVERY = {
    "localization": (
        "observe",
        "Change the view and measure the intended Thing. Resolve competing masks first.",
    ),
    "unreachable": (
        "preview",
        "Check a changed approach or another free arm with dry_run. Do not retry the same path.",
    ),
    "missing_descent": (
        "preview_contact",
        "Still at pregrasp. Check clearance and preview the descent before closing.",
    ),
    "obstruction": (
        "inspect",
        "Inspect the obstruction and actual pose before repositioning an open hand.",
    ),
    "empty_grasp": (
        "remeasure",
        "Reopen if safe. Refresh the intended Thing and check height, centering and width before retrying.",
    ),
    "dropped": (
        "relocate",
        "Stop transport. Locate the slipped object and check any disturbed support before replanning.",
    ),
    "placement_mismatch": (
        "verify_support",
        "Remeasure the released object and support in the same view. Check displacement before correcting.",
    ),
    "hold_mismatch": (
        "verify_hold",
        "Stop transport and verify grip, object identity and motion in a fresh view.",
    ),
    "target_mismatch": (
        "compare_target",
        "The grip points to another Thing. Compare it with the intended target in current views. "
        "Keep the grip. Only after confirmation use robot.focus(actual_id, arm=side) to change intent.",
    ),
    "identity_lost": (
        "confirm_identity",
        "Verify what is in the hand before using a previous target or transporting it.",
    ),
}


def _operation_parts(record):
    receipt = SimpleNamespace(tool=record["name"], error=record.get("error"),
                              summary=record["summary"], kwargs=record["kwargs"])
    for arm, part, failure in motion_parts(receipt):
        if arm is not None:
            yield arm, part, failure
        elif receipt.tool == "both" and failure in ("blocked", "unreachable_or_path"):
            # A refusal before dispatch or a legacy stop may have no per-arm
            # receipts. Invalidate the requested routes, never infer a grasp.
            for side in ("left", "right"):
                if side in receipt.kwargs or receipt.summary.get(side):
                    yield side, receipt.summary.get(side) or {}, failure


class Operations:
    """One foreground operation, with independent per-arm records for physical outcomes."""

    def __init__(self, log):
        self.log = log
        self.active = None
        self.arms = {}
        self.serial = 0
        self.refusal_serial = 0
        self.plan = None

    def _new(self, identity=None, kind="grasp", reference=None, arm=None):
        self.serial += 1
        return dict(
            operation_id=self.serial,
            revision=0,
            instance_id=identity,
            operation=kind,
            reference=reference,
            arm=arm,
            phase="locating",
        )

    def _update(self, row, **fields):
        if all(k in row and row[k] == value for k, value in fields.items()):
            return
        row.update(fields)
        row["revision"] += 1
        self.log(dict(kind="adaptive_operation", **deepcopy(row)))

    def view(self, arm=None):
        row = self.active
        if arm is not None:
            row = (
                self._for_arm(arm) if row and row["arm"] == arm else self.arms.get(arm)
            )
        return deepcopy(row) if row else None

    def _matching(self, identity):
        """The same measurement can be a reference here and a target on the other arm."""
        if not identity:
            return
        rows = [self.active] + [
            r for r in self.arms.values()
            if r is not self.active and r["phase"] in ("holding", "identity_lost")
        ]
        for row in rows:
            if row and identity in (row["instance_id"], row["reference"]):
                yield row

    def role(self, identity):
        """A measurement's role in the foreground, or its own hand when in the background."""
        for row in self._matching(identity):
            if identity == row["reference"]:
                return "reference", row["operation_id"]
            candidate = row.get("provisional") and not row.get("result")
            return "candidate" if candidate else "target", row["operation_id"]
        return "observation", None

    def clear(self):
        old, self.active, self.plan = self.active, None, None
        if old:
            self.log(
                dict(
                    kind="adaptive_operation_cleared", operation_id=old["operation_id"]
                )
            )
            if old.get("phase") not in (
                "holding",
                "released",
                "dropped",
                "identity_lost",
            ):
                self.arms = {k: v for k, v in self.arms.items() if v is not old}

    def select(self, intent, *, explicit=False):
        if not explicit and any(r["phase"] in ("holding", "identity_lost") for r in self.arms.values()):
            return
        if not intent:
            self.clear()
            return
        target = intent["instance_id"]
        arm = intent.get("arm")
        kind, ref = intent.get("operation", "grasp"), intent.get("reference")
        row = self.active
        if (
            not row
            or (explicit and kind == "grasp" and row["phase"] == "released")
            or row["instance_id"] != target
            or row["operation"] != kind
            or row["reference"] != ref
            or arm
            and row["arm"] not in (None, arm)
        ):
            self.clear()
            row = next(
                (
                    r
                    for side, r in self.arms.items()
                    if arm in (None, side)
                    and (
                        r.get("phase") == "holding"
                        or r.get("phase") == "released"
                        and ref is not None
                    )
                    and (r["instance_id"] == target or explicit)
                    and (r.get("result") or {}).get("instance_id") == target
                ),
                None,
            )
            if row and (row["instance_id"], row["operation"], row["reference"]) != (target, kind, ref):
                # A new intent can use the existing physical receipt, never
                # the old operation number, plan or reference geometry.
                recovery = row.get("recovery")
                if (recovery or {}).get("reason") in ("target_mismatch", "placement_mismatch"):
                    recovery = None
                next_row = self._new(target, kind, ref, row["arm"])
                next_row.update(
                    prior_operation_id=row["operation_id"],
                    result=deepcopy(row["result"]),
                    phase=row["phase"],
                    recovery=deepcopy(recovery),
                )
                self.arms[row["arm"]] = row = next_row
            self.active = row = row or self._new(target, kind, ref, arm)
        if explicit:
            self.plan = None
        fields = dict(provisional=not explicit, operation=kind, reference=ref)
        if explicit:
            fields.update(lift_m=intent.get("lift_m"), waypoint=None)
            if arm:
                fields.update(arm=arm)
        self._update(row, **fields)

    def accept_candidate(self):
        """An explicit approach accepts the current target without retiring its legs."""
        self._update(self.active, provisional=False)

    def failure(self, reason, row=None, *, step=None, refusal=None):
        row = row or self.active
        if not row:
            self.active = row = self._new()
        preserve = reason == "missing_descent" and row["phase"] == "pregrasp"
        if row is self.active and not preserve:
            self.plan = None
        action, advice = _RECOVERY[reason]
        recovery = dict(reason=reason, action=action, advice=advice)
        if refusal:
            recovery["refusal"] = refusal
        # A planner error cannot erase unresolved physical evidence.
        if (row.get("recovery") or {}).get("reason") in (
            "identity_lost",
            "target_mismatch",
            "hold_mismatch",
            "placement_mismatch",
            "dropped",
        ) and reason in ("localization", "obstruction", "unreachable"):
            return
        if refusal is not None:
            # NotExecuted reports do not advance the simulation clock. Distinguish
            # consecutive requests even when both arms rejected the same endpoint.
            self.refusal_serial += 1
            recovery["refusal_seq"] = self.refusal_serial
        if row.get("recovery") != recovery:
            self.log(
                dict(
                    kind="adaptive_recovery",
                    operation_id=row["operation_id"],
                    step=step,
                    instance_id=row["instance_id"],
                    arm=row["arm"],
                    **recovery,
                )
            )
        if preserve:
            self._update(row, recovery=recovery)
            return
        phase = (
            row["phase"]
            if row["phase"] in ("holding", "released", "dropped", "identity_lost")
            else "recover"
        )
        self._update(
            row, phase=phase, recovery=recovery, failure_step=step, waypoint=None
        )

    def measured(self, obj):
        for row in self._matching(obj["instance_id"]):
            self._measurement(row, obj)

    def _measurement(self, row, obj):
        if not obj["current"]:
            if row["phase"] not in ("holding", "identity_lost"):
                self.failure("localization", row, step=obj.get("step"))
            return
        evidence = dict(
            version=obj["version"],
            measurement_id=obj["source"].get("measurement_id"),
            step=obj["step"],
        )
        if row["reference"] == obj["instance_id"]:
            self._update(row, reference_source=evidence, waypoint=None)
            return
        change = dict(source=evidence, waypoint=None)
        if (
            row["phase"] in ("holding", "released")
            and (row.get("recovery") or {}).get("reason") == "localization"
        ):
            change.update(recovery=None)
        if row["phase"] not in ("holding", "released", "identity_lost", "dropped"):
            change.update(phase="measured", recovery=None)
        self._update(row, **change)

    @property
    def pregrasp(self):
        row = self.active
        return bool(
            row
            and (row.get("arrival") or {}).get("stage") == "pregrasp"
            and row["arrival"].get("status") == "matched"
            and row.get("waypoint")
            and row["waypoint"]["stage"] == "contact"
        )

    def proposed(self, geometry, *, source="ranked"):
        row = self.active
        if not row or geometry.get("instance_id") != row["instance_id"]:
            return
        best = geometry.get("best")
        if best and (
            row["phase"] in ("holding", "identity_lost", "released", "dropped")
            or any(
                r["phase"] == "holding" and (r.get("result") or {}).get("instance_id") == row["instance_id"]
                for r in self.arms.values()
            )
        ):
            # A grasp preview from the free arm cannot move an existing
            # grip receipt or restart an operation the other hand finished.
            return
        if not best:
            self.plan = None
            reason = geometry.get("reason", "")
            if reason.startswith(("ik_or_path_failed", "trial_lift_unreachable")):
                self.failure("unreachable", step=geometry.get("step"))
            elif (
                geometry.get("status") == "needs_observation"
                and row["phase"] != "holding"
            ):
                self.failure("localization", step=geometry.get("step"))
            elif (
                (geometry.get("support_consistent") is False or geometry.get("placement_consistent") is False
                 or geometry.get("contained_consistent") is False)
                and row["phase"] == "released"
            ):
                self.failure("placement_mismatch", step=geometry.get("step"))
            elif row["phase"] not in ("released", "holding"):
                self._update(row, phase="assessed", waypoint=None)
            return
        arm = best["contact"]["arm"]
        if self.arms.get(arm, {}).get("phase") in ("holding", "identity_lost"):
            return
        prior = row.get("plan_revision", 0)
        mode = geometry.get("revision_mode", "full")
        resume = geometry.get("resume_contact", False)
        stage = "contact" if resume else "pregrasp"
        self.plan = deepcopy(best)
        self.arms = {k: v for k, v in self.arms.items() if v is not row}
        self.arms[arm] = row
        self._update(
            row,
            arm=arm,
            phase="pregrasp" if resume else "planned",
            plan_source=source,
            plan_revision=prior + 1,
            revision_mode=mode,
            recovery=None,
            waypoint=dict(stage=stage, preview=deepcopy(best[stage])),
        )

    def _for_arm(self, arm):
        row = self.active
        if arm in self.arms and self.arms[arm]["phase"] in ("holding", "identity_lost"):
            return self.arms[arm]
        if row and row["arm"] in (None, arm):
            return row
        return self.arms.get(arm)

    def action(self, record, arrivals, step):
        """Keep a continuation only for a matching arrival. Previews never advance a phase."""
        name, kw, result = record["name"], record["kwargs"], record["summary"]
        if (
            name not in ("goto", "gripper", "both", "wait", "home")
            or kw.get("dry_run")
            or result.get("dry_run")
        ):
            return
        executed, error = record["stateful"], record.get("error") or ""
        if not executed and not error and not result.get("refused"):
            return
        active, plan = self.active, self.plan
        if executed and active:
            self.plan = None
            if active.get("waypoint") or (
                active["phase"] == "recover"
                and (active.get("recovery") or {}).get("reason")
                in ("unreachable", "localization")
            ):
                self._update(active, waypoint=None, phase="remeasure", recovery=None)
        for arm, part, failure in _operation_parts(record):
            row = self._for_arm(arm)
            if not row:
                if failure not in ("blocked", "unreachable_or_path"):
                    continue
                row = self._new(arm=arm)
                self.arms[arm] = row
                if not active:
                    self.active = row
            arrival = arrivals.get(arm) or {}
            if failure == "blocked":
                if executed and arrival.get("step") == step:
                    self._update(
                        row,
                        arrival={
                            k: arrival[k]
                            for k in (
                                "step",
                                "reached",
                                "blocked",
                                "offset_mm",
                                "err_deg",
                            )
                        },
                    )
                missed = (
                    arrival.get("approach", {}).get("missing_descent")
                    and "obstruction_step" not in arrival
                )
                self.failure(
                    "missing_descent" if missed else "obstruction", row, step=step
                )
                continue
            if failure == "unreachable_or_path":
                refusal = {
                    k: deepcopy(part[k])
                    for k in (
                        "target",
                        "target_angles",
                        "at",
                        "angles",
                        "alternatives",
                        "alternative_preview",
                    )
                    if k in part
                }
                if row["arm"] is None:
                    self._update(row, arm=arm)
                self.failure("unreachable", row, step=step, refusal=refusal)
                continue
            if not executed or arrival.get("step") != step or "target" not in part:
                continue
            leg = arrival.get("plan_check") or {}
            receipt = {
                k: arrival[k]
                for k in ("step", "reached", "blocked", "offset_mm", "err_deg")
            }
            receipt.update(
                {
                    k: leg[k]
                    for k in (
                        "stage",
                        "status",
                        "source",
                        "arrival_mm",
                        "outside_projected_margin",
                    )
                    if k in leg
                }
            )
            fields = dict(arrival=receipt)
            if (
                receipt["reached"]
                and (row.get("recovery") or {}).get("reason") == "unreachable"
            ):
                fields["recovery"] = None
            if row is active and row["phase"] not in (
                "holding",
                "released",
                "dropped",
                "identity_lost",
            ):
                if (
                    leg.get("status") == "matched"
                    and leg["instance_id"] == row["instance_id"]
                ):
                    self.arms = {k: v for k, v in self.arms.items() if v is not row}
                    fields.update(arm=arm, phase=leg["stage"], recovery=None)
                    self.arms[arm] = row
                    if (
                        leg["stage"] == "pregrasp"
                        and plan
                        and leg["source"] == row.get("plan_source")
                        and plan["contact"]["arm"] == arm
                    ):
                        fields["waypoint"] = dict(
                            stage="contact", preview=deepcopy(plan["contact"])
                        )
                else:
                    if (
                        receipt["reached"]
                        and not arrival.get("close_blocked")
                        and (row.get("recovery") or {}).get("reason") == "obstruction"
                    ):
                        fields["recovery"] = None
                    fields.update(
                        phase="positioned" if receipt["reached"] else "inspect",
                        waypoint=None,
                    )
            self._update(row, **fields)

    def effect(self, event):
        arm, effect, observed = event["arm"], event["outcome"], event["instance_id"]
        row = self._for_arm(arm)
        closing = effect in ("holding", "empty_grasp") and not event.get("continued")
        if (
            observed
            and self.active
            and self.active["instance_id"] == observed
            and self.active.get("provisional")
            and self.active["phase"] not in ("holding", "identity_lost", "released", "dropped")
            and effect == "holding"
            and (not row or row["phase"] not in ("holding", "identity_lost"))
        ):
            row = self.active
            self.arms = {k: v for k, v in self.arms.items() if v is not row}
        if row and row["arm"] is None and event.get("simultaneous"):
            # An unscoped focus belongs to neither side of a simultaneous
            # close. Iteration order must not choose which hand attempted it.
            row = None
        if (
            row and row.get("provisional") and closing
            and (observed != row["instance_id"] or row["phase"] in ("released", "dropped", "identity_lost"))
        ):
            # A one-off measurement was only a planning candidate. Neither
            # a different pick nor an anonymous grip can inherit that intent.
            if row is self.active:
                self.clear()
            row = None
        if not row or (
            row is not self.active and row["phase"] not in ("holding", "identity_lost")
        ):
            row = self._new(event.get("intended_instance_id") or observed, arm=arm)
            row["provisional"] = not bool(event.get("intended_instance_id"))
        if (
            row is self.active
            and row["phase"] in ("released", "dropped", "identity_lost")
            and closing
        ):
            # A release ends the grip. A later close must not inherit old arrival or plan evidence.
            self.active = row = self._new(
                row["instance_id"], row["operation"], row["reference"], arm
            )
            row["provisional"] = False
        if not self.active:
            self.active = row
        if row is self.active:
            self.plan = None
        self.arms[arm] = row
        result = {
            k: deepcopy(event[k])
            for k in (
                "outcome",
                "step",
                "instance_id",
                "basis",
                "continued",
                "provisional",
                "intended_instance_id",
                "unverified_carry_ids",
                "measurement_id",
            )
            if k in event
        }
        if effect == "holding" and event.get("continued"):
            previous = row.get("result") or {}
            if previous.get("outcome") == "holding" and previous.get("instance_id") == observed:
                result["close_step"] = previous.get("close_step", previous["step"])
        if (
            effect == "holding"
            and row["instance_id"]
            and observed != row["instance_id"]
            and not row.get("provisional")
        ):
            result.setdefault("intended_instance_id", row["instance_id"])
        if event.get("continued") and row.get("result"):
            result["action_step"] = row["result"].get(
                "action_step", row["result"]["step"]
            )
        phase = "released" if effect == "release" else effect
        self._update(
            row,
            arm=arm,
            phase=phase,
            result=result,
            waypoint=None,
            recovery=None,
            verification=None,
        )
        if effect in ("empty_grasp", "dropped"):
            self.failure(effect, row, step=event["step"])
        elif effect == "holding" and not observed:
            self.failure("identity_lost", row, step=event["step"])
        elif effect == "holding" and observed != row["instance_id"]:
            self.failure("target_mismatch", row, step=event["step"])
        return row["operation_id"]

    def rebound(self, arm, link, step):
        """Amend an unresolved grip, never synthesize a new close or a successful goal."""
        row = self.arms.get(arm)
        result = (row or {}).get("result") or {}
        if (
            not row
            or row["phase"] != "holding"
            or result.get("instance_id") is not None
            or result.get("action_step", result.get("step")) != link["close_step"]
        ):
            return
        identity = link["instance_id"]
        updated = dict(result, **link, action_step=step, rebound_step=step)
        self._update(row, result=updated, recovery=None, verification=None)
        if row["instance_id"] is None and link.get("intended_instance_id"):
            self._update(row, instance_id=link["intended_instance_id"])
        if row["instance_id"] is not None and row["instance_id"] != identity:
            self.failure("target_mismatch", row, step=step)
        elif row["instance_id"] is None:
            self._update(row, instance_id=identity, provisional=True)

    def revoke(self, arm, step, *, holding=True):
        if row := self.arms.get(arm):
            # A revoked association is no longer evidence of current identity.
            result = dict(row.get("result") or {}, instance_id=None, revoked_step=step)
            result.pop("unverified_carry_ids", None)
            self._update(
                row,
                phase="identity_lost" if holding else "recover",
                waypoint=None,
                result=result,
                verification=None,
            )
            self.failure("identity_lost" if holding else "dropped", row, step=step)

    def check(self, evidence):
        for arm, obs in evidence.items():
            row = self.arms.get(arm)
            if (
                not row
                or not row.get("result")
                or row["result"]["instance_id"] != obs["instance_id"]
            ):
                continue
            result = row["result"]
            if result["outcome"] != obs["outcome"] or obs.get(
                "action_step", result["step"]
            ) != result.get("action_step", result["step"]):
                continue
            if obs["status"] != "unknown":
                self._update(row, verification=deepcopy(obs))
            if obs["status"] == "inconsistent":
                reason = (
                    "placement_mismatch"
                    if obs["outcome"] == "release"
                    else "hold_mismatch"
                )
                self.failure(reason, row, step=obs["step"])
            elif obs["status"] == "consistent" and (row.get("recovery") or {}).get(
                "reason"
            ) in (
                "hold_mismatch",
                "placement_mismatch",
            ):
                self._update(row, recovery=None)
                if (
                    obs["outcome"] == "holding"
                    and row["instance_id"] != result["instance_id"]
                ):
                    self.failure("target_mismatch", row, step=obs["step"])
