"""Short-lived checks on an action's observed consequences. No simulator state."""

from copy import deepcopy
import math


def _sample(row):
    g = row.get("geometry") or {}
    err = g.get("err_mm")
    if (
        not row.get("current")
        or row.get("warning")
        or len(set(row.get("views", ()))) < 2
        or err is None
        or not math.isfinite(err)
        or err < 0
        or not g.get("center_xyz")
        or not row.get("source", {}).get("measurement_id")
    ):
        return None
    return dict(
        at=g["center_xyz"],
        err=err,
        step=row["step"],
        support=row.get("relations", {}).get("on"),
    )


class OutcomeChecks:
    """One observation window per arm. A release needs independent post-release measurements."""

    def __init__(self, log):
        self._checks = {}
        self.log = log

    def retire(self, arm):
        self._checks.pop(arm, None)

    def begin(self, event, at):
        side = event["arm"]
        identity = event["instance_id"]
        for arm, record in list(self._checks.items()):
            if identity and record["event"]["instance_id"] == identity:
                self.retire(arm)
        self._checks[side] = dict(event=deepcopy(event), origin=list(at))

    def _note(self, record, step, status, reason, **data):
        event = record["event"]
        note = dict(
            arm=event["arm"],
            instance_id=event["instance_id"],
            outcome=event["outcome"],
            action_step=event["step"],
            step=step,
            status=status,
            reason=reason,
            **data,
        )
        if record.get("note") != note:
            record["note"] = note
            self.log(dict(kind="adaptive_outcome", **note))

    def follow(self, step, rows):
        for arm, evidence in rows.items():
            record = self._checks.get(arm)
            if not record or evidence["status"] == "unknown":
                continue
            event = record["event"]
            if (
                event["outcome"] == "holding"
                and event["instance_id"]
                and event["instance_id"] == evidence.get("instance_id")
                and step > event["step"]
            ):
                self._note(
                    record,
                    step,
                    evidence["status"],
                    evidence.get("method", "optical_flow"),
                )

    def observe(self, row, state, lift):
        if not row.get("current") or not row.get("instance_id"):
            return
        for arm, record in self._checks.items():
            event = record["event"]
            step = row["step"]
            if row["instance_id"] != event["instance_id"] or step <= event["step"]:
                continue
            if event["outcome"] == "holding" and lift and lift["status"] != "unknown":
                old = record.get("note", {})
                status = lift["status"]
                if old.get("step") == step and old["status"] != status:
                    # Contradictory evidence must still block a blind continuation.
                    self._note(
                        record, step, "inconsistent", "conflicting_motion_evidence"
                    )
                else:
                    self._note(
                        record,
                        step,
                        status,
                        "measured_lift",
                        residual_m=lift["residual_m"],
                    )
                continue
            if event["outcome"] != "release":
                continue
            sample = _sample(row)
            if (
                not sample
                or not sample["support"]
                or sample["support"].startswith("held by")
            ):
                self._note(record, step, "unknown", "check_identity_and_support")
                continue
            baseline = record.get("baseline")
            if not baseline or baseline["step"] >= step:
                record["baseline"] = sample
                self._note(record, step, "unknown", "need_later_view")
                continue
            if math.dist(record["origin"], state.arms[arm].at) < 0.02:
                self._note(record, step, "unknown", "hand_near_release")
                continue
            displacement = math.dist(baseline["at"], sample["at"])
            tolerance = max(0.005, (sample["err"] + baseline["err"]) / 1000)
            status = "unknown"
            if displacement > 2 * tolerance:
                status = "inconsistent"
            elif (
                displacement <= tolerance
                and baseline["support"] == sample["support"]
                and tolerance <= 0.01
            ):
                status = "consistent"
            self._note(
                record,
                step,
                status,
                "post_release_displacement",
                displacement_mm=round(1000 * displacement, 1),
                first_step=baseline["step"],
                same_support=baseline["support"] == sample["support"],
            )

    def context(self, step):
        result = {}
        for arm, record in self._checks.items():
            event = record["event"]
            note = record.get("note")
            if note and note["step"] == step:
                result[arm] = deepcopy(note)
                continue
            reason = (
                "check_motion" if event["outcome"] == "holding" else "check_support"
            )
            if event["outcome"] in ("empty_grasp", "dropped"):
                reason = "locate_again"
            elif not event["instance_id"]:
                reason = "unknown_identity"
            result[arm] = dict(
                outcome=event["outcome"],
                instance_id=event["instance_id"],
                action_step=event["step"],
                status="unknown",
                reason=reason,
            )
        return result
