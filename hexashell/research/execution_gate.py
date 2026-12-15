"""Check high-risk continuations against each hand's actual grip episode.

The gate only inspects requests and receipts. A confirmation records the
operator's decision for one call. It never changes the inferred object,
marks a goal complete, or dispatches an action.
"""

import math
from collections import Counter

from ..errors import Refused
from ..geometry import angle_between, wrap_deg
from ..kernel.host import CallFailed
from ..motion.driver import (
    ALIAS_DEG,
    FLIP_PITCH,
    SAME_DEG,
    MotionError,
    display_angles,
    parse_opening,
)
from ..motion.pose import rotation_of
from ..robot.host import point_of
from ..robot.results import NotFound

_ARMS = ("left", "right")
_CONFLICT = {"target_mismatch", "identity_lost", "hold_mismatch", "dropped"}
# Relative to the first unresolved pose, not the previous waypoint. Repeated
# small steps must not turn a trial lift into an unchecked transfer.
_XY_M, _UP_M, _DOWN_M, _TURN_DEG = 0.020, 0.050, 0.015, 15.0


class ExecutionGate:
    def __init__(self, adaptive):
        self.adaptive = adaptive
        self.host = adaptive.host
        self.origins = {}
        self.releases = {}
        self.consumed = set()
        self.evidence = {}
        self.grants = {}
        self.serial = 0
        self.counts = Counter(refused=0, confirmed=0, used=0, emergency=0)

    def _reason(self, arm, row):
        if arm not in self.adaptive.loaded:
            # Closing during goto can catch an object without a separate Grip
            # receipt. Do not infer its identity from the last planning target.
            return "identity_lost" if self.host.driver.carrying(arm) else None
        reason = (row.get("recovery") or {}).get("reason")
        if reason in _CONFLICT:
            return reason
        observed = self.adaptive.loaded[arm]
        if observed is None:
            return "identity_lost"
        if row.get("instance_id") not in (None, observed):
            return "target_mismatch"
        if self.host.driver.holding(arm) is False:
            return "grip_lost"
        if (row.get("verification") or {}).get("status") == "inconsistent":
            return "hold_mismatch"
        held = getattr(self.adaptive, "held_pose", None)
        pose = held.view(arm) if held else None
        if (pose or {}).get("risk") == "high":
            return "high_carry_risk"
        # Only an explicit dependency on a previously released object requires
        # a support check. A missing optical flow vote alone is not a conflict.
        release = self.releases.get(row.get("reference"))
        if release and not release[1]:
            return "unverified_dependency"
        return None

    def _key(self, arm):
        if arm not in _ARMS:
            raise ValueError("Specify left or right")
        row = self.adaptive.operations.view(arm) or {}
        return {
            "arm": arm,
            "step": self.host.snap.step,
            "operation_id": row.get("operation_id"),
            "revision": row.get("revision"),
            "reason": self._reason(arm, row),
        }

    def status(self, arm):
        key = self._key(arm)
        evidence = self.evidence.get(arm)
        grant = self.grants.get(arm)
        return dict(
            **key,
            restricted=bool(key["reason"]),
            evidence=dict(evidence[1]) if evidence and evidence[0] == key else None,
            permitted=grant[1] if grant and grant[0] == key else None,
        )

    def _note(self, event, key, **fields):
        self.counts[event] += 1
        self.adaptive.log(dict(kind="adaptive_execution_gate", event=event, **key, **fields))

    def _observe(self, arm, source, identity=None):
        key = self._key(arm)
        if not key["reason"]:
            return
        previous = self.evidence.get(arm)
        if previous and previous[0] == key and previous[1]["source"] == source == "raw_view":
            return
        self.serial += 1
        self.grants.pop(arm, None)
        self.evidence[arm] = (
            key,
            {
                "source": source,
                "arm": arm,
                "step": key["step"],
                "instance_id": identity,
                "serial": self.serial,
            },
        )

    def view_delivered(self):
        """Only called when the executor received current raw pixels after motion."""
        for arm in _ARMS:
            self._observe(arm, "raw_view")

    def after(self, record):
        """Called after the native effects and operation checks have been recorded."""
        if record["stateful"]:
            for arm in self.consumed:
                self.origins.pop(arm, None)
        self.consumed.clear()
        if record["stateful"] or record["name"] == "adaptive_focus" and not record.get("error"):
            self.evidence.clear()
            self.grants.clear()
        # Record both sides first. An arm may depend on the other hand's release.
        for row in self.adaptive.operations.arms.values():
            result = row.get("result") or {}
            identity = result.get("instance_id")
            if identity and result.get("outcome") == "release":
                step = result["step"]
                previous = self.releases.get(identity)
                if previous and previous[0] > step:
                    continue
                check = row.get("verification") or {}
                matched = check.get("action_step") == step and check.get("status") in (
                    "consistent",
                    "inconsistent",
                )
                # A new intent can retain the grip receipt without copying verification.
                if not previous or previous[0] != step or matched:
                    self.releases[identity] = (step, matched and check["status"] == "consistent")
        for arm in _ARMS:
            row = self.adaptive.operations.arms.get(arm) or {}
            reason = self._reason(arm, row)
            if not reason:
                self.origins.pop(arm, None)
                continue
            if arm not in self.origins:
                self.origins[arm] = self.host.driver.grasp_pose(arm).copy()
            sample = record["summary"]
            if record.get("error") or not sample.get("current_at_measurement") or sample.get("warning"):
                continue
            target = sample.get("id")
            if not sample.get("found") or not target:
                continue
            if reason == "unverified_dependency":
                matches = target == row.get("reference")
            else:
                result = row.get("result") or {}
                hints = result.get("unverified_carry_ids")
                matches = target == self.adaptive.loaded.get(arm) or hints == [target]
            if matches:
                self._observe(arm, "measurement", target)

    def confirm(self, arm, action, *, evidence=None, emergency=False):
        key = self._key(arm)
        if not key["reason"] or action not in ("transport", "release") or type(emergency) is not bool:
            raise ValueError("Confirm only a restricted transport or release on this hand")
        if emergency:
            if action != "release" or evidence is not None:
                raise ValueError("An emergency exception is only for an in-place gripper release")
        elif not isinstance(evidence, dict) or evidence != self.status(arm)["evidence"]:
            raise ValueError("Inspect a current view or matching measurement and pass the gate evidence")
        self.grants[arm] = key, action, emergency
        self._note(
            "confirmed",
            key,
            action=action,
            emergency=emergency,
            evidence=None if emergency else self.evidence[arm][1],
        )
        return self.status(arm)

    def _local(self, arm, spec):
        if spec.get("path") == "swing":
            return False
        now = self.host.driver.grasp_pose(arm)
        origin = self.origins.setdefault(arm, now.copy())
        point = now[:3, 3] if spec.get("xyz") is None else point_of(spec["xyz"])
        if spec.get("by") is not None:
            point = point + point_of(spec["by"])
        dx, dy, dz = point - origin[:3, 3]
        if math.hypot(dx, dy) > _XY_M + 1e-9 or not -_DOWN_M - 1e-9 <= dz <= _UP_M + 1e-9:
            return False
        # Driver.goto retains the last commanded rotation, which can differ from
        # the actual wrist. At steep pitch an empty approach may have flipped it.
        driver = self.host.driver
        asked = driver.asked[arm] or display_angles(now[:3, :3])
        pitch, yaw, roll = (
            float(spec[k]) if spec.get(k) is not None else v
            for k, v in zip(("pitch", "yaw", "roll"), asked)
        )
        alias = driver.alias[arm]
        if (
            alias
            and spec.get("yaw") is not None
            and spec.get("roll") is None
            and driver.squeezing(arm)
            and abs(pitch) >= FLIP_PITCH
            and abs(wrap_deg(yaw - alias[0])) <= ALIAS_DEG
        ):
            yaw = wrap_deg(alias[1] + yaw - alias[0])
        want = pitch, yaw, roll
        if all(abs(wrap_deg(a - b)) <= SAME_DEG for a, b in zip(want, asked)):
            rotation = driver.aim[arm] if driver.aim[arm] is not None else now[:3, :3]
        else:
            rotation = rotation_of(*want)
        return math.degrees(angle_between(origin[:3, :3], rotation)) <= _TURN_DEG

    def _undo_unbound_close(self, arm):
        """An exploratory close may reopen immediately, before any transfer or other step."""
        row = self.adaptive.operations.arms.get(arm) or {}
        result = row.get("result") or {}
        return (
            not row.get("instance_id")
            and not row.get("reference")
            and not result.get("unverified_carry_ids")
            and not result.get("intended_instance_id")
            and result.get("basis") in ("no_unique_approach", "native_only")
            and not result.get("continued")
            and "revoked_step" not in result
            and result.get("step") == self.host.snap.step
        )

    def before(self, name, kwargs):
        """Validate all affected arms before consuming either side of a paired request."""
        if name not in ("goto", "gripper", "both", "home") or name == "goto" and kwargs.get("dry_run"):
            return
        if name == "both":
            specs = {a: kwargs[a] for a in _ARMS if isinstance(kwargs.get(a), dict)}
        elif name == "home" and kwargs.get("arm") in (None, "both", "all"):
            specs = {key: {} for key in _ARMS}
        else:
            specs = {a: kwargs for a in _ARMS if kwargs.get("arm") == a}
        consume = []
        for arm, spec in specs.items():
            key = self._key(arm)
            if not key["reason"]:
                continue
            opening = spec.get("opening" if name == "gripper" else "grip")
            try:
                release = opening is not None and parse_opening(opening) > 0.05
                stationary = name == "gripper" or name == "both" and set(spec) == {"grip"}
                if not release and (stationary or name != "home" and self._local(arm, spec)):
                    continue
            except (MotionError, Refused, NotFound, TypeError, ValueError, OverflowError):
                continue  # Invalid input is diagnosed by the native call.
            action = "release" if release else "transport"
            grant = self.grants.get(arm)
            if grant and grant[:2] == (key, action) and (not release or name == "gripper"):
                consume.append(arm)
                continue
            if (
                release
                and name == "gripper"
                and key["reason"] == "identity_lost"
                and self._undo_unbound_close(arm)
            ):
                continue
            self._note("refused", key, tool=name, action=action)
            failure = CallFailed(
                "RobotError",
                f"{arm} {action} refused before motion ({key['reason']}). "
                "Keep the grip. A dry run or short vertical probe is allowed. "
                f"Inspect robot.check_recovery({arm!r}) or robot.look() in the next turn. "
                f"After checking, use robot.confirm_action({arm!r}, {action!r}, "
                f"evidence=robot.action_status({arm!r})['gate']['evidence']). "
                "Release separately with gripper. Recheck after any motion.",
            )
            failure.execution_check = dict(arm=arm, action=action, reason=key["reason"])
            raise failure
        for arm in consume:
            key, action, emergency = self.grants.pop(arm)
            self.evidence.pop(arm, None)
            self.consumed.add(arm)
            self._note("used", key, tool=name, action=action, emergency=emergency)
            if emergency:
                self.counts["emergency"] += 1

    def report(self):
        return dict(self.counts)
