"""Conditional object poses relative to the measured grasp frame.

A fitted box supplies a centre and sometimes a horizontal short axis, never
directed yaw, pitch or roll. Propagating the initial upright box assumes no
slip. Neither native carry association nor rigid propagation verifies identity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from ..geometry import angle_between, homogeneous, invert, rot_z
from ..motion.driver import HELD_SHIFT_M, REACH_DEG, REACH_M, MotionError
from ..motion.pose import angles_of, rotation_of
from ..vision.scene import _box_gap
from .openvl.association import _held_measurement
from .gaph.placement import carry_envelope


@dataclass(frozen=True)
class _Fit:
    measurement: str
    step: int
    seq: int
    center: tuple
    size: tuple
    yaw: float | None
    error: float
    held_by: str | None
    occluded: bool
    supported: bool


@dataclass
class _Probe:
    fit: _Fit
    hand: np.ndarray
    gap: float


@dataclass
class _Hold:
    identity: int | None
    token: tuple | None
    reason: str
    fit: _Fit | None = None
    relative: np.ndarray | None = None
    aperture: float = 0.
    error: float = 0.
    suspect: bool = False
    height: float | None = None
    up_hand: np.ndarray | None = None
    probe: _Probe | None = None
    fragment_seq: int | None = None


def _axis_delta(new, old):
    return (new - old + 90.) % 180. - 90.


def _axis(pose):
    return math.degrees(math.atan2(pose[1, 0], pose[0, 0])) % 180.


def _fit(host, thing, row):
    """Keep numbers only. A later same-ID failure must invalidate the source."""
    source = row.get("source", {}).get("measurement_id")
    if (not row.get("current") or not source or not thing.found or row.get("instance_id") != thing.id
            or host.snap.pictures_behind or (thing.step, thing.seq) != (host.snap.step, host.snap.seq)
            or thing.center_xyz is None or thing.size is None or len(thing.center_xyz) != 3 or len(thing.size) != 3
            or min(thing.size) <= 0 or not np.isfinite((*thing.center_xyz, *thing.size)).all()
            or thing.err_mm is None or not 0 <= thing.err_mm <= 1000 * REACH_M
            or len(set(thing.views)) < 2 or not set(thing.views) <= set(thing.masks)):
        return None
    scene = host.scene
    record = getattr(scene, "records", {}).get(thing.id)
    if not record or record.thing is not thing:
        return None
    held_by = record.held_by
    if held_by:
        if (held_by not in host.rig.arms or not _held_measurement(
                scene, thing, held_by, host.driver.grasp_pose(held_by)[:3, 3])):
            return None
    elif thing.warning:
        return None
    for cam in thing.views:
        mask = thing.masks[cam]
        pair = scene.masks.get(mask.id)
        if (not pair or mask.seq != thing.seq or pair[1].seq != thing.seq or pair[1].cam != cam
                or not np.array_equal(mask.pixels, pair[0].pixels)
                or np.count_nonzero(mask.pixels & ~pair[1].robot) < 20):
            return None
    error = thing.err_mm / 1000.
    yaw = thing.grip_yaw
    if thing.round or yaw is None or not math.isfinite(yaw) or thing.size[0] - thing.size[1] <= 2 * error:
        yaw = None
    support = thing.on or ""
    return _Fit(source, thing.step, thing.seq, tuple(thing.center_xyz), tuple(thing.size), yaw,
                error, held_by, bool(thing.warning), support == "table" or support.startswith("Thing#"))


def _fragment(previous, fit, expected):
    """A small visible patch inside the predicted solid is not a second whole-object centre."""
    allowance = previous.error + fit.error
    delta = np.subtract(previous.size, fit.size)
    # Each extent has two uncertain faces. Require substantial loss in two
    # axes, no expansion and no independently located supporting surface.
    if (fit.supported or np.min(delta) < -2 * allowance
            or np.count_nonzero(delta > np.maximum(2 * allowance, np.array(previous.size) / 2)) < 2):
        return False
    # Box X is the short axis. Without a reliable yaw use the inscribed square.
    offset = np.abs(expected[:3, :3].T @ (fit.center - expected[:3, 3]))
    length, width, height = previous.size
    half = np.array([width, length if previous.yaw is not None else width, height]) / 2
    return bool(np.all(offset <= half + allowance))


class HeldPose:
    """At most one live transform per arm, tied to the native uninterrupted close token."""

    def __init__(self, host, log):
        self.host = host
        self.log = log
        self._center = None
        self._seen = {}
        self._holds = {}

    def _gap(self, arm):
        return self.host.rig.gripper.gap(self.host.driver.now.arms[arm].gripper, True)

    def _uncertainty(self, arm, hold):
        measured = (hold.fit.held_by == arm and hold.fit.seq == self.host.snap.seq
                    and hold.reason == "multiview")
        error = hold.error + abs(self._gap(arm) - hold.aperture) / 2
        if not measured:
            error += np.linalg.norm(hold.relative[:3, 3]) * math.sin(math.radians(REACH_DEG))
        return measured, error

    def _anchor(self, arm, hold, fit):
        hand = self.host.driver.grasp_pose(arm)
        # X is a representative of the unoriented short axis. For ambiguous
        # boxes the arbitrary X basis cancels in translation-only requests.
        box = homogeneous(rot_z(math.radians(fit.yaw or 0.)), fit.center)
        hold.relative = invert(hand) @ box
        if hold.up_hand is None:
            hold.up_hand = hand[2, :3].copy()
        if not fit.held_by and fit.size[2] > 2 * fit.error:
            hold.height = fit.size[2]
        hold.fit, hold.aperture = fit, self._gap(arm)
        hold.error = fit.error * (2 if fit.occluded else 1)
        hold.reason = "occluded_fit" if fit.occluded else ("multiview" if fit.held_by else "close_estimate")
        hold.suspect = False
        hold.probe, hold.fragment_seq = None, None

    def revoke(self, arm, reason):
        self._holds.pop(arm, None)
        driver = self.host.driver
        if driver.holding(arm) is True:
            self._holds[arm] = _Hold(None, driver.caught.get(arm), reason)

    def rebind(self, arm, link):
        """Only a fresh in-hand fit can start an estimate for an anonymous hold."""
        hold = self._holds.get(arm)
        identity = link.get("instance_id")
        fit = self._seen.get(identity)
        if (not hold or hold.identity is not None or not fit or fit.held_by != arm
                or fit.seq != self.host.snap.seq or fit.measurement != link.get("measurement_id")
                or not hold.token or self.host.driver.caught.get(arm) is not hold.token
                or self.host.driver.holding(arm) is not True):
            return
        hold.identity = identity
        self._anchor(arm, hold, fit)
        self.log({"kind": "held_pose_rebound", **self.view(arm)})

    @staticmethod
    def _plan_key(op):
        return (op.get("operation_id"), op.get("plan_revision"), op.get("arm"),
                op.get("instance_id"), (op.get("source") or {}).get("measurement_id"))

    def expect_center(self, op, xy, spread):
        self._center = (self._plan_key(op), "pregrasp", tuple(xy), spread)

    def track_center(self, op, record, step):
        """Consume a correction only along the two checked legs and immediate close."""
        if not self._center or record["kwargs"].get("dry_run"):
            return None
        name = record["name"]
        if not record["stateful"] and name not in ("goto", "both", "gripper", "home", "wait"):
            return None
        key, stage, xy, spread = self._center
        self._center = None
        if (not op or self._plan_key(op) != key or record.get("error")
                or record["kwargs"].get("arm") != key[2] or not record["stateful"]):
            return None
        receipt = op.get("arrival") or {}
        if stage == "close":
            if name == "gripper" and op["phase"] == "contact":
                return key, xy, spread
        elif (name == "goto" and op["phase"] == stage and receipt.get("step") == step
              and receipt.get("stage") == stage and receipt.get("status") == "matched"
              and receipt.get("reached") and not receipt.get("blocked")
              and not receipt.get("outside_projected_margin")):
            self._center = (key, "contact" if stage == "pregrasp" else "close", xy, spread)
        return None

    def _close(self, arm, link, center=None):
        identity = link.get("instance_id")
        driver = self.host.driver
        token = driver.caught.get(arm)
        hold = _Hold(identity, token, "missing_contact_measurement" if identity else link.get("basis", "unknown"))
        self._holds[arm] = hold
        fit = self._seen.pop(identity, None)
        if (not token or token[1] != self.host.snap.step or not fit or fit.held_by
                or fit.measurement != link.get("measurement_id") or link.get("possible_part_of")):
            return
        hand = driver.grasp_pose(arm)
        heading = fit.yaw - 90 if fit.yaw is not None else 0.
        if _box_gap(hand[:3, 3], fit.center, fit.size, heading) > REACH_M:
            hold.reason = "distant_contact"
            return
        if center:
            key, xy, spread = center
            if (key[2:] == (arm, identity, fit.measurement)
                    and np.linalg.norm(hand[:2, 3] - xy) <= REACH_M):
                fit = replace(fit, center=(*xy, fit.center[2]), error=max(fit.error, spread))
                self.log(dict(kind="held_center_refined", arm=arm, instance_id=identity,
                              measurement_id=fit.measurement, center=fit.center, error_m=fit.error))
        self._anchor(arm, hold, fit)

    def _sync(self, arm):
        hold = self._holds.get(arm)
        if not hold:
            return None
        d = self.host.driver
        if d.holding(arm) is not True or hold.token is not d.caught.get(arm):
            self.revoke(arm, "hold_changed")
            return self._holds.get(arm)
        if hold.fit:
            gap_change = abs(self._gap(arm) - hold.aperture)
            if not hold.suspect and gap_change > max(.005, 2 * hold.fit.error):
                hold.reason, hold.suspect = "aperture_changed", True
            if not hold.suspect and self._uncertainty(arm, hold)[1] > min(.015, hold.fit.size[1] / 2):
                hold.reason, hold.suspect = "uncertain_center", True
            if hold.probe and abs(self._gap(arm) - hold.probe.gap) > HELD_SHIFT_M:
                hold.probe = None
        return hold

    def after(self, record, outcomes, links, *, follow=None, center=None):
        """Update on executed actions, including losses reported by the non-moving arm."""
        if record.get("kwargs", {}).get("dry_run") or record.get("stateful") is False:
            return
        for arm, outcome in outcomes.items():
            link = links.get(arm, {})
            if outcome != "holding":
                self._holds.pop(arm, None)
            elif not link.get("continued"):
                self._close(arm, link, center)
        for arm in list(self._holds):
            hold = self._sync(arm)
            if not hold or not hold.fit:
                continue
            vote = (follow or {}).get(arm, {})
            if (vote.get("seq") == self.host.snap.seq and vote.get("instance_id") == hold.identity
                    and vote.get("status") == "inconsistent"):
                hold.reason, hold.suspect = "visual_motion_conflict", True
                hold.probe = None
            other = any(a != arm and h.identity == hold.identity for a, h in self._holds.items())
            if other:
                hold.reason, hold.suspect = "other_arm_carry", True
                hold.probe = None
        if outcomes or self._holds:
            self.log({"kind": "held_pose", "step": self.host.snap.step, "arms": self.view()})

    def observe(self, thing, row):
        if not thing.id:
            return
        self._center = None
        fit = _fit(self.host, thing, row)
        self._seen.pop(thing.id, None)
        if fit:
            self._seen[thing.id] = fit
        for arm in list(self._holds):
            hold = self._sync(arm)
            if not hold or hold.identity != thing.id:
                continue
            self._compare(arm, hold, fit)
            self.log({"kind": "held_pose_observation", **self.view(arm)})

    def _compare(self, arm, hold, fit):
        hold.fragment_seq = None
        if not fit:
            hold.probe = None
            if hold.fit and not hold.suspect:
                hold.reason = "weak_observation"
                hold.error = max(hold.error, 2 * hold.fit.error)
            return
        if fit.held_by and fit.held_by != arm:
            hold.reason, hold.suspect = "other_arm_carry", True
            hold.probe = None
            return
        if hold.fit:
            expected = self.host.driver.grasp_pose(arm) @ hold.relative
            residual = math.dist(fit.center, expected[:3, 3])
            resolution = hold.fit.error + fit.error
            if hold.suspect:
                self._recover(arm, hold, fit)
                return
            picked = self.host.driver.held_thing.get(arm)
            if (picked and picked[0] == hold.identity and _fragment(hold.fit, fit, expected)):
                hold.reason, hold.fragment_seq = "partial_fit", fit.seq
                hold.error = max(hold.error, resolution)
                return
            if residual > max(REACH_M, resolution):
                hold.reason, hold.suspect = "center_conflict", True
                return
            if not fit.occluded and hold.fit.yaw is not None and fit.yaw is not None:
                turn = math.radians(_axis_delta(fit.yaw, _axis(expected)))
                if abs(math.sin(turn)) * min(hold.fit.size[0], fit.size[0]) / 2 > resolution:
                    hold.reason, hold.suspect = "rotation_conflict", True
                    return
            if fit.occluded or fit.held_by != arm:
                if not hold.suspect:
                    hold.reason = "occluded_fit" if fit.occluded else "unverified_support"
                    hold.error = max(hold.error, resolution, residual)
                return
        if fit.held_by == arm and not hold.suspect and hold.token:
            self._anchor(arm, hold, fit)

    def check_lift(self, arm, check):
        """Do not compare a partial-mask centroid with the initial whole-object centre."""
        hold = self._sync(arm)
        if hold and not hold.suspect and hold.fragment_seq == self.host.snap.seq:
            return dict(check, status="unknown", reason="partial_fit")
        return check

    def _recover(self, arm, hold, fit):
        """Re-anchor only after two independent, consistent in-hand fits across a real probe."""
        driver = self.host.driver
        carried = self.host.scene.carried
        picked = driver.held_thing.get(arm)
        previous, hold.probe = hold.probe, None
        # The Scene always warns about finger occlusion in a hand. _fit has
        # already rejected every extra warning and checked both registered masks.
        if (fit.held_by != arm or not hold.token or not picked or picked[0] != hold.identity
                or set(carried.get(arm, {})) != {hold.identity}
                or any(hold.identity in ids for a, ids in carried.items() if a != arm)
                or any(a != arm and h.identity == hold.identity for a, h in self._holds.items())
                or hold.reason == "other_arm_carry"):
            return
        hand = driver.grasp_pose(arm)
        if hand[2, :3] @ hold.up_hand < math.cos(math.radians(REACH_DEG)):
            return
        # Reject parts, nested objects and poor fits instead of replacing the
        # original object with whichever centre moved along with the hand.
        if (any(min(a, b) < .8 * max(a, b) for a, b in zip(hold.fit.size, fit.size))
                or 2 * fit.error > min(REACH_M, fit.size[1] / 2)):
            return
        probe = _Probe(fit, hand.copy(), self._gap(arm))
        if not previous:
            hold.probe = probe
            return
        before = previous.fit
        tolerance = max(HELD_SHIFT_M, before.error + fit.error)
        travel = math.dist(hand[:3, 3], previous.hand[:3, 3])
        if (fit.seq <= before.seq or fit.step <= before.step or fit.measurement == before.measurement
                or travel <= max(REACH_M, 2 * tolerance)):
            hold.probe = previous
            return
        transform = hand @ invert(previous.hand)
        predicted = transform @ homogeneous(rot_z(math.radians(before.yaw or 0.)), before.center)
        discrepancy = math.dist(fit.center, predicted[:3, 3])
        if (discrepancy > tolerance or math.dist(fit.center, before.center) <= tolerance
                or abs(previous.gap - probe.gap) > HELD_SHIFT_M):
            return
        if fit.yaw is not None:
            if before.yaw is None:
                return
            turn = math.radians(_axis_delta(fit.yaw, _axis(predicted)))
            if abs(math.sin(turn)) * fit.size[0] / 2 > tolerance:
                return
        self._anchor(arm, hold, fit)
        hold.height = None  # Sliding or turning may have changed the upright fit.
        hold.error = max(hold.error, discrepancy, tolerance)
        hold.reason = "tracked_multiview"

    def envelope(self, arm):
        """Return only synchronized and usable object geometry for a commanded sweep."""
        hold = self._sync(arm)
        if not hold or hold.suspect or not hold.fit or hold.relative is None:
            return None
        return dict(relative=hold.relative.copy(), size=hold.fit.size, oriented=hold.fit.yaw is not None,
                    error_m=self._uncertainty(arm, hold)[1], instance_id=hold.identity)

    def view(self, arm=None):
        if arm is None:
            return {a: view for a in self.host.rig.arms if (view := self.view(a))}
        hold = self._sync(arm)
        if not hold:
            return {}
        row = {"arm": arm, "instance_id": hold.identity, "reason": hold.reason,
               "status": "unknown", "risk": "unknown", "step": self.host.snap.step}
        if hold.suspect:
            return dict(row, status="suspect", risk="high",
                        recheck="probe_then_remeasure" if hold.probe else "remeasure_in_hand")
        if not hold.fit:
            return row
        hand = self.host.driver.grasp_pose(arm)
        now = hand @ hold.relative
        fit = hold.fit
        # A heuristic uncertainty allowance, not a calibrated error bound.
        measured, error = self._uncertainty(arm, hold)
        upright = hand[2, :3] @ hold.up_hand >= math.cos(math.radians(REACH_DEG))
        if upright and hold.height is not None:
            row["height_m"] = hold.height
        yaw = _axis(now) if fit.yaw is not None and upright else None
        return dict(row, source_step=fit.step, center_xyz=now[:3, 3].round(5).tolist(),
                    yaw=round(yaw, 2) if yaw is not None else None, uncertainty_m=round(float(error), 5),
                    status="observed" if measured else "predicted", risk="observed" if measured else "tentative")

    def suggest(self, arm, center_xyz, yaw=None, *, instance_id=None):
        """Preview one straight carry. Yaw is the absolute world short-axis angle modulo 180."""
        if arm not in self.host.rig.arms:
            raise ValueError("Specify a valid arm")
        center = np.asarray(center_xyz, dtype=float)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("Use three finite world coordinates in metres")
        if yaw is not None and (isinstance(yaw, bool) or not np.isscalar(yaw) or not math.isfinite(float(yaw))):
            raise ValueError("Use a finite object yaw in degrees")
        view = self.view(arm)
        out = {"arm": arm, "held_pose": view, "status": "needs_observation"}
        if not view or view["risk"] in ("unknown", "high"):
            return dict(out, reason=view.get("reason", "not_holding"))
        if instance_id is not None and view["instance_id"] != instance_id:
            return dict(out, reason="identity_mismatch")
        hold = self._holds[arm]
        if yaw is not None and view["yaw"] is None:
            return dict(out, reason="ambiguous_yaw")
        # T_world_hand_goal = T_world_object_goal @ inv(T_hand_object)
        desired = self.host.driver.grasp_pose(arm) @ hold.relative
        desired[:3, 3] = center
        if yaw is not None:
            turn = _axis_delta(float(yaw), _axis(desired))
            desired[:3, :3] = rot_z(math.radians(turn)) @ desired[:3, :3]
        goal = desired @ invert(hold.relative)
        pitch, heading, roll = angles_of(goal[:3, :3])
        command = {"arm": arm, "xyz": goal[:3, 3].tolist(), "pitch": pitch, "yaw": heading,
                   "roll": roll, "path": "line", "gentle": True}
        out.update(offset_hand_m=hold.relative[:3, 3].tolist(),
                   T_hand_object=hold.relative.tolist() if hold.fit.yaw is not None else None,
                   scope="Assumes rigid carry and upright fit. Check identity, slip, clearance and arrival before release.")
        driver = self.host.driver
        # Native dry_run records a tilt advisory once. Do not consume the real motion's warning.
        noted = driver.slip_noted[arm]
        try:
            move = self.host._goto(**command, dry_run=True)
        except MotionError:
            return dict(out, status="unreachable", reason="preview_failed")
        finally:
            driver.slip_noted[arm] = noted
        out.update(notes=move.notes[:3])
        if not move.dry_run or not move.ok:
            return dict(out, status="unreachable", reason="path_refused")
        achieved = homogeneous(rotation_of(*move.angles), move.at)
        miss = math.dist((achieved @ hold.relative)[:3, 3], center)
        out.update(center_error_m=round(miss, 6), preview_steps=move.steps)
        if miss > REACH_M or angle_between(achieved[:3, :3], goal[:3, :3]) > math.radians(REACH_DEG):
            return dict(out, status="unreachable", reason="preview_miss")
        # Evaluate the held volume separately from the native empty-hand path.
        # _fit rejects weak views. Only include still-current independent measurements.
        snap = self.host.snap
        obstacles = {key: fit for key, fit in self._seen.items()
                     if key != hold.identity and not fit.held_by and not snap.pictures_behind
                     and (fit.step, fit.seq) == (snap.step, snap.seq)}
        out["occupancy"] = carry_envelope(
            driver.grasp_pose(arm), achieved, hold.relative, hold.fit.size, oriented=hold.fit.yaw is not None,
            error=self._uncertainty(arm, hold)[1] + miss, table_z=self.host.rig.table_z, obstacles=obstacles)
        return dict(out, status="preview", suggestion=command)
