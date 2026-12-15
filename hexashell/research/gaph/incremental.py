"""Recheck one successful GAPH section against a fresh registered observation."""

import math
from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import blake2b

import numpy as np

from ...geometry import wrap_deg
from ...motion.driver import REACH_M
from ...vision.hull import LEVEL
from . import query
from .workspace import GeometryWorkspace


@dataclass(frozen=True)
class _Observation:
    identity: int
    step: int
    seq: int
    center: tuple
    size: tuple
    top: float
    support: str | None
    support_z: float
    round: bool
    geometry: tuple
    error: float
    frame: bytes
    joints: tuple
    gap: float


def _observe(gaph, identity, arm):
    try:
        t = gaph._current(identity)
        driver = gaph.host.driver
        error = query._error(t)
        if (
            t.step is None or t.warning or not query._complete(t) or error is None or error > REACH_M
            or (t.on or "").startswith("held by") or set(t.views) != set(t.masks)
            or len(t.masks) < 2 or driver.holding(arm) is not False or driver.blocked[arm]
            or driver.short[arm] is not None or (gaph.failure_history and gaph.failure_history(t.id, arm))
        ):
            return None
        geometry = gaph._geometry(replace(t, grip_yaw=0.) if t.round else t)
        if geometry is None or geometry[3] >= t.top - error:
            return None
        data = gaph._workspace(t, geometry)
        workspace = GeometryWorkspace(**data, check_current=lambda: None)
        if len(workspace.cameras) != len(t.masks) or not workspace.pairs:
            return None
    except (ValueError, KeyError):
        return None
    # New mask handles in the same frame may contain different pixels. Compare
    # every array used by grip_section, not just the step or fitted bounding box.
    digest = blake2b(digest_size=16)
    for camera, frame in sorted(data["frames"].items()):
        digest.update(camera.encode())
        for key in ("k", "pose", "mask", "robot"):
            a = np.asarray(frame[key])
            digest.update(str(a.shape).encode())
            digest.update(np.packbits(a) if a.dtype == bool else np.ascontiguousarray(a))
    state = driver.now.arms[arm]
    joints = (*state.joints, *state.flange.ravel(), state.gripper, driver.grip_goal[arm])
    if not np.isfinite(joints).all():
        return None
    support_z = t.on_z if t.on_z is not None else gaph.host.rig.table_z
    return _Observation(t.id, t.step, t.seq, tuple(t.center), tuple(t.size), t.top, t.on, support_z, t.round,
                        geometry, error, digest.digest(), joints, gaph.host.rig.gripper.open_gap_m), workspace


def _local_change(old, new, check):
    """Classify small changes. Native pixel/parallax errors are scales, not calibrated probabilities."""
    delta = (new.geometry[4] - old.geometry[4] + 90) % 180 - 90
    sizes = [abs(a - b) for a, b in zip(old.size, new.size)]
    shift = math.dist(old.center, new.center)
    check.update(basis="local", center_shift_m=shift, yaw_change_deg=delta, max_size_change_m=max(sizes))
    if (
        new.identity != old.identity or new.step < old.step or new.seq < old.seq
        or new.support != old.support or new.round != old.round or old.gap != new.gap
        or max(shift, *sizes, abs(new.top - old.top)) > REACH_M
        or abs(new.support_z - old.support_z) > REACH_M or abs(delta) > 10
    ):
        check["reason"] = "not_local"
        return None
    if all(d <= max(.005, .2 * a) for a, d in zip(old.size, sizes)):
        return delta

    # A thin object's fitted height can change substantially in percentage
    # terms while the contact plane remains fixed above the same support.
    # Reconsider it only if the two estimates overlap at their resolution.
    # Each column fit can round the top by half a grid level. Do not add
    # that slack to XY, the contact height, or the available finger opening.
    paired = old.error + new.error
    check.update(basis="uncertainty_overlap", combined_error_m=paired)
    bottom = old.top - old.size[2], new.top - new.size[2]
    sweep = max(old.size[0], new.size[0]) * math.sin(math.radians(abs(delta) / 2))
    if (
        not 0 < paired < REACH_M
        or max(shift, sweep, max(sizes[:2]) / 2, abs(new.support_z - old.support_z),
               abs(new.geometry[3] - old.geometry[3]), abs(bottom[1] - bottom[0])) > paired
        or max(sizes[2], abs(new.top - old.top)) > paired + LEVEL
    ):
        check["reason"] = "inconsistent_measurements"
        return None
    for obs, base in zip((old, new), bottom):
        if not base + obs.error < new.geometry[3] < obs.top - obs.error:
            check["reason"] = "uncertain_contact_height"
            return None
    return delta


def _update(driver, arm, old, new, workspace, best, delta, lift_m, at_pregrasp, check):
    # Carry only the local slice's offset and relative closing direction.
    # Its height, world centre and available opening come from this observation.
    prior = best["contact"]
    x, y = [a - b for a, b in zip(prior["xyz"][:2], old.center[:2])]
    angle = math.radians(delta)
    c, s = math.cos(angle), math.sin(angle)
    point = [new.center[0] + c * x - s * y, new.center[1] + s * x + c * y, new.geometry[3]]
    yaw = wrap_deg(prior["yaw"] + delta)
    section = workspace.grip_section(point, yaw)
    if section["status"] != "estimated":
        check["reason"] = section.get("reason") or "unknown_section"
        return None
    required = check.get("combined_error_m", new.error)
    check["required_margin_m"] = required
    if section["opening_margin_m"] / 2 <= required:
        check["reason"] = "uncertain_opening"
        return None
    xyz = section["centered_xyz"]
    correction = math.dist(point, xyz)
    if max(correction, math.dist(prior["xyz"], xyz)) > REACH_M:
        check["reason"] = "contact_shift"
        return None
    if check["basis"] == "uncertainty_overlap":
        # Worst shift of either jaw edge in the transported local slice.
        edge_shift = correction + abs(section["projected_width_m"] - best["projected_width_m"]) / 2
        check["edge_shift_m"] = edge_shift
        if edge_shift > required or best["min_side_margin_m"] <= required:
            check["reason"] = "unstable_section"
            return None
    clearance = best["pregrasp"]["xyz"][2] - old.top
    pre_z = new.top + clearance
    aligned = query._aligned_yaw(driver, arm, [*xyz[:2], pre_z], yaw) if at_pregrasp else None
    resume = aligned is not None
    plan, reason = query._preview(driver, arm, xyz, aligned if resume else yaw, pre_z, lift_m,
                                  resume_contact=resume)
    if not plan or plan["lift_status"] != "full":
        check["reason"] = reason or (plan or {}).get("lift_reason") or "incomplete_preview"
        return None
    gap = new.gap
    offset = plan["preview"]["closing_offset_m"]
    if resume:
        # A partially opened hand may already be at the waypoint.
        gap = query._open_gap(driver, arm)
        offset = max(offset, math.dist(driver.grasp_pose(arm)[:2, 3], xyz[:2]))
    margin = (gap - section["projected_width_m"]) / 2 - offset
    check["available_margin_m"] = margin
    if margin <= required:
        check["reason"] = "insufficient_realized_margin"
        return None
    plan.update(projected_width_m=section["projected_width_m"], min_side_margin_m=margin,
                center_offset_m=math.dist(xyz[:2], new.center[:2]), previous_failures=0)
    return plan, resume


class IncrementalGrasp:
    """A single episode-local hypothesis. None always means run the normal query."""

    def __init__(self):
        self.clear()

    def clear(self):
        self._saved = None

    def remember(self, gaph, target_id, geometry_summary_dict, requested_arm, requested_lift_m):
        self.clear()
        result = geometry_summary_dict or {}
        best = result.get("best") or {}
        arm = result.get("arm")
        lift = requested_lift_m if requested_lift_m is not None else query.CLEARANCE_PROBE_M
        if (
            result.get("status") != "estimated" or result.get("operation") != "grasp"
            or str(result.get("instance_id")) != str(target_id) or result.get("last_contact_check")
            or arm not in gaph.host.rig.arms or requested_arm not in (None, arm)
            or result.get("lift_m") != lift or best.get("lift_status") != "full"
            or result.get("lift_source") != ("clearance_probe" if requested_lift_m is None else "requested")
            or best.get("previous_failures") or not best.get("projected_width_m")
            or any((best.get(k) or {}).get("arm") != arm for k in ("pregrasp", "contact", "trial_lift", "lift"))
        ):
            return
        observed = _observe(gaph, target_id, arm)
        if not observed:
            return
        old, _ = observed
        if (
            (old.step, old.seq) != (result.get("step"), result.get("seq"))
            or old.error != result.get("uncertainty_m") or old.gap != result.get("open_gap_m")
            or old.size[1] != result.get("box_width_m") or best.get("min_side_margin_m", 0.) <= old.error
            or best["contact"]["xyz"][2] != old.geometry[3]
        ):
            return
        key = (gaph, target_id, requested_arm, requested_lift_m)
        self._saved = key, old, deepcopy(best), bool(result.get("resume_contact"))

    def _fallback(self, gaph, target_id, **check):
        self.clear()
        gaph.log({"kind": "gaph_revision_fallback", "instance_id": target_id, "step": gaph.host.snap.step, **check})

    def refresh(self, gaph, target_id, requested_arm, requested_lift_m, *, at_pregrasp=False):
        if not self._saved:
            return None
        key, old, best, resumed = self._saved
        if key != (gaph, target_id, requested_arm, requested_lift_m):
            return self._fallback(gaph, target_id, reason="changed_constraints")
        arm = best["contact"]["arm"]
        observed = _observe(gaph, target_id, arm)
        if not observed:
            return self._fallback(gaph, target_id, reason="ineligible_observation_or_arm")
        new, workspace = observed
        # A measured hover may predate the plan. In the same physical state,
        # another image of it has no intervening pregrasp receipt to supply.
        if resumed and old.step == new.step and old.joints == new.joints:
            at_pregrasp = True
        if new == old and at_pregrasp == resumed:
            check = {"basis": "exact"}
            plan, mode, resume = deepcopy(best), "reuse", resumed
            plan.setdefault("center_offset_m", math.dist(plan["contact"]["xyz"][:2], new.center[:2]))
        else:
            check = {}
            delta = _local_change(old, new, check)
            if delta is None:
                return self._fallback(gaph, target_id, **check)
            lift = requested_lift_m if requested_lift_m is not None else query.CLEARANCE_PROBE_M
            updated = _update(gaph.host.driver, arm, old, new, workspace, best, delta, lift, at_pregrasp, check)
            if not updated:
                return self._fallback(gaph, target_id, **check)
            plan, resume = updated
            mode = "refine"
        result = {"operation": "grasp", "status": "estimated", "arm": arm, "instance_id": new.identity,
                  "step": new.step, "seq": new.seq, "uncertainty_m": new.error, "box_width_m": new.size[1],
                  "open_gap_m": new.gap, "rejections": {}}
        query._grasp_fields(result, requested_lift_m, resume_contact=resume)
        if gaph.adaptive:
            query.review_candidates(gaph, gaph._current(target_id), workspace, [plan])
            if plan["grasp_check"]["status"] != "estimated":
                return self._fallback(gaph, target_id, reason="changed_contact_or_obstacle")
        result.update(candidates=[plan], arms_checked=[arm], revision_mode=mode, resume_contact=resume,
                      revision_check=check)
        if gaph.adaptive:
            query.add_center_evidence(gaph, gaph._current(target_id), workspace, result)
        return result
