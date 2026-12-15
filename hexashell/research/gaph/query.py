"""Read-only geometry for current Scene measurements. No camera, model or simulator calls."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace

import cv2
import numpy as np

from ...geometry import angle_between, homogeneous, wrap_deg
from ...motion import ik
from ...motion.driver import REACH_DEG, REACH_M
from ...motion.pose import finger_flip, rotation_of
from .local_geometry import edge_advice
from .placement import containment, footprint, support_geometry
from .workspace import GeometryWorkspace


def _complete(t):
    return (t.center_xyz is not None and t.top is not None and t.size is not None
            and len(t.size) == len(t.center_xyz) == 3
            and all(math.isfinite(v) for v in (*t.center_xyz, t.top, *t.size))
            and min(t.size) > 0 and (t.grip_yaw is None or math.isfinite(t.grip_yaw)))


def _error(t):
    return t.err_mm / 1000 if t.err_mm is not None and math.isfinite(t.err_mm) and t.err_mm >= 0 else None


def _size_range(t, metric):
    # Expand each side of the measured box by the position error; a heuristic, not a calibrated CI.
    delta = 2 * _error(t)
    if metric == "volume":
        return [math.prod(max(0., x + d) for x in t.size) for d in (-delta, delta)]
    x = t.size[("length", "width", "height").index(metric)]
    return [max(0., x - delta), x + delta]


def _relation(t, base, operation, metric, result, *, opening=None):
    result.update(reference_id=base.id, reference_uncertainty_m=_error(base), status="needs_observation")
    if not _complete(t) or not _complete(base):
        return dict(result, reason="incomplete_boxes")
    weak = any(len(set(o.views)) < 2 or o.warning or _error(o) is None for o in (t, base))
    if operation == "compare_size":
        if not isinstance(metric, str) or metric not in ("length", "width", "height", "volume"):
            raise ValueError("metric must be length, width, height or volume")
        result.update(metric=metric, size_order="unknown", units="m^3" if metric == "volume" else "m",
                      note="Box dimensions, including visible projections. Compare objects in similar orientations.")
        if weak:
            return dict(result, reason="uncertain_size_or_view")
        a, b = _size_range(t, metric), _size_range(base, metric)
        result.update(target_range=a, reference_range=b)
        if a[1] < b[0] or b[1] < a[0]:
            return dict(result, status="estimated", size_order="smaller" if a[1] < b[0] else "larger")
        return dict(result, reason="ranges_overlap")

    if any(not o.round and o.grip_yaw is None for o in (t, base)):
        return dict(result, reason="unknown_footprint_orientation")
    weak = weak or any((o.on or "").startswith("held by") for o in (t, base))
    tolerance = None if weak else _error(t) + _error(base)
    if operation == "contain":
        return containment(t, base, opening, result, tolerance=tolerance, weak=weak)
    result.update(support_geometry(t, base))
    offset = [x - y for x, y in zip(t.center[:2], base.center[:2])]
    gap = t.top - t.size[2] - base.top
    result.update(offset_xy_m=offset, alignment_error_m=math.hypot(*offset), support_gap_m=gap,
                  placement_center_xyz=[*base.center[:2], base.top + t.size[2] / 2],
                  support_consistent=None, overlap_fraction=None,
                  note="Target minus reference. Placement is a proposed object center, not a TCP pose. "
                       "Box overlap cannot prove contact, containment or stability.")
    if not (t.round or base.round):
        result["axis_correction_deg"] = (base.grip_yaw - t.grip_yaw + 90) % 180 - 90
    a, b = footprint(t), footprint(base)
    area, _ = cv2.intersectConvexConvex(a, b)
    target_area = cv2.contourArea(a)
    if area < 0 or target_area <= 0:
        return dict(result, reason="invalid_footprints")
    overlap = min(1., area / target_area)
    inset = cv2.pointPolygonTest(b, tuple(map(float, t.center[:2])), True)
    result.update(overlap_fraction=overlap, center_inset_m=inset)
    if operation != "align":
        result["placement_consistent"] = None
    if weak:
        return dict(result, reason="uncertain_view_or_still_held")
    result.update(tolerance_m=tolerance, status="estimated")
    if operation == "align":
        # Planar alignment does not imply that either object supports the other.
        return result
    if abs(gap) > tolerance or inset < -tolerance or not overlap:
        result["support_consistent"] = False
    elif inset > tolerance and t.on == f"Thing#{base.id}":
        result["support_consistent"] = True
    else:
        result.update(status="needs_observation", reason="edge_or_uncertain_support")
    # Full footprint support is a stricter question than possible contact.
    if result["support_consistent"] is False or result["support_margin_m"] < -tolerance:
        result["placement_consistent"] = False
    elif result["support_consistent"] and result["support_margin_m"] > tolerance:
        result["placement_consistent"] = True
    if operation == "verify_placement":
        if result["placement_consistent"] is False:
            result.update(status="estimated", reason="gap_or_overhang")
        elif result["placement_consistent"] is None:
            result.update(status="needs_observation", reason="edge_or_uncertain_support")
    return result


TRIAL_M = .030
CLEARANCE_PROBE_M = .100
PREGRASP_CLEARANCES_M = (.090, .060, .040)


def _vertical_reach(chain):
    """Conservative sphere for vertical grasp points, ignoring all joint limits.

    Enclose a virtual point behind the flange, cancelling the last link's axial
    translation. At each revolute joint the parallel component of its centre is
    fixed. Only the perpendicular part increases the enclosing radius. Translate
    the sphere back along the requested vertical and include native IK tolerances.
    Rotation around the vertical (including a jaw flip) leaves this bound unchanged.
    """
    last = chain.joints[-1].origin
    back = float(last[:3, 0] @ last[:3, 3])
    center = np.array([-back, 0., 0.])
    radius = 0.
    for joint in reversed(chain.joints):
        fixed = joint.axis * (joint.axis @ center)
        radius += math.dist(center, fixed)
        center = joint.origin[:3, 3] + joint.origin[:3, :3] @ fixed
    center = chain.base[:3, 3] + chain.base[:3, :3] @ center
    offset = chain.rig.grasp_reach + back
    center[2] -= offset
    return center, radius + ik.POS_TOL + abs(offset) * ik.ROT_TOL


def _tilt_preview(driver, arm, start, point, angles):
    """Check small pitch changes at the same XY. This never authorizes tilting a load."""
    pitch, yaw, roll = angles
    if pitch < 85 or abs(roll) > 5:
        return None
    chain = driver.chains[arm]
    for angle in (80., 70.):
        target = homogeneous(rotation_of(angle, yaw, roll), point)
        (_, _, _, sol), _ = driver._solve(arm, target, start, flip=False)
        if sol.reached and sol.clear:
            path, _ = ik.line_path(chain, start, sol.q, chain.grasp_pose(sol.q), driver.speed)
            if path is not None:
                return dict(arm=arm, xyz=list(point), pitch=angle, yaw=yaw, roll=roll, path="line", gentle=True)
    return None


def _aligned_yaw(driver, arm, xyz, yaw):
    """Require actual position and wrist agreement. Respect the realized jaw flip."""
    pose = driver.grasp_pose(arm)
    if not math.dist(pose[:3, 3], xyz) <= REACH_M or driver.squeezing(arm):
        return None
    expected = rotation_of(90., yaw, 0.)
    for angle, rotation in ((yaw, expected), (wrap_deg(yaw + 180.), finger_flip(expected))):
        if angle_between(pose[:3, :3], rotation) <= math.radians(REACH_DEG):
            return angle
    return None


def _preview(driver, arm, xyz, yaw, pre_z, lift_m, *, resume_contact=False):
    """Follow each predicted end configuration, or start a verified descent at measured joints."""
    chain = driver.chains[arm]
    q = driver.now.arms[arm].joints.copy()
    center, radius = _vertical_reach(chain)
    preview = {}
    plan = {}
    legs = [("pregrasp", pre_z), ("contact", xyz[2]), ("trial_lift", xyz[2] + min(TRIAL_M, lift_m))]
    if resume_contact:
        # Keep the checked waypoint for provenance. Do not solve or simulate it again.
        legs.pop(0)
        preview["pregrasp_steps"] = 0
        plan["pregrasp"] = {"arm": arm, "xyz": [*xyz[:2], pre_z], "yaw": yaw, "pitch": 90.,
                            "roll": 0., "path": "line", "grip": "open"}
    if lift_m > TRIAL_M:
        legs.append(("lift", xyz[2] + lift_m))
    for name, z in legs:
        point = [*xyz[:2], z]
        path, reason = None, name + "_ik"
        if math.dist(point, center) <= radius:
            target = homogeneous(rotation_of(90., yaw, 0.), point)
            (_, flip, _, sol), _ = driver._solve(arm, target, q, flip=name == "pregrasp")
            if sol.reached and sol.clear:
                path, _ = ik.line_path(chain, q, sol.q, chain.grasp_pose(sol.q), driver.speed)
                reason = name + "_path"
        if path is None:
            if name == "lift":
                # Keep the vertical result separate. A different wrist pitch can
                # change the object's orientation and must be checked after the trial.
                if math.dist(point, center) <= radius:
                    tilt = _tilt_preview(driver, arm, q, point, (90., yaw, 0.))
                    if tilt:
                        plan["tilt_preview"] = tilt
                return dict(plan, preview=preview, lift=None, lift_status="trial_only", lift_reason=reason), None
            return None, reason
        if flip:
            yaw = wrap_deg(yaw + 180.)
        empty = name in ("pregrasp", "contact")
        preview[name + "_steps"] = len(ik.actions_for(path, driver.speed, empty=empty)) + 2
        plan[name] = dict(arm=arm, xyz=point, yaw=yaw, pitch=90., roll=0., path="line")
        if empty:
            plan[name]["grip"] = "open"
        q = path.waypoints[-1]
        if name == "contact":
            delta = chain.grasp_pose(q)[:2, 3] - xyz[:2]
            angle = math.radians(yaw)
            preview["closing_offset_m"] = abs(float(delta @ [math.cos(angle), math.sin(angle)]))
    if lift_m <= TRIAL_M:
        plan["lift"] = dict(plan["trial_lift"], xyz=point.copy())
        preview["lift_steps"] = 0
    return dict(plan, preview=preview, lift_status="full", lift_reason=None), None


def held_lift(driver, arm, state, close, rise):
    """Prefer a fixed wrist from a measured trial lift. Report any tilt separately."""
    achieved = state.at[2] - close[2]
    result = dict(jaw_rise_m=round(achieved, 5), requested_rise_m=rise,
                  scope="Jaw motion only. Check identity, grip and obstacle clearance.")
    if state.holding is not True or achieved < .01:
        return dict(result, status="verify_hold")
    if achieved >= rise:
        return dict(result, status="verify_displacement")
    chain = driver.chains[arm]
    start = driver.now.arms[arm].joints.copy()
    xy = np.array(state.at[:2])
    inward = chain.base[:2, 3] - xy
    distance = float(np.linalg.norm(inward))
    # A small translation towards the base can restore vertical reach.
    for shift in (0., .02, .04):
        if shift and shift >= distance:
            break
        position = xy + inward * (shift / distance) if shift else xy
        point = [*position.tolist(), close[2] + rise]
        target = homogeneous(rotation_of(*state.angles), point)
        (_, _, _, sol), _ = driver._solve(arm, target, start, flip=False)
        if not sol.reached or not sol.clear:
            continue
        path, _ = ik.line_path(chain, start, sol.q, chain.grasp_pose(sol.q), driver.speed)
        if path is not None:
            pitch, yaw, roll = state.angles
            return dict(result, status="preview", inward_m=shift,
                        suggestion=dict(arm=arm, xyz=point, pitch=pitch, yaw=yaw, roll=roll,
                                        path="line", gentle=True))
    tilt = _tilt_preview(driver, arm, start, [*xy.tolist(), close[2] + rise], state.angles)
    if tilt:
        result["tilt_preview"] = tilt
    return dict(result, status="no_fixed_wrist_path")


def _repeated(history, xyz, yaw):
    # Match the pose-change threshold used by the attempt tracker. A half turn swaps the jaws.
    return sum(math.dist(attempt["xyz"], xyz) < .005 and abs((attempt["yaw"] - yaw + 90) % 180 - 90) < 10
               for attempt in history)


def _sections(workspace, t, geometry, rejected):
    x, y, _, z, yaw = geometry
    for angle in (yaw, yaw + 90, yaw - 45, yaw + 45):
        a = math.radians(angle)
        # An extra pair of off-centre sections for elongated or occluded objects.
        shift = min(.025, .2 * t.size[0])
        for d in ((0., -shift, shift) if angle == yaw else (0.,)):
            point = [x - d * math.sin(a), y + d * math.cos(a), z]
            section = workspace.grip_section(point, angle)
            if section["status"] != "estimated":
                rejected[section["reason"]] += 1
                continue
            center = section["centered_xyz"]
            margin = section["opening_margin_m"] / 2  # at the proposed recentered position
            if margin <= 0:
                rejected["insufficient_opening"] += 1
                continue
            yield dict(xyz=center, yaw=angle, projected_width_m=section["projected_width_m"],
                       min_side_margin_m=margin, center_offset_m=math.dist(center[:2], (x, y)))


def _contact_check(workspace, target, attempt):
    """Check the last empty close against fresh masks without claiming causality."""
    point, yaw = attempt["xyz"], attempt["yaw"]
    error = _error(target)
    check = dict(step=attempt.get("step"), yaw=yaw, z_m=point[2],
                 scope="Prior pose against current geometry only. Recheck identity and displacement.")
    if not target.top - target.size[2] - error <= point[2] <= target.top + error:
        return dict(check, inspect="height")
    section = workspace.grip_section(point, yaw)
    if section["status"] != "estimated":
        return dict(check, inspect="position_or_visibility", reason=section["reason"])
    check.update(min_side_margin_m=section["min_side_margin_m"],
                 midpoint_offset_m=math.dist(section["centered_xyz"], point))
    if section["opening_margin_m"] / 2 <= error:
        return dict(check, inspect="jaw_axis_or_width")
    if section["min_side_margin_m"] <= error:
        return dict(check, inspect="centering")
    return dict(check, inspect="inconclusive")


def _grasp_fields(result, lift_m, *, resume_contact=False):
    approach = ("Already at the revised pregrasp. Preview contact from the current pose with grip open. "
                if resume_contact else "Approach and contact command open. ")
    result.update(candidates=[], arms_checked=[],
                  lift_source="clearance_probe" if lift_m is None else "requested",
                  lift_m=CLEARANCE_PROBE_M if lift_m is None else lift_m,
                  note="Projected sections and straight IK only. A clearance probe is not a task requirement. "
                  "Check identity, obstacles and actual arrival. " + approach +
                  "Close separately. If holding, trial_lift and lift are absolute targets from contact. "
                  "Verify actual object motion.")


def _open_gap(driver, arm):
    """Use the tighter of the reported and commanded gripper openings."""
    model = driver.rig.gripper
    readings = driver.now.arms[arm].gripper, driver.grip_goal[arm]
    if not all(math.isfinite(v) for v in readings):
        return 0.
    return min(model.open_gap_m, *(model.gap(v, False) for v in readings))


def _resume_hover(driver, result, top):
    """Recheck a fresh grasp from a measured hover, without declaring an arrival.

    A camera move can put the open hand above the object *before* a plan exists.
    Retain the ranked choice. Replace its route only if a direct descent and
    both lift previews still pass from the real joints with the same jaw axis.
    """
    best = result["candidates"][0]
    contact = best["contact"]
    arm, xyz = contact["arm"], contact["xyz"]
    error = result["uncertainty_m"]
    if (best["lift_status"] != "full" or best["previous_failures"] or not 0 <= error <= REACH_M
            or driver.blocked[arm] or driver.short[arm] is not None or driver.holding(arm) is not False):
        return
    at = driver.grasp_pose(arm)[:3, 3]
    clearance = float(at[2] - top)
    # A high transit, a wrist still too close to the object or an unaligned
    # camera view cannot stand in for the opening approach.
    if not min(PREGRASP_CLEARANCES_M) + error <= clearance <= max(PREGRASP_CLEARANCES_M) + TRIAL_M:
        return
    aligned = _aligned_yaw(driver, arm, [*xyz[:2], at[2]], contact["yaw"])
    if aligned is None:
        return
    gap = _open_gap(driver, arm)
    offset = math.dist(at[:2], xyz[:2])
    margin = (gap - best["projected_width_m"]) / 2
    if not margin - offset > error:
        return
    plan, _ = _preview(driver, arm, xyz, aligned, float(at[2]), result["lift_m"], resume_contact=True)
    if not plan or plan["lift_status"] != "full":
        return
    remaining = margin - max(offset, plan["preview"]["closing_offset_m"])
    if not remaining > error:
        return
    best.update(plan, min_side_margin_m=remaining)
    result.update(resume_contact=True, revision_check={
        "basis": "measured_hover", "clearance_m": clearance, "xy_error_m": offset, "gap_m": gap})
    result["note"] = ("First candidate starts at the measured hover. Inspect clearance and preview "
                      "the contact leg before descending. " + result["note"])


def review_candidates(gaph, t, workspace, candidates):
    """Check both pad patches and the proposed straight descent. Retain reasons for editing."""
    workspace._section.update(gaph.scene_constraints(t))
    for plan in candidates:
        c = plan["contact"]
        angles = c["pitch"], c["yaw"], c.get("roll", 0.)
        check = workspace.validate_grasp(c["xyz"], angles, start_xyz=plan["pregrasp"]["xyz"])
        plan["grasp_check"] = check
    # Keep IK and prior failure ordering within each class. A partial lift
    # cannot displace a full lift solely because of a projection.
    candidates.sort(key=lambda p: (p["lift_status"] != "full", p["grasp_check"]["status"] != "estimated"))


def add_center_evidence(gaph, t, workspace, result):
    """Compare the ranked approach with the current silhouette, without revising it."""
    if (not gaph.center_advice or not gaph.held_pose or result.get("resume_contact")
            or t.warning or len(workspace.cameras) != len(t.views) or len(t.views) < 2):
        return
    plan = result["candidates"][0]
    pre, contact = plan["pregrasp"], plan["contact"]
    if (plan.get("grasp_check", {}).get("status") != "estimated"
            or any(p.get("pitch") != 90 or p.get("roll", 0) != 0 for p in (pre, contact))):
        return
    proposal = workspace.refine_grasp(contact["xyz"], contact["yaw"], start_xyz=pre["xyz"],
                                      center_along=True, max_shift_m=min(.03, result["open_gap_m"] / 2))
    if not proposal["revised"]:
        return
    error = proposal["after"]["error_m"]
    offsets = proposal["along_offsets_m"]
    spread = max(offsets) - min(offsets)
    # Avoid suggesting edits for sub-resolution changes or inconsistent chords.
    if proposal["shift_m"] <= 2 * max(error, spread):
        return
    delta = [x - y for x, y in zip(proposal["xyz"][:2], contact["xyz"][:2])]
    result["center_evidence"] = dict(delta_xy_m=delta, shift_m=proposal["shift_m"], error_m=error,
                                     spread_m=spread, basis="symmetric_cross_sections")


def _grasp(gaph, t, arm, limit, result, lift_m):
    _grasp_fields(result, lift_m)
    if not _complete(t) or (t.grip_yaw is None and not t.round):
        return dict(result, reason="incomplete_geometry")
    result.update(box_width_m=t.size[1], open_gap_m=gaph.host.rig.gripper.open_gap_m)
    driver = gaph.host.driver
    preferred = arm or ("left" if t.center[0] < 0 else "right")
    arms = [preferred] if arm else [preferred, *[side for side in gaph.host.rig.arms if side != preferred]]
    arms = [side for side in arms if driver.holding(side) is False]
    result["arm"] = arms[0] if arms else preferred
    if (t.on or "").startswith("held by") or not arms:
        return dict(result, status="no_candidate", reason="target_held_or_arm_not_empty")
    # A round object's native yaw is missing because all directions are equivalent.
    geometry = gaph._geometry(replace(t, grip_yaw=0.) if t.round else t)
    if geometry is None or geometry[3] >= t.top:
        if geometry is not None:
            result.update(contact_floor_m=geometry[3], estimated_top_m=t.top)
        return dict(result, reason="no_vertical_contact_below_top")
    try:
        data = gaph._workspace(t, geometry)
        workspace = GeometryWorkspace(**data, check_current=lambda: None)
    except (KeyError, ValueError):
        return dict(result, reason="missing_registered_masks")
    if len(workspace.cameras) < 2 or len(workspace.cameras) != len(t.masks) or _error(t) is None:
        return dict(result, reason="need_multiview_geometry")
    if t.warning:
        section = workspace.grip_section(geometry[:2] + (geometry[3],), geometry[4])
        result["section"] = {key: section.get(key) for key in
                             ("status", "reason", "projected_width_m", "min_side_margin_m")}
        return dict(result, reason="review_measurement_warning", warning=t.warning)
    rejected = Counter()
    sections = []
    for item in _sections(workspace, t, geometry, rejected):
        if item["min_side_margin_m"] <= _error(t):
            rejected["margin_below_uncertainty"] += 1
        else:
            sections.append(item)

    def rank(item):
        # Preserve the measured Fast axis when recentering its section
        # changes XY by at most the current measurement uncertainty. Keep
        # the corrected center and recheck every leg, including the lift.
        measured = (gaph.adaptive and not t.round and item["yaw"] == t.grip_yaw
                    and item["center_offset_m"] <= result["uncertainty_m"])
        return (item["previous_failures"], not measured,
                item["center_offset_m"] - item["min_side_margin_m"])

    # Six sections per measurement, at most three approach heights and two empty arms.
    # Retry lower only for an approach/descent problem, never to relax the contact checks.
    full, partial = [], []
    for side in arms:
        history = gaph.failure_history(t.id, side) if gaph.failure_history else []
        if history and "last_contact_check" not in result:
            result["last_contact_check"] = dict(_contact_check(workspace, t, history[-1]), arm=side)
        if not sections:
            break
        result["arms_checked"].append(side)
        ranked = [dict(item, previous_failures=_repeated(history, item["xyz"], item["yaw"])) for item in sections]
        for item in sorted(ranked, key=rank):
            xyz, yaw = item.pop("xyz"), item.pop("yaw")
            for clearance in PREGRASP_CLEARANCES_M:
                plan, reason = _preview(driver, side, xyz, yaw, t.top + clearance, result["lift_m"])
                if plan:
                    item["min_side_margin_m"] -= plan["preview"]["closing_offset_m"]
                    if item["min_side_margin_m"] <= _error(t):
                        rejected["margin_below_uncertainty"] += 1
                    elif plan["lift_status"] == "full":
                        full.append(dict(item, **plan))
                    else:
                        rejected[plan["lift_reason"]] += 1
                        partial.append(dict(item, **plan))
                    break
                rejected[reason] += 1
                if reason.startswith("trial_lift"):
                    break
            if len(full) == limit:
                break
        if full:
            break
    result["candidates"] = (full + partial)[:limit]
    result["rejections"] = dict(rejected)
    if result["candidates"]:
        if gaph.adaptive:
            review_candidates(gaph, t, workspace, result["candidates"])
        result["arm"] = result["candidates"][0]["contact"]["arm"]
        if gaph.adaptive and not result.get("last_contact_check"):
            _resume_hover(driver, result, t.top)
            if result.get("resume_contact"):
                review_candidates(gaph, t, workspace, result["candidates"][:1])
        if gaph.adaptive:
            add_center_evidence(gaph, t, workspace, result)
        return dict(result, status="estimated")
    # A failed central width fit can still leave interpretable outer edges.
    # Keep this optional inspection separate from IK and the candidate list.
    if (gaph.adaptive and not sections and t.size[1] + 2 * _error(t) >= result["open_gap_m"]
            and t.top - t.size[2] + _error(t) < geometry[3] < t.top - _error(t)):
        advice = edge_advice(workspace, geometry, t.size, _error(t))
        if advice:
            result["local_geometry"] = advice
    if not sections and rejected.get("insufficient_opening") == sum(rejected.values()) > 0:
        return dict(result, status="no_candidate", reason="probed_sections_exceed_opening")
    if rejected["trial_lift_ik"] or rejected["trial_lift_path"]:
        return dict(result, status="no_candidate", reason="trial_lift_unreachable")
    if sections and not rejected["margin_below_uncertainty"]:
        return dict(result, status="no_candidate", reason="ik_or_path_failed_try_another_arm" if arm
                    else "ik_or_path_failed")
    return dict(result, reason="uncertain_or_unsuitable_section")


def task_geometry(gaph, t, *, operation="grasp", reference=None, arm=None, metric="height", limit=3,
                  lift_m=None, opening=None, rigid_boxes=False):
    if type(rigid_boxes) is not bool or (rigid_boxes and operation not in ("stack", "verify_placement")):
        raise ValueError("rigid_boxes is a boolean for stack and verify_placement only")
    if type(limit) is not int or not 1 <= limit <= 6:
        raise ValueError("limit must be an integer from 1 to 6")
    if arm is not None and (not isinstance(arm, str) or arm not in gaph.host.rig.arms):
        raise ValueError("arm must be left or right")
    if not isinstance(operation, str) or operation not in (
            "grasp", "stack", "place", "align", "compare_size", "contain", "verify_placement"):
        raise ValueError("operation must be grasp, stack, place, align, compare_size, contain or verify_placement")
    if opening is not None and operation != "contain":
        raise ValueError("opening is only for contain")
    if lift_m is not None and (operation != "grasp" or type(lift_m) not in (int, float)
                              or not 0 < lift_m <= np.finfo(float).max):
        raise ValueError("lift_m must be a finite positive total rise in metres for a grasp")
    result = dict(operation=operation, instance_id=t.id, step=t.step, seq=t.seq,
                  uncertainty_m=_error(t), status="needs_observation")
    if operation == "grasp":
        if reference is not None:
            raise ValueError("grasp takes only the target")
        return _grasp(gaph, t, arm, limit, result, lift_m)
    if reference is None:
        raise ValueError("provide a second measured Thing as reference")
    base = gaph._current(reference)
    if base.id == t.id:
        raise ValueError("target and reference must be distinct")
    relation = _relation(t, base, operation, metric, result.copy(), opening=opening)
    if rigid_boxes:
        from .box_review import review
        check = review(gaph, t, base, operation, relation)
        if operation == "verify_placement":
            # Do not mix the apparent hull's offsets with the fitted boxes' verdict.
            raw = relation
            relation = dict(result, reference_id=base.id, reference_uncertainty_m=_error(base),
                            raw_observation=raw, raw_placement_consistent=raw.get("placement_consistent"),
                            note=check["scope"], support_consistent=None)
            relation.update({k: v for k, v in check.items() if k not in ("target", "base", "scope")})
            if check["placement_consistent"] is True:
                relation["support_consistent"] = True
            elif check.get("support_gap_m", 0) > check.get("tolerance_m", 0) or check.get("overlap_fraction") == 0:
                relation["support_consistent"] = False
        relation["box_review"] = check
    return relation
