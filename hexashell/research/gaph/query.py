"""Read-only geometry for current Scene measurements. No camera, model or simulator calls."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace

import cv2
import numpy as np

from ...geometry import homogeneous, wrap_deg
from ...motion import ik
from ...motion.pose import rotation_of
from .workspace import GeometryWorkspace


def _complete(t):
    return (t.center_xyz is not None and t.top is not None and t.size is not None
            and len(t.size) == len(t.center_xyz) == 3
            and all(math.isfinite(v) for v in (*t.center_xyz, t.top, *t.size))
            and min(t.size) > 0 and (t.grip_yaw is None or math.isfinite(t.grip_yaw)))


def _error(t):
    return t.err_mm / 1000 if t.err_mm is not None and math.isfinite(t.err_mm) and t.err_mm >= 0 else None


def _footprint(t):
    """Convex XY footprint, box or ellipse. Yaw is the short axis."""
    length, width, _ = t.size
    if t.round:
        angles = np.linspace(0, 2 * math.pi, 48, endpoint=False)
        xy = np.column_stack((np.cos(angles), np.sin(angles)))
    else:
        xy = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    yaw = math.radians(t.grip_yaw or 0.)
    c, s = math.cos(yaw), math.sin(yaw)
    return ((xy * (.5 * width, .5 * length)) @ [[c, s], [-s, c]] + t.center[:2]).astype(np.float32)


def _size_range(t, metric):
    # Expand each side of the measured box by the position error; a heuristic, not a calibrated CI.
    delta = 2 * _error(t)
    if metric == "volume":
        return [math.prod(max(0., x + d) for x in t.size) for d in (-delta, delta)]
    x = t.size[("length", "width", "height").index(metric)]
    return [max(0., x - delta), x + delta]


def _relation(t, base, operation, metric, result):
    result.update(reference_id=base.id, reference_uncertainty_m=_error(base))
    if not _complete(t) or not _complete(base):
        return dict(result, reason="incomplete_boxes")
    weak = any(len(o.views) < 2 or o.warning or _error(o) is None for o in (t, base))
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

    offset = [x - y for x, y in zip(t.center[:2], base.center[:2])]
    gap = t.top - t.size[2] - base.top
    result.update(offset_xy_m=offset, alignment_error_m=math.hypot(*offset), support_gap_m=gap,
                  placement_center_xyz=[*base.center[:2], base.top + t.size[2] / 2],
                  support_consistent=None, overlap_fraction=None,
                  note="Target minus reference. Placement is a proposed object center, not a TCP pose. "
                       "Box overlap cannot prove contact, containment or stability.")
    if any(not o.round and o.grip_yaw is None for o in (t, base)):
        return dict(result, reason="unknown_footprint_orientation")
    if not (t.round or base.round):
        result["axis_correction_deg"] = (base.grip_yaw - t.grip_yaw + 90) % 180 - 90
    a, b = _footprint(t), _footprint(base)
    area, _ = cv2.intersectConvexConvex(a, b)
    target_area = cv2.contourArea(a)
    if area < 0 or target_area <= 0:
        return dict(result, reason="invalid_footprints")
    overlap = min(1., area / target_area)
    inset = cv2.pointPolygonTest(b, tuple(map(float, t.center[:2])), True)
    result.update(overlap_fraction=overlap, center_inset_m=inset)
    if weak or any((o.on or "").startswith("held by") for o in (t, base)):
        return dict(result, reason="uncertain_view_or_still_held")
    tolerance = _error(t) + _error(base)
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
    return result


def _preview(driver, arm, xyz, yaw, pre_z):
    """Solve an approach and a descent from its predicted joint configuration, without stepping."""
    chain = driver.chains[arm]
    q = driver.now.arms[arm].joints.copy()
    preview = {}
    plan = {}
    for name, z in (("pregrasp", pre_z), ("contact", xyz[2])):
        point = [*xyz[:2], z]
        target = homogeneous(rotation_of(90., yaw, 0.), point)
        (_, flip, _, sol), _ = driver._solve(arm, target, q, flip=name == "pregrasp")
        if not sol.reached or not sol.clear:
            return None, name + "_ik"
        if flip:
            yaw = wrap_deg(yaw + 180.)
        path, _ = ik.line_path(chain, q, sol.q, chain.grasp_pose(sol.q), driver.speed)
        if path is None:
            return None, name + "_path"
        preview[name + "_steps"] = len(ik.actions_for(path, driver.speed, empty=True)) + 2
        plan[name] = dict(arm=arm, xyz=point, yaw=yaw, pitch=90., roll=0., grip="open", path="line")
        q = sol.q
    return dict(plan, preview=preview), None


def _repeated(history, xyz, yaw):
    # Match the pose-change threshold used by the attempt tracker. A half turn swaps the jaws.
    return sum(math.dist(attempt["xyz"], xyz) < .005 and abs((attempt["yaw"] - yaw + 90) % 180 - 90) < 10
               for attempt in history)


def _sections(workspace, t, geometry, history, rejected):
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
                       min_side_margin_m=margin, center_offset_m=math.dist(center[:2], (x, y)),
                       previous_failures=_repeated(history, center, angle))


def _grasp(gaph, t, arm, limit, result):
    result.update(candidates=[], note="Projected sections and two straight IK paths only. Check identity, "
                  "obstacles and actual arrival. Both legs command open. Recheck after movement.")
    if not _complete(t) or (t.grip_yaw is None and not t.round):
        return dict(result, reason="incomplete_geometry")
    driver = gaph.host.driver
    arm = arm or ("left" if t.center[0] < 0 else "right")
    result["arm"] = arm
    if (t.on or "").startswith("held by") or driver.holding(arm) is not False:
        return dict(result, status="no_candidate", reason="target_held_or_arm_not_empty")
    # A round object's native yaw is missing because all directions are equivalent.
    geometry = gaph._geometry(replace(t, grip_yaw=0.) if t.round else t)
    if geometry is None or geometry[3] >= t.top:
        return dict(result, reason="no_vertical_contact_below_top")
    try:
        data = gaph._workspace(t, geometry)
        workspace = GeometryWorkspace(**data, check_current=lambda: None)
    except (KeyError, ValueError):
        return dict(result, reason="missing_registered_masks")
    if t.warning:
        return dict(result, reason="review_measurement_warning", warning=t.warning)
    if len(workspace.cameras) < 2 or len(workspace.cameras) != len(t.masks) or _error(t) is None:
        return dict(result, reason="need_multiview_geometry")
    history = gaph.failure_history(t.id, arm) if gaph.failure_history else []
    rejected = Counter()
    sections = list(_sections(workspace, t, geometry, history, rejected))

    def rank(item):
        return (item["previous_failures"], item["center_offset_m"] - item["min_side_margin_m"])

    for item in sorted(sections, key=rank):
        if item["min_side_margin_m"] <= _error(t):
            rejected["margin_below_uncertainty"] += 1
            continue
        plan, reason = _preview(driver, arm, item.pop("xyz"), item.pop("yaw"), geometry[2])
        if not plan:
            rejected[reason] += 1
            continue
        result["candidates"].append(dict(item, **plan))
        if len(result["candidates"]) == limit:
            break
    result["rejections"] = dict(rejected)
    if result["candidates"]:
        return dict(result, status="estimated")
    if not sections and rejected.get("insufficient_opening") == sum(rejected.values()) > 0:
        return dict(result, status="no_candidate", reason="probed_sections_exceed_opening")
    if sections and not rejected["margin_below_uncertainty"]:
        return dict(result, status="no_candidate", reason="ik_or_path_failed_try_another_arm")
    return dict(result, reason="uncertain_or_unsuitable_section")


def task_geometry(gaph, t, *, operation="grasp", reference=None, arm=None, metric="height", limit=3):
    if type(limit) is not int or not 1 <= limit <= 6:
        raise ValueError("limit must be an integer from 1 to 6")
    if arm is not None and (not isinstance(arm, str) or arm not in gaph.host.rig.arms):
        raise ValueError("arm must be left or right")
    if not isinstance(operation, str) or operation not in ("grasp", "stack", "place", "align", "compare_size"):
        raise ValueError("operation must be grasp, stack, place, align or compare_size")
    result = dict(operation=operation, instance_id=t.id, step=t.step, seq=t.seq,
                  uncertainty_m=_error(t), status="needs_observation")
    if operation == "grasp":
        if reference is not None:
            raise ValueError("grasp takes only the target")
        return _grasp(gaph, t, arm, limit, result)
    if reference is None:
        raise ValueError("provide a second measured Thing as reference")
    base = gaph._current(reference)
    if base.id == t.id:
        raise ValueError("target and reference must be distinct")
    return _relation(t, base, operation, metric, result)
