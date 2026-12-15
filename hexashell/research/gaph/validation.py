"""Conditional X5 grasp checks on a single registered measurement, without IK or motion."""

import math

import numpy as np

from ...motion.pose import rotation_of

# Bounds in the TCP frame, rounded outwards from assets/robot_model.npz (X5A,
# grasp_reach=145 mm). Each finger segment starts at the pad's inner plane.
# Columns: proximal X, distal X, outside thickness, transverse half-width.
_FINGER = (
    (-0.074, -0.043, 0.038, 0.031),
    (-0.043, -0.022, 0.024, 0.026),
    (-0.022, -0.002, 0.014, 0.018),
    (-0.002, 0.013, 0.007, 0.011),
)
_PALM = (
    (-0.146, -0.061, -0.088, 0.088, -0.030, 0.031),
    (-0.099, -0.057, -0.046, 0.046, 0.0, 0.073),
)
# Same minimum as motion.ik, without importing the host IK stack.
_TIP_CLEARANCE = 0.0015


def _point(data):
    v = np.asarray(data, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("expected_finite_triple")
    return v


def _hand(gap, tip):
    """Parallel arrays of box centres, half sizes and full closing travel."""
    bounds = list(_PALM)
    shifts = [0.0, 0.0]
    for side in (-1, 1):
        for lo, hi, width, half in _FINGER:
            inner = side * gap / 2
            outer = inner + side * width
            bounds.append(
                (
                    lo,
                    tip if hi > 0 else hi,
                    min(inner, outer),
                    max(inner, outer),
                    -half,
                    half,
                )
            )
            shifts.append(-inner)
    b = np.asarray(bounds).reshape(-1, 3, 2)
    return b.mean(axis=2), (b[:, :, 1] - b[:, :, 0]) / 2, np.asarray(shifts)


def _swept_overlap(offsets, travel, radius):
    """Intersection of the overlap time intervals on all separating axes."""
    stationary = np.abs(travel) < 1e-12
    speed = np.where(stationary, 1.0, travel)
    t1, t2 = (-radius - offsets) / speed, (radius - offsets) / speed
    enter = np.where(stationary, 0.0, np.minimum(t1, t2)).max(axis=1)
    leave = np.where(stationary, 1.0, np.maximum(t1, t2)).min(axis=1)
    separate = (stationary & (np.abs(offsets) > radius)).any(axis=1)
    return bool(np.any(~separate & (np.maximum(enter, 0.0) <= np.minimum(leave, 1.0))))


def _obstacle(hand, rot, end, delta, obstacle):
    """Continuous linear translation of oriented hand boxes, then jaw closure."""
    center, size = _point(obstacle["center"]), _point(obstacle["size"])
    angle = math.radians(float(obstacle.get("yaw") or 0.0))
    error = float(obstacle.get("error_m", 0.0))
    if (
        np.any(size <= 0)
        or not math.isfinite(angle)
        or not math.isfinite(error)
        or error < 0
    ):
        raise ValueError("invalid_obstacle")
    c, s = math.cos(angle), math.sin(angle)
    # Thing's yaw is the short axis, size is length, width, height.
    obj = np.array([[-s, c, 0.0], [c, s, 0.0], [0.0, 0.0, 1.0]])
    edges = np.cross(rot.T[:, None, :], obj.T).reshape(-1, 3)
    axes = np.vstack((rot.T, obj.T, edges))
    norms = np.linalg.norm(axes, axis=1)
    axes = axes[norms > 1e-9] / norms[norms > 1e-9, None]
    local, half, shifts = hand
    radius = half @ np.abs(rot.T @ axes.T) + size / 2 @ np.abs(obj.T @ axes.T) + error
    offsets = (local @ rot.T + end - center) @ axes.T
    forward = delta @ axes.T
    if _swept_overlap(offsets - forward, forward, radius):
        return "approach"
    if _swept_overlap(offsets, shifts[:, None] * (rot[:, 1] @ axes.T), radius):
        return "closure"
    return None


def _sections(workspace, center, rot, probe, tip):
    """Probe actual 3-D closing lines across the common interior of the X5 pads."""
    from .workspace import project_rows

    # Inward-facing triangles cover X=-2.43..12.57 mm, transverse span
    # >= -5.1..4.8 mm. Keep a centre ray plus a small distributed patch.
    depth = min(0.010, tip * 0.8)
    starts = np.array(
        [
            center + rot[:, 0] * x + rot[:, 2] * z
            for x in (0.0, depth / 2, depth)
            for z in (0.0, -0.003, 0.003)
        ]
    )
    n = math.ceil(probe / 0.0005)
    ticks = np.linspace(-probe, probe, 2 * n + 1)
    points = starts[:, None, :] + ticks[None, :, None] * rot[:, 1]
    reasons = np.stack(
        [
            project_rows(frame, points.reshape(-1, 3))["reason"].reshape(
                len(starts), -1
            )
            for frame in workspace._frames.values()
        ]
    )
    inside = (reasons == "").all(axis=0)
    sections = []
    for i, row in enumerate(inside):
        where = np.flatnonzero(row)
        if not row[n]:
            sections.append("center_not_visible")
            continue
        a, b = where[0], where[-1]
        if a == 0 or b == 2 * n:
            sections.append("section_exceeds_probe")
        elif a == b or not row[a : b + 1].all():
            sections.append("disconnected_or_narrow")
        elif not np.isin(reasons[:, i, [a - 1, b + 1]], ("", "outside_mask")).all():
            sections.append("edge_clipped_or_occluded")
        else:
            # Distances to each opposing contour, conservative to half a sample.
            sections.append((float(-ticks[a - 1]), float(ticks[b + 1])))
    return sections


def validate_grasp(
    workspace,
    xyz,
    angles,
    *,
    gap_m,
    error_m,
    support_z,
    top_z,
    start_xyz=None,
    obstacles=(),
    tip_offset_m=0.013,
):
    """Check an edited TCP pose against the current masks and measured obstacles.

    Angles are native pitch, yaw, roll in degrees. All lengths are metres.
    start_xyz specifies a straight approach with unchanged orientation and gap.
    Obstacles are non-target Thing boxes (center, size, short-axis yaw in degrees,
    optional error_m and instance_id). A projected fit cannot verify physical contact.
    """
    # A measurement of a neighbour can change while this target remains current.
    if workspace._section.get("live_scene"):
        measured = workspace._check_current(scene=True)
    else:
        workspace._check_current()
        measured = workspace._section.get("obstacles", ())
    point, rot = _point(xyz), rotation_of(*_point(angles))
    start = point if start_xyz is None else _point(start_xyz)
    result = {
        "grade": "CONDITIONAL_MASK_SECTION",
        "checked_ids": [o["instance_id"] for o in measured],
        "sweep": "linear" if start_xyz is not None else "endpoint",
        "bilateral_samples": 0,
        "projected_width_m": None,
        "min_side_margin_m": None,
        "clearance_m": None,
    }

    def finish(status, reason, advice):
        return dict(result, status=status, reason=reason, advice=advice)

    if any(
        v is None or not math.isfinite(float(v))
        for v in (gap_m, error_m, support_z, top_z, tip_offset_m)
    ):
        return finish(
            "needs_observation",
            "incomplete_geometry",
            "Measure support, top, uncertainty and opening.",
        )
    gap, error, floor, top, tip = map(
        float, (gap_m, error_m, support_z, top_z, tip_offset_m)
    )
    if error < 0 or top <= floor or tip <= 0:
        return finish(
            "needs_observation",
            "invalid_geometry",
            "Check the measured extent and hand calibration.",
        )
    limit = float(workspace._section.get("open_gap_m") or 0.089)
    if not 0 < gap <= limit + 1e-9:
        return finish(
            "needs_revision",
            "invalid_opening",
            "Use a positive opening within the physical jaw range.",
        )
    hand = _hand(gap, tip)
    local, half, shifts = hand
    bottom = local @ rot[2] - half @ np.abs(rot[2])
    clearance = (
        min(
            min(start[2], point[2]) + bottom.min(),
            point[2] + (bottom + shifts * rot[2, 1]).min(),
        )
        - floor
    )
    result.update(clearance_m=float(clearance), gap_m=gap, error_m=error)
    if clearance < _TIP_CLEARANCE - 1e-9:
        return finish(
            "needs_revision",
            "support_clearance",
            "Raise the hand or change the wrist orientation.",
        )
    for obs in (*measured, *obstacles):
        phase = _obstacle(hand, rot, point, point - start, obs)
        if phase:
            result.update(
                obstacle_id=str(obs.get("instance_id", "?")), collision_phase=phase
            )
            return finish(
                "needs_revision",
                "obstacle_overlap",
                "Change the approach or move clear of the neighbour.",
            )
    if not workspace._section.get("complete_views", True):
        return finish("needs_observation", "missing_registered_view", "Refresh all target views.")
    if not workspace._pairs:
        return finish(
            "needs_observation",
            "no_stereo_pair",
            "Remeasure from separated calibrated views.",
        )
    if not floor + error < point[2] < top - error:
        return finish(
            "needs_revision",
            "outside_contact_height",
            "Choose a height inside the measured object.",
        )
    sections = _sections(workspace, point, rot, min(0.16, max(0.05, limit)), tip)
    valid = [s for s in sections if not isinstance(s, str)]
    result["bilateral_samples"] = len(valid)
    if isinstance(sections[0], str):
        return finish(
            "needs_observation",
            sections[0],
            "Check the proposed centre and both visible boundaries.",
        )
    left, right = np.max(valid, axis=0)
    margin = float(gap / 2 - max(left, right))
    result.update(
        projected_width_m=float(left + right),
        min_side_margin_m=margin,
        remaining_margin_m=margin - error,
    )
    if margin <= error:
        return finish(
            "needs_revision",
            "insufficient_margin",
            "Recenter or choose a narrower section.",
        )
    if min(sections[0]) <= error + 0.0005:
        return finish(
            "needs_observation",
            "uncertain_center",
            "The closing centre is too near a projected boundary. Recenter or remeasure.",
        )
    # Require support along the pad length and across its width, not a single line.
    patch = np.array([not isinstance(s, str) for s in sections]).reshape(3, 3)
    if np.count_nonzero(patch.sum(axis=1) >= 2) < 2:
        return finish(
            "needs_observation",
            "insufficient_pad_support",
            "Inspect both edges across the finger pads.",
        )
    return finish(
        "estimated",
        None,
        "Projected jaw fit only. Check reach, actual arrival and holding separately.",
    )
