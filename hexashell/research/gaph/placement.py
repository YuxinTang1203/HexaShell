"""Read-only object frames, placement checks and rigid carry envelopes in metres."""

from __future__ import annotations

import math
from itertools import product

import cv2
import numpy as np

from ...geometry import angle_between, homogeneous, invert, rot_z, slerp


def _frame(center, yaw):
    # The first column is a representative of the horizontal short axis.
    # For circles use world X as a convention, never as an observed heading.
    return homogeneous(rot_z(math.radians((yaw or 0.0) % 180.0)), center)


def _outline(size, rounded, frame, *, outer=False):
    length, width, _ = size
    if rounded:
        n = 64
        theta = np.arange(n) * (2 * math.pi / n)
        points = np.column_stack((np.cos(theta), np.sin(theta)))
        if outer:
            points /= math.cos(math.pi / n)
    else:
        points = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    return (points * (0.5 * width, 0.5 * length)) @ frame[:2, :2].T + frame[:2, 3]


def footprint(thing):
    frame = _frame(thing.center, None if thing.round else thing.grip_yaw)
    return _outline(thing.size, thing.round, frame).astype(np.float32)


def _margin(points, support):
    """Smallest signed inset of any vertex. Positive means fully within the convex footprint."""
    contour = support.astype(np.float32)
    return min(
        cv2.pointPolygonTest(contour, tuple(map(float, p)), True) for p in points
    )


def support_geometry(t, base):
    """Compare the current footprint and a centered, aligned alternative."""
    top = _frame([*base.center[:2], base.top], None if base.round else base.grip_yaw)
    target = _frame(t.center, None if t.round else t.grip_yaw)
    relative = invert(top) @ target
    yaw = None if t.round else (t.grip_yaw if base.round else base.grip_yaw)
    goal = _frame([*base.center[:2], base.top + t.size[2] / 2], yaw)
    surface = _outline(base.size, base.round, top)
    return {
        "T_world_reference_top": top.tolist(),
        "T_reference_target": relative.tolist(),
        "offset_reference_xyz_m": relative[:3, 3].tolist(),
        "reference_axis": "world_xy" if base.round else "short_axis_mod_180",
        "target_axis": "world_xy" if t.round else "short_axis_mod_180",
        "support_margin_m": _margin(
            _outline(t.size, t.round, target, outer=True), surface
        ),
        "placement_margin_m": _margin(
            _outline(t.size, t.round, goal, outer=True), surface
        ),
        "placement_yaw_deg": yaw,
    }


def _vector(value, size):
    try:
        a = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Use finite numeric opening parameters") from None
    # Coordinates are also passed to OpenCV's single-precision polygon tests.
    if (
        a.shape != (size,)
        or not np.isfinite(a).all()
        or np.max(np.abs(a)) >= np.sqrt(np.finfo(np.float32).max) / 8
    ):
        raise ValueError(f"Expected {size} finite opening parameters")
    return a


def containment(t, base, opening, result, *, tolerance, weak):
    """Check upright fit into a user-supplied constant vertical cross section."""
    result.update(
        fit_consistent=None, contained_consistent=None, opening_source="outer_box"
    )
    if opening is None:
        shape, size = ("ellipse" if base.round else "box"), base.size
        center = [*base.center[:2], base.top]
        yaw = None if base.round else base.grip_yaw
    else:
        keys = {"shape", "size_m", "center_xyz", "yaw"}
        if (
            not isinstance(opening, dict)
            or set(opening) != keys
            or opening["shape"] not in ("box", "ellipse")
        ):
            raise ValueError(
                "opening requires shape (box or ellipse), size_m, center_xyz and yaw"
            )
        shape = opening["shape"]
        size = _vector(opening["size_m"], 3)
        center = _vector(opening["center_xyz"], 3)
        yaw = float(_vector([opening["yaw"]], 1)[0])
        if min(size) <= 0 or size[0] < size[1]:
            raise ValueError("Use positive inner length >= width, and positive depth")
        result.update(opening_source="caller")
    mouth = _frame(center, yaw)
    surface = _outline(size, shape == "ellipse", mouth)
    # Evaluate the proposed centered fit separately from the observed target pose.
    heading = None if t.round else (t.grip_yaw if yaw is None else yaw)
    proposal = _frame([*center[:2], center[2] - size[2] + t.size[2] / 2], heading)
    present = _frame(t.center, None if t.round else t.grip_yaw)
    horizontal = _margin(_outline(t.size, t.round, proposal, outer=True), surface)
    vertical = float(size[2] - t.size[2])
    fit = min(horizontal, vertical)
    inset = _margin(_outline(t.size, t.round, present, outer=True), surface)
    rim = float(center[2] - t.top)
    bottom = float(t.top - t.size[2] - (center[2] - size[2]))
    result.update(
        T_world_opening=mouth.tolist(),
        offset_reference_xyz_m=(invert(mouth) @ present)[:3, 3].tolist(),
        fit_margin_m=fit,
        opening_margin_m=horizontal,
        depth_margin_m=vertical,
        observed_side_margin_m=inset,
        rim_gap_m=rim,
        floor_gap_m=bottom,
        note="Upright constant-section model. Outer dimensions do not measure a cavity. "
        "Caller opening is a hypothesis, not verification of insertion or clearance.",
    )
    if weak:
        return dict(result, reason="uncertain_view_or_still_held")
    result["tolerance_m"] = tolerance
    if opening is None:
        return dict(result, reason="need_inner_opening")
    outer = _outline(
        base.size,
        base.round,
        _frame(base.center, None if base.round else base.grip_yaw),
    )
    if (
        _margin(surface, outer) < -tolerance
        or abs(center[2] - base.top) > tolerance
        or center[2] - size[2] < base.top - base.size[2] - tolerance
    ):
        return dict(result, reason="opening_conflicts_with_reference")
    if min(inset, rim, bottom) < -tolerance:
        result["contained_consistent"] = False
    elif min(inset, rim, bottom) > tolerance:
        result["contained_consistent"] = True
    if abs(fit) <= tolerance:
        return dict(result, reason="fit_within_uncertainty")
    if fit > tolerance:
        result.update(
            placement_center_xyz=proposal[:3, 3].tolist(), placement_yaw_deg=heading
        )
    return dict(result, status="estimated", fit_consistent=fit > tolerance)


def _half_extents(size, oriented):
    length, width, height = size
    if not oriented:
        # A square without a reliable short axis can still rotate its diagonal toward a wall.
        length = width = math.hypot(length, width)
    return np.array([width, length, height]) / 2


def carry_envelope(hand, goal, relative, size, *, oriented, error, table_z, obstacles):
    """Conservative AABBs for linear hand translation + shortest rotation.

    The chord between two rigid point positions can miss their arc by at most
    radius * (1 - cos(angle / 2)). Bound this separately on every subsegment.
    These are ideal Cartesian segments, not a certificate about the executed joints.
    """
    half = _half_extents(size, oriented)
    vertices = np.array(list(product((-1.0, 1.0), repeat=3))) * half
    corners = vertices @ relative[:3, :3].T + relative[:3, 3]
    radius = float(np.linalg.norm(corners, axis=1).max())
    angle = angle_between(hand[:3, :3], goal[:3, :3])
    travel = math.dist(hand[:3, 3], goal[:3, 3])
    count = min(
        128, max(1, math.ceil(travel / 0.015), math.ceil(angle / math.radians(5)))
    )
    pad = error + radius * (1.0 - math.cos(angle / (2 * count)))
    samples = []
    for t in np.linspace(0.0, 1.0, count + 1):
        rotation = slerp(hand[:3, :3], goal[:3, :3], t)
        samples.append(corners @ rotation.T + (1.0 - t) * hand[:3, 3] + t * goal[:3, 3])
    low, high = np.min(samples, axis=1), np.max(samples, axis=1)
    lower = np.minimum(low[:-1], low[1:]) - pad
    upper = np.maximum(high[:-1], high[1:]) + pad
    conflicts = []
    for identity, fit in obstacles.items():
        center = np.array(fit.center)
        half = _half_extents(fit.size, fit.yaw is not None)
        extent = np.abs(rot_z(math.radians(fit.yaw or 0.0))) @ half + fit.error
        # A negative value denotes a possible overlap; it is not a penetration depth.
        separation = np.maximum(
            lower - (center + extent), (center - extent) - upper
        ).max(axis=1)
        if separation.min() <= 0:
            conflicts.append(
                {
                    "instance_id": identity,
                    "first_segment": int(np.argmax(separation <= 0)),
                    "min_axis_gap_m": float(separation.min()),
                }
            )
    table_margin = float(lower[:, 2].min() - table_z)
    return {
        "status": "inspect_overlap"
        if conflicts or table_margin <= 0
        else "no_known_overlap",
        "min_xyz": lower.min(axis=0).tolist(),
        "max_xyz": upper.max(axis=0).tolist(),
        "goal_min_xyz": (low[-1] - error).tolist(),
        "goal_max_xyz": (high[-1] + error).tolist(),
        "min_table_margin_m": table_margin,
        "segments": count,
        "axis_known": oriented,
        "checked_ids": sorted(obstacles),
        "overlaps": conflicts,
        "scope": "Held box only. Ideal straight TCP path, rigid hold, current measured obstacles only. "
        "Check initial and intended support contact, unobserved space and other arm separately.",
    }
