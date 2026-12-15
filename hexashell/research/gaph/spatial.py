"""Bounded worker-side geometry on user-selected world samples, in metres.

These are conditional fits and silhouette intersections. They neither register
a measured surface nor grant permission for any motion.
"""

import numpy as np

from . import estimates


def _vec(v):
    a = np.asarray(v, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("expected_finite_3_vector")
    return a


def _unit(v):
    a = _vec(v)
    scale = np.max(np.abs(a))
    if not scale:
        raise ValueError("expected_nonzero_direction")
    a = a / scale
    return a / np.linalg.norm(a)


def _axes(z, tangent=None):
    """Right-handed local-to-world basis. Do not silently rotate a given tangent."""
    z = _unit(z)
    x = np.eye(3)[np.argmin(np.abs(z))] if tangent is None else _unit(tangent)
    x = x - (x @ z) * z
    if np.linalg.norm(x) < 1e-8:
        raise ValueError("tangent_parallel_to_normal")
    x = _unit(x)
    return np.column_stack((x, np.cross(z, x), z))


def surface_frame(points, toward, tangent):
    fit = estimates.fit(points, plane=True)
    if fit["status"] != "OK":
        return {"status": "DEGENERATE", "reason": "no_unique_normal"}
    origin = fit["center"]
    z = fit["direction"]
    if toward is not None:
        dot = _unit(_vec(toward) - origin) @ z
        if abs(dot) < 1e-8:
            raise ValueError("orientation_point_in_plane")
        if dot < 0:
            z = -z
    return {
        "status": "OK",
        "origin": origin,
        "axes": _axes(z, tangent),
        "rms_m": fit["rms_m"],
    }


def _coordinates(points, frame):
    if frame is None:
        return points, np.eye(3), np.zeros(3)
    origin = _vec(frame["origin"])
    axes = np.asarray(frame["axes"], dtype=float)
    if (
        axes.shape != (3, 3)
        or not np.isfinite(axes).all()
        or not np.allclose(axes.T @ axes, np.eye(3), atol=1e-7, rtol=0)
        or np.linalg.det(axes) < 0
    ):
        raise ValueError("expected_right_handed_orthonormal_axes")
    return (points - origin) @ axes, axes, origin


def keypoints(points, frame):
    p = estimates.points_array(points)
    q, axes, origin = _coordinates(p, frame)
    low, high = q.min(axis=0), q.max(axis=0)
    return {
        "center": origin + axes @ ((low + high) / 2),
        "span_m": high - low,
        "low_m": low,
        "high_m": high,
        "centroid": p.mean(axis=0),
        "minima": p[q.argmin(axis=0)],
        "maxima": p[q.argmax(axis=0)],
    }


def relation(points, reference, frame):
    a, b = keypoints(points, frame), keypoints(reference, frame)
    delta = a["center"] - b["center"]
    overlap = np.minimum(a["high_m"], b["high_m"]) - np.maximum(a["low_m"], b["low_m"])
    margin = np.minimum(a["low_m"] - b["low_m"], b["high_m"] - a["high_m"])
    return {
        "delta_m": delta,
        "local_delta_m": delta if frame is None else delta @ np.asarray(frame["axes"]),
        "distance_m": float(np.linalg.norm(delta)),
        "overlap_m": overlap,
        "containment_margin_m": margin,
    }


def _radial_fit(p, axis, cylinder):
    """Least squares on centered, normalized transverse coordinates."""
    axes = _axes(axis)
    origin = p[0] + (p - p[0]).mean(axis=0)
    local = (p - origin) @ axes
    xy, h = local[:, :2], local[:, 2]
    scale = np.max(np.abs(xy))
    if not scale:
        return None
    uv = xy / scale
    design = np.column_stack((2 * uv, np.ones(len(uv))))
    coeff, _, rank, _ = np.linalg.lstsq(design, (uv * uv).sum(axis=1), rcond=1e-8)
    if rank < 3:
        return None
    offset = coeff[:2] * scale
    rays = xy - offset
    angles = np.sort(np.arctan2(rays[:, 1], rays[:, 0]))
    coverage = 2 * np.pi - np.max(np.diff(np.r_[angles, angles[0] + 2 * np.pi]))
    if coverage < np.deg2rad(30):
        return None
    radii = np.linalg.norm(rays, axis=1)
    radius = float(radii.mean())
    residual = radii - radius
    center = origin + axes[:, :2] @ offset
    if cylinder:
        center += axes[:, 2] * ((h.min() + h.max()) / 2)
    else:
        residual = np.hypot(residual, h)
    return {
        "status": "OK",
        "direction": axes[:, 2],
        "center": center,
        "radius_m": radius,
        "span_m": float(np.ptp(h)),
        "coverage_deg": float(np.rad2deg(coverage)),
        "rms_m": float(np.sqrt(np.mean(residual**2))),
    }


def fit_circle(points):
    p = estimates.points_array(points)
    plane = estimates.fit(p, plane=True)
    if plane["status"] == "OK":
        result = _radial_fit(p, plane["direction"], False)
        if result:
            return result
    return {"status": "DEGENERATE", "reason": "no_plane_or_insufficient_arc"}


def fit_cylinder(points, axis):
    p = estimates.points_array(points)
    # Short cylinders need not have their longest principal component along the axis.
    delta = p - p[0]
    _, s, basis = np.linalg.svd(delta - delta.mean(axis=0), full_matrices=False)
    if len(s) < 3 or s[2] <= s[0] * 1e-8:
        return {"status": "DEGENERATE", "reason": "no_volume"}
    fits = [_radial_fit(p, d, True) for d in (basis if axis is None else [_unit(axis)])]
    fits = sorted((f for f in fits if f), key=lambda f: f["rms_m"])
    if not fits:
        return {"status": "DEGENERATE", "reason": "insufficient_arc"}
    if len(fits) > 1 and np.isclose(fits[0]["rms_m"], fits[1]["rms_m"], atol=1e-9):
        return {"status": "DEGENERATE", "reason": "ambiguous_axis"}
    return fits[0]


def visual_hull(frames, project, low, high, spacing):
    """Conservative interpretation of unobserved boundaries, bounded allocation."""
    low, high = _vec(low), _vec(high)
    if (
        np.any(low >= high)
        or np.ndim(spacing)
        or not np.isfinite(float(spacing))
        or float(spacing) <= 0
    ):
        raise ValueError("expected_ordered_bounds_and_positive_spacing")
    with np.errstate(over="ignore"):
        shape = np.ceil((high - low) / float(spacing))
        if np.any(shape < 1) or np.prod(shape) > 262144:
            raise ValueError("grid_exceeds_262144_cells_increase_spacing")
    shape = tuple(shape.astype(int))
    step = (high - low) / shape
    # -1 unknown, 0 contradicted by a visible silhouette, 1 consistent with every view.
    votes = np.empty(int(np.prod(shape)), dtype=np.int8)
    for start in range(0, votes.size, 8192):
        chunk = votes[start : start + 8192]
        grid = np.column_stack(
            np.unravel_index(np.arange(start, start + len(chunk)), shape)
        )
        xyz = low + (grid + 0.5) * step
        chunk.fill(1)
        for frame in frames.values():
            row = project(frame, xyz)
            chunk[(chunk == 1) & ~row["valid"]] = -1
            chunk[row["reason"] == "outside_mask"] = 0
    votes = votes.reshape(shape)
    inside = votes == 1
    boundary = np.zeros(shape, dtype=bool)
    # Only a visible contradictory neighbour supports an edge. No artificial
    # caps at region boundaries, image borders or robot occlusions.
    for i in range(3):
        v, b = np.moveaxis(votes, i, 0), np.moveaxis(boundary, i, 0)
        b[:-1] |= v[1:] == 0
        b[1:] |= v[:-1] == 0
    points = low + (np.argwhere(inside) + 0.5) * step
    return {
        "status": "estimated" if len(points) else "unknown",
        "reason": None if len(points) else "no_consistent_cells",
        "grade": "CONDITIONAL_VISUAL_HULL",
        "shape": shape,
        "step_m": step,
        "points": points,
        "surface": points[boundary[inside]],
        "unknown_count": int((votes < 0).sum()),
        "clipped": any(np.take(inside, [0, -1], axis=i).any() for i in range(3)),
    }
