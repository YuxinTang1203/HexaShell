# Adapted from PyRUA-Lean for the HexaShell worker.
# Copyright 2026 PyRUA-Lean Contributors. Licensed under Apache-2.0.
"""Read-only NumPy estimates. Distances are metres. No evidence or pose registration."""

import numpy as np


def points_array(points):
    a = np.asarray(points, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or not len(a) or not np.isfinite(a).all():
        raise ValueError("expected_nonempty_finite_world_points")
    return a


def fit(points, *, plane):
    p = points_array(points)
    # Center relative to one sample to avoid a spurious axis for identical points.
    center = p[0] + (p - p[0]).mean(axis=0)
    delta = p - center
    _, s, v = np.linalg.svd(delta, full_matrices=False)
    s = np.pad(s, (0, 3 - len(s)))
    tolerance = s[0] * max(p.shape) * np.finfo(float).eps
    rank = int((s > tolerance).sum())
    gap = s[1] - s[2] if plane else s[0] - s[1]
    result = dict(
        center=center,
        rank=rank,
        singular_values_m=s,
        gap_m=float(gap),
        count=len(p),
        status="DEGENERATE",
        direction=None,
        residuals_m=None,
        rms_m=None,
    )
    if rank < (2 if plane else 1) or gap <= tolerance:
        return result
    axis = v[-1 if plane else 0]
    if axis[np.argmax(np.abs(axis))] < 0:
        axis = -axis
    residuals = np.abs(delta @ axis) if plane else np.linalg.norm(np.cross(delta, axis), axis=1)
    return dict(
        result,
        status="OK",
        direction=axis,
        residuals_m=residuals,
        rms_m=float(np.sqrt(np.mean(residuals**2))),
    )


def extent(points, direction):
    p = points_array(points)
    d = np.asarray(direction, dtype=float)
    if d.shape != (3,) or not np.isfinite(d).all() or not np.any(d):
        raise ValueError("expected_nonzero_finite_direction")
    d = d / np.max(np.abs(d))
    axis = d / np.linalg.norm(d)
    projections = p @ axis
    return dict(
        direction=axis,
        projections_m=projections,
        min_m=float(projections.min()),
        max_m=float(projections.max()),
        span_m=float(np.ptp(projections)),
    )


def slice_points(points, direction, low, high):
    if not 0 <= low <= high <= 1:
        raise ValueError("expected_ordered_quantiles_between_zero_and_one")
    p = points_array(points)
    proj = extent(p, direction)["projections_m"]
    a, b = np.quantile(proj, [low, high])
    indices = np.flatnonzero((proj >= a) & (proj <= b))
    return dict(indices=indices, points=p[indices], bounds_m=[float(a), float(b)])
