"""Functional feature hypotheses, never semantic labels or execution permits."""

import numpy as np

from . import estimates, spatial


def _unknown(reason):
    return {"status": "unknown", "reason": reason}


def tool_ends(points, axis, fraction):
    """Use length fractions rather than sample counts to tolerate nonuniform sampling."""
    p = estimates.points_array(points)
    if not 0 < fraction < 0.5:
        raise ValueError("expected_fraction_between_zero_and_one_half")
    if axis is None:
        fit = estimates.fit(p, plane=False)
        if (
            fit["status"] != "OK"
            or fit["singular_values_m"][0] < 1.1 * fit["singular_values_m"][1]
        ):
            return _unknown("ambiguous_long_axis")
        axis = fit["direction"]
    axes = spatial._axes(axis)
    along = p @ axes[:, 2]
    length = float(np.ptp(along))
    if length <= 1e-9:
        return _unknown("no_axial_extent")
    ends = []
    for sign in (-1, 1):
        outward = along * sign
        indices = np.flatnonzero(outward.max() - outward <= length * fraction)
        part = p[indices]
        ends.append(
            {
                "indices": indices,
                "center": part.mean(axis=0),
                "tip": p[outward.argmax()].copy(),
                "direction": sign * axes[:, 2],
                "transverse_span_m": np.ptp(part @ axes[:, :2], axis=0),
            }
        )
    return {
        "status": "estimated",
        "axis": axes[:, 2],
        "length_m": length,
        "ends": ends,
        "grade": "CONDITIONAL_EXTREMA",
    }


def motion_axis(track, error_m):
    """Compare line and circle fits of the same tracked world landmark."""
    p = estimates.points_array(track)
    if not np.isfinite(error_m) or error_m <= 0:
        raise ValueError("expected_positive_position_error_m")
    if len(p) < 4 or np.linalg.norm(np.ptp(p, axis=0)) < 6 * error_m:
        return _unknown("insufficient_motion")
    # Duplicate readings do not create independent constraints.
    sampled = [p[0]]
    for q in p[1:]:
        if np.linalg.norm(q - sampled, axis=1).min() > 2 * error_m:
            sampled.append(q)
            if len(sampled) == 4:
                break
    if len(sampled) < 4:
        return _unknown("insufficient_distinct_positions")
    line = estimates.fit(p, plane=False)
    if line["status"] == "OK" and line["residuals_m"].max() <= error_m:
        axis = line["direction"]
        along = (p - line["center"]) @ axis
        if along[-1] < along[0]:
            axis, along = -axis, -along
        return {
            "status": "estimated",
            "kind": "translation",
            "direction": axis,
            "origin": line["center"],
            "span_m": float(np.ptp(along)),
            "travel_m": float(along[-1] - along[0]),
            "rms_m": line["rms_m"],
        }
    ring = spatial.fit_circle(p)
    if ring["status"] != "OK":
        return _unknown("no_supported_axis")
    axis, origin, radius = ring["direction"], ring["center"], ring["radius_m"]
    xyz = (p - origin) @ spatial._axes(axis)
    angle = np.unwrap(np.arctan2(xyz[:, 1], xyz[:, 0]))
    residual = np.hypot(xyz[:, 2], np.linalg.norm(xyz[:, :2], axis=1) - radius)
    if residual.max() > error_m or radius <= 3 * error_m:
        return _unknown("inconsistent_rotation")
    return {
        "status": "estimated",
        "kind": "rotation",
        "origin": origin,
        "direction": axis,
        "radius_m": radius,
        "travel_deg": float(np.rad2deg(angle[-1] - angle[0])),
        "coverage_deg": ring["coverage_deg"],
        "rms_m": ring["rms_m"],
    }


def _columns(frames, project, world, shape):
    # A visible contradiction excludes an object voxel. Require two visible
    # cameras for every level, and distinguish the doubly excluded core from
    # the parallax-dependent silhouette fringe.
    top = np.full(shape[:2], -1, dtype=int)
    clear = np.ones(shape[:2], bool)
    core = clear.copy()
    ij = np.indices(shape[:2]).reshape(2, -1).T
    for k in range(shape[2]):
        xyz = world(ij, k)
        valid = np.ones(len(xyz), bool)
        misses = np.zeros(len(xyz), int)
        visible = np.zeros(len(xyz), int)
        for frame in frames.values():
            row = project(frame, xyz)
            valid &= row["valid"]
            outside = row["reason"] == "outside_mask"
            misses += outside
            visible += row["valid"] | outside
        top[valid.reshape(top.shape)] = k
        clear &= ((misses >= 1) & (visible >= 2)).reshape(top.shape)
        core &= (misses >= 2).reshape(top.shape)
    return top, clear, core


def _components(mask, unknown):
    """Reject truncated components and any neighbouring unresolved cell."""
    import cv2

    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype("uint8"), connectivity=8
    )
    blocked = cv2.dilate(unknown.astype("uint8"), np.ones((3, 3), "uint8")).astype(bool)
    blocked[[0, -1], :] = blocked[:, [0, -1]] = True
    veto = set(np.unique(labels[blocked]))
    for i in np.argsort(-stats[1:, 4])[:32] + 1:
        if stats[i, 4] < 4:
            break
        if i not in veto:
            yield labels == i


def features(frames, project, low, high, spacing, axis, points, error_m):
    """Examine a rotated local box either by projection or measured surface relief."""
    import cv2

    low, high = spatial._vec(low), spatial._vec(high)
    if (
        np.any(low >= high)
        or not np.isfinite(spacing)
        or spacing <= 0
        or not np.isfinite(error_m)
        or error_m < 0
    ):
        raise ValueError(
            "expected_ordered_bounds_positive_spacing_and_nonnegative_error"
        )
    axes = spatial._axes(axis)
    with np.errstate(over="ignore"):
        dims = np.ceil((high - low) / spacing)
        if (
            min(dims[:2]) < 3
            or dims[2] < 1
            or max(dims) > 256
            or np.prod(dims) > 262144
        ):
            raise ValueError("expected_3_to_256_grid_width_and_at_most_262144_cells")
    shape = tuple(dims.astype(int))
    step = (high - low) / dims
    origin = (low + high) / 2 - axes @ ((high - low) / 2)

    def world(ij, k):
        xy = (np.asarray(ij) + 0.5) * step[:2]
        return origin + xy @ axes[:, :2].T + ((k + 0.5) * step[2]) * axes[:, 2]

    rows = []
    z = (shape[2] - 1) / 2

    def describe(mask, kind):
        locations = np.argwhere(mask)
        world_points = world(locations, z)
        # Incentre is on the feature even for concave components.
        distance = cv2.distanceTransform(
            mask.astype("uint8"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        ij = np.asarray(np.unravel_index(distance.argmax(), distance.shape))
        fit = estimates.fit(world_points, plane=False)
        length, width = cv2.minAreaRect((locations * step[:2]).astype("float32"))[1]
        length, width = (
            max(length, width) + min(step[:2]),
            min(length, width) + min(step[:2]),
        )
        return {
            "kind": kind,
            "center": world_points.mean(axis=0),
            "axis": axes[:, 2],
            "major_direction": fit["direction"] if length > 1.1 * width else None,
            "length_m": float(length),
            "width_m": float(width),
            "cells": len(locations),
            "interior_xyz": world(ij, z),
            "inscribed_radius_m": max(
                0.0, float((distance.max() - 0.5) * min(step[:2]) - error_m)
            ),
        }

    if points is not None:
        # Highest returned point in each observed column. No interpolation into gaps.
        xyz = (estimates.points_array(points) - origin) @ axes
        xyz = xyz[((xyz >= 0) & (xyz < high - low)).all(axis=1)]
        if not len(xyz):
            return _unknown("no_surface_samples_in_box")
        height = np.full(shape[:2], -np.inf)
        ij = np.floor(xyz[:, :2] / step[:2]).astype(int)
        ij = np.minimum(ij, np.asarray(shape[:2]) - 1)
        np.maximum.at(height, tuple(ij.T), xyz[:, 2])
        unknown = ~np.isfinite(height)
        base = np.median(height[~unknown])
        z = base / step[2] - 0.5
        for sign, kind in [(-1, "recess"), (1, "protrusion")]:
            relief = sign * (height - base)
            for mask in _components(
                (relief > max(2 * error_m, step[2])) & ~unknown, unknown
            ):
                rim = (
                    cv2.dilate(mask.astype("uint8"), np.ones((3, 3), "uint8")).astype(
                        bool
                    )
                    & ~mask
                )
                contrast = np.median(relief[mask]) - np.median(relief[rim])
                if contrast <= 2 * error_m:
                    continue
                row = describe(mask, kind)
                row["relief_m"] = float(contrast)
                patch = xyz[mask[tuple(ij.T)]]
                offset = (row["interior_xyz"] - origin) @ axes[:, :2]
                nearest = np.linalg.norm(patch[:, :2] - offset, axis=1).argmin()
                row["sample_surface_xyz"] = origin + axes @ patch[nearest]
                if sign < 0 and row["length_m"] >= 2 * row["width_m"]:
                    row["kind"] = "groove"
                rows.append(row)
        grade = "SAMPLED_SURFACE_RELIEF"
    else:
        top, clear, core = _columns(frames, project, world, shape)
        hits = top >= 0
        unknown = ~(hits | clear)
        if not hits.any():
            return _unknown("no_supported_silhouette")
        center = np.argwhere(hits).mean(axis=0)
        filled = hits.copy()
        for hole in _components(clear, unknown):
            filled |= hole
            supported = hole & core
            if supported.sum() < 4:
                continue
            row = describe(supported, "hole")
            rim = (
                cv2.dilate(hole.astype("uint8"), np.ones((3, 3), "uint8")).astype(bool)
                & hits
            )
            if not rim.any():
                continue
            rim_indices = top[rim]
            rim_position = row["interior_xyz"] + axes[:, 2] * step[2] * (
                np.median(rim_indices) + 0.5 - z
            )
            rows.append(row)
            rows.append(
                {
                    **row,
                    "kind": "entrance",
                    "center": rim_position,
                    "axis": -axes[:, 2],
                    "rim_clipped": bool(np.any(rim_indices == shape[2] - 1)),
                    "rim_span_m": float(np.ptp(rim_indices) * step[2]),
                }
            )
            # A lateral loop leaves a narrow bridge between opening and exterior.
            offset = np.argwhere(hole).mean(axis=0) - center
            if np.linalg.norm(offset * step[:2]) < row["width_m"]:
                continue
            dim = int(np.argmax(abs(offset * step[:2])))
            sign = 1 if offset[dim] > 0 else -1

            def orient(v, dim=dim, sign=sign):
                return np.moveaxis(v, dim, 0)[::sign]

            bridge = np.zeros_like(hole)
            for j in np.flatnonzero(orient(hole).any(axis=0)):
                start = np.flatnonzero(orient(hole)[:, j])[-1] + 1
                edge = np.flatnonzero(~orient(hits)[start:, j])
                if len(edge) and edge[0] and orient(clear)[start + edge[0], j]:
                    orient(bridge)[start : start + edge[0], j] = True
            for mask in _components(bridge, unknown):
                handle = describe(mask, "handle")
                if (
                    handle["length_m"] >= 1.5 * handle["width_m"]
                    and handle["width_m"] <= row["width_m"]
                ):
                    handle["opening_xyz"] = row["interior_xyz"]
                    rows.append(handle)
        # Remove the broad body and inspect narrow, attached extensions.
        radius = min(
            24,
            int(
                cv2.distanceTransform(filled.astype("uint8"), cv2.DIST_L2, 5).max()
                * 0.5
            ),
        )
        if radius >= 2:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
            body = cv2.morphologyEx(
                filled.astype("uint8"), cv2.MORPH_OPEN, kernel
            ).astype(bool)
            edge = cv2.dilate(body.astype("uint8"), np.ones((3, 3), "uint8")).astype(
                bool
            )
            for mask in _components(hits & ~body, unknown):
                if not (mask & edge).any():
                    continue
                row = describe(mask, "protrusion")
                if row["length_m"] >= 2 * row["width_m"] and row[
                    "length_m"
                ] >= radius * min(step[:2]):
                    rows.append(row)
        grade = "CONDITIONAL_SILHOUETTE"
    return {
        "status": "estimated" if rows else "unknown",
        "reason": None if rows else "no_supported_feature",
        "grade": grade,
        "unknown_columns": int(unknown.sum()),
        "shape": shape,
        "step_m": step,
        "candidates": rows,
    }
