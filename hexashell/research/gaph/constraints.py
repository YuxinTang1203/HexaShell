"""Worker-only rigid tool paths and composable geometric residuals.

All poses are world-from-tool transforms. Local features are specified in that
tool frame. No perception, registration, driver calls or motion authorization.
"""

import math

import numpy as np

from ...motion.pose import angles_of
from .spatial import _axes, _unit, _vec


def _number(value, *, signed=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError("expected numeric scalar")
    value = float(value)
    if not math.isfinite(value) or not signed and value < 0:
        raise ValueError("expected finite scalar in range")
    return value


def _poses(value):
    a = np.asarray(value, dtype=float)
    if a.shape == (4, 4):
        a = a[None]
    if a.ndim != 3 or a.shape[1:] != (4, 4) or not 1 <= len(a) <= 256:
        raise ValueError("use one to 256 homogeneous 4x4 transforms")
    r = a[:, :3, :3]
    if (
        not np.isfinite(a).all()
        or not np.allclose(a[:, 3], [0, 0, 0, 1], rtol=0, atol=1e-8)
        or not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), rtol=0, atol=1e-7)
        or np.any(np.linalg.det(r) <= 0)
    ):
        raise ValueError("expected finite right-handed rigid poses")
    return a


def _sample_indices(when, count):
    if when == "all":
        return np.arange(count)
    if when == "start":
        return np.array([0])
    if when == "end":
        return np.array([count - 1])
    if type(when) is int and 0 <= when < count:
        return np.array([when])
    raise ValueError("when must be all, start, end or a valid sample index")


def _features(a, local):
    points = np.asarray(local, dtype=float)
    if points.shape == (3,):
        points = points[None]
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not 1 <= len(points) <= 128
        or not np.isfinite(points).all()
    ):
        raise ValueError("local must be one to 128 finite tool-frame points")
    world = a[:, None, :3, 3] + points @ a[:, :3, :3].transpose(0, 2, 1)
    return world, points


def _clearance(xyz, center, a, local):
    # World origin moves linearly between poses. Bound the local point's arc
    # deviation from its chord for shortest-axis interpolation.
    d = xyz - center
    dist = np.linalg.norm(d, axis=-1)
    if len(d) > 1:
        segment = np.diff(d, axis=0)
        length2 = np.sum(segment**2, axis=-1)
        u = np.divide(
            -np.sum(d[:-1] * segment, axis=-1),
            length2,
            out=np.zeros_like(length2),
            where=length2 > 0,
        )
        chord = d[:-1] + np.clip(u, 0.0, 1.0)[..., None] * segment
        r = a[:, :3, :3]
        cos = (np.sum(r[1:] * r[:-1], axis=(1, 2)) - 1.0) / 2
        sag = (1.0 - np.sqrt(np.clip((1 + cos) / 2, 0.0, 1.0)))[
            :, None
        ] * np.linalg.norm(local, axis=1)
        dist[1:] = np.minimum(dist[1:], np.linalg.norm(chord, axis=-1) - sag)
    return dist


def _margins(a, rule, error_m, error_deg):
    """Return nominal and uncertainty-adjusted signed slack for each feature and pose."""
    kind = rule.pop("kind")
    if kind == "axis":
        axis = _unit(rule.pop("axis"))
        world = a[:, :3, :3] @ _unit(rule.pop("local_axis", [1, 0, 0]))
        cos = world @ axis
        directed = rule.pop("directed", True)
        if type(directed) is not bool:
            raise ValueError("directed must be a boolean")
        angle = np.rad2deg(np.arccos(np.clip(cos if directed else abs(cos), -1.0, 1.0)))
        slack = _number(rule.pop("tolerance_deg")) - angle[:, None]
        return slack, slack - error_deg, "deg"

    if kind == "contain" and "local" not in rule:
        raise ValueError("contain requires local object vertices")
    points, local = _features(a, rule.pop("local", [0, 0, 0]))
    uncertainty = error_m + 2 * np.linalg.norm(local, axis=1) * math.sin(
        math.radians(error_deg) / 2
    )
    if kind in ("point", "line", "plane", "contact", "gap"):
        delta = points - _vec(rule.pop("point"))
        if kind == "gap":
            signed = delta @ _unit(rule.pop("normal"))
            minimum = _number(rule.pop("min_m"), signed=True)
            slack = signed - minimum
            if "max_m" in rule:
                maximum = _number(rule.pop("max_m"), signed=True)
                if maximum < minimum:
                    raise ValueError("max_m below min_m")
                slack = np.minimum(slack, maximum - signed)
        else:
            if kind == "point":
                distance = np.linalg.norm(delta, axis=-1)
            elif kind == "line":
                distance = np.linalg.norm(
                    np.cross(delta, _unit(rule.pop("axis"))), axis=-1
                )
            else:
                distance = abs(delta @ _unit(rule.pop("normal")))
                if kind == "contact":
                    # Also require the sample to lie within the finite contact patch.
                    radius = _number(rule.pop("radius_m"))
                    radial = np.sqrt(
                        np.maximum(0.0, np.sum(delta**2, axis=-1) - distance**2)
                    )
            slack = _number(rule.pop("tolerance_m")) - distance
            if kind == "contact":
                slack = np.minimum(slack, radius - radial)
    elif kind in ("region", "contain"):
        half = _vec(rule.pop("half_size_m"))
        if min(half) <= 0:
            raise ValueError("expected positive half sizes")
        pose = _poses(rule.pop("frame"))
        if len(pose) != 1:
            raise ValueError("use one region frame")
        coordinates = (points - pose[0, :3, 3]) @ pose[0, :3, :3]
        slack = (half - abs(coordinates)).min(axis=-1) - _number(
            rule.pop("margin_m", 0.0)
        )
    elif kind == "clearance":
        dist = _clearance(points, _vec(rule.pop("center")), a, local)
        slack = (
            dist - _number(rule.pop("radius_m")) - _number(rule.pop("margin_m", 0.0))
        )
    else:
        raise ValueError(f"unknown constraint kind {kind!r}")
    return slack, slack - uncertainty, "m"


def check_constraints(poses, constraints, *, error_m=0.0, error_deg=0.0):
    """Conjunction of geometric tests. Return each worst sample, feature and signed margin."""
    a = _poses(poses)
    error_m, error_deg = _number(error_m), _number(error_deg)
    if error_deg > 180.0:
        raise ValueError("error_deg must not exceed 180")
    if not isinstance(constraints, (tuple, list)) or len(constraints) > 64:
        raise ValueError("use a list of at most 64 constraint dictionaries")
    checks = []
    for index, spec in enumerate(constraints):
        if not isinstance(spec, dict):
            raise TypeError("expected a constraint dictionary")
        rule = spec.copy()
        rows = _sample_indices(rule.pop("when", "all"), len(a))
        try:
            nominal, margin, unit = _margins(a[rows], rule, error_m, error_deg)
        except KeyError as exc:
            raise ValueError(f"constraint {index} missing {exc.args[0]}") from None
        if rule:
            raise ValueError(f"constraint {index} has unexpected fields {list(rule)}")
        if not np.isfinite(margin).all():
            raise ValueError("nonfinite geometric margin")
        row, feature = np.unravel_index(np.argmin(margin), margin.shape)
        # Numerical tolerance only. A nominal miss is distinct from a lost error allowance.
        eps = 1e-10 if unit == "m" else 1e-6
        status = "satisfied"
        if nominal.min() < -eps:
            status = "needs_revision"
            row, feature = np.unravel_index(np.argmin(nominal), nominal.shape)
        elif margin.min() < -eps:
            status = "needs_observation"
        checks.append(
            {
                "index": index,
                "kind": spec["kind"],
                "status": status,
                "unit": unit,
                "sample": int(rows[row]),
                "feature": int(feature),
                "nominal_margin": float(nominal[row, feature]),
                "margin": float(margin[row, feature]),
            }
        )
    states = {check["status"] for check in checks}
    status = next(
        (
            state
            for state in ("needs_revision", "needs_observation", "satisfied")
            if state in states
        ),
        "unchecked",
    )
    return {
        "status": status,
        "checks": checks,
        "samples": len(a),
        "scope": "Conditional geometry of supplied features. No physical contact, motion or task verification.",
    }


def operation_path(
    operation,
    origin,
    axis,
    *,
    distance_m=None,
    angle_deg=None,
    approach_m=0.0,
    tangent=None,
    T_hand_tool=None,
    steps=8,
    constraints=(),
    error_m=0.0,
    error_deg=0.0,
):
    """Sample a straight tool stroke or an arc about a stationary spout.

    Tool +X points along axis except during pour, when +Y is the hinge axis.
    T_hand_tool maps tool-frame points to the native hand frame.
    """
    if operation not in ("insert", "push", "pull", "pour", "tool"):
        raise ValueError("expected insert, push, pull, pour or tool")
    if type(steps) is not int or not 1 <= steps <= 128:
        raise ValueError("steps must be 1 to 128")
    origin, axis = _vec(origin), _unit(axis)
    approach = _number(approach_m)
    time = np.linspace(0.0, 1.0, steps + 1)
    if operation == "pour":
        if distance_m is not None or approach or angle_deg is None:
            raise ValueError("pour needs angle_deg only, without approach or distance")
        angle = _number(angle_deg, signed=True)
        if not 0 < abs(angle) <= 360.0 or abs(angle) >= 180 * steps:
            raise ValueError(
                "use a nonzero turn up to 360 degrees, less than 180 per step"
            )
        # +X starts along the tangent, +Y is the rotation axis and +Z follows the right-hand rule.
        basis = _axes(axis, tangent)[:, [0, 2, 1]]
        basis[:, 2] *= -1
        c, s = np.cos(np.deg2rad(time * angle)), np.sin(np.deg2rad(time * angle))
        orientation = np.tile(np.eye(3), (len(time), 1, 1))
        orientation[:, 0, 0] = orientation[:, 2, 2] = c
        orientation[:, 0, 2], orientation[:, 2, 0] = s, -s
        rotations = basis @ orientation
        points = np.broadcast_to(origin, (len(time), 3))
    else:
        if angle_deg is not None or distance_m is None:
            raise ValueError("linear strokes require distance_m only")
        distance = _number(distance_m)
        if not distance and operation != "tool":
            raise ValueError("use a positive stroke distance")
        if operation == "pull":
            distance = -distance
        offsets = time * distance
        if approach:
            offsets = np.r_[-approach, offsets]
        points = origin + offsets[:, None] * axis
        rotations = _axes(axis, tangent)[:, [2, 0, 1]]
    tool = np.tile(np.eye(4), (len(points), 1, 1))
    tool[:, :3, :3], tool[:, :3, 3] = rotations, points
    relative = _poses(np.eye(4) if T_hand_tool is None else T_hand_tool)
    if len(relative) != 1:
        raise ValueError("use one T_hand_tool")
    inverse = np.eye(4)
    inverse[:3, :3] = relative[0, :3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ relative[0, :3, 3]
    hand = tool @ inverse
    if not np.isfinite(hand).all():
        raise ValueError("nonfinite hand pose")
    waypoints = []
    for pose in hand:
        pitch, yaw, roll = angles_of(pose[:3, :3])
        waypoints.append(
            {
                "xyz": pose[:3, 3].tolist(),
                "pitch": pitch,
                "yaw": yaw,
                "roll": roll,
                "path": "line",
            }
        )
    check = check_constraints(tool, constraints, error_m=error_m, error_deg=error_deg)
    return {
        "status": check["status"],
        "operation": operation,
        "tool_poses": tool.tolist(),
        "hand_poses": hand.tolist(),
        "waypoints": waypoints,
        "validation": check,
        "contact_index": int(bool(approach)),
        "scope": "Geometric samples only. Preview actual hand trajectories and check clearance before motion.",
    }
