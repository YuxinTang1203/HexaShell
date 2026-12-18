# Adapted from HexaShell research/gaph/placement.py (Apache-2.0). See NOTICE.
import math

import cv2
import numpy as np

from ...geometry import homogeneous, rot_z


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


def _margin(points, support):
    """Smallest signed inset of any vertex. Positive means fully within the convex footprint."""
    contour = support.astype(np.float32)
    return min(
        cv2.pointPolygonTest(contour, tuple(map(float, p)), True) for p in points
    )


def margin(obj, base, current, anchor):
    """Allow a rigid object's dimensions and measured pose to come from different frames."""

    def polygon(shape, pose, outer):
        rounded = bool(shape.get("round"))
        return _outline(
            shape["size"],
            rounded,
            _frame(pose["center"], None if rounded else pose["yaw"]),
            outer=outer,
        )

    return _margin(polygon(obj, current, True), polygon(base, anchor, False))


def measure(x, y):
    for m in (x, y):
        size = m.get("size")
        if (
            not size
            or len(size) != 3
            or not all(v is not None and math.isfinite(v) and v > 0 for v in size)
        ):
            return {}
        if not m.get("round") and (m.get("yaw") is None or not math.isfinite(m["yaw"])):
            return {}
    return {
        "inset_mm": round(1000 * margin(x, y, x, y), 2),
        "shape_source": "measured"
        if all(m.get("round") is not None for m in (x, y))
        else "box approximation",
    }


def grasp(item, arm):
    """Adapted from research/gaph/__init__.py, _geometry and fast_plan."""
    from ...motion.ik import lowest_z
    from ...motion.pose import rotation_of
    from ...world import TABLE_Z, finger_gap

    x, y, z = item["center"]
    yaw = item.get("yaw")
    if yaw is None:
        if not item.get("round"):
            return {"status": "unknown yaw"}
        yaw = 0.0
    top = item.get("top")
    if top is None:
        top = z + item["size"][2] / 2
    support = max(TABLE_Z, item.get("on_z") or TABLE_Z)
    if not all(map(math.isfinite, (yaw, top, support))) or top <= support:
        return {"status": "insufficient height"}
    floor = max(support + 0.015, lowest_z(rotation_of(90.0, yaw, 0.0)))
    contact = max(top - 0.020, floor)
    if contact >= top:
        return {"status": "no contact height"}
    width = item["size"][1]
    if width >= finger_gap(1.0, False):
        return {"status": "wider than open jaws", "width_m": width}
    params = {
        "arm": arm or ("left" if x < 0 else "right"),
        "pitch": 90.0,
        "yaw": yaw,
        "grip": "open",
    }
    return {
        "status": "candidate",
        "width_m": width,
        "pregrasp": {**params, "xyz": [x, y, top + 0.090]},
        "contact": {**params, "xyz": [x, y, contact], "path": "line"},
    }


def _extent(m):
    # research/gaph/placement.py _half_extents and carry_envelope, fixed orientation.
    length, width, height = m["size"]
    yaw = m.get("yaw")
    if m.get("round"):
        length = width = max(length, width)
        yaw = 0
    elif yaw is None:
        length = width = math.hypot(length, width)
        yaw = 0
    error = (m.get("err_mm") or 0) / 1000
    return np.abs(rot_z(math.radians(yaw))) @ (
        np.array([width, length, height]) / 2
    ) + max(0, error)


def clearance(item, start, goal, obstacles):
    """GAPH carry_envelope specialized to straight translation without rotation."""
    from ...world import TABLE_Z

    count = min(128, max(1, math.ceil(math.dist(start, goal) / 0.015)))
    centers = np.linspace(start, goal, count + 1)
    half = _extent(item)
    lower = np.minimum(centers[:-1], centers[1:]) - half
    upper = np.maximum(centers[:-1], centers[1:]) + half
    gaps = {"table": float(lower[:, 2].min() - TABLE_Z)}
    for key, fit in obstacles.items():
        center = np.array(fit["center"])
        extent = _extent(fit)
        sep = np.maximum(lower - (center + extent), (center - extent) - upper).max(
            axis=1
        )
        gaps[key] = float(sep.min())
    minimum = min(gaps.values())
    return {
        "status": "inspect overlap" if minimum <= 0 else "no known overlap",
        "gap_mm": round(minimum * 1000, 3),
        "by_id_mm": {key: round(gap * 1000, 3) for key, gap in gaps.items()},
        "scope": "Fixed-orientation object box, table and listed objects only. Axis gaps, not arm or finger clearance.",
    }


def overflight(item, bottom_z, tcp_z, obstacles):
    """TCP height at zero vertical gap with each box, for fixed orientation."""
    drop = tcp_z - bottom_z + (item.get("err_mm") or 0) / 1000
    return {
        k: round(float(box["center"][2] + _extent(box)[2] + drop), 4)
        for k, box in obstacles.items()
    }


def carry_route(item, start, tcp, goal, obstacles, margin):
    """Compare direct travel with a lift across only the intersected boxes."""
    def gap(a, b):
        return clearance(item, start + (a - tcp), start + (b - tcp), obstacles)

    direct = gap(tcp, goal)
    result = {"direct_mm": direct["gap_mm"], "via": [], "gap_mm": direct["gap_mm"]}
    hits = {k: box for k, box in obstacles.items() if direct["by_id_mm"][k] <= 0}
    if not hits:
        return result
    bottom = start[2] - _extent(item)[2] + (item.get("err_mm") or 0) / 1000
    limits = overflight(item, bottom, tcp[2], hits)
    z = max(tcp[2], goal[2], max(limits.values()) + margin)
    a, b = (np.array([*p[:2], z]) for p in (tcp, goal))
    crossing = gap(a, b)
    if crossing["gap_mm"] <= 0:
        return result
    # Vertical legs only leave/approach the endpoints. Keep any estimated
    # endpoint overlap visible and reject new overlaps on either leg.
    minimum = crossing["gap_mm"]
    for point, high in ((tcp, a), (goal, b)):
        leg = gap(point, high)
        endpoint = gap(point, point)["by_id_mm"]
        if any(v < min(0, endpoint[k]) for k, v in leg["by_id_mm"].items()):
            return result
        minimum = min(minimum, leg["gap_mm"])
    if minimum > direct["gap_mm"]:
        via = [q.tolist() for p, q in ((tcp, a), (goal, b)) if p[2] < z]
        result.update(via=via, gap_mm=minimum, crossing_mm=crossing["gap_mm"])
    return result
