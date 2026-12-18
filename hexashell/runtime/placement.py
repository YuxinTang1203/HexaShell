"""Offline geometry for two rectangular blocks. Never infer identity or stability."""

from math import cos, dist, hypot, isfinite, radians, sin


def _valid(m):
    return (
        m.get("found")
        and m.get("i")
        and m.get("step") is not None
        and all(
            isinstance(m.get(k), (list, tuple))
            and len(m[k]) == 3
            and all(isinstance(x, (int, float)) and isfinite(x) for x in m[k])
            for k in ("center", "size")
        )
        and min(m["size"]) > 0
    )


def _margin(obj, base, current, anchor):
    """Project the measured upper rectangle on both base axes. Yaw is the short axis."""
    angle = radians(base["yaw"])
    delta = radians(current["yaw"] - base["yaw"])
    dx, dy = (a - b for a, b in zip(current["center"][:2], anchor["center"][:2]))
    short_offset = abs(dx * cos(angle) + dy * sin(angle))
    long_offset = abs(dy * cos(angle) - dx * sin(angle))
    c, s = abs(cos(delta)), abs(sin(delta))
    length, width = obj["size"][:2]
    return min(
        (base["size"][0] - c * length - s * width) / 2 - long_offset,
        (base["size"][1] - s * length - c * width) / 2 - short_offset,
    )


def placement(before, after, *, tolerance_m=0.005):
    """Pairs are (object, base) in metres. Assume rigid blocks and correct matches.

    Evaluate horizontal fit separately from vertical consistency. True means
    consistent measurements only. Unknown never implies a need to repeat.
    """
    if not isfinite(tolerance_m) or tolerance_m < 0:
        raise ValueError("invalid tolerance")

    def result(reason, footprint=None, fit=None):
        return {"reason": reason, "footprint": footprint, "fit": fit}

    a, b = before
    x, y = after
    if not all(_valid(m) for m in (a, b, x, y)):
        return result("missing_measurement")
    if a["i"] == b["i"] or (a["i"], b["i"]) != (x["i"], y["i"]):
        return result("unmatched_handles")
    if not a["step"] == b["step"] < x["step"] == y["step"]:
        return result("stale_pair")
    if x["center"] == y["center"] and x["size"] == y["size"]:
        return result("duplicate_geometry")
    if any(m.get("warning") or len(set(m.get("views", ()))) < 2 for m in (a, b, x)):
        return result("weak_measurement")
    if any(str(m.get("on", "")).startswith("held") for m in (x, y)):
        return result("still_held")
    obj, base = a["size"], b["size"]
    if dist(b["center"][:2], y["center"][:2]) > min(base[:2]) * 0.25:
        return result("base_may_have_moved")
    # The covered base can appear narrower. Test its initial dimensions at
    # both measured centres, without selecting whichever gives a better fit.
    if all(isinstance(m.get("yaw"), (int, float)) and isfinite(m["yaw"]) for m in (b, x, y)):
        if abs(sin(radians(y["yaw"] - b["yaw"]))) > sin(radians(10)):
            return result("base_may_have_rotated")
        margins = [_margin(a, b, x, anchor) for anchor in (b, y)]
        inner, outer = min(margins), max(margins)
    else:
        distances = [dist(x["center"][:2], m["center"][:2]) for m in (b, y)]
        inner = min(base[:2]) / 2 - hypot(*obj[:2]) / 2 - max(distances)
        outer = hypot(*base[:2]) / 2 - min(obj[:2]) / 2 - min(distances)
    if outer < -tolerance_m:
        return result("outside_footprint", False, False)
    inside = True if inner >= tolerance_m else None
    dz = x["center"][2] - y["center"][2]
    if x.get("on") == "table" and dz < min(x["size"][2], base[2]) / 2:
        return result("table_level", inside, False)
    if not inside:
        return result("edge_uncertain")
    if dz <= tolerance_m or x.get("on") == "table":
        return result("height_conflict", inside)
    bottom = x["center"][2] - x["size"][2] / 2
    gaps = [bottom - (m["center"][2] + m["size"][2] / 2) for m in (b, y)]
    if max(abs(gap) for gap in gaps) > tolerance_m:
        return result("surface_conflict", inside)
    if y.get("warning") or len(set(y.get("views", ()))) < 2:
        return result("weak_base_height", inside)
    return result("geometry_consistent", inside, True)
