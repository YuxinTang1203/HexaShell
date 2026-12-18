"""Experimental dimension candidates from two independent, complementary fits."""

from math import dist, isfinite

from ..world import appearance


def eligible(event, track):
    if track.reason or track.conflict or track.visual in ("mixed", "changed"):
        return False
    views = set(event.get("views") or ())
    framing = event.get("framing") or {}
    size = event.get("size") or ()
    error = event.get("err_mm")
    if (
        len(views) < 2
        or event.get("round") is not False
        or event.get("retained_height")
        or (event.get("on") or "").startswith("held")
        or len(size) != 3
        or not all(isfinite(d) and d > 0 for d in size)
        or error is None
        or not isfinite(error)
        or error <= 0
    ):
        return False
    return all(
        cam in framing
        and framing[cam].get("edges") == []
        and framing[cam].get("from_vertical_deg") is not None
        for cam in views
    )


def combine(old, new):
    """Select raw dimensions, never feed a fused result into another pair."""
    if new["seq"] <= old["seq"] or new["step"] < old["step"]:
        return None
    if appearance(old.get("rgb_iqr", {}), new.get("rgb_iqr", {})) != "compatible":
        return None
    # Gross inconsistency screen only. Native pixel estimates aren't confidence intervals.
    scale = old["err_mm"] + new["err_mm"]
    if dist(old["center"], new["center"]) * 1000 > scale:
        return None
    if any(abs(a - b) * 500 > scale for a, b in zip(old["size"], new["size"])):
        return None
    # Compare the same camera across measurements, not head vs wrist in one frame.
    candidates = []
    for cam in sorted(set(old["views"]) & set(new["views"])):
        a, b = (e["framing"][cam]["from_vertical_deg"] for e in (old, new))
        if min(a, b) <= 20 and 40 <= max(a, b) <= 70:
            candidates.append((abs(a - b), cam, a < b))
    if not candidates:
        return None
    _, cam, old_is_top = max(candidates)
    top, side = (old, new) if old_is_top else (new, old)

    def source(e):
        return {
            "step": e["step"],
            "raw_size_m": list(e["size"]),
            "seq": e["seq"],
            "from_vertical_deg": e["framing"][cam]["from_vertical_deg"],
        }

    return {
        "size_m": [*top["size"][:2], side["size"][2]],
        "camera": cam,
        "footprint": source(top),
        "height": source(side),
        "identity_verified": False,
    }


class Geometry:
    """At most one raw reference and one output per native handle."""

    def __init__(self):
        self.previous = {}
        self.results = {}

    def observe(self, event, tracks):
        if event.get("dry_run"):
            return
        if event.get("dropped") or event["kind"] in ("gripper", "carry", "grip_shift"):
            self.previous.clear()
            self.results.clear()
            return
        if event["kind"] != "measure" or not event.get("id"):
            return
        key = str(event["id"])
        if not eligible(event, tracks[key]):
            self.previous.pop(key, None)
            self.results.pop(key, None)
            return
        old = self.previous.get(key)
        if old and old == event:
            return
        self.results.pop(key, None)
        if old:
            result = combine(old, event)
            if result:
                self.results[key] = result
        self.previous[key] = event
