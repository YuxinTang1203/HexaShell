"""Passive observations per native handle. Physical continuity requires independent evidence."""

from dataclasses import dataclass
from math import dist, isfinite


def appearance(reference, sample):
    """Compare channel quartiles only within the same camera."""
    overlap = set()
    for cam in reference.keys() & sample.keys():
        lo, hi = reference[cam]
        new_lo, new_hi = sample[cam]
        overlap.add(all(max(a, b) <= min(c, d) for a, b, c, d in zip(lo, new_lo, hi, new_hi)))
    if not overlap:
        return "unknown"
    if len(overlap) > 1:
        return "mixed"
    return "compatible" if True in overlap else "changed"


@dataclass
class Track:
    # References point into evidence, never to simulator objects or mutable Thing instances.
    anchor: dict | None = None
    first: dict | None = None
    conflict: bool = False
    visual: str = "unknown"
    repeat: bool = False
    reason: str | None = None
    last_position: dict | None = None

    def observe(self, e, current):
        self.repeat = False
        self.visual = "unknown"
        if e.get("stale") or not e.get("found"):
            self.reason = "stale" if e.get("stale") else "missing"
            return
        center = e.get("center")
        if not e.get("seq") or e.get("step") is None:
            self.reason = "unversioned"
            return
        if e.get("warning") or not center or len(center) != 3 or not all(map(isfinite, center)):
            self.reason = "weak"
            return
        uninterrupted = current and self.reason is None
        self.reason = None
        old = self.first
        if old is None or (old["seq"], old["step"]) != (e["seq"], e["step"]):
            self.first = e
            self.conflict = False
        else:
            errors = old.get("err_mm"), e.get("err_mm")
            if all(x is not None and isfinite(x) and x >= 0 for x in errors):
                self.conflict |= dist(old["center"], center) * 1000 > sum(errors)
                self.repeat = uninterrupted and not self.conflict
            elif dist(old["center"], center) > 0:
                self.reason = "unresolved"
                return
        if not self.conflict:
            self.last_position = {k: e[k] for k in ("seq", "step", "center")}
        elif self.last_position and self.last_position["seq"] == e["seq"]:
            self.last_position = None
        sample = e.get("rgb_iqr", {})
        if self.anchor:
            self.visual = appearance(self.anchor["rgb_iqr"], sample)
        elif sample and not self.conflict:
            self.anchor = e

    def report(self, current):
        reason = self.reason if current else self.reason or "expired"
        if current and self.conflict:
            reason = "position_conflict"
        return {
            "position": reason or "observed",
            "last_position": self.last_position,
            "appearance": self.visual if current else "unknown",
            "reference_seq": self.anchor["seq"] if self.anchor else None,
            "same_frame_repeat": current and self.repeat,
            "association": "appearance_only" if not reason and self.visual == "compatible" else "unknown",
        }
