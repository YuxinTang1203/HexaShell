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
    fields: dict | None = None

    def observe(self, e, current):
        self.repeat = False
        self.visual = "unknown"
        self.fields = None
        if e.get("stale") or not e.get("found"):
            self.reason = "stale" if e.get("stale") else "missing"
            return
        center = e.get("center")
        if not e.get("seq") or e.get("step") is None:
            self.reason = "unversioned"
            return
        self.fields = attributes(e)
        sample = e.get("rgb_iqr", {})
        if self.anchor:
            self.visual = appearance(self.anchor["rgb_iqr"], sample)
        if (
            e.get("warning")
            or len(e.get("views") or []) == 1
            or not center
            or len(center) != 3
            or not all(map(isfinite, center))
        ):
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
        if self.anchor is None and sample and not self.conflict:
            self.anchor = e

    def report(self, current):
        reason = self.reason if current else self.reason or "expired"
        if current and self.conflict:
            reason = "position_conflict"
        fields = self.fields.copy() if current and self.fields else {}
        if fields and reason in ("position_conflict", "unresolved"):
            fields.update(xy=reason, z=reason)
        return {
            "attributes": fields,
            "position": reason or "observed",
            "last_position": self.last_position,
            "appearance": self.visual if current else "unknown",
            "reference_seq": self.anchor["seq"] if self.anchor else None,
            "same_frame_repeat": current and self.repeat,
            "association": "appearance_only" if not reason and self.visual == "compatible" else "unknown",
        }


def attributes(e):
    """Sources of current estimates. A single-view fit projects using a height and a floor."""
    single = len(e.get("views") or []) == 1
    quality = "weak" if e.get("warning") else "observed"
    fit = "conditional" if single else quality
    height = fit
    if single:
        height = {True: "inherited", False: "estimated", None: "unknown"}[e.get("retained_height")]
    size = e.get("size") or ()
    center = e.get("center") or ()
    yaw = e.get("yaw")
    return {
        "xy": fit if len(center) >= 2 and all(map(isfinite, center[:2])) else "unknown",
        "z": fit if len(center) == 3 and isfinite(center[2]) else "unknown",
        "footprint": fit if len(size) >= 2 and all(isfinite(x) and x > 0 for x in size[:2]) else "unknown",
        "height": height if len(size) == 3 and isfinite(size[2]) and size[2] > 0 else "unknown",
        "yaw": fit if yaw is not None and isfinite(yaw) else "unknown",
        "rgb": "sampled" if e.get("rgb_iqr") else "unknown",
    }


def carry_history(previous, call):
    """Last grasp per arm. A link can weaken or end, never repair itself within a grasp."""
    result = {}
    for arm, hand in call["hands"].items():
        step = hand.get("caught_step")
        if step is None:
            continue
        events = [e for e in call["events"] if not e.get("dry_run") and e.get("arm") == arm]
        old = previous.get(arm)
        candidate = hand["candidate"]
        if old is None or old["caught_step"] != step:
            linked = candidate is not None and any(
                e["kind"] == "carry" and e.get("held") == [candidate] and e.get("pick") == candidate
                for e in events
            )
            old = {
                "caught_step": step,
                "handle": candidate if linked else None,
                "state": "linked" if linked else "ambiguous",
                "shifted": False,
            }
        if old["state"] in ("ended", "dropped"):
            result[arm] = old
            continue
        shifted = old["shifted"] or any(e["kind"] == "grip_shift" for e in events)
        state = old["state"]
        if any(e.get("dropped") for e in events):
            state = "dropped"
        elif any(
            e.get("dropped") and arm in e.get("arms", []) for e in call["events"] if not e.get("dry_run")
        ):
            state = "ambiguous"
        elif any(e["kind"] == "carry" and old["handle"] in e.get("set", []) for e in events):
            state = "ended" if state == "linked" else "ambiguous"
        elif candidate != old["handle"] or hand["holding"] is not True:
            state = "ambiguous"
        result[arm] = {**old, "state": state, "shifted": shifted}
    return result
