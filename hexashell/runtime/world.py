"""Passive observations per native handle. Physical continuity requires independent evidence."""

from dataclasses import dataclass, field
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
    frame: tuple | None = None
    readings: set = field(default_factory=set)
    prior_position: dict | None = None
    conflict: bool = False
    visual: str = "unknown"
    repeat: bool = False
    reason: str | None = None
    last_position: dict | None = None
    fields: dict | None = None

    review: dict | None = None

    def observe(self, e, current, *, openvl=False):
        self.review = None
        self.repeat = False
        self.visual = "unknown"
        self.fields = None
        if e.get("stale") or not e.get("found"):
            self.reason = "stale" if e.get("found") else "missing"
            return
        center = e.get("center")
        if e.get("seq") is None or e.get("step") is None:
            self.reason = "unversioned"
            return
        frame = e["seq"], e["step"]
        if frame != self.frame:
            self.frame = frame
            self.readings.clear()
            self.conflict = False
            self.prior_position = self.last_position
        self.fields = attributes(e)
        sample = e.get("rgb_iqr", {})
        live = e.get("visual_sample")
        if "identity_review" in e:
            self.review = e["identity_review"]
            if self.review:
                self.visual = {"consistent":"compatible","conflict":"changed"}.get(self.review["status"],"unknown")
            if e["visual_reference"] is not None and (not self.anchor or self.anchor["seq"]!=e["visual_reference"]):
                self.anchor = {"seq":e["visual_reference"],"step":e["step"],"rgb_iqr":{}}
        elif live and self.anchor and self.anchor.get("visual_sample") and live.seq != self.anchor["seq"]:
            from .research.openvl import compare
            self.review = compare(self.anchor["visual_sample"], live)
            self.visual = {"consistent": "compatible", "conflict": "changed"}.get(self.review["status"], "unknown")
            yaw, previous = e.get("yaw"), self.anchor.get("yaw")
            if yaw is not None and previous is not None and not (e.get("round") or self.anchor.get("round")):
                self.review["yaw_delta_deg"] = round((yaw - previous + 90) % 180 - 90, 2)
        elif self.anchor and not live:
            self.visual = appearance(self.anchor["rgb_iqr"], sample)
        if self.anchor and openvl and sample:
            from .research.openvl import review
            self.review = review(self.anchor, e)
        if (
            e.get("warning")
            or len(set(e.get("views") or [])) == 1
            or not center
            or len(center) != 3
            or not all(map(isfinite, center))
        ):
            self.reason = "weak"
            return
        uninterrupted = current and self.reason is None
        self.reason = None
        # Compare distinct fits within this frame. Agreement with a central
        # first reading does not imply agreement between the two extremes.
        error = e.get("err_mm")
        if error is not None and (not isfinite(error) or error < 0):
            error = None
        unresolved = False
        for other, bound in self.readings:
            if error is None or bound is None:
                unresolved |= tuple(center) != other
            elif dist(other, center) * 1000 > error + bound:
                self.conflict = True
                break
        if self.conflict:
            self.last_position = self.prior_position
            if self.anchor and (self.anchor["seq"], self.anchor["step"]) == frame:
                self.anchor = None
                self.review = None
                self.visual = "unknown"
            return
        if unresolved:
            self.reason = "unresolved"
            return
        self.repeat = uninterrupted and bool(self.readings)
        self.readings.add((tuple(center), error))
        self.last_position = {k: e[k] for k in ("seq", "step", "center")}
        if self.anchor is None and (sample or live):
            self.anchor = e

    def report(self, current):
        reason = self.reason if current else self.reason or "expired"
        if current and self.conflict:
            reason = "position_conflict"
        fields = self.fields.copy() if current and self.fields else {}
        if fields and reason in ("position_conflict", "unresolved"):
            fields.update(xy=reason, z=reason)
        return {
            **({"openvl": self.review} if current and self.review else {}),
            "attributes": fields,
            "position": reason or "observed",
            "last_position": self.last_position,
            "appearance": self.visual if current else "unknown",
            "reference_seq": self.anchor["seq"] if self.anchor else None,
            "same_frame_repeat": current and self.repeat,
            "association": "appearance_only" if not reason and self.visual == "compatible" else "unknown",
        }


def comparable(state):
    """A position can be measured while its association is disputed."""
    return state["position"] == "observed" and state["appearance"] not in ("mixed", "changed")


def sample(row, handle, *, partial=False):
    """One source of freshness for physical estimates and their raw components."""
    key = str(handle)
    m = row["last_seen"].get(key)
    state = row["world"].get(key)
    if not m or not state or not state["attributes"] or m.get("seq") is None or m["step"] != row["step"]:
        return None
    if state["position"] not in ("observed", "weak"):
        return None
    if not partial and (not comparable(state) or len(set(m.get("views") or [])) < 2):
        return None
    xyz = m.get("center")
    if xyz and len(xyz) == 3 and all(isfinite(v) for v in xyz):
        return m


def same_frame(a, b):
    if (a["seq"], a["step"]) != (b["seq"], b["step"]):
        return False
    left, right = a.get("frame_ids") or {}, b.get("frame_ids") or {}
    return all(not left[k] or not right[k] or left[k] == right[k] for k in left.keys() & right.keys())


def attributes(e):
    """Sources of current estimates. A single-view fit projects using a height and a floor."""
    single = len(set(e.get("views") or [])) == 1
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
        "rgb": "sampled" if e.get("rgb_iqr") or e.get("visual_sample") else "unknown",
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
