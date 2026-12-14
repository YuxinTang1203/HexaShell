"""Action-conditioned index over public Scene measurements and OpenVL evidence.

The Scene owns geometry and masks. OpenVL owns image and binding handles. This
index keeps only bounded summaries, never captures a frame and never assigns a
target from the order of observations. All contact/placement checks are advisory.
"""

from __future__ import annotations

import math
import weakref
from collections import OrderedDict, deque
from copy import deepcopy
from dataclasses import dataclass

import numpy as np


def _number(value):
    if value is not None and math.isfinite(value):
        return float(value)
    return None


def _vector(values):
    if values is not None and len(values) == 3 and all(math.isfinite(x) for x in values):
        return list(map(float, values))
    return None


def _source(thing, link):
    """Copy only public handles for this call. A candidate number is local to a binding."""
    if link.get("instance_id", thing.id) != thing.id:
        return {}
    keys = ("measurement_id", "prior_measurement_id", "selection", "binding_id",
            "candidate_number", "source_image_id", "camera", "source_step", "source_seq")
    refs = {key: link[key] for key in keys if isinstance(link.get(key), (str, int))}
    if link.get("view_image_ids"):
        refs["view_image_ids"] = {cam: ref for cam, ref in link["view_image_ids"].items()
                                  if cam in thing.masks and isinstance(ref, str)}
    return refs


def _appearance(scene, thing):
    """Median RGB over visible pixels in one registered view, preferably the fixed head."""
    if scene is None:
        return None
    for cam in sorted(thing.masks, key=lambda k: k != "head"):
        mask = thing.masks[cam]
        entry = scene.masks.get(mask.id)
        if entry is None:
            continue
        original, view = entry
        if (view.cam != cam or view.seq != thing.seq or original.seq != mask.seq
                or not np.array_equal(original.pixels, mask.pixels)):
            continue
        visible = mask.pixels & ~view.robot
        if visible.any():
            return dict(camera=cam, median_rgb=np.median(view.image[visible, :3], axis=0).tolist())
    return None


def _compare(before, after):
    """Differences for inspection, never a classification of identity or contact."""
    a, b = before["geometry"], after["geometry"]
    delta = [round(y - x, 6) for x, y in zip(a["center_xyz"], b["center_xyz"])]
    result = dict(before_version=before["version"], after_version=after["version"],
                  before_step=before["step"], after_step=after["step"],
                  delta_xyz_m=delta, on_before=before["on"], on_after=after["on"])
    if a["err_mm"] is not None and b["err_mm"] is not None:
        result["combined_err_mm"] = a["err_mm"] + b["err_mm"]
    if a["size"] and b["size"]:
        result["size_delta_m"] = [round(y - x, 6) for x, y in zip(a["size"], b["size"])]
    old, new = before["appearance"], after["appearance"]
    if old and new and old["camera"] == new["camera"]:
        result["rgb_distance"] = round(math.dist(old["median_rgb"], new["median_rgb"]), 2)
    return result


@dataclass
class _Track:
    history: deque
    last_good: dict | None = None
    anchor: dict | None = None
    event: dict | None = None
    native: weakref.ReferenceType | None = None


class ObjectMemory:
    """Episode-local, read-only to the agent. Only a fresh observe can restore geometry."""

    def __init__(self, scene=None, *, max_objects=32, history=6):
        if max_objects < 1 or history < 1:
            raise ValueError("Positive memory limits required")
        self.scene = scene
        self.max_objects, self.history = max_objects, history
        self._objects = OrderedDict()
        self._carrying = {}
        self._version = 0
        self._epoch = 0
        self._step = None

    def _active(self, track):
        row = track.history[-1]
        if not row["eligible_at_capture"] or row["epoch"] != self._epoch:
            return False
        if self.scene is None:
            return True
        snap = self.scene.host.snap
        return (not snap.pictures_behind and (snap.step, snap.seq) == (row["step"], row["seq"])
                and any(o is track.native() for o in self.scene.things()))

    def observe(self, thing, *, current: bool, source: dict):
        identity = thing.id
        if not identity:  # Unresolved text queries have id 0. They cannot invalidate a named object.
            return dict(instance_id=None, current=False, status="unknown")
        track = self._objects.pop(identity, None)
        if track is None:
            track = _Track(deque(maxlen=self.history))
        self._objects[identity] = track
        if len(self._objects) > self.max_objects:
            removed, _ = self._objects.popitem(last=False)
            self._carrying = {a: i for a, i in self._carrying.items() if i != removed}
        self._version += 1
        refs = _source(thing, source)
        center = _vector(thing.center_xyz)
        fresh = bool(current and thing.found and center and source.get("current_eligible", True)
                     and source.get("found", True) and not source.get("pictures_behind")
                     and source.get("instance_id", identity) == identity
                     and (self._step is None or thing.step is not None and thing.step >= self._step)
                     and refs.get("source_step", thing.step) == thing.step
                     and refs.get("source_seq", thing.seq) == thing.seq
                     and all(m.seq == thing.seq for m in thing.masks.values()))
        if fresh and self.scene is not None:
            snap = self.scene.host.snap
            fresh = (not snap.pictures_behind and (thing.step, thing.seq) == (snap.step, snap.seq)
                     and any(o is thing for o in self.scene.things()))
        track.native = weakref.ref(thing) if self.scene is not None else None
        geometry = None
        if fresh:
            geometry = dict(center_xyz=center, top=_number(thing.top), size=_vector(thing.size),
                            grip_yaw=_number(thing.grip_yaw), on_z=_number(thing.on_z),
                            err_mm=_number(thing.err_mm))
        row = dict(version=self._version, epoch=self._epoch, found=bool(thing.found), eligible_at_capture=fresh,
                   label=thing.label[:120], step=thing.step, seq=thing.seq, source=refs,
                   mask_ids={cam: mask.id for cam, mask in thing.masks.items()}, views=list(thing.views),
                   geometry=geometry, on=thing.on if fresh else None,
                   appearance=_appearance(self.scene, thing) if fresh else None,
                   warning=(thing.warning or thing.why_missing or "")[:300])
        # By this point Scene has replaced the prior Thing even if no image
        # changed. Compare the prior capture, not its now-invalid object handle.
        previous = track.history[-1] if track.history else None
        new_info = fresh and (
            not previous or not previous["eligible_at_capture"] or previous["epoch"] != self._epoch
            or bool(set(row["views"]) - set(previous["views"]))
            or bool(previous["warning"] and not row["warning"])
            or bool(row["on"] and row["on"] != previous["on"])
        )
        track.history.append(row)
        if fresh:
            track.last_good = row
        return deepcopy(dict(self._summary(identity, track), new_info=new_info))

    def motion(self, *, step: int, arm: str | None = None, outcome: str | None = None, instance_id=None):
        """Call after executed actions only. A reported grip is an association to inspect."""
        self._epoch += 1
        if step is not None:
            self._step = step if self._step is None else max(step, self._step)
        outcome = {"held": "holding", "released": "release", "empty": "empty_grasp"}.get(outcome, outcome)
        if outcome not in ("holding", "release", "empty_grasp", "dropped"):
            return
        if arm is None and outcome == "dropped":
            self._carrying.clear()
        prior = self._carrying.pop(arm, None)
        if outcome in ("release", "dropped") and instance_id is None:
            instance_id = prior
        track = self._objects.get(instance_id)
        if track is None:
            return
        if outcome == "holding" and arm in ("left", "right"):
            self._carrying[arm] = instance_id
        track.anchor = track.last_good
        track.event = dict(outcome=outcome, arm=arm, step=step,
                           before_version=track.anchor["version"] if track.anchor else None)

    def _summary(self, identity, track):
        row = track.history[-1]
        current = self._active(track)
        status = "measured" if current else ("stale" if row["found"] else "missing")
        # Size and colour are historical cues, not transferable rigid-body assumptions.
        prior = track.last_good
        appearance = prior["appearance"] if prior else None
        review = None
        if track.event:
            review = dict(track.event, phase="compare" if current else "need_view")
        return dict(instance_id=identity, label=row["label"], version=row["version"], status=status,
                    current=current, step=row["step"], source=row["source"], warning=row["warning"],
                    views=row["views"], geometry=row["geometry"] if current else None,
                    relations={"on": row["on"]} if current and row["on"] else {},
                    appearance=appearance, last_seen_version=prior["version"] if prior else None,
                    last_seen_size=prior["geometry"]["size"] if prior else None, review=review)

    def query(self, instance_id=None):
        """Return detached summaries or a single instance including recent observations."""
        if instance_id is None:
            return dict(objects=deepcopy([self._summary(i, t) for i, t in reversed(self._objects.items())]))
        if type(instance_id) is not int or instance_id <= 0:
            raise ValueError("Expected a positive Thing.id")
        track = self._objects.get(instance_id)
        if track is None:
            return dict(instance_id=instance_id, status="unknown", current=False)
        summary = self._summary(instance_id, track)
        previous = track.anchor or next((r for r in reversed(track.history)
                                         if r is not track.history[-1] and r["eligible_at_capture"]), None)
        comparison = _compare(previous, track.history[-1]) if summary["current"] and previous else None
        return deepcopy(dict(summary, history=list(track.history), comparison=comparison))

    def suggest(self, instance_id=None, *, gap=""):
        """A single next observation or reuse recommendation; never moves the robot."""
        def choose(action, reason):
            return dict(instance_id=instance_id, action=action, reason=reason)

        if instance_id is None or instance_id not in self._objects:
            return choose("ground", "Select a numbered candidate in a fresh view before measuring.")
        record = self.query(instance_id)
        gap = gap.lower()
        event = (record["review"] or {}).get("outcome")
        if record["status"] == "missing" or "identity" in gap or "ambig" in gap:
            return choose("inspect_identity", "Compare an archived view with fresh numbered masks and texture.")
        if not record["current"]:
            return choose("remeasure", "Refresh the saved Thing in current views; old positions are historical.")
        if "release" in gap or "placement" in gap or (not gap and event == "release"):
            return choose("verify_placement", "Check support and alignment from a clear view after retreat.")
        if "lift" in gap or "holding" in gap or (not gap and event == "holding"):
            return choose("verify_lift", "Inspect target motion after a trial lift and check identity and slip.")
        if len(record["views"]) < 2 or record["warning"]:
            return choose("change_view", "Inspect an unobstructed angle for independent geometry.")
        if "size" in gap or "rank" in gap:
            return choose("compare_size", "Compare fresh multi-view extents and uncertainty for both instances.")
        if "grasp" in gap or "contact" in gap or (not gap and event in ("empty_grasp", "dropped")):
            return choose("inspect_contact", "Check local width, centering and height before retrying.")
        return choose("reuse", "Inspect the current measurement and its source before requesting another view.")
