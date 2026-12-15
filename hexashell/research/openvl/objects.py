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
from dataclasses import dataclass, field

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
    if link.get("identity_check"):
        refs["identity_check"] = deepcopy(link["identity_check"])
    if link.get("view_image_ids"):
        refs["view_image_ids"] = {cam: ref for cam, ref in link["view_image_ids"].items()
                                  if (cam in thing.masks or link.get("identity_conflict")) and isinstance(ref, str)}
    return refs


def _traceable(source):
    if not source.get("measurement_id") or not source.get("source_image_id"):
        return False
    return source.get("selection") not in ("automatic", "explicit", "mask") or bool(source.get("candidate_number"))


def _relation(scene, a, b):
    """Same-frame evidence only. Never merge native IDs, propagate positions or use labels."""
    if (a.step, a.seq) != (b.step, b.seq) or a.size is None or b.size is None:
        return None
    if not all(math.isfinite(x) and x > 0 for x in (*a.size, *b.size)):
        return None
    shared = set(a.masks) & set(b.masks) & set(a.views) & set(b.views)
    if len(shared) < 2 or a.warning or b.warning:
        return None
    # An independent view must agree. Ignore arm silhouettes and reject edited,
    # evicted or unmatched masks rather than relying on their bounding boxes.
    overlap = []
    for camera in shared:
        visible = []
        for mask in (a.masks[camera], b.masks[camera]):
            entry = scene.masks.get(mask.id)
            if (not entry or entry[1].cam != camera or entry[1].seq != a.seq or mask.seq != a.seq
                    or not np.array_equal(mask.pixels, entry[0].pixels)):
                return None
            visible.append(mask.pixels & ~entry[1].robot)
        x, y = visible
        n, m = np.count_nonzero(x), np.count_nonzero(y)
        if min(n, m) < 20:
            return None
        shared_pixels = np.count_nonzero(x & y)
        overlap.append((shared_pixels / (n + m - shared_pixels), shared_pixels / n, shared_pixels / m, n / m))
    iou, cover_a, cover_b, ratio = zip(*overlap)
    distance = math.dist(a.center_xyz[:2], b.center_xyz[:2])
    if a.top is None or b.top is None or min(a.top, b.top) <= max(a.top - a.size[2], b.top - b.size[2]):
        return None
    if (min(iou) >= .85 and distance <= .01 and abs(a.top - b.top) <= .01
            and all(min(x, y) >= .8 * max(x, y) for x, y in zip(a.size[:2], b.size[:2]))):
        return "same_observation_ids"
    # Containment can also mean occlusion or nesting. Report a question for
    # inspection and keep both candidates, including their distinct geometries.
    if min(cover_a) >= .90 and max(ratio) <= .8 and distance <= b.size[0] / 2:
        return "possible_part_of"
    if min(cover_b) >= .90 and min(ratio) >= 1.25 and distance <= a.size[0] / 2:
        return "possible_parts"
    return None


_INVERSE = {"same_observation_ids": "same_observation_ids",
            "possible_part_of": "possible_parts", "possible_parts": "possible_part_of"}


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
                  before_reliable=bool(not before["warning"] and len(set(before["views"])) >= 2
                                       and a["err_mm"] is not None and a["err_mm"] >= 0),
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
    follow: dict | None = None
    native: weakref.ReferenceType | None = None
    peers: dict = field(default_factory=dict)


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
            for peer in self._objects.values():
                peer.peers.pop(removed, None)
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
        # Retire both ends even on a failed refresh. These links are scoped to
        # one observation and never form a transitive identity graph.
        track.peers.clear()
        for other, peer in self._objects.items():
            peer.peers.pop(identity, None)
            if (other == identity or self.scene is None or not fresh or not _traceable(refs)
                    or not self._active(peer) or not _traceable(peer.history[-1]["source"])):
                continue
            relation = _relation(self.scene, thing, peer.native())
            if relation:
                track.peers[other] = relation
                peer.peers[identity] = _INVERSE[relation]
                if relation == "same_observation_ids" and set(row["views"]) <= set(peer.history[-1]["views"]):
                    new_info = False
        if fresh:
            track.last_good = row
        return deepcopy(dict(self._summary(identity, track), new_info=new_info))

    def motion(self, *, step: int, arm: str | None = None, outcome: str | None = None, instance_id=None,
               association=None):
        """Call after executed actions only. A reported grip is an association to inspect."""
        self._epoch += 1
        if step is not None:
            self._step = step if self._step is None else max(step, self._step)
        outcome = {"held": "holding", "released": "release", "empty": "empty_grasp"}.get(outcome, outcome)
        if outcome not in ("holding", "release", "empty_grasp", "dropped"):
            return
        if (outcome == "holding" and association and association.get("continued")
                and self._carrying.get(arm) == instance_id):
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
        track.follow = None
        track.event = dict(outcome=outcome, arm=arm, step=step,
                           before_version=track.anchor["version"] if track.anchor else None)
        if association:
            track.event["association"] = deepcopy(association)

    def rebind(self, arm, row, link):
        """Begin tracking now, without inventing a measurement before the close."""
        identity = link["instance_id"]
        track = self._objects.get(identity)
        if (not track or not self._active(track) or row["instance_id"] != identity
                or track.history[-1]["version"] != row["version"]
                or arm in self._carrying or identity in self._carrying.values()):
            return False
        self._carrying[arm] = identity
        track.follow = None
        track.anchor = track.history[-1]  # usable only for subsequent motion
        track.event = dict(outcome="holding", arm=arm, step=track.anchor["step"],
                           before_version=None, association=deepcopy(link))
        row["review"] = deepcopy(dict(track.event, phase="compare"))
        return True

    def revoke(self, arm, reason):
        """A contradictory carry report cannot become a later placement or lift."""
        track = self._objects.get(self._carrying.pop(arm, None))
        if track and track.event and track.event["arm"] == arm:
            track.anchor = track.follow = None
            track.event = dict(outcome="unverified", arm=arm, reason=reason,
                               step=self.scene.host.snap.step if self.scene else self._step)

    def contact_source(self, identity, measurement_id, motions):
        """Return a source for retrospective contact checks, never for planning a new motion."""
        track = self._objects.get(identity)
        if not track or not track.native or self.scene is None:
            return None
        row = track.history[-1]
        native = track.native()
        if (native is None or not row["eligible_at_capture"] or row["epoch"] + motions != self._epoch
                or not measurement_id or row["source"].get("measurement_id") != measurement_id
                or not _traceable(row["source"]) or not any(o is native for o in self.scene.things())):
            return None
        return native

    def contact_options(self, start):
        """Snapshot IDs and provenance immediately before an approach, never their positions."""
        options = {}
        for identity, track in self._objects.items():
            row = track.history[-1]
            if (row["step"] != start or row["epoch"] != self._epoch or not row["eligible_at_capture"]
                    or not _traceable(row["source"])):
                continue
            options[identity] = dict(instance_id=identity, measurement_id=row["source"]["measurement_id"],
                                     peers=track.peers.copy())
        return options

    def note_follow(self, arm, evidence):
        track = self._objects.get(self._carrying.get(arm))
        if track and track.event and track.event["arm"] == arm and track.event["outcome"] == "holding":
            track.follow = deepcopy(evidence)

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
        info = {}
        if current:
            for other, relation in track.peers.items():
                if other in self._objects and self._active(self._objects[other]):
                    info.setdefault(relation, []).append(other)
        return dict(instance_id=identity, label=row["label"], version=row["version"], status=status,
                    current=current, step=row["step"], source=row["source"],
                    warning=row["warning"] if current or not row["found"] else "",
                    identity_evidence=info,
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
        comparison = None
        if summary["current"] and previous and previous is not track.history[-1]:
            comparison = _compare(previous, track.history[-1])
        if comparison and track.event and track.event["outcome"] == "holding" and "association" in track.event:
            linked = track.event["association"].get("measurement_id")
            if not linked or linked != previous["source"].get("measurement_id"):
                comparison["before_reliable"] = False
        if comparison and track.follow and track.follow["seq"] == track.history[-1]["seq"]:
            comparison["visual_follow"] = track.follow
        # Native warnings can contain executable wrist poses. Keep only the
        # provenance and appearance of superseded measurements in public history.
        history = [r if summary["current"] and r is track.history[-1]
                   else dict(r, geometry=None, on=None, warning="") for r in track.history]
        return deepcopy(dict(summary, history=history, comparison=comparison))

    def single_candidate(self, row):
        """Offer a traceable current observation. Attribution also requires contact evidence."""
        track = self._objects.get(row["instance_id"])
        if (not row.get("current") or not track or track.history[-1]["version"] != row["version"]
                or not self._active(track)):
            return None
        source = track.history[-1]["source"]
        if not _traceable(source):
            return None
        active = {i for i, t in self._objects.items() if self._active(t)}
        if any(self._objects[i].peers.get(j) != "same_observation_ids" for i in active for j in active if i != j):
            return None
        candidate = dict(instance_id=row["instance_id"], label=row["label"],
                         measurement_id=source["measurement_id"], provisional=True)
        if len(active) > 1:
            candidate["same_observation_ids"] = sorted(active - {row["instance_id"]})
        return candidate

    def suggest(self, instance_id=None, *, gap=""):
        """A single next observation or reuse recommendation; never moves the robot."""
        def choose(action, reason):
            return dict(instance_id=instance_id, action=action, reason=reason)

        if instance_id is None or instance_id not in self._objects:
            return choose("ground", "Select a numbered candidate in a fresh view before measuring.")
        record = self.query(instance_id)
        gap = gap.lower()
        review = record["review"] or {}
        event = review.get("outcome")
        arm = review.get("arm")
        intended = (review.get("association") or {}).get("intended_instance_id")
        check = record["source"].get("identity_check") or {}
        if check.get("status") in ("conflict", "uncertain"):
            return choose("inspect_identity", f"Compare {check['baseline']} with the current masks. "
                          "Inspect the original object and alternatives before choosing a fresh measurement.")
        # Failed segmentation can leave the original, uninterrupted grip in
        # place. Do not turn that absence into either a new identity search or
        # advice to measure the same occluded pixels again on every turn.
        if (record["status"] == "missing" and event == "holding"
                and self._carrying.get(arm) == instance_id and intended in (None, instance_id)
                and "identity" not in gap and "ambig" not in gap):
            return choose("verify_lift", f"Could not localize Thing#{instance_id}. Inspect the {arm} grip and "
                          "movement in a current raw view. Check for slip before transport. "
                          "A failed measurement alone does not establish a drop or a correct grasp.")
        if record["status"] == "missing" or "identity" in gap or "ambig" in gap:
            return choose("inspect_identity", "Compare an archived view with fresh numbered masks and texture.")
        if not record["current"]:
            return choose("remeasure", f"If still intended, use robot.remeasure({instance_id}) in current views. "
                          "Old positions are historical.")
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
