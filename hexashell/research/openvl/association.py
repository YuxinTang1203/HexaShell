# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0. Follow test adapted from follow_evidence.py.
"""Provisional contact attribution and passive, image-based motion checks.

Scene and the driver both infer what was picked from a measured box. Their
agreement is useful for tracking but is not independent evidence of a hold.
Nothing here moves a hand, fetches a new observation or refreshes geometry.
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def _vote(start, end, region, blocked, camera, close, now):
    """Compare static and hand-carried texture at the *assumed* optical depth of the jaws."""
    unknown = dict(status="unknown")
    if np.linalg.norm(now[:3, 3] - close[:3, 3]) < .012:
        return dict(unknown, reason="short_motion")
    corners = cv2.goodFeaturesToTrack(start, 64, .012, 4, mask=region.astype(np.uint8))
    if corners is None or len(corners) < 5:
        return dict(unknown, reason="few_corners")
    uv = corners[:, 0]
    depth = -camera.to_camera(close[:3, 3])[0, 2]
    if depth <= .02:
        return dict(unknown, reason="depth")
    rays = camera.rays(uv)
    xyz = camera.position + rays * (depth / (rays @ camera.axis))[:, None]
    moved = (xyz - close[:3, 3]) @ close[:3, :3] @ now[:3, :3].T + now[:3, 3]
    expected, z = camera.project(moved)
    gap = np.linalg.norm(uv - expected, axis=1)
    eligible = (z > .02) & (gap >= 5)
    if eligible.sum() < 5:
        return dict(unknown, reason="low_parallax")

    # Reject occluded, ambiguous and non-reversible optical-flow correspondences.
    options = dict(winSize=(15, 15), maxLevel=3)
    xy, ok, error = cv2.calcOpticalFlowPyrLK(start, end, uv, None, **options)
    back, inverse, _ = cv2.calcOpticalFlowPyrLK(end, start, xy, None, **options)
    inside = ((xy >= 0) & (xy < np.array(end.shape[::-1]) - 1)).all(axis=1)
    x, y = np.rint(np.where(inside[:, None], xy, 0)).astype(int).T
    good = (eligible & inside & ~blocked[y, x] & (ok.ravel() > 0) & (inverse.ravel() > 0)
            & (error.ravel() <= 16) & (np.linalg.norm(uv - back, axis=1) <= 1.2))
    tol = np.clip(.18 * gap, 2., 5.)
    result = dict(unknown, tracks=int(good.sum()))
    for key, want, status in (("moving", expected, "consistent"), ("stationary", uv, "inconsistent")):
        pts = uv[good & (np.linalg.norm(xy - want, axis=1) <= tol)]
        result[key] = len(pts)
        if len(pts) >= max(5, .75 * good.sum(), .35 * eligible.sum()):
            spread = np.linalg.svd(pts - pts.mean(0), compute_uv=False) / math.sqrt(len(pts))
            if spread[-1] > 1.5:
                result["status"] = status
    return result


def _frame(host, arm):
    """One actual head picture and matching jaw pose. Never substitute a commanded endpoint."""
    if host.snap.pictures_behind or "head" not in host.snap.images:
        return None
    view = host.scene.views().get("head")
    if view is None or view.seq != host.snap.seq:
        return None
    gray = cv2.cvtColor(view.image, cv2.COLOR_RGB2GRAY)
    blocked = cv2.dilate(view.robot.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    return gray, blocked, view.camera, host.driver.grasp_pose(arm).copy()


def _start(host, arm, thing, carrier):
    """Only use features inside a registered outline, in the fixed head view at close."""
    if thing is None or set(host.scene.carried.get(arm, {})) != {carrier}:
        return None
    mask = thing.masks.get("head")
    if mask is None:
        return None
    entry = host.scene.masks.get(mask.id)
    if not entry or entry[1].seq != thing.seq or not np.array_equal(entry[0].pixels, mask.pixels):
        return None
    frame = _frame(host, arm)
    if frame is None:
        return None
    gray, blocked, cam, close = frame
    source = entry[1].camera
    if (gray.shape != mask.pixels.shape or not np.allclose(source.pose, cam.pose)
            or not np.allclose(source.matrix(), cam.matrix())):
        return None
    # Restrict the old silhouette to the immediate vicinity of the actual close.
    # A large box or a segment containing background must not dominate the vote.
    point = close[:3, 3]
    pixel = cam.pixel(point)
    if pixel is None:
        return None
    depth = -cam.to_camera(point)[0, 2]
    radius = round(cam.fx * host.rig.gripper.open_gap_m / (2 * depth))
    near = np.zeros(gray.shape, np.uint8)
    cv2.circle(near, tuple(round(x) for x in pixel), radius, 1, -1)
    region = near.astype(bool) & mask.pixels & ~blocked & ~entry[1].robot
    return gray, region, cam, close, mask.pixels.copy()


def _follow(host, arm, track):
    current = _frame(host, arm)
    if current is None:
        return dict(status="unknown", reason="no_current_head")
    start, region, camera, close, mask = track
    end, blocked, cam, now = current
    if (start.shape != end.shape or not np.allclose(camera.pose, cam.pose)
            or not np.allclose(camera.matrix(), cam.matrix())):
        return dict(status="unknown", reason="head_changed")
    result = _vote(start, end, region, blocked, camera, close, now)
    if result.get("reason") == "few_corners":
        from .silhouette import boundary_vote

        return boundary_vote(start, end, region, blocked, camera, close, now, result, mask)
    return result


def _on_masks(scene, thing, point):
    """Project the actual close into the registered pre-approach cameras, never today's wrist pose."""
    views = set(thing.views) & set(thing.masks)
    if len(views) < 2:
        return False
    for cam in views:
        mask = thing.masks[cam]
        entry = scene.masks.get(mask.id)
        if (not entry or entry[1].cam != cam or entry[1].seq != thing.seq
                or not np.array_equal(entry[0].pixels, mask.pixels)):
            return False
        pixel = entry[1].camera.pixel(point)
        if pixel is None:
            return False
        x, y = map(round, pixel)
        if entry[1].robot[y, x] or not mask.pixels[y, x]:
            return False
    return True


def _unknown(reason):
    return dict(instance_id=None, provisional=False, basis=reason)


def _held_measurement(scene, thing, arm, point):
    """Demand a new multi-view fit at this hand, not a close-by background surface."""
    from ...vision.scene import _box_gap

    record = scene.records.get(thing.id)
    if (not record or record.thing is not thing or record.held_by != arm
            or thing.on != scene.held_words(arm) or not thing.size
            or thing.err_mm is None or not 0 <= thing.err_mm <= 10
            or not all(math.isfinite(x) and x > 0 for x in thing.size)
            or _box_gap(point, thing.center_xyz, thing.size, record.yaw) > .01):
        return False
    # Scene always reports occlusion for an in-hand fit. Any additional
    # warning (single view, unreliable geometry, etc.) defeats a rebind.
    if thing.warning and thing.warning != f"{thing.on}: the fingers hide part of it":
        return False
    views = set(thing.views)
    if len(views) < 2 or not views <= set(thing.masks):
        return False
    for name in views:
        mask = thing.masks[name]
        entry = scene.masks.get(mask.id)
        if (not entry or entry[1].seq != thing.seq or entry[1].cam != name
                or not np.array_equal(entry[0].pixels, mask.pixels)
                or np.count_nonzero(mask.pixels & ~entry[1].robot) < 20):
            return False
    return True


class ContactAssociation:
    """Link a close to its own approach. Never infer identity from recency alone."""

    def __init__(self, host, objects):
        self.host, self.objects = host, objects
        self._approach = None
        self.disputed = set()
        self._held = {}
        self._caught = {}
        self._unresolved = {}
        self.revoked = {}
        self._tracks = {}
        self.follow = {}

    def clear_approach(self):
        """Retire a tentative approach without forgetting an already reported grip."""
        self._approach = None

    def _native_pick(self, arm):
        """One native hypothesis for this grip. Scene and driver share the same boxes."""
        driver = self.host.driver
        pick = driver.held_thing.get(arm)
        carried = self.host.scene.carried
        if (not pick or pick[0] in self.disputed or driver.holding(arm) is not True
                or driver.caught.get(arm) is None
                or set(carried.get(arm, {})) != {pick[0]}):
            return None
        return None if self._claimed_elsewhere(arm, pick[0]) else pick[0]

    def _claimed_elsewhere(self, arm, identity):
        driver = self.host.driver
        for side, ids in self.host.scene.carried.items():
            if side == arm:
                continue
            prior = self._held.get(side, {})
            other = driver.held_thing.get(side)
            if (identity in ids or identity in (prior.get("instance_id"), prior.get("native_carrier_id"))
                    or (other and other[0] == identity and driver.holding(side) is not False)):
                return True
        return False

    def _new_pick(self, arm, record):
        """Only the close that produced this token can start a new association."""
        caught = self.host.driver.caught.get(arm)
        if (record["name"] not in ("goto", "gripper") or record["kwargs"].get("arm") != arm
                or record["error"] or record["summary"].get("refused")
                or not caught or record["step"] is None or caught[1] != record["step"]):
            return None
        return self._native_pick(arm)

    def _source(self, record, candidate, focus, multiple):
        # Start from a fresh observation. Count actual calls across both arms,
        # including intermediate open/partial grips, not previews or requests.
        previous, self._approach = self._approach, None
        arm = record["kwargs"].get("arm")
        summary = record["summary"]
        steps, step = summary.get("steps_used"), record["step"]
        if (arm not in ("left", "right") or record["name"] not in ("goto", "gripper")
                or not (focus or candidate or multiple) or steps is None or step is None):
            return None, None
        start = step - steps
        options = self.objects.contact_options(start)
        count, legs, prep = 0, {}, {}
        if not options and previous and previous[0] == start:
            _, options, count, legs, prep = previous
        if not options:
            return None, None
        goal = summary.get("goal")
        preparing = (record["name"] == "gripper" and isinstance(goal, (float, int)) and .05 < goal <= 1
                     and summary.get("holding") is False and arm not in self._held)
        if preparing:
            prep[arm] = prep.get(arm, 0) + 1
        if record["name"] == "goto":
            legs[arm] = legs.get(arm, 0) + 1
        # Besides pregrasp and descent, allow one fine adjustment after setting
        # the jaw aperture. Any failed motion ends the approach.
        if (not record["error"] and not summary.get("refused") and (preparing or record["name"] == "goto")
                and prep.get(arm, 0) <= 2 and legs.get(arm, 0) <= 2 + int(arm in prep)):
            self._approach = step, options, count + 1, legs, prep
        if focus.get("arm") not in (None, arm):
            return None, None
        interleaved = bool((set(legs) | set(prep)) - {arm})
        if interleaved and not focus:
            # An intervening motion on the other arm weakens the link. Require
            # both native signals at close and keep empty reports anonymous.
            pick = self.host.driver.held_thing.get(arm)
            if not pick or set(self.host.scene.carried.get(arm, {})) != {pick[0]}:
                return None, None
        if focus or candidate:
            identity = (focus or candidate)["instance_id"]
            # A lingering goal need not describe the object the hand just approached.
            # Preserve same-frame aliases. A different ID must have its own current
            # measurement, uninterrupted approach and unique physical contact below.
            if focus and legs.get(arm) and not interleaved:
                picked = self._new_pick(arm, record)
                peers = options.get(identity, {}).get("peers", {})
                if picked in options and picked != identity and picked not in peers:
                    identity = picked
        else:
            # With several objects an intended endpoint or an empty close cannot
            # identify one. Require a unique carry and later check actual contact.
            native = self.host.scene.carried.get(arm, {})
            pick = self.host.driver.held_thing.get(arm)
            if not pick or set(native) != {pick[0]}:
                return None, None
            identity = pick[0]
        option = options.get(identity)
        if not option or (not focus and candidate and option["measurement_id"] != candidate["measurement_id"]):
            return None, None
        thing = self.objects.contact_source(identity, option["measurement_id"], count)
        if thing is None:
            return None, None
        # Revalidate all handles. A later replacement invalidates the corresponding
        # peer evidence even when the robot did not take another step.
        peers = {i: kind for i, kind in option["peers"].items() if i in options
                 and self.objects.contact_source(i, options[i]["measurement_id"], count) is not None}
        return thing, dict(option, peers=peers, multiple=multiple or interleaved)

    def _close(self, arm, effect, thing, candidate, focus, dual):
        carried = self.host.scene.carried.get(arm, {})
        holding = effect == "holding"
        pick = self.host.driver.held_thing.get(arm) if holding else None
        peers = candidate.get("peers", {}) if candidate else {}
        carrier = next(iter(carried)) if len(carried) == 1 else None
        if (carrier in self.disputed or (focus and focus.get("instance_id") in self.disputed)
                or (thing is not None and thing.id in self.disputed) or (pick and pick[0] in self.disputed)):
            return _unknown("identity_conflict")
        if holding and carrier and self._claimed_elsewhere(arm, carrier):
            return _unknown("other_arm_carry")
        rebound = False
        if focus:
            # Explicit intent is not proof of what was held. Preserve conflicts.
            if focus.get("arm") != arm and (dual or focus.get("arm")):
                return _unknown("other_arm")
            identity = focus["instance_id"]
            if not holding or ((not carried or carrier == identity) and (not pick or pick[0] == identity)):
                if holding and self._claimed_elsewhere(arm, identity):
                    return _unknown("other_arm_carry")
                link = dict(instance_id=identity, provisional=False, basis="explicit_focus")
                if thing is not None:
                    link["measurement_id"] = candidate["measurement_id"]
                return link
            rebound = (not dual and thing is not None and thing.id == carrier != identity
                       and self._native_pick(arm) == carrier and identity not in peers)
            if not rebound and peers.get(carrier) != "same_observation_ids":
                return _unknown("focus_carry_conflict")
            # A matching outline under a different native ID still requires
            # the same contact checks as any other provisional attribution.
        if dual or thing is None or candidate is None:
            return _unknown("no_unique_approach")
        if (thing.warning or len(set(thing.views)) < 2 or thing.err_mm is None
                or not math.isfinite(thing.err_mm) or thing.err_mm < 0):
            return _unknown("weak_measurement")
        if candidate.get("multiple") and not holding:
            return _unknown("multiple_candidates")
        aliases = {thing.id} | {i for i, kind in peers.items() if kind == "same_observation_ids"}
        if holding and (carrier not in aliases or (pick and pick[0] != carrier)):
            return _unknown("unconfirmed_carry")
        point = self.host.driver.grasp_pose(arm)[:3, 3]
        # Never attribute an empty report by the intended endpoint. Require the
        # actual jaw centre to lie inside just one compatible measured solid.
        solids = self.host._solids()
        matches = {s.id for s in solids if s.holds(point)}
        if rebound:
            # For a conflict even a possible part/whole relationship is too
            # ambiguous. Don't relax this to Scene's larger proximity tolerance.
            if matches != {carrier} or peers or thing.err_mm > 10:
                return _unknown("focus_carry_conflict")
            return dict(instance_id=carrier, intended_instance_id=focus["instance_id"],
                        provisional=True, basis="rebound_carry", measurement_id=candidate["measurement_id"])
        # If a smaller segment and its apparent parent both contain the jaws,
        # keep only the native pick as a tentative contact, never a whole-object hold.
        containers = {i for i, kind in peers.items() if kind == "possible_part_of"}
        compatible = aliases | (containers if holding and pick else set())
        if matches - compatible:
            return _unknown("ambiguous_or_distant_contact")
        if not matches.intersection(aliases):
            # Irregular extensions can fall outside a fitted box. Do not rely
            # solely on Scene's looser proximity test in that case.
            if (not holding or not any(s.id == thing.id and s.holds(point, grow=.03) for s in solids)
                    or not _on_masks(self.host.scene, thing, point)):
                return _unknown("ambiguous_or_distant_contact")
            basis = "carry_mask_contact"
        else:
            basis = "native_carry" if holding else "close_position"
        link = dict(instance_id=thing.id, provisional=True, basis=basis,
                    measurement_id=candidate["measurement_id"])
        if holding and carrier != thing.id:
            link["native_carrier_id"] = carrier
        if matches & containers:
            link["possible_part_of"] = sorted(matches & containers)
        return link

    def _forget(self, arm):
        self.follow.pop(arm, None)
        self._tracks.pop(arm, None)
        self._caught.pop(arm, None)
        self._unresolved.pop(arm, None)
        return self._held.pop(arm, None)

    def reconcile(self, *, ending=()):
        """Withdraw contradictory links, without inferring a release or a goal effect.

        An occluded measurement can retire Scene's carry hypothesis even while
        the jaws remain loaded. Absence by itself is not a contradiction.
        """
        self.revoked = {}
        for arm, prior in list(self._held.items()):
            if arm in ending:
                continue
            identity = prior["instance_id"]
            if arm in self._unresolved and self._native_pick(arm) != self._unresolved[arm]["instance_id"]:
                self._unresolved.pop(arm)
            identities = {identity, prior.get("native_carrier_id", identity)}
            carried = set(self.host.scene.carried.get(arm, {}))
            pick = self.host.driver.held_thing.get(arm)
            if identities.intersection(self.disputed):
                reason = "identity_conflict"
            elif self.host.driver.holding(arm) is False:
                reason = "hold_lost"
            elif self.host.driver.caught.get(arm) is not self._caught[arm]:
                reason = "new_close"
            elif identity and ((carried and carried.isdisjoint(identities)) or (pick and pick[0] not in identities)):
                reason = "carry_conflict"
            elif identity and any(identities.intersection(ids) for other, ids in self.host.scene.carried.items()
                                  if other != arm):
                reason = "other_arm_carry"
            else:
                continue
            self._forget(arm)
            self.objects.revoke(arm, reason)
            self.revoked[arm] = reason
        return self.revoked.copy()

    def rebind(self, row):
        """After observe, a fresh in-hand measurement can resolve an anonymous close.

        Require the same uninterrupted native hypothesis on both sides of
        that observation. Never reassign a previously identified hold.
        """
        if not row.get("current") or not self._unresolved:
            return {}
        identity = row["instance_id"]
        measurement = row["source"].get("measurement_id")
        thing = self.objects.contact_source(identity, measurement, 0)
        if thing is None:
            return {}
        for arm, pending in list(self._unresolved.items()):
            driver = self.host.driver
            if (self._native_pick(arm) != pending["instance_id"]
                    or driver.caught.get(arm) is not self._caught.get(arm)):
                self._unresolved.pop(arm)
                continue
            if identity != pending["instance_id"] or thing.step < pending["close_step"]:
                continue
            point = driver.grasp_pose(arm)[:3, 3]
            if (not _held_measurement(self.host.scene, thing, arm, point)
                    or any(s.id != identity and s.holds(point) for s in self.host._solids())):
                continue
            link = dict(pending, measurement_id=measurement, provisional=True, basis="rebound_measurement")
            if not link["intended_instance_id"]:
                link.pop("intended_instance_id")
            if self.objects.rebind(arm, row, link):
                self._unresolved.pop(arm)
                self._held[arm] = link.copy()
                self._start_track(arm, thing, identity)
                return {arm: link}
        return {}

    def _start_track(self, arm, thing, carrier):
        # A failed image check must not overwrite an already executed grip.
        try:
            track = _start(self.host, arm, thing, carrier)
        except cv2.error:
            track = None
        if track is not None:
            self._tracks[arm] = track

    def update(self, record, outcomes, *, candidate, focus, multiple=False):
        """Call once per executed motion after RobotHost._carry and before ObjectMemory.motion."""
        links = {}
        thing, source = self._source(record, candidate, focus, multiple)
        self.reconcile(ending={a for a, effect in outcomes.items() if effect != "holding"})
        for arm, effect in outcomes.items():
            if effect == "holding" and arm in self._held:
                # The driver retains its original caught token while squeezing.
                # A second close cannot move the visual or spatial lift anchor.
                links[arm] = dict(self._held[arm], continued=True)
                continue
            prior = self._forget(arm)
            if effect in ("release", "dropped"):
                links[arm] = prior or _unknown("no_prior_hold")
                continue
            link = self._close(arm, effect, thing, source, focus, record["name"] == "both")
            links[arm] = link
            if effect == "holding":
                self._held[arm] = link.copy()
                self._caught[arm] = self.host.driver.caught.get(arm)
                if not link["instance_id"]:
                    picked = self._new_pick(arm, record)
                    if picked and focus.get("arm") in (None, arm):
                        self._unresolved[arm] = dict(instance_id=picked, close_step=record["step"],
                                                     intended_instance_id=focus.get("instance_id"))
                    continue
                self._start_track(arm, thing, link.get("native_carrier_id", link["instance_id"]))
        for arm, track in self._tracks.items():
            if arm in outcomes and not links[arm].get("continued"):
                continue
            if self.host.driver.holding(arm) is not True:
                self.follow.pop(arm, None)
                continue
            try:
                result = _follow(self.host, arm, track)
            except (cv2.error, np.linalg.LinAlgError):
                result = dict(status="unknown", reason="tracking_failed")
            result.update(instance_id=self._held[arm]["instance_id"], seq=self.host.snap.seq,
                          provisional=self._held[arm]["provisional"],
                          scope="Head texture at assumed jaw depth only. Verify identity and grip.")
            self.follow[arm] = result
            self.objects.note_follow(arm, result)
        return links
