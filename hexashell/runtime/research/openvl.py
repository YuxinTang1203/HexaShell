# Adapted from HexaShell research/openvl/identity.py (Apache-2.0). See NOTICE.
"""Cross-check a proposed native ID before it replaces the previous scene record.

Only registered RGB and public measurements enter this check. Agreement is
provisional. A visually indistinguishable substitution cannot be ruled out.
"""

from collections import OrderedDict
from dataclasses import dataclass, field, replace
import math

import cv2
import numpy as np


@dataclass
class Sample:
    views: dict
    size: tuple | None
    center: tuple
    seq: int
    measurement: str
    interrupted: bool = False
    peers: dict = field(default_factory=dict)
    origins: dict = field(default_factory=dict)
    on_table: bool = False
    head_peers: tuple = ()
    lost_peer: bool = False
    head_mask: int | None = None
    witnessed_seq: int | None = None
    witness_count: int = 0
    landed: bool = False
    yaw: float | None = None


def peer_colours(view, visible, rgb, spread, positions=None):
    """Find separate similarly coloured regions. Never use them as instance masks."""
    if spread > 5 or np.ptp(rgb) < 35:
        return ()
    image = view.image[:, :, :3]
    similar = cv2.inRange(image, rgb - 14, rgb + 14)
    similar[view.robot] = 0
    _, labels, stats, centres = cv2.connectedComponentsWithStats(similar)
    area = np.count_nonzero(visible)
    selected = np.unique(labels[visible])
    peers = []
    for label in np.flatnonzero(
        (stats[:, cv2.CC_STAT_AREA] >= max(32, area * 0.3)) & (stats[:, cv2.CC_STAT_AREA] <= area * 3)
    ):
        if not label or label in selected:
            continue
        x, y, w, h, _ = stats[label]
        region = np.s_[y : y + h, x : x + w]
        pixels = image[region][labels[region] == label]
        peers.append(np.median(pixels[:: max(1, len(pixels) // 512)], axis=0))
        if positions is not None:
            positions.append(tuple(centres[label]))
        if len(peers) == 4:
            break
    return tuple(peers)


def sample(scene, thing, measurement):
    snap = scene.host.snap
    if (
        not thing.found
        or not thing.center_xyz
        or snap.pictures_behind
        or (thing.step, thing.seq) != (snap.step, snap.seq)
        or any(mask.seq != thing.seq for mask in thing.masks.values())
    ):
        return None
    views, peers, origins = {}, {}, {}
    clear_views = 0
    head_peers = []
    for camera, mask in thing.masks.items():
        pair = scene.masks.get(mask.id)
        if not pair:
            continue
        original, view = pair
        if (
            view.cam != camera
            or view.seq != thing.seq
            or original.seq != mask.seq
            or not np.array_equal(original.pixels, mask.pixels)
        ):
            continue
        visible = mask.pixels & ~view.robot
        area = np.count_nonzero(visible)
        if area < 32:
            continue
        if area >= .5 * np.count_nonzero(mask.pixels):
            clear_views += 1
        pixels = view.image[visible, :3].astype(float)
        # Limit sorting work on large masks. The spread reduces sensitivity
        # to shading, texture, boundary pixels and partial views.
        pixels = pixels[:: max(1, len(pixels) // 1024)]
        rgb = np.median(pixels, axis=0)
        spread = float(np.linalg.norm(np.median(abs(pixels - rgb), axis=0)))
        views[camera] = (rgb, spread)
        origins[camera] = tuple(view.camera.pose[:3, 3])
        peers[camera] = peer_colours(view, visible, rgb, spread, head_peers if camera == "head" else None)
    if not views:
        return None
    reliable = (
        not thing.warning
        and clear_views >= 2
        and thing.size
        and all(math.isfinite(value) and value > 0 for value in thing.size)
        and all(math.isfinite(value) for value in thing.center_xyz)
        and thing.err_mm is not None
        and math.isfinite(thing.err_mm)
        and 0 <= thing.err_mm <= 10
    )
    return Sample(
        views,
        tuple(sorted(thing.size)) if reliable else None,
        thing.center_xyz,
        thing.seq,
        measurement,
        yaw=None if thing.round else thing.grip_yaw,
        peers=peers,
        origins=origins,
        on_table=thing.on == "table",
        head_peers=tuple(head_peers),
        head_mask=thing.masks["head"].id if "head" in views else None,
    )


def compare(old, new):
    """Compare like cameras. A shared illumination scale alone is not a colour change."""
    votes = {}
    swapped = identical = 0
    for cam in sorted(old.views.keys() & new.views.keys()):
        a, sa = old.views[cam]
        b, sb = new.views[cam]
        distance = float(np.linalg.norm(a - b))
        chroma = float(np.linalg.norm(a / max(1, a.sum()) - b / max(1, b.sum())))
        # Severe disagreement is sufficient to pause even on one camera.
        # Faint changes need corroboration from multiple low-variance views.
        strong = distance > max(60, 2 * (sa + sb)) and chroma > 0.16
        subtle = distance > max(5, 3 * (sa + sb)) and chroma > 0.018
        # A nearby shade alone is weak evidence. Look for the reverse change
        # in a separate region in the same camera, corroborated across views.
        if (
            old.seq != new.seq
            and sa <= 5
            and sb <= 5
            and any(math.dist(b, c) <= 2 for c in old.peers.get(cam, ()))
            and any(math.dist(a, c) <= 2 for c in new.peers.get(cam, ()))
        ):
            if distance > max(5, 3 * (sa + sb)):
                swapped += 1
            else:
                identical += 1
        votes[cam] = dict(
            rgb_delta=round(distance, 2),
            chroma_delta=round(chroma, 4),
            vote="conflict" if strong else "different" if subtle else "compatible",
        )
    moved = math.dist(old.center, new.center)
    size_change = bool(
        old.size
        and new.size
        and any(abs(x - y) > max(0.02, 0.35 * max(x, y)) for x, y in zip(old.size, new.size))
    )
    conflict = any(v["vote"] == "conflict" for v in votes.values())
    subtle = sum(v["vote"] == "different" for v in votes.values())
    status, reason = "consistent", "comparable_views"
    if conflict:
        # A camera name alone does not establish a comparable viewing direction.
        # Keep the old anchor and withhold geometry while the disagreement is resolved.
        changed = set()
        stable = set()
        for cam in votes.keys() & old.origins.keys() & new.origins.keys():
            a = np.subtract(old.origins[cam], old.center)
            b = np.subtract(new.origins[cam], new.center)
            scale = np.linalg.norm(a) * np.linalg.norm(b)
            if scale > 1e-8:
                cosine = float(a @ b) / scale
                if cosine < math.cos(math.radians(15)):
                    changed.add(cam)
                elif cosine > math.cos(math.radians(5)):
                    stable.add(cam)
        tolerance = min(0.012, 0.30 * min(old.size[0], new.size[0])) if old.size and new.size else 0.005
        if (moved <= max(0.005, tolerance) and not size_change and not swapped
                and any(votes[c]["vote"] == "compatible" for c in stable)
                and all(c in changed or v["vote"] == "compatible" for c, v in votes.items())):
            status, reason = "uncertain", "viewpoint_disagreement"
        else:
            status, reason = "conflict", "appearance_disagreement"
    elif swapped >= 2:
        status, reason = "uncertain", "competing_appearance_exchange"
    elif size_change:
        status, reason = "uncertain", "size_disagreement"
    elif not votes:
        # A new viewpoint may see a different surface. A gross colour
        # disagreement calls for a shared view, not an identity verdict.
        def palette(views):
            return [rgb / max(1, rgb.sum()) for rgb, _ in views.values()]

        if min(math.dist(a, b) for a in palette(old.views) for b in palette(new.views)) > 0.35:
            status, reason = "uncertain", "incompatible_views"
        else:
            status, reason = "unverified", "no_shared_camera"
    elif (
        subtle >= 2
        and subtle == len(votes)
        and old.size
        and new.size
        and (moved <= max(0.01, min(old.size[-1], new.size[-1]) / 2))
    ):
        # Object-scale tolerance accommodates depth jitter at the same site.
        status, reason = "uncertain", "appearance_shift_at_previous_position"
    elif subtle:
        status, reason = "unverified", "partial_appearance_change"
    elif identical >= 2:
        status, reason = "unverified", "indistinguishable_peers"
    return dict(
        status=status,
        reason=reason,
        baseline=old.measurement,
        views=votes,
        baseline_seq=old.seq,
        displacement_mm=round(moved * 1000, 2),
        **({"yaw_delta_deg": round((new.yaw-old.yaw+90)%180-90,2)} if old.yaw is not None and new.yaw is not None else {}),
    )


def _same_colour(a, b):
    # Remove the neutral component (shading and white highlights). Grey
    # surfaces cannot provide independent hue evidence.
    x, y = (rgb - np.mean(rgb) for rgb in (a, b))
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    return min(nx, ny) >= 30 and x @ y > nx * ny * math.cos(math.radians(15))


def _peers_still_visible(old, view):
    """Require support at each head-view peer during a disputed observation."""
    if (view is None or old.origins.get("head") != tuple(view.camera.pose[:3, 3])
            or len(old.head_peers) != len(old.peers.get("head", ()))):
        return False
    for (x, y), rgb in zip(old.head_peers, old.peers["head"]):
        x, y = round(x), round(y)
        patch = np.s_[max(y - 5, 0):y + 6, max(x - 5, 0):x + 6]
        visible = ~view.robot[patch]
        match = cv2.inRange(view.image[patch][:, :, :3], rgb - 14, rgb + 14)
        if np.count_nonzero(visible & (match > 0)) < 32:
            return False
    return True


def _stationary_peers(old, new):
    """The fixed camera must still account for all separate lookalikes."""
    before, after = old.head_peers, new.head_peers
    if not before or len(before) != len(after) or len(before) >= 4:
        return False
    if "head" not in old.origins or old.origins.get("head") != new.origins.get("head"):
        return False
    near = np.array([[math.dist(a, b) <= 4 for b in after] for a in before])
    return bool((near.sum(axis=0) == 1).all() and (near.sum(axis=1) == 1).all())


def _corroborated(old, new, *, released=False):
    if (not old.size or not new.size or "head" not in old.views or "head" not in new.views
            or ((any(old.peers.values()) or any(new.peers.values()))
                and not (released and _stationary_peers(old, new)))
            or any(abs(a - b) > max(.005, .2 * a) for a, b in zip(old.size, new.size))):
        return False
    a, b = old.views["head"][0], new.views["head"][0]
    return (len(new.views) >= 2 and _same_colour(a, b)
            and math.dist(a / a.sum(), b / b.sum()) <= .06
            and all(_same_colour(b, rgb) for rgb, _ in new.views.values()))


def _changed_view_recovery(old, new, report):
    return (report["reason"] == "viewpoint_disagreement" and not old.interrupted
            and report["displacement_mm"] <= 5
            and report["views"].get("head", {}).get("vote") == "compatible"
            and _corroborated(old, new))


def _same_head_outline(scene, previous, thing):
    """A one-view height guess may shift even when the fixed camera mask has not moved."""
    if previous.views != ["head"] or thing.views != ["head"]:
        return False
    pairs = []
    for obj in (previous, thing):
        mask = obj.masks.get("head")
        pair = mask and scene.masks.get(mask.id)
        if (not pair or pair[1].cam != "head" or pair[1].seq != obj.seq
                or not np.array_equal(pair[0].pixels, mask.pixels)):
            return False
        pairs.append(pair)
    return _overlapping_outlines(*pairs)


def _overlapping_outlines(previous, current):
    from ...vision.matching import iou

    (a, first), (b, last) = previous, current
    common = ~first.robot & ~last.robot
    return (np.count_nonzero(common & a.pixels & b.pixels) >= max(32, .3 * a.pixels.sum())
            and iou(a.pixels, b.pixels) >= .85
            and _same_camera(first, last)
            and iou(a.pixels & common, b.pixels & common) >= .85)


def _same_camera(first, last):
    return (np.allclose(first.camera.pose, last.camera.pose, rtol=0, atol=1e-5)
            and np.allclose(first.camera.matrix(), last.camera.matrix()))


def _release_site(scene, rec, anchor, current):
    """Allow vertical settling onto a measured table without widening the horizontal gate."""
    site = rec.solid.mean(axis=0)
    clearance = rec.bottom - scene.rig.table_z
    if (current.on_table and current.size and anchor.size
            and 0 < clearance <= min(.05, max(anchor.size) + .005)
            and abs(np.ptp(rec.solid[:, 2]) - rec.thing.size[2]) <= .005):
        site[2] -= clearance
    return site


def _witnessed_site(scene, old, current):
    """Verify the original footprint and every separate lookalike, not just the nearest centre."""
    if (old.lost_peer or not old.witness_count or old.witnessed_seq != current.seq
            or not _stationary_peers(old, current) or not _corroborated(old, current, released=True)
            or math.dist(old.center, current.center) > .005):
        return False
    first, last = scene.masks.get(old.head_mask), scene.masks.get(current.head_mask)
    return bool(first and last and first[1].seq == old.seq and last[1].seq == current.seq
                and _overlapping_outlines(first, last))


class IdentityReview:
    """Bounded per-episode appearance references. Never train on a rejected observation."""

    def __init__(self, host):
        self.host = host
        self.index = self.revision = 0
        self.anchors = OrderedDict()
        self.blocked = set()
        self.report = None
        from .continuity import Continuity
        self.continuity = Continuity(host) if getattr(host, "snap", None) is not None else None
        self._grips = {}
        self._released = {}
        self._release_masks = {}

    def motion(self, result):
        """Track native grip tokens independently of Adaptive. Never assert a task outcome."""
        from ...robot.results import Both, Grip

        host = self.host
        driver, scene = host.driver, host.scene
        self.revision += 1
        revision = self.revision
        if self.continuity:
            self.continuity.motion(self.anchors, self.blocked, revision)
        # Check every available post-motion picture, including waits without a
        # segmentation request. Once lost, a peer cannot vouch for an earlier gap.
        head = None
        for anchor in self.anchors.values():
            if not anchor.head_peers or anchor.lost_peer:
                continue
            if head is None:
                head = scene.views().get("head")
            pair = scene.masks.get(anchor.head_mask)
            if (head is None or host.snap.pictures_behind or head.seq != host.snap.seq
                    or not pair or not _same_camera(pair[1], head)
                    or not _peers_still_visible(anchor, head)):
                anchor.lost_peer = True
            elif anchor.witnessed_seq != head.seq:
                anchor.witnessed_seq = head.seq
                anchor.witness_count += 1
        self._released = {k: v for k, v in self._released.items()
                          if revision - v[0] <= 3 and scene.records.get(k) is v[1] and v[1].set_down}
        self._release_masks = {k: v for k, v in self._release_masks.items() if k in self._released}
        parts = (result.left, result.right) if isinstance(result, Both) else (result,)
        receipts = {g.arm: g for g in parts if isinstance(g, Grip) and not g.refused and not g.halt}
        for arm, (identity, token) in list(self._grips.items()):
            if (driver.caught.get(arm) is token and driver.holding(arm) is True
                    and set(scene.carried[arm]) == {identity} and identity not in self.blocked):
                continue
            del self._grips[arm]
            rec = scene.records.get(identity)
            opened = receipts.get(arm)
            if (opened and opened.holding is False and opened.goal > .05
                    and rec and rec.set_down and identity not in self.blocked
                    and not any(identity in ids for ids in scene.carried.values())):
                self._released[identity] = (revision, rec, scene._grasp_pose(arm)[:3, 3].copy())
        for arm, grip in receipts.items():
            if grip.holding is not True:
                continue
            token, pick = driver.caught.get(arm), driver.held_thing.get(arm)
            if (not token or token[1] != host.snap.step or not pick or pick[0] in self.blocked
                    or set(scene.carried[arm]) != {pick[0]}
                    or any(pick[0] in ids for side, ids in scene.carried.items() if side != arm)):
                continue
            self._grips[arm] = (pick[0], token)
            self._released.pop(pick[0], None)
            self._release_masks.pop(pick[0], None)

    @staticmethod
    def _peer_evidence(scene, old, current):
        if not any(old.peers.values()) and not any(current.peers.values()):
            return True
        if _stationary_peers(old, current):
            return True
        # A colour component may disappear from the detector's peer list
        # when the grasped surface darkens. Verify the original peer patches
        # throughout the carry and separately in this same camera frame.
        if (not old.head_peers or old.lost_peer or old.witness_count < 2
                or old.witnessed_seq != current.seq or any(current.peers.values())):
            return False
        mask, view = scene.masks[current.head_mask]
        if not _peers_still_visible(old, view):
            return False
        for x, y in old.head_peers:
            x, y = round(x), round(y)
            if mask.pixels[max(0, y-5):y+6, max(0, x-5):x+6].any():
                return False
        return True

    def _landing(self, scene, thing, current):
        """A tracked opening predicts a site, never a pose or task completion."""
        if not current or not current.size or "head" not in current.views:
            return None
        candidates = []
        for k, (_, rec, hand) in self._released.items():
            old = self.anchors.get(k)
            if (not old or old.interrupted or old.lost_peer or k in self.blocked
                    or "head" not in old.views or not rec.set_down or scene.records.get(k) is not rec
                    or scene._carrier(k) or current.seq <= old.seq):
                continue
            if math.dist(hand[:2], current.center[:2]) > min(.012, .4 * min(current.size)):
                continue
            if not -.05 <= current.center[2] - hand[2] <= .015:
                continue
            rgb = old.views["head"][0]
            if not all(_same_colour(rgb, c) for c, _ in current.views.values()):
                continue
            report = compare(old, current)
            if report["reason"] in ("competing_appearance_exchange", "size_disagreement",
                                    "indistinguishable_peers", "appearance_shift_at_previous_position"):
                continue
            if not self._peer_evidence(scene, old, current):
                continue
            candidates.append((k, report))
        if len(candidates) != 1:
            return None
        k, report = candidates[0]
        # A second stationary object at the destination rules out a unique match.
        for other, a in self.anchors.items():
            if (other != k and other in scene.records and not scene.records[other].set_down
                    and not scene._carrier(other) and math.dist(a.center, current.center) < .022):
                return None
        if thing.id and thing.id != k:
            return None
        report.update(status="consistent", reason="tracked_release_multiview")
        self.report = report
        current.landed = True
        # Opening fingers can clip the height even in two cameras. Never
        # replace a reliable size reference with the first distorted fit.
        previous = self.anchors[k].size
        if not previous or any(abs(a - b) > max(.005, .2 * a) for a, b in zip(previous, current.size)):
            current = replace(current, size=previous)
        self._anchor(k, current)
        self._released.pop(k)
        return k

    def _grip_view(self, scene, thing, current):
        """Prevent a partial view at the fingers from creating a second carried ID."""
        if not current or "head" not in current.views or not self._grips:
            return None
        mask, view = scene.masks[current.head_mask]
        candidates = []
        for side, (k, token) in self._grips.items():
            old = self.anchors.get(k)
            if (not old or old.interrupted or k in self.blocked or "head" not in old.views
                    or self.host.driver.caught.get(side) is not token
                    or not _same_colour(old.views["head"][0], current.views["head"][0])
                    or set(scene.carried[side]) != {k} or scene._carrier(k) != side):
                continue
            point = scene._grasp_pose(side)[:3, 3]
            pixel = view.camera.pixel(point)
            if pixel is None:
                continue
            x, y = map(round, pixel)
            if (0 <= y < mask.pixels.shape[0] and 0 <= x < mask.pixels.shape[1]
                    and mask.pixels[max(0, y-4):y+5, max(0, x-4):x+5].any()):
                candidates.append((k, math.dist(point, current.center)))
        if len(candidates) != 1:
            return None
        k, distance = candidates[0]
        if thing.id and thing.id != k:
            return None
        if distance > .03:
            # Reject a bad triangulation, not the identity of the object that
            # is still held. A large measured object may extend past the jaws.
            if current.size and max(current.size) > .075:
                return None
            return 0, "Inconsistent depth at the carrying hand. Check a second view."
        if current.size:
            return None
        self.report = {"status": "unverified", "reason": "partial_grip_view",
                       "baseline": self.anchors[k].measurement}
        return k, None

    def _outline(self, scene, current):
        """Keep the track of a stationary silhouette without resolving a peer dispute."""
        if not current or "head" not in current.views:
            return None
        mask, view = scene.masks[current.head_mask]
        matches = []
        for k, old in self.anchors.items():
            rec = scene.records.get(k)
            if (not rec or rec.set_down or scene._carrier(k) or k in self.blocked or old.interrupted
                    or old.seq >= current.seq or "head" not in old.views
                    or not _same_colour(old.views["head"][0], current.views["head"][0])
                    or math.dist(old.center, current.center) > .025):
                continue
            pair = scene.masks.get(old.head_mask)
            if not pair or not _same_camera(pair[1], view):
                continue
            a, b = pair[0].pixels, mask.pixels
            common = np.count_nonzero(a & b)
            if (old.landed and not old.lost_peer and not any(old.peers.values())
                    and not any(current.peers.values()) and len(current.views) == 1
                    and common >= max(64, .5 * a.sum(), .95 * b.sum())):
                matches.append((k, "consistent", "partial_landing_outline"))
            elif (common >= max(64, .95 * np.count_nonzero(a | b))
                  and compare(old, current)["reason"] in ("comparable_views", "partial_appearance_change")):
                matches.append((k, "unverified", "fixed_head_outline"))
        if len(matches) != 1:
            return None
        k, status, reason = matches[0]
        self.report = {"status": status, "reason": reason, "baseline": self.anchors[k].measurement}
        return k

    def _nearby(self, scene, current, thing):
        """Fallback when projection failed. Position alone never authorizes a merge."""
        if current is None:
            return []
        candidates = []
        for identity, anchor in self.anchors.items():
            rec = scene.records.get(identity)
            if (not rec or rec.held_by
                    or any(identity in ids for ids in scene.carried.values())):
                continue
            previous = rec.thing
            if not previous.center_xyz or not previous.size:
                continue
            if (not rec.set_down and identity not in self.blocked and not anchor.interrupted
                    and "head" in anchor.views and "head" in current.views
                    and not any(anchor.peers.values()) and not any(current.peers.values())
                    and _same_head_outline(scene, previous, thing)
                    and compare(anchor, current)["views"]["head"]["vote"] == "compatible"):
                candidates.append((identity, True))
                continue
            # A weak view cannot restore identity. Still reserve the site of
            # a disputed object so a weak retry cannot mint another ID there.
            weak = not current.size or not anchor.size
            if not anchor.size and identity not in self.blocked:
                continue
            scale = min(min(previous.size), min(current.size or previous.size))
            radius = min(0.012, 0.3 * scale)
            site = previous.center_xyz
            if rec.set_down:
                if identity not in self._released:
                    continue
                site = _release_site(scene, rec, anchor, current)
            if math.dist(site, current.center) > radius:
                continue
            size_match = not weak and all(
                abs(a - b) <= max(.005, .2 * a) for a, b in zip(anchor.size, current.size)
            )
            report = compare(anchor, current)
            votes = [v["vote"] for v in report["views"].values()]
            if not weak and len(votes) >= 2 and all(v == "conflict" for v in votes):
                continue  # A distinct replacement can occupy the same site.
            if rec.set_down:
                reliable = (identity not in self.blocked and _corroborated(anchor, current, released=True)
                            and report["status"] in ("consistent", "unverified") and "conflict" not in votes)
            else:
                reliable = (size_match and report["status"] == "consistent" and votes.count("compatible") >= 2
                            and not any(anchor.peers.values()) and not any(current.peers.values())
                            or _changed_view_recovery(anchor, current, report))
            candidates.append((identity, reliable))
        return candidates

    def resolve(self, thing, *, refresh, nearest_text=False):
        """A positive match may reuse an ID. Disputes never veto native measurements."""
        self.report = None
        self.index += 1
        scene = self.host.scene
        proposal = replace(thing, notes=list(thing.notes))
        current = sample(scene, proposal, str(self.index))
        identity, reason = self._resolve(scene, proposal, current, refresh, nearest_text)
        if reason and not self.report:
            self.report = dict(status="unverified", reason="ambiguous_candidate")
        if reason or (thing.id and identity != thing.id):
            return None
        return identity

    def _resolve(self, scene, thing, current, refresh, nearest_text):
        # A partly visible surface away from the hand cannot override an
        # uninterrupted native grip. Keep the measurement missing, not current.
        arm = scene._carrier(thing.id) if thing.id else None
        if arm and thing.on != scene.held_words(arm) and (not current or not current.size):
            from ...vision.scene import _reaching
            point = scene._grasp_pose(arm)[:3, 3]
            if _reaching(point, thing.center_xyz, thing.size) is None:
                # A fresh mask outside the grasp is a failed association,
                # not a failed remeasurement of the continuously held ID.
                tracked = self._grips.get(arm, (None,))[0] == thing.id
                rejected_id = 0 if tracked and not refresh and not nearest_text else thing.id
                return rejected_id, "Weak observation away from the carrying hand. Check grip and remeasure."
        if nearest_text and thing.id:
            # Scene could not find the predicted silhouette. A same-name
            # detection elsewhere is a candidate, never a physical ID.
            rec = scene.records[thing.id]
            expected = scene._solid_now(thing.id, rec).mean(axis=0)
            offset = math.dist(expected[:2], thing.center_xyz[:2])
            limit = min(.035, max(.012, .5 * min(rec.thing.size[:2])))
            if offset > limit:
                old = self.anchors.get(thing.id)
                report = compare(old, current) if old and current else {}
                report.update(status="uncertain", reason="distant_text_match",
                              horizontal_offset_mm=round(offset * 1000, 2))
                return thing.id, self._dispute(thing, report)
        if not refresh and not nearest_text:
            landed = self._landing(scene, thing, current)
            if landed:
                return landed, None
            # A clipped grip measurement may have shrunk the native solid so
            # much that Scene proposes a new ID. Match only a unique opening.
            if not thing.id and current and self._released:
                candidates = []
                for k in self._released:
                    old = self.anchors.get(k)
                    if not old:
                        continue
                    report = compare(old, current)
                    if ((report["reason"] == "size_disagreement" and self._release_slice(k, old, current, report))
                            or (k in self._release_masks and self._clear_release(k, old, current, report))):
                        candidates.append(k)
                if len(candidates) == 1:
                    thing.id = candidates[0]
                    return thing.id, self.review(thing, current)
            grip_view = self._grip_view(scene, thing, current)
            if grip_view:
                return grip_view
        if self.continuity and not refresh and not nearest_text:
            witness = self.continuity.evidence(self.anchors, self.blocked, current, thing)
            if witness:
                identity, reason = witness
                old = self.anchors[identity]
                self.report = compare(old, current)
                if (reason == "stable_head_track" and old.landed and not old.size
                        and current.size and current.on_table and self.report["status"] == "consistent"):
                    self._anchor(identity, replace(current, landed=True))
                self.report.update(status="unverified" if reason == "hand_projection_only" else "consistent",
                                   reason=reason)
                return identity, None
        if not thing.id and not refresh:
            outline = self._outline(scene, current)
            if outline:
                return outline, None
            matches = self._nearby(scene, current, thing)
            if len(matches) > 1:
                return 0, "Identity ambiguous among nearby instances. Compare independent views."
            if matches:
                identity, reliable = matches[0]
                thing.id = identity
                if not reliable:
                    if not current.size and identity not in self.blocked:
                        self.report = dict(status="unverified", reason="weak_reacquisition",
                                           baseline=self.anchors[identity].measurement)
                        return identity, "Weak view near a known instance. Remeasure from independent views."
                    old = self.anchors[identity]
                    report = compare(old, current)
                    report.update(status="uncertain", reason="ambiguous_reacquisition")
                    return identity, self._dispute(thing, report)
            else:
                # Scene owns the counter. Do not spend an ID on a rejected proposal.
                if current:
                    self._anchor(scene.next_thing, current)
                return 0, None
        reason = self.review(thing, current)
        if (not reason and not refresh and current and not current.size and self.report
                and self.report["status"] == "consistent" and thing.views == ["head"]
                and _same_head_outline(scene, scene.records[thing.id].thing, thing)):
            self.report.update(status="unverified", reason="fixed_head_outline")
        if nearest_text and self.report:
            self.report["nearest_text"] = True
        return thing.id, reason

    def _anchor(self, identity, current):
        self.anchors[identity] = current
        if len(self.anchors) > 64:
            key, _ = self.anchors.popitem(last=False)
            self.blocked.discard(key)

    def _dispute(self, thing, report):
        self.report = report
        self.blocked.add(thing.id)
        old = self.anchors.get(thing.id)
        if old and old.head_peers and not old.lost_peer:
            view = self.host.scene.views().get("head")
            old.lost_peer = not _peers_still_visible(old, view)
        return report["reason"]

    def _release_slice(self, identity, old, current, report):
        """A shallow visible cap at a tracked opening is not a new solid."""
        release = self._released.get(identity)
        if (not release or old.interrupted or old.lost_peer or identity in self.blocked
                or current.seq <= old.seq or not old.size or not current.size
                or any(old.peers.values()) or any(current.peers.values())
                or "head" not in report["views"] or len(report["views"]) < 2
                or any(v["vote"] != "compatible" for v in report["views"].values())):
            return False
        _, rec, hand = release
        scene = self.host.scene
        return (scene.records.get(identity) is rec and rec.set_down and not scene._carrier(identity)
                and math.dist(hand[:2], current.center[:2]) <= .012
                and abs(hand[2] - current.center[2]) <= .015
                and current.size[0] < .5 * old.size[0]
                and all(abs(a - b) <= .2 * a for a, b in zip(old.size[1:], current.size[1:]))
                and all(_same_colour(old.views["head"][0], rgb) for rgb, _ in current.views.values()))

    def _clear_release(self, identity, old, current, report):
        # A rejected depth fit contributes only its image outline. Require
        # fresh pixels at the same site before resolving the identity dispute.
        release = self._released.get(identity)
        if (not release or not current or not current.on_table or old.interrupted or old.lost_peer
                or report["status"] != "consistent" or set(current.views) != {"head"}
                or any(current.peers.values()) or not _same_colour(old.views["head"][0], current.views["head"][0])):
            return False
        scene = self.host.scene
        _, rec, hand = release
        first = scene.masks.get(self._release_masks.get(identity))
        last = scene.masks.get(current.head_mask)
        return bool(first and last and first[1].seq < current.seq
                    and scene.records.get(identity) is rec and rec.set_down and not scene._carrier(identity)
                    and math.dist(hand[:2], current.center[:2]) <= .012
                    and not any(k != identity and math.dist(point[:2], current.center[:2]) <= .022
                                for k, (_, _, point) in self._released.items())
                    and _overlapping_outlines(first, last))

    def review(self, thing, current):
        old = self.anchors.get(thing.id)
        if old is None:
            if thing.id in self.blocked:
                self.report = dict(status="uncertain", reason="lost_disputed_reference")
                return self._dispute(thing, self.report)
            if current:
                self._anchor(thing.id, current)
            return None
        self.anchors.move_to_end(thing.id)
        if current:
            report = compare(old, current)
        else:
            report = dict(status="unverified", reason="no_visible_sample", baseline=old.measurement)
        if report["reason"] == "size_disagreement" and self._release_slice(thing.id, old, current, report):
            self._release_masks[thing.id] = current.head_mask
            report.update(status="uncertain", reason="partial_release_depth")
            return self._dispute(thing, report)
        cleared = thing.id in self._release_masks and self._clear_release(thing.id, old, current, report)
        if cleared:
            report.update(reason="release_outline_confirmed")
        if cleared or report["status"] in ("conflict", "uncertain"):
            self._release_masks.pop(thing.id, None)
        recovered = current and _changed_view_recovery(old, current, report)
        if recovered:
            report.update(status="consistent", reason="corroborated_new_view")
        # Identical colour by itself remains inconclusive. Require independent
        # spatial evidence, including observations spanning any occlusion.
        if (report["reason"] == "indistinguishable_peers" and old.head_peers
                and all(v["vote"] == "compatible" for v in report["views"].values())
                and _witnessed_site(self.host.scene, old, current)):
            report.update(status="consistent", reason="witnessed_site",
                          peer_checks=old.witness_count, peers=len(old.head_peers))
            old.interrupted = False
        # Without continuous evidence, a disputed return may still support
        # current geometry but cannot re-establish physical identity.
        same_site = (thing.id in self.blocked and not old.lost_peer and report["reason"] == "indistinguishable_peers"
                     and report["displacement_mm"] <= 5 and _stationary_peers(old, current)
                     and _corroborated(old, current, released=True)
                     and all(v["vote"] == "compatible" for v in report["views"].values()))
        if (old.lost_peer and old.head_peers and report["status"] == "consistent"
                and current and current.head_peers):
            report.update(status="unverified", reason="peer_observation_gap")
        if thing.id in self.blocked and not recovered and not same_site and not cleared and (
            not current
            or report["status"] == "unverified"
            or not current.size
            or len(report.get("views", {})) < min(2, len(old.views))
            or any(v["vote"] != "compatible" for v in report.get("views", {}).values())
        ):
            if report["status"] not in ("conflict", "uncertain"):
                report.update(status="uncertain", reason="need_clear_reacquisition")
        clear_match = bool(current and current.size and report["status"] == "consistent")
        if old.interrupted and report["status"] == "consistent":
            # Images can support a fresh pose without proving physical continuity.
            report.update(status="unverified", reason="observation_gap")
        self.report = report
        if report["status"] in ("conflict", "uncertain"):
            return self._dispute(thing, report)
        if clear_match or same_site or cleared:
            self.blocked.discard(thing.id)
            # Move the baseline only after a tracked open and a fresh fit
            # supported by the predicted release site. Never learn from a guess.
            released = self._released.get(thing.id)
            placed = False
            if clear_match and released and not old.lost_peer and _corroborated(old, current, released=True):
                site = _release_site(self.host.scene, released[1], old, current)
                placed = math.dist(site, current.center) <= min(.012, .3 * min(current.size))
            if placed:
                # An explicit remeasurement bypasses the fresh detection path.
                # Require the same unique landing before trusting partial masks.
                report.update(reason="observed_release_site")
                if self._landing(self.host.scene, thing, current):
                    self.report = report
                    return None
            if not old.size or recovered or placed:
                current.interrupted = old.interrupted
                self.anchors[thing.id] = current
        return None


def review(anchor, event):
    """Old archives only have quartiles. Never assign an object ID from this check."""

    def sample(e):
        views = {}
        for camera, (low, high) in e["rgb_iqr"].items():
            a, b = np.asarray(low, float), np.asarray(high, float)
            if a.shape == b.shape == (3,) and np.isfinite([a, b]).all():
                views[camera] = ((a + b) / 2, float(np.linalg.norm(b - a) / 2))
        return Sample(views, e.get("size"), e["center"], e["seq"], str(e["seq"]))

    if (
        not event.get("center")
        or len(event["center"]) != 3
        or not np.isfinite(event["center"]).all()
    ):
        return None
    old, new = sample(anchor), sample(event)
    if old.views and new.views:
        return compare(old, new)
