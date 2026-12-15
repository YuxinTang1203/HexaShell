"""Cross-check a proposed native ID before it replaces the previous scene record.

Only registered RGB and public measurements enter this check. Agreement is
provisional. A visually indistinguishable substitution cannot be ruled out.
"""

from collections import OrderedDict
from dataclasses import dataclass, field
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


def peer_colours(view, visible, rgb, spread):
    """Find separate similarly coloured regions. Never use them as instance masks."""
    if spread > 5 or np.ptp(rgb) < 35:
        return ()
    image = view.image[:, :, :3]
    similar = cv2.inRange(image, rgb - 14, rgb + 14)
    similar[view.robot] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(similar)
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
    views, peers = {}, {}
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
        if np.count_nonzero(visible) < 32:
            continue
        pixels = view.image[visible, :3].astype(float)
        # Limit sorting work on large masks. The spread reduces sensitivity
        # to shading, texture, boundary pixels and partial views.
        pixels = pixels[:: max(1, len(pixels) // 1024)]
        rgb = np.median(pixels, axis=0)
        spread = float(np.linalg.norm(np.median(abs(pixels - rgb), axis=0)))
        views[camera] = (rgb, spread)
        peers[camera] = peer_colours(view, visible, rgb, spread)
    if not views:
        return None
    reliable = (
        not thing.warning
        and len(views) >= 2
        and thing.size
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
        peers=peers,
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
    )


class IdentityReview:
    """Bounded per-episode appearance references. Never train on a rejected observation."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.anchors = OrderedDict()
        self.blocked = set()
        self.report = None
        self.rejected = None

    def review(self, thing):
        self.report = self.rejected = None
        scene = self.adapter.host.scene
        current = sample(scene, thing, f"measure_{self.adapter.history.call_index}")
        old = self.anchors.get(thing.id)
        if old is None:
            if thing.id in self.blocked:
                self.report = dict(status="uncertain", reason="lost_disputed_reference")
                self.rejected = thing
                self.adapter.event("identity_disputed", instance_id=thing.id, **self.report)
                return f"Identity uncertain for Thing#{thing.id}. Select a fresh numbered mask."
            if current:
                self.anchors[thing.id] = current
                if len(self.anchors) > 64:
                    self.anchors.popitem(last=False)
            return None
        self.anchors.move_to_end(thing.id)
        if current:
            report = compare(old, current)
        else:
            report = dict(status="unverified", reason="no_visible_sample", baseline=old.measurement)
        if thing.id in self.blocked and (
            not current
            or report["status"] == "unverified"
            or not current.size
            or any(v["vote"] != "compatible" for v in report.get("views", {}).values())
        ):
            if report["status"] not in ("conflict", "uncertain"):
                report.update(status="uncertain", reason="need_clear_reacquisition")
        if old.interrupted and report["status"] == "consistent":
            # Images can support a fresh pose without proving physical continuity.
            report.update(status="unverified", reason="observation_gap")
        if report["reason"] == "indistinguishable_peers":
            thing.notes.append(
                "Similar objects are visible. This pose is current but identity is unverified. "
                "Check independent evidence if the task requires the original object."
            )
        self.report = report
        if report["status"] in ("conflict", "uncertain"):
            old.interrupted = False
            self.blocked.add(thing.id)
            self.rejected = thing
            self.adapter.event("identity_disputed", instance_id=thing.id, **report)
            return (
                f"Identity {report['status']} for Thing#{thing.id} ({report['reason']}). "
                f"Check .found before reading .center. Compare {old.measurement} with fresh views. "
                "Search again by description with "
                "robot.measure(text) or select a fresh numbered mask. Verify the new ID before acting. "
                "Do not use the old pose."
            )
        if current and current.size and report["status"] == "consistent":
            self.blocked.discard(thing.id)
            if not old.size:
                self.anchors[thing.id] = current
        return None
