# Adapted from HexaShell research/openvl/identity.py (Apache-2.0). See NOTICE.
import math
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Sample:
    views: dict
    size: tuple | None
    center: tuple
    seq: int
    measurement: str
    peers: dict = field(default_factory=dict)
    origins: dict = field(default_factory=dict)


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
        (stats[:, cv2.CC_STAT_AREA] >= max(32, area * 0.3))
        & (stats[:, cv2.CC_STAT_AREA] <= area * 3)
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
    views, peers, origins = {}, {}, {}
    clear_views = 0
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
        if area >= 0.5 * np.count_nonzero(mask.pixels):
            clear_views += 1
        pixels = view.image[visible, :3].astype(float)
        # Limit sorting work on large masks. The spread reduces sensitivity
        # to shading, texture, boundary pixels and partial views.
        pixels = pixels[:: max(1, len(pixels) // 1024)]
        rgb = np.median(pixels, axis=0)
        spread = float(np.linalg.norm(np.median(abs(pixels - rgb), axis=0)))
        views[camera] = (rgb, spread)
        origins[camera] = tuple(view.camera.pose[:3, 3])
        peers[camera] = peer_colours(view, visible, rgb, spread)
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
        peers=peers,
        origins=origins,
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
        votes[cam] = {
            "rgb_delta": round(distance, 2),
            "chroma_delta": round(chroma, 4),
            "vote": "conflict" if strong else "different" if subtle else "compatible",
        }
    moved = math.dist(old.center, new.center)
    size_change = bool(
        old.size
        and new.size
        and any(
            abs(x - y) > max(0.02, 0.35 * max(x, y)) for x, y in zip(old.size, new.size)
        )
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
        tolerance = (
            min(0.012, 0.30 * min(old.size[0], new.size[0]))
            if old.size and new.size
            else 0.005
        )
        if (
            moved <= max(0.005, tolerance)
            and not size_change
            and not swapped
            and any(votes[c]["vote"] == "compatible" for c in stable)
            and all(c in changed or v["vote"] == "compatible" for c, v in votes.items())
        ):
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

        if (
            min(math.dist(a, b) for a in palette(old.views) for b in palette(new.views))
            > 0.35
        ):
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
    return {
        "status": status,
        "reason": reason,
        "baseline": old.measurement,
        "views": votes,
        "baseline_seq": old.seq,
        "displacement_mm": round(moved * 1000, 2),
    }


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
