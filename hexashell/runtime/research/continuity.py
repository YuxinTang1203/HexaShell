# Adapted from HexaShell research/openvl/identity.py (Apache-2.0). See NOTICE.
"""Temporal evidence independent of the latest native depth estimate."""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .openvl import Sample

import numpy as np


@dataclass
class Transit:
    identity: int
    start: np.ndarray
    point: np.ndarray
    opening: float
    contact_seen: bool = False
    witnessed: bool = False
    released: int | None = None
    settled: "Sample | None" = None


class Continuity:
    """Use measured joint motion as a hypothesis, never as a new object pose."""

    def __init__(self, host):
        self.host = host
        self.openings = {a: r.gripper for a, r in host.snap.arms.items()}
        self.tracks = {}

    def motion(self, anchors, blocked, revision):
        scene = self.host.scene
        for arm, reading in self.host.snap.arms.items():
            gap = reading.gripper
            before, self.openings[arm] = self.openings.get(arm, gap), gap
            track = self.tracks.get(arm)
            limits = scene.rig.gripper
            if track and track.released is not None:
                if revision - track.released <= 4 and gap >= before - 0.05:
                    continue
                # Only a measured landing can seed a subsequent pickup. Do
                # not transfer a predicted hand pose into the visual baseline.
                previous = anchors.get(track.identity)
                if (
                    track.settled
                    and previous
                    and not previous.interrupted
                    and not previous.lost_peer
                    and track.identity not in blocked
                    and track.settled.seq > previous.seq
                ):
                    anchors[track.identity] = track.settled
                del self.tracks[arm]
                track = None
            if track:
                if gap > track.opening + 0.12 and track.witnessed:
                    track.released = revision
                    continue
                if abs(gap - track.opening) > 0.08 or gap <= limits.closed:
                    del self.tracks[arm]
                else:
                    track.point = scene._grasp_pose(arm)[:3, 3].copy()
                continue
            if before - gap < 0.15 or not limits.closed < gap < limits.jammed:
                continue
            point = scene._grasp_pose(arm)[:3, 3].copy()
            near = [
                k for k, old in anchors.items() if math.dist(old.center, point) < 0.025
            ]
            if len(near) != 1 or near[0] in blocked:
                continue
            k = near[0]
            if anchors[k].interrupted or not anchors[k].size or k not in scene.records:
                continue
            if not any(t.identity == k for t in self.tracks.values()):
                self.tracks[arm] = Transit(k, point, point, gap)

    def evidence(self, anchors, blocked, current, thing):
        from ...vision.matching import iou
        from .openvl import _same_camera, _same_colour, compare

        if not current or "head" not in current.views:
            return None
        scene = self.host.scene
        mask = thing.masks["head"]
        view = scene.masks[mask.id][1]
        rgb = current.views["head"][0]
        matches = []
        for k, old in anchors.items():
            if (
                k not in scene.records
                or k in blocked
                or old.interrupted
                or old.lost_peer
                or "head" not in old.views
                or old.seq == current.seq
                or not _same_colour(old.views["head"][0], rgb)
            ):
                continue
            report = compare(old, current)
            if report["reason"] in (
                "size_disagreement",
                "competing_appearance_exchange",
                "appearance_shift_at_previous_position",
                "indistinguishable_peers",
            ):
                continue
            track = next((t for t in self.tracks.values() if t.identity == k), None)
            if track:
                if len([a for a in self.tracks.values() if a.identity == k]) != 1:
                    continue
                pixel = view.camera.pixel(track.point)
                if pixel is None:
                    continue
                x, y = map(round, pixel)
                if not mask.pixels[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4].any():
                    continue
                if (
                    track.released is not None
                    and math.dist(track.point[:2], current.center[:2]) > 0.018
                ):
                    continue
                if (
                    track.released is None
                    and math.dist(track.point, current.center) > 0.035
                    and not (
                        track.contact_seen
                        and thing.views == ["head"]
                        and current.center[2] < track.point[2] - 0.025
                    )
                ):
                    continue
                matches.append((k, "hand_trajectory", track))
                continue
            if scene.records[k].set_down or scene._carrier(k):
                continue
            pair = scene.masks.get(old.head_mask)
            if not pair or not _same_camera(pair[1], view):
                continue
            if any(old.peers.values()) or any(current.peers.values()):
                continue
            if (
                iou(pair[0].pixels, mask.pixels) >= 0.78
                and math.dist(old.center, current.center) <= 0.016
                and report["views"]["head"]["vote"] == "compatible"
                and all(
                    _same_colour(rgb, colour) for colour, _ in current.views.values()
                )
            ):
                matches.append((k, "stable_head_track", None))
        if len(matches) != 1:
            return None
        k, reason, track = matches[0]
        if thing.id and thing.id != k:
            return None
        if track:
            if (
                track.released is not None
                and current.size
                and current.on_table
                and math.dist(track.point[:2], current.center[:2]) <= 0.01
                and not any(current.peers.values())
                and all(_same_colour(rgb, c) for c, _ in current.views.values())
            ):
                track.settled = current
            if math.dist(track.start, track.point) < 0.025:
                track.contact_seen = True
            elif math.dist(track.point, current.center) <= 0.035:
                track.witnessed = True
            else:
                reason = "hand_projection_only"
        return k, reason
