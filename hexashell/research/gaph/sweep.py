"""Bounded continuous envelope tests for measured objects and X5 hands.

A pose check may *exclude* a whole interval only when every possible moving
point stays within the tested padding. A resolution limit never implies clear.
"""

import itertools
import math
from dataclasses import dataclass

import numpy as np

from ...geometry import exp_so3, log_so3
from ...motion.pose import rotation_of
from .validation import _hand, _point

_MAX_CHECKS = 4096
_MAX_POINTS = 512
_HAND_NAMES = (
    "palm",
    "camera",
    *(f"finger_{s}_{i}" for s in ("a", "b") for i in range(4)),
)


@dataclass
class _Boxes:
    names: tuple
    centers: np.ndarray
    rotations: np.ndarray
    half: np.ndarray
    travel: np.ndarray  # maximum point displacement from interval midpoint (m)
    vertical: np.ndarray  # optional tighter vertical bound

    def __post_init__(self):
        self.extent = np.einsum("nij,nj->ni", np.abs(self.rotations), self.half)


def _gap(value):
    gap = float(value)
    if not 0 <= gap <= 0.089 + 1e-9:
        raise ValueError("expected_X5_gap_m_in_0_to_0.089")
    return gap


def _obstacles(records):
    names, centers, rotations, halves, errors = [], [], [], [], []
    for obs in records:
        if len(names) >= 128:
            raise ValueError("at_most_128_obstacles")
        yaw = math.radians(float(obs.get("yaw") or 0.0))
        error = float(obs.get("error_m", 0.0))
        size = _point(obs["size"])
        if (
            not math.isfinite(yaw)
            or not math.isfinite(error)
            or error < 0
            or np.any(size <= 0)
        ):
            raise ValueError("invalid_obstacle")
        c, s = math.cos(yaw), math.sin(yaw)
        names.append(str(obs.get("instance_id", len(names))))
        centers.append(_point(obs["center"]))
        rotations.append([[-s, c, 0.0], [c, s, 0.0], [0.0, 0.0, 1.0]])
        halves.append(size / 2)
        errors.append(error)
    if names:
        return _Boxes(
            tuple(names),
            np.array(centers),
            np.array(rotations),
            np.array(halves),
            np.array(errors),
            np.array(errors),
        )
    return None


def _pairs(a, b, clearance, kind):
    """World-axis broad phase followed by 15 separating axes per oriented pair."""
    delta = b.centers[None, :, :] - a.centers[:, None, :]
    padding = a.travel[:, None] + b.travel[None, :] + clearance
    reach = a.extent[:, None, :] + b.extent[None, :, :] + padding[:, :, None]
    i, j = np.where((np.abs(delta) <= reach).all(axis=2))
    if not len(i):
        return None
    left, right = a.rotations[i].transpose(0, 2, 1), b.rotations[j].transpose(0, 2, 1)
    crossed = np.cross(left[:, :, None, :], right[:, None, :, :]).reshape(len(i), 9, 3)
    axes = np.concatenate([left, right, crossed], axis=1)
    norms = np.linalg.norm(axes, axis=2)
    axes /= np.where(norms > 1e-9, norms, 1.0)[:, :, None]
    gap = np.abs(np.einsum("nki,ni->nk", axes, delta[i, j]))
    for matrix, half in ((a.rotations[i], a.half[i]), (b.rotations[j], b.half[j])):
        gap -= np.einsum("nki,ni->nk", np.abs(axes @ matrix), half)
    gap[norms <= 1e-9] = -np.inf
    distance = gap.max(axis=1)
    # Obstacle error is a persistent uncertainty reserve, not trajectory travel.
    base = clearance + (b.travel[j] if kind == "obstacle_overlap" else 0.0)
    exact = np.flatnonzero(distance <= base)
    if len(exact):
        k = exact[0]
        return True, kind, a.names[i[k]], b.names[j[k]]
    possible = np.flatnonzero(distance <= padding[i, j])
    if len(possible):
        k = possible[0]
        return False, kind, a.names[i[k]], b.names[j[k]]
    return None


def _overlap(groups, scene, floor, clearance):
    candidate = None
    for arm in groups:
        if floor is not None:
            z = arm.centers[:, 2] - arm.extent[:, 2] - floor
            for index, name in enumerate(arm.names):
                if name.endswith("/base_link"):
                    continue  # permanently mounted on the support
                if z[index] - arm.vertical[index] < clearance - 1e-9:
                    candidate = (
                        z[index] < clearance - 1e-9,
                        "support_clearance",
                        name,
                        "support",
                    )
                    if candidate[0]:
                        return candidate
        if scene:
            overlap = _pairs(arm, scene, clearance, "obstacle_overlap")
            if overlap and overlap[0]:
                return overlap
            candidate = overlap or candidate
    if len(groups) == 2:
        return _pairs(*groups, clearance, "arm_overlap") or candidate
    return candidate


def _verify(segments, obstacles, support_z, clearance_m, scope):
    floor = None if support_z is None else float(support_z)
    clearance = float(clearance_m)
    if (
        floor is not None and not math.isfinite(floor)
    ) or not 0 <= clearance < math.inf:
        raise ValueError("invalid_clearance")
    scene = _obstacles(obstacles)
    result = {
        "scope": scope,
        "checks": 0,
        "segment": None,
        "part": None,
        "obstacle_id": None,
        "obstacle_count": len(scene.names) if scene else 0,
        "support_checked": floor is not None,
        "clearance_m": clearance,
    }
    unresolved = None
    for index, evaluate in enumerate(segments):
        stack = [(0.0, 1.0, 0)]
        while stack:
            a, b, depth = stack.pop()
            if result["checks"] >= _MAX_CHECKS:
                return dict(
                    result,
                    status="needs_observation",
                    reason="subdivision_limit",
                    segment=index,
                    advice="Split the path and check each interval separately.",
                )
            mid = (a + b) / 2
            result["checks"] += 1
            groups = evaluate(mid, (b - a) / 2)
            hit = _overlap(groups, scene, floor, clearance)
            if not hit:
                continue
            exact, reason, part, obstacle = hit
            if exact or depth == 16:
                detail = dict(
                    result,
                    segment=index,
                    part=part,
                    obstacle_id=obstacle,
                    interval=[a, b],
                )
                if exact:
                    return dict(
                        detail,
                        status="needs_revision",
                        reason=reason,
                        fraction=mid,
                        advice="Change the waypoint, opening or wrist orientation and recheck.",
                    )
                unresolved = dict(
                    detail,
                    status="needs_observation",
                    reason="unresolved_clearance",
                    advice="Increase the clearance or refine this segment.",
                )
                continue
            stack.extend(((mid, b, depth + 1), (a, mid, depth + 1)))
    if unresolved:
        return dict(unresolved, checks=result["checks"])
    return dict(
        result,
        status="estimated",
        reason=None,
        advice="No overlap in the supplied model. Verify the actual path, unmeasured obstacles and tracking.",
    )


def _segment(p0, p1, tip):
    start, r0, gap0 = p0
    end, r1, gap1 = p1
    delta = end - start
    turn = log_so3(r0.T @ r1)
    opening = gap1 - gap0

    def evaluate(t, span):
        r = r0 @ exp_so3(t * turn)
        local, half, _ = _hand(gap0 + t * opening, tip)
        radius = np.linalg.norm(np.abs(local) + half, axis=1)
        angle = np.linalg.norm(turn) * span
        # Compose gap displacement at the new orientation and rotation at the
        # midpoint gap. Chord <= radius * swept angle.
        changing = np.zeros(len(local))
        changing[2:] = abs(opening) * span / 2
        travel = np.linalg.norm(delta) * span + radius * angle + changing
        # Rotation about the vertical (pure yaw) and horizontal jaw travel
        # have no vertical effect. Limit the vertical reserve near the table.
        tilt = np.linalg.norm((r0 @ turn)[:2]) * span
        vertical = (
            abs(delta[2]) * span
            + radius * tilt
            + changing * min(1.0, abs(r[2, 1]) + tilt)
        )
        return [
            _Boxes(
                _HAND_NAMES,
                start + t * delta + local @ r.T,
                np.broadcast_to(r, (len(local), 3, 3)),
                half,
                travel,
                vertical,
            )
        ]

    return evaluate


def validate_trajectory(
    waypoints, *, obstacles=(), support_z=None, tip_offset_m=0.013, clearance_m=0.0015
):
    """Piecewise linear TCP and pad separation, shortest rotation on each leg.

    Waypoints are mappings with xyz, angles=(pitch,yaw,roll) in degrees and
    gap_m (pad separation, in metres). Supply intermediate orientations for
    turns exceeding 180 degrees. Only supplied non-target boxes are checked.
    """
    if not 1 <= len(waypoints) <= _MAX_POINTS:
        raise ValueError("expected_1_to_512_waypoints")
    tip = float(tip_offset_m)
    if not 0 < tip < math.inf:
        raise ValueError("invalid_tip_offset")
    points = [
        (_point(w["xyz"]), rotation_of(*_point(w["angles"])), _gap(w["gap_m"]))
        for w in waypoints
    ]
    if len(points) == 1:
        points.append(points[0])
    return _verify(
        (_segment(a, b, tip) for a, b in itertools.pairwise(points)),
        obstacles,
        support_z,
        clearance_m,
        "x5_hand_slerp",
    )
