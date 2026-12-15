"""Host-only X5A full arm envelopes for synchronized commanded joint paths."""

from functools import lru_cache

import numpy as np

from ...motion.rig import ROBODOJO
from ...vision.robotmask import load_model
from .placement import _half_extents
from .sweep import _HAND_NAMES, _MAX_POINTS, _Boxes, _gap, _verify
from .validation import _hand


@lru_cache(maxsize=1)
def _links():
    model = load_model()
    names = ("base_link", *(f"link{i}" for i in range(1, 6)))
    bounds = []
    for name in names:
        pts = np.hstack([p.verts for p in model.parts if p.link == name]).astype(float)
        bounds.append([pts.min(axis=1), pts.max(axis=1)])
    bounds = np.asarray(bounds)
    return names, bounds.mean(axis=1), (bounds[:, 1] - bounds[:, 0]) / 2


@lru_cache(maxsize=8)
def _geometry(chain):
    names, centers, halves = _links()
    tip = chain.rig.tip_reach - chain.rig.grasp_reach
    hand, thick, _ = _hand(0.089, tip)
    # Each joint's largest lever arm to any downstream corner. Triangle
    # inequality over joint-frame translations is independent of the pose.
    hand[:, 0] += chain.rig.grasp_reach
    offsets = np.cumsum([np.linalg.norm(j.origin[:3, 3]) for j in chain.joints])
    bounds = np.zeros((len(names) + len(hand), len(chain.joints)))
    for i, (c, h) in enumerate(
        zip(np.vstack((centers, hand)), np.vstack((halves, thick)))
    ):
        link = min(i, len(chain.joints))
        if link:
            bounds[i, :link] = (
                offsets[link - 1] - offsets[:link] + np.linalg.norm(np.abs(c) + h)
            )
    parts = tuple(f"{chain.name}/{n}" for n in (*names, *_HAND_NAMES))
    return parts, centers, halves, bounds, tip


def _payload(chain, item):
    """Convert TCP_from_object to flange coordinates, retaining box orientation."""
    relative = np.asarray(item["relative"], dtype=float)
    size = np.asarray(item["size"], dtype=float)
    error = float(item["error_m"])
    if (
        relative.shape != (4, 4)
        or not np.isfinite(relative).all()
        or not np.allclose(relative[3], [0, 0, 0, 1], rtol=0, atol=1e-8)
        or size.shape != (3,)
        or not np.isfinite(size).all()
        or np.any(size <= 0)
        or error < 0
        or not np.isfinite(error)
    ):
        raise ValueError("invalid_carried_geometry")
    rot = relative[:3, :3].copy()
    if (
        not np.allclose(rot.T @ rot, np.eye(3), rtol=0, atol=1e-6)
        or np.linalg.det(rot) < 0
    ):
        raise ValueError("invalid_carried_rotation")
    center = relative[:3, 3].copy()
    center[0] += chain.rig.grasp_reach
    half = _half_extents(size, item.get("oriented", False)) + error
    offsets = np.cumsum([np.linalg.norm(j.origin[:3, 3]) for j in chain.joints])
    radius = np.linalg.norm(center) + np.linalg.norm(half)
    return center, rot, half, offsets[-1] - offsets + radius


def _arm(chain, start, end, gap0, gap1, payload=None):
    names, links, half, bounds, tip = _geometry(chain)
    delta = end - start
    opening = gap1 - gap0
    motion = bounds @ np.abs(delta)
    motion[len(links) + 2 :] += abs(opening) / 2

    if payload is not None:
        center_local, rotation_local, cargo_half, lever = payload
        names += (f"{chain.name}/carried",)
        motion = np.append(motion, lever @ np.abs(delta))

    def evaluate(t, span):
        frames = np.stack([chain.base, *chain.frames(start + t * delta)])
        c = frames[:-1, :3, 3] + np.einsum("nij,nj->ni", frames[:-1, :3, :3], links)
        r = frames[-1, :3, :3]
        hand, thick, _ = _hand(gap0 + t * opening, tip)
        hand[:, 0] += chain.rig.grasp_reach
        center = np.vstack((c, frames[-1, :3, 3] + hand @ r.T))
        rotation = np.concatenate(
            (frames[:-1, :3, :3], np.broadcast_to(r, (len(hand), 3, 3)))
        )
        sizes = np.vstack((half, thick))
        if payload is not None:
            center = np.vstack((center, frames[-1, :3, 3] + r @ center_local))
            rotation = np.concatenate((rotation, (r @ rotation_local)[None]))
            sizes = np.vstack((sizes, cargo_half))
        travel = span * motion
        return _Boxes(names, center, rotation, sizes, travel, travel)

    if not np.any(motion):
        fixed = evaluate(0.0, 0.0)
        return lambda t, span: fixed
    return evaluate


def validate_arm_trajectory(
    chains,
    paths,
    gaps,
    *,
    obstacles=(),
    support_z=None,
    clearance_m=0.0015,
    carried=None,
):
    """Check one or two synchronized X5A arms against measured boxes and each other.

    paths maps arm to 1..512 joint vectors (radians) including the start.
    gaps maps arm to pad separation in metres (scalar or one per vector).
    A one-point arm is stationary. Other paths must share a time grid.
    carried maps occupied arms to a TCP-local fitted box or None when unknown.
    Remove the same held instance from static obstacles before calling.
    """
    if not paths or not set(paths) <= {"left", "right"} or paths.keys() != gaps.keys():
        raise ValueError("supply_joint_path_and_gap_per_arm")
    count = max(map(len, paths.values()))
    if not 1 <= count <= _MAX_POINTS:
        raise ValueError("expected_1_to_512_waypoints")
    carried = {} if carried is None else carried
    if not set(carried) <= set(paths):
        raise ValueError("missing_carrier_path")
    cargo = {
        arm: _payload(chains[arm], item)
        for arm, item in carried.items()
        if item is not None
    }
    arms = {}
    for side, path in paths.items():
        chain = chains[side]
        if chain.name != side or chain.rig.urdf != ROBODOJO.urdf:
            raise ValueError("requires_X5A_arm")
        if support_z is None:
            support_z = chain.rig.table_z
        q = np.asarray(path, dtype=float)
        if q.shape not in ((1, 6), (count, 6)) or not np.isfinite(q).all():
            raise ValueError("expected_synchronized_finite_x5_joint_vectors")
        gap = np.asarray(gaps[side], dtype=float)
        if gap.ndim == 0:
            gap = np.full(len(q), _gap(gap))
        if gap.shape != (len(q),) or not np.all((gap >= 0) & (gap <= 0.089 + 1e-9)):
            raise ValueError("expected_X5_gap_m_per_pose")
        arms[side] = (chain, q, gap, cargo.get(side))

    def segments():
        fixed = [
            _arm(c, q[0], q[0], g[0], g[0], item)
            for c, q, g, item in arms.values()
            if len(q) == 1
        ]
        for i in range(max(1, count - 1)):
            active = [
                _arm(c, q[i], q[i + 1], g[i], g[i + 1], item)
                for c, q, g, item in arms.values()
                if len(q) > 1
            ]
            yield lambda t, span, checks=active + fixed: [
                evaluate(t, span) for evaluate in checks
            ]

    result = _verify(
        segments(), obstacles, support_z, clearance_m, "x5_full_arm_joint_linear"
    )
    result["carried_ids"] = {arm: carried[arm].get("instance_id") for arm in cargo}
    result["unknown_carried_arms"] = sorted(set(carried) - set(cargo))
    if result["unknown_carried_arms"] and result["status"] == "estimated":
        result.update(
            status="needs_observation",
            reason="unknown_carried_geometry",
            advice="Remeasure the held object before relying on clearance.",
        )
    return result
