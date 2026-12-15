"""Conditional support review for a pair of upright rigid cuboids.

Fit dimensions on the table before the operation. After motion re-estimate
translations from fresh masks, allowing for occlusion by the other instance.
No simulated poses, contacts or assumed post-placement support are used.
"""

import math
from copy import deepcopy
from dataclasses import replace
from itertools import product

import cv2
import numpy as np

from ...vision.matching import colour_gap
from .calibration import View
from .query import _complete, _error, _relation

_CORNERS = np.asarray(list(product((-0.5, 0.5), repeat=3)))


def _frames(gaph, t, b, prior):
    """Recover duplicate outlines only when distinct pre-move appearance supports it."""
    frames = [gaph._workspace(x, None)["frames"] for x in (t, b)]
    recovered = []
    for cam in frames[0].keys() & frames[1].keys():
        a, base = (f[cam]["mask"] for f in frames)
        if np.count_nonzero(a & base) < 0.8 * min(a.sum(), base.sum()):
            continue
        separation = colour_gap(*prior["colours"]) if prior else 0.0
        if not math.isfinite(separation) or separation <= 50:
            return None, []
        # The two remeasurements may have locked onto the same object. Use
        # the whole current frame, so distractors count against fit quality.
        _, view = gaph.host.scene.mask_and_view(t.masks[cam.removeprefix("cam_")])
        for frame, colour in zip(frames, prior["colours"]):
            delta = np.array([30.0, 12.0, 12.0])
            frame[cam]["mask"] = cv2.inRange(view.lab, colour - delta, colour + delta) != 0
        recovered.append(cam)
    return frames, sorted(recovered)


def _views(frames, other):
    result = []
    for cam, frame in frames.items():
        view = View(frame["k"], frame["pose"], frame["mask"].shape)
        occluded = frame["robot"].copy()
        if cam in other:
            partner = other[cam]
            if not np.allclose(partner["pose"], frame["pose"]) or not np.allclose(partner["k"], frame["k"]):
                raise ValueError("different cameras")
            occluded |= partner["mask"]
        valid = ~occluded
        mask = frame["mask"] & valid
        if np.count_nonzero(mask) < 64:
            continue
        result.append((view, mask, valid, int(np.count_nonzero(mask))))
    return result


def _score(points, images):
    scores = []
    for view, mask, valid, count in images:
        r, c, z = view.project(points)
        if np.any(z <= 0) or not np.isfinite([r, c]).all() or np.max(np.abs([r, c])) > 1e6:
            return 0.0, 0.0
        contour = cv2.convexHull(np.rint(np.column_stack([c, r])).astype(np.int32))
        x, y, w, h = cv2.boundingRect(contour)
        # Score only the observed part. Never infer a silhouette edge from a crop.
        right, bottom = min(x + w, mask.shape[1]), min(y + h, mask.shape[0])
        x, y = max(x, 0), max(y, 0)
        w, h = right - x, bottom - y
        if w <= 0 or h <= 0:
            return 0.0, 0.0
        roi = np.s_[y : y + h, x : x + w]
        drawn = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(drawn, contour - np.array([x, y], np.int32), 1)
        pixels = drawn & valid[roi]
        area = int(np.count_nonzero(pixels))
        if area < 0.18 * cv2.contourArea(contour) or area < 32:
            return 0.0, 0.0
        intersection = int(np.count_nonzero(pixels & mask[roi]))
        scores.append(intersection / (count + area - intersection))
    return sum(scores) / len(scores), min(scores)


def _fit(thing, images, floor, prior=None):
    a = math.radians(thing.grip_yaw)
    c, s = math.cos(a), math.sin(a)
    axes = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])

    def score(v):
        if min(v[3:]) < 0.004:
            return 0.0, 0.0
        center = v[:3].copy()
        center[2] += v[5] / 2
        return _score((_CORNERS * v[3:]) @ axes + center, images)

    size = prior["size"] if prior else thing.size
    v = np.array(
        [*thing.center[:2], floor if floor is not None else thing.top - size[2], size[1], size[0], size[2]]
    )
    dims = [0, 1, 3, 4, 5] if not prior else ([0, 1, 2] if floor is None else [0, 1])

    def optimize(v):
        best = score(v)
        if prior and floor is not None:
            other = v.copy()
            other[:2] = prior["center"][:2]
            if score(other) > best:
                v, best = other, score(other)
        for step in (0.016, 0.008, 0.004, 0.002, 0.001, 0.0005):
            for _ in range(3):
                old = best
                for i in dims:
                    seed = v.copy()
                    for sign in (-1, 1):
                        candidate = seed.copy()
                        candidate[i] += sign * step
                        value = score(candidate)
                        if value > best:
                            v, best = candidate, value
                if best == old:
                    break
        return v, best

    initial = v.copy()
    v, best = optimize(v)
    if not prior and best[1] < 0.97:
        # A clipped lower edge can trade excess height for a narrow footprint.
        for factor in (0.5, 0.75, 1.25):
            seed = initial.copy()
            seed[5] *= factor
            candidate, value = optimize(seed)
            if value > best:
                v, best = candidate, value
    return {
        "center": [float(v[0]), float(v[1]), float(v[2] + v[5] / 2)],
        "size": [float(v[4]), float(v[3]), float(v[5])],
        "min_iou": round(best[1], 4),
        "mean_iou": round(best[0], 4),
        "views": len(images),
    }


def review(gaph, t, b, operation, result):
    key = (t.id, b.id)
    initial = operation == "stack"
    prior = gaph.box_priors.get(key)
    if initial:
        gaph.box_priors.pop(key, None)
    out = {
        "status": "needs_observation",
        "placement_consistent": None,
        "scope": "Upright rigid boxes, base on the same table. Mask consistency cannot establish contact.",
    }
    if not initial and (not prior or prior["step"] >= t.step):
        return dict(out, reason="need_pre_move_box_pair")
    if any(
        not _complete(x)
        or x.round
        or x.grip_yaw is None
        or _error(x) is None
        or (x.on or "").startswith("held")
        or set(x.masks) != set(x.views)
        for x in (t, b)
    ):
        return dict(out, reason="incomplete_or_held_boxes")
    if initial and (result["status"] != "estimated" or t.on != "table" or b.on != "table"):
        return dict(out, reason="need_clear_table_observations")
    if not initial and (t.label, b.label) != prior["labels"]:
        return dict(out, reason="identity_changed")
    floor = gaph.host.rig.table_z
    try:
        frames, recovered = _frames(gaph, t, b, None if initial else prior)
    except (KeyError, ValueError):
        return dict(out, reason="missing_calibration")
    if frames is None:
        return dict(out, reason="ambiguous_box_masks")
    out["colour_recovered_views"] = recovered
    for i, (name, x) in enumerate((("target", t), ("base", b))):
        try:
            images = _views(frames[i], frames[1 - i])
        except (KeyError, ValueError):
            return dict(out, reason="missing_calibration")
        if len(images) < 2:
            return dict(out, reason="need_two_visible_views", subject=name, available=list(x.views))
        row = _fit(x, images, floor if initial or x is b else None, None if initial else prior[name])
        out[name] = row
        if row["min_iou"] < 0.80 or row["mean_iou"] < 0.87:
            return dict(out, reason="poor_box_reprojection")
    if initial:
        gaph.box_priors[key] = {
            "colours": tuple(gaph.host.scene.records[x.id].colour for x in (t, b)),
            "step": t.step,
            "labels": (t.label, b.label),
            "target": deepcopy(out["target"]),
            "base": deepcopy(out["base"]),
            "uncertainty": _error(t) + _error(b),
        }
        return dict(out, status="calibrated", reason=None)

    def fitted(x, row):
        return replace(
            x,
            center_xyz=tuple(row["center"]),
            size=tuple(row["size"]),
            top=row["center"][2] + row["size"][2] / 2,
        )

    a, base = fitted(t, out["target"]), fitted(b, out["base"])
    geometry = _relation(a, base, operation, None, {})
    for field in ("status", "reason", "note", "support_consistent", "placement_consistent", "tolerance_m"):
        geometry.pop(field, None)
    out.update(geometry)
    margin = geometry["support_margin_m"]
    gap = a.top - a.size[2] - base.top
    tol = max(0.003, prior["uncertainty"] + _error(t) + _error(b))
    out.update(support_gap_m=gap, support_margin_m=margin, tolerance_m=tol, prior_step=prior["step"])
    if margin < -tol or gap > tol:
        return dict(out, status="estimated", placement_consistent=False, reason="gap_or_overhang")
    if gap < -tol or margin <= tol:
        return dict(out, reason="inconsistent_depth_or_edge")
    return dict(out, status="estimated", placement_consistent=True, reason=None)
