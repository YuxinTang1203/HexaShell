"""Compare motion of a registered outline when there are too few texture corners."""

import math

import cv2
import numpy as np


def boundary_vote(start, end, region, blocked, camera, close, now, unknown, mask):
    """Test two hypotheses on the same visible, high-contrast boundary samples.

    Only compare translations in the fixed head camera. The estimated depth is
    the jaw depth. Mask agreement alone cannot identify a grasped object.
    """
    if (
        mask.shape != start.shape
        or start.shape != end.shape
        or blocked.shape != end.shape
        or np.trace(close[:3, :3].T @ now[:3, :3]) < 1 + 2 * math.cos(math.radians(5))
    ):
        return unknown
    uv, depth = camera.project(np.array([close[:3, 3], now[:3, 3]]))
    if (
        not np.isfinite(uv).all()
        or np.min(depth) <= 0.02
        or abs(depth[0] / depth[1] - 1) > 0.15
    ):
        return unknown
    delta = uv[1] - uv[0]
    if np.linalg.norm(delta) < 8:
        return unknown
    # Erode the full outline, not the visible crop. Crop edges and the robot
    # silhouette are not observations of an object boundary.
    boundary = mask & ~cv2.erode(
        mask.astype(np.uint8), np.ones((3, 3), np.uint8)
    ).astype(bool)
    y, x = np.nonzero(boundary & region)
    if len(x) < 24:
        return unknown
    points = np.column_stack((x, y))
    shifted = np.rint((points - uv[0]) * (depth[0] / depth[1]) + uv[1]).astype(int)
    size = np.array(start.shape[::-1])
    valid = np.all(
        (points >= 4) & (points < size - 4) & (shifted >= 4) & (shifted < size - 4),
        axis=1,
    )
    src, dst = points[valid], shifted[valid]
    # Guard a neighbourhood of both edge hypotheses against occlusion.
    hidden = cv2.dilate(blocked.astype(np.uint8), np.ones((7, 7), np.uint8))
    visible = ~(hidden[src[:, 1], src[:, 0]] | hidden[dst[:, 1], dst[:, 0]]).astype(
        bool
    )
    src, dst = src[visible], dst[visible]
    if len(src) < max(24, 0.4 * len(x)):
        return unknown

    def gradients(image):
        smooth = cv2.GaussianBlur(image, (3, 3), 0)
        return np.stack(
            [cv2.Sobel(smooth, cv2.CV_32F, i, 1 - i) for i in (0, 1)], axis=-1
        )

    before, after = gradients(start), gradients(end)
    base = before[src[:, 1], src[:, 0]]
    norm = np.linalg.norm(base, axis=1)
    strong = norm >= 80
    if strong.sum() < max(24, len(src) * 0.5):
        return unknown
    src, dst, base, norm = src[strong], dst[strong], base[strong], norm[strong]
    # Require 2D spread. A single line carries no reliable tangential motion.
    if np.linalg.svd(src - src.mean(0), compute_uv=False)[-1] / math.sqrt(len(src)) < 3:
        return unknown

    def support(p):
        candidates = np.array(
            [
                after[p[:, 1] + j, p[:, 0] + i]
                for i in range(-2, 3)
                for j in range(-2, 3)
            ]
        )
        strength = np.linalg.norm(candidates, axis=2)
        dot = np.sum(candidates * base, axis=2)
        return (
            (dot > 0.85 * strength * norm) & (strength > np.maximum(65, 0.45 * norm))
        ).any(axis=0)

    moving, stationary = support(dst), support(src)
    for keep, reject, status in (
        (moving, stationary, "consistent"),
        (stationary, moving, "inconsistent"),
    ):
        if keep.mean() >= 0.75 and reject.mean() <= 0.25:
            return dict(
                status=status,
                method="boundary",
                samples=len(src),
                moving=int(moving.sum()),
                stationary=int(stationary.sum()),
            )
    return unknown
