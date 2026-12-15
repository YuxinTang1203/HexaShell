"""Inspect outer silhouette directions on an existing GAPH mask workspace.

The border of a projected hull provides no inner contour, thickness, contact,
or free-space guarantee. No positions or motion arguments leave this module.
"""

import math

import numpy as np

from ...motion.driver import REACH_M


def _normal(direction, tangent, inside, visible, spacing, span, error):
    """Fit a local line only where a visible boundary persists over height."""
    # Dimensions are height x transverse line x distance from the fitted center.
    # A clipped camera or a robot outline cannot stand in for the object edge.
    if not inside.any(axis=-1).all():
        return None
    edge = inside.shape[-1] - 1 - inside[..., ::-1].argmax(axis=-1)
    radius = max(2, math.ceil(error / spacing))
    if edge.min() < radius or edge.max() + radius >= inside.shape[-1]:
        return None
    neighborhood = edge[..., None] + np.arange(-radius, radius + 1)
    if not np.take_along_axis(visible, neighborhood, axis=-1).all():
        return None
    if not np.take_along_axis(inside, neighborhood[..., : radius + 1], axis=-1).all():
        return None
    distances = (edge + 0.5) * spacing
    residual = distances[:, 1] - (distances[:, 0] + distances[:, 2]) / 2
    if np.abs(residual).max() > error + spacing:
        return None  # Corner, discontinuity, or different pieces of the target.
    slopes = (distances[:, 2] - distances[:, 0]) / (2 * span)
    if np.abs(slopes).max() > 1 or np.ptp(slopes) > (error + 2 * spacing) / span:
        return None
    normal = direction - np.median(slopes) * tangent
    return round(math.degrees(math.atan2(normal[1], normal[0]))) % 180


def edge_advice(workspace, geometry, size, error):
    """Sample only the current registered masks. Never create a grasp candidate."""
    x, y, _, z, _ = geometry
    if not workspace.pairs or not 0 <= error <= REACH_M:
        return None
    extent = math.hypot(*size[:2]) / 2 + 2 * error
    span = min(0.02, min(size[:2]) / 5)
    if span <= 2 * error or not math.isfinite(extent) or extent <= 0:
        return None
    # A bounded set of radial lines near the contact plane. Derive yaw from
    # the observed local slope, not from the whole object's box or label.
    directions = np.array(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]
    )
    tangents = np.cross([0.0, 0.0, 1.0], directions)
    distances = np.linspace(0.0, extent, 129)
    points = (
        np.array([x, y, z])
        + directions[:, None, None, None, :] * distances[:, None]
        + tangents[:, None, None, None, :] * np.array([-span, 0.0, span])[:, None, None]
        + np.array([-error, 0.0, error])[:, None, None, None]
        * np.array([0.0, 0.0, 1.0])
    )
    # Reuse the exact camera convention, identity masks and robot occlusions
    # used by grip_section. A projected point must be in every view.
    inside = np.ones(points.shape[:-1], dtype=bool)
    visible = np.ones_like(inside)
    for cam in workspace.cameras:
        projected = workspace.project(cam, points.reshape(-1, 3))
        inside &= projected["valid"].reshape(inside.shape)
        visible &= np.isin(projected["reason"], ["", "outside_mask"]).reshape(
            inside.shape
        )
    axes = {}
    for i, side in enumerate(("+x", "-x", "+y", "-y")):
        yaw = _normal(
            directions[i], tangents[i], inside[i], visible[i], distances[1], span, error
        )
        if yaw is not None:
            axes[side] = yaw
    if not axes:
        return None
    return {
        "grade": "conditional_mask_edges",
        "z_m": z,
        "edge_normal_yaw_deg": axes,
        "scope": "Inspect only. World sides at assumed height. Vertical closure 0 deg along X, "
        "90 along Y. Outer edge only. Verify inner surface, finger clearance and identity.",
    }
