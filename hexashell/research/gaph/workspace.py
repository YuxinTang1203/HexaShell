# Adapted from PyRUA-Lean for the HexaShell worker.
# Copyright 2026 PyRUA-Lean Contributors. Licensed under Apache-2.0.
"""Calibrated batch operations for one versioned GAPH observation.

Pixels are (row, column), world distances are metres. The caller supplies a
freshness guard. No policy-facing output is added to the evidence store.
"""

from collections.abc import Callable
from itertools import combinations

import numpy as np

from . import estimates, spatial
from .program import ProgramMixin
from .calibration import View, triangulate_point


def _rows(values, size):
    array = np.asarray(values, dtype=float)
    if array.ndim == 1 and array.size in (0, size):
        array = array.reshape(-1, size)
    if array.ndim != 2 or array.shape[1] != size:
        raise ValueError(f"Expected one point or an N x {size} array")
    return array


def _classify(frame, rc, reason, *, require_mask=True):
    """Keep row identity even for invalid inputs. Never clip to a valid target pixel."""
    view, mask, robot = frame
    # Pixel centres are integers. Use the actual nearest pixel for fractional input.
    ij = np.floor(rc + 0.5)
    inside = np.all((ij >= 0) & (ij < view.shape), axis=1)
    reason[~inside & (reason == "")] = "outside_image"
    rows, cols = ij[inside].astype(np.intp).T
    on_target = np.zeros(len(rc), dtype=bool)
    blocked = np.zeros(len(rc), dtype=bool)
    on_target[inside] = mask[rows, cols]
    blocked[inside] = robot[rows, cols]
    reason[blocked & (reason == "")] = "robot_occluded"
    if require_mask:
        reason[~on_target & (reason == "")] = "outside_mask"
    return dict(rc=rc, in_mask=on_target, robot=blocked, valid=reason == "", reason=reason)


class MinimalWorkspace:
    """Copied mask, camera and support data for local NumPy computations.

    By default valid means in front of the camera, inside the image and
    instance mask, outside the robot mask. For free-space hypotheses
    require_mask=False skips only the instance test. No operation establishes contact.
    All operations preserve input order and return arrays, even for one point.
    """

    def __init__(self, frames, center, snapshot_id, *, check_current: Callable[[], None], section=None):
        self._check_current = check_current
        self.snapshot_id = snapshot_id
        self._section = dict(section or {})
        self._frames = {}
        for name, frame in frames.items():
            mask = np.array(frame["mask"], dtype=bool, copy=True)
            robot = np.array(frame["robot"], dtype=bool, copy=True)
            if mask.shape != robot.shape or mask.ndim != 2:
                raise ValueError("mask_calibration_shape_mismatch")
            view = View(frame["k"], frame["pose"].copy(), mask.shape)
            self._frames[name] = view, mask, robot
        self._pairs = self._legal_pairs(center)

    def _legal_pairs(self, center):
        """Order synchronized camera pairs by parallax. Require at least five degrees."""
        if center is None or not np.isfinite(center).all():
            return {}
        pairs = []
        for a, b in combinations(self._frames, 2):
            views = (self._frames[a][0], self._frames[b][0])
            rays = [np.asarray(center) - v.pos for v in views]
            scale = np.linalg.norm(rays[0]) * np.linalg.norm(rays[1])
            if scale <= 0 or any(v.project(center)[2] <= 0 for v in views):
                continue
            sin = np.linalg.norm(np.cross(*rays)) / scale
            if sin >= np.sin(np.deg2rad(5.)):
                pairs.append((float(sin), a, b))
        return {f"{a}:{b}": (a, b) for _, a, b in sorted(pairs, reverse=True)}

    def _frame(self, camera):
        # Keep existing AGP names, and accept HexaShell's short names as aliases.
        return self._frames[camera if camera in self._frames else "cam_" + camera]

    @property
    def cameras(self):
        """Names of registered cameras with target masks in this snapshot."""
        self._check_current()
        return tuple(self._frames)

    @property
    def sources(self):
        """Minimal AGP never registers inferred geometry as measured points."""
        self._check_current()
        return {}

    # Preserve explicit failures for legacy scripts. Minimal AGP has no
    # registered point sources and no controller for grasp-section queries.
    def points(self, source):
        self._check_current()
        raise KeyError(source)

    def _samples(self, points):
        self._check_current()
        if isinstance(points, str):
            raise KeyError(points)
        return points

    def fit_axis(self, points):
        """Fit a principal axis to N x 3 world points. DEGENERATE means no unique direction."""
        return estimates.fit(self._samples(points), plane=False)

    def fit_plane(self, points):
        """Fit a plane to N x 3 world points. direction is its unit normal when status is OK."""
        return estimates.fit(self._samples(points), plane=True)

    def extent(self, points, direction):
        """Projected min_m, max_m, span_m and projections_m along a 3-D direction."""
        return estimates.extent(self._samples(points), direction)

    def slice_points(self, points, direction, low, high):
        """Select an inclusive quantile range [low, high] in [0, 1] and retain row indices."""
        return estimates.slice_points(self._samples(points), direction, low, high)

    def check_sections(self, hypotheses):
        """Reserved for non-minimal profiles with an explicit grasp query."""
        self._check_current()
        raise ValueError("requires_grasp_query")

    def search_sections(self, *, yaws=None, pitches=None, stations=None, target_region=None, limit=None):
        """Reserved for non-minimal profiles with an explicit grasp query."""
        self._check_current()
        raise ValueError("requires_grasp_query")

    def mask(self, camera):
        """Copy of the associated instance mask with robot pixels removed."""
        self._check_current()
        _, mask, robot = self._frame(camera)
        return mask & ~robot

    def pixels(self, camera):
        """All usable pixels of this target, as an N x 2 row,column array."""
        return np.argwhere(self.mask(camera))

    def rays(self, camera, rc, *, require_mask=True):
        """World origin and N x 3 directions, scaled per metre of optical depth."""
        self._check_current()
        frame = self._frame(camera)
        view = frame[0]
        rc = _rows(rc, 2)
        reason = np.where(np.isfinite(rc).all(axis=1), "", "nonfinite").astype(object)
        result = _classify(frame, rc, reason, require_mask=require_mask)
        valid = result["valid"]
        direction = np.full((len(rc), 3), np.nan)
        direction[valid] = view.rays(*rc[valid].T)
        return dict(**result, origin=view.pos.copy(), direction=direction, grade="CALIBRATED_RAY")

    @property
    def pairs(self):
        """Available stereo pair IDs and their ordered cameras."""
        self._check_current()
        return self._pairs.copy()

    def triangulate(self, pair_id, rc_a, rc_b, *, require_mask=True):
        """Test hypothesized pixel pairs, without installing a measured source.

        Each row keeps its own mask, parallax and reprojection diagnostics. The
        uncertainty is conditional on a correct match and two-pixel noise.
        """
        self._check_current()
        if pair_id not in self._pairs:
            raise ValueError("choose_a_legal_pair_id")
        a, b = self._pairs[pair_id]
        left, right = _rows(rc_a, 2), _rows(rc_b, 2)
        if len(left) != len(right) or not 1 <= len(left) <= 64:
            raise ValueError("expected_1_to_64_aligned_pixel_pairs")
        views = [self._frames[name][0] for name in (a, b)]
        reason = np.full(len(left), "", dtype=object)
        for name, view, pixels in zip((a, b), views, (left, right)):
            rejected = self.rays(name, pixels, require_mask=require_mask)["reason"]
            rejected[(rejected == "") & ~np.all((pixels >= 0) & (pixels < view.shape), axis=1)] = "outside_image"
            bad = (reason == "") & (rejected != "")
            reason[bad] = rejected[bad]
        xyz = np.full((len(left), 3), np.nan)
        std = np.full_like(xyz, np.nan)
        errors = np.full_like(left, np.nan)
        angles = np.full(len(left), np.nan)
        for i in np.flatnonzero(reason == ""):
            fit = triangulate_point(views, [left[i], right[i]], pixel_sigma_px=2.,
                                    min_ray_angle_deg=5., max_reprojection_px=4., max_std_m=.02)
            diagnostics = fit.get("diagnostics", {})
            angles[i] = diagnostics.get("ray_angle_deg", np.nan)
            errors[i] = diagnostics.get("reprojection_error_px", np.nan)
            std[i] = diagnostics.get("std_xyz_m", np.nan)
            if fit["status"] == "ok":
                xyz[i] = fit["xyz_m"]
            else:
                reason[i] = fit["reason"]
        return dict(grade="CONDITIONAL_CORRESPONDENCE", xyz=xyz, valid=reason == "", reason=reason,
                    ray_angle_deg=angles, reprojection_px=errors, conditional_std_m=std)

    def on_plane(self, camera, rc, z, *, require_mask=True):
        """Intersect selected rays with an assumed horizontal world plane at z metres.

        This returns hypotheses only. The intersection must be forward along the ray,
        including for wrist cameras looking upwards. Invalid rows keep NaN coordinates.
        """
        if np.ndim(z) != 0 or not np.isfinite(float(z)):
            raise ValueError("expected_finite_plane_height_m")
        z = float(z)
        rays = self.rays(camera, rc, require_mask=require_mask)
        origin, direction = rays["origin"], rays["direction"]
        dz = direction[:, 2]
        reason = rays["reason"]
        parallel = np.abs(dz) < 1e-9
        reason[rays["valid"] & parallel] = "parallel_to_plane"
        depth = np.full(len(dz), np.nan)
        np.divide(z - origin[2], dz, out=depth, where=rays["valid"] & ~parallel)
        reason[depth <= 1e-9] = "behind_camera"
        valid = reason == ""
        depth[~valid] = np.nan
        xyz = origin + direction * depth[:, None]
        return dict(rc=rays["rc"], in_mask=rays["in_mask"], robot=rays["robot"],
                    valid=valid, reason=reason, grade="CONDITIONAL_PLANE",
                    xyz=xyz, z_m=z, depth_m=depth)

    def project(self, camera, xyz, *, expected_rc=None):
        """Project world XYZ to row,column and test target and occlusion masks.

        Off-target projections retain their pixel coordinates for diagnosis.
        With corresponding image pixels, error_px gives the per-row distance
        including off-mask projections. A small distance cannot verify depth.
        """
        self._check_current()
        result = project_rows(self._frame(camera), xyz)
        if expected_rc is not None:
            pixels = _rows(expected_rc, 2)
            if pixels.shape != result["rc"].shape:
                raise ValueError("expected_aligned_pixel_rows")
            error = np.full(len(pixels), np.nan)
            finite = np.isfinite(pixels).all(axis=1) & np.isfinite(result["rc"]).all(axis=1)
            error[finite] = np.linalg.norm(result["rc"][finite] - pixels[finite], axis=1)
            result["error_px"] = error
        return result


class GeometryWorkspace(ProgramMixin, MinimalWorkspace):
    """Conditional geometry and local mask sections on a versioned observation."""

    def visual_hull(self, low, high, *, spacing=.004):
        """Intersect registered silhouettes in a world XYZ box, at most 262144 cells.

        Returns voxel centres (points), their visible boundary subset (surface),
        and grid diagnostics. Unknown cells are neither occupied nor proven empty.
        No height, cavity, depth or physical contact follows from mask overlap alone.
        """
        self._check_current()
        if not self._pairs:
            return dict(status="unknown", reason="insufficient_parallax",
                        grade="CONDITIONAL_VISUAL_HULL", points=np.empty((0, 3)), surface=np.empty((0, 3)))
        return spatial.visual_hull(self._frames, project_rows, low, high, spacing)

    def features(self, low, high, *, axis=(0, 0, 1), spacing=.004, points=None, error_m=None):
        """Inspect a box rotated about its centre so local Z follows axis.

        Use registered silhouettes for holes, entrances, loops and extensions.
        With caller-supplied surface points, estimate relief relative to the
        median observed height. Missing samples never count as holes.
        """
        from .features import features

        self._check_current()
        if points is None and not self._pairs:
            return {"status": "unknown", "reason": "insufficient_parallax", "candidates": []}
        if error_m is None:
            error_m = self._section.get("error_m") or 0.
        result = features(self._frames, project_rows, low, high, spacing, axis, points, error_m)
        result.setdefault("candidates", [])
        return result

    def tool_ends(self, points, *, axis=None, fraction=.15):
        """Two extremal regions of a shape. The caller selects the functional end."""
        from .features import tool_ends

        return tool_ends(self._samples(points), axis, fraction)

    def motion_axis(self, track, *, error_m=.002):
        """Estimate translation or rotation of one world landmark tracked in order."""
        from .features import motion_axis

        return motion_axis(self._samples(track), error_m)

    def surface_frame(self, points, *, toward=None, tangent=None):
        """Plane frame with local +Z toward a world point, +X along a projected direction.

        Columns of axes are world unit vectors. With no hints the normal sign
        and in-plane rotation use deterministic conventions, not observed features.
        """
        return spatial.surface_frame(self._samples(points), toward, tangent)

    def keypoints(self, points, *, frame=None):
        """Box centre, centroid, extents and sample extrema along the frame axes."""
        return spatial.keypoints(self._samples(points), frame)

    def relation(self, points, reference, *, frame=None):
        """Target minus reference, per-axis signed box overlap and containment margins."""
        return spatial.relation(self._samples(points), reference, frame)

    def fit_circle(self, points):
        """Fit a 3-D rim. Inspect angular coverage and RMS error before using its radius."""
        return spatial.fit_circle(self._samples(points))

    def fit_cylinder(self, points, axis=None):
        """Fit a side-wall sample along a specified axis or test three principal directions."""
        return spatial.fit_cylinder(self._samples(points), axis)

    def check_sections(self, hypotheses):
        """Check 1–128 dict(xyz=..., yaw=...) in order. No IK or motion."""
        self._check_current()
        if not 1 <= len(hypotheses) <= 128:
            raise ValueError("expected_1_to_128_sections")
        return [self._grip_section(h["xyz"], h["yaw"]) for h in hypotheses]

    def search_sections(self, *, yaws=None, pitches=None, stations=None, target_region=None, limit=None):
        """Rank up to 128 world XYZ station × yaw combinations by one-sided margin.

        Only vertical approaches are modeled. Optional [low, high] restricts
        station centres, not the physical jaws. checks retains rejected probes.
        """
        self._check_current()
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError("expected_positive_section_limit")
        if pitches is not None and (np.size(pitches) != 1 or not np.all(np.asarray(pitches) == 90)):
            raise ValueError("only_vertical_sections_supported")
        if stations is None:
            stations = self._section.get("xyz")
            if stations is None:
                raise ValueError("supply_world_xyz_stations")
        xyz = _rows(stations, 3)
        if target_region is not None:
            low, high = _rows(target_region, 3)
            if not np.isfinite([low, high]).all() or np.any(low > high):
                raise ValueError("expected_ordered_finite_bounds")
            xyz = xyz[np.all((xyz >= low) & (xyz <= high), axis=1)]
        angles = np.arange(0., 180., 15.) if yaws is None else np.atleast_1d(np.asarray(yaws, dtype=float))
        if angles.ndim != 1 or not 1 <= len(angles) * len(xyz) <= 128:
            raise ValueError("expected_1_to_128_sections")
        probes = [dict(xyz=p.tolist(), yaw=float(y)) for p in xyz for y in angles]
        checks = [self._grip_section(**h) for h in probes]
        feasible = [i for i, row in enumerate(checks)
                    if row["status"] == "estimated" and row["min_side_margin_m"] > 0]
        best = sorted(feasible, key=lambda i: -checks[i]["min_side_margin_m"])[:limit]
        return dict(hypotheses=[probes[i] for i in best], indices=best, probes=probes, checks=checks)

    def validate_grasp(self, xyz, angles, *, gap_m=None, start_xyz=None, obstacles=None):
        """Check a proposed contact and optional straight approach against calibrated views.

        Angles are pitch, yaw, roll in degrees. Additional obstacles supplement measured
        boxes. A projected fit cannot certify physical support or reachability.
        """
        from .validation import validate_grasp

        data = self._section
        gap = data.get("open_gap_m")
        if gap_m is not None:
            gap = float(gap_m)
            if not np.isfinite(gap) or gap <= 0 or gap > data["open_gap_m"] + 1e-9:
                raise ValueError("gap_m outside gripper range")
        return validate_grasp(self, xyz, angles, gap_m=gap, error_m=data.get("error_m"),
                              support_z=data.get("support_z"), top_z=data.get("top_z"),
                              start_xyz=start_xyz, tip_offset_m=data.get("tip_offset_m", .013),
                              obstacles=() if obstacles is None else obstacles)

    def grip_section(self, xyz=None, yaw=None):
        """One horizontal slice of the projected visual hull, at a proposed closing line.

        Defaults to Fast contact XYZ (world metres) and the measured closing yaw
        (degrees). Positive yaw rotates from world +x towards +y. The observed
        interval must contain the supplied point, with visible mask boundaries
        on both sides. The returned width and midpoint depend on the assumed
        height and segmentation. They do not establish depth, real finger clearance,
        surface contact, reachability or object identity. This never edits a plan.
        """
        self._check_current()
        return self._grip_section(xyz, yaw)

    def _grip_section(self, xyz, yaw, *, allow_offset=False):
        xyz = self._section.get("xyz") if xyz is None else xyz
        yaw = self._section.get("yaw") if yaw is None else yaw
        gap = self._section.get("open_gap_m")
        result = dict(status="unknown", grade="CONDITIONAL_MASK_SECTION", reason=None,
                      camera_count=len(self._frames), open_gap_m=gap, projected_width_m=None,
                      centered_xyz=None, opening_margin_m=None)
        if xyz is None or yaw is None:
            return dict(result, reason="supply_xyz_and_yaw")
        point = np.asarray(xyz, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all() or np.ndim(yaw) or not np.isfinite(float(yaw)):
            raise ValueError("expected_finite_world_xyz_and_yaw_degrees")
        if not self._frames or gap is None:
            return dict(result, reason="missing_masks_or_opening")
        angle = np.deg2rad(float(yaw))
        axis = np.array([np.cos(angle), np.sin(angle), 0.])
        # Probe one opening to each side at <=0.5 mm intervals. This is sampling
        # spacing, not measurement precision. Never treat a clipped ray as an edge.
        half = int(np.ceil(gap / .0005))
        offsets = np.linspace(-gap, gap, 2 * half + 1)
        points = point + offsets[:, None] * axis
        reasons = np.stack([project_rows(frame, points)["reason"] for frame in self._frames.values()])
        inside = (reasons == "").all(axis=0)
        if not inside[half] and allow_offset and inside.any():
            # A missing mask hit can be a biased seed. An occluder or camera
            # boundary between that seed and the section is not free space.
            idx = np.flatnonzero(inside)
            corridor = reasons[:, min(half, idx[0]):max(half, idx[-1])+1]
            if not np.isin(corridor, ["", "outside_mask"]).all():
                return dict(result, reason="occluded_search_interval")
        elif not inside[half]:
            rejected = {cam: reason for cam, reason in zip(self._frames, reasons[:, half]) if reason}
            return dict(result, reason="center_not_visible_in_all_masks", rejected_views=rejected,
                        note="Check the selected point and assumed height. A hidden point may need a new view.")
        indices = np.flatnonzero(inside)
        lo, hi = int(indices[0]), int(indices[-1])
        if not lo or hi == len(inside) - 1:
            return dict(result, reason="section_exceeds_probe")
        if not inside[lo:hi+1].all():
            return dict(result, reason="disconnected_or_occluded")
        edges = reasons[:, [lo-1, hi+1]]
        if not np.isin(edges, ["", "outside_mask"]).all():
            rejected = {cam: [r for r in pair if r not in ("", "outside_mask")]
                        for cam, pair in zip(self._frames, edges) if any(r not in ("", "outside_mask") for r in pair)}
            return dict(result, reason="edge_clipped_or_occluded", rejected_views=rejected,
                        note="An image boundary or robot occlusion cannot establish a finger edge.")
        if lo == hi:
            return dict(result, reason="insufficient_mask_support")
        left = (offsets[lo-1] + offsets[lo]) / 2
        right = (offsets[hi] + offsets[hi+1]) / 2
        width = float(right - left)
        midpoint = point + (right + left) / 2 * axis
        return dict(result, status="estimated", projected_width_m=width, centered_xyz=midpoint.tolist(),
                    opening_margin_m=gap - width, min_side_margin_m=float(gap / 2 - max(-left, right)),
                    note="Mask slice only. min_side_margin_m uses the requested center. No grip verification.")


def project_rows(frame, xyz):
    """One camera convention for policy queries and host preview diagnostics."""
    points = _rows(xyz, 3)
    finite = np.isfinite(points).all(axis=1)
    reason = np.where(finite, "", "nonfinite").astype(object)
    depth = np.full(len(points), np.nan)
    rc = np.full((len(points), 2), np.nan)
    row, col, optical_depth = frame[0].project(points[finite])
    depth[finite] = optical_depth
    reason[depth <= 1e-9] = "behind_camera"
    forward = optical_depth > 1e-9
    rc[depth > 1e-9] = np.column_stack((row[forward], col[forward]))
    return dict(**_classify(frame, rc, reason), depth_m=depth, grade="CALIBRATED_PROJECTION")
