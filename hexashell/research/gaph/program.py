"""Worker-side geometry programs shared by native previews and the AGP workspace."""

import itertools
from copy import copy
from collections import Counter

import numpy as np

from ...geometry import homogeneous
from ...motion.pose import rotation_of
from .constraints import check_constraints, operation_path


class ProgramMixin:
    def refine_grasp(self, xyz, yaw, *, start_xyz=None, gap_m=None, max_shift_m=0.03, center_along=False):
        """Try a bounded lateral correction of a vertical grasp using one connected multiview slice.

        Set center_along=True only for a locally symmetric region where a centered grasp is intended.
        Return a proposal only. The caller still owns target identity and path preview.
        """
        w = self._frozen()
        gap = w._section["open_gap_m"]
        if not 0 < max_shift_m <= gap / 2:
            raise ValueError("max_shift_m must be positive and at most half the full opening")
        point = np.asarray(xyz, float)
        angles = (90.0, yaw, 0.0)
        before = w.validate_grasp(point, angles, gap_m=gap_m, start_xyz=start_xyz)
        out = dict(
            status="needs_observation",
            revised=False,
            before=before,
            advice="Check target identity and actual path before moving.",
        )
        if len(w.cameras) < 2 or not w.pairs or not w._section.get("complete_views", True):
            return dict(out, reason="incomplete_views")
        section = w._grip_section(point, yaw, allow_offset=True)
        if section["status"] != "estimated":
            return dict(out, reason=section["reason"])
        candidate = np.asarray(section["centered_xyz"])
        along_shift = 0.0
        if center_along:
            # Parallel chords should agree about a local symmetry plane. A single
            # long chord could run through a protrusion on an otherwise short part.
            a = np.deg2rad(yaw)
            across = np.array([np.cos(a), np.sin(a), 0.0])
            along = np.array([-across[1], across[0], 0.0])
            radius = min(0.006, section["projected_width_m"] * 0.2)
            offsets = []
            for distance in (-radius, 0.0, radius):
                row = w._grip_section(candidate + distance * across, yaw + 90.0)
                if row["status"] != "estimated":
                    return dict(out, reason="cross_section_" + row["reason"])
                offsets.append(float((np.asarray(row["centered_xyz"]) - candidate) @ along))
            out["along_offsets_m"] = offsets
            error = w._section.get("error_m")
            if error is None or np.ptp(offsets) > max(0.002, 2 * error):
                return dict(out, reason="inconsistent_cross_sections")
            along_shift = float(np.median(offsets))
            if abs(along_shift) > error:
                corrected = w._grip_section(candidate + along_shift * along, yaw)
                if corrected["status"] != "estimated":
                    return dict(out, reason=corrected["reason"])
                candidate = np.asarray(corrected["centered_xyz"])
        delta = candidate - point
        shift = float(np.linalg.norm(delta))
        out["shift_m"] = shift
        if shift > max_shift_m:
            return dict(out, reason="correction_limit")
        start = None if start_xyz is None else (np.asarray(start_xyz, float) + delta).tolist()
        after = w.validate_grasp(candidate, angles, gap_m=gap_m, start_xyz=start)
        out["after"] = after
        if after["status"] != "estimated":
            return dict(out, status=after["status"], reason=after["reason"])
        if before["status"] == "estimated":
            gain = after["remaining_margin_m"] - before["remaining_margin_m"]
            align = abs(along_shift) > after["error_m"] and gain >= -after["error_m"]
        if before["status"] == "estimated" and (shift <= after["error_m"] or (gain <= 0 and not align)):
            return dict(
                out,
                status="estimated",
                reason="retain_original",
                xyz=point.tolist(),
                start_xyz=None if start_xyz is None else np.asarray(start_xyz, float).tolist(),
            )
        return dict(
            out,
            status="estimated",
            reason="cross_section_midpoint" if center_along else "section_midpoint",
            revised=True,
            xyz=candidate.tolist(),
            start_xyz=start,
        )

    def check_balance(self, contacts=None, normals=None, **kwargs):
        """Check conditional two-contact static equilibrium under explicit loads."""
        from .mechanics import check_balance

        self._check_current()
        return check_balance(contacts, normals, **kwargs)

    def check_constraints(self, poses, constraints, *, error_m=0.0, error_deg=0.0):
        """Check world-from-tool pose(s) against explicit geometric tolerances."""
        self._check_current()
        return check_constraints(poses, constraints, error_m=error_m, error_deg=error_deg)

    def operation_path(self, operation, origin, axis, **kwargs):
        """Generate world tool poses, hand poses and editable native waypoints. No motion."""
        self._check_current()
        return operation_path(operation, origin, axis, **kwargs)

    def _frozen(self):
        # One synchronous computation uses one consistent set of neighbour observations.
        w = copy(self)
        w._section = dict(self._section)
        if w._section.pop("live_scene", False):
            w._section["obstacles"] = self._check_current(scene=True)
        else:
            self._check_current()
        w._check_current = lambda: None
        return w

    def validate_trajectory(self, waypoints, *, obstacles=(), clearance_m=0.0015):
        """Sweep the gripper along linear translations and shortest rotations."""
        from .sweep import validate_trajectory

        data = self._frozen()._section
        return validate_trajectory(
            waypoints,
            obstacles=[*data.get("obstacles", ()), *obstacles],
            support_z=data.get("support_z"),
            tip_offset_m=data.get("tip_offset_m", 0.013),
            clearance_m=clearance_m,
        )

    def search_grasps(
        self,
        *,
        stations=None,
        angles=None,
        pitches=(90.0, 75.0, 60.0),
        yaws=None,
        rolls=(0.0,),
        approaches=(0.06,),
        retreat_axes=None,
        retreat_m=0.04,
        margin_m=0.003,
        constraints=(),
        limit=8,
    ):
        """Bounded 6-D contact search. Numeric triples are world xyz and pitch,yaw,roll in degrees.

        Supply explicit angle triples or a Cartesian grid. Each proposed withdrawal
        direction is a world vector. Results require IK and a current measurement.
        """
        w = self._frozen()
        params = w._section
        xyz = params.get("xyz")
        if stations is None:
            if xyz is None:
                xyz = params.get("center")
                if xyz is None:
                    raise ValueError("supply world XYZ stations")
            stations = [xyz]
            if params.get("top_z") is not None and params.get("support_z") is not None:
                stations += [
                    [*xyz[:2], z]
                    for z in np.linspace(params["support_z"] + 0.016, params["top_z"] - 0.005, 3)
                ]
        if yaws is None:
            yaws = np.arange(0.0, 180.0, 30.0) + (params.get("yaw") or 0.0)
        if angles is None:
            if len(pitches) * len(yaws) * len(rolls) > 2048:
                raise ValueError("split large orientation grids")
            angles = list(itertools.product(pitches, yaws, rolls))

        def triples(items):
            values = np.asarray(items, float)
            if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all() or not len(values):
                raise ValueError("expected nonempty N x 3 finite coordinates or angles")
            return np.unique(values, axis=0)

        points, rotations = triples(stations), triples(angles)
        directions = triples(retreat_axes) if retreat_axes is not None else None
        if directions is not None:
            norm = np.linalg.norm(directions, axis=1)
            if (norm < 1e-8).any() or not np.isfinite(norm).all():
                raise ValueError("nonzero retreat vectors required")
            directions /= norm[:, None]
        count = (
            len(points)
            * len(rotations)
            * len(approaches)
            * (len(directions) if directions is not None else 1)
        )
        if not 1 <= count <= 2048 or type(limit) is not int or not 1 <= limit <= 64:
            raise ValueError("use 1..2048 hypotheses and 1..64 results")
        if not 0 < retreat_m <= 1 or not 0 <= margin_m <= 0.1 or not all(0 < a <= 1 for a in approaches):
            raise ValueError("invalid approach, retreat or opening reserve")
        rejected, proposals = Counter(), []
        for point, angles in itertools.product(points, rotations):
            rot = rotation_of(*angles)
            constraint = check_constraints(
                homogeneous(rot, point), constraints, error_m=params.get("error_m") or 0.0
            )
            branches = len(approaches) * (len(directions) if directions is not None else 1)
            if constraint["status"] not in ("unchecked", "satisfied"):
                rejected["constraint_" + constraint["status"]] += branches
                continue
            fit = w.validate_grasp(point, angles)
            if fit["status"] != "estimated":
                rejected[fit["reason"]] += branches
                continue
            # Recompute at the proposed narrower opening, including centering and measurement error.
            gap = params["open_gap_m"] - 2 * (fit["remaining_margin_m"] - margin_m)
            if gap > params["open_gap_m"] + 1e-9:
                rejected["requested_margin"] += branches
                continue
            gap = min(params["open_gap_m"], gap)
            for distance in approaches:
                pre = point - rot[:, 0] * distance
                check = w.validate_grasp(point, angles, gap_m=gap, start_xyz=pre)
                axes = directions if directions is not None else [-rot[:, 0]]
                for axis in axes:
                    if check["status"] != "estimated":
                        rejected[check["reason"]] += 1
                        continue
                    params_pose = dict(
                        pitch=float(angles[0]), yaw=float(angles[1]), roll=float(angles[2]), path="line"
                    )
                    proposals.append(
                        dict(
                            pregrasp=dict(params_pose, xyz=pre.tolist()),
                            contact=dict(params_pose, xyz=point.tolist()),
                            retreat=dict(params_pose, xyz=(point + axis * retreat_m).tolist()),
                            opening_m=gap,
                            grasp_check=check,
                            constraints=constraint,
                            approach_m=float(distance),
                            available_margin_m=fit["remaining_margin_m"],
                        )
                    )
        proposals.sort(
            key=lambda p: (
                -p["grasp_check"]["bilateral_samples"],
                -p["available_margin_m"],
                -p["grasp_check"]["clearance_m"],
                p["approach_m"],
            )
        )
        return dict(
            status="estimated" if proposals else "needs_revision",
            evaluated=count,
            feasible=len(proposals),
            candidates=proposals[:limit],
            rejections=dict(rejected),
            scope="Mask and hand geometry only. Check IK, actual opening and held object before retreat.",
        )
