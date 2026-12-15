"""Advisory geometry for native motions. No changes to intent, driver or carry state."""

from copy import deepcopy
from dataclasses import dataclass, field
import math

from ...errors import Refused
from ...motion.driver import BLOCK_LAG_M, REACH_DEG, REACH_M, MotionError
from ...motion.pose import angles_of
from ...geometry import angle_between
from ...robot.host import point_of
from ...robot.results import NotFound, Thing
from .arrival import _errors
from .query import _complete, _open_gap
from .workspace import GeometryWorkspace


@dataclass
class Observation:
    thing: Thing
    version: int
    measurement_id: str | None
    plans: dict = field(default_factory=dict)

    def near(self, xyz):
        t = self.thing
        if not t.top - t.size[2] - REACH_M <= xyz[2] <= t.top + 0.09 + REACH_M:
            return False
        dx, dy = xyz[0] - t.center_xyz[0], xyz[1] - t.center_xyz[1]
        if t.round or t.grip_yaw is None:
            return math.hypot(dx, dy) <= max(t.size[:2]) / 2 + REACH_M
        a = math.radians(t.grip_yaw)
        across = dx * math.cos(a) + dy * math.sin(a)
        along = dy * math.cos(a) - dx * math.sin(a)
        return abs(across) <= t.size[1] / 2 + REACH_M and abs(along) <= t.size[0] / 2 + REACH_M

    def closest(self, arm, stage, xyz, angles):
        choices = []
        for name, plan in self.plans.items():
            pose = plan[stage]
            if pose["arm"] == arm:
                distance, degrees = _errors(xyz, angles, pose)
                choices.append(
                    (
                        distance / BLOCK_LAG_M + degrees / REACH_DEG,
                        name.startswith("fast"),
                        name,
                        distance,
                        degrees,
                    )
                )
        if not choices:
            return dict(candidate=None)
        _, _, name, distance, degrees = min(choices)
        return dict(
            candidate=name,
            delta_mm=round(distance * 1000, 2),
            delta_deg=round(degrees, 2),
            pose_match=distance <= BLOCK_LAG_M and degrees <= REACH_DEG,
        )


@dataclass
class Review:
    report: dict
    observation: Observation | None = None
    workspace: GeometryWorkspace | None = None


def _warning(reason, advice):
    return Review(dict(status="needs_observation", reason=reason, advice=advice))


def _check(workspace, point, angles, gap, start=None):
    if gap <= 0:
        return dict(
            status="needs_revision", reason="closed_gap", advice="Open the empty hand before descending."
        )
    return workspace.validate_grasp(point, angles, gap_m=gap, start_xyz=start)


class NativeGraspReview:
    """Per-episode snapshots. Only one clean hover may carry a frozen section into a descent."""

    def __init__(self, gaph, log):
        self.gaph = gaph
        self.log = log
        self.driver = gaph.host.driver
        self.current = {}
        self.hover = {}
        self.pending = {}

    def clear(self, *, clear_measurements=True):
        self.hover.clear()
        self.pending.clear()
        if clear_measurements:
            self.current.clear()

    def observe(self, thing, row):
        self.hover.clear()
        self.current.pop(thing.id, None)
        if not row["current"]:
            if not thing.id:
                self.current.clear()
            return
        if _complete(thing) and not (thing.on or "").startswith("held by"):
            item = Observation(thing, row["version"], row["source"].get("measurement_id"))
            self.current[thing.id] = item
            # Measuring another Thing must not erase this inexpensive reference.
            # Do not launch an IK search for every possible target.
            if not thing.warning and len(thing.masks) >= 2:
                plan = self.gaph.fast_plan(thing)
                if plan:
                    item.plans["fast"] = plan

    def remember(self, result):
        if result.get("operation") != "grasp":
            return
        item = self.current.get(result.get("instance_id"))
        if item and self.gaph.is_current(item.thing):
            arm = result.get("arm")
            for key in list(item.plans):
                if key.startswith(f"ranked_{arm}_"):
                    del item.plans[key]
            for i, plan in enumerate(result.get("candidates", []), 1):
                key = f"ranked_{plan['contact']['arm']}_{i}"
                item.plans[key] = deepcopy(plan)

    def searched(self, result):
        item = self.current.get(result["instance_id"])
        if item and self.gaph.is_current(item.thing):
            for key in list(item.plans):
                if key.startswith("search_"):
                    del item.plans[key]
            for i, plan in enumerate(result["candidates"], 1):
                item.plans[f"search_{plan['arm']}_{i}"] = {
                    key: deepcopy(plan[key]) for key in ("pregrasp", "contact")
                }

    def fast(self, identity, plan):
        for key, item in self.current.items():
            if str(key) == str(identity) and plan and self.gaph.is_current(item.thing):
                item.plans["fast_" + plan["contact"]["arm"]] = deepcopy(plan)

    def before(self, name, params, focus, choice):
        self.pending.clear()
        if name not in ("goto", "both") or choice or focus.get("operation", "grasp") != "grasp":
            return
        if not self.current and not self.hover:
            return
        for arm in self.gaph.host.rig.arms:
            spec = params.get(arm) if name == "both" else params if params.get("arm") == arm else None
            if not isinstance(spec, dict) or spec.get("contact") or self.driver.holding(arm) is not False:
                continue
            if spec.get("xyz") is None and spec.get("by") is None:
                continue
            try:
                xyz = point_of(spec["xyz"]) if spec.get("xyz") is not None else None
                args = {k: spec.get(k) for k in ("by", "pitch", "yaw", "roll", "grip")}
                start, point, _, grip, _, target = self.driver.resolve_pose(arm, xyz, **args)
            except (Refused, NotFound, MotionError, TypeError, ValueError, OverflowError):
                continue  # Leave malformed commands to the native driver.
            if grip is not None and grip <= 0.05:
                continue
            angles = angles_of(target[:3, :3])
            if not all(map(math.isfinite, angles)):
                continue
            linear = (
                spec.get("path") == "line"
                and angle_between(start[:3, :3], target[:3, :3]) < math.radians(1.0)
                and (grip is None or abs(self.driver.now.arms[arm].gripper - grip) < 0.01)
            )
            review = self._review(arm, point, angles, grip, start[:3, 3], focus, linear)
            if review:
                self.pending[arm] = review
                self.log(
                    dict(
                        kind="gaph_preflight",
                        arm=arm,
                        step=self.gaph.host.snap.step,
                        dry_run=bool(params.get("dry_run")),
                        xyz=point.tolist(),
                        angles=list(angles),
                        **review.report,
                    )
                )

    def _review(self, arm, point, angles, grip, start, focus, linear):
        if focus.get("arm") not in (None, arm):
            return None
        prior = self.hover.get(arm)
        if prior and prior[0] == self.gaph.host.snap.step:
            item, workspace = prior[1:]
            if not item.near(point) or point[2] >= start[2]:
                return None
        else:
            prior = None
            matches = [
                o
                for o in self.current.values()
                if self.gaph.is_current(o.thing)
                and (o.near(point) or o.closest(arm, "pregrasp", point, angles).get("pose_match"))
            ]
            if not matches:
                stale = [
                    r["instance_id"]
                    for r in self.gaph.map.view()["objects"]
                    if r["requires_measurement"]
                    and r["state"] != "carried"
                    and math.dist(point[:2], r["center"][:2]) <= math.hypot(*r["size"][:2]) / 2 + REACH_M
                    and abs(point[2] - r["center"][2]) <= r["size"][2] / 2 + 0.10
                ]
                if stale:
                    warning = _warning("stale_geometry", "Remeasure nearby objects before closing.")
                    warning.report["refresh_ids"] = stale
                    return warning
                return None
            if len(matches) > 1:
                return _warning(
                    "overlapping_targets", "Inspect overlapping objects and remeasure before closing."
                )
            (item,) = matches
            t = item.thing
            if t.warning or len(t.masks) < 2 or set(t.views) != set(t.masks):
                return _warning("insufficient_views", "Remeasure with clear, consistent views.")
            try:
                data = self.gaph._workspace(t, None)
                data["section"].update(self.gaph.scene_constraints(t))
                workspace = GeometryWorkspace(**data, check_current=lambda: None)
            except (KeyError, ValueError):
                return _warning("unregistered_views", "Refresh the registered views.")
            if len(workspace.cameras) != len(t.masks) or not workspace.pairs:
                return _warning("insufficient_parallax", "Check a different view before closing.")
        t = item.thing
        if focus and focus["instance_id"] != t.id:
            return _warning("target_mismatch", "Command is near another object. Verify the intended target.")
        stage = "pregrasp" if point[2] > t.top + REACH_M else "contact"
        if prior and stage != "contact":
            return None
        report = dict(
            instance_id=t.id,
            version=item.version,
            measurement_id=item.measurement_id,
            measurement_step=t.step,
            stage=stage,
            basis="prior_hover" if prior else "current",
            **item.closest(arm, stage, point, angles),
        )
        if stage == "pregrasp":
            report.update(status="hover", advice="Check the contact leg separately.")
        else:
            gap = _open_gap(self.driver, arm)
            if grip is not None:
                gap = min(gap, self.driver.rig.gripper.gap(grip, False))
            report.update(_check(workspace, point, angles, gap, start if linear else None))
        return Review(report, item, workspace)

    def after(self, record, step, value):
        if record["stateful"]:
            self.current.clear()
            self.hover.clear()
        if record["name"] not in ("goto", "both"):
            return
        pending, self.pending = self.pending, {}
        for arm, review in pending.items():
            paired = record["name"] == "both"
            move = getattr(value, arm, None) if paired else value
            summary = record["summary"]
            row = summary.get(arm) if paired else summary
            if not row or "target" not in row:
                continue
            report = dict(review.report)
            if record["stateful"]:
                clean = row["reached"] and not any(
                    row.get(k) for k in ("blocked", "dropped", "halt", "dropped_arms")
                )
                if report.get("stage") == "pregrasp":
                    if (
                        clean
                        and not paired
                        and not record["error"]
                        and not self.driver.squeezing(arm)
                        and row["at"][2] > review.observation.thing.top + REACH_M
                        and math.dist(row["at"], row["target"]) <= REACH_M
                    ):
                        self.hover[arm] = (step, review.observation, review.workspace)
                elif clean and review.workspace:
                    pose = self.driver.grasp_pose(arm)
                    actual = _check(
                        review.workspace, pose[:3, 3], angles_of(pose[:3, :3]), _open_gap(self.driver, arm)
                    )
                    report["arrival"] = actual
                report["reached_cleanly"] = clean
                self.log(dict(kind="gaph_arrival", arm=arm, step=step, **report))
            row["geometry_review"] = report
            if move is not None:
                move.geometry_review = deepcopy(report)
                detail = report.get("arrival", report)
                if report["status"] in ("needs_revision", "needs_observation"):
                    detail = report
                move.notes.append(
                    f"GAPH {detail['status']}: {detail.get('reason') or report.get('stage')}. "
                    + detail.get("advice", "Check identity and clearance.")
                )
