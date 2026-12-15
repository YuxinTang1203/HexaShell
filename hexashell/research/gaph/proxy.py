"""Native Python cell tools for the minimal GAPH profile."""

from ...robot.proxy import Robot as NativeRobot
from ...robot.results import Thing
from .workspace import GeometryWorkspace, MinimalWorkspace


def _id(target):
    if isinstance(target, Thing):
        if not target.found:
            raise ValueError("Measure this instance in the current view first")
        return target.id
    return target


class MinimalGaphMixin:
    _workspace_type = MinimalWorkspace

    def fast_grasp(self, thing_or_id, *, arm=None):
        """An editable, unchecked top grip or None. Use robot.goto(**p['pregrasp']) etc."""
        return self._call("gaph_fast", (_id(thing_or_id),), dict(arm=arm))

    def agp(self, thing_or_id):
        """Geometry on the current measurement. Reopen after motion or remeasurement."""
        data = self._call("gaph_agp", (_id(thing_or_id),), {})
        version = data.pop("version")
        identity = data["snapshot_id"][0]

        def check():
            self._call("gaph_check", (identity, version), {})

        return self._workspace_type(**data, check_current=check)


class GaphMixin(MinimalGaphMixin):
    _workspace_type = GeometryWorkspace

    def task_geometry(self, target, operation="grasp", *, reference=None, arm=None, metric="height", limit=3,
                      lift_m=None):
        """Read-only candidates, placement or size. For grasps lift_m is the total rise from contact.

        Default 0.10 m probes clearance only. Omit arm to allow fallback. Check lift_status,
        actual arrival and holding before using the absolute trial_lift and lift waypoints.
        """
        return self._call("gaph_query", (_id(target),),
                          dict(operation=operation, reference=_id(reference), arm=arm, metric=metric, limit=limit,
                               lift_m=lift_m))


class Robot(GaphMixin, NativeRobot):
    """HexaShell with the extended GAPH helpers."""
