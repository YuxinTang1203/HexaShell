"""Native Python cell tools for the minimal GAPH profile."""

from ...robot.proxy import Robot as NativeRobot
from ...robot.results import Thing
from .workspace import GeometryWorkspace


def _id(target):
    if isinstance(target, Thing):
        if not target.found:
            raise ValueError("Measure this instance in the current view first")
        return target.id
    return target


class GaphMixin:
    def fast_grasp(self, thing_or_id, *, arm=None):
        """An editable, unchecked top grip or None. Use robot.goto(**p['pregrasp']) etc."""
        return self._call("gaph_fast", (_id(thing_or_id),), dict(arm=arm))

    def task_geometry(self, target, operation="grasp", *, reference=None, arm=None, metric="height", limit=3):
        """Conditional grasp candidates, relative placement or size of fresh Scene instances."""
        return self._call("gaph_query", (_id(target),),
                          dict(operation=operation, reference=_id(reference), arm=arm, metric=metric, limit=limit))

    def agp(self, thing_or_id):
        """Geometry on the current measurement. Reopen after motion or remeasurement."""
        data = self._call("gaph_agp", (_id(thing_or_id),), {})
        version = data.pop("version")
        identity = data["snapshot_id"][0]

        def check():
            self._call("gaph_check", (identity, version), {})

        return GeometryWorkspace(**data, check_current=check)


class Robot(GaphMixin, NativeRobot):
    """HexaShell with just the two minimal GAPH helpers."""
