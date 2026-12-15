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


class FastMixin:

    def fast_grasp(self, thing_or_id, *, arm=None):
        """An editable, unchecked top grip or None. Use robot.goto(**p['pregrasp']) etc."""
        return self._call("gaph_fast", (_id(thing_or_id),), dict(arm=arm))


class MinimalGaphMixin(FastMixin):
    _workspace_type = MinimalWorkspace

    def agp(self, thing_or_id):
        """Geometry on the current measurement. Reopen after motion or remeasurement."""
        data = self._call("gaph_agp", (_id(thing_or_id),), {})
        version = data.pop("version")
        identity = data["snapshot_id"][0]

        def check(*, scene=False):
            return self._call("gaph_check", (identity, version), {"scene": True} if scene else {})

        return self._workspace_type(**data, check_current=check)


class TaskMixin(FastMixin):
    def geometry_scene(self, target=None):
        """Detached world estimates. Reobserve retained, carried and uncertain items before reuse."""
        return self._call("gaph_scene", (_id(target),), {})

    def check_path(self, arm, waypoints, *, target=None, constraints=(), T_hand_tool=None, error_m=0., error_deg=0.):
        """Preview absolute XYZ and pitch/yaw/roll waypoints from actual joints. Never moves."""
        return self._call("gaph_path", (arm, waypoints), dict(target=_id(target), constraints=constraints, T_hand_tool=T_hand_tool, error_m=error_m, error_deg=error_deg))

    def plan_grasps(self, target, *, arm=None, **options):
        """Search contact orientations, openings and approach/withdrawal paths using current masks."""
        return self._call("gaph_grasps", (_id(target),), dict(arm=arm, **options))

    def task_geometry(self, target, operation="grasp", *, reference=None, arm=None, metric="height", limit=3,
                      lift_m=None, opening=None, rigid_boxes=False):
        """Read-only candidates, placement or size. For grasps lift_m is the total rise from contact.

        verify_placement checks full support. contain accepts opening=dict(shape='box' or 'ellipse',
        size_m=[length,width,depth], center_xyz=[x,y,rim_z], yaw=short_axis_degrees).
        Default 0.10 m probes clearance only. Omit arm to allow fallback. Check lift_status,
        actual arrival and holding before using the absolute trial_lift and lift waypoints.
        """
        return self._call("gaph_query", (_id(target),),
                          dict(operation=operation, reference=_id(reference), arm=arm, metric=metric, limit=limit,
                               lift_m=lift_m, opening=opening, **({"rigid_boxes": rigid_boxes} if rigid_boxes is not False else {})))


class GaphMixin(MinimalGaphMixin, TaskMixin):
    _workspace_type = GeometryWorkspace


class Robot(GaphMixin, NativeRobot):
    """HexaShell with the extended GAPH helpers."""
