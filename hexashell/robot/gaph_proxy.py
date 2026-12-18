"""Geometry-only helpers for an opted-in native kernel."""

from .query_proxy import Robot

__all__ = ["Gaph", "Robot"]


class Gaph:
    def __init__(self, robot):
        self._robot = robot

    def grasp(self, item, *, arm=None):
        """Editable top-down pregrasp and contact kwargs. No execution or IK."""
        return self._robot.query("gaph", item, operation="grasp", arm=arm)

    def place(self, item, base, *, offset=(0, 0), yaw=None):
        """Fitted footprint inset in mm. Offset in world XY metres, short-axis yaw in degrees."""
        return self._robot.query("gaph", item, base, offset=offset, yaw=yaw)

    def clearance(self, item, goal, obstacles, *, start=None):
        """Straight translation of item center (world XYZ metres) at fixed orientation."""
        return self._robot.query(
            "gaph", item, *obstacles, operation="clearance", goal=goal, start=start
        )
