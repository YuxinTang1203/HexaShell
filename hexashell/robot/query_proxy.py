"""On-demand evidence, dispatched through the native kernel transport."""

from . import proxy
from .results import Thing


class Robot(proxy.Robot):
    def query(self, module, *objects, **options):
        """Ask a configured module about measured Things or native IDs. No motion."""
        ids = tuple(obj.id if isinstance(obj, Thing) else obj for obj in objects)
        return self._call("query", (module, *ids), options)


class OpenVL:
    """Read visual history populated by native measurements."""

    def __init__(self, robot):
        self._robot = robot

    def find(self, target, *, cams="auto"):
        return self._robot.measure(target, cams=cams)

    def track(self, obj, *, original=True):
        result = self._robot.query("openvl", obj, original=original)
        comparison = result.pop("comparison")
        if comparison:
            result["reason"] = comparison["reason"]
        return result

    def compare(self, obj):
        return self._robot.query("openvl", obj)


class PoS:
    """Remember observed conditions and inspect native action receipts."""

    def __init__(self, robot):
        self._robot = robot

    def remember(self, goal, *, relation="on", objects, radius=None):
        return self._robot.query(
            "pos",
            *objects,
            operation="remember",
            goal=goal,
            relation=relation,
            radius=radius,
        )

    def check(self, goal=None):
        return self._robot.query("pos", operation="check", goal=goal)

    def history(self, limit=10, *, action=None):
        return self._robot.query("pos", operation="history", limit=limit, action=action)
