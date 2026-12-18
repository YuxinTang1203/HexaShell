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

    def track(self, obj):
        result = self.compare(obj)
        comparison = result.pop("comparison")
        if comparison:
            result["reason"] = comparison["reason"]
        return result

    def compare(self, obj):
        return self._robot.query("openvl", obj)
