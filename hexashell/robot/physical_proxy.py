"""Optional goal declarations for the native RoboDojo kernel."""

from . import proxy
from .results import Thing


def _id(value):
    return value.id if isinstance(value, Thing) else value


class Robot(proxy.Robot):
    def track(self, *conditions, **roles):
        """Watch conditions using Things, handles or named roles. No motion or perception."""
        goals = []
        for condition in conditions:
            if not isinstance(condition, (tuple, list)) or len(condition) < 3:
                raise proxy.RobotError("Expected a relation, subject and target")
            kind, subject, target, *rest = condition
            goals.append((kind, _id(subject), _id(target), *rest))
        return self._call("track", tuple(goals), {name: _id(value) for name, value in roles.items()})

    def expect(self, intent, arm, target=None):
        """Check the next real goto/gripper/both on this arm in this cell. No action."""
        return self._call("expect", (intent, arm, _id(target)), {})

    def recent(self):
        """Read the last completed cell's tracked evidence and recent key events."""
        return self._call("recent", (), {})
