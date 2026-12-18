"""Episode-local goals and recent action results. No sensing, commands or model calls."""

from collections import deque

from .evidence import receipt
from .physical import valid
from .research.pos import _failure, grip_outcome

LABEL = {"+": "satisfied", "-": "unsatisfied", "?": "unknown"}


class TaskMemory:
    def __init__(self):
        self.goals = {}
        self.actions = deque(maxlen=64)

    def record(self, host, name, args, kwargs, before, result, error):
        r = receipt(result) or {}
        parts = r.get("parts", [r])
        for part in parts:
            arm = part.get("arm")
            if not arm and name in ("goto", "gripper"):
                arm = args[0] if args else kwargs.get("arm")
            item = {
                "action": name,
                "step": host.snap.step,
                "start_step": before,
                "outcome": _failure(part, error + ":" if error else "")
                or grip_outcome(part)
                or "executed",
            }
            if error:
                item["error"] = error
            if arm in ("left", "right"):
                item["arm"] = arm
                item["height_mm"] = round(
                    float(host.driver.grasp_pose(arm)[2, 3]) * 1000, 2
                )
            for key in (
                "holding",
                "goal",
                "width_m",
                "reached",
                "ok",
                "dropped",
                "err_mm",
            ):
                if key in part:
                    item[key] = part[key]
            self.actions.append(item)

    def history(self, limit=10, action=None):
        if (
            type(limit) is not int
            or not 1 <= limit <= self.actions.maxlen
            or (
                action is not None
                and action not in ("goto", "gripper", "home", "both", "wait")
            )
        ):
            raise ValueError("Use 1..64 and a native action name")
        return [a for a in self.actions if action is None or a["action"] == action][
            -limit:
        ]

    def remember(self, ids, goal, relation="on", radius=None):
        condition = (relation, *ids) if radius is None else (relation, *ids, radius)
        if (
            not isinstance(goal, str)
            or not goal.strip()
            or len(goal) > 256
            or relation not in ("on", "near")
            or len(ids) != 2
            or not valid(condition)
        ):
            raise ValueError(
                "Use a goal name, two distinct Things and on or near (radius in metres)"
            )
        self.goals[goal] = condition
        return goal

    def check(self, evaluate, goal=None):
        if goal is not None and (not isinstance(goal, str) or goal not in self.goals):
            raise ValueError("Unknown goal")
        results = []
        for label, condition in self.goals.items():
            if goal is not None and goal != label:
                continue
            r = evaluate(condition)
            previous = r["previous"]
            item = {
                "goal": label,
                "previous": LABEL[previous["estimate"]] if previous else None,
                "previous_step": previous["step"] if previous else None,
                "current": LABEL[r["estimate"]],
                "step": r["step"],
            }
            item["observations"] = r["observations"]
            if r["evidence"]:
                item["evidence"] = r["evidence"]
            if r["native_on"] is not None:
                item["native_on"] = r["native_on"]
            if r["estimate"] == "?":
                item["reason"] = r["reason"]
            elif (r["last_observed"] or {}).get("geometry_only"):
                item["geometry_only"] = True
            results.append(item)
        return results[0] if goal is not None else results
