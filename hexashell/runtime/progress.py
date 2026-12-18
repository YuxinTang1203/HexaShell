"""Remember explicitly watched conditions, without treating history as current evidence."""

from __future__ import annotations


def _key(goal):
    kind, subject, target, *radius = goal
    return (kind, subject, tuple(target) if kind == "at" else target, *radius)


def _label(goal, names):
    kind, subject, target, *_ = goal
    a = names.get(subject, f"#{subject}")
    if kind == "at":
        return f"{a} at target"
    b = names.get(target, f"#{target}")
    return f"{a} {kind} {b}"


class Progress:
    """Keep one dated observation per declared condition, independent of list order."""

    def __init__(self):
        self.history = {}
        self.prior = None
        self.previous = None

    def observe_condition(self, row, goal, state, geometric):
        """Single-condition queries keep the previous distinct step across repeated checks."""
        previous = self.history.get(_key(goal))
        if previous and previous["step"] < row["step"]:
            self.prior = previous
        self.update(row, [goal], [state], [], geometric=geometric)

    def seen_before(self, goal, step):
        previous = self.history.get(_key(goal))
        return previous is not None and previous["step"] < step

    def update(self, row, goals, states, clues, *, roles=None, geometric=()):
        if not goals:
            self.history.clear()
            self.previous = None
            return []
        keys = [_key(goal) for goal in goals]
        self.history = {key: self.history[key] for key in keys if key in self.history}
        for i, (key, state) in enumerate(zip(keys, states)):
            if state != "?":
                self.history[key] = {"estimate": state, "step": row["step"]}
                if i in geometric:
                    self.history[key]["geometry_only"] = True
            elif self.history.get(key, {}).get("step") == row["step"]:
                # A contradictory or withdrawn reading cannot corroborate itself.
                self.history.pop(key, None)

        last = [self.history.get(key) for key in keys]
        row["tracked"] = {"conditions": goals, "estimates": states, "last_observed": last}
        names = {v: k for k, v in (roles or {}).items()}
        row["tracked"]["roles"] = roles or {}
        row["tracked"]["geometry_only"] = [i + 1 for i in geometric]
        signature = (
            keys,
            states,
            clues,
            names,
            tuple(geometric),
            [item and item["estimate"] for item in last],
        )
        if signature == self.previous:
            return []
        self.previous = signature
        # Unknown alone adds nothing on first sight or when only a negative estimate expired.
        # Losing evidence for a previously satisfied relation is worth surfacing.
        if (
            all(s == "?" for s in states)
            and not clues
            and not any(item and item["estimate"] == "+" for item in last)
        ):
            return []
        matched = states.count("+")
        # An expired observation changes coverage, not how much work has been undone.
        count = f"{matched}/{len(states)} match " if "?" not in states else ""
        summary = f"tracked estimates {count}[{','.join(states)}]"
        if geometric:
            summary += " geometry only: " + ",".join(str(i + 1) for i in geometric)
        details = []
        for i, (goal, state, past) in enumerate(zip(goals, states, last), 1):
            if state == "+":
                continue
            item = f"{i}: {_label(goal, names)} {state}"
            if state == "?" and past:
                source = ", geometry only" if past.get("geometry_only") else ""
                item += f" (was {past['estimate']} at step {past['step']}{source})"
            details.append(item)
        return [summary, *clues, *details]
