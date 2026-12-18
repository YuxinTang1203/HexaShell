from collections import Counter, deque


# Adapted from HexaShell research/execution.py (Apache-2.0). See NOTICE.
def _failure(part, error=""):
    """One receipt or a call-level stop, in order of recovery priority."""
    if (
        part.get("dropped")
        or part.get("halt") == "Dropped"
        or error.startswith("Dropped:")
    ):
        return "dropped"
    if part.get("ik_error") or error.startswith("NotExecuted:"):
        return "unreachable_or_path"
    if (
        part.get("blocked")
        or part.get("refused")
        or part.get("halt") == "Blocked"
        or error.startswith("Blocked:")
    ):
        return "blocked"
    if error:
        return "tool_error"
    if part.get("reached") is False:
        return "motion_shortfall"


# Adapted from HexaShell research/pos/attempts.py (Apache-2.0). See NOTICE.
_FAILURES = {
    "empty_grasp",
    "dropped",
    "blocked",
    "unreachable_or_path",
    "tool_error",
    "execution_check",
}


class AttemptTracker:
    """Episode-local attribution by goal, object and arm; no evaluator access."""

    def __init__(self):
        self._recent = deque(
            maxlen=32
        )  # attempt boundaries, excludes retreats/observations
        self._counts = Counter()

    def _misses(self, instance_id, arm):
        """Only unresolved, recent failures. Anonymous attempts have a shorter lifetime."""
        recovered = set()
        for r in reversed(self._recent):
            if self._counts["cells"] - r["cell"] > (6 if instance_id is None else 16):
                break
            if r["goal"] != self._focus_goal or str(r["id"]) != str(instance_id):
                continue
            if arm is not None and arm != r["arm"]:
                continue
            if r["outcome"] in ("held_unverified", "released_unverified", "dropped"):
                recovered.add(r["arm"])
            elif r["outcome"] == "empty_grasp" and r["arm"] not in recovered:
                yield r

    def _attempt(self, goal, target, arm, outcome, step):
        """Failures persist across approach motions until a different outcome for this operation."""
        if outcome == "empty_grasp":
            previous = list(self._misses(target, arm))
        else:
            previous = []
            for item in reversed(self._recent):
                if self._counts["cells"] - item["cell"] > 6:
                    break
                if (item["goal"], item["id"], item["arm"]) != (goal, target, arm):
                    continue
                if item["outcome"] != outcome:
                    break
                previous.append(item)
        self._recent.append(
            {
                "goal": goal,
                "id": target,
                "arm": arm,
                "outcome": outcome,
                "step": step,
                "cell": self._counts["cells"],
            }
        )
        self._counts[outcome] += 1
        return len(previous) + 1 if outcome in _FAILURES else 0

    def observe(self, row, goals):
        """Consume existing per-call receipts, never own held objects or task state."""
        self._counts["cells"] += 1
        self._focus_goal = tuple(map(str, goals))
        drops = {
            (c.get("call"), c.get("arm"))
            for c in row["changes"]
            if c["event"] == "drop"
        }
        for action in row["effects"]["actions"]:
            index = action.get("index")
            targets = {c["arm"]: c.get("target") for c in action.get("checks", ())}
            parts = {p.get("arm"): p for p in action["parts"]}
            if None in parts and any(call == index for call, _ in drops):
                parts.pop(None)
            for call, arm in sorted(drops, key=str):
                if call == index:
                    parts[arm] = dict(parts.get(arm, {}), dropped=True)
            for arm, part in parts.items():
                event = _failure(
                    part,
                    (action.get("error") or "")
                    if len(parts) == 1 and action.get("name") not in ("both", "home")
                    else "",
                )
                if not event and part.get("goal") is not None and part["goal"] <= 0.05:
                    if part.get("holding") is True:
                        event = "held_unverified"
                    elif part.get("holding") is False:
                        event = "empty_grasp"
                if not event:
                    continue
                target = targets.get(arm)
                count = self._attempt(self._focus_goal, target, arm, event, row["step"])
                yield {
                    "call": index,
                    "arm": arm,
                    "target": target,
                    "outcome": event,
                    "failures": count,
                }
