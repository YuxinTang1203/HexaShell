"""Compare explicit actuator targets and bracket observations without inferring intent."""

from math import dist, isfinite

from .world import comparable


def _part(receipt):
    if "reached" in receipt:
        return {
            "arm": receipt["arm"],
            "reached": receipt["reached"],
            "blocked": receipt["blocked"],
            "dropped": receipt["dropped"],
            "position_error_mm": receipt["err_mm"]
            if "err_mm" in receipt
            else round(1000 * dist(receipt["at"], receipt["target"]), 3),
            "rotation_error_deg": receipt.get("err_deg"),
        }
    if "holding" in receipt:
        return {k: receipt.get(k) for k in ("arm", "goal", "opening", "holding", "width_m")}
    return receipt


def execution(call):
    """Retain the native failure even when the host raised before returning a result."""
    receipt = call.get("receipt")
    parts = receipt.get("parts", [receipt]) if receipt else []
    if parts:
        parts = [_part(p) for p in parts]
    if not parts or (call.get("name") == "gripper" and parts[0].get("goal") is None):
        for e in call["events"]:
            if e.get("dry_run"):
                continue
            if e["kind"] == "goto":
                parts.append(
                    {
                        "arm": e["arm"],
                        "position_error_mm": e.get("err_mm"),
                        "rotation_error_deg": e.get("err_deg"),
                        "dropped": bool(e.get("dropped")),
                    }
                )
            elif e["kind"] == "gripper":
                if parts and call.get("name") == "gripper":
                    parts[0].update(goal=e.get("goal"), opening=e.get("reading"))
                else:
                    parts.append(
                        {
                            "arm": e["arm"],
                            "goal": e.get("goal"),
                            "opening": e.get("reading"),
                            "holding": e.get("holding"),
                        }
                    )
    return {
        "index": call["index"],
        "name": call.get("name"),
        "error": call.get("error"),
        "parts": parts,
        "steps": call["step_after"] - call["step_before"],
    }


class Effects:
    """One comparison interval per handle, spanning all intervening physical calls."""

    def __init__(self):
        self.intervals = {}
        self.actions = []
        self.checks = {}

    def before(self, call, shadow):
        if call.get("name") in {"goto", "both", "gripper", "home", "wait"}:
            action = execution(call)
            if call.get("expected"):
                from .intent import compare

                action["checks"] = [
                    compare(call, shadow.hands, arm, goal) for arm, goal in call["expected"].items()
                ]
            self.actions.append(action)
        if "step_before" not in call or call["step_after"] <= call["step_before"]:
            return
        for key in shadow.current:
            track = shadow.tracks[key]
            if comparable(track.report(True)):
                self.intervals[key] = {
                    "before": shadow.sightings[key],
                    "start": call["index"],
                    "candidate": False,
                }
        candidates = {str(v) for v in shadow.candidates.values()}
        candidates.update(str(h["candidate"]) for h in call["hands"].values() if h["candidate"] is not None)
        for key, span in self.intervals.items():
            span["end"] = call["index"]
            span["candidate"] |= key in candidates
            span["status"] = "unobserved"

    def observe(self, key, track, current, event, index):
        span = self.intervals.get(key)
        if span is None:
            return
        before = span["before"]
        state = track.report(current)
        status = state["position"]
        if status == "observed" and not comparable(state):
            status = "appearance_conflict"
        span["status"] = status
        row = {
            "handle": key,
            "start": span["start"],
            "end": span["end"],
            "candidate_seen": span["candidate"],
            "status": status,
            "before_seq": before["seq"],
            "after_seq": event.get("seq"),
            "check": index,
        }
        # Supersede same-interval repeats, including a later same-frame conflict.
        self.checks[key, span["end"]] = row
        if status != "observed":
            return
        for field in ("center", "size"):
            a, b = before[field], event.get(field)
            if a and b and len(a) == len(b) == 3 and all(isfinite(x) for v in (a, b) for x in v):
                row[field + "_delta_mm"] = [round(1000 * (y - x), 3) for x, y in zip(a, b)]
        row["errors_mm"] = [before["err_mm"], event.get("err_mm")]

    def snapshot(self):
        actions, self.actions = self.actions, []
        checks, self.checks = self.checks, {}
        pending = [key for key, span in self.intervals.items() if span["status"] == "unobserved"]
        return {"actions": actions, "comparisons": list(checks.values()), "unobserved": sorted(pending)}
