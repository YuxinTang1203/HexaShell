"""Bounded episode-local facts. Return history on request, not in every prompt."""

from collections import deque


class Recall:
    def __init__(self):
        self.events = deque(maxlen=12)
        self.latest = {}

    def read(self):
        return {**self.latest, "events": list(self.events)}

    def update(self, row, progress):
        self.latest = {"turn": row.get("turn"), "step": row.get("step"), "tracked": row.get("tracked")}

        # Only current image evidence, independent of whether goals were declared.
        framing = {
            key: row["last_seen"][key]["framing"]
            for key in row.get("current", ())
            if row["last_seen"][key].get("framing")
        }
        if framing:
            self.latest["framing"] = framing

        dimensions = {
            key: row["world"][key]["dimension_candidate"]
            for key in row.get("current", ())
            if "dimension_candidate" in row["world"][key]
        }
        if dimensions:
            self.latest["dimension_candidates"] = dimensions

        def record(kind, **facts):
            self.events.append({"turn": row.get("turn"), "cell": row.get("cell"), "event": kind, **facts})

        changes = {}
        for change in row["changes"]:
            changes.setdefault(change.get("call"), []).append(change)
        for action in row["effects"]["actions"]:
            index = action.get("index")
            for change in changes.get(index, ()):
                if change["event"] == "gripper" and (change.get("goal") or 0) > 0.05:
                    continue
                record(change["event"], **{k: v for k, v in change.items() if k != "event"})
            if action.get("error") or any(part.get("reached") is False for part in action["parts"]):
                record("motion", call=index, error=action.get("error"), parts=action["parts"])
            for check in action.get("checks", []):
                record("expectation", call=index, **check)
        if progress:
            record("conditions", summary=progress[0], conditions=row["tracked"]["conditions"])
