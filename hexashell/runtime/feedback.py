"""Optional evidence notes. No access to the robot, task name, verdict or model."""

from __future__ import annotations

from .grouping import GroupObserver


class Feedback:
    def __init__(self, flags, *, group_size=None, preview=False):
        self.flags = frozenset(flags)
        if self.flags - {"grip", "group", "budget"}:
            raise ValueError("HEXASHELL_FEEDBACK accepts grip,group,budget")
        if "group" in self.flags and (type(group_size) is not int or not 2 <= group_size <= 32):
            raise ValueError("group feedback requires HEXASHELL_GROUP_SIZE in 2..32")
        self.group = GroupObserver(group_size) if "group" in self.flags else None
        self.preview = preview
        self.released = False
        self.reported = set()
        self.shifted = set()
        self.last_step = None
        self.checks = set()
        self.last_note = None
        self.measured = {}

    def settings(self):
        return dict(flags=sorted(self.flags), preview=self.preview,
                    group_size=self.group.expected if self.group else None)

    def event(self, event):
        if self.group:
            self.group.event(event)

    def _grip(self, changes, visible):
        notes = {}
        for change in changes:
            arm = change["arm"]
            kind = change["event"]
            if kind == "shift":
                if arm not in self.shifted and "shifted in the fingers" not in visible:
                    a, b = change["width_mm"]
                    notes[arm] = ("shift", f"{arm} grip width changed from {a:g} to {b:g} mm. "
                                  "Object pose relative to the hand may have changed. "
                                  "Recheck alignment before precise placement.")
                self.shifted.add(arm)
            elif kind == "drop":
                notes.pop(arm, None)
                if "Dropped" not in visible and "slipped out" not in visible:
                    hand = f"{arm} hand" if arm else "gripper"
                    notes[arm] = ("drop", f"The {hand} may have lost its grip. Placement is unverified. "
                                  "Check the object location before deciding whether to regrasp.")
                self.released = True
            elif kind == "release":
                self.released = True
                self.shifted.discard(arm)
                if arm in notes and notes[arm][0] == "shift":
                    del notes[arm]
            elif kind in ("association", "gripper"):
                self.shifted.discard(arm)
                notes.pop(arm, None)
                if kind == "association" or change.get("holding") is True:
                    self.released = False
                    self.reported.discard("group")
        return " ".join(text for _, text in notes.values())

    def evaluate(self, row, *, calls, visible, budget_s, turns_left, steps_left, ended=False):
        """Update once per cell. Emit at most one type of note per reply."""
        step, turn = row["step"], row["turn"]
        grip = self._grip(row["changes"], visible)
        if self.group:
            row["grouping"] = self.group.snapshot()
        # Count distinct checks, excluding cells that moved or acquired a measurement.
        moved = step is None or step != self.last_step or bool(row["changes"])
        if moved:
            self.measured.clear()
        new_evidence = False
        for key, item in row["last_seen"].items():
            if item["seen_cell"] == row["cell"]:
                evidence = {k: v for k, v in item.items() if k != "seen_cell"}
                if self.measured.get(key) != evidence:
                    new_evidence = True
                    self.measured[key] = evidence
        if moved or new_evidence:
            self.checks.clear()
        elif set(calls) & {"look", "find", "goto", "measure"}:
            self.checks.add(turn)
        self.last_step = step
        seconds = row["remaining_s"]
        if ended or turn == self.last_note or turns_left <= 0 or seconds == 0 or steps_left == 0:
            return
        kind, text = None, None
        if grip and "grip" in self.flags:
            kind, text = "grip", grip
        elif self.released and not row["candidates"]:
            evidence = row.get("grouping", {})
            if evidence.get("isolated") and "group" not in self.reported:
                key = evidence["isolated"][0]
                n = self.group.expected
                kind = "group"
                text = (f"Of {n} measurements, {n-1} are close in XY and Thing#{key} appears separate. "
                        "Identity and support remain unverified. Compare with the current view.")
                if evidence["warnings"]:
                    text += " Some measurements have visual warnings."
            elif ("budget" in self.flags and "budget" not in self.reported and len(self.checks) >= 3
                  and seconds is not None and 0 < seconds <= budget_s * 0.25):
                kind = "budget"
                text = (f"{len(self.checks)} replies with checks at the same step and no new measured pose. "
                        "Consider whether another check would change your plan for the remaining goals.")
        if not text:
            return
        self.last_note = turn
        self.reported.add(kind)
        if "budget" in self.flags and seconds is not None:
            steps = "" if steps_left is None else f", {steps_left} steps"
            text += f" Remaining budget {seconds:.0f}s, {turns_left} replies{steps}."
        row["feedback"] = dict(kind=kind, text=text, preview=self.preview)
        return None if self.preview else text
