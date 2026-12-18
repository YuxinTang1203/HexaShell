"""Optional evidence notes. No access to the robot, task name, verdict or model."""

from __future__ import annotations

from .grouping import batch, grouping


class Feedback:
    def __init__(self, flags, *, group_size=None, preview=False, modules=None):
        self.flags = frozenset(flags)
        self.physical = None
        if self.flags == {"physical"}:
            from .physical import Physical
            self.physical = Physical(modules)
        elif self.flags - {"grip", "group", "budget"}:
            raise ValueError("HEXASHELL_FEEDBACK accepts physical alone or grip,group,budget")
        if "group" in self.flags and (type(group_size) is not int or not 2 <= group_size <= 32):
            raise ValueError("group feedback requires HEXASHELL_GROUP_SIZE in 2..32")
        self.group_size = group_size if "group" in self.flags else None
        self.preview = preview
        self.reported = set()
        self.shifted = set()
        self.last_step = None
        self.checks = set()
        self.last_note = None

    def settings(self):
        settings = {"flags": sorted(self.flags), "preview": self.preview, "group_size": self.group_size}
        if self.physical and self.physical.modules:
            settings["modules"] = sorted(self.physical.modules)
        return settings

    def _grip(self, changes, visible):
        notes = {}
        for change in changes:
            arm = change["arm"]
            kind = change["event"]
            if kind == "shift":
                if arm not in self.shifted and "shifted in the fingers" not in visible:
                    a, b = change["width_mm"]
                    notes[arm] = ("shift", (f"{arm} grip width changed from {a:g} to {b:g} mm. "
                                  "Object pose relative to the hand may have changed. "
                                  "Recheck alignment before precise placement."))
                self.shifted.add(arm)
            elif kind == "drop":
                notes.pop(arm, None)
                if "Dropped" not in visible and "slipped out" not in visible:
                    hand = f"{arm} hand" if arm else "gripper"
                    notes[arm] = ("drop", (f"The {hand} may have lost its grip. Placement is unverified. "
                                  "Check the object location before deciding whether to regrasp."))
            elif kind == "release":
                self.shifted.discard(arm)
                if arm in notes and notes[arm][0] == "shift":
                    del notes[arm]
            elif kind in ("association", "gripper"):
                self.shifted.discard(arm)
                notes.pop(arm, None)
                if kind == "association" or change.get("holding") is True:
                    self.reported.discard("group")
        return " ".join(text for _, text in notes.values())

    def evaluate(self, row, *, calls, visible, budget_s, turns_left, steps_left, ended=False, goals=None):
        """Update once per cell. Physical observations are local to this cell."""
        step, turn = row["step"], row["turn"]
        if self.physical:
            text = self.physical.describe(row, visible, goals or [])
            if text and not ended and turns_left > 0 and row["remaining_s"] != 0 and steps_left != 0:
                row["feedback"] = {"kind": "physical", "text": text, "preview": self.preview}
                return None if self.preview else text
            return
        grip = self._grip(row["changes"], visible)
        if self.group_size:
            row["grouping"] = grouping(batch(row), self.group_size)
        if step is None or step != self.last_step or row["changes"] or row["new_evidence"]:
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
        elif row["released"] and not row["candidates"] and not any(h["holding"] for h in row["hands"].values()):
            evidence = row.get("grouping", {})
            if evidence.get("isolated") and "group" not in self.reported:
                key = evidence["isolated"][0]
                n = self.group_size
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
        row["feedback"] = {"kind": kind, "text": text, "preview": self.preview}
        return None if self.preview else text
