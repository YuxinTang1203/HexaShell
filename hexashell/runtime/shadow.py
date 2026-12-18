"""Passive RoboDojo evidence. No robot API, planner, reward or model access."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


class Shadow:
    """Retain last sightings by native handle. Handles are not object identities."""

    def __init__(self):
        self.sightings = {}
        self.new_sightings = {}
        self.candidates = {}
        self.changes = []
        self.last_grasp = None

    def event(self, e):
        kind = e["kind"]
        if e.get("dry_run"):
            return
        if kind == "measure" and e.get("found") and e.get("id"):
            self.new_sightings[e["id"]] = {k: e.get(k) for k in ("center", "size", "views", "warning")}
            return
        arm = e.get("arm")
        if kind == "grip_shift":
            self.changes.append(dict(event="shift", arm=arm, width_mm=e["width_mm"]))
        elif e.get("dropped"):
            for side in ([arm] if arm else e.get("arms", [])):
                self.candidates.pop(side, None)
            self.changes.append(dict(event="drop", arm=arm, stopped=e.get("stopped")))
        elif kind == "gripper" and "holding" in e:
            holding = e["holding"]
            self.changes.append(dict(event="gripper", arm=arm, holding=holding,
                                     goal=e.get("goal"), reading=e.get("reading")))
            if holding is not True:
                self.candidates.pop(arm, None)
        elif kind == "carry":
            self.candidates.pop(arm, None)
            if "set" in e:
                self.changes.append(dict(event="release", arm=arm, handles=e["set"]))
            elif "held" in e:
                held = e["held"]
                for side, key in list(self.candidates.items()):
                    if key in held:
                        del self.candidates[side]
                if len(held) == 1 and held[0] == e.get("pick"):
                    self.candidates[arm] = held[0]
                self.changes.append(dict(event="association", arm=arm, candidate=self.candidates.get(arm)))

    def snapshot(self, cell, turn, step, *, remaining_s=None):
        for change in self.changes:
            if change.get("holding") is True:
                self.last_grasp = turn
        for key, sighting in self.new_sightings.items():
            self.sightings[str(key)] = dict(sighting, seen_cell=cell)
        self.new_sightings.clear()
        row = dict(cell=cell, turn=turn, step=step, remaining_s=remaining_s,
                   turns_since_grip=None if self.last_grasp is None else turn - self.last_grasp,
                   candidates=self.candidates.copy(), changes=self.changes,
                   last_seen=self.sightings.copy())
        self.changes = []
        return row


def replay(folder, *, group_size=None):
    """Approximate cell boundaries from logged times. Never read the verdict."""
    shadow = Shadow()
    observer = None
    if group_size is not None:
        from .grouping import GroupObserver
        observer = GroupObserver(group_size)
    with (folder / "events.jsonl").open() as events, (folder / "cells.jsonl").open() as cells:
        records = map(json.loads, events)
        e = next(records, None)
        for line in cells:
            c = json.loads(line)
            while e is not None and e["t"] <= c["t"]:
                shadow.event(e)
                if observer:
                    observer.event(e)
                e = next(records, None)
            row = shadow.snapshot(c["cell"], c["turn"], c["step_after"])
            if observer:
                row["grouping"] = observer.snapshot()
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--group-size", type=int, help="only for one group of target objects, no distractors")
    args = parser.parse_args()
    for row in replay(args.episode, group_size=args.group_size):
        print(json.dumps(row))
