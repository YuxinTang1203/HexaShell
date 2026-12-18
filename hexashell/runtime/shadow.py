"""Passive RoboDojo evidence. No robot API, planner, reward or model access."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .effects import Effects
from .grouping import batch, grouping
from .world import Track, carry_history


class Shadow:
    """Retain last sightings by native handle. Handles are not object identities."""

    def __init__(self):
        self.sightings = {}
        self.tracks = {}
        self.grasps = {}
        self.effects = Effects()
        self.current = set()
        self.observed = set()
        self.changed = False
        self.released = set()
        self.hands = {}
        self.last_index = 0
        self.candidates = {}
        self.changes = []
        self.last_grasp = None

    def event(self, e, *, openvl=False):
        kind = e["kind"]
        if e.get("dry_run"):
            return
        if kind in ("goto", "both", "home", "wait", "gripper", "carry") or e.get("dropped"):
            self.current.clear()
        if kind == "measure":
            if not e.get("id"):
                return
            key = str(e["id"])
            self.tracks.setdefault(key, Track()).observe(e, key in self.current, openvl=openvl)
            if not e.get("found"):
                self.current.discard(key)
                return
            fields = ("center", "size", "views", "warning", "step", "seq", "frame_ids", "yaw", "on", "err_mm")
            item = {k: e.get(k) for k in fields}
            if e.get("framing"):
                item["framing"] = e["framing"]
            if e.get("round") is not None:
                item["round"] = e["round"]
            old = self.sightings.get(key, {})
            if key not in self.current or any(old.get(k) != v for k, v in item.items()):
                self.changed = True
            self.sightings[key] = item
            self.observed.add(key)
            if e.get("stale"):
                self.current.discard(key)
            else:
                self.current.add(key)
            return
        arm = e.get("arm")
        if kind == "grip_shift":
            self.changes.append({"event": "shift", "arm": arm, "width_mm": e["width_mm"]})
        elif e.get("dropped"):
            for side in [arm] if arm else e.get("arms", []):
                self.hands[side] = {"holding": None}
                self.released.add(side)
                self.candidates.pop(side, None)
            self.changes.append({"event": "drop", "arm": arm, "stopped": e.get("stopped")})
        elif kind == "gripper" and "holding" in e:
            holding = e["holding"]
            self.hands[arm] = {"holding": holding}
            self.changes.append(
                {
                    "event": "gripper",
                    "arm": arm,
                    "holding": holding,
                    "goal": e.get("goal"),
                    "reading": e.get("reading"),
                }
            )
            if holding is True:
                self.released.discard(arm)
            else:
                self.candidates.pop(arm, None)
        elif kind == "carry":
            self.candidates.pop(arm, None)
            if "set" in e:
                self.hands[arm] = {"holding": None}
                self.released.add(arm)
                self.changes.append({"event": "release", "arm": arm, "handles": e["set"]})
            elif "held" in e:
                self.released.discard(arm)
                held = e["held"]
                for side, key in list(self.candidates.items()):
                    if key in held:
                        del self.candidates[side]
                if len(held) == 1 and held[0] == e.get("pick"):
                    self.candidates[arm] = held[0]
                self.changes.append(
                    {"event": "association", "arm": arm, "candidate": self.candidates.get(arm)}
                )

    def snapshot(self, cell, turn, step, *, remaining_s=None):
        for change in self.changes:
            if change.get("holding") is True:
                self.last_grasp = turn
        for key in self.observed:
            self.sightings[key]["seen_cell"] = cell
        row = {
            "cell": cell,
            "turn": turn,
            "step": step,
            "remaining_s": remaining_s,
            "turns_since_grip": None if self.last_grasp is None else turn - self.last_grasp,
            "candidates": self.candidates.copy(),
            "changes": self.changes,
            "effects": self.effects.snapshot(),
            "grasps": self.grasps,
            "world": {key: track.report(key in self.current) for key, track in self.tracks.items()},
            "last_seen": self.sightings.copy(),
            "hands": self.hands.copy(),
            "released": sorted(self.released),
            "current": sorted(self.current),
            "measured": sorted(self.observed & self.current),
            "new_evidence": self.changed,
        }
        self.changes = []
        self.changed = False
        self.observed.clear()
        return row

    def reduce(self, packet, feedback=None):
        """Apply a recorded cell in call order, identically online and offline."""
        if packet["version"] != 1:
            raise ValueError("unsupported evidence version")
        physical = feedback.physical if feedback else None
        for call in packet["calls"]:
            if call["index"] != self.last_index + 1:
                raise ValueError("missing or reordered robot call")
            self.last_index = call["index"]
            if call["dry_run"]:
                continue
            self.effects.before(call, self)
            if call["seq_before"] != call["seq_after"] or call["pictures_behind"]:
                self.current.clear()
            first_change = len(self.changes)
            for event in call["events"]:
                if event["kind"] == "measure":
                    stale = (
                        call["pictures_behind"]
                        or event["seq"] != call["seq_after"]
                        or event["step"] != call["step_after"]
                    )
                    event = dict(event, stale=bool(stale))
                self.event(event, openvl=bool(physical and "openvl" in physical.modules))
                if physical and physical.geometry:
                    physical.geometry.observe(event, self.tracks)
                if event["kind"] == "measure" and event.get("id"):
                    key = str(event["id"])
                    self.effects.observe(key, self.tracks[key], key in self.current, event, self.last_index)
            if feedback and feedback.physical:
                for change in self.changes[first_change:]:
                    change["call"] = call["index"]
            self.grasps = carry_history(self.grasps, call)
            self.hands = call["hands"].copy()
            self.candidates = {
                side: h["candidate"] for side, h in self.hands.items() if h["candidate"] is not None
            }
        row = self.snapshot(packet["cell"], packet["turn"], packet["step"], remaining_s=packet["remaining_s"])
        note = feedback.evaluate(row, **packet["context"]) if feedback else None
        return row, note


def replay(folder, *, group_size=None):
    """Exact for evidence packets. Legacy timestamps only approximate cell boundaries."""
    shadow = Shadow()
    path = folder / "evidence.jsonl"
    if path.exists():
        feedback = None
        with path.open() as packets:
            for line in packets:
                packet = json.loads(line)
                if feedback is None and packet["feedback"]:
                    from .feedback import Feedback

                    feedback = Feedback(**{"modules": [], **packet["feedback"]})
                row, _ = shadow.reduce(packet, feedback)
                if group_size is not None:
                    row["grouping"] = grouping(batch(row), group_size)
                yield row
        return
    with (folder / "events.jsonl").open() as events, (folder / "cells.jsonl").open() as cells:
        records = map(json.loads, events)
        e = next(records, None)
        for line in cells:
            c = json.loads(line)
            while e is not None and e["t"] <= c["t"]:
                shadow.event(e)
                e = next(records, None)
            row = shadow.snapshot(c["cell"], c["turn"], c["step_after"])
            if group_size is not None:
                row["grouping"] = grouping(batch(row), group_size)
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--group-size", type=int, help="only for one group of target objects, no distractors")
    args = parser.parse_args()
    for row in replay(args.episode, group_size=args.group_size):
        print(json.dumps(row))
