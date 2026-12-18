"""Opt-in capture at the native call boundary. Never invoke a robot tool here."""

from __future__ import annotations

import logging

import numpy as np

from ..kernel.host import CallFailed, Stop
from ..robot.results import Both, Grip, Homing, Move, Thing
from .records import _plain
from .shadow import Shadow


def hands(host):
    """Read after RobotHost._carry, including partial moves and exceptions."""
    driver, scene = host.driver, host.scene
    result = {}
    for side, reading in host.snap.arms.items():
        held = driver.held_thing[side]
        pick = held[0] if held else None
        ids = sorted(scene.carried.get(side, {})) if scene is not None else None
        candidate = None
        if (
            pick
            and driver.carrying(side)
            and driver.caught[side] is not None
            and ids == [pick]
            and pick in scene.records
            and not any(pick in other for arm, other in scene.carried.items() if arm != side)
        ):
            candidate = pick
        result[side] = {
            "goal": driver.grip_goal[side],
            "reading": reading.gripper,
            "holding": driver.holding(side),
            "pick": pick,
            "caught_step": driver.caught[side][1] if driver.caught[side] is not None else None,
            "carried": ids,
            "candidate": candidate,
        }
    return result


def _appearance(thing, snap):
    if snap is None or snap.pictures_behind or not thing.found:
        return {}
    if not thing.seq or (thing.seq, thing.step) != (snap.seq, snap.step):
        return {}
    result = {}
    for cam, mask in thing.masks.items():
        image = snap.images.get(cam)
        if cam not in thing.views or mask.seq != thing.seq or mask.cam != cam:
            continue
        if mask.frame_id != thing.frame_ids.get(cam, ""):
            continue
        if image is None or image.shape[:2] != mask.pixels.shape or mask.pixels.dtype != bool:
            continue
        pixels = image[mask.pixels]
        if len(pixels):
            result[cam] = np.percentile(pixels, [25, 75], axis=0).tolist()
    return result


def measure(thing, snap=None, scene=None):
    record = scene.records.get(thing.id) if scene is not None else None
    # Scene stores a height for single-view fits only when it used the prior height.
    retained = None
    if len(thing.views) == 1 and record is not None and record.thing is thing:
        retained = record.height is not None
    return {
        "kind": "measure",
        "rgb_iqr": _appearance(thing, snap),
        "retained_height": retained,
        "id": thing.id,
        "found": thing.found,
        "step": thing.step,
        "seq": thing.seq,
        "frame_ids": thing.frame_ids,
        "views": thing.views,
        "center": thing.center_xyz,
        "size": thing.size,
        "yaw": thing.grip_yaw,
        "on": thing.on,
        "err_mm": thing.err_mm,
        "warning": thing.warning,
        "why_missing": thing.why_missing,
    }


def receipt(result):
    if isinstance(result, Move):
        return {
            key: getattr(result, key)
            for key in ("arm", "reached", "moved", "at", "target", "blocked", "dropped", "err_mm", "err_deg")
        }
    if isinstance(result, Grip):
        return {key: getattr(result, key) for key in ("arm", "holding", "width_m", "goal", "opening")}
    if isinstance(result, Both):
        return {"parts": [receipt(part) for part in (result.left, result.right) if part is not None]}
    if isinstance(result, Homing):
        return {"arms": result.arms, "ok": result.ok, "dropped": result.dropped}
    return None


class Observer:
    """One writer per episode. The stored input is also the input to the live reducer."""

    def __init__(self, records, feedback=None):
        self.records = records
        self.feedback = feedback
        self.shadow = Shadow()
        self.active = True
        self.index = 0
        self.calls = []
        self.events = []

    def disable(self):
        self.active = False
        self.calls.clear()
        self.events.clear()
        logging.getLogger(__name__).exception("Disabled optional episode observer")

    def event(self, record):
        if self.active and record.get("kind") in (
            "goto",
            "goto_refused",
            "gripper",
            "wait",
            "home",
            "both",
            "carry",
            "grip_shift",
        ):
            self.events.append(record)

    def dispatch(self, host, name, args, kwargs):
        before = host.snap
        result = error = None
        try:
            result = host.dispatch(name, args, kwargs)
            return result
        except Exception as exc:
            error = (
                exc.kind
                if isinstance(exc, CallFailed)
                else "episode_over"
                if isinstance(exc, Stop)
                else type(exc).__name__
            )
            raise
        finally:
            try:
                after = host.snap
                self.index += 1
                if isinstance(result, Thing):
                    self.events.append(measure(result, after, host.scene))
                preview = bool(kwargs.get("dry_run"))
                self.calls.append(
                    _plain(
                        {
                            "index": self.index,
                            "name": name,
                            "dry_run": preview,
                            "error": error,
                            "receipt": receipt(result),
                            "step_before": before.step,
                            "step_after": after.step,
                            "seq_before": before.seq,
                            "seq_after": after.seq,
                            "pictures_behind": after.pictures_behind,
                            "events": self.events,
                            "hands": None if preview else hands(host),
                        }
                    )
                )
                self.events = []
            except Exception:  # noqa: BLE001 - the observer must not mask a native outcome
                self.disable()

    def finish(self, cell, turn, step, remaining_s, **context):
        if not self.active:
            return
        try:
            # Store only the visibility cues used for deduplication, never the full tool output.
            visible = context.pop("visible", "")
            context["visible"] = " ".join(
                s for s in ("Dropped", "slipped out", "shifted in the fingers") if s in visible
            )
            packet = {
                "version": 1,
                "cell": cell,
                "turn": turn,
                "step": step,
                "remaining_s": remaining_s,
                "calls": self.calls,
                "context": context,
                "feedback": self.feedback.settings() if self.feedback else None,
            }
            self.calls = []
            self.records.evidence(packet)
            row, note = self.shadow.reduce(packet, self.feedback)
            self.records.shadow_cell(row)
            return note
        except Exception:  # noqa: BLE001 - the observer must not mask a native outcome
            self.disable()
