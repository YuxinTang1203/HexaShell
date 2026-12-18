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


def _framing(thing, valid, scene):
    """Only inspect masks already validated against the measurement and snapshot."""
    from math import atan2, degrees, hypot, isfinite

    result = {}
    cache = getattr(scene, "_views", None)
    views = cache[1] if cache and cache[0] == thing.seq else {}
    for name in valid:
        pixels = thing.masks[name].pixels
        borders = (pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1])
        edges = [side for side, line in zip(("top", "bottom", "left", "right"), borders) if line.any()]
        result[name] = {"edges": edges}
        view = views.get(name)
        if view is not None and thing.center_xyz is not None:
            x, y, z = view.camera.position - np.asarray(thing.center_xyz)
            angle = degrees(atan2(hypot(x, y), z))
            if isfinite(angle):
                result[name]["from_vertical_deg"] = round(angle, 1)
    return result


def measure(thing, snap=None, scene=None, *, framing=False, appearance=True):
    record = scene.records.get(thing.id) if scene is not None else None
    # Scene stores a height for single-view fits only when it used the prior height.
    retained = None
    if len(thing.views) == 1 and record is not None and record.thing is thing:
        retained = record.height is not None
    rgb = _appearance(thing, snap) if appearance else {}
    return {
        "kind": "measure",
        "rgb_iqr": rgb,
        **({"framing": _framing(thing, rgb, scene)} if framing and rgb else {}),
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
        "round": getattr(thing, "round", None),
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
        self.physical = bool(feedback and feedback.physical)
        self.goals = []
        self.pending = {}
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
        if self.physical and name in ("track", "expect", "recent"):
            if host.over():
                raise Stop(host.over_reason())
            from .physical import GUIDE, _handle, resolve

            if name == "recent":
                return _plain(self.feedback.physical.recent())
            if name == "expect":
                intent, arm, target = args
                if intent not in ("grasp", "carry", "release") or arm not in ("left", "right") or (
                    target is not None and not _handle(target)
                ):
                    raise CallFailed("RobotError", GUIDE)
                self.pending[arm] = (intent, target)
                return None
            goals = resolve(args, kwargs)
            if goals is None:
                raise CallFailed("RobotError", GUIDE)
            self.goals = _plain(goals)
            return None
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
                    self.events.append(measure(result, after, host.scene, framing=self.physical))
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
                if self.pending:
                    from .intent import consume

                    expected = consume(self.pending, name, args, kwargs)
                    if expected:
                        self.calls[-1]["expected"] = _plain(expected)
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
            if self.physical:
                self.pending.clear()
                context["goals"] = self.goals
                for cue in ("BLOCKED", "short of target", "Grip left:", "Grip right:"):
                    if cue in visible:
                        context["visible"] += " " + cue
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
            if self.records is not None:
                self.records.evidence(packet)
            row, note = self.shadow.reduce(packet, self.feedback)
            if self.records is not None:
                self.records.shadow_cell(row)
            return note
        except Exception:  # noqa: BLE001 - the observer must not mask a native outcome
            self.disable()
