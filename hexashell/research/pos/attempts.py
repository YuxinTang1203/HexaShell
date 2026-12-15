"""Advisory progress and recovery from public robot events, independent of LLM cadence.

A cell may move, close, retreat and take a picture. Preserve the close result
across that sequence. Neither a hold report nor a change of pose establishes
object identity, support, or goal completion. Only the caller's audited goal
evidence can set progress.goal. A pattern is a prompt to check, never a veto.
"""

from __future__ import annotations

from collections import Counter, deque
from copy import deepcopy
from math import dist, isfinite
from types import SimpleNamespace

from ..execution import grip_reports, motion_parts

_ADVICE = {
    "empty_grasp": ("observe", "Check target identity and pose after the empty report, including thin material."),
    "held_unverified": ("verify", "Check that the intended object follows the gripper before transport."),
    "released_unverified": ("verify", "Inspect the target and support after retreat. Opening alone proves no placement."),
    "dropped": ("observe", "Relocate the lost object. Recheck the hold and transport path before retrying."),
    "blocked": ("observe", "Inspect actual contact and clearance before another approach or release."),
    "unreachable_or_path": ("compute", "Preview a different reachable approach, path or arm."),
    "execution_check": ("verify", "No motion was dispatched. Inspect this arm's grip and current gate evidence "
                        "before deciding whether to continue. Do not retry or confirm blindly."),
    "tool_error": ("repair", "Correct the tool or code error. Do not replay earlier motions blindly."),
}
_FAILURES = {"empty_grasp", "dropped", "blocked", "unreachable_or_path", "tool_error", "execution_check"}
_ARMS = ("left", "right")


def _pose(xyz, yaw):
    """Use complete, finite realized poses only. Targets and previews do not qualify."""
    if not isinstance(xyz, (tuple, list)) or len(xyz) != 3:
        return None
    if not all(isinstance(x, (int, float)) and isfinite(x) for x in (*xyz, yaw)):
        return None
    return dict(xyz=list(xyz), yaw=float(yaw))


def _changed(old, new):
    """Compare realized jaw centers and unoriented closing axes, not command strings."""
    if not old or not new:
        return None
    # Small pose noise is expected. A half turn exchanges the two parallel jaws.
    turn = abs((new["yaw"] - old["yaw"] + 90) % 180 - 90)
    return dist(new["xyz"], old["xyz"]) >= .005 or turn >= 10


class AttemptTracker:
    """Episode-local attribution by goal, object and arm; no evaluator access."""

    def __init__(self):
        self._recent = deque(maxlen=32)  # attempt boundaries, excludes retreats/observations
        self._window = deque(maxlen=6)   # cell-level non-progress within the current focus
        self._poses = {}
        self._loaded = set()
        self._state = {}
        self._counts = Counter(cells=0, info_progress=0, physical_progress=0, goal_progress=0)
        self._focus = self._focus_goal = None
        self._probes = deque(maxlen=6)
        self._credited = set()

    def context(self):
        return deepcopy(self._state)

    def report(self):
        return {"cells": 0, **self._counts}

    def credit_goal(self, goal):
        """Apply a delayed audit without making a fictitious cell or crediting a different goal."""
        if not self._state or goal in self._credited:
            return self.context()
        self._credited.add(goal)
        self._counts["goal_progress"] += 1
        self._recent = deque((x for x in self._recent if x["goal"] != goal), maxlen=self._recent.maxlen)
        if self._state["goal"] == goal:
            self._window.clear()
            self._probes.clear()
            self._state["progress"]["goal"] = True
            self._state.update(pattern=None, failures=0, route="act", retry_changed=None,
                               advice="Review the remaining obligations before selecting the next action.")
        return self.context()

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

    def failures(self, instance_id, arm):
        """Recent failed contact poses for ranking; never bind an anonymous failure to a Thing."""
        if instance_id is None or not self._focus:
            return []
        rows = [dict(arm=r["arm"], step=r["step"], **r["pose"])
                for r in self._misses(instance_id, arm) if r["pose"]]
        return deepcopy(rows[:8][::-1])

    def _events(self, record):
        """Yield (arm, outcome, realized contact). Handle each part of a simultaneous call."""
        name = record["name"]
        result = record.get("summary") or {}
        args = record.get("kwargs") or {}
        error = record.get("error") or ""
        if args.get("dry_run") or result.get("dry_run"):
            return
        ran = record.get("stateful", False)
        # Paired requests are checked before either side moves. Attribute a
        # refusal only to the side named by the host, never both or the last focus.
        check = result.get("execution_check")
        if error and not ran and check and check.get("arm") in _ARMS:
            yield check["arm"], "execution_check", None
            return
        call = SimpleNamespace(tool=name, summary=result, kwargs=args, stateful=ran, error=error)
        grips = {side: (closing, held) for side, closing, held in grip_reports(call)}
        if ran and name == "home":
            # A return to home invalidates the pose of every arm sent home,
            # even if only one side reported a loss.
            if args.get("arm") in _ARMS:
                self._poses.pop(args["arm"], None)
            else:
                self._poses.clear()
        for side, part, failure in motion_parts(call):
            if failure == "motion_shortfall":
                failure = "blocked"
            moving_side = name == "both" and (side not in grips or part.get("release_report"))
            moving_arm = name == "goto" and side == result.get("arm", args.get("arm"))
            if ran and (moving_arm or moving_side):
                angles = part.get("angles") or ()
                pose = _pose(part.get("at"), angles[1] if len(angles) == 3 else None)
                if side in _ARMS:
                    self._poses[side] = pose
                else:
                    self._poses.clear()
            if failure:
                if failure == "dropped":
                    if side in _ARMS:
                        self._loaded.discard(side)
                    else:
                        self._loaded.clear()
                yield side, failure, None
            elif side in _ARMS and side in grips:
                close, held = grips[side]
                loaded = side in self._loaded
                if held is False:
                    self._loaded.discard(side)
                if close and held is not None:
                    pose = _pose(args.get("xyz"), args.get("yaw")) or self._poses.get(side)
                    if held:
                        self._loaded.add(side)
                    yield side, "held_unverified" if held else "empty_grasp", pose
                elif not close and held is False and loaded:
                    yield side, "released_unverified", None
            elif ran and part.get("reached") is True:
                yield side, "moved", None

    def _attempt(self, goal, target, arm, outcome, pose, step):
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
        self._recent.append(dict(goal=goal, id=target, arm=arm, outcome=outcome,
                                 pose=pose, step=step, cell=self._counts["cells"]))
        self._counts[outcome] += 1
        changed = _changed(previous[0]["pose"], pose) if previous and outcome == "empty_grasp" else None
        if changed is not None:
            self._counts["changed_retries" if changed else "unchanged_retries"] += 1
        return (len(previous) + 1 if outcome in _FAILURES else 0), changed

    def _pattern(self, outcome, arm, failures, progress, pose, views):
        """Use short windows of observable events, not tentative belief labels."""
        if progress["goal"] or outcome in ("held_unverified", "released_unverified"):
            self._window.clear()
            return None
        if progress["info"]:
            self._window.clear()
        if failures >= 2:
            return "cycle" if outcome == "empty_grasp" else "static"
        if progress["info"] and not (outcome == "observed" and views):
            return None
        xyz = tuple(round(v, 3) for v in pose["xyz"]) if pose else None
        self._window.append((outcome, arm, xyz, views if outcome == "observed" else ()))
        window = list(self._window)
        for n in (2, 3):
            if len(window) >= 2 * n and window[-2 * n:-n] == window[-n:] and len(set(window[-n:])) > 1:
                return "cycle"
        if len(window) >= 3 and len(set(window[-3:])) == 1 and outcome != "moved":
            return "static"
        if len(window) == self._window.maxlen and sum(e[0] == "moved" for e in window) >= 3:
            return "drift"
        return None

    def update(self, records, *, goal, instance_id=None, step, evidence=None, error=None):
        """Record one cell. Only strict true values from the host count as evidence."""
        self._counts["cells"] += 1
        self._credited.clear()
        self._focus_goal = goal
        evidence = evidence or {}
        info, verified = evidence.get("info") is True, evidence.get("goal") is True
        outcome = "observed" if info or records else "idle"
        arm = changed = pose = None
        failures = 0
        target = instance_id
        for r in records:
            for side, event, contact in self._events(r):
                if event == "moved":
                    if outcome not in _ADVICE:
                        outcome, arm, pose = event, side, self._poses.get(side)
                    continue
                identity = r.get("instance_id", instance_id)
                if r["name"] == "both" or (
                    event == "dropped" and (r.get("summary") or {}).get("dropped_arms")
                    and side != (r.get("kwargs") or {}).get("arm")
                ):
                    # A shared focus is not evidence that both arms attempted the same instance.
                    identity = (r.get("arm_instances") or {}).get(side)
                n, delta = self._attempt(goal, identity, side, event, contact, r.get("step", step))
                # A hold on the other arm cannot cancel this arm's failed close.
                if outcome == "dropped" and event != "dropped" and side != arm:
                    continue
                if outcome in _FAILURES and event not in _FAILURES and side != arm:
                    continue
                outcome, arm, pose, target = event, side, contact, identity
                failures, changed = n, delta
        if error and outcome not in _ADVICE:
            outcome = "tool_error"
            failures, changed = self._attempt(goal, target, None, outcome, None, step)
        progress = dict(info=info, physical=outcome in ("held_unverified", "released_unverified", "moved"),
                        goal=verified)
        if self._focus != (goal, target):
            self._window.clear()
            self._probes.clear()
            self._focus = goal, target
        probing = (outcome == "observed" and evidence.get("info") is False and not verified
                   and not any(record.get("stateful") for record in records))
        if probing:
            self._probes.append(any(
                record["name"] == "goto" and (record.get("kwargs") or {}).get("dry_run")
                and not record.get("error") and (record.get("summary") or {}).get("reached") is True
                for record in records
            ))
        else:
            self._probes.clear()
        pattern = self._pattern(outcome, arm, failures, progress, pose, evidence.get("views", ()))
        if len(self._probes) >= 3 and all(list(self._probes)[-3:]):
            pattern = "preview_loop"
        elif len(self._probes) == self._probes.maxlen:
            pattern = "exploration_stall"
        route, advice = _ADVICE.get(outcome, ("act", ""))
        if pattern and outcome == "empty_grasp":
            route = "compute" if info else "observe"
            advice = ("The contact changed but still failed. Check target pose and local width."
                      if changed else "Recheck the target, then change centering, height or jaw axis before retrying.")
        elif pattern and outcome not in _ADVICE:
            route, advice = {
                "static": ("observe", "Reuse existing evidence or change the viewpoint to resolve one missing fact."),
                "cycle": ("repair", "Break the repeated sequence by changing the failed precondition."),
                "drift": ("verify", "Motions without verified progress. Check the target relation before continuing."),
                "preview_loop": ("repair", "Three cells found reachable previews without new evidence or motion. "
                                 "Check clearance and select a feasible next step or identify the missing fact. "
                                 "Reachability alone does not establish contact."),
                "exploration_stall": ("repair", "Six probes without new registered evidence or motion. "
                                      "Name the blocking fact. Change the approach or report stuck; "
                                      "do not repeat the same previews."),
            }[pattern]
        if target is not None and outcome == "observed":
            pending = list(self._misses(target, None))
            if pending:
                arm = pending[0]["arm"]
                failures = sum(x["arm"] == arm for x in pending)
                if pattern not in ("exploration_stall", "preview_loop"):
                    route = "compute" if info else "observe"
                    advice = "Compare local geometry with the previous failed contact before closing."
        self._state = dict(goal=goal, instance_id=target, step=step, arm=arm, outcome=outcome,
                           progress=progress, pattern=pattern, route=route, advice=advice,
                           failures=failures, retry_changed=changed)
        for key in ("info", "physical"):
            self._counts[key + "_progress"] += int(progress[key])
        if verified:
            return self.credit_goal(goal)
        if pattern:
            self._counts[pattern] += 1
        return self.context()
