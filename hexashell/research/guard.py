"""Check an intended close against the preceding arrival on the same arm.

Check the driver's open-descent classification and a matched pregrasp with
no intervening descent. Height alone is advisory and never assigns a target.
"""

import math
from collections import Counter, deque
from copy import deepcopy

from ..kernel.host import CallFailed
from ..motion.driver import BLOCK_LAG_M, RAISE_LAG_M, MotionError, parse_opening
from ..motion.pose import closing_axis_heading, rotation_of
from .approach import approach, refresh
from .gaph.arrival import compare_leg

_ARMS = ("left", "right")
_ADVICE = "Inspect the obstruction. Reposition the open hand before closing."


def _closes(value):
    if value is None:
        return False
    try:
        return parse_opening(value) <= 0.05
    except (MotionError, OverflowError):
        return False  # The native driver diagnoses malformed inputs.


def _offset_mm(actual, reference):
    return [round(1000 * (a - b), 1) for a, b in zip(actual, reference)]


def _axis_delta(angles, yaw):
    heading = closing_axis_heading(rotation_of(*angles))
    return (heading - yaw + 90) % 180 - 90


class ActionGuard:
    def __init__(self, host, log):
        self.host = host
        self.log = log
        self._arrivals = {}
        self._stops = {}
        self._measurements = deque(maxlen=32)
        self._plans = {}
        self._next = {}
        self._contact = set()
        self._counts = Counter(arrivals=0, severe_descents=0, refused_closes=0, corrections=0)

    def before(self, name, kwargs):
        """Inspect all close commands before dispatch. A refused pair moves neither arm."""
        self._contact.clear()
        if name not in ("goto", "gripper", "both") or kwargs.get("dry_run"):
            return
        for arm in _ARMS:
            if name == "both":
                spec = kwargs.get(arm)
                if not isinstance(spec, dict):
                    continue
                opening = spec.get("grip")
            elif kwargs.get("arm") == arm:
                spec = kwargs
                opening = kwargs.get("opening" if name == "gripper" else "grip")
            else:
                continue
            if spec.get("contact"):
                self._contact.add(arm)
            if not _closes(opening):
                continue
            stop = self._stops.get(arm)
            if stop:
                self._counts["refused_closes"] += 1
                self.log(
                    {
                        "kind": "adaptive_guard",
                        "action": "refused_close",
                        "tool": name,
                        "arm": arm,
                        "step": self.host.snap.step,
                        "obstruction_step": stop["step"],
                        "lag_mm": stop["lag_mm"],
                    }
                )
                raise CallFailed(
                    "Blocked",
                    f"{arm} close refused before any action. The open descent was "
                    f"blocked {stop['lag_mm']:.1f} mm short at step {stop['step']}. {_ADVICE}",
                )
            check = self._arrivals.get(arm, {}).get("approach")
            if check and check["missing_descent"] and arm not in self._contact:
                self._counts["refused_closes"] += 1
                self._counts["missing_descent_refusals"] += 1
                self.log(
                    dict(
                        kind="adaptive_guard",
                        action="refused_close",
                        reason="missing_descent",
                        arm=arm,
                        step=self.host.snap.step,
                        tool=name,
                        **check,
                    )
                )
                raise CallFailed(
                    "Blocked",
                    f"{arm} close refused before any action. Still at pregrasp, no descent. "
                    f"Estimated fingertip clearance {check['tip_gap_mm']:.1f} mm. "
                    "Inspect the object and preview the contact leg. For an unrelated close, "
                    "clear the grasp intent with robot.focus().",
                )

    def _comparison(self, arm, move, focus):
        if not focus or focus.get("arm") not in (None, arm):
            return None
        measurement = next((m for m in reversed(self._measurements) if m["id"] == focus["instance_id"]), None)
        if not measurement or not measurement["current_at_measurement"] or measurement["center_xyz"] is None:
            return None
        result = {
            "instance_id": measurement["id"],
            "step": measurement["step"],
            "provisional": bool(focus.get("provisional")),
            "from_center_mm": _offset_mm(move["at"], measurement["center_xyz"]),
        }
        yaw = measurement.get("grip_yaw")
        if yaw is not None and math.isfinite(yaw):
            result["axis_delta_deg"] = round(_axis_delta(move["angles"], yaw), 1)
        return result

    def _check_plan(self, arm, move, step, comparison, plans, prior):
        if move.get("release_report") or self.host.driver.squeezing(arm):
            return None
        target = comparison["instance_id"]
        if prior:
            if prior["instance_id"] != target:
                return None
            plans = [(prior["source"], prior["plan"])]
        value = compare_leg(arm, move, plans, next_contact=bool(prior))
        if value is None:
            return None
        check, plan = value
        check.update(instance_id=target, measurement_step=comparison["step"], step=step)
        stage, status = check["stage"], check["status"]
        if stage == "pregrasp" and status == "matched":
            self._next[arm] = {
                "instance_id": target,
                "step": step,
                "source": check["source"],
                "plan": deepcopy(plan),
            }
        self._counts[f"plan_{stage}_{status}"] += 1
        self.log(dict(kind="adaptive_plan_check", arm=arm, **check))
        return check

    def _arrival(self, arm, move, step, focus, steps, pending):
        self._counts["arrivals"] += 1
        # Driver.short is set for an open, empty descent held up on the way down.
        # It excludes intentional contact, a closed hand, and pushing the other arm.
        # Use the unrounded lag from the executed Move, including on a native halt.
        lag = move["lag_mm"]
        severe = self.host.driver.short[arm] is not None and lag >= 1000 * RAISE_LAG_M
        prior = self._stops.get(arm)
        if severe:
            self._counts["severe_descents"] += 1
            self._stops[arm] = {"step": step, "at": move["at"], "angles": move["angles"], "lag_mm": lag}
        elif prior and not move["blocked"] and move["reached"] and not move["dropped"]:
            # Holding position, waiting or reissuing the same target is not a correction.
            previous_heading = closing_axis_heading(rotation_of(*prior["angles"]))
            if (
                math.dist(move["at"], prior["at"]) >= BLOCK_LAG_M
                or abs(_axis_delta(move["angles"], previous_heading)) >= 10
            ):
                self._corrected(arm, step)
        row = {
            "step": step,
            "reached": move["reached"],
            "blocked": move["blocked"],
            "lag_mm": round(lag, 1),
            "offset_mm": _offset_mm(move["at"], move["target"]),
            "err_deg": round(move["err_deg"], 1),
            "close_blocked": arm in self._stops,
        }
        if move.get("geometry_review"):
            row["geometry_review"] = move["geometry_review"]
        if row["close_blocked"]:
            row.update(obstruction_step=self._stops[arm]["step"], advice=_ADVICE)
        comparison = self._comparison(arm, move, focus)
        review = row.get("geometry_review")
        if comparison and review and review.get("instance_id") != comparison["instance_id"]:
            # Keep the original intent; a contradictory pose cannot corroborate it.
            comparison = None
        if comparison:
            row["prior_measurement"] = comparison
            direct = step is not None and steps and step - steps == comparison["step"]
            follows = pending and step is not None and steps and step - steps == pending["step"]
            if (
                (direct or follows)
                and focus.get("operation", "grasp") == "grasp"
                and arm not in self._contact
            ):
                target = comparison["instance_id"]
                measurement = next(m for m in reversed(self._measurements) if m["id"] == target)
                plans = [
                    (key, p)
                    for key, (identity, p) in reversed(self._plans.items())
                    if str(identity) == str(target)
                ]
                if plans or follows:
                    leg = self._check_plan(arm, move, step, comparison, plans, pending if follows else None)
                    if leg:
                        row["plan_check"] = leg
                if row.get("plan_check", {}).get("status") in ("deviated", "missed"):
                    plans = []  # An edited or missed waypoint is not a confirmed pregrasp.
                check = (
                    approach(self.host, arm, move, measurement, plans)
                    if direct and arm not in self._stops
                    else None
                )
                if check:
                    row["approach"] = check
                    self._counts["pregrasp_matches" if check["missing_descent"] else "height_hints"] += 1
        self._arrivals[arm] = row
        self.log(dict(kind="adaptive_arrival", arm=arm, severe_descent=severe, **self.context()[arm]))

    def _corrected(self, arm, step):
        previous = self._stops.pop(arm)
        self._counts["corrections"] += 1
        self.log(
            {
                "kind": "adaptive_guard",
                "action": "repositioned",
                "arm": arm,
                "step": step,
                "obstruction_step": previous["step"],
            }
        )

    def pending_contact(self, arm, identity):
        leg = self._next.get(arm)
        return bool(leg and leg["instance_id"] == identity and leg["step"] == self.host.snap.step)

    def _retire(self, reason):
        """End a plan comparison. Revoke pose evidence, never a native obstruction."""
        self._next.clear()
        for arm, row in self._arrivals.items():
            old = row.pop("plan_check", None)
            if old:
                self.log(
                    {
                        "kind": "adaptive_plan_retired",
                        "arm": arm,
                        "stage": old["stage"],
                        "reason": reason,
                        "arrival_step": old["step"],
                        "instance_id": old["instance_id"],
                    }
                )

    def cancel_approach(self):
        """Cancel only the visual approach check when a new search starts."""
        self._plans.clear()
        self._retire("search_or_ambiguity")
        for row in self._arrivals.values():
            row.pop("approach", None)

    def after(self, record, step, *, focus=None, geometry=None, ambiguous=False):
        name, summary = record["name"], record["summary"]
        if record["stateful"] or "current_at_measurement" in summary or name in ("find", "adaptive_focus"):
            for row in self._arrivals.values():
                row.pop("geometry_review", None)
        if ambiguous or name == "find" or (name == "adaptive_focus" and not focus):
            self.cancel_approach()
        elif name == "adaptive_focus":
            for arm, row in self._arrivals.items():
                leg = row.get("plan_check")
                if leg and (
                    focus.get("operation") != "grasp"
                    or focus.get("arm") not in (None, arm)
                    or focus["instance_id"] != leg["instance_id"]
                ):
                    self._retire("changed_focus")
                if (
                    focus.get("operation") != "grasp"
                    or focus.get("arm") not in (None, arm)
                    or focus["instance_id"] != row.get("approach", {}).get("instance_id")
                ):
                    row.pop("approach", None)
        if "current_at_measurement" in summary:
            self._retire("measurement")
            self._measurements.append(summary)
            self._plans.clear()
            for arm, row in self._arrivals.items():
                check = row.pop("approach", None)
                if check and focus and focus.get("instance_id") == check["instance_id"]:
                    updated = refresh(self.host, arm, check, summary)
                    if updated:
                        row["approach"] = updated
        if not ambiguous and focus:
            query = summary if name == "gaph_query" else geometry
            if query and query.get("best") and query.get("status") == "estimated":
                self._plans["ranked"] = query["instance_id"], query["best"]
            if name == "gaph_fast" and summary.get("suggestion"):
                self._plans["fast"] = record["kwargs"]["instance_id"], summary["suggestion"]
        if not record["stateful"]:
            return
        pending = self._next.copy()
        self._retire("motion")
        # Never count wait, gripper opening, or a move of the other arm as a descent.
        if name == "home" and not record["error"]:
            side = record["kwargs"].get("arm", "both")
            for arm in _ARMS if side == "both" else (side,):
                if arm in self._stops:
                    if self.host._state().arms[arm].home_dist_m > 0.01:
                        continue
                    self._corrected(arm, step)
                self._arrivals.pop(arm, None)
        if name not in ("goto", "gripper", "both"):
            self._plans.clear()
            return
        parts = [summary.get(arm) for arm in _ARMS] if name == "both" else [summary]
        for part in parts:
            if not part or part.get("arm") not in _ARMS or part.get("dry_run"):
                continue
            arm = part["arm"]
            if "target" in part:
                self._arrival(arm, part, step, focus, summary.get("steps_used"), pending.get(arm))
            elif (
                "holding" in part
                and arm not in self._stops
                and (part.get("goal", 1) <= 0.05 or "approach" not in self._arrivals.get(arm, {}))
            ):
                self._arrivals.pop(arm, None)
        self._plans.clear()

    def context(self):
        rows = deepcopy(self._arrivals)
        for row in rows.values():
            if row.get("approach", {}).get("missing_descent"):
                row.update(close_blocked=True, advice=row["approach"]["advice"])
        return rows

    def report(self):
        return dict(self._counts)
