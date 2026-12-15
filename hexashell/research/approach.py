"""Read-only checks for an omitted descent after an open pregrasp."""

import math

from ..motion.driver import BLOCK_LAG_M, DESCENT_M, REACH_DEG, REACH_M
from ..motion.pose import closing_axis_heading, rotation_of


def _clearance(rig, at, angles, measurement):
    """Approximate lower finger clearance over the measured top, including tilt."""
    top = measurement.get("top")
    if top is None or not math.isfinite(top) or abs(angles[0] - 90) > REACH_DEG:
        return None
    tilt = abs(math.cos(math.radians(angles[0])))
    return at[2] - top - (rig.tip_reach - rig.grasp_reach) - rig.gripper.open_gap_m * tilt / 2


def _separated(measurement, gap):
    error = measurement.get("err_mm")
    return (
        error is not None
        and math.isfinite(error)
        and error >= 0
        and gap > max(BLOCK_LAG_M, 2 * error / 1000)
        and len(set(measurement.get("views", []))) >= 2
        and not (measurement.get("on") or "").startswith("held by")
    )


def _matched(arm, move, plan):
    """Allow rounding and the driver's equivalent half-turn, never match by height alone."""
    pre, contact = plan["pregrasp"], plan["contact"]
    heading = closing_axis_heading(rotation_of(*move["angles"]))
    return (
        arm == pre["arm"] == contact["arm"]
        and math.dist(move["target"], pre["xyz"]) <= REACH_M
        and math.dist(move["at"], pre["xyz"]) <= REACH_M
        and abs((heading - pre["yaw"] + 90) % 180 - 90) <= REACH_DEG
        and move["at"][2] - contact["xyz"][2] >= DESCENT_M
    )


def approach(host, arm, move, measurement, plans):
    """Only a checked plan match can block a close. Other high poses are advisory."""
    if not move["reached"] or move["blocked"] or move["dropped"] or move.get("release_report"):
        return None
    if not measurement.get("current_at_measurement") or not measurement.get("center_xyz"):
        return None
    if host.driver.squeezing(arm) or host.driver.now.arms[arm].gripper < 0.3:
        return None
    gap = _clearance(host.rig, move["at"], move["angles"], measurement)
    if gap is None or gap <= BLOCK_LAG_M:
        return None
    source = next((source for source, plan in plans if _matched(arm, move, plan)), None)
    # Never call a high observation or a transit far from the target a pregrasp.
    if (
        not source
        and math.dist(move["at"][:2], measurement["center_xyz"][:2]) > host.rig.gripper.open_gap_m / 2
    ):
        return None
    return {
        "instance_id": measurement["id"],
        "measurement_step": measurement["step"],
        "source": source or "height_only",
        "tip_gap_mm": round(1000 * gap, 1),
        "missing_descent": bool(source and not measurement.get("warning") and _separated(measurement, gap)),
        "advice": "Check the contact leg before closing. The fingers appear above the measured top.",
    }


def refresh(host, arm, check, measurement):
    """A same-instance refresh is not a motion. It can revoke, never establish, a veto."""
    if not measurement.get("current_at_measurement") or measurement.get("id") != check["instance_id"]:
        return None
    state = host._state().arms[arm]
    gap = _clearance(host.rig, state.at, state.angles, measurement)
    if gap is None or gap <= BLOCK_LAG_M:
        return None
    # A warning on a later view cannot establish a new pose. Retain prior evidence
    # of the skipped leg only when the new top independently leaves clearance.
    return dict(
        check,
        measurement_step=measurement["step"],
        tip_gap_mm=round(1000 * gap, 1),
        missing_descent=bool(check["missing_descent"] and _separated(measurement, gap)),
    )
