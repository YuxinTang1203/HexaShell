"""Compare executed motions with a proposed GAPH leg, never issue a motion.

A pose match is not evidence of physical contact or of which object is present.
The intended pose and actual arrival are evaluated independently. Exchanging
the two jaws of an open hand is equivalent only for their physical orientation.
"""

import math

from ...geometry import angle_between
from ...motion.driver import BLOCK_LAG_M, REACH_DEG, REACH_M
from ...motion.pose import finger_flip, rotation_of


def _errors(xyz, angles, expected):
    desired = rotation_of(expected.get("pitch", 90), expected["yaw"], expected.get("roll", 0))
    rot = rotation_of(*angles)
    angle = min(angle_between(rot, desired), angle_between(rot, finger_flip(desired)))
    return math.dist(xyz, expected["xyz"]), math.degrees(angle)


def _leg_check(move, pose):
    command, command_deg = _errors(move["target"], move["target_angles"], pose)
    actual, actual_deg = _errors(move["at"], move["angles"], pose)
    arrived = move["reached"] and not move["blocked"] and not move["dropped"]
    return {
        "command_match": command <= BLOCK_LAG_M and command_deg <= REACH_DEG,
        "arrival_match": bool(arrived and actual <= REACH_M and actual_deg <= REACH_DEG),
        "command_mm": round(1000 * command, 1),
        "command_deg": round(command_deg, 1),
        "arrival_mm": round(1000 * actual, 1),
        "arrival_deg": round(actual_deg, 1),
    }


def compare_leg(arm, move, plans, *, next_contact=False):
    """Choose the nearest same-arm plan. A prior match allows only the next descent."""
    if not move.get("target_angles"):
        return None
    choices = []
    for source, plan in plans:
        for stage in ("contact",) if next_contact else ("pregrasp", "contact"):
            pose = plan[stage]
            if pose["arm"] != arm:
                continue
            # Without a previous leg we have no reason to link an unrelated motion.
            if not next_contact and math.dist(move["target"], pose["xyz"]) > REACH_M:
                continue
            result = _leg_check(move, pose)
            score = (not result["command_match"], result["command_mm"], result["command_deg"])
            choices.append((score, source, plan, stage, result))
    if not choices:
        return None
    _, source, plan, stage, result = min(choices, key=lambda row: row[0])
    if not result["command_match"]:
        status = "deviated"
        advice = "Command differs from the proposed leg. Check your edited pose and the actual arrival."
    elif not result["arrival_match"]:
        status = "missed"
        advice = (
            "The requested leg did not arrive cleanly. Inspect the actual pose and blockage before closing."
        )
    elif stage == "pregrasp":
        status = "matched"
        advice = "At pregrasp. Check clearance and preview the contact leg from this pose before descending."
        result["remaining_descent_mm"] = round(1000 * (move["at"][2] - plan["contact"]["xyz"][2]), 1)
    else:
        status = "matched"
        advice = (
            "At the proposed contact pose. Verify identity and clearance. Pose alone cannot confirm a grasp."
        )
    if stage == "contact":
        contact = plan["contact"]
        # This compares arrival with the old projected slice. It cannot confirm object motion.
        axis = rotation_of(contact.get("pitch", 90), contact["yaw"], contact.get("roll", 0))[:, 1]
        diff = [x - y for x, y in zip(move["at"], contact["xyz"])]
        offset = abs(sum(c * d for c, d in zip(axis, diff)))
        result["closing_offset_mm"] = round(1000 * offset, 1)
        result["height_delta_mm"] = round(1000 * diff[2], 1)
        margin = plan.get("min_side_margin_m")
        if margin is not None and offset >= margin:
            result["outside_projected_margin"] = True
            advice = "Arrival uses up the estimated jaw margin. Recheck centering and object motion before closing."
    result.update(source=source, stage=stage, status=status, advice=advice, follows_pregrasp=next_contact)
    return result, plan
