"""Build bounded adaptive guidance from already collected measurements and receipts.

The add_* functions edit the current response only, in the order chosen by Adaptive.decision.
They never update persistent episode state or dispatch tools.
"""

import math

from .tool_trace import current_measurement


def guide(selected):
    context = "POS_CONTEXT.adaptive" if "pos" in selected else "ADAPTIVE_CONTEXT.adaptive"
    lines = [
        f"Read {context} for the next check and o.guidance for a measurement-time snapshot.",
        (
            "robot.operation() gives current intent, arm, phase, latest result and recovery. "
            "Use robot.operation(arm) for separate hands. After refreshing a Thing read the new revision. "
            "When waypoint exists inspect clearance and preview with robot.goto(**waypoint['preview'], dry_run=True). "
            "Never repeat a completed leg blindly. Check the current operation again after any action."
        ),
        (
            "When next.check is present run robot.check_recovery() first. It only looks, remeasures or "
            "dry-runs one leg. Inspect the returned operation and evidence. A new association may differ "
            "from the intended target. After release select the next target with robot.focus(o)."
        ),
        (
            "Read robot.action_status(arm) after a move or grip, even within one cell. Check actual arrival. "
            "For robot.measure use a Thing object, not a numeric ID. For pixel selection pass (camera, (x,y)) as one target."
        ),
        "Only use current data. robot.focus(o, arm='left') records intent. robot.focus() clears it.",
        (
            "Check actual arrival before closing. A pregrasp is above contact. Inspect the gap and descend "
            "if clear. A missed descent or severe obstruction may raise Blocked. Inspect before retrying."
        ),
        (
            "A partial opening is not a close. Check the grip report and verify object motion in fresh raw views. "
            "Grip reports, plans and pose changes cannot certify an outcome."
        ),
        "robot.reobserve(o.id) MOVES an empty wrist to a suggested view and remeasures on arrival.",
    ]
    if "openvl" in selected:
        lines += [
            (
                "effect reports evidence, never completion. After a short lift remeasure the same ID. "
                "After release compare clear views of that ID before and after withdrawal."
            ),
            "Use robot.remeasure(o.id) after motion. A Thing ID is not an index into robot.things.",
            (
                "robot.object_memory(o) shows evidence. identity_evidence lists possible same views or parts. "
                "Check masks before choosing. A tentative link or visual_follow does not confirm identity."
            ),
        ]
    if "gaph" in selected:
        lines += [
            (
                "Start from the current robot.measure result o. Check its masks, identity, views and warning. "
                "GAPH reuses this Thing. robot.fast_grasp(o) returns an optional editable grip or None. "
                "At pitch=90 and roll=0 the fingers close along world X for yaw=0, Y for yaw=90. "
                "Reopen after a new measurement. Recheck after motion."
            ),
            (
                "For a clear multiview grasp, choose Thing o and call m=robot.approach(o) or robot.approach(o.id, arm=side). "
                "This MOVES the empty hand using the live ranked plan. It previews and verifies each native goto "
                "through contact and stops on mismatch. It never closes. Inspect m and use robot.gripper(m.arm, 'close') "
                "only if aligned. A partial opening will not grasp. Use explicit goto for a custom path."
            ),
            (
                "Use operation.waypoint for the current leg only. A refreshed contact can skip a confirmed "
                "pregrasp. Inspect arrival.plan_check for deviations before closing."
            ),
            (
                "Inspect Move.notes and "
                "m.geometry_review or robot.action_status(side)['arrival'].get('geometry_review'). A projected section is advisory. "
                "After moving remeasure if uncertain. Use robot.task_geometry(o, 'verify_placement', reference=base) "
                "on fresh views after release. For 'contain' supply opening (shape, size_m, center_xyz, yaw). "
                "Exterior dimensions alone cannot establish interior fit."
            ),
            "robot.geometry_scene() tracks measured and stale objects. Refresh before reuse. "
            "robot.plan_grasps(o, angles=[(pitch,yaw,roll)]) searches editable IK alternatives. "
            "Preview absolute line moves with robot.check_path(arm, waypoints, target=o, constraints=rules). "
            "Inspect move.path_review for swept risks. Geometry estimates cannot certify contact.",
            "geometry.best has editable waypoints. Check arrival at BOTH pregrasp and contact before closing.",
            (
                "For a known vertical rise set robot.focus(o, lift_m=rise_in_metres) to recheck from the actual "
                "trial pose. For relative geometry use robot.focus(o, reference=base, operation='stack')."
            ),
        ]
        if "no_agp" not in selected:
            lines.append(
                "robot.agp(o) opens calibrated masks. Inspect w=robot.agp(o), w.pixels(cam) in (row,col), "
                "w.grip_section(xyz=point, yaw=angle), w.visual_hull(low, high) and w.search_sections(). "
                "Use w.validate_grasp(xyz, (pitch,yaw,roll), start_xyz=pre) to check an edited pose. "
                "Try w.refine_grasp(xyz,yaw,start_xyz=pre) for a biased vertical grasp. "
                "Add center_along=True for symmetric parts requiring XY alignment. Use w.search_grasps(), w.validate_trajectory(points), w.features(low,high,axis), "
                "w.tool_ends(points), w.motion_axis(track), w.check_balance(contacts,normals,**loads), "
                "w.check_constraints(poses,rules) or w.operation_path(operation,origin,axis,**options) "
                "for insert, push, pull, pour or tool paths."
            )
    if {"gaph", "openvl"} <= set(selected) and "no_agp" not in selected:
        lines.append(
            "For a symmetric whole object with a suspect XY center, robot.approach(o, center_along=True) "
            "checks both axes before a vertical approach and uses a revised center for the immediate grip. "
            "Avoid this for handles and intentional offsets. Reserve turns to lower, release and withdraw."
        )
    return "\n".join(lines)


def geometry_summary(value):
    """Keep calibration arrays and complete candidate lists out of recurring model context."""
    keys = (
        "status",
        "operation",
        "arm",
        "instance_id",
        "reference_id",
        "step",
        "seq",
        "reason",
        "uncertainty_m",
        "alignment_error_m",
        "support_gap_m",
        "support_margin_m",
        "placement_margin_m",
        "fit_margin_m",
        "opening_source",
        "contained_consistent",
        "fit_consistent",
        "placement_consistent",
        "offset_reference_xyz_m",
        "placement_yaw_deg",
        "overlap_fraction",
        "support_consistent",
        "size_order",
        "metric",
        "placement_center_xyz",
        "offset_xy_m",
        "last_contact_check",
        "box_width_m",
        "open_gap_m",
        "section",
        "lift_m",
        "lift_source",
        "local_geometry",
        "arms_checked",
        "revision_mode",
        "revision_check",
        "resume_contact",
        "rejections",
        "axis_correction_deg",
        "center_evidence",
        "contact_floor_m",
        "estimated_top_m",
    )
    out = {k: value[k] for k in keys if k in value}
    if value.get("status") == "estimated" and value.get("candidates"):
        best = value["candidates"][0]
        out["best"] = {
            k: best[k]
            for k in (
                "pregrasp",
                "contact",
                "min_side_margin_m",
                "grasp_check",
                "projected_width_m",
                "previous_failures",
                "trial_lift",
                "lift",
                "lift_status",
                "lift_reason",
                "tilt_preview",
            )
            if k in best
        }
    return out


def current_choices(host, objects, pos):
    """Join current public Thing measurements to their own evidence, without choosing a target."""
    snap = host.snap
    if snap.pictures_behind:
        return []
    things = {t.id: t for t in host.scene.things()}
    choices = []
    for row in objects.query()["objects"]:
        identity = row["instance_id"]
        thing = things.get(identity)
        if (
            not row["current"]
            or not row["source"].get("measurement_id")
            or not thing
            or not current_measurement(thing, snap)
        ):
            continue
        choice = {
            "instance_id": identity,
            "label": row["label"],
            "measurement_id": row["source"]["measurement_id"],
            "views": len(set(thing.views)),
            "identity_evidence": row.get("identity_evidence", {}),
        }
        if thing.warning:
            choice["warning"] = thing.warning[:180]
        elif choice["views"] >= 2 and thing.center_xyz and all(map(math.isfinite, thing.center_xyz)):
            choice["center_xyz"] = [round(v, 4) for v in thing.center_xyz]
            if thing.size and all(map(math.isfinite, thing.size)):
                choice["size"] = [round(v, 4) for v in thing.size]
            for key in ("top", "grip_yaw", "err_mm"):
                value = getattr(thing, key)
                if value is not None and math.isfinite(value):
                    choice[key] = round(value, 4 if key == "top" else 2)
        if (
            pos
            and (record := pos.current_measurements.get(identity))
            and (
                record["motion_epoch"] == pos.motion_epoch
                and record["evidence_id"] in pos.evidence
                and record.get("step") == thing.step
            )
        ):
            choice.update(evidence_id=record["evidence_id"], call=record["call"])
        choices.append(choice)
    return sorted(choices, key=lambda c: c["instance_id"])[:6]


def add_held_lift(data, held):
    decision = data["next"]
    data["held_lift"] = held
    if held["status"] == "preview":
        decision.update(
            mode="verify",
            reason="held_lift",
            advice="Check that the object follows. If stable, inspect the fixed-wrist "
            "continuation from the actual pose and preview before moving.",
        )
    elif held.get("tilt_preview"):
        decision.update(
            mode="verify",
            reason="inspect_tilt",
            advice="Fixed wrist failed. Check identity, slip, tilt tolerance and obstacles. "
            "Only for a stable tilt-safe object, dry-run held_lift.tilt_preview first.",
        )
    elif held["status"] == "no_fixed_wrist_path":
        decision.update(
            mode="repair",
            reason="carry_path",
            advice="No tested fixed-wrist continuation. Preview a changed approach "
            "from the actual pose. Keep the grip and check for slip.",
        )
    elif held["status"] == "verify_displacement":
        decision.update(
            mode="verify",
            reason="object_displacement",
            advice="Jaw height alone is insufficient. Verify object displacement and grip.",
        )


def add_arrival(data, arrival, *, can_reposition, budget_low):
    decision = data["next"]
    data["arrival"] = arrival
    stopped = [a for a, item in arrival.items() if item["close_blocked"]]
    if stopped and can_reposition:
        decision.update(
            mode="repair",
            reason="blocked_descent",
            advice=f"Inspect the obstruction and reposition {', '.join(stopped)} before closing.",
            request_review=not budget_low and data["attempt"].get("failures", 0) >= 2,
        )
        missed = [a for a in stopped if arrival[a].get("approach", {}).get("missing_descent")]
        if missed and len(missed) == len(stopped):
            decision.update(reason="missing_descent", advice=arrival[missed[0]]["approach"]["advice"])


def add_effects(data, evidence, loaded, *, choice, release, budget_low):
    decision = data["next"]
    if evidence:
        data["effects"] = evidence
    if (
        len(loaded) == 1
        and data.get("object", {}).get("status") != "missing"
        and decision["reason"] in ("verify_hold", "test_lift", "verify_displacement")
        and not choice
        and not release
    ):
        side = next(iter(loaded))
        check = evidence.get(side, {})
        if check.get("status") == "consistent" and check["outcome"] == "holding":
            decision.update(
                mode="act",
                reason="motion_consistent",
                request_review=False,
                advice=f"Motion agrees with the {side} grip. Check clearance and identity "
                "before continuing. Do not infer completion.",
            )
    if (
        not choice
        and any(e["status"] == "inconsistent" for e in evidence.values())
        and decision["reason"] not in ("blocked_descent", "missing_descent", "dropped", "lift_mismatch")
    ):
        data.pop("held_lift", None)
        decision.update(
            mode="verify",
            reason="effect_mismatch",
            request_review=not budget_low,
            advice="Observed displacement disagrees. Recheck identity, grasp and support in current views.",
        )


def add_operations(data, operations):
    decision = data["next"]
    operation = operations.view()
    if operation:
        data["operation"] = operation
        if (
            operation.get("waypoint")
            and operation["phase"] == "pregrasp"
            and decision["reason"] in ("ranked_grasp", "remeasure", "native", "missing_descent")
        ):
            decision["advice"] = (
                "Pregrasp reached. Check clearance and preview operation.waypoint for contact before closing."
            )
    other = {
        arm: operations.view(arm) for arm, row in operations.arms.items() if row is not operations.active
    }
    if other:
        data["arm_operations"] = other
