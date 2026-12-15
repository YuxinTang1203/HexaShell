"""Bridge explicit object selection to the current checked native motion, without dispatching it."""


def _center_plan(a, op):
    from copy import deepcopy
    from .gaph.proxy import Robot

    plan = deepcopy(a.operations.plan)
    if not plan or op["waypoint"]["stage"] != "pregrasp":
        raise ValueError("Centering requires a fresh pregrasp")
    pre, contact = plan["pregrasp"], plan["contact"]
    if any(p.get("pitch") != 90 or p.get("roll", 0) != 0 for p in (pre, contact)):
        raise ValueError("Centering requires a vertical grasp")
    target = op["instance_id"]
    w = Robot(a.gaph.dispatch).agp(target)
    proposal = w.refine_grasp(contact["xyz"], contact["yaw"], start_xyz=pre["xyz"], center_along=True)
    if proposal["status"] != "estimated":
        raise ValueError(f"Cannot confirm centered grasp: {proposal['reason']}")
    if not proposal["revised"]:
        return op
    pre["xyz"], contact["xyz"] = proposal["start_xyz"], proposal["xyz"]
    check = proposal["after"]
    plan.update(grasp_check=check, min_side_margin_m=check["min_side_margin_m"],
                projected_width_m=check["projected_width_m"])
    for key in ("trial_lift", "lift", "lift_status", "lift_reason"):
        plan.pop(key, None)
    geometry = dict(a.geometry, best=plan, candidates=[plan])
    geometry.pop("center_evidence", None)
    a.operations.proposed(geometry)
    a.geometry = geometry
    a.grasp_review.remember(geometry)
    a.incremental.clear()
    op = a.operations.view()
    offsets = proposal["along_offsets_m"]
    a.held_pose.expect_center(op, contact["xyz"][:2], max(offsets) - min(offsets))
    a.log(dict(kind="adaptive_center_plan", instance_id=target, plan_revision=op["plan_revision"],
               shift_m=proposal["shift_m"], xyz=contact["xyz"]))
    return op


def prepare_approach(a, target, *, arm, version, center_along=False):
    """Resolve the live operation on the host. Never execute client-supplied waypoints."""
    if (
        not a.gaph
        or type(center_along) is not bool
        or type(target) is not int
        or target <= 0
        or arm not in (None, "left", "right")
    ):
        raise ValueError(
            "Specify a measured Thing or its ID and an optional left or right arm"
        )
    op = a.operations.view() or {}
    same = (
        op.get("instance_id") == target
        and op.get("operation") == "grasp"
        and arm in (None, op.get("arm"))
    )
    if a.choice or target in a.loaded.values() or (arm is not None and arm in a.loaded):
        raise ValueError("Resolve the selection or held object before approaching")
    obj = a.objects.query(target)
    # Only the uninterrupted matched pregrasp can outlive its observation.
    resume = (
        same and a.operations.pregrasp and a.guard.pending_contact(op["arm"], target)
    )
    if version is not None and version != obj.get("version"):
        raise ValueError("Measurement replaced. Use the latest returned Thing for this ID. robot.things is not indexed by ID")
    if not resume and (
        not obj["current"] or obj.get("warning") or len(set(obj["views"])) < 2
    ):
        raise ValueError(
            "Need a current, clear multiview measurement before approaching"
        )
    if same and op.get("phase") == "contact":
        raise ValueError("Already at contact. Inspect the current hand before closing")
    if not same or not op.get("waypoint"):
        # Selecting one of several measured objects is an explicit intent. Never
        # infer it from observation order or from a nearby coordinate.
        if a.loaded and arm is None:
            raise ValueError("Specify the free arm while carrying another object")
        if not same or not a.focus:
            a.dispatch("adaptive_focus", (target,), dict(arm=arm, operation="grasp"))
        op = a.dispatch("adaptive_operation", (None,), {})
    side = op.get("arm")
    leg = op.get("waypoint") or {}
    source = op.get("source") or {}
    if (
        not leg
        or op.get("plan_source") != "ranked"
        or op.get("instance_id") != target
        or side not in a.host.rig.arms
        or arm not in (None, side)
        or source.get("version") != obj.get("version")
        or (op.get("recovery") or {}).get("reason") not in (None, "missing_descent")
        or a.operations.view(side) != op
    ):
        raise ValueError(
            "No current ranked approach. Inspect robot.operation() and refresh the observation"
        )
    if side in a.loaded or a.host.driver.holding(side) is not False:
        raise ValueError("Verify that the selected hand is empty first")
    if center_along:
        if not a.center_enabled or not a.held_pose or not a.grasp_review or not a.geometry or resume:
            raise ValueError("Centering requires AGP, fresh adaptive geometry and held-pose tracking")
        op = _center_plan(a, op)
        leg = op["waypoint"]
    fit = (a.operations.plan or {}).get("grasp_check", {})
    if fit.get("status") in ("needs_revision", "needs_observation"):
        raise ValueError(f"Inspect the proposed contact before approaching: {fit['reason']}. {fit['advice']}")
    if op.get("provisional"):
        # Preserve the actual checked plan, including a pregrasp receipt.
        a.focus = dict(instance_id=target, arm=side, operation="grasp", reference=None)
        a.candidate = None
        a.operations.accept_candidate()
        op = a.operations.view()
        a.log(dict(kind="adaptive_focus", focus=a.focus))
    a.log(
        dict(
            kind="adaptive_approach",
            instance_id=target,
            arm=side,
            operation_id=op["operation_id"],
            plan_revision=op["plan_revision"],
            stage=leg["stage"],
            step=a.host.snap.step,
        )
    )
    return op


def gated_check(gate, current, arm):
    """A restricted hand must have a real check even without operation-level recovery."""
    if current and current["reason"] in (
        "target_mismatch",
        "identity_lost",
        "hold_mismatch",
    ):
        return current
    for side in [arm] if arm else gate.host.rig.arms:
        state = gate.status(side)
        if not state["restricted"] or state["permitted"]:
            continue
        check = {
            k: state[k] for k in ("operation_id", "revision", "step", "arm", "reason")
        }
        check.update(kind="look", source="execution_gate")
        return check
    return current


def action_line(data, *, gaph):
    """Surface exactly one relevant next action after the structured evidence."""
    decision = data["next"]
    if data.get("execution_checks"):
        return decision["advice"]
    if check := decision.get("check"):
        return f"Inspect robot.check_recovery({check.get('arm')!r}) before retrying. It does not move."
    if (
        decision["reason"] == "multiple_instances"
        and gaph
        and any(c.get("center_xyz") and not c.get("identity_evidence") for c in data.get("choices", []))
    ):
        return (
            "Choose the intended ID from choices. For a clear grasp, robot.approach(id) "
            "MOVES to checked contact, leaving the hand open. Do not choose by order."
        )
    if (data.get("object") or {}).get("status") == "missing" and data.get("held_pose"):
        if decision["reason"] in ("verify_hold", "verify_lift", "identity"):
            return ("Inspect the grip and object motion in a clear raw view. Keep the grip. "
                    "If obscured, change viewpoint before remeasuring. No transport from a prediction alone.")
        return None
    if decision["reason"] == "identity":
        return (
            "Verify the held object against a clear current view before planning transport. "
            "A predicted center is not an identity check. If obscured, change viewpoint."
            if data.get("held_pose")
            else None
        )
    if decision["reason"] in (
        "release",
        "placement_check",
        "dropped",
        "effect_mismatch",
        "hold_mismatch",
        "ambiguity",
        "lift_mismatch",
    ):
        return None
    if gaph and (data.get("geometry") or {}).get("local_geometry") and not data.get("held_pose"):
        return ("Inspect geometry.local_geometry against current masks. At pitch=90 and roll=0, "
                "yaw=0 closes along world X, yaw=90 along Y. An outer normal alone gives no contact or clearance.")
    for side, held in data.get("held_pose", {}).items():
        if (
            gaph
            and held.get("center_xyz")
            and held.get("instance_id")
            and decision["reason"] != "test_lift"
        ):
            return (
                f"If stable, preview the desired OBJECT center with robot.carry_preview({side!r}, "
                f"center_xyz, instance_id={held['instance_id']}). Check clearance before moving."
            )
    op = data.get("operation") or {}
    if (
        gaph
        and op.get("waypoint")
        and op.get("plan_source") == "ranked"
        and decision["reason"]
        in (
            "ranked_grasp",
            "missing_descent",
            "remeasure",
            "native",
            "exploration_stall",
            "static",
            "cycle",
        )
    ):
        return approach_note(op, data.get("geometry"))
    return None


def approach_note(op, geometry=None):
    geometry = geometry or {}
    center = geometry.get("center_evidence")
    if (center and geometry.get("instance_id") == op["instance_id"]
            and geometry.get("arm") == op["arm"] and op["waypoint"]["stage"] == "pregrasp"):
        dx, dy = center["delta_xy_m"]
        return (
            f"Mask midpoint differs from ranked contact by XY ({dx*1000:+.1f},{dy*1000:+.1f}) mm "
            f"(estimated error {center['error_m']*1000:.1f} mm). Only for an intended symmetric whole "
            f"object and clear path, m=robot.approach({op['instance_id']}, arm={op['arm']!r}, "
            "center_along=True) MOVES to checked contact. Keep intentional offsets. Inspect before closing."
        )
    return (
        f"Only if #{op['instance_id']} is intended and clear, m=robot.approach({op['instance_id']}, "
        f"arm={op['arm']!r}) MOVES through checked contact. Inspect m, then close separately."
    )
