"""Choose one non-moving check from actual receipts, independently of the foreground goal."""

from copy import deepcopy


_HOLD = {"identity_lost", "target_mismatch", "hold_mismatch"}


def select_check(operations, loaded, step, *, ambiguous=False, arm=None):
    """Return a fresh, versioned check. Only the proxy can request its native calls."""
    if ambiguous:
        return None
    active = operations.active
    rows = [r for r in operations.arms.values() if r is not active]
    if active:
        rows.append(active)
    ranked = []
    for row in rows:
        recovery = row.get("recovery")
        side = row["arm"]
        if not recovery or (arm and side != arm):
            continue
        result = row.get("result") or {}
        reason = recovery["reason"]
        if reason in _HOLD:
            if side not in loaded:
                continue
            rank = 3
        elif reason == "dropped" and (row is active or row.get("failure_step") == step):
            rank = 2
        elif row is active or (
            reason == "unreachable" and row.get("failure_step") == step
        ):
            rank = 1
        else:
            continue
        if reason == "unreachable" and row.get("failure_step") == step:
            # Most recent actual refusal wins over old plans and operation creation order.
            ordinal = recovery.get("refusal_seq", 0)
        else:
            ordinal = 0
        ranked.append((rank, ordinal, result.get("step") or 0, row["operation_id"], row))
    if not ranked:
        return None

    row = max(ranked, key=lambda item: item[:4])[-1]
    recovery = row["recovery"]
    result = row.get("result") or {}
    reason, side = recovery["reason"], row["arm"]
    check = dict(
        operation_id=row["operation_id"],
        revision=row["revision"],
        step=step,
        arm=side,
        reason=reason,
        kind="look",
    )
    if "refusal_seq" in recovery:
        check["refusal_seq"] = recovery["refusal_seq"]
    preview = None
    if reason == "missing_descent" and row.get("phase") == "pregrasp":
        leg = row.get("waypoint") or {}
        if leg.get("stage") == "contact" and side not in loaded:
            preview = {k: v for k, v in leg["preview"].items() if k != "grip"}
    elif reason == "unreachable" and row.get("failure_step") == step:
        preview = (recovery.get("refusal") or {}).get("alternative_preview")
    if preview and preview.get("arm") == side and "grip" not in preview:
        check.update(kind="preview", preview=dict(deepcopy(preview), dry_run=True))
    elif reason in _HOLD:
        # A unique hint is a measurement request only. No choice among competing IDs.
        hints = result.get("unverified_carry_ids") or []
        target = loaded[side]
        if not target and len(hints) == 1:
            target = hints[0]
        if target and target not in [i for a, i in loaded.items() if a != side]:
            check.update(kind="measure", targets=[target])
    elif reason in ("empty_grasp", "dropped", "localization", "placement_mismatch"):
        target = row["instance_id"]
        if reason == "placement_mismatch":
            target = result.get("instance_id")
        if target:
            targets = [target]
            if row["reference"] and row["reference"] != target:
                targets.append(row["reference"])
            check.update(kind="measure", targets=targets)
    return check


def check_key(check):
    return check["operation_id"], check["step"], check["reason"], check.get("refusal_seq")


def route_check(data, check, last=None):
    """Do not let a generic trial lift or stale approach override an unresolved grip."""
    decision = data["next"]
    if not check:
        return
    if (
        decision["reason"] in ("ambiguity", "release", "dropped")
        and check["reason"] != decision["reason"]
    ):
        return
    reason = check["reason"]
    if (
        reason not in _HOLD
        and reason != "placement_mismatch"
        and decision["reason"]
        in ("lift_mismatch", "effect_mismatch", "placement_check")
    ):
        return
    if reason == "unreachable" and decision["reason"] == "no_candidate":
        return
    if reason in _HOLD:
        for key in ("held_lift", "geometry", "wrist_view"):
            data.pop(key, None)
    elif reason == "localization" and decision["reason"] not in (
        "native",
        "change_view",
        "remeasure",
        "localization",
        "failed_contact",
        "ground",
        "ranked_grasp",
    ):
        return
    elif reason not in (
        "missing_descent",
        "obstruction",
        "dropped",
        "placement_mismatch",
        "unreachable",
        "empty_grasp",
        "localization",
    ):
        return
    elif decision["reason"] in (
        "blocked_descent",
        "missing_descent",
    ) and reason not in ("missing_descent", "obstruction"):
        return
    arm = check["arm"]
    row = data.get("operation") or {}
    if row.get("operation_id") != check["operation_id"]:
        row = data["arm_operations"][arm]
    instruction = row["recovery"]["advice"]
    if reason == "unreachable" and arm and row["phase"] == "holding":
        instruction = "Keep the grip. Inspect the refused endpoint and clearance before changing the carry path."
    mode = (
        "verify"
        if reason in _HOLD or reason == "placement_mismatch"
        else (
            "repair"
            if check["kind"] == "preview" or reason in ("obstruction", "unreachable")
            else "observe"
        )
    )
    if last == check_key(check):
        decision.update(
            mode=mode,
            reason=reason,
            advice=instruction + " Inspect the last check before retrying.",
        )
        return
    # Keep execution arguments out of the public check token.
    public = {k: v for k, v in check.items() if k != "preview"}
    decision.update(
        mode=mode,
        reason=reason,
        check=public,
        advice=f"{instruction} Run robot.check_recovery({arm!r}) for a non-moving {check['kind']} check.",
    )
