"""Executor-only interpretation of public observations. Never authorizes an action."""

import math

from .local_world import LocalWorld


def geometry_gap(g):
    op = g.get("operation")
    if op == "contain":
        if g.get("opening_source") == "outer_box":
            return (
                "inner_opening",
                "What are the inner opening and depth? Outer dimensions cannot establish containment.",
            )
        key = "contained_consistent"
    elif op == "verify_placement":
        key = "placement_consistent"
    else:
        return None
    if g.get(key) is False:
        return (
            "geometry_mismatch",
            "Which constraint failed? Reconcile the measured offset or fit before claiming success.",
        )
    if g.get(key) is not True or g.get("status") != "estimated":
        return "geometry_unknown", "Which view or measurement can resolve the uncertain spatial relation?"
    return None


def question(world, route, query):
    focus = route.get("focus") or {}
    obj = route.get("object") or {}
    geometry = route.get("geometry") or query or {}
    target = focus.get("instance_id") or geometry.get("instance_id")
    arm = focus.get("arm")
    reference = focus.get("reference")
    objects = {o["id"]: o for o in world["objects"]}
    relations = [r for r in reversed(world["relations"]) if r["status"] == "current"]
    if not target:
        # Do not pick one of several unrelated objects by measurement order.
        ids = {r["id"] for r in relations} | {i for i, o in objects.items() if o["status"] != "stale"}
        if len(ids) == 1:
            target = next(iter(ids))

    def ask(reason, text, row=None):
        result = dict(reason=reason, ask=text)
        if target:
            result["instance_id"] = target
        if arm:
            result["arm"] = arm
        if row:
            result.update(
                {k: row[k] for k in ("source", "call", "arm", "reference_id") if row.get(k) is not None}
            )
        return result

    if route.get("choices"):
        return ask("identity", "Which visible instance matches the intended target?")
    if not target:
        return None
    relevant = [r for r in relations if r["id"] == target and (not arm or r.get("arm", arm) == arm)]
    current = objects.get(target, {})
    for row in relevant:
        if row["kind"] == "conflict" and row.get("basis") == "gaph_query":
            if reference in (None, row.get("reference_id")):
                return ask(
                    "support_conflict", "Why do the native support report and geometric check disagree?", row
                )
            continue
        if row.get("reason") == "empty_hand_vs_hold":
            return ask(
                "grip_conflict",
                "Does the intended object remain in the hand? The grip and visual reports disagree.",
                row,
            )
        if row["kind"] == "conflict":
            return ask("identity", "Does this measurement still describe the same instance?", row)
    if (obj.get("lift_check") or {}).get("status") == "inconsistent":
        return ask(
            "lift_mismatch",
            "Why did object displacement disagree with jaw movement? Check identity and slip.",
        )
    for row in relevant:
        if row["kind"] == "drop" and current.get("call", -1) <= row["call"]:
            return ask("drop", "Where is the object after the reported drop?", row)
    if current.get("status") in ("missing", "uncertain") or obj.get("warning"):
        return ask(
            "visibility",
            "Can a clear view resolve identity and pose without relying on an occluded estimate?",
            current,
        )
    for row in relevant:
        if row["kind"] == "uncertainty":
            return ask(
                "relation_uncertain",
                "Can the reported hand and support relations coexist? Check identity and contact before relying on them.",
                row,
            )
    if geometry.get("instance_id") == target and reference in (None, geometry.get("reference_id")):
        if gap := geometry_gap(geometry):
            return ask(*gap, geometry)
    for row in relevant:
        if row["kind"] == "release":
            if not any(
                r["kind"] in ("support", "contain")
                and r["call"] > row["call"]
                and r.get("consistent", True)
                and reference in (None, r.get("reference_id"))
                for r in relevant
            ):
                return ask(
                    "landing", "What supports the object at its actual landing point after release?", row
                )
        if row["kind"] == "hold" and (obj.get("lift_check") or {}).get("status") != "consistent":
            return ask("hold", "Is this the intended object and does it move with the hand?", row)
    return None


def center_checks(pos, world):
    """Test an executor-supplied tolerance against a fresh multi-view estimate."""
    current = {o["id"]: o for o in world["objects"] if o["status"] == "current"}
    for key, check in pos.local_progress.center_checks.items():
        instance = check["instance_id"]
        row = current.get(instance)
        sample = pos.current_measurements.get(instance)
        if not row or not sample or sample["call"] != row["call"]:
            continue
        target = check["target_m"]
        error = math.dist(sample["center_xyz"][: len(target)], target) * 1000
        uncertainty = sample["err_mm"]
        tolerance = check["tolerance_m"] * 1000
        if not math.isfinite(error):
            continue
        status = "uncertain"
        if error - uncertainty > tolerance:
            status = "outside"
        elif error + uncertainty <= tolerance:
            status = "inside"
        yield dict(
            id=key,
            instance_id=instance,
            source=row["source"],
            call=row["call"],
            target_m=target.copy(),
            tolerance_mm=tolerance,
            error_mm=round(error, 3),
            uncertainty_mm=round(uncertainty, 3),
            status=status,
        )


class LocalReasoning:
    def __init__(self):
        self.world = LocalWorld()
        self.query = None
        self.audit = None
        self.outcome = None

    def observe(self, pos, records):
        self.world.observe(pos, records)
        self.outcome = None
        for r in records:
            if r.stateful:
                self.query = None
            elif r.tool == "gaph_query":
                self.query = dict(r.summary, source=f"obs-{pos.sequence}", call=r.index) if r.ok else None
            elif self.query and r.tool in (
                "measure",
                "openvl_remeasure",
                "openvl_locate_candidate",
                "locate_candidate",
            ):
                if r.summary.get("id") in (self.query.get("instance_id"), self.query.get("reference_id")):
                    self.query = None

    def context(self, pos, route):
        world = self.world.context(pos)
        result = {}
        if any(world.values()):
            result["world"] = world
        if not pos.sequence:
            return result
        query = self.query if self.query and self.query["source"] in pos.evidence else None
        if not pos.approved and (gap := question(world, route or {}, query)):
            result["active_question"] = gap
        if checks := list(center_checks(pos, world)):
            result["center_checks"] = checks
            focus = ((route or {}).get("focus") or {}).get("instance_id")
            for check in checks:
                if pos.approved or "active_question" in result:
                    break
                if focus not in (None, check["instance_id"]):
                    continue
                if check["status"] != "inside":
                    result["active_question"] = dict(
                        reason="center_" + check["status"],
                        instance_id=check["instance_id"],
                        source=check["source"],
                        call=check["call"],
                        id=check["id"],
                        ask="Is the intended center correct? Check the offset before claiming this condition."
                        if check["status"] == "outside"
                        else "Can another view resolve the center tolerance boundary?",
                    )
        progress = dict(sequence=pos.sequence, task_approved=pos.approved)
        if pos.local_progress.last_change.get("info") == pos.sequence:
            progress["new_information"] = True
        if self.outcome:
            progress["driver_outcome"] = self.outcome
        if world["motion"]:
            progress["observed_displacement_ids"] = [row["id"] for row in world["motion"]]
        if self.audit:
            progress["last_satisfied_review"] = dict(
                self.audit, this_cell=self.audit["sequence"] == pos.sequence
            )
        result["progress"] = progress
        return result
