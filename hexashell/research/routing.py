"""Choose a single next intervention from public evidence. No actions or model calls here."""

from __future__ import annotations


def route(attempt, *, choice=False, release=None, observation=None, geometry=None,
          question=None, trapped=None, budget_low=False, pending=None):
    """Independent verification takes priority over reusing geometry or retrying a move."""
    observation = observation or {}
    action = observation.get("action")
    outcome = attempt.get("outcome")
    pattern = attempt.get("pattern")
    failures = attempt.get("failures", 0)

    def decision(mode, reason, advice, *, review=False, compute=False):
        return dict(mode=mode, reason=reason, advice=advice,
                    request_review=bool(review and not budget_low), compute=compute)

    if choice:
        return decision("observe", "ambiguity", "Inspect the numbered image and select the intended mask.")
    if release or pending == "release":
        if not release or release["phase"] == "need_view":
            return decision("verify", "release", "Withdraw if needed and show an unobstructed raw view of the placement.")
        return decision("verify", "placement_check",
                        "Check identity and support in the post-release view. Remeasure both objects if uncertain.",
                        review=True, compute=True)
    if outcome == "dropped" or pending == "dropped":
        return decision("observe", "dropped", "Locate the dropped object and recheck any support it disturbed.",
                        review=True)
    if pending == "lifted_unverified":
        return decision("verify", "verify_displacement",
                        "The jaws already rose. Check a fresh raw view for target displacement and slip. "
                        "Do not repeat a blind trial or infer success from jaw motion.")
    if outcome == "held_unverified" or pending == "holding":
        return decision("verify", "test_lift",
                        "Inspect a short lift. Compare target displacement with the jaw motion before transport.")
    if action == "inspect_identity":
        return decision("observe", "identity", observation["reason"], review=bool(pattern))
    # Never let a cached geometric warning hide a new execution failure
    # or cause the same read-only query to be repeated indefinitely.
    if outcome in ("blocked", "unreachable_or_path", "tool_error"):
        return decision("repair", outcome, attempt.get("advice"), review=failures >= 2)
    partial = geometry and geometry.get("best", {}).get("lift_status") == "trial_only"
    if geometry and (partial or geometry["status"] in ("needs_observation", "no_candidate")):
        if pattern in ("preview_loop", "exploration_stall", "static", "cycle") and outcome == "observed":
            warning = ("Only the short vertical lift passed. " if partial else "No verified grasp yet. ")
            return decision("repair", pattern, warning + (attempt.get("advice") or "Change the approach."),
                            review=not partial)
    if geometry and geometry["status"] in ("needs_observation", "no_candidate"):
        if geometry.get("local_geometry"):
            return decision("observe", geometry["status"],
                            "Inspect the local outer edge at the assumed height. Check the opposing surface "
                            "and finger clearance in current views before choosing any contact.", review=bool(pattern))
        advice = {
            "no_vertical_contact_below_top": "Thin or uncertain target. Check grip_yaw and fingertip clearance "
                                             "in a different view. Do not lower the contact through the support.",
            "need_multiview_geometry": "Get a second clear camera angle, then use robot.remeasure(o.id).",
            "review_measurement_warning": "Inspect the masks and warning. A section alone cannot justify a grasp. "
                                          "Change the view and use robot.remeasure(o.id).",
            "probed_sections_exceed_opening": "Look for a narrower part. The tested sections exceed the jaw opening.",
            "trial_lift_unreachable": "A short vertical lift failed. Change contact or approach before closing.",
            "ik_or_path_failed": "No tested vertical approach worked. Inspect the rejected legs and change contact or pose.",
            "ik_or_path_failed_try_another_arm": "Check clearance and consider a different approach or arm.",
        }.get(geometry.get("reason"), "Check the matching masks and change the viewpoint or approach.")
        return decision("observe" if geometry["status"] == "needs_observation" else "repair",
                        geometry["status"], advice, review=bool(pattern))
    if outcome == "empty_grasp" or (failures and action in ("remeasure", "inspect_contact")):
        if action in ("inspect_contact", "reuse") and not geometry:
            return decision("compute", "failed_contact", "Compare local sections with the failed grasp.", compute=True)
        if not geometry:
            return decision("observe", "empty_grasp",
                            "Refresh the intended instance. Check contact position and width before retrying.",
                            review=failures >= 2)
    if partial:
        if geometry["best"].get("tilt_preview"):
            return decision("verify", "tilt_option",
                            "Only the short vertical lift passed. An alternate pitch passed IK from the "
                            "predicted trial pose. Check whether tilt is acceptable, then verify grip and "
                            "recheck from the actual trial before using any continuation.")
        return decision("repair", "partial_lift",
                        "Only the short lift passed. Check a different carry path or contact before closing.")
    if pattern == "exploration_stall" and not trapped:
        if geometry and geometry.get("operation") == "grasp" and geometry["status"] == "estimated":
            return decision("act", pattern, "Use the ranked alternatives to choose a feasible next step. "
                            "Check identity and clearance first; report a concrete blocker if none is usable.")
        if not geometry and action in ("reuse", "inspect_contact"):
            return decision("compute", pattern, "Compare alternatives on the current target instead of repeating probes.",
                            compute=True)
    if pattern or trapped:
        mode = attempt.get("route", "repair") if pattern else "repair"
        return decision(mode, pattern or "belief_trapping",
                        attempt.get("advice") if pattern else trapped["instruction"],
                        review=True, compute=mode == "compute")
    if geometry and geometry.get("status") == "estimated":
        if geometry.get("operation") == "grasp":
            return decision("act", "ranked_grasp",
                            "Check clearance and arrival at each leg. Close separately. If holding, test a short lift.")
        if geometry.get("operation") == "stack" and geometry.get("support_consistent") is False:
            return decision("repair", "support_gap", "Inspect the measured offset and support gap before correcting.")
        return decision("act", "relative_geometry", "Use the comparison for planning. Check the actual outcome in a view.")
    if question and not attempt.get("progress", {}).get("info"):
        return decision("observe", "knowledge_gap", str(question)[:180])
    if action in ("change_view", "ground", "remeasure", "verify_lift", "verify_placement"):
        return decision("observe", action, observation["reason"])
    if action == "compare_size" or failures or attempt.get("route") == "compute":
        return decision("compute", "task_geometry", "Compare alternatives on current measurements.", compute=True)
    return decision("act", "native", "Continue the active goal with native tools.")
