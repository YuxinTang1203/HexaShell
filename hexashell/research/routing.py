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
    if outcome == "held_unverified" or pending == "holding":
        return decision("verify", "test_lift",
                        "Inspect a short lift. Compare target displacement with the jaw motion before transport.")
    if action == "inspect_identity":
        return decision("observe", "identity", observation["reason"], review=bool(pattern))
    if geometry and geometry["status"] in ("needs_observation", "no_candidate"):
        return decision("observe" if geometry["status"] == "needs_observation" else "repair",
                        geometry["status"], "Check the matching masks and change the viewpoint or approach.",
                        review=bool(pattern))
    if outcome == "empty_grasp" or (failures and action in ("remeasure", "inspect_contact")):
        if action in ("inspect_contact", "reuse") and not geometry:
            return decision("compute", "failed_contact", "Compare local sections with the failed grasp.", compute=True)
        if not geometry:
            return decision("observe", "empty_grasp",
                            "Refresh the intended instance. Check contact position and width before retrying.",
                            review=failures >= 2)
    if pattern or trapped:
        mode = attempt.get("route", "repair") if pattern else "repair"
        return decision(mode, pattern or "belief_trapping",
                        attempt.get("advice") if pattern else trapped["instruction"],
                        review=True, compute=mode == "compute")
    if outcome in ("blocked", "unreachable_or_path", "tool_error"):
        return decision("repair", outcome, attempt.get("advice"), review=failures >= 2)
    if geometry and geometry.get("status") == "estimated":
        if geometry.get("operation") == "grasp":
            return decision("act", "ranked_grasp", "Inspect the candidate margins. Preview each leg from its actual start.")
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
