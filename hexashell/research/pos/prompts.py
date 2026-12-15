# Copyright 2026 PyRUA-Lean Contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted for the HexaShell native episode and robot feedback protocol.

"""Task instructions and review constraints for the native PoS integration."""

import copy
import json


def prompt(base, *, visual, adaptive):
    text = (
        base
        + """
# Task progress and evidence
Read COMPOSITE_HANDOFF with the last POS_CONTEXT, active gap, recent actions and review feedback.
After motion an older directive is historical. Preserve unfinished task obligations. If a review
fails, use newer public feedback, retain uncertainty and avoid repeating an action blindly.
POS_CONTEXT is the last audited belief. Its gaps may predate later actions. COMPOSITE_HANDOFF
reports newer public results, including measurement estimates and gripper feedback. Use reports
only for their stated time and scope. A historical measurement cannot certify the current pose.
Optional python step={goal,phase,expected} records changes of intent. Use an achievement ID or
task-root as goal. Describe an unresolved observation as missing, and a new approach as change.
Moving does not verify grasping, holding does not identify the object, and release does not
verify placement. Check actual results before dependent actions. To support a claim, show a
current unannotated camera image with robot.look() after the last motion. A success claim needs
independent review of every original obligation. The benchmark controls automatic termination.
"""
    )
    if visual:
        text += """
Use openvl_pos_handoff to connect a decision to a delivered image. Candidate scores are hypotheses.
Crops retain source time. Projections on a plane are conditional on its height. Verify these
assumptions, preserve source IDs and inspect missing values before numerical calculations.
"""
    if adaptive:
        text += """
Local progress and evidence update after each tool. Start from the task and images.
Use task-root until a reviewed subgoal is available. An independent review may run
after a current measurement, failure or stalled progress. Use fresh action feedback.
After motion the executor view omits old world records. Keep the goal, but recheck
identities and relative placements before acting on old coordinates. A release_check
lists unverified releases by arm. For need_view, show a fresh unobstructed robot.look()
after withdrawal. For inspect_view, compare the intended instance and destination in
the listed images. If displaced, remeasure both before correction. If obscured, keep
the gap open and change view. A release or an image alone cannot establish placement.
When adaptive.next.review is present, compare that reviewed suggestion against
the native constraints before the next cell. It supplies no motion authorization.
Read decision with belief.
Compare the open goal and knowledge gaps with newer
results before choosing an action. Check the previous expectation against what
actually happened. Treat intent and reviewer concerns as questions, never as
evidence. If a critical fact is still missing, target that fact in your next
observation. A newer result supersedes any previous next-step advice.
"""
    return text


def response_contract(role, schema, max_records):
    """Render existing structural limits; do not normalize the returned report."""
    constraints = {}

    def visit(node, path):
        row = {
            key: copy.deepcopy(node[key])
            for key in ("required", "additionalProperties", "maxLength", "maxItems")
            if key in node
        }
        if row:
            constraints[path] = row
        for name, child in node.get("properties", {}).items():
            visit(child, path + "." + name)
        if "items" in node:
            visit(node["items"], path + "[]")

    visit(schema, "payload")
    return "\nCOMPOSITE_RESPONSE_CONTRACT\n" + json.dumps(
        {
            "role": role,
            "constraints": constraints,
            "combined_world_record_limit": max_records,
            "instruction": "Submit exactly one submit_harness_state call with one payload object. "
            "Use every required field and no undeclared field. Keep bounded prose well below "
            "maxLength by summarizing before submission; do not emit a long narrative in target "
            "or directive. Preserve unresolved obligations, physical uncertainty and evidence IDs. "
            "These are the existing schema limits, not permission to omit facts, invent evidence "
            "or downgrade an unsupported physical claim silently. The original validator and "
            "independent audit still decide acceptance; no host-side truncation or coercion.",
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
