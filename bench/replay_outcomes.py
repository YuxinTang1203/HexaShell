"""Summarize hold identity, effect evidence, plan arrivals and review decisions.

Use only recorded public action effects and checks. Matching reports are not
physical ground truth. An episode ending during a hold is right-censored.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from .replay_adaptive import analyze


def trace(events):
    totals, pending, checks = Counter(), {}, {}
    for event in events:
        kind = event["kind"]
        if kind == "object_effect":
            arm, effect, identity = (
                event["arm"],
                event["outcome"],
                event.get("instance_id"),
            )
            previous = pending.get(arm)
            totals["effects"] += 1
            totals["assigned"] += int(identity is not None)
            if effect == "holding":
                if previous is not None:
                    totals["repeated_hold_reports"] += 1
                    if identity is not None and identity == previous["id"]:
                        totals["same_id_on_repeat"] += 1
                    else:
                        previous["intact"] = False
                else:
                    pending[arm] = dict(id=identity, intact=identity is not None)
                    totals["hold_starts"] += 1
                    totals["identified_at_start"] += int(identity is not None)
            elif effect in ("release", "dropped"):
                totals[effect] += 1
                if previous is not None:
                    pending.pop(arm)
                    totals["closed_intervals"] += 1
                    if previous["intact"] and previous["id"] == identity:
                        totals["same_id_through_end"] += 1
                else:
                    totals["unpaired_ends"] += 1
            elif effect == "empty_grasp":
                totals["empty"] += 1
                if pending.pop(arm, None) is not None:
                    totals["interrupted"] += 1
        elif kind == "object_observation" and event.get("role"):
            totals["role_" + event["role"]] += 1
        elif kind == "adaptive_execution_gate":
            # A permit can expire unused. Even a used permit is only a dispatch.
            totals["gate_" + event["event"]] += 1
            if event["event"] == "refused":
                totals["refused_" + event["action"]] += 1
                totals["refusal_reason_" + event["reason"]] += 1
            elif event["event"] == "used" and event.get("emergency"):
                totals["gate_emergency"] += 1
        elif kind == "adaptive_route":
            for pose in event.get("held_pose", {}).values():
                totals["routed_pose_" + pose["status"]] += 1
            if event.get("execution_checks"):
                totals["routed_restrictions"] += 1
        elif kind == "adaptive_carry_preview":
            totals["carry_" + event["status"]] += 1
        elif kind == "adaptive_release_displacement":
            totals["displacement_" + event["status"]] += 1
        elif kind == "adaptive_identity_revoked":
            totals["revoked"] += 1
            if pending.pop(event["arm"], None) is not None:
                totals["interrupted"] += 1
        elif kind == "adaptive_plan_check":
            totals[f"plan_{event['stage']}_{event['status']}"] += 1
            if event.get("outside_projected_margin"):
                totals["outside_projected_margin"] += 1
            if (
                event.get("follows_pregrasp")
                and event["stage"] == "contact"
                and event["status"] == "matched"
            ):
                totals["matched_arrival_pairs"] += 1
        elif kind == "adaptive_outcome":
            # A second check on the very same frame can supersede a first vote.
            checks[event["arm"], event["action_step"], event["step"]] = event
        elif kind == "pos_schedule":
            gate = event.get("evidence_gate")
            if gate:
                totals["review_" + gate] += 1
            if event.get("admitted"):
                totals["reviews_admitted"] += 1
        elif kind == "adaptive_guard" and event["action"] == "refused_close":
            totals["close_refused"] += 1
    totals["open_at_end"] = len(pending)
    for event in checks.values():
        totals[f"{event['outcome']}_{event['status']}"] += 1
        totals["evidence_" + event["reason"]] += 1
    return dict(totals)


def report(roots):
    data = analyze(roots)
    rows = []
    for run in data["runs"]:
        if not run["mode"].startswith("adaptive"):
            continue
        with (Path(run["run"]) / "events.jsonl").open() as stream:
            counts = trace(map(json.loads, stream))
        rows.append(
            {
                k: run[k]
                for k in (
                    "run",
                    "suite",
                    "task",
                    "layout",
                    "seed",
                    "mode",
                    "success",
                    "metrics",
                )
            }
            | dict(counts=counts)
        )
    return dict(runs=rows, excluded=data["excluded"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    result = report(parser.parse_args().roots)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["runs"] or result["excluded"]:
        raise SystemExit("Missing adaptive runs or invalid records. See excluded.")
