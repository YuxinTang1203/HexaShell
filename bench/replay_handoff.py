"""Audit adaptive handoffs from recorded executor turns. Never infer causal uptake."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from hexashell.motion.pose import rotation_of
from .replay_adaptive import analyze


def _matches(move, pose):
    """Compare commanded pose, not the final pose or the object. No half-turn equivalence."""
    if not pose or move.get("arm") != pose.get("arm"):
        return False
    target, angles = move.get("target") or [], move.get("angles") or []
    if len(target) != 3 or len(angles) != 3:
        return False
    desired = rotation_of(pose["pitch"], pose["yaw"], pose["roll"])
    cos_angle = (np.trace(desired.T @ rotation_of(*angles)) - 1) / 2
    return bool(math.dist(target, pose["xyz"]) <= .005 and cos_angle >= math.cos(math.radians(5)))


def trace(events):
    """Follow each automatic query to the executor and the first subsequent motion pair.

    Count an executor context only when a corresponding reply exists. Count a plan only
    once per query. A search, another measurement, a manual query or an unrelated
    motion ends the match. Same-cell uses without an intervening reply are unobservable.
    """
    counts, follow, schedules = Counter(), Counter(), Counter()
    links, observations, commits, seen = {}, set(), set(), set()
    queries = []
    query = active = context = None
    for e in events:
        kind = e["kind"]
        if kind == "openvl_measurement_linked":
            links[e["measurement_id"]] = e["instance_id"]
            counts["measurements"] += 1
            counts["found"] += int(e["found"])
            counts["explicit_selected"] += int(e["selection"] == "explicit" and e["found"])
        elif kind == "object_observation":
            obj = e["observation"]
            mid = obj.get("source", {}).get("measurement_id")
            if mid in links and links[mid] == obj["instance_id"]:
                counts["registered"] += 1
                if obj["current"]:
                    observations.add((mid, obj["instance_id"], obj["version"]))
        elif kind == "adaptive_geometry":
            g = e["geometry"]
            mid, version = e["measurement_id"], e["version"]
            query = dict(measurement=mid, version=version, instance_id=g.get("instance_id"),
                         source_linked=(mid, g.get("instance_id"), version) in observations,
                         plan=bool(g.get("best")), turns=[], matches=[])
            queries.append(query)
            geometry = g
        elif kind == "research_context":
            # This is the message actually prepared for the executor, not the scheduler's copy.
            context = (e["turn"], json.loads(e["context"].split("\n", 2)[1]))
        elif kind == "reply":
            if context and context[0] == e["turn"]:
                state = context[1]
                counts["contexts"] += 1
                if state.get("revision") in commits:
                    seen.add(state["revision"])
                info = state.get("adaptive", {})
                if (query and info.get("geometry") == geometry
                        and info.get("object", {}).get("version") == query["version"]):
                    query["turns"].append(e["turn"])
                    if query["plan"]:
                        active = (query, geometry["best"], "pregrasp")
                elif query:
                    query = active = None
                counts["tilt_contexts"] += int(bool(
                    info.get("geometry", {}).get("best", {}).get("tilt_preview")
                    or info.get("held_lift", {}).get("tilt_preview")))
            context = None
        elif kind == "adaptive_follow":
            follow.update(row["status"] for row in e["evidence"].values())
        elif kind == "adaptive_guard" and e["action"] == "refused_close":
            counts["close_vetoes"] += 1
        elif kind == "pos_schedule" and e["admitted"]:
            schedules[e.get("event") or "unspecified"] += 1
        elif kind == "committed":
            commits.add(e["revision"])
        elif kind == "object_effect":
            counts["effects"] += 1
            counts["linked_effects"] += int(e.get("instance_id") is not None)
        if kind in ("openvl_measurement_linked", "adaptive_focus", "openvl_native_capability", "gaph_query",
                    "object_observation", "openvl_perception_choice_required", "measure", "find"):
            active = query = None
        if kind in ("goto", "both", "gripper", "wait", "home") and e.get("steps", 0) > 0 and not e.get("dry_run"):
            query = None
            if active:
                row, plan, stage = active
                active = None
                if kind == "goto" and _matches(e, plan.get(stage)):
                    row["matches"].append(stage)
                    if stage == "pregrasp":
                        active = row, plan, "contact"
    counts.update(queries=len(queries), sourced=sum(q["source_linked"] for q in queries),
                  delivered=sum(bool(q["turns"]) for q in queries),
                  plans=sum(q["plan"] for q in queries),
                  delivered_plans=sum(q["plan"] and bool(q["turns"]) for q in queries),
                  paired_moves=sum(len(q["matches"]) == 2 for q in queries),
                  reviews=sum(schedules.values()), committed=len(commits), committed_in_context=len(seen))
    return dict(counts=dict(counts), follow=dict(follow), review_triggers=dict(schedules), queries=queries)


def audit(roots):
    report = analyze(roots)
    rows, total, follow, triggers = [], Counter(), Counter(), Counter()
    for row in report["runs"]:
        if row["mode"] != "adaptive":
            continue
        path = Path(row["run"]) / "events.jsonl"
        with path.open() as stream:
            detail = trace(map(json.loads, stream))
        total.update(detail["counts"])
        follow.update(detail["follow"])
        triggers.update(detail["review_triggers"])
        rows.append(dict(run=row["run"], success=row["success"], turns=row["metrics"]["turns"], **detail))
    return dict(note="Context requires a reply. Matching the next pregrasp and contact within 5 mm and 5 degrees "
                     "is descriptive only. It does not establish adoption, arrival, object identity or task success.",
                counts=dict(total), follow=dict(follow), review_triggers=dict(triggers),
                runs=rows, excluded=report["excluded"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    result = audit(parser.parse_args().roots)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["runs"] or result["excluded"]:
        raise SystemExit("No adaptive runs or incomplete input. See excluded.")
