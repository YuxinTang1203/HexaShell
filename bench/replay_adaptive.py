"""Describe recorded outcomes and replay public failure signals, not counterfactual success.

Run from the checkout: python -m bench.replay_adaptive ROOT [ROOT ...]
Replay cannot change recorded actions or estimate their response to a new intervention.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from math import isfinite
from pathlib import Path
from statistics import mean

from hexashell.research import modules, request_limit
from hexashell.research.pos.attempts import AttemptTracker

ABLATIONS = ("adaptive", "adaptive_no_pos", "adaptive_no_openvl", "adaptive_no_gaph")


def _check_ablation(mode, research, counts):
    """Disabled modules must be absent even when their counters happen to be zero."""
    if mode == "adaptive_no_agp":
        if counts.get("minimal_agp") or research.get("gaph", {}).get("agp_opened"):
            raise ValueError("Disabled AGP workspace active in adaptive_no_agp")
        return
    if mode not in ABLATIONS[1:]:
        return
    disabled = mode.removeprefix("adaptive_no_")
    forbidden = {
        "pos": {"progress_feedback", "adaptive_attempt", "adaptive_effect_review"},
        "openvl": {"adaptive_follow", "adaptive_outcome", "adaptive_identity_revoked", "adaptive_reassociated",
                   "held_pose", "held_pose_observation", "held_pose_rebound", "adaptive_release_displacement",
                   "adaptive_carry_preview"},
        "gaph": {"minimal_fast", "minimal_agp", "adaptive_geometry", "adaptive_held_lift", "adaptive_plan_check", "adaptive_plan_retired", "adaptive_carry_preview", "adaptive_approach"},
    }[disabled]
    leaked = sorted(k for k in counts if k.startswith(disabled + "_") or k in forbidden)
    if (leaked or disabled in research
            or (disabled == "pos" and research.get("maintenance_calls", 0))
            or (disabled == "gaph" and research["adaptive"]["events"].get("automatic_queries", 0))):
        raise ValueError(f"Disabled {disabled} active in {mode}: {leaked}")


def _suite(folder):
    """A suite owns per-run directories and their single episode subdirectories."""
    for root in (folder.parent, folder.parent.parent):
        file = root / "suite.json"
        if file.is_file():
            data = json.loads(file.read_text())
            if not data["id"] or not data["source_sha256"]:
                raise ValueError("Missing suite ID or source digest")
            if data["members"].get(str(folder.relative_to(root))) != episode_digest(folder):
                raise ValueError("Unregistered or altered suite member")
            return dict(id=data["id"], source_sha256=data["source_sha256"])
    return None


def episode_digest(folder):
    return {name: sha256((folder / name).read_bytes()).hexdigest() for name in ("result.json", "events.jsonl")}


def replay(events):
    """Public calls are overlapping tails, not disjoint histories. No belief labels are inferred."""
    tracker = AttemptTracker()
    totals = Counter()
    last, seq = -1, 0
    gaps, triggers, empty = [], [], []
    for event in events:
        if event["kind"] != "progress_feedback" or event["sequence"] <= seq:
            continue
        feedback = event["feedback"]
        fresh = []
        gap = event["sequence"] > seq + 1
        seq = event["sequence"]
        for call in feedback["public_calls"]:
            if call["call"] <= last:
                continue
            if call["call"] != last + 1:
                gap = True
                fresh.clear()  # Only the contiguous tail after a gap is defensible.
            last = call["call"]
            summary = call["summary"]
            fresh.append(dict(name=call["tool"], kwargs=call["kwargs"], summary=summary,
                              error=call["error"], stateful=(summary.get("steps_used") or 0) > 0))
        if gap:
            totals.update(tracker.report())
            tracker = AttemptTracker()
            gaps.append(seq)
        # Legacy calls lack reliable target IDs, step indices and evidence for semantic advances.
        state = tracker.update(fresh, goal=feedback["active_subgoal"], step=None)
        if state["outcome"] == "empty_grasp":
            empty.append(seq)
        if state["pattern"]:
            triggers.append(dict(sequence=seq, **{k: state[k] for k in
                                ("pattern", "arm", "outcome", "failures", "retry_changed", "route")}))
    if not seq:
        return None
    totals.update(tracker.report())
    for unavailable in ("info_progress", "goal_progress"):
        totals.pop(unavailable, None)
    return dict(counts=dict(totals), resets=gaps, triggers=triggers, empty_sequences=empty)


def _protocol(result, settings, mode):
    """Match exactly except treatment and the spelling of the effective HTTP limit."""
    criteria = settings.copy()
    criteria.pop("research", None)
    criteria.pop("result_dir", None)  # archive location does not change the task
    shared = criteria.pop("paired_request_limit", 0)
    research = criteria.pop("research_max_requests", 0)
    cap = request_limit(shared, research, enabled=mode != "off")
    controls = {k: result.get(k) for k in ("task", "seed", "layout", "instruction", "step_limit",
                                          "card", "bench", "hexashell", "layout_sha256", "protocol")}
    controls.update(settings=criteria, effective_request_limit=cap)
    digest = sha256(json.dumps(controls, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return cap, digest


def _validate(r):
    if r.get("errors") or r["settings"].get("script"):
        raise ValueError("exceptional or scripted run")
    if r["end"] not in ("episode_over", "finish", "turn_limit", "time_limit", "request_limit", "no_tool_call"):
        raise ValueError("incomplete or exceptional ending")
    v = r["verdict"]
    if type(r["success"]) is not bool or v["success"] is not r["success"]:
        raise ValueError("missing or inconsistent verdict")
    if not r["task"] or r["seed"] is None or r["layout"] is None:
        raise ValueError("missing task key")
    for key, vkey in (("task", "task_name"), ("seed", "eval_seed"), ("layout", "layout"),
                      ("step", "step"), ("step_limit", "step_limit")):
        if r[key] != v[vkey]:
            raise ValueError("inconsistent verdict field: " + key)
    score = r.get("progress")
    if score != v.get("progress") or (score is not None and
            (type(score) not in (int, float) or not 0 <= score <= 100)):
        raise ValueError("inconsistent progress")
    for value in (r["seconds"], r["tokens"]["prompt"], r["tokens"]["completion"], r["step"], r["step_limit"],
                  r["turns"], r["settings"]["max_turns"], r["settings"]["budget_s"]):
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError("invalid metric or budget")
    if (not r["settings"]["model"] or not 0 < r["turns"] <= r["settings"]["max_turns"]
            or r["step"] > r["step_limit"]):
        raise ValueError("inconsistent limits or model")


def reported_drops(event):
    """Resolve driver events, including loss by the stationary hand during goto."""
    sides = event.get("dropped_arms")
    if sides is None:
        # Legacy home only reported a joint flag. Do not guess which side slipped.
        if event["kind"] == "goto" and event.get("dropped"):
            return (event.get("arm"),)
        return ()
    if not isinstance(sides, (tuple, list)) or any(side not in ("left", "right") for side in sides):
        raise ValueError("Invalid dropped_arms in motion event")
    return tuple(dict.fromkeys(sides))


def episode(folder):
    """Read only complete RoboDojo runs. Keep online measurements separate from replay."""
    result = json.loads((folder / "result.json").read_text())
    _validate(result)
    settings = result["settings"]
    profile = settings.get("research", "off").lower().strip()
    selected = modules(profile)
    if "adaptive" in selected:
        mode = profile
    else:
        mode = next((name for name in ("minimal_native", "minimal") if name in selected),
                    "full" if len(selected) == 3 else ",".join(sorted(selected)) or "off")
    research = result.get("research", {})
    if selected != set(research.get("modules", [])):
        raise ValueError("research modules disagree with settings")
    cap, protocol = _protocol(result, settings, mode)
    suite = _suite(folder)
    if suite:
        protocol = sha256((suite["id"] + suite["source_sha256"] + protocol).encode()).hexdigest()
    counts, routes = Counter(), Counter()
    attempts, reviews, feedback = [], [], []
    holds = Counter()
    held, missed = set(), Counter()
    with (folder / "events.jsonl").open() as stream:
        for line in stream:
            e = json.loads(line)
            kind = e["kind"]
            counts[kind] += 1
            if kind == "research_initialized" and selected != set(e["modules"]):
                raise ValueError("research initialization disagrees with settings")
            if "minimal" in selected:
                if kind == "gaph_initialized" and e.get("options", {}).get("profile") != "minimal":
                    raise ValueError("GAPH implementation disagrees with minimal profile")
                if kind.startswith("adaptive_") or kind in ("gaph_query", "gaph_hint"):
                    raise ValueError(f"Unexpected extended behavior in minimal profile: {kind}")
            if kind == "progress_feedback" and "adaptive" not in selected:
                feedback.append(e)
            elif kind == "gripper" and e.get("steps", 0) > 0 and not (e.get("refused") or e.get("dry_run")):
                arm = e.get("arm")
                held.discard(arm)
                if e.get("goal", 1) > .05:
                    holds["opening_commands"] += 1
                    continue
                holds["closes"] += 1
                holding = e.get("holding")
                if holds["closes"] == 1 and type(holding) is bool:
                    holds["first_known"] = 1
                    holds["first_holding"] = int(holding)
                if arm in ("left", "right") and missed[arm] >= 2 and type(holding) is bool:
                    holds["repeat_retries"] += 1
                    holds["repeat_holding"] += int(holding)
                if holding is False:
                    holds["empty"] += 1
                    missed[arm] += 1
                else:
                    missed[arm] = 0
                    if holding is True:
                        holds["holding"] += 1
                        if arm in ("left", "right"):
                            held.add(arm)
                            holds["trackable_holds"] += 1
            elif kind in ("goto", "home") and e.get("steps", 0) > 0 and not (e.get("dry_run") or e.get("refused")):
                for side in reported_drops(e):
                    if side in held:
                        holds["drops"] += 1
                        held.remove(side)
                if kind == "goto":
                    holds["executed_moves"] += 1
                else:
                    arms = e.get("arms", ("left", "right"))
                    for side in ([arms] if isinstance(arms, str) else arms):
                        held.discard(side)
                        missed[side] = 0
            elif kind == "goto_refused" and not e.get("dry_run"):
                holds["refused_moves"] += 1
            elif kind == "object_effect":
                holds["effects"] += 1
                holds["linked"] += int(e.get("instance_id") is not None)
            elif kind == "gaph_preflight":
                holds["geometry_previews" if e["dry_run"] else "geometry_commands"] += 1
            elif kind == "gaph_arrival":
                holds["geometry_arrivals"] += 1
                holds["geometry_pose_matches"] += int(bool(e.get("pose_match")))
                holds["geometry_contact_fits"] += int(e.get("arrival", {}).get("status") == "estimated")
            elif kind == "minimal_agp":
                holds["workspace_opens"] += 1
            elif kind == "adaptive_geometry":
                holds["geometry"] += 1
                holds["with_plan"] += int(bool(e["geometry"].get("best")))
            elif kind == "adaptive_route":
                routes[e["next"]["mode"]] += 1
            elif kind == "adaptive_attempt":
                a = e["attempt"]
                attempts.append(dict(sequence=e["sequence"], outcome=a["outcome"], pattern=a["pattern"]))
            elif kind == "adaptive_effect_review":
                reviews.append(dict(sequence=e["sequence"], status=e["effect"]["status"]))
    if counts["reply"] != result["turns"] or counts["start"] != 1 or counts["request"] < result["turns"]:
        raise ValueError("missing or duplicated start, replies or requests")
    if "http_attempts" in result and result["http_attempts"] != counts["request"]:
        raise ValueError("native request trace incomplete")
    if cap and counts["request"] > cap:
        raise ValueError("HTTP limit exceeded")
    if "http_attempts" in research and counts["request"] != research["http_attempts"]:
        raise ValueError("request trace incomplete")
    metrics = dict(score=result.get("progress"), turns=result["turns"], seconds=result["seconds"],
                   requests=counts["request"], tokens=result["tokens"]["prompt"] + result["tokens"]["completion"],
                   steps=result["step"], review_calls=research.get("maintenance_calls", 0),
                   close_reports=holds["closes"], hold_reports=holds["holding"], empty_reports=holds["empty"],
                   refused_moves=holds["refused_moves"], refused_previews=counts["goto_refused"] - holds["refused_moves"])
    row = dict(run=str(folder), task=result["task"], seed=result["seed"], layout=result["layout"], mode=mode,
               max_turns=settings["max_turns"], budget_s=settings["budget_s"],
               protocol=protocol, http_limit=cap, success=result["success"], metrics=metrics, end=result["end"],
               observations=dict(holds), suite=suite)
    if "adaptive" in selected:
        if (suite or mode.startswith("adaptive_no_")) and (
                counts["research_initialized"] != 1 or "http_attempts" not in research):
            raise ValueError("Missing initialization or HTTP accounting for adaptive comparison")
        _check_ablation(mode, research, counts)
        adaptive = research["adaptive"]
        if (len(attempts) != adaptive["attempts"]["cells"] or routes != Counter(adaptive["routes"])
                or sum(routes.values()) < result["turns"]
                or adaptive["audited_goal_events"] != sum(e["status"] == "satisfied" for e in reviews)):
            raise ValueError("adaptive trace inconsistent")
        row["online"] = dict(adaptive, triggers=[a for a in attempts if a["pattern"]], reviews=reviews)
    elif feedback:
        row["offline_replay"] = replay(feedback)
    return row


def _aggregate(rows):
    metrics = {}
    for key in rows[0]["metrics"]:
        values = [r["metrics"][key] for r in rows if r["metrics"][key] is not None]
        metrics[key] = round(mean(values), 4) if values else None
    wins = sum(r["success"] for r in rows)
    out = dict(episodes=len(rows), successes=wins, success_rate=wins / len(rows), means=metrics,
               scored=sum(r["metrics"]["score"] is not None for r in rows))
    observations = Counter()
    for r in rows:
        observations.update(r["observations"])

    def ratio(n, total):
        return dict(count=n, total=total, rate=n / total if total else None)

    out["observed"] = dict(
        first_close_holding=ratio(observations["first_holding"], observations["first_known"]),
        drop_after_hold=ratio(observations["drops"], observations["trackable_holds"]),
        holding_after_repeated_empty=ratio(observations["repeat_holding"], observations["repeat_retries"]),
        refused_motion=ratio(observations["refused_moves"], observations["refused_moves"] + observations["executed_moves"]),
        linked_effect=ratio(observations["linked"], observations["effects"]),
        automatic_plan=ratio(observations["with_plan"], observations["geometry"]),
    )
    replayed = [r["offline_replay"] for r in rows if r.get("offline_replay")]
    if replayed:
        replay_counts = Counter()
        for replayed_run in replayed:
            replay_counts.update(replayed_run["counts"])
        out["offline_replay"] = dict(episodes=len(replayed), counts=dict(replay_counts),
                                     resets=sum(len(r["resets"]) for r in replayed),
                                     repeated_empty=sum(t["outcome"] == "empty_grasp"
                                                        for r in replayed for t in r["triggers"]))
    for field in ("routes", "events", "attempts"):
        totals = Counter()
        for row in rows:
            if "online" in row:
                totals.update(row["online"][field])
        if totals:
            out[field] = dict(totals)
    return out


def _paired_delta(pairs):
    """Full adaptive minus one disabled module, using the same episodes for each difference."""
    diffs = {}
    for key in pairs[0][0]["metrics"]:
        values = [a["metrics"][key] - b["metrics"][key] for a, b in pairs
                  if a["metrics"][key] is not None and b["metrics"][key] is not None]
        diffs[key] = round(mean(values), 4) if values else None
    wins = sum(a["success"] and not b["success"] for a, b in pairs)
    losses = sum(b["success"] and not a["success"] for a, b in pairs)
    return dict(n=len(pairs), adaptive_only=wins, ablated_only=losses, ties=len(pairs) - wins - losses,
                success_rate_delta=(wins - losses) / len(pairs), mean_deltas=diffs)


def _ablation(matches):
    """Never use a historical adaptive result or a partial quartet as a control."""
    sessions = defaultdict(list)
    incomplete = []
    for protocol, group in matches.items():
        if not any(m in group for m in ABLATIONS[1:]):
            continue
        sample = next(iter(group.values()))[0]
        counts = {m: len(group.get(m, [])) for m in ABLATIONS}
        if not sample["suite"] or not sample["http_limit"] or set(counts.values()) != {1}:
            incomplete.append(dict(protocol=protocol, suite=sample["suite"], counts=counts,
                                   task=sample["task"], seed=sample["seed"], layout=sample["layout"]))
            continue
        sessions[sample["suite"]["id"]].append({m: group[m][0] for m in ABLATIONS})
    complete = []
    for groups in sessions.values():
        entries = [g["adaptive"] for g in groups]
        keys = ("task", "seed", "layout", "http_limit", "max_turns", "budget_s", "protocol")
        complete.append(dict(
            suite=entries[0]["suite"], n=len(entries), cases=[{k: r[k] for k in keys} for r in entries],
            totals={m: _aggregate([g[m] for g in groups]) for m in ABLATIONS},
            adaptive_minus={m: _paired_delta([(g["adaptive"], g[m]) for g in groups]) for m in ABLATIONS[1:]},
        ))
    return dict(complete=complete, incomplete=incomplete)


def analyze(roots):
    folders = sorted({path.parent for root in roots for filename in ("events.jsonl", "result.json")
                      for path in Path(root).resolve().rglob(filename)})
    runs, excluded = [], []
    modes = defaultdict(list)
    matches = defaultdict(lambda: defaultdict(list))
    for folder in folders:
        try:
            if not (folder / "result.json").is_file():
                raise ValueError("missing result.json")
            if not (folder / "events.jsonl").is_file():
                raise ValueError("missing events.jsonl")
            row = episode(folder)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            excluded.append(dict(run=str(folder), reason=str(exc)[:180]))
            continue
        runs.append(row)
        modes[row["mode"]].append(row)
        matches[row["protocol"]][row["mode"]].append(row)
    pairs = defaultdict(list)
    for by_mode in matches.values():
        for a, b in combinations(sorted(by_mode), 2):
            if (a.startswith("adaptive_no_") or b.startswith("adaptive_no_")) and not by_mode[a][0]["suite"]:
                continue
            # No opportunistic seed matching or arbitrary selection among reruns.
            if len(by_mode[a]) == len(by_mode[b]) == 1:
                pairs[a, b].append((by_mode[a][0], by_mode[b][0]))
    matched = [dict(modes=[a, b], n=len(rows), protocols=[r["protocol"] for r, _ in rows],
                    both_success=sum(r["success"] and s["success"] for r, s in rows),
                    only_success={a: sum(r["success"] and not s["success"] for r, s in rows),
                                  b: sum(s["success"] and not r["success"] for r, s in rows)},
                    totals={a: _aggregate([r for r, _ in rows]), b: _aggregate([r for _, r in rows])})
               for (a, b), rows in sorted(pairs.items())]
    return dict(note="Descriptive only. Replaying public call windows cannot recover new visual evidence, "
                     "audit progress or estimate online gains. Tokens include cached input. "
                     "Optional progress scores are averaged over scored runs only. "
                     "Close metrics require separate gripper commands. Drop and retry counts follow arm reports, "
                     "not verified object identity. Missing denominators yield null. "
                     "Only matched groups share recorded controls and the effective request cap.",
                runs=runs, excluded=excluded, by_mode={m: _aggregate(rows) for m, rows in modes.items()},
                matched=matched, ablation=_ablation(matches))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args()
    for root in args.roots:
        if not root.is_dir():
            parser.error(f"Expected a directory: {root}")
    print(json.dumps(analyze(args.roots), indent=2, ensure_ascii=False, allow_nan=False))
