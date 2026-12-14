"""Describe recorded outcomes and replay public failure signals, not counterfactual success.

Run from the checkout: python -m bench.replay_adaptive ROOT [ROOT ...]
Replay cannot change recorded actions or estimate their response to a new intervention.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from hexashell.research import modules
from hexashell.research.pos.attempts import AttemptTracker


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
    cap = shared or (research if mode != "off" else 0)
    if type(cap) is not int or cap < 0:
        raise ValueError("invalid request budget")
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


def episode(folder):
    """Read only complete RoboDojo runs. Keep online measurements separate from replay."""
    result = json.loads((folder / "result.json").read_text())
    _validate(result)
    settings = result["settings"]
    selected = modules(settings.get("research", "off"))
    mode = ("adaptive" if "adaptive" in selected else "full" if len(selected) == 3
            else ",".join(sorted(selected)) or "off")
    research = result.get("research", {})
    if selected != set(research.get("modules", [])):
        raise ValueError("research modules disagree with settings")
    cap, protocol = _protocol(result, settings, mode)
    counts, routes = Counter(), Counter()
    attempts, reviews, feedback = [], [], []
    holds = Counter()
    with (folder / "events.jsonl").open() as stream:
        for line in stream:
            e = json.loads(line)
            kind = e["kind"]
            counts[kind] += 1
            if kind == "progress_feedback" and mode != "adaptive":
                feedback.append(e)
            elif kind == "gripper" and e.get("goal", 1) <= .05 and e.get("steps", 0) > 0:
                holds["closes"] += 1
                if e.get("holding") is False:
                    holds["empty"] += 1
                elif e.get("holding") is True:
                    holds["holding"] += 1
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
                   refused_moves=counts["goto_refused"])
    row = dict(run=str(folder), task=result["task"], seed=result["seed"], layout=result["layout"], mode=mode,
               protocol=protocol, http_limit=cap, success=result["success"], metrics=metrics, end=result["end"])
    if mode == "adaptive":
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
            # No opportunistic seed matching or arbitrary selection among reruns.
            if len(by_mode[a]) == len(by_mode[b]) == 1:
                pairs[a, b].append((by_mode[a][0], by_mode[b][0]))
    matched = [dict(modes=[a, b], n=len(rows), protocols=[r["protocol"] for r, _ in rows],
                    totals={a: _aggregate([r for r, _ in rows]), b: _aggregate([r for _, r in rows])})
               for (a, b), rows in sorted(pairs.items())]
    return dict(note="Descriptive only. Replaying public call windows cannot recover new visual evidence, "
                     "audit progress or estimate online gains. Tokens include cached input. "
                     "Optional progress scores are averaged over scored runs only. "
                     "Only matched groups share recorded controls and the effective request cap.",
                runs=runs, excluded=excluded, by_mode={m: _aggregate(rows) for m, rows in modes.items()},
                matched=matched)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args()
    for root in args.roots:
        if not root.is_dir():
            parser.error(f"Expected a directory: {root}")
    print(json.dumps(analyze(args.roots), indent=2, ensure_ascii=False, allow_nan=False))
