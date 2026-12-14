"""Fit optional descriptive advice from progress_feedback public calls only.

python -m bench.fit_recovery ROOT --output recovery.json [--holdout OTHER_ROOT]
Split and deduplicate by episode, never by retry. Historical runs without focus
are same-goal, same-arm associations only. Interventions are observed between
closes, not proof that the agent used a result. Unfinished retries are censored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

from hexashell.research.execution import grip_reports
from hexashell.research.pos.attempts import _changed, _pose
from hexashell.research.recovery import RecoveryPolicy, SCHEMA


def examples(events, counts):
    """Recover repeated-empty -> next close pairs. Do not bridge gaps in the rolling ledger."""
    pending, poses = {}, {}
    last = -1
    target = goal = None
    for event in events:
        if event.get("kind") == "adaptive_focus":
            new = event["focus"].get("instance_id")
            if target != new:
                pending.clear()
            target = new
        if event.get("kind") == "adaptive_geometry":
            info = event["geometry"]
            if (target is not None and info.get("instance_id") == target and info.get("status") == "estimated"
                    and info.get("operation") == "grasp"):
                for item in pending.values():
                    item["actions"].add("compute")
        if event.get("kind") != "progress_feedback":
            continue
        feedback = event["feedback"]
        if goal != feedback.get("active_subgoal"):
            pending.clear()
            goal = feedback.get("active_subgoal")
        seq = event["sequence"]
        for row in feedback["public_calls"]:
            index = row["call"]
            if index <= last:
                continue
            if index != last + 1:
                pending.clear()
                poses.clear()
                counts["ledger_gaps"] += 1
            last = index
            name, kw, result = row["tool"], row["kwargs"], row["summary"]
            arm = kw.get("arm")
            moved = (result.get("steps_used") or 0) > 0
            if kw.get("dry_run") or result.get("dry_run"):
                continue
            if row.get("error") or result.get("dropped") or result.get("refused"):
                if moved or name in ("gripper", "both"):
                    pending.clear()
                    poses.clear()
                continue
            if name == "goto" and moved:
                angles = result.get("angles") or []
                poses[arm] = _pose(result.get("at"), angles[1] if len(angles) == 3 else None)
            elif name in ("both", "home") and moved:
                poses.clear()
            if name == "look":
                # A look's image can only influence the model in a later cell.
                for item in pending.values():
                    item.setdefault("look", seq)
            elif name in ("measure", "openvl_remeasure", "openvl_locate_candidate") and (
                    result.get("found") and result.get("current_at_measurement", True)):
                if target is None or result.get("id") == target:
                    for item in pending.values():
                        item["actions"].add("measure")
            elif name in ("gaph_query", "gaph_fast") and (
                    result.get("status") == "estimated" or result.get("suggestion")):
                if target is None or kw.get("instance_id") == target:
                    for item in pending.values():
                        item["actions"].add("compute")
            record = SimpleNamespace(tool=name, kwargs=kw, summary=result, stateful=moved, error=None)
            for side, closed, held in grip_reports(record):
                if not closed or side not in ("left", "right"):
                    continue
                prior = pending.pop(side, None)
                if type(held) is not bool:
                    counts["unknown_closes"] += 1
                    continue
                contact = _pose(kw.get("xyz"), kw.get("yaw")) or poses.get(side)
                streak = 0
                if prior and 0 < seq - prior["sequence"] <= 6:
                    streak = prior["streak"]
                    if streak >= 2:
                        actions = prior["actions"]
                        if prior.get("look", seq) < seq:
                            actions.add("observe")
                        changed = _changed(prior["pose"], contact)
                        if changed:
                            actions.add("change_pose")
                        elif changed is None:
                            counts["unknown_pose_change"] += 1
                        counts["with_focus" if target is not None else "anonymous"] += 1
                        yield "+".join(sorted(actions)) or "other", held
                if not held:
                    counts["empty_closes"] += 1
                    pending[side] = dict(pose=contact, sequence=seq, streak=streak + 1, actions=set())


def _episodes(root, counts):
    paths = [root] if root.is_file() else sorted(root.rglob("events.jsonl"))
    if not paths:
        raise ValueError(f"No events.jsonl found in {root}")
    runs = {}
    for path in paths:
        digest = hashlib.sha256()
        local = Counter()

        def public_events():
            with path.open() as stream:
                for line in stream:
                    event = json.loads(line)
                    if event.get("kind") in ("progress_feedback", "adaptive_focus", "adaptive_geometry"):
                        # Ignore wall time, verdict and all model reasoning when grouping copies.
                        if event["kind"] == "progress_feedback":
                            calls = event["feedback"]["public_calls"]
                            digest.update(json.dumps(calls, sort_keys=True).encode())
                            local["feedback"] += 1
                        yield event
        rows = list(examples(public_events(), local))
        if not local["feedback"]:
            counts["no_ledger"] += 1
            continue
        key = digest.hexdigest()
        if key in runs:
            counts["duplicate"] += 1
            continue
        runs[key] = rows
        counts.update(local)
    return runs


def _table(episodes):
    table = defaultdict(lambda: dict(samples=0, episodes=0, reported_holds=0))
    for rows in episodes.values():
        for key in {name for name, _ in rows}:
            table[key]["episodes"] += 1
        for key, held in rows:
            table[key]["samples"] += 1
            table[key]["reported_holds"] += int(held)
    return dict(table)


def fit(root, holdout=None):
    counts = Counter()
    runs = _episodes(Path(root), counts)
    if holdout is not None:
        test = _episodes(Path(holdout), counts)
        if test.keys() & runs.keys():
            raise ValueError("Training and holdout share a public episode")
    else:
        test = {key: runs.pop(key) for key in sorted(runs)[:round(len(runs) * .2)]}
    train, valid = _table(runs), _table(test)
    policy = RecoveryPolicy(train, valid)
    return dict(schema=SCHEMA, label="next same-arm reported hold after repeated empty grasps, not success",
                train=train, holdout=valid, train_episodes=len(runs), holdout_episodes=len(test),
                diagnostics=dict(counts), intervention=policy.key, reason=policy.reason)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = json.dumps(fit(args.root, args.holdout), sort_keys=True, indent=2)
    args.output.write_text(output + "\n")
    print(output)
