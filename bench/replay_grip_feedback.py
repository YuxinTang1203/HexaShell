"""Replay only the recorded grip outcomes, without an evaluator, model or simulator.

From the repository root: python -m bench.replay_grip_feedback PATH_TO_RESULTS
This measures reminder coverage on existing trajectories, never task success.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from hexashell.research.execution import ExecutionFeedback


def replay(path):
    monitor = ExecutionFeedback()
    pos = SimpleNamespace(belief={"active_gap": None}, evidence={}, motion_epoch=0)
    report = dict(run=path.parent.name, empty=[], repeated=[], releases=[], old_patterns=0,
                  truncated_cells=[])
    last = -1
    with path.open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["kind"] == "execution_pattern":
                report["old_patterns"] += 1
            if event["kind"] != "progress_feedback":
                continue
            feedback = event["feedback"]
            pos.active = feedback["active_subgoal"]
            pos.sequence = event["sequence"]
            pos.latest_feedback = feedback
            # The recorded public call window can omit earlier calls in a long cell.
            # Reconstruct only explicitly logged calls. Never bridge a missing interval.
            current = [r for r in feedback["public_calls"] if r["call"] > last]
            if current and current[0]["call"] > last + 1:
                report["truncated_cells"].append(pos.sequence)
                monitor = ExecutionFeedback()
            records = []
            for r in current:
                last = r["call"]
                moved = (r["summary"].get("steps_used") or 0) > 0
                records.append(SimpleNamespace(index=last, tool=r["tool"], kwargs=r["kwargs"],
                                               summary=r["summary"], error=r["error"], stateful=moved))
            if (feedback["last_failure"] or {}).get("type") == "empty_grasp":
                report["empty"].append(pos.sequence)
            signal = monitor.observe(pos, records, 0, "python", {})
            if signal and signal.get("outcome") == "empty_grasp":
                report["repeated"].append(signal["observations"])
            if any(item["release_report"] == f"obs-{pos.sequence}" for item in monitor.releases.values()):
                report["releases"].append(pos.sequence)
    return report if last >= 0 else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for path in sorted(parser.parse_args().root.rglob("events.jsonl")):
        if not (path.parent / "result.json").exists():
            continue
        result = replay(path)
        if result:
            print(json.dumps(result))
