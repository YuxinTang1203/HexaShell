"""Compare historical close reports following obstructed and other arrivals.

Run with python -m bench.replay_guard ROOT [ROOT ...]. This is observational.
A replay cannot determine what would happen if a close had been refused.
"""

import argparse
import json
import math
from pathlib import Path

from hexashell.motion.driver import RAISE_LAG_M

from .replay_adaptive import analyze as validate_runs
from .replay_adaptive import reported_drops

THRESHOLD_MM = 1000 * RAISE_LAG_M
ARMS = ("left", "right")


def _would_flag(move):
    """Legacy events have held direction but lack the driver's exact open-hand state."""
    lag = move.get("lag_mm")
    if lag is None:
        return None
    if type(lag) not in (int, float) or not math.isfinite(lag) or lag < 0:
        raise ValueError("Invalid lag measurement")
    return bool(
        move.get("held") == "up"
        and lag >= THRESHOLD_MM
        and not move.get("contact")
        and not move.get("dropped")
    )


def replay(events):
    """Pair each executed goto with at most the first following same-arm close."""
    arrivals, holds, rows = {}, {}, []
    for line, event in enumerate(events, 1):
        kind = event["kind"]
        if kind not in ("goto", "gripper", "home") or event.get("dry_run") or event.get("refused"):
            continue
        if event.get("steps", 0) <= 0:
            continue
        if kind in ("goto", "home"):
            for side in reported_drops(event):
                if side in holds:
                    holds.pop(side)["drop_line"] = line
        if kind == "home":
            sides = event.get("arms", ARMS)
            for side in [sides] if isinstance(sides, str) else sides:
                holds.pop(side, None)
                arrivals.pop(side, None)
            continue
        arm = event["arm"]
        if arm not in ARMS:
            raise ValueError("Missing or invalid motion arm")
        if kind == "goto":
            # A native Blocked halt still executed. A goto_refused or preview did not.
            arrivals[arm] = (line, event)
            continue
        # End follow-up at the next actual gripper command on that arm.
        holds.pop(arm, None)
        goal = event["goal"]
        if type(goal) not in (int, float) or not 0 <= goal <= 1:
            raise ValueError("Invalid gripper goal")
        if goal > 0.05:
            continue
        goto_line, move = arrivals.pop(arm, (None, {}))
        holding = event.get("holding")
        outcome = "holding" if holding is True else "empty" if holding is False else "indeterminate"
        row = {
            "arm": arm,
            "goto_line": goto_line,
            "close_line": line,
            "lag_mm": move.get("lag_mm"),
            "would_flag": _would_flag(move),
            "outcome": outcome,
            "drop_line": None,
        }
        rows.append(row)
        if holding is True:
            holds[arm] = row
    return rows


def summarize(rows):
    groups = {
        name: {"closes": 0, "holding": 0, "empty": 0, "indeterminate": 0, "dropped_after_holding": 0}
        for name in ("would_flag", "other", "unknown")
    }
    for row in rows:
        group = groups[{True: "would_flag", False: "other", None: "unknown"}[row["would_flag"]]]
        group["closes"] += 1
        group[row["outcome"]] += 1
        group["dropped_after_holding"] += int(row["drop_line"] is not None)
    return groups


def analyze(roots):
    validated = validate_runs(roots)
    runs, historical, guarded = [], [], []
    for run in validated["runs"]:
        guard = run.get("online", {}).get("guard")
        try:
            with (Path(run["run"]) / "events.jsonl").open() as stream:
                rows = replay(map(json.loads, stream))
        except (KeyError, ValueError, TypeError, OSError) as exc:
            validated["excluded"].append({"run": run["run"], "reason": str(exc)[:180]})
            continue
        (historical if guard is None else guarded).extend(rows)
        key = {k: run[k] for k in ("run", "task", "seed", "layout", "mode", "success")}
        runs.append(dict(**key, online_guard=guard, closes=rows))
    return {
        "note": "Descriptive only. would_flag approximates the guard from a same-arm goto held up, "
        "without intentional contact or a drop. Legacy logs omit the exact open-hand and collision "
        "checks, unrounded lag, and in-motion grip commands. Only executed gripper closes count. "
        "Unknown includes missing arrivals or lag. A drop is a loss reported for that hand during "
        "goto or home before follow-up ends. No report does not establish retention. "
        "Episode success does not identify a successful close. Counterfactual outcomes are unknown.",
        "threshold_mm": THRESHOLD_MM,
        "historical": summarize(historical),
        "with_online_guard": summarize(guarded),
        "runs": runs,
        "excluded": validated["excluded"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args()
    for root in args.roots:
        if not root.is_dir():
            parser.error(f"Expected a directory: {root}")
    print(json.dumps(analyze(args.roots), indent=2, ensure_ascii=False, allow_nan=False))
