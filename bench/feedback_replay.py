"""Estimate note timing from archived events. Never use verdict or future observations."""

import argparse
import json
from pathlib import Path

from hexashell.runtime.feedback import Feedback
from hexashell.runtime.shadow import Shadow


def replay_notes(folder, flags, group_size):
    feedback = Feedback(flags, group_size=group_size, preview=True)
    shadow = Shadow()
    packets = folder / "evidence.jsonl"
    if packets.exists():
        with packets.open() as source:
            for line in source:
                row, _ = shadow.reduce(json.loads(line), feedback)
                if "feedback" in row:
                    yield dict(cell=row["cell"], remaining_s=row["remaining_s"], **row["feedback"])
        return
    elapsed = 0
    settings = None
    with (folder / "events.jsonl").open() as events, (folder / "cells.jsonl").open() as cells:
        records = map(json.loads, events)
        event = next(records, None)
        for cell in map(json.loads, cells):
            while event and event["t"] <= cell["t"]:
                shadow.event(event)
                if event["kind"] == "start":
                    settings = event["settings"]
                elif event["kind"] == "request" and event.get("status") == 200:
                    elapsed += event["seconds"]
                event = next(records, None)
            if settings is None:
                raise ValueError("missing start settings")
            elapsed += cell["seconds"]
            # Old logs lack per-cell gateway refunds and the actual deadline.
            seconds = max(0, settings["budget_s"] - elapsed)
            row = shadow.snapshot(cell["cell"], cell["turn"], cell["step_after"], remaining_s=seconds)
            feedback.evaluate(row, calls=[c["name"] for c in cell["calls"]],
                              visible=cell["output"] + (cell["error"] or ""),
                              budget_s=settings["budget_s"], turns_left=settings["max_turns"] - cell["turn"],
                              steps_left=None, ended=cell["stopped"])
            if "feedback" in row:
                yield dict(cell=row["cell"], estimated_seconds_left=round(seconds), **row["feedback"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--group-size", type=int)
    parser.add_argument("--physical", action="store_true", help="preview descriptive physical feedback")
    args = parser.parse_args()
    if args.physical and args.group_size:
        parser.error("--physical and --group-size are mutually exclusive")
    flags = ["physical"] if args.physical else ["grip", "budget"]
    if args.group_size:
        flags.append("group")
    for note in replay_notes(args.episode, flags, args.group_size):
        print(json.dumps(note))
