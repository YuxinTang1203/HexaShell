"""Offline paired replay. Never run a model, write an archive or query a simulator."""

import argparse
import json
from collections import Counter
from pathlib import Path
from runpy import run_path

from hexashell.runtime.feedback import Feedback
from hexashell.runtime.research.pos import AttemptTracker
from hexashell.runtime.shadow import Shadow

ROOT = Path(__file__).resolve().parents[1] / "results"


def replay(modules):
    counts = Counter()
    rows = {}
    for path in sorted((ROOT / "continuity").glob("A-*.json")):
        shadow = Shadow()
        feedback = Feedback(["physical"], modules=modules)
        goals = [["on", 1, 2]] if path.name.startswith("A-place-") else []
        counts["episodes"] += 1
        for packet in json.loads(path.read_text()):
            packet["context"].update(
                goals=goals, calls=[], turns_left=1, steps_left=None, budget_s=1
            )
            row, note = shadow.reduce(packet, feedback)
            counts["cells"] += 1
            counts["notes"] += bool(note)
            for key in row["measured"]:
                review = row["world"][key].get("openvl")
                if review:
                    counts[review["reason"]] += 1
            for attempt in row.get("attempts", []):
                counts[attempt["outcome"]] += 1
            for change in row["changes"]:
                if change["event"] in ("association", "shift", "release", "drop"):
                    counts[change["event"]] += 1
        if goals:
            estimate = row["tracked"]["estimates"][0]
            info = row["tracked"]["evidence"][0]
            contact = json.loads((ROOT / "placement" / path.name).read_text())["truth"][
                -1
            ]["support_contact"]
            counts[estimate] += 1
            if estimate == "?" and "inset_mm" in info:
                counts["unknown_with_inset"] += 1
            rows[path.stem] = {
                "estimate": estimate,
                "contact": contact,
                "evidence": info,
            }
    if not rows:
        raise ValueError("Missing placement archives")
    return {"counts": counts, "rows": rows}


def failures(folder):
    """Use archived cell end times to group native receipts. No task IDs or success inputs."""
    results = {}
    for path in sorted(folder.glob("*/events.jsonl")):
        cells = [
            json.loads(line)
            for line in path.with_name("cells.jsonl").read_text().splitlines()
        ]
        events = [json.loads(line) for line in path.read_text().splitlines()]
        tracker = AttemptTracker()
        i = 0
        native = Counter()
        outcomes = []
        for cell in cells:
            actions = []
            while i < len(events) and events[i]["t"] <= cell["t"]:
                e = events[i]
                i += 1
                if e.get("dry_run") or e["kind"] not in (
                    "goto",
                    "gripper",
                    "home",
                    "goto_refused",
                ):
                    continue
                if e["kind"] == "goto_refused":
                    e = dict(e, refused=True)
                native["drops"] += bool(e.get("dropped"))
                native["empty"] += (
                    e.get("goal", 1) <= 0.05 and e.get("holding") is False
                )
                actions.append({"index": i, "parts": [e]})
            row = {"changes": [], "effects": {"actions": actions}, "step": None}
            outcomes.extend(
                dict(cell=cell["cell"], **x) for x in tracker.observe(row, [])
            )
        results[path.parent.name] = {"native": native, "pos": outcomes}
    if not results:
        raise ValueError("Missing pickup archives")
    return results


def main(research):
    from research_identity import run

    scorer = run_path(str(research / "bench/score_dojo.py"))
    root = research / "results/dojo_ablation"
    archived = {}
    for condition, folder, prefix in (
        ("generic", root, ""),
        ("color", root, "color_"),
        ("twin", root / "twin", ""),
    ):
        archived[condition] = {
            mode: scorer["summarize"](folder, prefix + mode)
            for mode in ("native", "openvl", "gaph", "both")
        }
    cases = {
        "control": [],
        "openvl": ["openvl"],
        "gaph": ["gaph"],
        "pos": ["pos"],
        "all": ["openvl", "gaph", "pos"],
    }
    return {
        "identity_challenge": run(),
        "native_lite": {k: replay(v) for k, v in cases.items()},
        "archived_perception": archived,
        "archived_pickup": failures(research / "results/paired_v2"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("research", type=Path)
    print(json.dumps(main(parser.parse_args().research), indent=2))
