"""Replay physical feedback on the Native Lite CPU archive; no simulator or model."""

import json
from collections import Counter
from pathlib import Path

from hexashell.runtime.feedback import Feedback
from hexashell.runtime.shadow import Shadow


def audit(root):
    counts = Counter()
    by_layout = {}
    for path in sorted(root.glob("A-*.json")):
        shadow = Shadow()
        feedback = Feedback(["physical"])
        counts["episodes"] += 1
        for packet in json.loads(path.read_text()):
            # Diagnostic goal only. The online runtime never supplies a task template.
            goals = [["on", 1, 2]] if path.name.startswith("A-place-") else []
            packet["context"].update(
                goals=goals, calls=[], turns_left=1, steps_left=None, budget_s=1
            )
            row, note = shadow.reduce(packet, feedback)
            counts["cells"] += 1
            if note:
                counts["notes"] += 1
                counts["longest"] = max(counts["longest"], len(note))
                counts["deltas"] += "Δxyz" in note
                counts["progress"] += "tracked estimates" in note
        if goals:
            tracked = row["tracked"]
            state = tracked["estimates"][0]
            counts["last " + state] += 1
            if state == "?":
                info = tracked["evidence"][0]
                counts["unknown with geometry"] += "xy_mm" in info
                counts["unknown weak geometry"] += bool(info.get("weak"))
                counts["unknown native hint"] += bool(info.get("native_on"))
            counts["geometry_only"] += bool(tracked["geometry_only"])
            layout = path.stem.rsplit("-", 1)[0]
            by_layout.setdefault(layout, []).append(state)
            # Score contact only after inference. Contact does not imply a stable placement.
            reference = root.parent / "placement" / path.name
            if reference.exists():
                contact = json.loads(reference.read_text())["truth"][-1]["support_contact"]
                counts[f"contact={contact} {state}"] += 1
    for states in by_layout.values():
        if len(states) == 2:
            counts["pairs"] += 1
            counts["order_disagreements"] += states[0] != states[1]
    if not counts["episodes"]:
        raise SystemExit("Run bash bench/lite_cpu.sh continuity first")
    return dict(counts)


if __name__ == "__main__":
    print(audit(Path(__file__).resolve().parents[1] / "results" / "continuity"))
