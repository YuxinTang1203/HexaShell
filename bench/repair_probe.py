"""Offline, post-hoc sensitivity study for archived recovery 5-1. No model calls."""

import copy
import itertools
import json
import re
import tempfile
from pathlib import Path

from recovery_pair import trial

root = Path(__file__).resolve().parents[1]
source = json.loads((root / "results/paired-live/5-1.json").read_text())
prefix = source["turns"][0]["step"] - source["start"]


def probe(grasp, place, waits):
    saved = copy.deepcopy(source)
    turn = saved["turns"][1]
    code = turn["code"]
    # Values from the model's own comments: center .786, support top .828, height .043.
    if grasp:
        code = code.replace("-0.115, 0.931)", "-0.115, 0.786)")
    if place:
        code = code.replace("-0.142, 0.951)", "-0.142, 0.8495)")
    if waits:
        code = re.sub(r"^robot.wait\(\d+\)$", "", code, flags=re.MULTILINE)
    turn["code"] = code
    with tempfile.TemporaryDirectory() as tmp:
        result = trial(5, True, tmp, True, saved=saved)
    assert result["common"] == source["common"] and result["start"] == source["start"]
    assert result["history"][:prefix] == source["history"][:prefix]
    if not any((grasp, place, waits)):
        assert result["history"] == source["history"]

    def closes(t):
        return [e["holding"] for e in t["grips"] if e.get("goal", 1) <= 0.05]

    return {
        "grasp": grasp,
        "place": place,
        "remove_waits": waits,
        "holds": [closes(t) for t in result["turns"]],
        "success": result["success"],
        "damage": result["damage"],
        "steps": result["steps"] - prefix,
        "error": (result["turns"][-1]["error"] or "")[-160:],
    }


if __name__ == "__main__":
    for switches in itertools.product((False, True), repeat=3):
        print(json.dumps(probe(*switches)), flush=True)
