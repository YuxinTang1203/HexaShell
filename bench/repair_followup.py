"""Post-hoc edits of the first D sample only. These are not model successes."""

import json
import re
import tempfile

from repair_study import OUT, trial

record = json.loads((OUT / "5-0-D.json").read_text())
turn = record["turns"][1]
assert "red.center.x" in turn["code"]
for patch in ("tuple", "bind", "wait"):
    if patch == "tuple":
        for i, axis in enumerate("xyz"):
            turn["code"] = turn["code"].replace(".center." + axis, f".center[{i}]")
    elif patch == "bind":
        turn["code"] = "green,blue,red=robot.things\n" + turn["code"]
    else:
        turn["code"] = re.sub(
            r"^ *robot.wait\(\d+\)$", "", turn["code"], flags=re.MULTILINE
        )
    with tempfile.TemporaryDirectory() as tmp:
        outcome = trial(5, True, tmp, True, saved=record)
    prefix = turn["step_before"] - record["start"]
    assert outcome["history"][:prefix] == record["history"][:prefix]
    t = outcome["turns"][1]
    print(
        json.dumps(
            {
                "through": patch,
                "holding": [
                    g.get("holding") for g in t["grips"] if g.get("goal", 1) <= 0.05
                ],
                "steps": t["step"] - t["step_before"],
                "success": outcome["success"],
                "damage": outcome["damage"],
                "error": (t["error"] or "")[-150:],
            }
        )
    )
