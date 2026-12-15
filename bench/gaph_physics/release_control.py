"""Frozen-cell control. Only append release, settle and retreat. Never contact the model."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from autonomy import SCENES, trial
import policy

RELEASE = """
# Offline control only.
released = robot.gripper('right', 'open')
assert not released.holding
robot.wait(3)
assert robot.goto('right', by=(0,0,.10), path='line').ok
robot.wait(3)
"""


def control(root, dest):
    dest.mkdir(parents=True, exist_ok=False)
    results = []
    for index, (yaw, bias) in enumerate(SCENES, 1):
        folder = root / f"round{index}"
        raw = json.loads((folder / "physics.json").read_text())
        (path,) = folder.glob("cpu*/cells.jsonl")
        cells = list(map(json.loads, path.read_text().splitlines()))
        script = {cell["cell"]: cell["code"] for cell in cells}
        assert len(cells) == len(script) and raw["history"][-1]["pads"] and not raw["summary"]["placed"]
        script[cells[-1]["cell"]] += RELEASE
        output = dest / f"round{index}"
        opts = dict(xy=(0.272, -0.152), yaw=yaw, size=(0.062, 0.039, 0.048), mass=0.23, friction=0.75)
        with patch.object(policy, "stages", return_value=script):
            result = trial(output, "adaptive", live=False, cap=12, opts=opts, bias_m=bias)
        history = json.loads((output / "physics.json").read_text())["history"]
        assert not result["requests"] and result["rgb"] == raw["summary"]["rgb"]
        matched = history[: len(raw["history"])] == raw["history"]
        print(index, matched, result["placed"], result["final_mm"], result["cell_errors"])
        # Non-Python visual tool calls are absent. Check the entire physical prefix
        # independently of errors in non-moving observation cells.
        assert matched
        result["original_cell_errors"] = raw["summary"]["cell_errors"]
        result["omitted_turns"] = sorted(set(range(1, cells[-1]["turn"] + 1)) - {c["turn"] for c in cells})
        results.append(dict(result, matching_steps=len(raw["history"]), scripted_extension=RELEASE))
        (dest / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    control(args.root, args.dest)
