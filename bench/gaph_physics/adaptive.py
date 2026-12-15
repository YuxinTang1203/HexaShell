"""Offline closed-loop geometry adoption in a scripted real adaptive episode.

The policy sees the colour-segmented RGB Scene, robot state and public APIs only.
Raw block and pad states are used by the host after the episode for scoring.
"""

import json
import math
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
import fakes
import pytest
from test_research_episode import run
from test_vision import OutlinesByColour, Scene

from table import PhysicsTable

STAGES = {
    "measure": """
o=robot.measure('red block')
assert o.found and o.guidance.get('geometry',{}).get('best'),o.guidance
print(o.guidance['geometry']['best']['contact'])
""",
    "approach": """
m=robot.approach(o,arm='right')
assert m.ok
print(robot.action_status(m.arm)['arrival']['plan_check'])
""",
    "close": """
g=robot.gripper(m.arm,'close')
robot.wait(3)
print(g)
assert g.holding and robot.held_pose(m.arm)['instance_id']==o.id
""",
    "lift": """
lift=robot.goto(m.arm,by=(0,0,.10),path='line')
robot.wait(3)
held=robot.held_pose(m.arm)
print(held)
assert lift.ok and held['instance_id']==o.id and robot.action_status(m.arm)['holding']
""",
    "carry": """
destination=(.18,-.08)
q=robot.carry_preview(m.arm,(*destination,held['center_xyz'][2]),instance_id=o)
print(q)
assert q['status']=='preview',q
carry=robot.goto(**q['suggestion'])
assert carry.ok
""",
    "place": """
d=robot.carry_preview(m.arm,(*destination,o.center[2]+.002),instance_id=o)
print(d)
assert d['status']=='preview',d
lower=robot.goto(**d['suggestion'])
assert lower.ok
""",
    "release": """
release=robot.gripper(m.arm,'open')
robot.wait(3)
print(release)
assert not release.holding
retreat=robot.goto(m.arm,by=(0,0,.10),path='line')
robot.wait(3)
assert retreat.ok
""",
    "observe": """
measured=robot.remeasure(o.id)
print(measured)
print(robot.action_status(m.arm).get('placement_check'))
""",
    "verify": """
robot.wait(1)
later=robot.remeasure(o.id)
status=robot.action_status(m.arm)
print(status.get('effect'))
print(status.get('placement_check'))
assert later.found and later.id==o.id
# Verify the requested XY independently of displacement from the release prediction.
import numpy as np, json
frame=np.eye(4)
frame[:3,3]=later.center
w=robot.agp(later)
def at_goal(xy):
    rules=[dict(kind="line",point=[*xy,0.],axis=[0,0,1],tolerance_m=.01)]
    return w.check_constraints(frame,rules,error_m=later.err_mm/1000)
goal=at_goal(destination)
wrong=at_goal(o.center[:2])
print(json.dumps(dict(goal=goal,wrong=wrong,support=later.on)))
assert goal["status"]=="satisfied" and wrong["status"]=="needs_revision"
""",
}


def main():
    table = PhysicsTable()
    table.instruction = "Pick up the red block, lift it 10 cm and place it on the table at x=.18, y=-.08."
    scene = Scene("http://fake", client=OutlinesByColour(table))
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        try:
            invoke = run.__wrapped__(Path(tmp), patch, (scene, table))
            replies = [[fakes.python_call(code)] for code in STAGES.values()]
            result, asked, events, cells = invoke(
                replies + [[fakes.finish_call()]],
                profile="adaptive",
                pos_budget_fraction=0,
            )
        except AssertionError:
            print(
                "physics end", table.step, table.history[-1:] if table.history else []
            )
            for path in Path(tmp).glob("*/cells.jsonl"):
                for line in path.read_text().splitlines():
                    cell = json.loads(line)
                    print(
                        cell["cell"],
                        cell["step_after"],
                        cell.get("error"),
                        cell.get("output", "")[:400],
                    )
            raise
        finally:
            scene.close()
    assert len(cells) == len(STAGES)
    counts = Counter(e["kind"] for e in events)
    print(counts)
    phases = {name: cell["step_after"] for name, cell in zip(STAGES, cells)}
    for key, step in phases.items():
        if step:
            print(key, step, table.history[step - 1])
    selected = [
        e
        for e in events
        if e["kind"].startswith("gaph_")
        or e["kind"]
        in (
            "adaptive_geometry",
            "adaptive_approach",
            "adaptive_plan_check",
            "adaptive_carry_preview",
            "object_effect",
            "adaptive_release_displacement",
            "adaptive_follow",
            "held_pose",
            "adaptive_outcome",
            "adaptive_arrival",
            "goto",
            "gripper",
        )
    ]

    def logged(kind):
        return [e for e in events if e["kind"] == kind]

    checks = logged("adaptive_plan_check")
    arrivals = logged("gaph_arrival")
    assert [e["stage"] for e in checks] == ["pregrasp", "contact"]
    assert all(e["source"] == "ranked" and e["status"] == "matched" for e in checks)
    assert len(arrivals) == 2 and all(
        e["pose_match"] and e["reached_cleanly"] for e in arrivals
    )
    assert len(logged("adaptive_approach")) == 1
    assert [e["status"] for e in logged("adaptive_carry_preview")] == [
        "preview",
        "preview",
    ]
    assert [e["outcome"] for e in logged("object_effect")] == ["holding", "release"]
    assert [e["instance_id"] for e in logged("object_effect")] == [
        arrivals[0]["instance_id"]
    ] * 2
    end = table.history[-1]
    base = table.initial[2]
    p = phases["lift"]
    hist = table.history
    lift_ok = all(
        h["xyz"][2] - base >= 0.075 and len(h["pads"]) == 2 for h in hist[p - 3 : p]
    )
    placement_ok = all(
        not h["pads"]
        and h["up"] > 0.98
        and abs(h["xyz"][2] - base) < 0.002
        and h["speed"] < 0.01
        and math.dist(h["xyz"][:2], (0.18, -0.08)) < 0.01
        and h["tcp"][2] > base + 0.07
        for h in hist[-3:]
    )
    metrics = {
        "lifted": bool(lift_ok),
        "placed": bool(placement_ok),
        "rise_mm": round((hist[p - 1]["xyz"][2] - base) * 1000, 2),
        "final_xy_mm": round(math.dist(end["xyz"][:2], (0.18, -0.08)) * 1000, 2),
    }
    metrics.update(
        observed_goal=json.loads(cells[-1]["output"].strip().splitlines()[-1]),
        candidate=arrivals[0]["candidate"],
        arrival_mm=[e["arrival_mm"] for e in checks],
        preflight=counts["gaph_preflight"],
        carry_preview=counts["adaptive_carry_preview"],
        sweep_statuses=Counter(e["status"] for e in logged("gaph_arm_sweep")),
        release_checks=[e["status"] for e in logged("adaptive_release_displacement")],
    )
    print(metrics, cells[-1]["output"])
    payload = {
        "protocol": "scripted adaptive, no model, independent host contact and placement checks",
        "metrics": metrics,
        "stages": phases,
        "counts": counts,
        "events": selected,
        "cells": cells,
        "history": hist,
        "fixture_end": result["end"],
        "scripted_turns": len(asked),
    }
    (HERE / "adaptive.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
