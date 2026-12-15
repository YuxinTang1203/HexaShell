"""Offline module ablations. Same public observation-driven program in every profile."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import median

from agent import OFFLINE_PROFILES, load_lines, trial

# Fixed before testing. Signed bias is along the long axis, invisible to the policy.
LAYOUTS = [
    ((0.275, -0.145), 11.0, (0.057, 0.037, 0.049), 0.21, 0.80),
    ((0.285, -0.155), 43.0, (0.064, 0.041, 0.046), 0.25, 0.71),
    ((0.265, -0.16), 72.0, (0.055, 0.034, 0.052), 0.19, 0.88),
    ((0.278, -0.135), 122.0, (0.060, 0.038, 0.047), 0.23, 0.76),
]
BIASES = (0.0, -0.014, 0.014)
PROGRAM = [
    """o=robot.measure('red block')
assert o.found and o.grip_yaw is not None
geometry=(o.guidance or {}).get('geometry') or {}
hint=geometry.get('center_evidence')
print(o.id,o.center,o.grip_yaw)""",
    """side='right'
if hint:
    m=robot.approach(o,arm=side,center_along=True)
else:
    p=list(o.center)
    pre=robot.goto(side,[*p[:2],o.top+.09],pitch=90,yaw=o.grip_yaw,grip='open')
    assert pre.ok
    m=robot.goto(side,p,pitch=90,yaw=o.grip_yaw,grip='open',path='line')
assert m.ok""",
    """g=robot.gripper(side,'close')
assert g.holding
robot.wait(3)""",
    """assert robot.goto(side,by=(0,0,.10),path='line').ok
robot.wait(3)
assert robot.state().right.holding""",
    """target=(.18,-.08)
assert robot.goto(side,(*target,robot.state().right.at[2]),path='line').ok
assert robot.goto(side,(*target,m.at[2]),path='line').ok""",
    """assert not robot.gripper(side,'open').holding
robot.wait(3)
assert robot.goto(side,by=(0,0,.10),path='line').ok
robot.wait(3)""",
]


def options(index):
    xy, yaw, size, mass, friction = LAYOUTS[index]
    return dict(xy=xy, yaw=yaw, size=size, mass=mass, friction=friction)


def one(args):
    dest, index, bias, profile = args
    folder = dest / f"{index}_{round(1000 * bias)}" / profile
    summary = trial(folder, profile, cap=6, opts=options(index), bias_m=bias, program=PROGRAM)
    episode = next(folder.glob("cpu*/events.jsonl"))
    events = load_lines(episode)
    cells = load_lines(episode.with_name("cells.jsonl"))
    assert not summary["requests"] and not summary["live"]
    count = lambda k: sum(e["kind"] == k for e in events)
    return dict(
        layout=index,
        **summary,
        correction=count("adaptive_center_plan"),
        anchor=count("held_center_refined"),
        progress=count("progress_step"),
        observed=count("object_observation"),
        cells=len(cells),
        measurement=cells[0]["output"],
        cell_seconds=sum(c["seconds"] for c in cells),
        context_chars=sum(len(e["context"]) for e in events if e["kind"] == "research_context"),
    )


def aggregate(rows):
    for row in rows:
        group = [r for r in rows if (r["layout"], r["bias_m"]) == (row["layout"], row["bias_m"])]
        assert set(r["profile"] for r in group) == set(OFFLINE_PROFILES)
        assert len({(r["rgb"], r["measurement"], r["instruction"]) for r in group}) == 1
    data = {}
    for p in OFFLINE_PROFILES:
        subset = [r for r in rows if r["profile"] == p]
        data[p] = dict(
            n=len(subset),
            success=sum(r["placed"] for r in subset),
            biased_success=sum(r["placed"] and bool(r["bias_m"]) for r in subset),
            lifts=sum(r["lift_step"] is not None for r in subset),
            **{
                k: sum(r[k] for r in subset)
                for k in ("correction", "anchor", "cell_errors", "progress", "observed")
            },
            **{
                "median_" + k: median(r[k] for r in subset)
                for k in ("steps", "final_mm", "cells", "cell_seconds", "context_chars")
            },
        )
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=False)
    jobs = [(args.dest, i, b, p) for i in range(len(LAYOUTS)) for b in BIASES for p in OFFLINE_PROFILES]
    (args.dest / "design.json").write_text(
        json.dumps(dict(layouts=LAYOUTS, biases=BIASES, profiles=OFFLINE_PROFILES, program=PROGRAM), indent=2)
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for r in pool.map(one, jobs):
            rows.append(r)
            print(r["layout"], r["bias_m"], r["profile"], r["placed"], r["cell_errors"], flush=True)
    (args.dest / "results.json").write_text(json.dumps(dict(summary=aggregate(rows), runs=rows), indent=2))
