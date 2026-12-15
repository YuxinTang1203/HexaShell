"""Compare raw and occlusion-aware support checks with the same two free bodies."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import stack

OUT = Path(__file__).resolve().parents[2] / "results" / "gaph_review"


VERIFY = (
    stack.VERIFY.replace("reference=b)", "reference=b,rigid_boxes=True)")
    + """
if v.get('placement_consistent') is None:
    original=v
    at=[*details['placement_center_xyz'][:2],.965]
    cmd=dict(arm='right',xyz=at,pitch=90,yaw=details['placement_yaw_deg']+90)
    preview=robot.goto(**cmd,dry_run=True)
    if preview.ok:
        moved=robot.goto(**cmd)
        if moved.ok:
            b=robot.measure(b)
            o=robot.measure(o)
            if o.found and b.found:
                v=robot.task_geometry(o,'verify_placement',reference=b,rigid_boxes=True)
    print(json.dumps(dict(geometry=v,first=original,target_on=o.on,base_on=b.on,warnings=[o.warning,b.warning])))
"""
)


def run(settings):
    with (
        patch.object(
            stack, "MEASURE", stack.MEASURE.replace("reference=b)", "reference=b,rigid_boxes=True)")
        ),
        patch.object(stack, "VERIFY", VERIFY),
    ):
        row = stack.run(**settings)
    q = row.get("verify", {}).get("geometry", {})
    box = q.get("box_review", {})
    print(
        settings,
        row.get("full_support"),
        q.get("placement_consistent"),
        box.get("reason"),
        str(row.get("error", ""))[-120:],
        flush=True,
    )
    return row


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    cases = [
        {},
        {"base_yaw": 0},
        {"base_yaw": 35},
        {"base_size": (0.11, 0.09, 0.04)},
        {"base_size": (0.13, 0.105, 0.035), "base_xy": (0.17, -0.075)},
        {"base_size": (0.12, 0.08, 0.03), "base_yaw": 0},
        {"bias_mm": 28},
        {"bias_mm": 70},
    ]
    with ProcessPoolExecutor(3) as p:
        rows = list(p.map(run, cases))
    (OUT / "boxes.json").write_text(json.dumps(rows, allow_nan=False))
