"""Paired development experiment, adding steeper IK choices and one RGB feedback stroke."""

import json
import textwrap
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import push

ROOT = push.OUT
BASELINE = ROOT / "push.json"
# Reuse the exact policy and episode harness. Only append fallback pitches to
# the fixed planner. The first feasible baseline path is always selected first.
EXTRA = [75, 80, 85, 90]
OLD = "[55,60,65,70,50]"
assert push.PLAN.count(OLD) == 1
PLAN = push.PLAN.replace(OLD, str([55, 60, 65, 70, 50, *EXTRA, *[-p for p in EXTRA]]))
# At large tilt angles the mirror wrist roll can shorten joint travel.
PLAN = PLAN.replace(
    "    c, s =", "    flipped = pitch<0\n    pitch=abs(pitch)\n    c, s ="
)
PLAN = PLAN.replace(
    "    push = w.",
    "    if flipped:\n        tool=(np.diag([1,-1,-1,1])@tool).tolist()\n    push = w.",
)
PLAN = PLAN.replace("dict(pitch=pitch,", "dict(pitch=pitch,flipped=flipped,")
# Keep projection, tool frame, scoring and execution identical. Copy the
# planning fragment into the same cell, using the new measurement only.
REPLAN = PLAN[PLAN.index("w = robot.agp(o)") : PLAN.index("print(json.dumps(")]
OBSERVE = """
feedback = dict(decision='no_initial_path',observations=[])
if path:
    feedback['first_end_step'] = robot.state().step
    original = o
    for view_index,xy in enumerate([original.center[:2],goal]):
        view = dict(xyz=[*xy,original.on_z+.25],pitch=90,yaw=0,roll=0)
        if not robot.goto('right',**view,dry_run=True).ok:
            feedback['observations'].append(dict(decision='view_unreachable'))
            feedback['decision']='view_unreachable'
            continue
        robot.goto('right',**view)
        o = robot.measure(original)
        # This rig has one red block. A text reacquisition cannot silently
        # switch among multiple objects. Record any changed instance number.
        if not o.found:
            o = robot.measure('red block')
        check = dict(decision='no_reliable_measurement', found=bool(o.found), views=list(o.views),
                     measured=o.center_xyz, warning=o.warning, error_mm=o.err_mm, step=robot.state().step,
                     old_id=original.id,new_id=o.id)
        feedback['observations'].append(check)
        feedback['decision']=check['decision']
        if not (o.found and not o.warning and o.center_xyz is not None and
                o.on_z is not None and len(o.views)>=2 and o.err_mm is not None):
            continue
        residual_mm = 1000*math.dist(o.center[:2],goal)
        check['residual_mm']=residual_mm
        if residual_mm <= 10:
            check['decision'] = feedback['decision'] = 'within_tolerance'
            if residual_mm + o.err_mm > 10:
                continue
            break
"""
RETRY = """
check.update(decision='retry' if path else 'retry_rejected',trials=trials,
             waypoints=path,preview=preview,axis=u.tolist(),origin=origin.tolist())
feedback['decision']=check['decision']
"""
START, END = REPLAN.split('assert section["status"] == "estimated", section')
GUARDED = (
    START
    + """
if section['status'] != 'estimated':
    check.update(decision='no_section',reason=section['reason'])
    feedback['decision']=check['decision']
    continue
"""
    + END
    + RETRY
    + push.MOVE
    + """
if path:
    break
"""
)
MOVE = (
    push.MOVE
    + OBSERVE
    + textwrap.indent(GUARDED, " " * 8)
    + """
print(json.dumps(feedback))
"""
)


def trial(key):
    details = {}

    class RecordingKernel(push.Kernel):
        def run(self, code, *args, **kwargs):
            cell = super().run(code, *args, **kwargs)
            if code == MOVE and not cell.error:
                details.update(json.loads(cell.output))
            return cell

    with patch.multiple(push, PLAN=PLAN, MOVE=MOVE, Kernel=RecordingKernel):
        data = push.trial(key)
    data["feedback"] = details
    return data


def compare(row, old):
    for name in (
        "xy",
        "goal",
        "direction",
        "yaw",
        "size",
        "distance",
        "layout",
        "start",
    ):
        assert json.dumps(row[name]) == json.dumps(old[name]), name
    assert row["plan"]["measured"] == old["plan"]["measured"]
    if old["steps"]:
        assert old["history"] == row["history"][: old["steps"]]
    row["baseline_mm"] = old["final_mm"]
    row["baseline_passed"] = old["success"]
    row["transition"] = (
        ("pass" if old["success"] else "fail")
        + "->"
        + ("pass" if row["success"] else "fail")
    )


def main():
    base = json.loads(BASELINE.read_text())
    for f, digest in base["source_sha256"].items():
        assert sha256((push.HERE / f).read_bytes()).hexdigest() == digest, f
    keys = [(i, d) for i in range(len(push.LAYOUTS)) for d in push.DIRECTIONS]
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(trial, keys))
    assert len(rows) == len(base["rows"]) == 32
    for row, old in zip(rows, base["rows"]):
        compare(row, old)
    summary = push.summary(rows)
    summary.update(
        transitions=Counter(r["transition"] for r in rows),
        decisions=Counter(r["feedback"].get("decision", "error") for r in rows),
    )
    print(summary)
    report = {
        "summary": summary,
        "rows": rows,
        "mujoco": push.mj.__version__,
        "sha256": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in [
                BASELINE,
                Path(__file__),
                push.HERE / "push.py",
                push.HERE / "table.py",
            ]
        },
    }
    (ROOT / "feedback.json").write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
