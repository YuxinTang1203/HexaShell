"""Score the runtime on archived synthetic fits. The reducer receives no scoring coordinates."""

import json
import sys
from statistics import mean, median

from hexashell.runtime.feedback import Feedback
from hexashell.runtime.shadow import Shadow


def packet(fit, index, modules=("fusion",)):
    event = {
        **fit,
        "kind": "measure",
        "id": 1,
        "seq": index,
        "step": index,
        "found": True,
        "rgb_iqr": {cam: [[200, 40, 40], [200, 40, 40]] for cam in fit["views"]},
        "warning": "partial" if min(fit["explained"].values(), default=0) < 0.75 else None,
    }
    call = {
        "index": index,
        "name": "measure",
        "events": [event],
        "seq_before": index,
        "seq_after": index,
        "step_before": index,
        "step_after": index,
        "hands": {},
        "dry_run": False,
        "pictures_behind": 0,
    }
    return {
        "version": 1,
        "calls": [call],
        "cell": index,
        "turn": index,
        "step": index,
        "remaining_s": 1,
        "feedback": Feedback(["physical"], modules=modules).settings(),
        "context": {"visible": "", "calls": [], "budget_s": 1, "turns_left": 1, "steps_left": 1},
    }


def predict(a, b):
    shadow = Shadow()
    feedback = Feedback(["physical"], modules=["fusion"])
    for index, fit in enumerate((a, b), 1):
        row, _ = shadow.reduce(packet(fit, index), feedback)
    return row["world"]["1"].get("dimension_candidate")


def score(rows):
    outputs = []
    missing = 0
    for r in rows:
        a, b = r["top"], r["side"]
        if a is None or b is None or r["joint"] is None:
            missing += 1
            continue
        forward = predict(a, b)
        backward = predict(b, a)
        x, y = a["size"], b["size"]
        sizes = {
            "top": x,
            "side": y,
            "mean": [(u + v) / 2 for u, v in zip(x, y)],
            "joint": r["joint"]["size"],
            "forward": forward["size_m"] if forward else y,
            "reverse": backward["size_m"] if backward else x,
        }
        errors = {
            key: [round(abs(d * 1000 - t), 4) for d, t in zip(size, r["truth_mm"])]
            for key, size in sizes.items()
        }
        if forward and backward:
            assert forward["size_m"] == backward["size_m"], "different predictions under order reversal"
        outputs.append((bool(forward), bool(backward), errors))
    print("incomplete triples", missing)
    if not outputs:
        return
    print(
        "pairs",
        len(outputs),
        "accepted",
        sum(a for a, b, e in outputs),
        "order mismatches",
        sum(a != b or (a and e["forward"] != e["reverse"]) for a, b, e in outputs),
    )
    for key in outputs[0][2]:
        errors = [e[key] for a, b, e in outputs]
        print(
            key,
            "median",
            *[round(median(col), 3) for col in zip(*errors)],
            "MAE",
            round(mean(mean(t) for t in errors), 3),
            "worst",
            max(map(max, errors)),
        )
    for k, base in [("forward", "side"), ("reverse", "top")]:
        changes = [round(sum(e[k]) - sum(e[base]), 4) for _, _, e in outputs]
        print(
            k, "better/same/worse", sum(v < 0 for v in changes), changes.count(0), sum(v > 0 for v in changes)
        )


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        score(list(map(json.loads, f)))
