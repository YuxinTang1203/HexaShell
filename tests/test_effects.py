"""Execution reports have no task goals or simulator state."""

from hexashell.robot.results import Both, Grip, Homing, Move
from hexashell.runtime.effects import execution
from hexashell.runtime.evidence import receipt
from hexashell.runtime.shadow import Shadow


def run(shadow, *items):
    calls = []
    for i, (name, start, end, events) in enumerate(items, shadow.last_index + 1):
        calls.append(
            {
                "name": name,
                "index": i,
                "step_before": start,
                "step_after": end,
                "seq_before": start + 1,
                "seq_after": end + 1,
                "events": events,
                "hands": {},
                "pictures_behind": 0,
                "dry_run": name == "preview",
            }
        )
    packet = {"version": 1, "cell": 1, "turn": 1, "step": end, "remaining_s": 1, "calls": calls}
    return shadow.reduce(packet)[0]["effects"]


def measurement(step, x=0.0, **kwargs):
    return (
        "measure",
        step,
        step,
        [
            {
                "kind": "measure",
                "id": 1,
                "found": True,
                "step": step,
                "seq": step + 1,
                "center": [x, 0, 0.2],
                "size": [0.1, 0.1, 0.1],
                "err_mm": 2,
                **kwargs,
            }
        ],
    )


def test_multiple_actions_and_comparisons_inside_one_cell():
    shadow = Shadow()
    row = run(shadow, measurement(0), ("preview", 0, 0, []), ("wait", 0, 2, []), ("wait", 2, 4, []))
    assert row["unobserved"] == ["1"] and not row["comparisons"]
    assert [a["index"] for a in row["actions"]] == [3, 4]
    row = run(shadow, measurement(4, 0.01), ("wait", 4, 5, []), measurement(5, 0.02), measurement(5, 0.03))
    first, second = row["comparisons"]
    assert first["center_delta_mm"] == [10, 0, 0] and first["size_delta_mm"] == [0, 0, 0]
    assert (first["start"], first["end"], first["check"]) == (3, 4, 5)
    assert second["status"] == "position_conflict" and "center_delta_mm" not in second
    assert second["start"] == 6 and not row["unobserved"]


def test_failures_do_not_establish_or_replace_a_reference():
    shadow = Shadow()
    row = run(shadow, measurement(0, warning="weak"), ("wait", 0, 1, []), measurement(1))
    assert not row["comparisons"]
    for step, kwargs, status in [
        (2, {"found": False}, "missing"),
        (3, {"warning": "hidden"}, "weak"),
        (4, {"seq": 1}, "stale"),
    ]:
        row = run(shadow, ("wait", step - 1, step, []), measurement(step, 0.2, **kwargs))
        (check,) = row["comparisons"]
        assert check["status"] == status and "center_delta_mm" not in check
    row = run(shadow, measurement(4, 0.1))
    assert row["comparisons"][0]["before_seq"] == 2


def test_receipts_cover_both_arms_home_and_native_errors():
    move = Move("left", False, True, (0, 0, 0), (0, 0, 0), (0.003, 0, 0), (0, 0, 7), err_mm=3, err_deg=7)
    grip = Grip("right", 0.3, 0.03, True, goal=0)
    call = {
        "index": 1,
        "name": "both",
        "receipt": receipt(Both(move, grip)),
        "events": [],
        "step_before": 3,
        "step_after": 7,
    }
    left, right = execution(call)["parts"]
    assert left["rotation_error_deg"] == 7 and not left["reached"]
    assert right["holding"] and right["opening"] == 0.3 and right["goal"] == 0
    assert not receipt(Homing({"left": (20, 1)}))["ok"]
    call.update(
        name="goto",
        receipt=None,
        error="Dropped",
        events=[{"kind": "goto", "arm": "left", "dropped": True, "err_mm": 37}],
    )
    result = execution(call)
    assert result["error"] == "Dropped" and result["steps"] == 4
    assert result["parts"][0]["position_error_mm"] == 37
