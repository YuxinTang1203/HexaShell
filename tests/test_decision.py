import json

import fakes
from test_effects import measurement, run
from test_runtime import _run_scripted

from hexashell.runtime.intent import compare, consume
from hexashell.runtime.physical import Physical
from hexashell.runtime.recall import Recall
from hexashell.runtime.shadow import Shadow, replay


def test_cell_scope_and_replay():
    script = [
        [fakes.python_call(code)]
        for code in [
            "robot.expect('grasp','right')\nrobot.gripper('left','open')\ng=robot.gripper('right','close')\nrobot.expect('release','right')",
            "print(robot.recent())\nrobot.gripper('right','open')",
            "print(robot.recent())",
        ]
    ] + [[fakes.finish_call()]]
    folder, _, seen = _run_scripted(script, env={"HEXASHELL_FEEDBACK": "physical"})
    rows = [json.loads(s) for s in (folder / "shadow.jsonl").read_text().splitlines()]
    assert list(replay(folder)) == rows
    first, second = rows[0]["effects"]["actions"]
    assert "checks" not in first and second["checks"][0]["status"] == "-"
    assert "checks" not in rows[1]["effects"]["actions"][0]
    output = [m["content"] for m in seen[-1] if m["role"] == "tool"]
    assert "right grasp -" in output[0]
    assert all(s.count("'expectation'") == 1 for s in output[1:3])


def test_bind_per_arm():
    pending = {"left": ["carry", 1], "right": ["grasp", None]}
    assert not consume(pending, "goto", ("right",), {"dry_run": True})
    assert not consume(pending, "measure", (), {})
    assert consume(pending, "both", (), {"left": {}, "right": None}) == {"left": ["carry", 1]}
    assert consume(pending, "gripper", ("right",), {}) == {"right": ["grasp", None]}
    assert not pending


def test_hand_transitions():
    held = {"holding": True, "candidate": 2, "caught_step": 4}
    empty = {"holding": False, "candidate": None, "goal": 1}

    def check(intent, old, new, events=(), error=None):
        return compare(
            {"hands": {"left": new}, "events": events, "error": error}, {"left": old}, "left", [intent, 2]
        )

    assert check("grasp", empty, held)["status"] == "+"
    assert check("grasp", held, held)["status"] == "?"
    assert check("grasp", empty, dict(held, candidate=None))["status"] == "?"
    shifted = check(
        "carry",
        held,
        held,
        [{"kind": "grip_shift", "arm": "left"}, {"kind": "goto", "arm": "right", "dropped": True}],
    )
    assert shifted["shifted"] and shifted["status"] == "+"
    assert (
        check("carry", held, empty, [{"kind": "goto", "arm": "left", "dropped": True}], "Dropped")["status"]
        == "-"
    )
    assert check("release", held, empty)["status"] == "+"
    assert check("release", empty, empty)["status"] == "?"
    assert check("release", held, held)["status"] == "-"
    assert check("release", held, empty, error="NotExecuted")["status"] == "?"


def test_components_do_not_promote_or_reuse_stale_geometry():
    shadow = Shadow()
    p = Physical()
    effects = run(
        shadow,
        measurement(0, views=["head", "left"]),
        measurement(0, id=2, center=[0.003, 0.004, 0.1], warning="weak", views=["head"]),
    )
    row = shadow.snapshot(1, 1, 0)
    row["effects"] = effects
    goals = [["on", 1, 2], ["near", 1, 2, 0.1]]
    assert "offset 5 mm" in p.describe(row, "", goals)
    assert not p.describe(row, "", goals)
    tracked = p.recent()["tracked"]
    assert tracked["estimates"] == ["?", "?"]
    support, near = tracked["evidence"]
    assert support["weak"] and support["contact"] is None and support["stable"] is None
    assert support["dz_mm"] == 100 and support["box_gap_mm"] == 0
    assert near["distance_mm"] == 100.1 and near["limit_mm"] == 100
    effects = run(shadow, ("wait", 0, 1, []), measurement(1))
    row = shadow.snapshot(2, 2, 1)
    row["effects"] = effects
    p.describe(row, "", goals)
    assert all("xy_mm" not in x for x in p.recent()["tracked"]["evidence"])


def test_bounded_events():
    memory = Recall()
    for i in range(16):
        memory.update(
            {
                "cell": i,
                "turn": i,
                "changes": [{"event": "shift", "call": i, "arm": "right"}],
                "effects": {"actions": [{"index": i, "parts": []}]},
            },
            [],
        )
    assert [e["turn"] for e in memory.read()["events"]] == list(range(4, 16))
    assert not Recall().read()["events"]


def test_same_cell_grasp_then_drop():
    from hexashell.runtime.feedback import Feedback

    feedback = Feedback(["physical"])
    calls = []
    for i, (intent, event) in enumerate(
        [
            ("grasp", {"kind": "gripper", "holding": True, "goal": 0}),
            ("carry", {"kind": "goto", "dropped": True}),
        ],
        1,
    ):
        calls.append(
            {
                "index": i,
                "name": event["kind"],
                "events": [dict(event, arm="right")],
                "hands": {"right": {"candidate": None, "holding": i == 1, "caught_step": 1}},
                "expected": {"right": [intent, None]},
                "step_before": i - 1,
                "step_after": i,
                "seq_before": i,
                "seq_after": i + 1,
                "pictures_behind": 0,
                "dry_run": False,
            }
        )
    packet = {
        "version": 1,
        "turn": 1,
        "cell": 1,
        "step": 2,
        "remaining_s": 5,
        "calls": calls,
        "context": {
            "goals": [],
            "calls": [],
            "turns_left": 2,
            "steps_left": 4,
            "budget_s": 10,
            "visible": "",
        },
    }
    row, note = Shadow().reduce(packet, feedback)
    assert [a["checks"][0]["status"] for a in row["effects"]["actions"]] == ["+", "-"]
    assert "motion 1 right grasp +" in note and "motion 2 right carry -" in note
    assert note.count("drop recorded") == 1
    events = feedback.physical.recent()["events"]
    assert [(e["call"], e["status"]) for e in events if e["event"] == "expectation"] == [(1, "+"), (2, "-")]


def test_weak_view_invalidated_without_step_change():
    from hexashell.runtime.relations import components

    shadow = Shadow()
    run(shadow, measurement(0, views=["head"]))
    goal = ["at", 1, [0, 0, 0.2], 0.01]
    assert components(shadow.snapshot(1, 1, 0), goal)["distance_mm"] == 0
    shadow.event({"kind": "carry", "arm": "left", "set": [1]})
    assert "distance_mm" not in components(shadow.snapshot(2, 2, 0), goal)
