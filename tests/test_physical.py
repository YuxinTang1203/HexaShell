import json

import fakes
import pytest
from test_effects import measurement, run
from test_runtime import _run_scripted
from test_vision import OutlinesByColour, Scene

from hexashell.runtime.physical import Physical, estimate, valid
from hexashell.runtime.shadow import Shadow, replay
from hexashell.xpl.session import RoboDojoSession


@pytest.mark.parametrize("two_hands", ["0", "1"])
def test_track_in_kernel_and_replay(monkeypatch, two_hands):
    monkeypatch.setenv("HEXASHELL_TWO_HANDS", two_hands)
    table = fakes.FakeTable(
        [fakes.Box("red block", (0.05, -0.05, 0.79), (0.05, 0.04, 0.05))]
    )
    monkeypatch.setattr(
        RoboDojoSession,
        "_scene",
        lambda self, settings: Scene(
            "http://fake", client=OutlinesByColour(table), log=self._event
        ),
    )
    script = [
        [fakes.python_call(code)]
        for code in [
            "a=robot.measure('red block')\nrobot.track(('at',a.id,a.center_xyz,0.05))",
            "print(a.id)",
            "robot.wait(2)",
            "robot.measure(a)",
            "robot.track()",
        ]
    ] + [[fakes.finish_call()]]
    folder, _, seen = _run_scripted(
        script, table=table, env={"HEXASHELL_FEEDBACK": "physical"}
    )
    rows = [json.loads(s) for s in (folder / "shadow.jsonl").read_text().splitlines()]
    assert list(replay(folder)) == rows
    assert "robot.track" in (folder / "prompt.md").read_text()
    tools = [m["content"] for m in seen[-1] if m["role"] == "tool"]
    assert "1/1 match" in tools[0] and "Physical:" not in tools[1]
    assert "[?]" in tools[2] and "[+]" in tools[3] and "tracked" not in rows[4]
    assert rows[-1]["step"] == 2


def test_preview_has_no_new_interface_or_messages():
    script = [
        [fakes.python_call("g=robot.gripper('right','close')")],
        [fakes.finish_call()],
    ]
    folder, _, seen = _run_scripted(
        script,
        env={"HEXASHELL_FEEDBACK": "physical", "HEXASHELL_FEEDBACK_PREVIEW": "1"},
    )
    assert "robot.track" not in (folder / "prompt.md").read_text()
    assert "Physical:" not in str(seen)
    assert next(replay(folder))["feedback"]["preview"]


def test_estimates_and_changes():
    shadow = Shadow()

    def sample(step, handle, x, on="table"):
        m = measurement(step, x, views=["head", "left"], on=on)
        m[-1][0]["id"] = handle
        return m

    run(shadow, sample(0, 1, 0))
    effects = run(
        shadow, ("wait", 0, 2, []), sample(2, 1, 0.02, "Thing#2"), sample(2, 2, 0.05)
    )
    row = shadow.snapshot(2, 2, 2)
    row["effects"] = effects
    assert estimate(row, ("on", 1, 2)) == "+"
    assert estimate(row, ("on", 2, 1)) == "-"
    assert estimate(row, ("near", 1, 2, 0.03)) == "?"
    assert estimate(row, ("near", 1, 2, 0.01)) == "-"
    assert estimate(row, ("near", 1, 2, 0.05)) == "+"
    assert "Δxyz (+20.0" in Physical().describe(row, "", [])
    row["world"]["1"]["appearance"] = "changed"
    assert not Physical().describe(row, "", [])
    assert estimate(row, ("on", 1, 2)) == "?"


def test_native_receipts():
    row = {
        "changes": [{"event": "drop", "arm": "right"}],
        "effects": {
            "comparisons": [],
            "actions": [
                {
                    "name": "goto",
                    "error": None,
                    "parts": [
                        {"arm": "left", "blocked": True, "position_error_mm": 20}
                    ],
                }
            ],
        },
    }
    p = Physical()
    assert "right drop recorded | left goto blocked" in p.describe(row, "", [])
    assert not p.describe(row, "Dropped BLOCKED", [])


@pytest.mark.parametrize(
    "goal",
    [
        (),
        ("on", 1, 1),
        ("near", 1, 2, -1),
        ("at", 1, [0, 0, 0], float("nan")),
        ("near", True, 2, 1),
        ("at", 1, [0, 0], 1),
    ],
)
def test_invalid_goals(goal):
    assert not valid(goal)


def test_partial_support_is_a_clue_only():
    shadow = Shadow()
    top = measurement(0, views=["head", "left"], on="Thing#2")
    base = measurement(0, views=["head"], warning="occluded")
    base[-1][0]["id"] = 2
    run(shadow, top)
    p = Physical()
    goals = [["on", 1, 2]]
    first = p.describe(shadow.snapshot(1, 1, 0), "", goals)
    assert "[?]" in first and "base unobserved" in first
    run(shadow, base)
    row = shadow.snapshot(2, 2, 0)
    second = p.describe(row, "", goals)
    assert "[?]" in second and "base weak" in second
    assert not p.describe(row, "", goals)


def test_hidden_close_reaches_the_agent_without_extra_motion():
    script = [
        [fakes.python_call("g=robot.gripper('right','close')")],
        [fakes.finish_call()],
    ]
    steps = []
    for mode in ["", "physical"]:
        folder, _, seen = _run_scripted(script, env={"HEXASHELL_FEEDBACK": mode})
        cell = json.loads((folder / "cells.jsonl").read_text())
        steps.append(cell["step_after"])
        assert [c["name"] for c in cell["calls"]] == ["gripper"]
        assert ("right close: holding=False" in str(seen[1])) == bool(mode)
    assert steps[0] == steps[1] > 0


def test_drop_in_first_motion_is_preserved_after_second(monkeypatch):
    original = RoboDojoSession._event
    injected = []

    def inject(session, record):
        original(session, record)
        if record["kind"] == "goto" and not injected:
            injected.append(True)
            original(session, {"kind": "goto", "arm": "right", "dropped": True})

    monkeypatch.setattr(RoboDojoSession, "_event", inject)
    code = "m=robot.goto('right',(.15,-.15,.95),pitch=90)\nn=robot.goto('right',by=(0,0,.02))"
    folder, _, seen = _run_scripted(
        [[fakes.python_call(code)], [fakes.finish_call()]],
        env={"HEXASHELL_FEEDBACK": "physical"},
    )
    assert "motion 1 right drop recorded" in str(seen[1])
    assert (
        next(replay(folder))["feedback"]["text"]
        == "Physical: motion 1 right drop recorded"
    )
